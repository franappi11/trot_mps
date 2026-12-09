"""Independent excited-determinant prototype for the one-body local energy.

This is A0 in gmps/notes/fd_energy_findings.md: convert each normalized
single-excitation determinant independently, rather than compressing their sum
or differentiating a truncated conversion. The prototype lives only in tests.

Run the checks:
    python -m pytest tests/test_excitation_energy.py -q -k 'not truncation_report'

Print the truncation comparison with production and finite differences:
    python -m pytest tests/test_excitation_energy.py -q -s -k truncation_report

The comparison reports errors; it deliberately does not assume that this
estimator improves on production at a truncating bond.
"""
from itertools import combinations
from types import SimpleNamespace

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_fd_energy import CHI, CHI_TRUNC, _context, _exact, _fd, model
from trot.gmps import dense_engine, fd_energy
from trot.meas.mps import hubbard_mpo_from_h1


def _nto_terms(C, h1):
    """Return the occupied trace and (sigma, u, v_dagger, C_excited) terms.

    C_excited replaces the occupied orbital C v with u while retaining the
    original occupied-column ordering and its determinant phase. Numerically
    zero singular values are omitted, including when X is rank deficient.
    """
    hC = h1 @ C
    occupied = C.conj().T @ hC
    X = hC - C @ occupied
    left, singular, right = np.linalg.svd(X, full_matrices=False)
    tolerance = 64 * np.finfo(singular.dtype).eps * max(1.0, np.linalg.norm(h1, 2))
    terms = []
    for m, sigma in enumerate(singular):
        if sigma <= tolerance:
            continue
        u, v_dagger = left[:, m], right[m]
        occupied_orbital = C @ v_dagger.conj()
        excited = C + np.outer(u - occupied_orbital, v_dagger)
        terms.append((sigma, u, v_dagger, excited))
    return np.trace(occupied), terms


def _fock_vector(C):
    """Determinant minors in ascending occupied-site order, without conversion."""
    return np.array([np.linalg.det(C[list(occupied), :])
                     for occupied in combinations(range(C.shape[0]), C.shape[1])])


def _fock_one_body(h1, nelec):
    """Independent c_i^dagger c_j construction, including fermionic signs."""
    norb = len(h1)
    masks = [sum(1 << i for i in occupied) for occupied in combinations(range(norb), nelec)]
    positions = {mask: k for k, mask in enumerate(masks)}
    matrix = np.zeros((len(masks), len(masks)), dtype=h1.dtype)
    for column, mask in enumerate(masks):
        for j in range(norb):
            if not mask & (1 << j):
                continue
            remaining = mask ^ (1 << j)
            annihilation_sign = (-1) ** (mask & ((1 << j) - 1)).bit_count()
            for i in range(norb):
                if remaining & (1 << i):
                    continue
                creation_sign = (-1) ** (remaining & ((1 << i) - 1)).bit_count()
                row = positions[remaining | (1 << i)]
                matrix[row, column] += annihilation_sign * creation_sign * h1[i, j]
    return matrix


@pytest.fixture(params=[(6, 2, False), (8, 3, False), (6, 5, False), (6, 2, True)])
def fock_case(request):
    norb, nelec, complex_valued = request.param
    rng = np.random.default_rng(214)
    orbitals = rng.standard_normal((norb, nelec))
    h1 = rng.standard_normal((norb, norb))
    if complex_valued:
        orbitals = orbitals + 1j * rng.standard_normal(orbitals.shape)
        h1 = h1 + 1j * rng.standard_normal(h1.shape)
    C = np.linalg.qr(orbitals)[0]
    h1 = (h1 + h1.conj().T) / 2
    diagonal, terms = _nto_terms(C, h1)
    return SimpleNamespace(C=C, h1=h1, diagonal=diagonal, terms=terms)


def _overlap_sweep(model, trial_kind, chi, converter):
    """One compiled one-walker sweep, including the QR determinants and gauge.

    The interaction-only MPO supplies both the overlap and U numerator. Host
    loops reuse this function for each independently converted determinant.
    """
    plan, ctx = _context(model, trial_kind, chi)
    key = ("excitation_overlap_sweep", trial_kind, chi, converter, dense_engine.TRIAL_GEMM)
    if key not in model.contexts:
        convert = dense_engine.dense_converter(fd_energy.fd_plan(plan, converter), labelled=True)
        batch_qr = ctx.kernels.batch_qr
        layout = ctx.kernels.overlap_plan.layout

        def sweep(a, b, trial, gathers):
            qa, da = batch_qr(a[None])
            qb, db = batch_qr(b[None])
            alpha, beta, signs, gauge, labels = convert(qa[0], qb[0])
            overlap, numerator = dense_engine.mpo_contract(
                alpha, beta, signs, trial, gathers, layout, labels)
            factor = da[0] * db[0] * gauge
            return factor * overlap, factor * numerator

        model.contexts[key] = jax.jit(sweep)
    return model.contexts[key], ctx


def _independent_energy(model, trial_kind, chi=CHI, converter="exact", route="replacement", step=1.0):
    """Test-only E1 from separate determinants, and E2 from the base walker.

    replacement: directly overlap the orthonormal excited determinant.
    finite_step: use the exact linear identity for C +/- step u v_dagger;
                 these determinants are not normalized before the sweep.
    """
    if route not in ("replacement", "finite_step"):
        raise ValueError(route)
    if step <= 0:
        raise ValueError("step must be positive")
    key = ("independent_excitation_energy", trial_kind, chi, converter, route, step,
           dense_engine.TRIAL_GEMM)
    if key in model.contexts:
        return model.contexts[key]
    sweep, ctx = _overlap_sweep(model, trial_kind, chi, converter)
    data = ctx.data()
    gathers = fd_energy.interaction_gathers(model.h1, float(model.ham.u))
    qa, da = ctx.kernels.batch_qr(jnp.asarray(model.ca))
    qb, db = ctx.kernels.batch_qr(jnp.asarray(model.cb))
    qa, qb, da, db = map(np.asarray, (qa, qb, da, db))
    e1, e2, diagonals, contributions, coefficients = [], [], [], [], []

    def overlap(a, b):
        return np.asarray(sweep(a, b, data.trial, gathers)[0]).item()

    for walker, (a, b) in enumerate(zip(qa, qb)):
        # Match the base walker's production conversion, including for the
        # fixture's nonorthonormal inputs. Excitations use its normalized Qs.
        base_overlap, interaction = map(
            lambda x: np.asarray(x).item(),
            sweep(model.ca[walker], model.cb[walker], data.trial, gathers))
        normalized_overlap = base_overlap / (da[walker] * db[walker])
        diagonal, terms, sigmas = 0.0, [], []
        for channel, C in enumerate((a, b)):
            trace, excitations = _nto_terms(C, np.asarray(model.h1))
            diagonal += trace
            for sigma, u, v_dagger, excited in excitations:
                if route == "replacement":
                    amplitude = overlap(excited, b) if channel == 0 else overlap(a, excited)
                else:
                    displacement = step * np.outer(u, v_dagger)
                    plus = overlap(C + displacement, b) if channel == 0 else overlap(a, C + displacement)
                    minus = overlap(C - displacement, b) if channel == 0 else overlap(a, C - displacement)
                    amplitude = (plus - minus) / (2 * step)
                terms.append(sigma * amplitude / normalized_overlap)
                sigmas.append(sigma)
        e1.append(diagonal + sum(terms))
        e2.append(interaction / base_overlap)
        diagonals.append(diagonal)
        contributions.append(np.asarray(terms))
        coefficients.append(np.asarray(sigmas))
    result = SimpleNamespace(e1=np.real_if_close(e1), e2=np.real_if_close(e2),
                             diagonal=np.real_if_close(diagonals), terms=contributions,
                             coefficients=coefficients)
    result.energy = result.e1 + result.e2
    model.contexts[key] = result
    return result


def _classical_energy(model, trial_kind, chi, converter):
    plan, ctx = _context(model, trial_kind, chi)
    estimator = fd_energy.make_classical_energy(fd_energy.fd_plan(plan, converter),
                                               ctx.kernels.overlap_plan.layout, ctx.kernels.batch_qr)
    data = ctx.data()
    gathers = dense_engine.mpo_device_blocks(dense_engine.mpo_site_tensors(
        hubbard_mpo_from_h1(np.asarray(model.h1), float(model.ham.u))))
    return np.asarray(jax.jit(estimator)(model.ca, model.cb, data.trial, gathers))


def test_fock_excitation_decomposition_reproduces_one_body_action(fock_case):
    case = fock_case
    original = _fock_vector(case.C)
    expected = _fock_one_body(case.h1, case.C.shape[1]) @ original
    reconstructed = case.diagonal * original
    for sigma, _, _, excited in case.terms:
        reconstructed = reconstructed + sigma * _fock_vector(excited)
    np.testing.assert_allclose(reconstructed, expected, rtol=2e-12, atol=2e-13)


def test_fock_excited_determinants_are_normalized_and_orthogonal(fock_case):
    case = fock_case
    original = _fock_vector(case.C)
    states = []
    for _, _, _, excited in case.terms:
        np.testing.assert_allclose(excited.conj().T @ excited, np.eye(case.C.shape[1]), atol=2e-12)
        state = _fock_vector(excited)
        np.testing.assert_allclose(np.vdot(original, state), 0, atol=2e-12)
        states.append(state)
    states = np.asarray(states)
    np.testing.assert_allclose(states.conj() @ states.T, np.eye(len(states)), atol=2e-12)


@pytest.mark.parametrize("step", [0.2, 1.0, 2.0])
def test_rank_one_finite_step_identity_has_no_step_error(fock_case, step):
    C = fock_case.C
    original = _fock_vector(C)
    for _, u, v_dagger, excited in fock_case.terms:
        displacement = step * np.outer(u, v_dagger)
        plus, minus = _fock_vector(C + displacement), _fock_vector(C - displacement)
        expected = _fock_vector(excited)
        np.testing.assert_allclose(plus, original + step * expected, rtol=2e-12, atol=2e-13)
        np.testing.assert_allclose((plus - minus) / (2 * step), expected, rtol=2e-12, atol=2e-13)


def test_invariant_occupied_space_has_no_excitation_terms():
    h1 = np.diag([-3.0, -2.0, -0.5, 0.25, 1.0, 2.0])
    C = np.eye(6)[:, :3]
    diagonal, terms = _nto_terms(C, h1)
    assert terms == []
    np.testing.assert_allclose(diagonal, -5.5)
    np.testing.assert_allclose(_fock_one_body(h1, 3) @ _fock_vector(C), diagonal * _fock_vector(C))


@pytest.mark.parametrize("converter", ["production", "exact"])
@pytest.mark.parametrize("trial_kind", ["sz", "number"])
def test_independent_excitation_energy_matches_exact_fock_energy(model, trial_kind, converter):
    """Both spin channels, both trial symmetries, and nonorthonormal inputs."""
    result = _independent_energy(model, trial_kind, converter=converter)
    rtol, atol = (2e-7, 2e-8) if converter == "production" else (2e-9, 2e-10)
    for actual, which, factor in ((result.e1, "one", 1.0),
                                 (result.e2, "double", float(model.ham.u)),
                                 (result.energy, "total", 1.0)):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, factor * _exact(model, trial_kind, which), rtol=rtol, atol=atol)


@pytest.mark.parametrize("step", [0.25, 1.0, 2.0])
def test_finite_amplitude_overlap_estimator_matches_direct_replacements(model, step):
    """Includes QR determinants and gauges for the unnormalized displaced walkers."""
    direct = _independent_energy(model, "sz")
    shifted = _independent_energy(model, "sz", route="finite_step", step=step)
    np.testing.assert_allclose(shifted.e1, direct.e1, rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(shifted.e2, direct.e2, rtol=2e-9, atol=2e-10)


def test_excitation_energy_is_invariant_under_occupied_orbital_gauge(model):
    """Negative determinant phase, rescaling, and occupied-column mixing cancel."""
    changed = SimpleNamespace(**vars(model))
    changed.contexts = {}
    a_transform = np.eye(model.ca.shape[-1])
    a_transform[0, 0], a_transform[-1, -1], a_transform[0, 1] = -2.0, 0.5, 0.3
    b_transform = np.eye(model.cb.shape[-1])
    b_transform[0, 0], b_transform[1, 1], b_transform[0, -1] = 3.0, 0.7, -0.2
    changed.ca = np.asarray(model.ca) @ a_transform
    changed.cb = np.asarray(model.cb) @ b_transform
    original = _independent_energy(model, "sz")
    transformed = _independent_energy(changed, "sz")
    np.testing.assert_allclose(transformed.e1, original.e1, rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(transformed.e2, original.e2, rtol=2e-9, atol=2e-10)


def test_excitation_sampling_expectation_at_a_truncating_bond(model):
    """Enumerate sampling outcomes: no Monte Carlo tolerance or random failure.

    Sampling recovers the deterministic, truncated-overlap estimator. It makes
    no claim that truncation bias relative to the exact energy disappears.
    """
    result = _independent_energy(model, "sz", chi=CHI_TRUNC)
    for walker, (terms, sigmas) in enumerate(zip(result.terms, result.coefficients)):
        assert len(terms) > 0
        probabilities = sigmas / sigmas.sum()
        outcomes = result.diagonal[walker] + terms / probabilities
        np.testing.assert_allclose(probabilities @ outcomes, result.e1[walker], rtol=2e-12, atol=2e-12)


def test_excitation_energy_truncation_report(model):
    """Report E1, E2 and total errors separately, without asserting a winner."""
    trial_kind, converter = "sz", "exact"
    reference = {"E1": _exact(model, trial_kind, "one"),
                 "E2": float(model.ham.u) * _exact(model, trial_kind, "double"),
                 "E": _exact(model, trial_kind, "total")}
    print(f"\n{model.name}: {len(model.ca)} walkers, trial={trial_kind}, converter={converter}")
    print(" chi  method        term       median|error|       mean(error)        rms(error)")
    for chi in (2, CHI_TRUNC, CHI):
        independent = _independent_energy(model, trial_kind, chi=chi, converter=converter)
        classical = _classical_energy(model, trial_kind, chi, converter)
        finite_difference, fd_e1, fd_e2, ok = _fd(model, trial_kind, converter, eps=1e-5, chi=chi)
        assert ok.all()
        methods = {
            "independent": {"E1": independent.e1, "E2": independent.e2, "E": independent.energy},
            "production": {"E1": classical - independent.e2, "E2": independent.e2, "E": classical},
            "FD": {"E1": fd_e1, "E2": fd_e2, "E": finite_difference},
        }
        np.testing.assert_allclose(independent.e2, fd_e2, rtol=2e-8, atol=2e-9)
        for method, values in methods.items():
            for term, value in values.items():
                assert np.isfinite(value).all()
                error = value - reference[term]
                print(f"{chi:4d}  {method:12s}  {term:3s}  {np.median(np.abs(error)):18.8e}"
                      f"  {np.mean(error):18.8e}  {np.sqrt(np.mean(np.abs(error)**2)):18.8e}")
        if chi == CHI:
            np.testing.assert_allclose(independent.energy, reference["E"], rtol=2e-9, atol=2e-10)
            np.testing.assert_allclose(classical, reference["E"], rtol=2e-9, atol=2e-10)
