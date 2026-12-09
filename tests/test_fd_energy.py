"""The finite-difference and tangent local energies, trot/gmps/fd_energy.py, on CPU or GPU.

E = E1 + E2: E1 the central difference of the log-overlaps of exp(+-e h1) W (FD), or tr(Q^T h1 Q) plus the overlap of
the single excitations carried through the conversion with the walker (tangent), E2 the interaction-only MPO (bond 2)
through mpo_contract. The references are never the code under test: exact Fock-space enumeration
(tests/helpers/hubbard_fock.py) of the one-body, interaction and total local energies; the szsz observable
(sum_i <D_i> = N/2 - 2 tr szsz for a trial and walker that conserve N); the classical MPO energy of the same converted
walkers; the dense trial GEMMs for the grouped ones; and for the tangent at a truncating bond a Fock-space simulation of
the walker's circuit on the pair (walker, derivative), each gate followed by an SVD truncation of the pair across its
cut. System: an L=8 open chain and a 2x4 lattice, U=4, (N_up, N_dn) = (3, 3); a random MPS with exact (N_up, N_dn)
labels and the same MPS spin-rotated (particle-number labels, used as it is); walker plans frozen on the natural
orbitals of the random trial (rank_exact).

    python -m pytest tests/test_fd_energy.py
"""
from trot import config

config.configure_once()

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from tests.helpers import hubbard_fock as hf
from trot.core.system import System
from trot.gmps import dense_conversion as dc
from trot.gmps import dense_engine, engine, fd_energy, grouped_gemm
from trot.gmps import utils as gmps_utils
from trot.ham.hubbard import HamHubbard, hopping_matrix, square_hopping_matrix
from trot.meas.mps import build_mps_meas_ctx, hubbard_mpo_from_h1, szsz_fns
from trot.prop.types import QmcParamsMps
from trot.trial.mps import make_dense_walker_plan, make_mps_trial, make_walker_plan, rotate_spin, spin_rotation_y

L, NELEC, U = 8, (3, 3), 4.0
CHI, CHI_TRUNC = 64, 4  # far above 8 sites' needs; a bond that truncates
N_WALKERS = 6
CASES = {"L8": hopping_matrix(L, 1.0), "sq2x4": square_hopping_matrix(2, 4, 1.0)}
CONVERTERS = ("production", "qr", "exact", "svd")
# relative FD error bound of E1 at step 1e-6: e^2 k3 / 6 (~2e-8 relative near a node) plus the overlaps' noise / (2 e).
# The gram gates square the singular values; jw and svd gates are precise to rounding.
FD_TOLERANCE = {"production": 1.0e-5, "qr": 1.0e-5, "exact": 1.0e-7, "svd": 1.0e-7}


def _random_labelled_mps(rng, max_multiplicity=2):
    """A random real d=4 MPS with exact (N_up, N_dn) bond labels from (0, 0) to NELEC (test_mps_engine's)."""
    labels = []
    for bond in range(L + 1):
        rest = L - bond
        allowed = np.array([(a, b) for a in range(max(0, NELEC[0] - rest), min(bond, NELEC[0]) + 1)
                            for b in range(max(0, NELEC[1] - rest), min(bond, NELEC[1]) + 1)])
        repeats = rng.integers(1, max_multiplicity + 1, len(allowed)) if 0 < bond < L else np.ones(len(allowed), int)
        labels.append(np.repeat(allowed, repeats, axis=0))
    tensors = []
    for site in range(L):
        left, right = labels[site], labels[site + 1]
        A = np.zeros((len(left), 4, len(right)))
        for p, delta in enumerate(gmps_utils.PHYSICAL_CHARGE):
            allowed = np.all(left[:, None, :] + delta == right[None, :, :], axis=-1)
            A[:, p, :] = np.where(allowed, rng.standard_normal(allowed.shape), 0.0)
        tensors.append(A)
    return tensors, labels


@pytest.fixture(scope="module", params=list(CASES))
def model(request):
    """One lattice: the two trials, the exact (rank_exact) walker plan, walkers diffused from its reference (every other
    one non-orthonormal), the sector Hamiltonians of H, H1 and the double occupancy, and a context cache."""
    h1 = CASES[request.param]
    ham = HamHubbard(h1=jnp.asarray(h1), u=U)
    sz = make_mps_trial(*_random_labelled_mps(np.random.default_rng(7)), nelec=NELEC)
    number = make_mps_trial(rotate_spin([np.asarray(A) for A in sz.tensors], spin_rotation_y(70.0)), nelec=NELEC)
    params = QmcParamsMps(dt=0.1, n_walkers=N_WALKERS, n_prop_steps=1, n_blocks=1, n_eql_blocks=0, seed=0, n_chunks=1,
                          auto_n_chunks=False, plan_reference="natural", orbital_plan="rank_exact",
                          walker_channel_chi=None, sector_buckets=(), walker_qr="native")
    plan = make_walker_plan(ham, sz, System(norb=L, nelec=NELEC, walker_kind="unrestricted"), params)
    reference = tuple(np.asarray(R) for R in plan.reference)
    rng = np.random.default_rng(1)
    walkers = [(hf.nonorthonormal(a, rng), hf.nonorthonormal(b, rng)) if k % 2 else (a, b)
               for k, (a, b) in enumerate(hf.random_field_walkers(h1, U, 0.1, *reference, n=N_WALKERS, steps=20,
                                                                  seed=3))]
    zero = np.zeros_like(h1)
    return SimpleNamespace(
        name=request.param, h1=h1, ham=ham, trials={"sz": sz, "number": number}, plan=plan, reference=reference,
        ca=np.stack([w[0] for w in walkers]), cb=np.stack([w[1] for w in walkers]),
        H={"total": hf.hubbard_sector_hamiltonian(h1, U, *NELEC), "one": hf.hubbard_sector_hamiltonian(h1, 0.0, *NELEC),
           "double": hf.hubbard_sector_hamiltonian(zero, 1.0, *NELEC)},
        contexts={})


def _context(model, trial_kind, chi=CHI):
    """A dense measurement plan of bond chi (production settings: gram gates and moves) and its MPO context."""
    key = (trial_kind, chi, dense_engine.TRIAL_GEMM)
    if key not in model.contexts:
        plan = make_dense_walker_plan(*model.reference, model.plan.orbital_plans, dc.DenseSpec(chi), walker_qr="native")
        model.contexts[key] = (plan, build_mps_meas_ctx(model.ham, model.trials[trial_kind], plan=plan, kernel="mpo"))
    return model.contexts[key]


def _exact(model, trial_kind, which):
    """<T|H_which|W> / <T|W> of every walker by enumeration (H_which: total, one-body or double occupancy)."""
    psi = hf.mps_sector_amplitudes([np.asarray(A) for A in model.trials[trial_kind].tensors], *NELEC)
    return np.array([hf.local_energy(psi, model.H[which], a, b) for a, b in zip(model.ca, model.cb)])


def _fd(model, trial_kind, converter, eps=1.0e-4, chi=CHI, n_chunks=1):
    """(E, E1, E2, ok) of the model's walkers by the FD energy with a converter, at bond chi, in n_chunks chunks; the
    jitted function made once per setting (the step is an argument)."""
    plan, ctx = _context(model, trial_kind, chi)
    key = ("fd", trial_kind, converter, chi, n_chunks, dense_engine.TRIAL_GEMM, engine.MEASURE_CONVERT_CHUNK,
           engine.MEASURE_BARRIER)
    if key not in model.contexts:
        fd = fd_energy.make_fd_energy(fd_energy.fd_plan(plan, converter), ctx.kernels.overlap_plan.layout,
                                      ctx.kernels.batch_qr)
        model.contexts[key] = jax.jit(lambda a, b, t, g, s, e: fd.chunked(a, b, t, g, s, e, n_chunks))
    gathers = fd_energy.interaction_gathers(model.h1, U)
    out = model.contexts[key](model.ca, model.cb, ctx.data().trial, gathers, fd_energy.fd_steps(model.h1, eps),
                              jnp.asarray(eps))
    return tuple(np.asarray(x) for x in out)


def test_fd_steps_are_the_exponentials_of_h1(model):
    steps = np.asarray(fd_energy.fd_steps(model.h1, 1.0e-3))
    np.testing.assert_allclose(steps[0], scipy.linalg.expm(1.0e-3 * model.h1), atol=1e-14)
    np.testing.assert_allclose(steps[1], scipy.linalg.expm(-1.0e-3 * model.h1), atol=1e-14)
    np.testing.assert_allclose(steps[0] @ steps[1], np.eye(L), atol=1e-14)


def test_the_interaction_mpo_has_bond_2_and_gives_the_double_occupancy(model):
    """hubbard_mpo_from_h1(0, U) keeps the identity and the finished channel only; through mpo_contract (the production
    MPO energy) its local energy is U sum_i <D_i> by enumeration, and N/2 - 2 tr szsz (szsz_gemm) for both trials."""
    gathers = fd_energy.interaction_gathers(model.h1, U)
    mpo = dense_engine.mpo_site_tensors(hubbard_mpo_from_h1(np.zeros_like(model.h1), U))
    assert max(W.shape[0] for W in mpo) <= 2 and max(W.shape[-1] for W in mpo) <= 2
    for trial_kind in ("sz", "number"):
        plan, ctx = _context(model, trial_kind)
        energies = fd_energy.make_classical_energy(plan, ctx.kernels.overlap_plan.layout, ctx.kernels.batch_qr)
        got = np.asarray(jax.jit(energies)(model.ca, model.cb, ctx.data().trial, gathers))
        np.testing.assert_allclose(got, U * _exact(model, trial_kind, "double"), rtol=1e-8, atol=1e-10)
        szsz = np.asarray(jax.jit(szsz_fns(ctx).batch)(model.ca, model.cb, ctx.data()))
        np.testing.assert_allclose(got, U * (sum(NELEC) / 2 - 2 * np.trace(szsz, axis1=1, axis2=2)), rtol=1e-8,
                                   atol=1e-12)


@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize("trial_kind", ["sz", "number"])
def test_fd_energy_equals_the_exact_local_energy(model, trial_kind, converter):
    """Untruncated walkers: E1 is the enumerated one-body local energy to the FD error (e^2 times the third cumulant
    plus the overlaps' noise / e), E2 the interaction's to the conversion's precision, E their sum, for steps 1e-5
    and 1e-6 and every converter; no sign flips; non-orthonormal walkers included (their normalisation cancels). The
    tolerances are relative: the third cumulant is large near a node (jobs 7394079/89, step 1e-4: 0.04 for a walker
    with E1 = 227.6, the same with every converter)."""
    one, double, total = (_exact(model, trial_kind, w) for w in ("one", "double", "total"))
    for eps, tolerance in ((1.0e-5, 1.0e-5), (1.0e-6, FD_TOLERANCE[converter])):
        E, E1, E2, ok = _fd(model, trial_kind, converter, eps)
        assert ok.all()
        np.testing.assert_allclose(E2, U * double, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(E1, one, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(E, total, rtol=tolerance, atol=tolerance)


def test_fd_energy_converges_with_the_step(model):
    """The FD error of E1 shrinks as e^2 from 1e-2 to 1e-3 (a hundredfold within a factor 3) with the exact
    converter, where the overlaps are precise to rounding."""
    one = _exact(model, "number", "one")
    errors = [np.abs(_fd(model, "number", "exact", eps)[1] - one).max() for eps in (1.0e-2, 1.0e-3)]
    assert 33.0 < errors[0] / max(errors[1], 1e-300) < 300.0


@pytest.mark.parametrize("converter", ["production", "exact"])
def test_fd_energy_of_truncated_walkers_splits_like_the_classical_one(model, converter):
    """At a truncating bond the FD energy's U term is the interaction-only classical energy of the same converted
    walker and E = E1 + E2. (E1 itself differentiates the truncated overlap, whose kept states change with the step:
    it is neither the classical one-body energy nor smooth in the step, jobs 7394065-68.) The classical energy of the
    convert-first chunks equals one batch's."""
    plan, ctx = _context(model, "number", CHI_TRUNC)
    classical = fd_energy.make_classical_energy(fd_energy.fd_plan(plan, converter), ctx.kernels.overlap_plan.layout,
                                                ctx.kernels.batch_qr)
    gathers = fd_energy.interaction_gathers(model.h1, U)
    want = np.asarray(jax.jit(classical)(model.ca, model.cb, ctx.data().trial, gathers))
    E, E1, E2, _ = _fd(model, "number", converter, 1.0e-5, CHI_TRUNC)
    np.testing.assert_allclose(E2, want, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(E, E1 + E2, rtol=1e-14, atol=1e-12)
    chunked = jax.jit(lambda a, b, t, g: classical.chunked(a, b, t, g, 3))
    np.testing.assert_allclose(np.asarray(chunked(model.ca, model.cb, ctx.data().trial, gathers)), want, rtol=1e-12,
                               atol=1e-12)


@pytest.mark.parametrize("n_chunks", [2, 3, 6])
def test_fd_energy_in_chunks_equals_one_batch(model, monkeypatch, n_chunks):
    """engine.chunked over walkers, converting first (MEASURE_CONVERT_CHUNK > 0) or in each chunk (0), with and without
    the barrier: the same energies as one batch. E1 to 1e-9 relative: other batch sizes round the overlaps differently,
    and the step divides that by 2e (1.5e-9 at |E| 46 on the GPU, job 7394079); E2 to 1e-12."""
    want = _fd(model, "sz", "exact")
    for convert_chunk, barrier in ((2, True), (0, False)):
        monkeypatch.setattr(engine, "MEASURE_CONVERT_CHUNK", convert_chunk)
        monkeypatch.setattr(engine, "MEASURE_BARRIER", barrier)
        got = _fd(model, "sz", "exact", n_chunks=n_chunks)
        for x, y, tolerance in zip(got[:3], want[:3], (1e-9, 1e-9, 1e-12)):
            np.testing.assert_allclose(x, y, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("mode", ["grouped", "fused", "blocked", "cublas"])
def test_fd_energy_with_the_grouped_trial_gemms_equals_the_dense_one(model, monkeypatch, mode):
    """TROT_TRIAL_GEMM (the production kernels inside mpo_contract) gives the dense trial GEMMs' FD energy, on contexts
    made with the flag set."""
    if mode == "cublas" and jax.default_backend() == "gpu" and not grouped_gemm.cublas_available():
        pytest.skip(f"needs the cuBLAS library {grouped_gemm.CUBLAS_LIB} (sbatch trot/gmps/cublas_ext/build.sh)")
    want = _fd(model, "number", "exact")
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", mode)
    got = _fd(model, "number", "exact")
    for x, y in zip(got[:3], want[:3]):
        np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-11)


def test_fd_plans(model):
    """fd_plan: production is the plan itself; the others its reference, gates and bond with their gates and moves,
    fresh caches and the same trial layout; another bond on request; an unknown converter or a sector plan refused."""
    plan, ctx = _context(model, "sz")
    assert fd_energy.fd_plan(plan, "production") is plan
    for name, (gate, move) in ((n, c) for n, c in fd_energy.CONVERTERS.items() if c is not None):
        other = fd_energy.fd_plan(plan, name)
        assert (other.dense.gate, other.dense.move, other.dense.chi) == (gate, move, CHI)
        assert all(a is b for a, b in zip(other.orbital_plans, plan.orbital_plans))
        assert other.caches is not plan.caches
        layout = dense_engine.dense_overlap_plan(other, model.trials["sz"].charges).layout
        assert [s.right_widths for s in layout.sites] == [s.right_widths for s in ctx.kernels.overlap_plan.layout.sites]
    assert fd_energy.fd_plan(plan, "production", chi=CHI_TRUNC).dense.chi == CHI_TRUNC
    with pytest.raises(ValueError, match="converter must be one of"):
        fd_energy.fd_plan(plan, "other")
    with pytest.raises(ValueError, match="dense walker plan"):
        fd_energy.fd_plan(model.plan, "exact")


@pytest.mark.parametrize("h1", [CASES["L8"], CASES["sq2x4"], square_hopping_matrix(6, 6, 1.0),
                                square_hopping_matrix(8, 8, 1.0)], ids=["L8", "sq2x4", "sq6x6", "sq8x8"])
def test_hopping_groups_sum_to_h1_with_mpos_of_bond_6(h1):
    """The hopping groups sum to h1 (the diagonal in the first), each group's MPO has bond at most 6, and there are as
    many groups as the whole MPO has slots ((bond - 2) / 4: 6 on the 6x6, 8 on the 8x8)."""
    h1 = np.asarray(h1) + np.diag(np.linspace(-0.3, 0.3, len(h1)))
    groups = fd_energy.hopping_groups(h1)
    np.testing.assert_array_equal(sum(groups), h1)
    for k, group in enumerate(groups):
        np.testing.assert_array_equal(group, group.T)
        if k:
            assert not np.diag(group).any()
        assert max(W.shape[-1] for W in dense_engine.mpo_site_tensors(hubbard_mpo_from_h1(group, U))) <= 6
    assert len(groups) == (hubbard_mpo_from_h1(h1, U).shape[1] - 2) // 4


@pytest.mark.parametrize("chi", [CHI, CHI_TRUNC])
def test_split_energy_equals_the_whole_mpo_and_reports_the_discarded_weight(model, chi):
    """make_split_energy (one sweep per hopping group, summed) is the whole MPO's classical energy of the same converted
    walkers, in chunks or not; its discarded weight is 0 without truncation (and the energy then the exact one) and
    positive at a truncating bond."""
    plan, ctx = _context(model, "number", chi)
    layout, batch_qr, data = ctx.kernels.overlap_plan.layout, ctx.kernels.batch_qr, ctx.data()
    whole = fd_energy.make_classical_energy(plan, layout, batch_qr)
    want = np.asarray(jax.jit(whole)(model.ca, model.cb, data.trial, data.htrial))
    split = fd_energy.make_split_energy(plan, layout, batch_qr)
    groups = fd_energy.split_gathers(model.h1, U)
    for n_chunks in (1, 3):
        E, discarded = (np.asarray(x) for x in jax.jit(lambda a, b, t, g, n=n_chunks: split.chunked(a, b, t, g, n))(
            model.ca, model.cb, data.trial, groups))
        np.testing.assert_allclose(E, want, rtol=1e-10, atol=1e-12)
    if chi == CHI:
        np.testing.assert_allclose(discarded, 0.0, atol=1e-12)
        np.testing.assert_allclose(E, _exact(model, "number", "total"), rtol=1e-8, atol=1e-10)
    else:
        assert discarded.max() > 1e-8 and (discarded >= -1e-14).all()


# ---------------------------------------------------------------------------------------------
# The tangent energy: the walker's single excitations converted together with it
# ---------------------------------------------------------------------------------------------

def _tangent(model, trial_kind, converter="production", chi=CHI, weight=1.0, n_chunks=1):
    """(E, E1, E2, ok) of the model's walkers by the tangent energy with a converter (fd_energy.CONVERTERS) at bond
    chi, in n_chunks chunks; the jitted function made once per setting."""
    plan, ctx = _context(model, trial_kind, chi)
    key = ("tangent", trial_kind, converter, chi, weight, n_chunks, dense_engine.TRIAL_GEMM,
           engine.MEASURE_CONVERT_CHUNK, engine.MEASURE_BARRIER)
    if key not in model.contexts:
        energy = fd_energy.make_tangent_energy(fd_energy.fd_plan(plan, converter), ctx.kernels.overlap_plan.layout,
                                               ctx.kernels.batch_qr, model.h1, weight)
        model.contexts[key] = jax.jit(lambda a, b, t, g: energy.chunked(a, b, t, g, n_chunks))
    out = model.contexts[key](model.ca, model.cb, ctx.data().trial, fd_energy.interaction_gathers(model.h1, U))
    return tuple(np.asarray(x) for x in out)


def _channel_amplitudes(tensors, occ):
    """The amplitudes (configurations, last bond) of a d=2 MPS on the configurations occ (0/1 rows)."""
    out = []
    for o in occ:
        v = np.ones(1)
        for A, n in zip(tensors, o):
            v = v @ np.asarray(A)[:, n, :]
        out.append(v)
    return np.array(out)


@pytest.mark.parametrize("occupation", [(1, 0, 1, 1, 0, 0, 1, 0), (0, 0, 0, 1, 1, 1), (1, 1, 0, 0), (1, 1, 1)])
def test_tangent_reference_is_the_reference_and_its_single_excitations(occupation):
    """tangent_reference's last bond holds |ref> and scale sum_{a, k} x[a, k] c+_a c_{o_k} |ref>, the operators from
    the Fock-space helper (its own Jordan-Wigner signs); its labels conserve the charge exactly."""
    occ = np.array(occupation)
    n_sites, n = len(occ), int(occ.sum())
    x = np.random.default_rng(5).standard_normal((n_sites - n, n))
    tensors, charges = dc.tangent_reference(occ, jnp.asarray(x), 0.7)
    assert float(dc.charge_leakage(tensors, charges)) == 0.0
    assert [float(q) for q in charges[-1]] == [n, n]
    _, configurations = hf.sector_basis(n_sites, n)
    amplitudes = _channel_amplitudes(tensors, configurations)
    reference = np.all(configurations == occ, axis=1).astype(float)
    _, ops = hf._species_operators(n_sites, n, np.zeros((n_sites, n_sites)))
    excitations = sum((x[i, k] * ops[a, o] @ reference for i, a in enumerate(np.flatnonzero(occ == 0))
                       for k, o in enumerate(np.flatnonzero(occ))), np.zeros(len(reference)))
    np.testing.assert_allclose(amplitudes[:, 0], reference, atol=1e-14)
    np.testing.assert_allclose(amplitudes[:, 1], 0.7 * excitations, atol=1e-13)


@pytest.mark.parametrize("converter, tolerance", [("production", 1.0e-5), ("exact", 1.0e-10)])
@pytest.mark.parametrize("trial_kind", ["sz", "number"])
def test_tangent_energy_equals_the_exact_local_energy(model, trial_kind, converter, tolerance):
    """Untruncated walkers: E1 is the enumerated one-body local energy, E2 the interaction's, E their sum, to the
    conversion's precision (the gram gates square the singular values: 1.5e-6 relative on the GPU, job 7402834), at
    the derivative's weight 1 and 0.05; non-orthonormal walkers included."""
    one, double, total = (_exact(model, trial_kind, w) for w in ("one", "double", "total"))
    for weight in (1.0, 0.05):
        E, E1, E2, ok = _tangent(model, trial_kind, converter, weight=weight)
        assert ok.all()
        np.testing.assert_allclose(E1, one, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(E2, U * double, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(E, total, rtol=tolerance, atol=tolerance)


def _sector_gate(V, occ, index, p, theta):
    """The circuit's Givens gate on sites (p, p + 1) (utils.gate_pair) on vectors V (configurations, ...) over the
    configurations occ: |01> -> c |01> - s |10>, |10> -> s |01> + c |10> in gate_pair's amplitudes."""
    c, s = np.cos(theta), np.sin(theta)
    out = V.copy()
    for i, o in enumerate(occ):
        if o[p] == 0 and o[p + 1] == 1:
            swapped = o.copy()
            swapped[p], swapped[p + 1] = 1, 0
            j = index[tuple(swapped)]
            out[i], out[j] = c * V[i] + s * V[j], -s * V[i] + c * V[j]
    return out


def _truncate_pair(V, occ, cut, chi):
    """The pair V (configurations, 2) projected on the chi largest left Schmidt states of the matrix (sites < cut) x
    (sites >= cut, pair index); returns (V, relative gap at the cut), the gap inf when nothing is dropped."""
    left, right = [tuple(o[:cut]) for o in occ], [tuple(o[cut:]) for o in occ]
    rows = {k: i for i, k in enumerate(dict.fromkeys(left))}
    cols = {k: i for i, k in enumerate(dict.fromkeys(right))}
    M = np.zeros((len(rows), len(cols), 2))
    for i in range(len(occ)):
        M[rows[left[i]], cols[right[i]]] = V[i]
    M = M.reshape(len(rows), -1)
    Uk, S, _ = np.linalg.svd(M, full_matrices=False)
    if len(S) <= chi or S[chi] <= 1.0e-13 * S[0]:
        return V, np.inf
    M = (Uk[:, :chi] @ (Uk[:, :chi].T @ M)).reshape(len(rows), len(cols), 2)
    return np.array([M[rows[left[i]], cols[right[i]]] for i in range(len(occ))]), (S[chi - 1] - S[chi]) / S[0]


def _tangent_oracle(plan, chi, C, h1, weight=1.0):
    """(phi, phi_dot, tr(Q^T h1 Q), smallest gap) of one channel by Fock-space vectors, independent of the MPS code but
    for the circuit's angles (engine.device_channel_angles): |Q> and d/dlam |det(Q + lam X)> = (H1 - tr(Q^T h1 Q)) |Q>
    by enumeration, rotated back to the reference by the inverse circuit (which must give gauge |ref>), the derivative
    scaled to norm weight, then each gate of the circuit followed by the truncation of the pair across its cut."""
    Q = np.linalg.qr(C)[0]
    n_sites, n = Q.shape
    rows, occ = hf.sector_basis(n_sites, n)
    index = {tuple(o): i for i, o in enumerate(occ)}
    walker = np.array([np.linalg.det(Q[r]) for r in rows])
    T, _ = hf._species_operators(n_sites, n, h1)
    diagonal = float(np.trace(Q.T @ h1 @ Q))
    angles, _ = engine.device_channel_angles(jnp.asarray(Q)[None], [plan])
    angles, sites = [float(t[0]) for t in angles], engine.gate_sites(plan)
    pair = np.stack([walker, T @ walker - diagonal * walker], axis=1)
    for theta, p in zip(angles, sites):  # the inverse circuit
        pair = _sector_gate(pair, occ, index, p, -theta)
    ref = index[tuple(np.asarray(plan.occupation, int))]
    np.testing.assert_allclose(np.delete(pair[:, 0], ref), 0.0, atol=1e-10)
    pair = pair / pair[ref, 0]
    scale = weight / np.linalg.norm(pair[:, 1])
    pair[:, 1] *= scale
    gaps = [np.inf]
    for theta, p in zip(angles[::-1], sites[::-1]):  # the converter's order
        pair, gap = _truncate_pair(_sector_gate(pair, occ, index, p, theta), occ, p + 1, chi)
        gaps.append(gap)
    return pair[:, 0], pair[:, 1] / scale, diagonal, min(gaps)


@pytest.mark.parametrize("converter, tolerance", [("exact", 1.0e-8), ("production", 1.0e-5)])
def test_tangent_energy_at_a_truncating_bond_keeps_the_pairs_largest_schmidt_states(model, converter, tolerance):
    """At bond 4 the tangent energy is that of the Fock-space oracle (_tangent_oracle): every truncation keeps the
    largest Schmidt states of the pair (walker, derivative). Walkers with a near tie at a cut (relative gap below 1e-6)
    are skipped: there the kept states are not well defined."""
    plan, _ = _context(model, "number", CHI_TRUNC)
    _, E1, E2, ok = _tangent(model, "number", converter, CHI_TRUNC)
    assert ok.all()
    psi = hf.mps_sector_amplitudes([np.asarray(A) for A in model.trials["number"].tensors], *NELEC)
    double = hf.sector_basis(L, NELEC[0])[1] @ hf.sector_basis(L, NELEC[1])[1].T
    compared = truncated = 0
    for w, (ca, cb) in enumerate(zip(model.ca, model.cb)):
        pa, da, ea, gap_a = _tangent_oracle(plan.orbital_plans[0], CHI_TRUNC, ca, model.h1)
        pb, db, eb, gap_b = _tangent_oracle(plan.orbital_plans[1], CHI_TRUNC, cb, model.h1)
        truncated += np.isfinite(min(gap_a, gap_b))
        if min(gap_a, gap_b) < 1.0e-6:
            continue
        overlap = pa @ psi @ pb
        e1 = ea + eb + (da @ psi @ pb + pa @ psi @ db) / overlap
        np.testing.assert_allclose([E1[w], E2[w]], [e1, U * (pa @ (psi * double) @ pb) / overlap], rtol=tolerance,
                                   atol=tolerance)
        compared += 1
    assert truncated == len(model.ca) and compared >= len(model.ca) // 2


def test_tangent_walker_at_a_small_weight_is_the_production_walker(model):
    """With the derivative's weight 1e-8 the truncations choose the walker's own states, so the tangent energy's U term
    is the interaction-only classical energy of the production conversion at the same (truncating) bond."""
    plan, ctx = _context(model, "number", CHI_TRUNC)
    classical = fd_energy.make_classical_energy(plan, ctx.kernels.overlap_plan.layout, ctx.kernels.batch_qr)
    gathers = fd_energy.interaction_gathers(model.h1, U)
    want = np.asarray(jax.jit(classical)(model.ca, model.cb, ctx.data().trial, gathers))
    _, _, E2, _ = _tangent(model, "number", "production", CHI_TRUNC, weight=1.0e-8)
    np.testing.assert_allclose(E2, want, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("n_chunks", [2, 3])
def test_tangent_energy_in_chunks_equals_one_batch(model, monkeypatch, n_chunks):
    """engine.chunked over walkers, converting first (MEASURE_CONVERT_CHUNK > 0) or in each chunk (0), with and without
    the barrier, at a truncating bond: the same energies as one batch."""
    want = _tangent(model, "sz", "production", CHI_TRUNC)
    for convert_chunk, barrier in ((2, True), (0, False)):
        monkeypatch.setattr(engine, "MEASURE_CONVERT_CHUNK", convert_chunk)
        monkeypatch.setattr(engine, "MEASURE_BARRIER", barrier)
        got = _tangent(model, "sz", "production", CHI_TRUNC, n_chunks=n_chunks)
        for x, y in zip(got[:3], want[:3]):
            np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("mode", ["grouped", "fused", "blocked", "cublas"])
def test_tangent_energy_with_the_grouped_trial_gemms_equals_the_dense_one(model, monkeypatch, mode):
    """TROT_TRIAL_GEMM (the production kernels inside mpo_environment, here with two states on each channel's last
    bond) gives the dense trial GEMMs' tangent energy."""
    if mode == "cublas" and jax.default_backend() == "gpu" and not grouped_gemm.cublas_available():
        pytest.skip(f"needs the cuBLAS library {grouped_gemm.CUBLAS_LIB} (sbatch trot/gmps/cublas_ext/build.sh)")
    want = _tangent(model, "number", "production", CHI_TRUNC)
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", mode)
    got = _tangent(model, "number", "production", CHI_TRUNC)
    for x, y in zip(got[:3], want[:3]):
        np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------------------------
# The FD study: every gate's Schmidt spectrum around its cut, and the overlap along the one-body direction
# ---------------------------------------------------------------------------------------------

def _schmidt(v, occ, cut):
    """(weights descending, normalised to 1, charges) of the Schmidt states of a sector vector v across the cut, one
    SVD per charge (electrons left of the cut)."""
    left, right = [tuple(o[:cut]) for o in occ], [tuple(o[cut:]) for o in occ]
    weights, charges = [], []
    for q in sorted({sum(k) for k in left}):
        mine = [i for i in range(len(occ)) if sum(left[i]) == q]
        rows = {k: i for i, k in enumerate(dict.fromkeys(left[i] for i in mine))}
        cols = {k: i for i, k in enumerate(dict.fromkeys(right[i] for i in mine))}
        M = np.zeros((len(rows), len(cols)))
        for i in mine:
            M[rows[left[i]], cols[right[i]]] = v[i]
        s = np.linalg.svd(M, compute_uv=False)
        weights += list(s ** 2)
        charges += [q] * len(s)
    order = np.argsort(weights)[::-1]
    w = np.asarray(weights)[order]
    return w / w.sum(), np.asarray(charges, float)[order]


def _cut_oracle(plan, chi, Q):
    """Per gate of the walker's circuit, in the converter's order, the Schmidt spectrum (_schmidt) of the Fock-space
    state across the gate's cut before its truncation, the state then truncated to its chi largest Schmidt states:
    independent of the MPS code but for the circuit's angles (as _tangent_oracle)."""
    n_sites, n = Q.shape
    rows, occ = hf.sector_basis(n_sites, n)
    index = {tuple(o): i for i, o in enumerate(occ)}
    walker = np.array([np.linalg.det(Q[r]) for r in rows])
    walker = np.stack([walker, np.zeros_like(walker)], axis=1)  # _truncate_pair's pair, the second vector zero
    angles, _ = engine.device_channel_angles(jnp.asarray(Q)[None], [plan])
    angles, sites = [float(t[0]) for t in angles], engine.gate_sites(plan)
    for theta, p in zip(angles, sites):  # the inverse circuit: the reference times the gauge
        walker = _sector_gate(walker, occ, index, p, -theta)
    spectra = []
    for theta, p in zip(angles[::-1], sites[::-1]):  # the converter's order
        walker = _sector_gate(walker, occ, index, p, theta)
        spectra.append(_schmidt(walker[:, 0], occ, p + 1))
        walker, _ = _truncate_pair(walker, occ, p + 1, chi)
    return spectra


@pytest.mark.parametrize("chi", [CHI_TRUNC, CHI])
def test_cut_spectra_are_the_schmidt_spectra_of_the_truncated_circuit(model, chi):
    """convert(spectrum=w) (dense_conversion._cut_spectrum, through dense_engine.dense_study_converter): at every
    gate the w weights either side of the cut, their charges, the kept states per charge, the discarded weight and the
    excess are those of the Fock-space state across the gate's cut before its truncation (_cut_oracle); the converted
    walker is the one without the spectra. At bond 64 nothing is dropped."""
    window = 3
    plan, _ = _context(model, "number", chi)
    convert = jax.jit(dense_engine.dense_study_converter(plan, window))
    plain = jax.jit(dense_engine.dense_converter(plan, labelled=True))
    compared = 0
    for ca, cb in zip(model.ca[:3], model.cb[:3]):
        Q = [np.linalg.qr(ca)[0], np.linalg.qr(cb)[0]]
        out = convert(*Q)
        for x, y in zip(jax.tree_util.tree_leaves(out[:5]), jax.tree_util.tree_leaves(plain(*Q))):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0, atol=1e-14)
        for c in range(2):
            got = {name: np.asarray(x) for name, x in out[5][c].items()}
            oracle = _cut_oracle(plan.orbital_plans[c], chi, Q[c])
            assert len(oracle) == len(got["kept"])
            for g, (w, q) in enumerate(oracle):
                K = int(got["kept"][g])
                padded = np.concatenate([np.full(window, np.nan), w, np.zeros(2 * window + K)])
                want = padded[K:K + 2 * window]
                finite = np.isfinite(got["weights"][g])
                np.testing.assert_array_equal(finite, np.isfinite(want) & finite)  # NaN only before the spectrum
                np.testing.assert_allclose(got["weights"][g][finite], want[finite], rtol=0, atol=1e-12)
                np.testing.assert_allclose(got["discarded"][g], w[K:].sum(), rtol=0, atol=1e-12)
                if chi == CHI:
                    assert got["discarded"][g] < 1e-12 and got["excess"][g] < 1e-5
                # where the weights around the cut are distinct (no tie: the order, so the charges, defined)
                if (K < window or len(w) < K + window or w[K - 1] < 1e-10
                        or (np.abs(np.diff(w[:K + window])) < 1e-8).any()):
                    continue
                if w[K] < (1.0 - 1e-3) * w[K - 1]:  # the amplification 1 / gap: weights precise to ~1e-13 on the GPU
                    excess = np.sum(np.sqrt(w[K:]) * w[K - 1] / (w[K - 1] - w[K:]))  # (1.03e-6 relative, job 7402834)
                    np.testing.assert_allclose(got["excess"][g], excess, rtol=1e-5, atol=1e-12)
                big = w[K - window:K + window] > 1e-10
                np.testing.assert_allclose(got["charges"][g][big], q[K - window:K + window][big], rtol=0, atol=1e-6)
                if not ((w[:K] > 1e-15) & (w[:K] < 1e-10)).any():  # the counts' weight floor is not in the way
                    kept = np.bincount(q[:K][w[:K] > 1e-10].astype(int), minlength=len(got["counts"][g]))
                    np.testing.assert_array_equal(got["counts"][g], kept)
                compared += 1
    if chi == CHI_TRUNC:
        assert compared > 0


def _fd_frozen(model, converter, eps=1.0e-4, chi=CHI, tie=0.0):
    """(E, E1, E2, ok) of the model's walkers ("number" trial) by the FD energy with the frozen choice
    (make_fd_energy(freeze=True)), the jitted function made once per setting."""
    plan, ctx = _context(model, "number", chi)
    key = ("fd_frozen", converter, chi, tie, dense_engine.TRIAL_GEMM)
    if key not in model.contexts:
        fd = fd_energy.make_fd_energy(fd_energy.fd_plan(plan, converter), ctx.kernels.overlap_plan.layout,
                                      ctx.kernels.batch_qr, freeze=True, tie=tie)
        model.contexts[key] = jax.jit(lambda a, b, t, g, s, e: fd(a, b, t, g, s, e))
    out = model.contexts[key](model.ca, model.cb, ctx.data().trial, fd_energy.interaction_gathers(model.h1, U),
                              fd_energy.fd_steps(model.h1, eps), jnp.asarray(eps))
    return tuple(np.asarray(x) for x in out)


@pytest.mark.parametrize("freeze", [False, True])
@pytest.mark.parametrize("converter, tolerance", [("production", 1.0e-7), ("exact", 1.0e-9)])
def test_overlap_scan_gives_the_fd_energy(model, converter, tolerance, freeze):
    """fd_energy.make_overlap_scan at the steps (0, +h, -h): the FD energy's E1 = (log_o(h) - log_o(-h)) / 2h and E2
    (make_fd_energy at the same step, truncating bond, free or frozen choice (tie 0.05); E1 to the batch's rounding
    over 2h, the gram eigh's larger), log_o - log_unit = log det R of both channels; propagators equals fd_steps at
    +-h."""
    eps = 1.0e-3
    plan, ctx = _context(model, "number", CHI_TRUNC)
    np.testing.assert_array_equal(np.asarray(fd_energy.propagators(model.h1, [eps, -eps])),
                                  np.asarray(fd_energy.fd_steps(model.h1, eps)))
    fd_plan = fd_energy.fd_plan(plan, converter)
    scan = jax.jit(fd_energy.make_overlap_scan(fd_plan, ctx.kernels.overlap_plan.layout, ctx.kernels.batch_qr, 2,
                                               freeze, 0.05))
    gathers = fd_energy.interaction_gathers(model.h1, U)
    props = fd_energy.propagators(model.h1, [0.0, eps, -eps])
    if freeze:
        _, E1, E2, _ = _fd_frozen(model, converter, eps, CHI_TRUNC, 0.05)
    else:
        _, E1, E2, _ = _fd(model, "number", converter, eps, CHI_TRUNC)
    for w, (ca, cb) in enumerate(zip(model.ca, model.cb)):
        log_o, log_unit, sign, e2, spectra = jax.device_get(scan(ca, cb, props, ctx.data().trial, gathers))
        np.testing.assert_allclose((log_o[1] - log_o[2]) / (2 * eps), E1[w], rtol=tolerance, atol=10 * tolerance)
        np.testing.assert_allclose(e2[0], E2[w], rtol=1e-10, atol=1e-12)
        dets = [np.abs(np.linalg.det(np.linalg.qr(np.asarray(p) @ C)[1])) for C in (ca, cb) for p in props]
        np.testing.assert_allclose(log_o - log_unit, np.log(dets[:3]) + np.log(dets[3:]), rtol=1e-10, atol=1e-10)
        assert spectra[0]["weights"].shape[0] == 3 and spectra[0]["weights"].shape[-1] == 4


def test_choose_keeps_each_charges_count_and_drops_near_ties():
    """dense_conversion._choose on a spectrum of six states (charges 0, 1, 0, 0, 1, 2; the last of zero weight): the
    3 largest; with tie 0.01 charge 0's last kept state (0.5) ties its next one (0.499) and is dropped (the zero mode
    takes its column, as it is); counts imposed on moved weights keep 2 of charge 0 and 1 of charge 1 although the 3
    largest are now all of charge 0 but one."""
    w = jnp.array([1.0, 0.9, 0.5, 0.499, 0.3, 0.0])
    q = jnp.array([0.0, 1.0, 0.0, 0.0, 1.0, 2.0])
    kept = lambda index, keep: set(np.asarray(index)[np.asarray(keep)].tolist())
    index, keep, counts = dc._choose(w, q, 3, 4)
    assert kept(index, keep) == {0, 1, 2}
    np.testing.assert_array_equal(counts, [2, 1, 0, 0])
    index, keep, counts = dc._choose(w, q, 3, 4, tie=0.01)
    assert kept(index, keep) == {0, 1, 5} and len(index) == 3  # the zero mode 5 takes the free column as it is
    np.testing.assert_array_equal(counts, [1, 1, 0, 0])
    moved = jnp.array([1.0, 0.4, 0.5, 0.499, 0.45, 0.0])  # the 3 largest: 0, 2, 3
    index, keep, counts = dc._choose(moved, q, 3, 4, counts=jnp.array([2, 1, 0, 0]))
    assert kept(index, keep) == {0, 2, 4}


def test_frozen_choice_imposed_is_the_choice_made(model):
    """dense_study_converter(frozen=True): converting a walker with the counts it chose itself gives the same walker
    and counts; at most K states per gate."""
    plan, _ = _context(model, "number", CHI_TRUNC)
    convert = jax.jit(dense_engine.dense_study_converter(plan, frozen=True, tie=0.05))
    for ca, cb in zip(model.ca[:3], model.cb[:3]):
        Q = [np.linalg.qr(ca)[0], np.linalg.qr(cb)[0]]
        chosen = convert(*Q)
        imposed = convert(*Q, chosen[6])
        for x, y in zip(jax.tree_util.tree_leaves(chosen), jax.tree_util.tree_leaves(imposed)):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0, atol=1e-14)
        for counts in chosen[6]:
            assert (np.asarray(counts).sum(axis=1) <= CHI_TRUNC).all()


@pytest.mark.parametrize("converter, tolerance", [("production", 1.0e-7), ("exact", 1.0e-9)])
def test_frozen_fd_energy_without_truncation_is_the_free_one(model, converter, tolerance):
    """At bond 64 nothing is dropped, so the frozen choice keeps every state (no near-tie is dropped either: tie 0.05):
    the frozen FD energy is the free one to rounding, and the exact local energy to the FD error (step 1e-5). At the
    truncating bond with tie 0 the walker's own choice is the free one, so its U term is the free FD energy's."""
    free = _fd(model, "number", converter, 1.0e-5)
    frozen = _fd_frozen(model, converter, 1.0e-5, CHI, 0.05)
    assert frozen[3].all()
    for x, y in zip(frozen[:3], free[:3]):
        np.testing.assert_allclose(x, y, rtol=tolerance, atol=10 * tolerance)
    np.testing.assert_allclose(frozen[0], _exact(model, "number", "total"), rtol=1e-5, atol=1e-5)
    free = _fd(model, "number", converter, 1.0e-3, CHI_TRUNC)
    frozen = _fd_frozen(model, converter, 1.0e-3, CHI_TRUNC, 0.0)
    np.testing.assert_allclose(frozen[2], free[2], rtol=1e-10, atol=1e-12)
