"""Entanglement of MPS-CPMC: the mixed reduced density matrix at a cut (trot.gmps.engine.cut_environments, the
"entanglement" observable of trot.meas.mps), the trial's Gram matrices and the spectra (trot.gmps.entanglement), the
run_mps_cpmc.py observable and hofstadter_observables.py's analysis; and the Divic gauge of the cylinder
(cylinder_pumping.py's block2 states).

Oracles: dense Fock-space vectors (tests/helpers/complex_fock.py). The basis has site 0 as the most significant digit
and the modes ordered site by site, up first, so a vector reshaped to (4^c, 4^(L-c)) is the bipartition after c sites
with the fermion order of the MPS: Tr_B |W><T| is W_mat T_mat^dagger.
"""

from trot import config

config.configure_once()

import importlib.util
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tests.helpers import complex_fock as cf
from trot.gmps import engine
from trot.gmps import entanglement as ent
from trot.gmps.trial_files import save_trial_file
from trot.ham.hubbard import HamHubbard, square_hopping_matrix
from trot.ham.flux_lattices import (
    triangle_fluxes,
    triangular_cylinder_triangles,
    triangular_flux_cylinder,
)
from trot.meas.mps import EntanglementSpec, entanglement_fns, entanglement_layout, make_mps_meas_ops_hubbard
from trot.trial.mps import make_mps_trial, make_walker_plan_from_reference, natural_orbitals

LX, LY = 2, 3
L = LX * LY
NELEC = (3, 2)
CUTS = (2, 3, 4)
HOFSTADTER = Path(__file__).resolve().parent.parent / "trot" / "gmps" / "hofstadter"


def _h1(spin_flux=True):
    return triangular_flux_cylinder(LX, LY, phi_up=0.4, phi_dn=-0.4) if spin_flux else triangular_flux_cylinder(LX, LY)


def _ham(h1, u=4.0):
    return HamHubbard(h1=jnp.asarray(h1), u=u)


def _trial(vector):
    return make_mps_trial(*cf.exact_mps(vector, L, *NELEC), nelec=NELEC)


def _plan(trial):
    rdm1 = np.asarray(trial.rdm1)
    reference = tuple(natural_orbitals(rdm1[s], n)[0] for s, n in enumerate(NELEC))
    return make_walker_plan_from_reference(*reference, orbital_plan="maximal", walker_channel_chi=None)


def _walkers(rng, n=3, real=False):
    out = []
    for _ in range(n):
        if real:
            wa = np.linalg.qr(rng.standard_normal((L, NELEC[0])))[0]
            wb = np.linalg.qr(rng.standard_normal((L, NELEC[1])))[0] @ (np.eye(NELEC[1]) + 0.2 * rng.standard_normal(
                (NELEC[1],) * 2))
        else:
            wa, wb = cf.random_unitary_columns(L, NELEC[0], rng), cf.random_unitary_columns(L, NELEC[1], rng)
            wb = wb @ (np.eye(NELEC[1]) + 0.2 * rng.standard_normal((NELEC[1],) * 2))  # not orthonormal
        out.append((wa, wb))
    return out


def _regauge(tensors, labels, rng):
    """The same MPS with a random invertible block-diagonal (per label) matrix on every inner bond: G_L != 1."""
    A = [np.array(t, dtype=complex) for t in tensors]
    for b in range(1, len(A)):
        X = np.zeros((A[b].shape[0],) * 2, complex)
        for idx in ent.sector_index(labels[b]).values():
            n = len(idx)
            X[np.ix_(idx, idx)] = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) + 2 * n * np.eye(n)
        A[b - 1] = np.einsum("apb,bc->apc", A[b - 1], X)
        A[b] = np.einsum("ab,bpc->apc", np.linalg.inv(X), A[b])
    return A


def _split(vector, c):
    """A 4^L vector as the (4^c, 4^(L-c)) matrix of the bipartition after c sites."""
    return np.asarray(vector).reshape(4**c, 4 ** (L - c))


def _left_span(T, c):
    """Orthonormal columns spanning the trial's left states at the cut (the range of T_mat)."""
    u, s, _ = np.linalg.svd(_split(T, c), full_matrices=False)
    return u[:, s > 1e-12 * s[0]]


def _fock_mixed(T, walkers, weights, c):
    """sum_k w_k Tr_B |W_k><T| / <T|W_k> / sum_k w_k, dense."""
    Tm = _split(T, c)
    tau = sum(w * _split(W, c) @ Tm.conj().T / np.vdot(T, W) for W, w in zip(walkers, weights))
    return tau / np.sum(weights)


# ---------------------------------------------------------------------------------------------
# The Divic gauge of cylinder_pumping.py
# ---------------------------------------------------------------------------------------------


def _cylinder_pumping_hopping(Lx, Ly, phi):
    """cylinder_pumping.py's BONDS and hopping(phi), transcribed: the h1 its block2 states belong to."""
    site = lambda x, y: x * Ly + y % Ly
    bonds = []
    for x in range(Lx):
        for y in range(Ly):
            bonds.append((site(x, y), site(x, y + 1), np.pi * x, 1.0))
            if x + 1 < Lx:
                bonds.append((site(x, y), site(x + 1, y), 0.0, 0.5))
                bonds.append((site(x, y), site(x + 1, y - 1), -np.pi * (x + 0.5), -0.5))
    h = np.zeros((Lx * Ly, Lx * Ly), complex)
    for i, j, a, dy in bonds:
        amp = -np.exp(1j * (a + phi * dy / Ly))
        h[j, i] += amp
        h[i, j] += np.conj(amp)
    return h


def _diagonal_gauge(a, b):
    """Phases D with b = D a D^dagger (spanning tree from site 0), or None if there are none."""
    theta = np.full(len(a), np.nan)
    theta[0], queue = 0.0, [0]
    while queue:
        i = queue.pop()
        for j in np.flatnonzero(np.abs(a[:, i]) > 0):
            if np.isnan(theta[j]):
                theta[j] = theta[i] + np.angle(b[j, i]) - np.angle(a[j, i])
                queue.append(j)
    D = np.exp(1j * theta)
    return D if np.allclose(D[:, None] * a * D.conj()[None, :], b, atol=1e-12) else None


@pytest.mark.parametrize("Lx, Ly", [(4, 3), (3, 5)])
@pytest.mark.parametrize("phi", [0.0, 0.7])
def test_divic_gauge_is_cylinder_pumpings_hopping(Lx, Ly, phi):
    np.testing.assert_allclose(triangular_flux_cylinder(Lx, Ly, phi_up=phi, gauge="divic"),
                               _cylinder_pumping_hopping(Lx, Ly, phi), atol=1e-13)
    spin = triangular_flux_cylinder(Lx, Ly, phi_up=phi, phi_dn=-phi, gauge="divic")
    if phi:
        np.testing.assert_allclose(spin[1], _cylinder_pumping_hopping(Lx, Ly, -phi), atol=1e-13)


@pytest.mark.parametrize("Lx, Ly", [(4, 3), (3, 5), (5, 4)])
@pytest.mark.parametrize("flux", [np.pi / 2, 0.3])
def test_the_two_gauges_are_the_same_physics(Lx, Ly, flux):
    """Same flux through every triangle, and a diagonal gauge transformation maps one onto the other (so the ring
    holonomies agree too), with and without threaded flux."""
    for phi in (0.0, 0.9):
        a = triangular_flux_cylinder(Lx, Ly, flux=flux, phi_up=phi)
        b = triangular_flux_cylinder(Lx, Ly, flux=flux, phi_up=phi, gauge="divic")
        triangles = triangular_cylinder_triangles(Lx, Ly)
        np.testing.assert_allclose(np.exp(1j * triangle_fluxes(b, triangles)), np.exp(1j * flux), atol=1e-12)
        assert _diagonal_gauge(a, b) is not None
        np.testing.assert_allclose(np.linalg.eigvalsh(a), np.linalg.eigvalsh(b), atol=1e-12)
    with pytest.raises(ValueError):
        triangular_flux_cylinder(Lx, Ly, gauge="nope")


# ---------------------------------------------------------------------------------------------
# The trial's side
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("regauge", [False, True])
def test_cut_grams_are_the_left_and_right_gram_matrices(regauge):
    rng = np.random.default_rng(1)
    tensors, labels = cf.exact_mps(cf.random_sector_state(L, *NELEC, rng), L, *NELEC)
    if regauge:
        tensors = _regauge(tensors, labels, rng)
    grams, norm = ent.cut_grams(tensors, labels, CUTS)
    T = cf.mps_vector(tensors)
    assert norm == pytest.approx(np.vdot(T, T).real, rel=1e-12)
    for c in CUTS:
        left = np.ones((1, 1), complex)
        for A in tensors[:c]:
            left = np.einsum("xa,apb->xpb", left, A).reshape(-1, A.shape[2])  # (4^c, D_c): |TL_t>
        right = np.ones((1, 1), complex)
        for A in tensors[c:][::-1]:
            right = np.einsum("apb,bx->apx", A, right).reshape(A.shape[0], -1)  # (D_c, 4^(L-c)): |TR_t>
        GL, GR = left.conj().T @ left, right.conj() @ right.T
        for label, (idx, gl, gr) in grams[c].items():
            np.testing.assert_allclose(gl, GL[np.ix_(idx, idx)], atol=1e-12)
            np.testing.assert_allclose(gr, GR[np.ix_(idx, idx)], atol=1e-12)
            assert np.all(np.asarray(labels[c])[idx] == label)


@pytest.mark.parametrize("regauge", [False, True])
def test_trial_spectrum_is_the_schmidt_spectrum_with_its_labels(regauge):
    rng = np.random.default_rng(2)
    T = cf.random_sector_state(L, *NELEC, rng)
    tensors, labels = cf.exact_mps(T, L, *NELEC)
    if regauge:
        tensors = _regauge(tensors, labels, rng)
    grams, norm = ent.cut_grams(tensors, labels, CUTS)
    occ = cf.occupations(L)
    for c in CUTS:
        spectra = ent.cut_spectra(grams[c], norm)
        got_labels, got = spectra["trial"]
        assert got.sum() == pytest.approx(1.0, abs=1e-12)
        # per (N_up, N_dn) of the left block: the Schmidt values of that block of the state
        left_occ = occ[:: 4 ** (L - c), : 2 * c]  # the left basis states, in order
        n_left = np.stack([left_occ[:, 0::2].sum(axis=1), left_occ[:, 1::2].sum(axis=1)], axis=1)
        Tm = _split(T, c) / np.linalg.norm(T)
        for label in {tuple(x) for x in got_labels.tolist()}:
            rows = np.flatnonzero(np.all(n_left == label, axis=1))
            s = np.linalg.svd(Tm[rows], compute_uv=False)
            mine = np.sort(got[np.all(got_labels == label, axis=1)])
            np.testing.assert_allclose(mine, np.sort(s**2)[-len(mine):], atol=1e-12)
        s_all = np.linalg.svd(Tm, compute_uv=False) ** 2
        s_vn, s_2, negative, trace = ent.entropies(got)
        p = s_all[s_all > 1e-300]
        assert s_vn == pytest.approx(-(p * np.log(p)).sum(), abs=1e-10)
        assert s_2 == pytest.approx(-np.log((p**2).sum()), abs=1e-10)
        assert negative == 0.0 and trace == pytest.approx(1.0)


def test_entropies_and_levels():
    s_vn, s_2, negative, trace = ent.entropies([0.5, 0.5, 0.0])
    assert s_vn == pytest.approx(np.log(2)) and s_2 == pytest.approx(np.log(2)) and negative == 0.0
    s_vn, _, negative, trace = ent.entropies([0.6, 0.5, -0.1])
    assert negative == pytest.approx(0.1) and trace == pytest.approx(1.0)
    p = np.array([0.6, 0.5]) / 1.1
    assert s_vn == pytest.approx(-(p * np.log(p)).sum())
    lv = ent.levels(np.array([[3, 3], [4, 2], [3, 2]]), np.array([0.2, 0.7, 0.1]), 6)
    np.testing.assert_allclose(lv["eps"], -np.log([0.7, 0.2, 0.1]))
    np.testing.assert_array_equal(lv["N"], [6, 6, 5])
    np.testing.assert_array_equal(lv["dN"], [0, 0, -1])
    np.testing.assert_array_equal(lv["twoS"], [2, 0, 1])
    assert ent.default_cuts(40, 3) == (30, 33, 60, 63)
    assert ent.default_cuts(2, 3) == (3,)


# ---------------------------------------------------------------------------------------------
# The walkers' side
# ---------------------------------------------------------------------------------------------


def test_dense_mixed_cut_matrix_has_the_fock_spectrum():
    """E / <T|W> has the nonzero eigenvalues of Tr_B |W><T| / <T|W>: equal traces of powers."""
    rng = np.random.default_rng(3)
    T = cf.random_sector_state(L, *NELEC, rng)
    tensors, labels = cf.exact_mps(T, L, *NELEC)
    tensors = _regauge(tensors, labels, rng)
    for wa, wb in _walkers(rng, n=2):
        W = cf.sd_vector(wa, wb)
        walker, _ = cf.exact_mps(W, L, *NELEC)
        for c in CUTS:
            E = ent.mixed_cut_matrix_dense(walker, tensors, c)
            tau = _fock_mixed(T, [W], [1.0], c)
            assert np.trace(E) == pytest.approx(1.0)
            for k in (1, 2, 3, 4):
                assert np.trace(np.linalg.matrix_power(E, k)) == pytest.approx(
                    np.trace(np.linalg.matrix_power(tau, k)), abs=1e-10)


@pytest.mark.parametrize("model", ["complex", "real"])
def test_entanglement_observable_matches_the_dense_reference(model):
    rng = np.random.default_rng(4)
    if model == "complex":
        h1 = _h1()
        tensors, labels = cf.exact_mps(cf.random_sector_state(L, *NELEC, rng), L, *NELEC)
    else:  # a real trial and real walkers: the real code path (no complex dtype anywhere)
        from tests.helpers import hubbard_fock as hf

        h1 = square_hopping_matrix(LX, LY, 1.0, "open", "periodic")
        _, psi = hf.ground_state(h1, 4.0, *NELEC)
        tensors, labels = hf.exact_mps_from_sector_state(psi, L, *NELEC)
    trial = make_mps_trial(tensors, labels, nelec=NELEC)
    assert trial.is_complex == (model == "complex")
    ham = _ham(h1)
    ops = make_mps_meas_ops_hubbard(_plan(trial), entanglement=EntanglementSpec(CUTS))
    ctx = ops.build_meas_ctx(ham, trial)
    assert ctx.entanglement_spec == EntanglementSpec(CUTS) and ctx.two_point_spec is None and ctx.pairing_key is None
    layout = entanglement_layout(ctx.measurement)
    trial_labels = trial.charge_arrays()
    walkers = _walkers(rng, n=3, real=model == "real")
    values = []
    for wa, wb in walkers:
        value = np.asarray(ops.observables["entanglement"]((jnp.asarray(wa), jnp.asarray(wb)), ham, ctx, trial))
        assert value.shape == (2, sum(int(np.sum(sizes**2)) for _, sizes, _ in layout))
        values.append(value)
        found = ent.split_cuts(value[0] + 1j * value[1], [(keys, sizes) for keys, sizes, _ in layout])
        walker, _ = cf.exact_mps(cf.sd_vector(wa, wb), L, *NELEC)
        for c, blocks in zip(CUTS, found):
            E = ent.mixed_cut_matrix_dense(walker, list(trial.tensors), c)
            groups = ent.sector_index(trial_labels[c])
            assert sum(np.trace(M) for M in blocks.values()) == pytest.approx(1.0, abs=1e-10)
            for label, M in blocks.items():
                idx = groups[label]
                np.testing.assert_allclose(M, E[np.ix_(idx, idx)], atol=1e-10)
            covered = np.concatenate([groups[label] for label in blocks])
            # the trial labels no walker label reaches carry nothing (exact walkers: none is missed here)
            missing = np.setdiff1d(np.arange(E.shape[0]), covered)
            assert np.abs(E[np.ix_(missing, missing)]).max(initial=0.0) < 1e-10
    # the batched form (the MPS block's) gives the per-walker values
    fns = entanglement_fns(ctx.measurement)
    ca = jnp.asarray(np.stack([w[0] for w in walkers]))
    cb = jnp.asarray(np.stack([w[1] for w in walkers]))
    np.testing.assert_allclose(np.asarray(fns.batch(ca, cb, ctx.measurement.data())), np.stack(values), atol=1e-10)


def test_complex_measurement_plan_measures_exactly():
    """Walkers propagated at a truncated bond and measured with a separate measurement plan (QmcParamsMps.
    measure_channel_chi, run_mps_cpmc.py --measure-chi) in a complex run: at an exact measurement bond the local energy
    and the entanglement observable are the Fock-space ones."""
    from trot.core.ops import k_energy
    from trot.core.system import System
    from trot.gmps.driver import make_mps_cpmc_ops
    from trot.prop.types import QmcParamsMps

    rng = np.random.default_rng(8)
    h1 = _h1()
    T = cf.random_sector_state(L, *NELEC, rng)
    trial = _trial(T)
    T = cf.mps_vector(trial.tensors)
    ham = _ham(h1)
    params = QmcParamsMps(dt=0.05, n_walkers=4, n_prop_steps=2, n_eql_blocks=1, n_blocks=2, seed=3,
                          auto_n_chunks=False, n_chunks=1, orbital_plan="maximal", walker_channel_chi=2,
                          measure_channel_chi=64)
    ops = make_mps_cpmc_ops(ham, trial, System(norb=L, nelec=NELEC, walker_kind="unrestricted"), params,
                            entanglement=EntanglementSpec(CUTS))
    ctx = ops.meas_ops.build_meas_ctx(ham, trial)
    assert ctx.measure is not None and ctx.measurement.entanglement_spec == EntanglementSpec(CUTS)
    layouts = [(keys, sizes) for keys, sizes, _ in entanglement_layout(ctx.measurement)]
    H = cf.hamiltonian(h1, 4.0)
    for wa, wb in _walkers(rng, n=2):
        walker = (jnp.asarray(wa), jnp.asarray(wb))
        W = cf.sd_vector(wa, wb)
        energy = complex(np.asarray(ops.meas_ops.kernels[k_energy](walker, ham, ctx, trial)))
        assert energy == pytest.approx(cf.mixed(T, W, H), abs=1e-9)
        value = np.asarray(ops.meas_ops.observables["entanglement"](walker, ham, ctx, trial))
        exact_walker, _ = cf.exact_mps(W, L, *NELEC)
        for c, blocks in zip(CUTS, ent.split_cuts(value[0] + 1j * value[1], layouts)):
            E = ent.mixed_cut_matrix_dense(exact_walker, list(trial.tensors), c)
            groups = ent.sector_index(trial.charge_arrays()[c])
            for label, M in blocks.items():
                np.testing.assert_allclose(M, E[np.ix_(groups[label], groups[label])], atol=1e-9)


@pytest.mark.parametrize("regauge", [False, True])
def test_mixed_and_extrapolated_spectra_match_the_fock_space(regauge):
    """cut_spectra of a weighted walker mean: the Hermitian part of the mixed RDM and 2 mixed - trial in the trial's
    left span, against the projected Fock-space matrices; the walkers' blocks from the engine."""
    rng = np.random.default_rng(5)
    T = cf.random_sector_state(L, *NELEC, rng)
    tensors, labels = cf.exact_mps(T, L, *NELEC)
    if regauge:
        tensors = _regauge(tensors, labels, rng)
    trial = make_mps_trial(tensors, labels, nelec=NELEC)
    T = cf.mps_vector(trial.tensors)  # make_mps_trial normalises
    ham = _ham(_h1())
    ops = make_mps_meas_ops_hubbard(_plan(trial), entanglement=EntanglementSpec(CUTS))
    ctx = ops.build_meas_ctx(ham, trial)
    layouts = [(keys, sizes) for keys, sizes, _ in entanglement_layout(ctx.measurement)]
    walkers = _walkers(rng, n=4)
    weights = rng.uniform(0.5, 1.5, len(walkers))
    vectors = np.stack([np.asarray(ops.observables["entanglement"]((jnp.asarray(a), jnp.asarray(b)), ham, ctx, trial))
                        for a, b in walkers])
    mean = np.tensordot(weights, vectors[:, 0] + 1j * vectors[:, 1], axes=1) / weights.sum()
    grams, norm = ent.cut_grams([np.asarray(A) for A in trial.tensors], trial.charge_arrays(), CUTS)
    fock_walkers = [cf.sd_vector(a, b) for a, b in walkers]
    for c, mixed in zip(CUTS, ent.split_cuts(mean, layouts)):
        spectra = ent.cut_spectra(grams[c], norm, mixed)
        assert spectra["uncovered"] == 0.0
        Q = _left_span(T, c)
        tau = _fock_mixed(T, fock_walkers, weights, c)
        rho_t = Q.conj().T @ _split(T, c) @ _split(T, c).conj().T @ Q / np.vdot(T, T).real
        hermitian = Q.conj().T @ (0.5 * (tau + tau.conj().T)) @ Q
        np.testing.assert_allclose(np.sort(spectra["trial"][1]), np.linalg.eigvalsh(rho_t), atol=1e-10)
        np.testing.assert_allclose(np.sort(spectra["mixed"][1]), np.linalg.eigvalsh(hermitian), atol=1e-10)
        np.testing.assert_allclose(np.sort(spectra["extrapolated"][1]), np.linalg.eigvalsh(2 * hermitian - rho_t),
                                   atol=1e-10)
        assert np.sum(spectra["mixed"][1]) == pytest.approx(1.0, abs=1e-10)


def test_uncovered_sectors_take_the_trial_blocks():
    rng = np.random.default_rng(6)
    tensors, labels = cf.exact_mps(cf.random_sector_state(L, *NELEC, rng), L, *NELEC)
    grams, norm = ent.cut_grams(tensors, labels, (3,))
    trial = ent.cut_spectra(grams[3], norm)["trial"]
    # a "mixed" estimate equal to the trial everywhere but one sector, which is left out
    sectors = sorted(grams[3])
    mixed = {}
    for label in sectors[1:]:
        _, GL, GR = grams[3][label]
        mixed[label] = GL @ GR.T / norm  # E_T / <T|T>: the trial's own mixed matrix
    spectra = ent.cut_spectra(grams[3], norm, mixed)
    left_out = np.all(trial[0] == sectors[0], axis=1)
    assert spectra["uncovered"] == pytest.approx(trial[1][left_out].sum())
    for kind in ("mixed", "extrapolated"):
        np.testing.assert_allclose(np.sort(spectra[kind][1]), np.sort(trial[1]), atol=1e-12)


def test_analyse_means_jackknife_and_the_final_block():
    rng = np.random.default_rng(7)
    tensors, labels = cf.exact_mps(cf.random_sector_state(L, *NELEC, rng), L, *NELEC)
    grams, norm = ent.cut_grams(tensors, labels, (3,))
    sectors = sorted(grams[3])
    layout = (np.asarray(sectors), np.asarray([len(grams[3][s][0]) for s in sectors]))
    trial_vector = np.concatenate([(GL @ GR.T / norm).ravel() for s in sectors for _, GL, GR in [grams[3][s]]])
    blocks = np.stack([np.stack([trial_vector.real, trial_vector.imag])] * 6)
    weights = np.ones(6)
    out = ent.analyse(blocks, weights, [3], [layout], grams, norm, bin_size=2)[3]
    s_trial = out["entropy"]["trial"][0]
    for kind in ("mixed", "extrapolated"):
        assert out["entropy"][kind][0] == pytest.approx(s_trial, abs=1e-12)
        assert out["error"][kind][0] == pytest.approx(0.0, abs=1e-12)
        assert out["final_entropy"][kind][0] == pytest.approx(s_trial, abs=1e-12)
    arrays = ent.pack([3], [layout], grams, norm)
    cuts, layouts, back, norm_back = ent.unpack(arrays)
    assert cuts == [3] and norm_back == pytest.approx(norm)
    for label, (_, GL, GR) in back[3].items():
        np.testing.assert_allclose(GL, grams[3][label][1])
        np.testing.assert_allclose(GR, grams[3][label][2])


# ---------------------------------------------------------------------------------------------
# run_mps_cpmc.py and hofstadter_observables.py
# ---------------------------------------------------------------------------------------------


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_observables_writer_keeps_the_blocks_so_far(tmp_path):
    """run_mps_cpmc.py --observables-every: after every 2nd block (not the last) the file holds the blocks so far, in
    the final file's format (hofstadter_observables.load drops the equilibration and the leading nan)."""
    from trot.gmps import run_mps_cpmc

    path = tmp_path / "run_observables.npz"
    kwargs = dict(h1=np.eye(L), u=4.0, nelec=NELEC, two_point_range=0, trial_file=None, extra=dict(note=1))
    record = run_mps_cpmc.observables_writer(str(path), ("spin_density",), 1, 2, 5, kwargs)
    for b in range(5):
        assert record(-1.0 - b, 10.0 + b, np.full((2, L), float(b))) == 0
        if b == 0:
            assert not path.exists()
    with np.load(path) as data:  # written after blocks 2 and 4; block 5 is the run's end, which writes the full file
        assert int(data["partial_blocks"]) == 4 and int(data["note"]) == 1
        assert data["block_spin_density"].shape == (4, 2, L) and np.isnan(data["block_energies"][0])
        np.testing.assert_allclose(data["block_energies"][1:], [-1.0, -2.0, -3.0, -4.0])
    observables = _load_module("hofstadter_observables", HOFSTADTER / "hofstadter_observables.py")
    data = observables.load(path)
    np.testing.assert_allclose(data["weights"], [11.0, 12.0, 13.0])
    np.testing.assert_allclose(data["block_spin_density"][:, 0, 0], [1.0, 2.0, 3.0])


def test_run_mps_cpmc_measures_the_entanglement(tmp_path):
    """The exact trial of the cylinder: the observable in the file (traces 1 per block), the trial entropy at the
    default cut (one ring) is the ground state's Schmidt entropy, and hofstadter_observables.py's summary and
    es_*.npz files (the format plot_entanglement_spectrum.py reads)."""
    from trot.gmps import run_mps_cpmc

    h1, u = _h1(), 4.0
    e0, psi = cf.ground_state(h1, u, *NELEC)
    trial = _trial(psi)
    G = cf.one_body_mixed(psi, psi, L)
    path = save_trial_file(tmp_path / "exact.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u,
                           nelec=NELEC, energy=e0, meta=dict(Lx=LX, Ly=LY),
                           expectations=dict(one_body=G, spin_density=np.real(np.stack([np.diag(G[0]),
                                                                                        np.diag(G[1])]))))
    out = tmp_path / "run"
    record = run_mps_cpmc.main(["--trial-file", str(path), "--trial-chi", "16", "--chi-w", "0", "--walkers", "8",
                                "--eql", "1", "--blocks", "6", "--steps", "3", "--dt", "0.05",
                                "--orbital-plan", "maximal", "--n-chunks", "1", "--observables", "entanglement",
                                "spin_density", "--observables-every", "2", "--compile-cache", "", "--out", str(out)])
    assert record["entanglement_cuts"] == [3]
    with np.load(record["observables_file"]) as final:  # the end's complete file replaced the partial ones
        assert "partial_blocks" not in final.files and len(final["block_entanglement"]) == 7
    observables = _load_module("hofstadter_observables", HOFSTADTER / "hofstadter_observables.py")
    data = observables.load(record["observables_file"])
    cuts, layouts, grams, norm = data["entanglement"]
    assert cuts == [3]
    for block in data["block_entanglement"]:
        (mixed,) = ent.split_cuts(block[0] + 1j * block[1], layouts)
        assert sum(np.trace(M) for M in mixed.values()) == pytest.approx(1.0, abs=1e-9)
    s = np.linalg.svd(_split(psi, 3), compute_uv=False) ** 2
    s = s[s > 1e-300]
    summary = observables.summarize(data, LY, bin_size=2)
    assert summary["S_vN_cut3_trial"][0] == pytest.approx(-(s * np.log(s)).sum(), abs=1e-10)
    for kind in ("mixed", "extrapolated", "final_mixed", "final_extrapolated"):
        assert np.isfinite(summary[f"S_vN_cut3_{kind}"][0]) and np.isfinite(summary[f"S_2_cut3_{kind}"][0])
    assert np.isfinite(summary["S_vN_cut3_mixed"][1])  # 3 bins of 2 blocks: a jackknife error
    written = observables.write_spectra(data, record["observables_file"], LY, 2, tmp_path / "es")
    assert len(written) == 5
    with np.load(written[0]) as es:
        assert [int(x) for x in es["cuts"]] == [1] and int(es["Ly"]) == LY
        for key in ("eps_1", "N_1", "dN_1", "twoS_1", "K_1", "entropy_1"):
            assert key in es.files
        assert float(es["entropy_1"]) == pytest.approx(summary["S_vN_cut3_trial"][0], abs=1e-10)
