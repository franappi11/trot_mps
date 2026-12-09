"""Complex (Peierls-phase) MPS-CPMC: the pi/2-flux triangular Hofstadter-Hubbard cylinder and everything it needs.

Every reference comes from tests/helpers/complex_fock.py (explicit sparse fermion operators on the 4^L Fock space),
from trot's GHF CPMC (complex-ready), from the real code path, or from a symmetry (a gauge transformation), never
from the MPS code under test. The small model is the YC3 x 2 cylinder (6 sites) with pi/2 flux per triangle, a
threaded spin flux (a per-spin h1) and a per-site U where noted, (N_up, N_dn) = (3, 2).

1. lattice: Hermitian h1, pi/2 through every triangle, invariance under y -> y + 1, threaded holonomies.
2. conversion: complex determinants to MPS exactly (host), the device circuit against the host, real input unchanged.
3. overlaps, local energies (blocked, dense, block-form H|trial>) and the Hermitian MPO against the Fock space;
   the U = 0 free-fermion trial has zero variance for any walker; one_rdm and the rdm1 convention.
4. observables: spin_density, szsz, one_body and spsm (and their dense reference) against Fock mixed estimators; a
   spin-rotated complex trial used as it is (particle-number labels): its energies and observables, every kernel.
5. propagation: the phaseless rule; a real model run in complex dtype equals the real run; a gauge transformation
   leaves a run unchanged; trot's complex GHF CPMC and the SD-as-MPS run agree block for block; the exact trial has
   zero variance under propagation (per-spin h1, per-site U).
6. trial files and run_mps_cpmc.py --trial-file with observables, and hofstadter_observables on its output; the same
   with --trial-rotation 90 --rotated-trial as_is.
7. block2 (skipped without it): a SZ|CPX DMRG of the cylinder exported by from_block2_mps is the Fock ground state.
8. the better-trial options of notes/trial_fidelity_and_symmetry.md Section 11 (block2).
9. Section 12, reference-free optimisation at the trial bond: the SU(2) spin terms (S^2, F_S at a cut), the
   imaginary-time filter against expm(-tau H), the filtered fixed point and the cut-spin reward at a small bond, its
   bounded windowed form (local weights, the Fock space's spin correlations, the options), the state-averaged root
   extraction, trial_compare.py --split-only.
"""

from trot import config

config.configure_once()

import importlib.util
import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from tests.helpers import complex_fock as cf
from trot.core.system import System
from trot.driver import run_qmc
from trot.gmps import engine
from trot.gmps import entanglement as ent
from trot.gmps.driver import make_mps_cpmc_ops, prepare_mps_cpmc, run_prepared
from trot.gmps.trial_files import save_trial_file
from trot.gmps.utils import channel_angles, channel_to_gmps, make_orbital_plan, sd_to_gmps
from trot.ham.hubbard import (
    HamHubbard,
    cylinder_u_ramp,
    ring_holonomy,
    ring_translation,
    square_hopping_matrix,
    triangle_fluxes,
    triangular_cylinder_triangles,
    triangular_flux_cylinder,
)
from trot.meas.ghf import make_ghf_meas_ops_hubbard
from trot.meas.mps import TwoPointSpec, apply_mpo, hubbard_mpo_from_h1, make_mps_meas_ops_hubbard
from trot.prop import blocks, cpmc
from trot.prop.hubbard_cpmc_ops import _build_hs_constant, _build_prop_ctx
from trot.prop.types import QmcParamsMps
from trot.trial.ghf import GhfTrial, make_ghf_trial_ops
from trot.trial.mps import (
    conj_sites,
    make_mps_trial,
    make_walker_plan_from_reference,
    mps_trial_from_sd,
    natural_orbitals,
    one_rdm,
)

LX, LY = 2, 3
L = LX * LY
NELEC = (3, 2)
U = 4.0
PHI = 0.4  # threaded spin flux: up +PHI, down -PHI
HERE = Path(__file__).resolve().parent
HOFSTADTER = HERE.parent / "trot" / "gmps" / "hofstadter"


# ---------------------------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------------------------


def _h1(spin_flux=False):
    if spin_flux:
        return triangular_flux_cylinder(LX, LY, phi_up=PHI, phi_dn=-PHI)
    return triangular_flux_cylinder(LX, LY)


def _u(per_site=False):
    return cylinder_u_ramp(LX, LY, 3.0, 5.0) if per_site else U


def _ham(h1, u):
    return HamHubbard(h1=jnp.asarray(h1), u=u if np.ndim(u) == 0 else jnp.asarray(u))


def _system():
    return System(norb=L, nelec=NELEC, walker_kind="unrestricted")


def _random_walkers(rng, n=4):
    """Random complex determinants, every other one not orthonormal."""
    out = []
    for k in range(n):
        wa, wb = cf.random_unitary_columns(L, NELEC[0], rng), cf.random_unitary_columns(L, NELEC[1], rng)
        if k % 2:
            wa = wa @ (np.eye(NELEC[0]) + 0.3 * (rng.standard_normal((NELEC[0],) * 2) + 1j * rng.standard_normal(
                (NELEC[0],) * 2)))
            wb = wb @ (np.eye(NELEC[1]) + 0.3 * rng.standard_normal((NELEC[1],) * 2))
        out.append((wa, wb))
    return out


def _trial_from_vector(vector):
    return make_mps_trial(*cf.exact_mps(vector, L, *NELEC), nelec=NELEC)


def _exact_trial(h1, u):
    e0, psi = cf.ground_state(h1, u, *NELEC)
    return e0, psi, _trial_from_vector(psi)


def _exact_plan(trial):
    rdm1 = np.asarray(trial.rdm1)
    reference = tuple(natural_orbitals(rdm1[s], n)[0] for s, n in enumerate(NELEC))
    return make_walker_plan_from_reference(*reference, orbital_plan="maximal", walker_channel_chi=None)


def _params(**overrides):
    values = dict(dt=0.05, n_walkers=8, n_prop_steps=4, n_eql_blocks=1, n_blocks=4, seed=7, auto_n_chunks=False,
                  n_chunks=1, orbital_plan="maximal", walker_channel_chi=None, weight_floor=1e-3)
    values.update(overrides)
    return QmcParamsMps(**values)


def _gauge(h1, tensors, chi):
    """h1' = Lambda h1 Lambda^dagger and the trial times exp(i sum_i chi_i n_i): the same physics, other phases."""
    phase = np.exp(1j * chi)
    h1 = np.asarray(h1)
    h1g = phase[:, None] * h1 * phase.conj()[None, :] if h1.ndim == 2 else phase[None, :, None] * h1 * \
        phase.conj()[None, None, :]
    n_local = np.array([0, 1, 1, 2])
    gauged = [np.asarray(A) * np.exp(1j * chi[i] * n_local)[None, :, None] for i, A in enumerate(tensors)]
    return h1g, gauged


# ---------------------------------------------------------------------------------------------
# 1. Lattice
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("Lx, Ly", [(4, 3), (3, 5), (2, 4), (5, 7)])
def test_flux_cylinder_is_hermitian_with_pi_half_per_triangle_and_y_invariant(Lx, Ly):
    h1 = triangular_flux_cylinder(Lx, Ly)
    n = Lx * Ly
    assert np.iscomplexobj(h1) and h1.shape == (n, n)
    np.testing.assert_array_equal(h1, h1.conj().T)
    triangles = triangular_cylinder_triangles(Lx, Ly)
    assert len(triangles) == 2 * (Lx - 1) * Ly
    np.testing.assert_allclose(np.exp(1j * triangle_fluxes(h1, triangles)), np.exp(0.5j * np.pi), atol=1e-12)
    P = ring_translation(Lx, Ly)
    np.testing.assert_allclose(P @ h1 @ P.T, h1, atol=1e-12)
    np.testing.assert_allclose(np.abs(h1[h1 != 0]), 1.0, atol=1e-12)  # |t| = 1 on every bond
    degree = (np.abs(h1) > 0).sum(axis=1).reshape(Lx, Ly)
    assert np.all(degree[1:-1] == 6) and np.all(degree[[0, -1]] == 4)  # triangular lattice, open ends


@pytest.mark.parametrize("Lx, Ly", [(3, 3), (4, 5)])
def test_threaded_flux_sets_the_holonomy_per_spin(Lx, Ly):
    charge = triangular_flux_cylinder(Lx, Ly, phi_up=0.3)
    assert charge.ndim == 2
    spin = triangular_flux_cylinder(Lx, Ly, phi_up=0.3, phi_dn=-0.3)
    assert spin.shape == (2, Lx * Ly, Lx * Ly)
    for h1, phi in ((charge, 0.3), (spin[0], 0.3), (spin[1], -0.3)):
        for x in range(Lx):  # around ring x: phi + 2 Ly (pi/2) x
            np.testing.assert_allclose(np.exp(1j * ring_holonomy(h1, Lx, Ly, x)),
                                       np.exp(1j * (phi + np.pi * Ly * x)), atol=1e-12)
        np.testing.assert_allclose(np.exp(1j * triangle_fluxes(h1, triangular_cylinder_triangles(Lx, Ly))),
                                   np.exp(0.5j * np.pi), atol=1e-12)  # the threaded flux crosses no triangle
    other = triangular_flux_cylinder(Lx, Ly, flux=0.37)
    np.testing.assert_allclose(np.exp(1j * triangle_fluxes(other, triangular_cylinder_triangles(Lx, Ly))),
                               np.exp(0.37j), atol=1e-12)
    np.testing.assert_allclose(cylinder_u_ramp(3, 2, 6.0, 12.0), [6, 6, 9, 9, 12, 12])


def test_prop_ctx_per_spin_and_per_site():
    """exp(-dt h1/2) per spin block and the HS factors per site, each the scalar construction."""
    h1, u = _h1(spin_flux=True), _u(per_site=True)
    ctx = _build_prop_ctx(_ham(h1, u), 0.05)
    assert ctx.exp_h1_half.shape == (2, L, L) and ctx.hs_constant.shape == (L, 2, 2)
    for s in (0, 1):
        np.testing.assert_allclose(np.asarray(ctx.exp_h1_half[s]), scipy.linalg.expm(-0.025 * h1[s]), atol=1e-13)
    for i in range(L):
        np.testing.assert_allclose(np.asarray(ctx.hs_constant[i]),
                                   np.asarray(_build_hs_constant(jnp.asarray(u[i]), jnp.asarray(0.05))), rtol=1e-14)


# ---------------------------------------------------------------------------------------------
# 2. Conversion
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["rank_exact", "maximal", "adaptive"])
@pytest.mark.parametrize("orthonormal", [True, False])
def test_complex_determinant_to_mps_is_exact(mode, orthonormal):
    rng = np.random.default_rng(3)
    Ca, Cb = cf.random_unitary_columns(L, 3, rng), cf.random_unitary_columns(L, 2, rng)
    if not orthonormal:
        Ca = Ca @ (np.eye(3) + 0.3 * (rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))))
    gmps = sd_to_gmps(Ca, Cb, mode=mode)
    assert any(np.iscomplexobj(np.asarray(A)) for A in gmps.tensors) and isinstance(gmps.prefactor, complex)
    got = gmps.prefactor * cf.mps_vector([np.asarray(A) for A in gmps.tensors])
    np.testing.assert_allclose(got, cf.sd_vector(Ca, Cb), rtol=0, atol=1e-12)


def test_real_orbitals_keep_the_real_gates():
    """Real orbitals: angles (not complex (c, s) pairs) and the same state as the complex-cast orbitals."""
    rng = np.random.default_rng(4)
    C = np.linalg.qr(rng.standard_normal((L, 3)))[0]
    plan = make_orbital_plan(C, "maximal")
    angles, _ = channel_angles(C, plan, xp=np)
    assert angles and all(not isinstance(gate, tuple) and np.isrealobj(gate) for _, gate in angles)
    real, cplx = channel_to_gmps(C, mode="maximal"), channel_to_gmps(C.astype(complex), mode="maximal")
    assert isinstance(real.prefactor, float) and isinstance(cplx.prefactor, complex)
    np.testing.assert_allclose(cplx.prefactor * cf.mps_vector([np.asarray(A) for A in cplx.tensors]),
                               real.prefactor * cf.mps_vector([np.asarray(A) for A in real.tensors]), atol=1e-13)


@pytest.mark.parametrize("orbital_plan", ["maximal", "adaptive"])
def test_device_conversion_and_overlaps_of_complex_walkers(orbital_plan):
    """The engine's compiled conversion matches channel_mps on the host (self-check) and its overlaps are the Fock
    <T|W>, for a random complex trial and random complex walkers."""
    rng = np.random.default_rng(5)
    T = cf.random_sector_state(L, *NELEC, rng)
    trial = _trial_from_vector(T)
    assert trial.is_complex
    T = cf.mps_vector(trial.tensors)  # normalised by make_mps_trial
    rdm1 = np.asarray(trial.rdm1)
    reference = tuple(natural_orbitals(rdm1[s], n)[0] for s, n in enumerate(NELEC))
    plan = make_walker_plan_from_reference(*reference, orbital_plan=orbital_plan, walker_channel_chi=None)
    kernels = engine.kernels_for(plan, trial.charges, energy=None)
    data = engine.DeviceData(engine.plan_blocks(conj_sites(trial.tensors), kernels.overlap_plan), (), (), None, None)
    for wa, wb in _random_walkers(rng):
        probe = kernels.jit_probe(jnp.asarray(wa), jnp.asarray(wb), data)
        errors = engine.conversion_self_check(kernels, plan.orbital_plans, plan.bond_plans, probe)
        assert max(errors) < 1e-10, errors
        want = np.vdot(T, cf.sd_vector(wa, wb))
        if orbital_plan == "maximal":  # exact for every walker; adaptive is exact for the reference only
            np.testing.assert_allclose(complex(probe["overlap"]), want, rtol=1e-10)
    ca = jnp.asarray(np.stack([w[0] for w in _random_walkers(rng)]))
    cb = jnp.asarray(np.stack([w[1] for w in _random_walkers(np.random.default_rng(5))]))
    batch = jax.jit(kernels.overlaps)(ca, cb, data)
    for k in range(len(ca)):
        np.testing.assert_allclose(complex(batch[k]), complex(kernels.overlap_one(ca[k], cb[k], data)), rtol=1e-10)


# ---------------------------------------------------------------------------------------------
# 3. Overlaps, local energies, MPO, one_rdm
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("spin_flux, per_site", [(False, False), (True, True)])
def test_hermitian_mpo_acts_as_the_complex_hamiltonian(spin_flux, per_site):
    h1, u = _h1(spin_flux), _u(per_site)
    W = hubbard_mpo_from_h1(h1, u)
    assert np.iscomplexobj(W)
    H = cf.hamiltonian(h1, u)
    rng = np.random.default_rng(6)
    for _ in range(3):
        bonds = [1, *rng.integers(2, 4, L - 1), 1]
        tensors = [rng.standard_normal((bonds[i], 4, bonds[i + 1])) + 1j * rng.standard_normal((bonds[i], 4,
                                                                                                bonds[i + 1]))
                   for i in range(L)]
        want = H @ cf.mps_vector(tensors)
        np.testing.assert_allclose(cf.mps_vector(apply_mpo(W, tensors)), want, rtol=0, atol=1e-11 * np.abs(want).max())


@pytest.mark.parametrize("kernel", ["blocked", "dense", "block-form"])
@pytest.mark.parametrize("spin_flux, per_site", [(False, False), (True, True)])
def test_complex_local_energies_match_the_fock_space(kernel, spin_flux, per_site):
    """<T|H|W>/<T|W> for a random complex trial (the exact ground state too: then E0 for every walker)."""
    from trot.gmps import trials

    h1, u = _h1(spin_flux), _u(per_site)
    H, ham = cf.hamiltonian(h1, u), _ham(h1, u)
    rng = np.random.default_rng(7)
    e0, _, exact = _exact_trial(h1, u)
    for trial, is_exact in ((_trial_from_vector(cf.random_sector_state(L, *NELEC, rng)), False), (exact, True)):
        T = cf.mps_vector(trial.tensors)
        plan = _exact_plan(trial)
        htrial = None
        if kernel == "block-form":
            (blocks_, labels), info = trials.load_or_make_htrial(None, h1, u, list(trial.tensors),
                                                                  trial.charge_arrays(), None)
            htrial = (blocks_, labels, info["trial_energy"])
            np.testing.assert_allclose(info["trial_energy"], cf.mixed(T, T, H).real, atol=1e-11)
        ops = make_mps_meas_ops_hubbard(plan, energy_kernel="dense" if kernel == "dense" else "blocked",
                                        htrial=htrial)
        ctx = ops.build_meas_ctx(ham, trial)
        np.testing.assert_allclose(ctx.trial_energy, cf.mixed(T, T, H).real, atol=1e-11)
        for wa, wb in _random_walkers(rng):
            got = complex(ops.kernels["energy"]((jnp.asarray(wa), jnp.asarray(wb)), ham, ctx, trial))
            want = e0 if is_exact else cf.mixed(T, cf.sd_vector(wa, wb), H)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


def test_free_fermion_trial_has_zero_variance_for_any_walker():
    """U = 0 with the free-fermion determinant (complex orbitals, per spin) as the trial: <T|H = E0 <T|."""
    h1 = _h1(spin_flux=True)
    eps = [np.linalg.eigh(h1[s]) for s in (0, 1)]
    Ca, Cb = eps[0][1][:, :NELEC[0]], eps[1][1][:, :NELEC[1]]
    e0 = eps[0][0][:NELEC[0]].sum() + eps[1][0][:NELEC[1]].sum()
    trial = mps_trial_from_sd(Ca, Cb)
    ham = _ham(h1, 0.0)
    ops = make_mps_meas_ops_hubbard(_exact_plan(trial))
    ctx = ops.build_meas_ctx(ham, trial)
    np.testing.assert_allclose(ctx.trial_energy, e0, atol=1e-11)
    for wa, wb in _random_walkers(np.random.default_rng(8), n=6):
        got = complex(ops.kernels["energy"]((jnp.asarray(wa), jnp.asarray(wb)), ham, ctx, trial))
        np.testing.assert_allclose(got, e0, rtol=0, atol=1e-10)


def test_one_rdm_of_a_complex_mps_and_the_rdm1_convention():
    rng = np.random.default_rng(9)
    T = cf.random_sector_state(L, *NELEC, rng)
    trial = _trial_from_vector(T)
    T = cf.mps_vector(trial.tensors)
    gamma = np.stack(one_rdm(trial.tensors))
    want = cf.one_body_mixed(T, T, L)  # <c+_i c_j>
    np.testing.assert_allclose(gamma, want, atol=1e-12)
    np.testing.assert_allclose(np.asarray(trial.rdm1), np.swapaxes(want, 1, 2), atol=1e-12)  # trot's P = gamma^T
    Ca, Cb = cf.random_unitary_columns(L, 3, rng), cf.random_unitary_columns(L, 2, rng)
    sd = mps_trial_from_sd(Ca, Cb)
    for s, C in enumerate((Ca, Cb)):  # natural orbitals of an SD trial's rdm1 span its orbitals
        P = np.asarray(sd.rdm1[s])
        np.testing.assert_allclose(P, C @ C.conj().T, atol=1e-12)
        nat = natural_orbitals(P, C.shape[1])[0]
        np.testing.assert_allclose(nat @ nat.conj().T, C @ C.conj().T, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# 4. Observables
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("max_range", [0, 2])
def test_mixed_observables_match_the_fock_space(max_range):
    h1, u = _h1(spin_flux=True), U
    ham = _ham(h1, u)
    rng = np.random.default_rng(10)
    trial = _trial_from_vector(cf.random_sector_state(L, *NELEC, rng))
    T = cf.mps_vector(trial.tensors)
    ops = make_mps_meas_ops_hubbard(_exact_plan(trial), two_point=TwoPointSpec(("one_body", "spsm"), max_range))
    ctx = ops.build_meas_ctx(ham, trial)
    near = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) <= (max_range or L)
    for wa, wb in _random_walkers(rng, n=3):
        walker = (jnp.asarray(wa), jnp.asarray(wb))
        W = cf.sd_vector(wa, wb)
        G = np.asarray(ops.observables["one_body"](walker, ham, ctx, trial))  # (2, 2, L, L) [spin, (Re, Im)]
        np.testing.assert_allclose(G[:, 0] + 1j * G[:, 1], cf.one_body_mixed(T, W, L) * near, atol=1e-10)
        M = np.asarray(ops.observables["spsm"](walker, ham, ctx, trial))  # (2, L, L) (Re, Im)
        np.testing.assert_allclose(M[0] + 1j * M[1], cf.spsm_mixed(T, W, L) * near, atol=1e-10)
        density = np.asarray(ops.observables["spin_density"](walker, ham, ctx, trial))
        np.testing.assert_allclose(density, cf.density_mixed(T, W, L).real, atol=1e-10)
        szsz = np.asarray(ops.observables["szsz"](walker, ham, ctx, trial))
        np.testing.assert_allclose(szsz, cf.szsz_mixed(T, W, L).real, atol=1e-10)


@pytest.mark.parametrize("kernel", ["blocked", "dense", "two_point"])
def test_a_rotated_complex_trial_matches_the_fock_space(kernel):
    """A complex trial rotated by 90 deg about y and used as it is (particle-number labels; trot.gmps.trials.make_trial
    as run_mps_cpmc.py --trial-file --trial-rotation 90 --rotated-trial as_is does): its tensors are the rotated Fock
    vector, its rdm1 the rotated one (complex), and the local energies (every kernel, the cylinder runs' two_point too)
    and mixed observables are those of the rotated vector, whose part in the walkers' sector is all the overlaps see.
    Charge flux only, so that H commutes with the spin rotation."""
    from trot.gmps import trials
    from trot.trial.mps import rotate_spin, spin_rotation_y

    h1, u = _h1(), _u(per_site=True)
    H, ham = cf.hamiltonian(h1, u), _ham(h1, u)
    rng = np.random.default_rng(13)
    base = _trial_from_vector(cf.random_sector_state(L, *NELEC, rng))
    trial, info = trials.make_trial(list(base.tensors), base.charge_arrays(), NELEC, rotation=90.0,
                                    rotated_trial="as_is", rdm1=np.asarray(base.rdm1))
    assert trial.is_complex and trial.label_width == 1
    assert info["rotated_trial"] == "as_is" and info["sector_weight"] is None
    T = cf.mps_vector(rotate_spin(list(base.tensors), spin_rotation_y(90.0)))
    T = T / np.linalg.norm(T)
    np.testing.assert_allclose(cf.mps_vector(trial.tensors), T, atol=1e-12)
    np.testing.assert_allclose(np.asarray(trial.rdm1), np.swapaxes(cf.one_body_mixed(T, T, L), 1, 2), atol=1e-12)
    two_point = None if kernel == "dense" else TwoPointSpec(("one_body", "spsm"), 0)  # dense: no two-point
    ops = make_mps_meas_ops_hubbard(_exact_plan(trial), energy_kernel=kernel, two_point=two_point)
    ctx = ops.build_meas_ctx(ham, trial)
    np.testing.assert_allclose(ctx.trial_energy, cf.mixed(T, T, H).real, atol=1e-10)
    for wa, wb in _random_walkers(rng, n=3):
        walker = (jnp.asarray(wa), jnp.asarray(wb))
        W = cf.sd_vector(wa, wb)
        got = complex(ops.kernels["energy"](walker, ham, ctx, trial))
        np.testing.assert_allclose(got, cf.mixed(T, W, H), rtol=0, atol=1e-9)
        if two_point is None:
            continue
        G = np.asarray(ops.observables["one_body"](walker, ham, ctx, trial))
        np.testing.assert_allclose(G[:, 0] + 1j * G[:, 1], cf.one_body_mixed(T, W, L), atol=1e-10)
        M = np.asarray(ops.observables["spsm"](walker, ham, ctx, trial))
        np.testing.assert_allclose(M[0] + 1j * M[1], cf.spsm_mixed(T, W, L), atol=1e-10)
        density = np.asarray(ops.observables["spin_density"](walker, ham, ctx, trial))
        np.testing.assert_allclose(density, cf.density_mixed(T, W, L).real, atol=1e-10)


def test_two_point_dense_reference_matches_the_fock_space():
    rng = np.random.default_rng(11)
    trial = _trial_from_vector(cf.random_sector_state(L, *NELEC, rng))
    T = cf.mps_vector(trial.tensors)
    wa, wb = _random_walkers(rng, n=1)[0]
    walker = [np.asarray(A) for A in sd_to_gmps(wa, wb, mode="maximal").tensors]
    got = np.asarray(engine.two_point_dense(walker, list(conj_sites(trial.tensors)), ("one_body", "spsm")))
    W = cf.sd_vector(wa, wb)
    np.testing.assert_allclose(got[:2], cf.one_body_mixed(T, W, L), atol=1e-10)
    np.testing.assert_allclose(got[2], cf.spsm_mixed(T, W, L), atol=1e-10)


# ---------------------------------------------------------------------------------------------
# 5. Propagation
# ---------------------------------------------------------------------------------------------


def test_constraint_is_the_sign_rule_for_real_ratios_and_phaseless_for_complex():
    real = jnp.asarray([-0.5, 0.0, 1e-9, 0.2, 1.5])
    np.testing.assert_array_equal(np.asarray(engine.constrain_ratio(real, 1e-8)),
                                  np.where(np.asarray(real) <= 1e-8, 0.0, np.asarray(real)))
    ratio = jnp.asarray([1.0 + 2.0j, -0.1 + 3.0j, 0.5 - 0.5j, 1e-10 + 1.0j])
    got = np.asarray(engine.constrain_ratio(ratio, 1e-8))
    assert np.isrealobj(got)
    np.testing.assert_allclose(got, [1.0, 0.0, 0.5, 0.0])  # |r| max(0, cos arg r) = max(0, Re r), floored
    np.testing.assert_allclose(np.asarray(cpmc._importance(ratio, 1e-8)), got)
    # a ratio that is not finite (0/0, x/0: a walker without overlap) kills the walker in both rules
    for bad in (jnp.asarray([np.nan, np.inf, -np.inf, 0.3]),
                jnp.asarray([complex(np.nan, 0.0), complex(1.0, np.inf), complex(np.inf, 0.0), 0.3 + 0.1j])):
        for rule in (engine.constrain_ratio, cpmc._importance):
            np.testing.assert_array_equal(np.asarray(rule(bad, 1e-8)), [0.0, 0.0, 0.0, 0.3])


def _noisy(trial, seed):
    rng = np.random.default_rng(seed)
    noise = lambda A: (rng.standard_normal(np.shape(A)) + (1j * rng.standard_normal(np.shape(A))
                                                            if np.iscomplexobj(A) else 0.0)) * (np.asarray(A) != 0)
    return make_mps_trial([np.asarray(A) + 0.05 * noise(A) for A in trial.tensors], trial.charge_arrays(),
                          nelec=NELEC)


def _mps_run(ham, trial, params, two_point=None, observable_names=()):
    run = prepare_mps_cpmc(sys=_system(), params=params, ham_data=ham, trial=trial, verbose=False,
                           two_point=two_point)
    return run, run_prepared(run, observable_names=observable_names)


def test_a_real_model_in_complex_dtype_reproduces_the_real_run():
    """Complex walkers and the phaseless rule on a real problem: the real run's blocks to rounding."""
    from tests.helpers import hubbard_fock as hf

    h1 = square_hopping_matrix(2, 3, 1.0, "periodic", "open")
    _, psi = hf.ground_state(h1, U, *NELEC)  # real
    exact = make_mps_trial(*hf.exact_mps_from_sector_state(psi, L, *NELEC), nelec=NELEC)
    real_trial = _noisy(exact, seed=1)
    assert not real_trial.is_complex
    complex_trial = make_mps_trial([np.asarray(A).astype(complex) for A in real_trial.tensors],
                                   real_trial.charge_arrays(), nelec=NELEC)
    assert complex_trial.is_complex
    params = _params()
    _, real = _mps_run(HamHubbard(h1=jnp.asarray(h1), u=U), real_trial, params)
    run, cplx = _mps_run(HamHubbard(h1=jnp.asarray(h1.astype(complex)), u=U), complex_trial, params)
    assert jnp.iscomplexobj(run.state.walkers[0]) and jnp.iscomplexobj(run.state.overlaps)
    assert np.ptp(np.asarray(real.block_energies)[1:]) > 1e-4, "the comparison needs a stochastic run"
    np.testing.assert_allclose(np.asarray(cplx.block_energies), np.asarray(real.block_energies), rtol=1e-9)
    np.testing.assert_allclose(np.asarray(cplx.block_weights), np.asarray(real.block_weights), rtol=1e-9)


def test_a_gauge_transformation_leaves_the_run_unchanged():
    h1, u = _h1(spin_flux=True), _u(per_site=True)
    _, _, exact = _exact_trial(h1, u)
    trial = _noisy(exact, seed=2)
    chi = np.random.default_rng(12).uniform(-np.pi, np.pi, L)
    h1g, gauged = _gauge(h1, trial.tensors, chi)
    trial_g = make_mps_trial(gauged, trial.charge_arrays(), nelec=NELEC)
    params = _params()
    _, a = _mps_run(_ham(h1, u), trial, params)
    _, b = _mps_run(_ham(h1g, u), trial_g, params)
    assert np.ptp(np.asarray(a.block_energies)[1:]) > 1e-4
    np.testing.assert_allclose(np.asarray(b.block_energies), np.asarray(a.block_energies), rtol=1e-8)
    np.testing.assert_allclose(np.asarray(b.block_weights), np.asarray(a.block_weights), rtol=1e-8)


@pytest.mark.parametrize("hs_channel", ["spin", "charge"])
@pytest.mark.parametrize("kernel", ["blocked", "dense"])
def test_complex_ghf_cpmc_and_sd_as_mps_cpmc_are_identical(kernel, hs_channel):
    """trot's CPMC with a complex GHF (block-diagonal) trial and the same determinant as an MPS trial agree block for
    block: complex walkers, the phaseless rule on both sides, a per-spin h1 and a per-site U; with either HS
    decomposition (the charge one's per-field scalar: trot's fast updates against the engine's fresh overlaps)."""
    h1, u = _h1(spin_flux=True), _u(per_site=True)
    ham, sys_ = _ham(h1, u), _system()
    stagger = np.diag((-1.0) ** np.arange(L))
    Ca = np.linalg.eigh(h1[0] + 0.5 * stagger)[1][:, :NELEC[0]]
    Cb = np.linalg.eigh(h1[1] - 0.5 * stagger)[1][:, :NELEC[1]]
    params = _params(n_eql_blocks=2, n_blocks=6, energy_kernel=kernel, hs_channel=hs_channel)
    ghf = GhfTrial(mo_coeff=jnp.asarray(scipy.linalg.block_diag(Ca, Cb)))
    trial_ops, meas_ops = make_ghf_trial_ops(sys_), make_ghf_meas_ops_hubbard(sys_)
    prop_ops = cpmc.make_prop_ops(ham, "unrestricted", trial_ops)
    sd = run_qmc(sys=sys_, params=params, ham_data=ham, trial_data=ghf, trial_ops=trial_ops, meas_ops=meas_ops,
                 prop_ops=prop_ops, prop_ctx=prop_ops.build_prop_ctx(ham, None, params), block_fn=blocks.block)
    trial = mps_trial_from_sd(Ca, Cb, rdm1=trial_ops.get_rdm1(ghf))
    ops = make_mps_cpmc_ops(ham, trial, sys_, params)
    mps = run_qmc(sys=sys_, params=params, ham_data=ham, trial_data=trial, trial_ops=ops.trial_ops,
                  meas_ops=ops.meas_ops, prop_ops=ops.prop_ops,
                  prop_ctx=ops.prop_ops.build_prop_ctx(ham, ops.trial_ops.get_rdm1(trial), params),
                  block_fn=blocks.block)
    e_sd, e_mps = np.asarray(sd.block_energies), np.asarray(mps.block_energies)
    assert np.ptp(e_sd[1:]) > 1e-3, "the comparison needs a stochastic run"
    np.testing.assert_allclose(e_mps, e_sd, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(mps.block_weights), np.asarray(sd.block_weights), rtol=1e-9)


LOCAL_N_UP, LOCAL_N_DN = np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])  # of p = n_up + 2 n_dn


@pytest.mark.parametrize("per_site", [False, True])
def test_hs_decompositions_average_to_the_interaction(per_site):
    """_build_hs_constant: half the sum over the two fields of the field sweep's diagonal (engine.hs_diagonal) on the
    four local states is exp(-dt u n_up n_dn) for the spin decomposition, and that times
    exp(-dt u_i / 2 + dt mean(u) n / 2) for the charge decomposition (over all sites a constant on fixed N), whose
    row factors are the same for both spins and, for a uniform u, all its factors have modulus 1."""
    dt = 0.05
    u = np.asarray(_u(per_site=True)) if per_site else U
    n_sites = L if per_site else 1
    us = np.broadcast_to(np.asarray(u, dtype=float), (n_sites,))
    n = LOCAL_N_UP + LOCAL_N_DN
    for channel in ("spin", "charge"):
        hs = np.asarray(_build_hs_constant(jnp.asarray(u), jnp.asarray(dt), channel))
        assert hs.shape == (((L,) if per_site else ()) + (2, 2 if channel == "spin" else 3))
        for i, h in enumerate(hs if per_site else hs[None]):
            got = 0.5 * np.asarray(engine.hs_diagonal(jnp.asarray(h))).sum(axis=0)
            want = np.exp(-dt * us[i] * LOCAL_N_UP * LOCAL_N_DN)
            if channel == "charge":
                want = want * np.exp(-dt * us[i] / 2 + dt * np.mean(u) * n / 2)
                np.testing.assert_array_equal(h[:, 0], h[:, 1])  # spin-symmetric fields
                if not per_site:
                    np.testing.assert_allclose(np.abs(h), 1.0, rtol=1e-14)
            np.testing.assert_allclose(got, want, rtol=1e-12)
    with pytest.raises(ValueError):
        _build_hs_constant(jnp.asarray(U), jnp.asarray(dt), "magnetic")


@pytest.mark.parametrize("channel", ["spin", "charge"])
def test_sampled_fields_average_to_the_interaction_propagator(channel):
    """engine.apply_fields over all 2^L field configurations, each with weight 2^-L, averages a determinant to
    exp(-dt V)|W> in Fock space (V = sum_i u_i n_i,up n_i,dn, per-site u), times the charge decomposition's constant
    exp(-dt sum_i u_i / 2 + dt mean(u) N / 2): its row factors and the scalar on the first orbital are the sampled
    propagator."""
    import itertools

    dt = 0.05
    u = np.asarray(_u(per_site=True))
    rng = np.random.default_rng(21)
    Ca, Cb = cf.random_unitary_columns(L, NELEC[0], rng), cf.random_unitary_columns(L, NELEC[1], rng)
    hs = _build_hs_constant(jnp.asarray(u), jnp.asarray(dt), channel)
    apply = jax.jit(lambda f: engine.apply_fields(jnp.asarray(Ca), jnp.asarray(Cb), hs, f))
    total = np.zeros(4**L, dtype=complex)
    for config in itertools.product((0, 1), repeat=L):
        a, b = apply(jnp.asarray(config))
        total += cf.sd_vector(np.asarray(a), np.asarray(b)) / 2**L
    occ = cf.occupations(L)
    V = sum(u[i] * occ[:, 2 * i] * occ[:, 2 * i + 1] for i in range(L))
    want = np.exp(-dt * V) * cf.sd_vector(Ca, Cb)
    if channel == "charge":
        want = want * np.exp(-dt * u.sum() / 2 + dt * u.mean() * sum(NELEC) / 2)
    np.testing.assert_allclose(total, want, rtol=0, atol=1e-12)


def _fock_sweep(T, Ca, Cb, hs, randoms, floor):
    """engine.field_sweep in Fock space: at each site the proposal of field f is <T|D_f|v>, D_f the site's diagonal
    (engine.hs_diagonal) on its local state, then the phaseless constraint, the sampling and the weight factor as
    the engine does. Returns the fields, the overlap before and after, the weight factor and the node count."""
    occ = cf.occupations(L)
    v = cf.sd_vector(Ca, Cb)
    overlap = before = np.vdot(T, v)
    fields, log_weight, nodes = [], 0.0, 0
    for i in range(L):
        diagonal = np.asarray(engine.hs_diagonal(jnp.asarray(hs[i] if hs.ndim == 3 else hs)))
        p = occ[:, 2 * i] + 2 * occ[:, 2 * i + 1]
        proposed = np.array([np.vdot(T, diagonal[f][p] * v) for f in (0, 1)])
        ratios = np.asarray(engine.constrain_ratio(jnp.asarray(proposed / overlap), floor))
        nodes += int(np.sum(ratios <= 0.0))
        probabilities = 0.5 * ratios
        norm = probabilities.sum()
        field = 0 if norm and randoms[i] < probabilities[0] / norm else 1
        v = diagonal[field][p] * v
        overlap = proposed[field]
        log_weight += np.log(norm) if norm else -np.inf
        fields.append(field)
    return np.array(fields), before, overlap, np.exp(log_weight), nodes


@pytest.mark.parametrize("channel, per_site", [("spin", True), ("charge", False), ("charge", True)])
def test_field_sweep_of_complex_walkers_matches_the_fock_sweep(channel, per_site):
    """kernels.step_batch's HS sweep (exact plan, random complex trial and walkers) against _fock_sweep: the walkers
    after the fields (engine.apply_fields of the Fock sweep's fields), the overlap before and after, the weight
    factor and the nodes; and the returned walkers' recomputed overlap (engine and Fock space) is the tracked one,
    so the charge decomposition's scalar is carried by the determinant."""
    rng = np.random.default_rng(31)
    T = cf.random_sector_state(L, *NELEC, rng)
    trial = _trial_from_vector(T)
    T = cf.mps_vector(trial.tensors)
    kernels = engine.kernels_for(_exact_plan(trial), trial.charges, energy=None)
    hs = _build_hs_constant(jnp.asarray(_u(per_site=per_site)), jnp.asarray(0.05), channel)
    data = engine.DeviceData(engine.plan_blocks(conj_sites(trial.tensors), kernels.overlap_plan), (), (), None, hs)
    walkers = _random_walkers(rng)
    ca = jnp.asarray(np.stack([w[0] for w in walkers]))
    cb = jnp.asarray(np.stack([w[1] for w in walkers]))
    randoms = rng.random((len(walkers), L))
    floor = 1e-8
    ca2, cb2, before, after, factor, nodes = (np.asarray(x) for x in jax.jit(
        lambda a, b, r, d: kernels.step_batch(a, b, r, True, d, floor))(ca, cb, randoms, data))
    recomputed = np.asarray(jax.jit(kernels.overlaps)(jnp.asarray(ca2), jnp.asarray(cb2), data))
    for k, (wa, wb) in enumerate(walkers):
        fields, want_before, want_after, want_factor, want_nodes = _fock_sweep(T, wa, wb, np.asarray(hs),
                                                                               randoms[k], floor)
        a, b = engine.apply_fields(jnp.asarray(wa), jnp.asarray(wb), hs, jnp.asarray(fields))
        np.testing.assert_allclose(ca2[k], np.asarray(a), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(cb2[k], np.asarray(b), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(before[k], want_before, rtol=1e-10)
        np.testing.assert_allclose(after[k], want_after, rtol=1e-10)
        np.testing.assert_allclose(factor[k], want_factor, rtol=1e-10)
        assert int(nodes[k]) == want_nodes
        np.testing.assert_allclose(recomputed[k], after[k], rtol=1e-10)
        np.testing.assert_allclose(np.vdot(T, cf.sd_vector(ca2[k], cb2[k])), after[k], rtol=1e-10)


def test_charge_decomposition_keeps_restricted_walkers_restricted():
    """The (3, 3) sector of the spin-independent flux cylinder from the restricted free-fermion start: after a few
    steps of the charge decomposition every walker's up and down orbitals span the same space (an SU(2) eigenstate),
    while the spin decomposition splits them."""
    nelec = (3, 3)
    h1 = _h1()
    _, psi = cf.ground_state(h1, U, *nelec)
    trial = make_mps_trial(*cf.exact_mps(psi, L, *nelec), nelec=nelec)
    sys_ = System(norb=L, nelec=nelec, walker_kind="unrestricted")
    split = {}
    for channel in ("spin", "charge"):
        params = _params(hs_channel=channel, walker_start="rhf")
        run = prepare_mps_cpmc(sys=sys_, params=params, ham_data=_ham(h1, U), trial=trial, verbose=False)
        half = jax.jit(engine.make_half_step(run.meas_ctx.kernels, params, 1))
        data = run.meas_ctx.data(run.prop_ctx)
        state = run.state
        projector = lambda C: (lambda Q: Q @ Q.conj().T)(np.linalg.qr(np.asarray(C))[0])
        np.testing.assert_allclose(projector(state.walkers[0][0]), projector(state.walkers[1][0]), atol=1e-12)
        for index in range(8):
            state = half(state, index, data)
        split[channel] = max(np.abs(projector(a) - projector(b)).max() for a, b in zip(*state.walkers))
    assert split["charge"] < 1e-10, split
    assert split["spin"] > 1e-3, split


def test_charge_decomposition_needs_complex_walkers():
    """hs_channel='charge' on a real model (real h1 and trial) is refused by the MPS setup."""
    from tests.helpers import hubbard_fock as hf

    h1 = square_hopping_matrix(2, 3, 1.0, "periodic", "open")
    _, psi = hf.ground_state(h1, U, *NELEC)
    trial = make_mps_trial(*hf.exact_mps_from_sector_state(psi, L, *NELEC), nelec=NELEC)
    with pytest.raises(ValueError, match="complex"):
        prepare_mps_cpmc(sys=_system(), params=_params(hs_channel="charge"), ham_data=HamHubbard(h1=jnp.asarray(h1),
                         u=U), trial=trial, verbose=False)


def test_the_exact_trial_has_zero_variance_under_propagation():
    """MPS block and trot's block alike: every block energy is E0 (per-spin h1, per-site U, complex trial)."""
    h1, u = _h1(spin_flux=True), _u(per_site=True)
    e0, _, trial = _exact_trial(h1, u)
    for block_fn in (None, blocks.block):
        run = prepare_mps_cpmc(sys=_system(), params=_params(), ham_data=_ham(h1, u), trial=trial, verbose=False)
        result = run_prepared(run, block_fn=block_fn)
        np.testing.assert_allclose(np.asarray(result.block_energies), e0, rtol=0, atol=1e-8)
        weights = np.asarray(result.block_weights)
        assert np.all(np.isfinite(weights)) and np.all(weights > 0)


# ---------------------------------------------------------------------------------------------
# 6. Trial files and the command line
# ---------------------------------------------------------------------------------------------


def _expectations(T):
    G = cf.one_body_mixed(T, T, L)
    return dict(one_body=G, spin_density=np.real(np.stack([np.diag(G[0]), np.diag(G[1])])),
                szsz=cf.szsz_mixed(T, T, L).real, spsm=cf.spsm_mixed(T, T, L))


def test_trial_file_round_trip(tmp_path):
    from trot.gmps import trials

    h1, u = _h1(spin_flux=True), _u(per_site=True)
    e0, psi, trial = _exact_trial(h1, u)
    expectations = _expectations(cf.mps_vector(trial.tensors))
    path = save_trial_file(tmp_path / "t.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u, nelec=NELEC,
                           energy=e0, meta=dict(Lx=LX, Ly=LY, note="test"), expectations=expectations)
    loaded = trials.load_trial_file(path)
    np.testing.assert_allclose(loaded.h1, h1)
    np.testing.assert_allclose(loaded.u, u)
    assert loaded.nelec == NELEC and loaded.meta == dict(Lx=LX, Ly=LY, note="test")
    assert loaded.energy == pytest.approx(e0) and loaded.trial.is_complex
    for A, B in zip(loaded.trial.tensors, trial.tensors):
        np.testing.assert_allclose(A, B, atol=1e-14)
    for name, value in expectations.items():
        np.testing.assert_allclose(loaded.expectations[name], value)
    assert trials.describe_h1(h1).name.startswith("h1cs-")
    with pytest.raises(NotImplementedError):
        trials.load_or_make_dmrg_trial(h1, U, NELEC, chi=8, sweeps=4, cache_dir=str(tmp_path))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HOFSTADTER = Path(__file__).resolve().parents[1] / "trot" / "gmps" / "hofstadter"


def test_parton_trial_is_the_projected_determinant(tmp_path):
    """hofstadter/parton_trial.py: the U = 0 determinant's MPS with the doublon amplitude times g is
    prod_i (1 - (1 - g) n_i,up n_i,dn)|SD> in Fock space (g = 1 the determinant, g = 0 the Gutzwiller-projected Chern
    insulator: no doublons), and its energy, densities and double occupancy are the Fock vector's; main writes trial
    files the run's loader reads, with the overlap with the reference and the Hamiltonian's meta only."""
    from types import SimpleNamespace

    from trot.gmps import trials
    from trot.trial.mps import rhf_orbitals

    parton = _load_module("parton_trial", HOFSTADTER / "parton_trial.py")
    h1, u = _h1(), _u(per_site=True)
    H = cf.hamiltonian(h1, u)
    sd = cf.sd_vector(*rhf_orbitals(SimpleNamespace(h1=h1), NELEC))
    doublons = [cf.number(L, i, 0) @ cf.number(L, i, 1) for i in range(L)]
    for g in (1.0, 0.4, 0.0):
        want = sd.copy()
        for D in doublons:
            want = want - (1.0 - g) * (D @ want)
        state = parton.parton_state(h1, u, NELEC, g)  # exact: no channel or bond cut
        got = cf.mps_vector(state["tensors"])
        fidelity = abs(np.vdot(want, got)) / (np.linalg.norm(want) * np.linalg.norm(got))
        assert fidelity == pytest.approx(1.0, abs=1e-10)
        norm = np.real(np.vdot(want, want))
        assert state["energy"] == pytest.approx(np.real(np.vdot(want, H @ want)) / norm, abs=1e-10)
        np.testing.assert_allclose(state["densities"][2], [np.real(np.vdot(want, D @ want)) / norm for D in doublons],
                                   atol=1e-12)
        if g == 0.0:
            assert np.max(np.abs(state["densities"][2])) < 1e-12
    e0, _, trial = _exact_trial(h1, u)
    reference = save_trial_file(tmp_path / "exact.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u,
                                nelec=NELEC, energy=e0, meta=dict(geometry="yc", Lx=LX, Ly=LY, dmrg_seconds=1.0))
    out = tmp_path / "parton"
    parton.main(["--reference", str(reference), "--g", "0", "1", "--channel-chi", "0", "--chi", "64", "--out-dir",
                 str(out)])
    for g in (0, 1):
        loaded = trials.load_trial_file(out / f"exact_parton_g{g}_chi64.npz")
        assert loaded.meta["parton_g"] == g and loaded.meta["Ly"] == LY and "dmrg_seconds" not in loaded.meta
        assert loaded.energy == pytest.approx(parton.parton_state(h1, u, NELEC, float(g))["energy"], abs=1e-10)
        want = cf.mps_vector(parton.parton_state(h1, u, NELEC, float(g))["tensors"])
        fidelity = abs(np.vdot(cf.mps_vector(trial.tensors), want)) / (
            np.linalg.norm(cf.mps_vector(trial.tensors)) * np.linalg.norm(want))
        assert loaded.meta["reference_overlap"] == pytest.approx(fidelity, abs=1e-10)


def _translate(vector, site_map):
    """The site permutation c+_{i,s} -> c+_{site_map(i),s} on a Fock vector (modes site by site, up first; a basis state
    is prod_{occupied m, increasing} c+_m |0>)."""
    out = np.zeros_like(vector)
    occupation = cf.occupations(L)
    for index in np.flatnonzero(np.abs(vector) > 0):
        v = cf.vacuum(L)
        for m in reversed(np.flatnonzero(occupation[index])):
            site, s = divmod(int(m), 2)
            v = cf.cdag(L, site_map(site), s) @ v
        out += vector[index] * v
    return out


def test_ring_shift_is_the_fermionic_ring_translation():
    """hofstadter/trial_symmetry.py on the YC3 x 2 cylinder: ring_shift (fermionic swaps split by sector SVDs) is the
    translation y -> y + 1 of every ring in Fock space, Ly of them the identity; sector_weights are <T|P_k|T>/<T|T>
    and project (mps_sum of the translated copies, no cut) is P_k|T>, in sector k alone afterwards."""
    sym = _load_module("trial_symmetry", HOFSTADTER / "trial_symmetry.py")
    shift = lambda site: (site // LY) * LY + (site % LY + 1) % LY
    vector = cf.random_sector_state(L, *NELEC, np.random.default_rng(4))
    tensors, charges = cf.exact_mps(vector, L, *NELEC)
    shifted, _ = sym.ring_shift(tensors, charges, LX, LY)
    powers = [vector]
    for _ in range(LY):
        powers.append(_translate(powers[-1], shift))
    np.testing.assert_allclose(cf.mps_vector(shifted), powers[1], atol=1e-10)
    np.testing.assert_allclose(powers[LY], vector, atol=1e-12)  # the oracle: T^Ly = 1
    copies = sym.translations(tensors, charges, LX, LY)
    np.testing.assert_allclose(cf.mps_vector(sym.ring_shift(*copies[-1], LX, LY)[0]), vector, atol=1e-10)
    weights = sym.sector_weights(tensors, copies)
    assert weights.sum() == pytest.approx(1.0, abs=1e-10)
    for k in range(LY):
        P = sum(np.exp(-2j * np.pi * k * m / LY) * powers[m] for m in range(LY)) / LY
        assert weights[k] == pytest.approx(np.real(np.vdot(vector, P)), abs=1e-10)
        projected, labels = sym.project(copies, k)
        got = cf.mps_vector(projected)
        assert abs(np.vdot(P, got)) / (np.linalg.norm(P) * np.linalg.norm(got)) == pytest.approx(1.0, abs=1e-10)
        after = sym.sector_weights(projected, sym.translations(projected, labels, LX, LY))
        assert after[k] == pytest.approx(1.0, abs=1e-9)


def test_trial_compare_matches_the_fock_space():
    """hofstadter/trial_compare.py on the YC3 x 2 cylinder against Fock-space oracles: the connected <S^z_i S^z_j> and
    <n_i n_j> rows and the local weights, the entanglement entropies (S_vN, S_2) at every bond, the fidelity of two
    states, and the energy split's kinetic part (sum h_s[i, j] G_s[i, j]) and interaction (<H> - kinetic)."""
    tc = _load_module("trial_compare", HOFSTADTER / "trial_compare.py")
    rng = np.random.default_rng(41)
    trials = [_trial_from_vector(cf.random_sector_state(L, *NELEC, rng)) for _ in range(2)]
    vectors = [cf.mps_vector(t.tensors) for t in trials]
    A = [np.asarray(x) for x in trials[0].tensors]
    occ = cf.occupations(L)
    p = np.abs(vectors[0]) ** 2
    p = p / p.sum()
    ops = {"szsz": 0.5 * (occ[:, 0::2] - occ[:, 1::2]), "nn": occ[:, 0::2] + occ[:, 1::2]}  # (4^L, L) per site
    sites = [0, 2]
    rows, local = tc.correlation_rows(A, sites, L - 1)
    for name, op in ops.items():
        mean = p @ op
        np.testing.assert_allclose(local @ tc.OPERATORS[name], mean, atol=1e-12)
        for a, i in enumerate(sites):
            want = np.array([p @ (op[:, i] * op[:, j]) - mean[i] * mean[j] for j in range(i + 1, L)])
            np.testing.assert_allclose(rows[name][a, i + 1:], want, atol=1e-12)
            assert np.all(np.isnan(rows[name][a, :i + 1]))
    profile = tc.entanglement_profile(A, trials[0].charge_arrays())
    for c in range(1, L):
        s = np.linalg.svd(vectors[0].reshape(4**c, 4 ** (L - c)), compute_uv=False) ** 2
        s = s[s > 1e-30] / s.sum()
        assert profile["s_vn"][c] == pytest.approx(-(s * np.log(s)).sum(), abs=1e-10)
        assert profile["s_2"][c] == pytest.approx(-np.log(np.sum(s**2)), abs=1e-10)
    weights = tc.sector_weights(*profile["spectra"][3], 3)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)
    want = abs(np.vdot(vectors[0], vectors[1])) / (np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1]))
    assert tc.fidelity(A, [np.asarray(x) for x in trials[1].tensors]) == pytest.approx(want, rel=1e-10)
    h1 = _h1()
    G = cf.one_body_mixed(vectors[0], vectors[0], L)
    split = tc.energy_split(dict(h1=h1, u=U, energy=-1.0, expectations=dict(one_body=G)), LX, LY)
    kinetic = sum(np.real(np.sum(np.asarray(h1) * G[s])) for s in (0, 1))
    assert split["kinetic"] == pytest.approx(kinetic, rel=1e-12)
    assert split["interaction"] == pytest.approx(-1.0 - kinetic, rel=1e-12)


def test_state_densities_of_a_trial_file_and_a_ground_state_npz(tmp_path):
    """hofstadter/state_densities.py: a trial file gives n_up, n_dn (stored), S^z, the double occupancy and the local
    moment of its MPS as in Fock space; a cylinder_pumping-style gs npz gives its n_up, n_dn with NaN double
    occupancy; the CSV has one row per (state, site)."""
    sd = _load_module("state_densities", HOFSTADTER / "state_densities.py")
    h1, u = _h1(), _u()
    e0, psi, trial = _exact_trial(h1, u)
    T = cf.mps_vector(trial.tensors)
    expectations = _expectations(T)
    path = save_trial_file(tmp_path / "t.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u, nelec=NELEC,
                           energy=e0, meta=dict(Lx=LX, Ly=LY), expectations=expectations)
    gs = tmp_path / "gs.npz"
    rng = np.random.default_rng(5)
    up, dn = rng.uniform(0, 1, L), rng.uniform(0, 1, L)
    np.savez(gs, n_up=up, n_dn=dn, Lx=LX, Ly=LY, U=U, energy=np.array([-1.5, -2.0]))
    gs_double = tmp_path / "gs_double.npz"  # as hofstadter_cylinder_trial.py --su2-densities writes it
    d_gs = rng.uniform(0, 0.2, L)
    np.savez(gs_double, n_up=up, n_dn=dn, double=d_gs, Lx=LX, Ly=LY, U=U, energy=np.array([-2.5]))
    out, table = tmp_path / "d.npz", tmp_path / "d.csv"
    sd.main(["--state", f"trial={path}", "--state", f"gs={gs}", "--state", f"gsd={gs_double}", "--out", str(out),
             "--csv", str(table)])
    data = np.load(out)
    occ = cf.occupations(L)
    p = np.abs(T) ** 2 / np.sum(np.abs(T) ** 2)
    n_up, n_dn = p @ occ[:, 0::2], p @ occ[:, 1::2]
    double = p @ (occ[:, 0::2] * occ[:, 1::2])
    np.testing.assert_allclose(data["trial_n"], n_up + n_dn, atol=1e-10)
    np.testing.assert_allclose(data["trial_sz"], 0.5 * (n_up - n_dn), atol=1e-10)
    np.testing.assert_allclose(data["trial_double"], double, atol=1e-10)
    np.testing.assert_allclose(data["trial_sz2"], 0.25 * (n_up + n_dn - 2 * double), atol=1e-10)
    np.testing.assert_allclose(data["gs_n"], up + dn)
    assert np.all(np.isnan(data["gs_double"])) and float(data["gs_energy"]) == -2.0
    np.testing.assert_allclose(data["gsd_double"], d_gs)
    np.testing.assert_allclose(data["gsd_sz2"], 0.25 * (up + dn - 2 * d_gs))
    assert len(table.read_text().splitlines()) == 1 + 3 * L
    assert list(data["labels"]) == ["trial", "gs", "gsd"]
    # parton_trial.site_densities in any gauge: a random invertible matrix on one bond and a norm of 9
    parton = _load_module("parton_trial", HOFSTADTER / "parton_trial.py")
    A = [np.asarray(t, dtype=complex) for t in trial.tensors]
    np.testing.assert_allclose(parton.site_densities(A), np.stack([n_up, n_dn, double]), atol=1e-10)
    c = L // 2
    D = A[c - 1].shape[2]
    X = np.eye(D) + 0.3 * (rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))) / np.sqrt(D)
    B = list(A)
    B[c - 1] = 3.0 * np.einsum("apb,bc->apc", A[c - 1], X)
    B[c] = np.einsum("cb,bpd->cpd", np.linalg.inv(X), A[c])
    np.testing.assert_allclose(cf.mps_vector(B), 3.0 * cf.mps_vector(A), atol=1e-10)  # the oracle: same state x 3
    np.testing.assert_allclose(parton.site_densities(B), np.stack([n_up, n_dn, double]), atol=1e-10)


def test_trial_symmetry_no_sectors_reads_no_mps(tmp_path, capsys):
    """read_trial_file(tensors=False) skips the MPS and keeps the rest; trial_symmetry.py --no-sectors reports the
    one_body diagnostics of such a read and stops before the translations (no sector weights)."""
    from trot.gmps.trial_files import read_trial_file

    h1, u = _h1(), _u()
    e0, _, trial = _exact_trial(h1, u)
    expectations = _expectations(cf.mps_vector(trial.tensors))
    path = save_trial_file(tmp_path / "t.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u, nelec=NELEC,
                           energy=e0, meta=dict(Lx=LX, Ly=LY), expectations=expectations)
    full, light = read_trial_file(path), read_trial_file(path, tensors=False)
    assert light["tensors"] is None and light["charges"] is None and full["tensors"] is not None
    assert light["energy"] == full["energy"] and light["nelec"] == full["nelec"] and light["meta"] == full["meta"]
    for name, value in full["expectations"].items():
        np.testing.assert_array_equal(light["expectations"][name], value)
    sym = _load_module("trial_symmetry", HOFSTADTER / "trial_symmetry.py")
    sym.main(["--trial", str(path), "--no-sectors"])
    out = capsys.readouterr().out
    assert "bonds max not read" in out and "spread around the rings" in out and "K_y sector" not in out
    G = expectations["one_body"]
    n_up, n_dn = np.real(G[0].diagonal()).reshape(LX, LY), np.real(G[1].diagonal()).reshape(LX, LY)
    left = LX // 2  # rings x < Lx / 2 (Lx even here)
    want = [np.sum(n_up[:left] + n_dn[:left]) - left * LY, 0.5 * np.sum(n_up[:left] - n_dn[:left]),
            0.5 * np.sum(n_up[0] - n_dn[0]), 0.5 * np.sum(n_up[-1] - n_dn[-1])]
    line = next(x for x in out.splitlines() if x.startswith("edges:"))
    got = [float(v) for v in re.findall(r"[-+]\d+\.\d+", line)]
    np.testing.assert_allclose(got, want, atol=1e-4)
    with pytest.raises(SystemExit):
        sym.main(["--trial", str(path), "--no-sectors", "--project", "auto"])


def test_bond_energies_sum_to_the_kinetic_energy():
    """hofstadter_observables.bond_energies over every bond of the YC3 x 4 cylinder (a1, a1 - a2, ring) is
    sum_s sum_ij h_s[i, j] G_s[i, j] for a random Hermitian G, real and per-spin h1; bond_dimerization of a
    staggered pattern of the a1 bonds is its amplitude on every x."""
    from trot.ham.flux_lattices import triangular_flux_cylinder

    obs = _load_module("hofstadter_observables", HOFSTADTER / "hofstadter_observables.py")
    Lx, Ly = 4, 3
    rng = np.random.default_rng(3)
    for h1 in (triangular_flux_cylinder(Lx, Ly), triangular_flux_cylinder(Lx, Ly, phi_up=0.3, phi_dn=-0.3)):
        X = rng.standard_normal((2, Lx * Ly, Lx * Ly)) + 1j * rng.standard_normal((2, Lx * Ly, Lx * Ly))
        G = X + np.conj(np.swapaxes(X, 1, 2))
        bonds = sum(obs.x_bonds(Lx, Ly), [])
        hs = (h1[0], h1[1]) if np.ndim(h1) == 3 else (h1, h1)
        want = sum(np.real(np.sum(h * G[s])) for s, h in enumerate(hs))
        assert np.sum(obs.bond_energies(G, h1, bonds)) == pytest.approx(want, rel=1e-12)
    E = np.array([[1.0 + 0.5 * (-1) ** x] * Ly for x in range(Lx - 1)]).ravel()  # x-staggered a1 bond energies
    np.testing.assert_allclose(obs.bond_dimerization(E, Lx, Ly), np.full(Lx - 2, 1.0))
    a1 = obs.x_bonds(Lx, Ly)[0]  # Lx = 4: the middle half is O_1 alone
    profile = obs.bond_dimerization(obs.bond_energies(G, h1, a1), Lx, Ly)
    assert obs.mean_bond_dimerization(G, h1, Lx, Ly) == pytest.approx(abs(profile[1]), rel=1e-12)


def test_natural_occupation_stats_of_a_determinant_and_a_mott_state():
    """trot.trial.mps.natural_occupation_stats: a determinant's rdm1 has no fractional occupation, zero entropy and a
    gap of 1 at N; the identity / 2 (occupations 1/2, a Mott insulator's) has every occupation fractional, entropy
    L ln 2 and no gap."""
    from trot.trial.mps import natural_occupation_stats

    C = cf.random_unitary_columns(L, 3, np.random.default_rng(1))
    stats = natural_occupation_stats(C @ C.conj().T, 3)
    assert stats["fractional"] == 0 and stats["entropy"] == pytest.approx(0.0, abs=1e-9)
    assert stats["gap"] == pytest.approx(1.0, abs=1e-12) and stats["n_orbitals"] == L
    stats = natural_occupation_stats(0.5 * np.eye(L), 3)
    assert stats["fractional"] == L and stats["entropy"] == pytest.approx(L * np.log(2.0))
    assert stats["gap"] == pytest.approx(0.0, abs=1e-12)


def test_run_mps_cpmc_with_a_trial_file_and_observables(tmp_path):
    """--trial-file with the exact complex trial: E0 with zero variance, the observables file, and
    hofstadter_observables's summary (the extrapolated estimators equal the mixed ones for the exact trial)."""
    from trot.gmps import run_mps_cpmc

    h1, u = _h1(spin_flux=True), _u(per_site=True)
    e0, _, trial = _exact_trial(h1, u)
    T = cf.mps_vector(trial.tensors)
    path = save_trial_file(tmp_path / "exact.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u,
                           nelec=NELEC, energy=e0, expectations=_expectations(T))
    out = tmp_path / "run"
    record = run_mps_cpmc.main(["--trial-file", str(path), "--trial-chi", "16", "--chi-w", "0", "--walkers", "8",
                                "--eql", "1", "--blocks", "4", "--steps", "3", "--dt", "0.05",
                                "--orbital-plan", "maximal", "--n-chunks", "1", "--observables", "spin_density",
                                "szsz", "one_body",
                                "spsm", "--two-point-range", "4", "--compile-cache", "", "--out", str(out)])
    assert record["complex_run"] and record["trial_file"] == str(path.resolve())
    assert record["cpmc_energy"] == pytest.approx(e0, abs=1e-8)
    assert record["interaction"] == pytest.approx(list(u))
    with np.load(record["observables_file"]) as data:
        assert data["block_one_body"].shape[1:] == (2, 2, L, L) and data["block_spsm"].shape[1:] == (2, L, L)
        sites = np.arange(L)
        np.testing.assert_array_equal(data["one_body_measured"], np.abs(sites[:, None] - sites) <= 4)
        assert data["block_spin_density"].shape[1:] == (2, L) and data["block_szsz"].shape[1:] == (L, L)
        # N_up and N_dn commute with H and every walker has them: each block's mixed densities sum to them exactly
        density = np.asarray(data["block_spin_density"])
        np.testing.assert_allclose(density.sum(axis=-1), np.broadcast_to(NELEC, density.shape[:-1]), atol=1e-9)
        G = np.asarray(data["block_one_body"])
        np.testing.assert_allclose(np.trace(G[:, :, 0], axis1=-2, axis2=-1), density.sum(axis=-1), atol=1e-9)
        assert "trial_one_body" in data.files and np.all(np.isfinite(G))
    observables = _load_module("hofstadter_observables", HOFSTADTER / "hofstadter_observables.py")
    summary = observables.summarize(observables.load(record["observables_file"]), LY, bin_size=1)
    assert summary["energy"][0] == pytest.approx(e0, abs=1e-8)
    for key in ("excess_charge", "excess_sz", "edge_current"):
        assert np.isfinite(summary[f"{key}_mixed"][0]) and np.isfinite(summary[f"{key}_extrapolated"][0])
    # the left half's excess charge and S^z of the trial itself, from the file's own densities
    trial_charge, trial_sz = observables.left_half_excess(_expectations(T)["spin_density"], LX, LY)
    mixed_charge = summary["excess_charge_mixed"][0]
    assert summary["excess_charge_extrapolated"][0] == pytest.approx(2 * mixed_charge - trial_charge, abs=1e-12)
    assert "dimerization_mixed" not in summary  # Lx = 2: no O_x (it needs three rings)
    results = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert results[-1]["tag"] == record["tag"]


def test_run_mps_cpmc_with_a_rotated_trial_file(tmp_path):
    """--trial-file --trial-rotation 90 --rotated-trial as_is with the exact complex ground state. With charge flux
    only, H commutes with the rotation, so the rotated trial's part in the walkers' sector is the ground state again:
    E0 with zero variance under the two_point energy of the cylinder runs. The record and tag carry the rotation, the
    observables file keeps the file's expectations as the unrotated trial's (no extrapolation from them), and the
    projected form is refused for a trial file."""
    from trot.gmps import run_mps_cpmc

    h1, u = _h1(), _u(per_site=True)
    e0, _, trial = _exact_trial(h1, u)
    path = save_trial_file(tmp_path / "exact.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u,
                           nelec=NELEC, energy=e0, expectations=_expectations(cf.mps_vector(trial.tensors)))
    out = tmp_path / "run"
    argv = ["--trial-file", str(path), "--trial-chi", "16", "--chi-w", "0", "--walkers", "8", "--eql", "1",
            "--blocks", "4", "--steps", "3", "--dt", "0.05", "--orbital-plan", "maximal", "--n-chunks", "1",
            "--energy", "two_point", "--trial-rotation", "90", "--compile-cache", "", "--out", str(out)]
    with pytest.raises(SystemExit, match="as_is"):
        run_mps_cpmc.main(argv)  # --rotated-trial projected (the default)
    record = run_mps_cpmc.main(argv + ["--rotated-trial", "as_is", "--observables", "spin_density", "one_body",
                                       "--two-point-range", "4"])
    assert record["complex_run"] and record["trial_rotation"] == 90.0 and record["rotated_trial"] == "as_is"
    assert "_rot90_asis" in record["tag"]
    assert record["cpmc_energy"] == pytest.approx(e0, abs=1e-8)
    with np.load(record["observables_file"]) as data:
        assert float(data["spin_rotation_deg"]) == 90.0
        assert "unrotated_trial_one_body" in data.files and "trial_one_body" not in data.files
        density = np.asarray(data["block_spin_density"])
        np.testing.assert_allclose(density.sum(axis=-1), np.broadcast_to(NELEC, density.shape[:-1]), atol=1e-9)


def test_run_mps_cpmc_from_the_neel_like_start(tmp_path, capsys):
    """--walker-start neel on the frustrated YC3 x 2 cylinder: every walker starts from the sites alternating along the
    site order (nelec's hole on a down site), and with the exact trial the run gives E0 (zero variance from any start
    with a nonzero overlap); the tag and the record name the start."""
    from trot.gmps import run_mps_cpmc

    h1, u = _h1(), _u(per_site=True)
    e0, _, trial = _exact_trial(h1, u)
    path = save_trial_file(tmp_path / "exact.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u,
                           nelec=NELEC, energy=e0)
    capsys.readouterr()
    record = run_mps_cpmc.main(["--trial-file", str(path), "--trial-chi", "16", "--chi-w", "0", "--walkers", "8",
                                "--eql", "1", "--blocks", "3", "--steps", "3", "--dt", "0.05", "--orbital-plan",
                                "maximal", "--n-chunks", "1", "--energy", "two_point", "--compile-cache", "",
                                "--walker-start", "neel", "--out", str(tmp_path / "run")])
    assert record["walker_start"] == "neel" and "_neel" in record["tag"]
    assert record["cpmc_energy"] == pytest.approx(e0, abs=1e-8)
    out = capsys.readouterr().out
    assert "walker start: the site-order alternation (frustrated h1): 3 up, 2 down, 1 holes, 0 doublons" in out
    assert "the natural determinant of the given rdm1" in out


def test_run_mps_cpmc_from_the_uhf_start(tmp_path, capsys):
    """--walker-start uhf on the YC3 x 2 cylinder (per-site U): every walker starts from pyscf's UHF determinant, and
    with the exact trial the run gives E0; the tag and the record name the start and keep the UHF's record."""
    pytest.importorskip("pyscf")
    from trot.gmps import run_mps_cpmc

    h1, u = _h1(), _u(per_site=True)
    e0, _, trial = _exact_trial(h1, u)
    path = save_trial_file(tmp_path / "exact.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u,
                           nelec=NELEC, energy=e0)
    capsys.readouterr()
    record = run_mps_cpmc.main(["--trial-file", str(path), "--trial-chi", "16", "--chi-w", "0", "--walkers", "8",
                                "--eql", "1", "--blocks", "3", "--steps", "3", "--dt", "0.05", "--orbital-plan",
                                "maximal", "--n-chunks", "1", "--energy", "two_point", "--compile-cache", "",
                                "--walker-start", "uhf", "--out", str(tmp_path / "run")])
    assert record["walker_start"] == "uhf" and "_uhf" in record["tag"]
    assert record["uhf_start"]["converged"] and record["uhf_start"]["guess"].startswith("the site-order")
    assert record["cpmc_energy"] == pytest.approx(e0, abs=1e-8)
    out = capsys.readouterr().out
    assert "walker start: pyscf UHF from the site-order alternation (frustrated h1): E_UHF" in out
    assert "the natural determinant of the given rdm1" in out


# ---------------------------------------------------------------------------------------------
# 7. block2 (optional)
# ---------------------------------------------------------------------------------------------


def test_block2_complex_dmrg_exports_the_fock_ground_state(tmp_path):
    """A block2 SZ|CPX DMRG of the cylinder (the same expressions as hofstadter_cylinder_trial.py), exported with
    from_block2_mps, is the Fock-space ground state (overlap 1 up to a phase) and its trial energy is E0."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    from trot.gmps.block2_tools import from_block2_mps

    h1, u = _h1(spin_flux=True), _u(per_site=True)
    e0, psi = cf.ground_state(h1, u, *NELEC)
    idx = cf.sector_indices(L, *NELEC)
    gap = np.diff(np.linalg.eigvalsh(cf.hamiltonian(h1, u)[idx][:, idx].toarray())[:2])[0]
    trial_script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    driver = DMRGDriver(scratch=str(tmp_path / "b2"), symm_type=SymmetryTypes.SZ | SymmetryTypes.CPX, n_threads=2,
                        stack_mem=1 << 30)
    try:
        driver.initialize_system(n_sites=L, n_elec=sum(NELEC), spin=NELEC[0] - NELEC[1])
        mpo = trial_script.hamiltonian_mpo(driver, h1[0], h1[1], u)
        ket = driver.get_random_mps(tag="KET", bond_dim=64, nroots=1)
        driver.dmrg(mpo, ket, n_sweeps=12, bond_dims=[64] * 12, noises=[1e-4] * 4 + [0.0] * 8, thrds=[1e-12] * 12,
                    iprint=0)
        tensors, labels = from_block2_mps(driver, ket, cpx=True)
    finally:
        driver.finalize()
    v = cf.mps_vector(tensors)
    v /= np.linalg.norm(v)
    np.testing.assert_allclose(np.vdot(v, cf.hamiltonian(h1, u) @ v).real, e0, atol=1e-8)
    if gap > 1e-6:  # a unique ground state: the same vector up to a phase
        assert abs(np.vdot(psi, v)) == pytest.approx(1.0, abs=1e-8)
    trial = make_mps_trial(tensors, labels, nelec=NELEC)
    ctx = make_mps_meas_ops_hubbard(_exact_plan(trial)).build_meas_ctx(_ham(h1, u), trial)
    assert ctx.trial_energy == pytest.approx(e0, abs=1e-8)


def test_su2_overlap_of_saved_states(tmp_path, monkeypatch):
    """hofstadter_cylinder_trial.py --su2-overlap (the YC5 D200 trial's fidelity with its D1000 parent): a converged
    SU(2) state and its compression swept at a small bond, saved in cylinder_pumping.py's format, are loaded one after
    the other into one driver. The fidelity is the one of the two states in memory before saving, 1 for the parent
    against itself, each loaded <H> is the one it was saved with, and <a|b> and <b|a> agree in modulus."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    from trot.ham.flux_lattices import triangular_flux_cylinder

    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    Lx, Ly, U = 2, 3, 8.0
    h1 = triangular_flux_cylinder(Lx, Ly, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")  # main()'s
    h = h1[0] if h1.ndim == 3 else h1
    n = Lx * Ly
    runs, scratch = tmp_path / "YC3x2", tmp_path / "b2"
    runs.mkdir()
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=2,
                        stack_mem=1 << 30)
    try:
        driver.initialize_system(n_sites=n, n_elec=n, spin=0)
        mpo = script.su2_hamiltonian_mpo(driver, h, U)
        identity = driver.get_identity_mpo()
        parent = driver.get_random_mps(tag="PARENT", bond_dim=32, nroots=1)
        driver.dmrg(mpo, parent, n_sweeps=12, bond_dims=[32] * 12, noises=[1e-4] * 4 + [0.0] * 8,
                    thrds=[1e-12] * 12, iprint=0)
        small = driver.copy_mps(parent, tag="SMALL")  # the D200 trial's recipe: compress, then sweep at that bond
        driver.compress_mps(small, max_bond_dim=2)
        driver.dmrg(mpo, small, n_sweeps=4, bond_dims=[2] * 4, noises=[0.0] * 4, thrds=[1e-12] * 4, iprint=0)
        energies = [script.expectation_energy(driver, mpo, identity, s).real for s in (parent, small)]
        norms = [abs(complex(driver.expectation(s, identity, s))) for s in (parent, small)]
        expected = abs(complex(driver.expectation(parent, identity, small))) / np.sqrt(norms[0] * norms[1])
        for name, state, energy in (("parent", parent, energies[0]), ("small", small, energies[1])):
            script.save_state(driver, scratch, state, runs / f"gs_{name}_mps")
            np.savez(runs / f"gs_{name}.npz", Lx=Lx, Ly=Ly, U=U, energy=np.array([energy]),
                     discarded=np.array([0.0]), done=np.array(["converged"]))
    finally:
        driver.finalize()
    assert expected < 1 - 1e-4  # the small state is not the parent: the check below is not trivial
    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "main"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    out = tmp_path / "overlap.json"
    script.main(["--Lx", str(Lx), "--Ly", str(Ly), "--su2-mps", str(runs / "gs_parent_mps"),
                 "--su2-overlap", str(runs / "gs_small_mps"), str(runs / "gs_parent_mps"),
                 "--su2-overlap-out", str(out)])
    result = json.loads(out.read_text())
    small_row, parent_row = result["states"]
    assert result["reference_energy"] == pytest.approx(energies[0], abs=1e-10)
    assert small_row["fidelity"] == pytest.approx(expected, abs=1e-10)
    assert parent_row["fidelity"] == pytest.approx(1.0, abs=1e-10)
    assert small_row["energy"] == pytest.approx(energies[1], abs=1e-10)
    assert small_row["run_energy"] == pytest.approx(energies[1], abs=1e-12)
    assert parent_row["energy"] == pytest.approx(energies[0], abs=1e-10)
    assert max(small_row["swap_mismatch"], parent_row["swap_mismatch"]) < 1e-10
    with pytest.raises(SystemExit):  # an overlap run writes no trial
        script.main(["--Lx", str(Lx), "--Ly", str(Ly), "--su2-mps", str(runs / "gs_parent_mps"),
                     "--su2-overlap", str(runs / "gs_small_mps"), "--out", str(tmp_path / "t.npz")])


def _left_sector_labels(n_left):
    """(N_up, N_dn) of the 4^n_left basis states of the first n_left sites (the row index of vector.reshape(4^n, -1))."""
    occ = cf.occupations(n_left)
    return occ[:, 0::2].sum(axis=1), occ[:, 1::2].sum(axis=1)


def test_momentum_spectra_match_the_fock_space(tmp_path):
    """trial_symmetry.momentum_spectra on the YC3 x 2 cylinder, cut after ring 0, against Fock space (T_L the
    translation of ring 0 alone, P_K = (1/Ly) sum_m exp(-2 pi i K m / Ly) T_L^m): the eigenvalues of P_K rho_L P_K
    per (N_up, N_dn) sector and K, the sector-and-K weights, the purity, the coherence Tr rho^2 - sum_K
    Tr (P_K rho P_K)^2 and the true spectrum; the trial's own K_y weights equal sector_weights of the translated
    copies. A random state breaks the symmetry (coherence > 0); its projection onto K = 1 does not (coherence 0, the
    K-resolved levels are the spectrum). The es arrays round-trip through es_symmetry.load_es."""
    sym = _load_module("trial_symmetry", HOFSTADTER / "trial_symmetry.py")
    es_symmetry = _load_module("es_symmetry", HOFSTADTER / "es_symmetry.py")
    left_shift = lambda site: (site + 1) % LY if site < LY else site  # noqa: E731
    all_shift = lambda site: (site // LY) * LY + (site % LY + 1) % LY  # noqa: E731
    random_state = cf.random_sector_state(L, *NELEC, np.random.default_rng(12))
    powers = [random_state]
    for _ in range(LY - 1):
        powers.append(_translate(powers[-1], all_shift))
    symmetric = sum(np.exp(-2j * np.pi * m / LY) * powers[m] for m in range(LY))
    n_up, n_dn = _left_sector_labels(LY)
    for vector, is_symmetric in ((random_state, False), (symmetric, True)):
        vector = vector / np.linalg.norm(vector)
        tensors, charges = cf.exact_mps(vector, L, *NELEC)
        spectra, global_weights, overlaps = sym.momentum_spectra(tensors, charges, LX, LY, [1], return_overlaps=True)
        got = spectra[1]
        # every power computed directly (open indices up to 4^(Ly-1)) against the default E_{Ly-m} = E_m^H
        direct, _, direct_overlaps = sym.momentum_spectra(tensors, charges, LX, LY, [1], return_overlaps=True,
                                                          direct_powers=True)
        np.testing.assert_allclose(direct_overlaps, overlaps, atol=1e-12)
        np.testing.assert_allclose(np.sort(direct[1]["values"]), np.sort(got["values"]), atol=1e-12)
        assert direct[1]["coherence"] == pytest.approx(got["coherence"], abs=1e-12)
        E_left = np.ones((1, 1), dtype=complex)  # ring_transfer at m = 0 is the plain transfer (the norm)
        for x in range(LX):
            E_left = sym.ring_transfer(E_left, tensors[x * LY:(x + 1) * LY], 0)
        assert complex(E_left[0, 0]).real == pytest.approx(1.0, abs=1e-12)
        translated = [vector]  # T_y^m |v>, every ring shifted: the supervisor's direct test <v|T_y^m|v>
        for _ in range(LY - 1):
            translated.append(_translate(translated[-1], all_shift))
        np.testing.assert_allclose(overlaps, [np.vdot(vector, t) for t in translated], atol=1e-10)
        assert sym.translation_overlap_text(overlaps, LY).startswith("translation overlaps")
        if is_symmetric:  # a K = 1 eigenstate: every overlap on the unit circle at exp(2 pi i m / Ly)
            np.testing.assert_allclose(overlaps, np.exp(2j * np.pi * np.arange(LY) / LY), atol=1e-10)
        else:
            assert abs(overlaps[1]) < 1 - 1e-3
        shifted = [vector]
        for _ in range(LY - 1):
            shifted.append(_translate(shifted[-1], left_shift))
        psi = vector.reshape(4**LY, -1)
        rho = psi @ psi.conj().T
        purity = float(np.real(np.trace(rho @ rho)))
        dephased = 0.0
        for K in range(LY):
            psi_k = (sum(np.exp(-2j * np.pi * K * m / LY) * shifted[m] for m in range(LY)) / LY).reshape(4**LY, -1)
            dephased += float(np.real(np.trace((psi_k @ psi_k.conj().T) @ (psi_k @ psi_k.conj().T))))
            for nu, nd in sorted(set(zip(n_up.tolist(), n_dn.tolist()))):
                rows = (n_up == nu) & (n_dn == nd)
                s2 = np.linalg.svd(psi_k[rows], compute_uv=False) ** 2
                mask = (got["K"] == K) & (got["labels"][:, 0] == nu) & (got["labels"][:, 1] == nd)
                have = got["values"][mask]
                np.testing.assert_allclose(np.sort(have[have > 1e-12]), np.sort(s2[s2 > 1e-12]), atol=1e-10)
                assert got["weights"].get((nu, nd, K), 0.0) == pytest.approx(s2.sum(), abs=1e-10)
        lam = np.linalg.eigvalsh(rho)
        np.testing.assert_allclose(np.sort(got["true_values"][got["true_values"] > 1e-12]),
                                   np.sort(lam[lam > 1e-12]), atol=1e-10)
        assert got["purity"] == pytest.approx(purity, abs=1e-10)
        assert got["coherence"] == pytest.approx(purity - dephased, abs=1e-10)
        assert got["resolution"] < 1e-8
        np.testing.assert_allclose(global_weights, sym.sector_weights(tensors, sym.translations(tensors, charges, LX,
                                                                                                LY)), atol=1e-10)
        if is_symmetric:
            assert got["coherence"] == pytest.approx(0.0, abs=1e-10)
            assert got["entropy_dephased"] == pytest.approx(got["entropy"], abs=1e-9)
            assert global_weights[1] == pytest.approx(1.0, abs=1e-10)
        else:
            assert got["coherence"] > 1e-4
            assert got["entropy_dephased"] > got["entropy"]
    arrays = sym.momentum_es_arrays(spectra, LY, sum(NELEC), L, U, -1.0, "test", global_weights, overlaps=overlaps)
    np.savez(tmp_path / "es_k.npz", **arrays)
    loaded = es_symmetry.load_es(tmp_path / "es_k.npz")
    np.testing.assert_allclose(loaded["translation_overlaps"], overlaps, atol=1e-14)
    cut = loaded["cuts"][1]
    assert cut["has_k"] and cut["coherence"] == pytest.approx(got["coherence"], abs=1e-12)
    for (nu, nd, K), w in got["weights"].items():
        key = (round(nu + nd - LY * sum(NELEC) / L, 6), nu - nd, K)
        assert es_symmetry.sector_weights(cut, with_k=True).get(key, 0.0) == pytest.approx(w, abs=1e-10)


def test_es_symmetry_quantities(tmp_path):
    """hofstadter/es_symmetry.py: on hand-made spectra the entropy split S = S_num + S_conf, the fluctuations F_N and
    F_S, the sector distance, the (q, K) distance under the best K relabelling and the alternation between consecutive
    cuts; on the trial spectra of a YC3 x 2 state with S^z = 0 (entanglement.es_arrays, as the trial files' es_*.npz)
    F_S = <(S^z_L)^2> = -sum_{i in L, j in R} <S^z_i S^z_j> and F_N = <(N_L - 3)^2> = -<(N_L - 3)(N_R - 3)> in Fock
    space. signed_dimerization_text of trial_symmetry runs on a cylinder one-body."""
    es = _load_module("es_symmetry", HOFSTADTER / "es_symmetry.py")

    def write(path, cuts):
        arrays = dict(U=8.0, Lx=4, Ly=3, symm="hand", energy=-1.0, cuts=np.array(sorted(cuts)))
        for ring, (p, dn, tw, K) in cuts.items():
            p = np.asarray(p, float)
            arrays.update({f"eps_{ring}": -np.log(p), f"N_{ring}": np.asarray(dn) + 3 * ring,
                           f"dN_{ring}": np.asarray(dn), f"twoS_{ring}": np.asarray(tw), f"K_{ring}": np.asarray(K),
                           f"entropy_{ring}": float(-(p * np.log(p)).sum())})
        np.savez(path, **arrays)

    p, q = np.array([0.5, 0.2, 0.2, 0.1]), np.array([0.4, 0.3, 0.2, 0.1])
    dn, tw, K = [0, 0, 1, -1], [0, 0, 1, -1], [0, 1, 2, 2]
    moved = [(-k + 1) % 3 for k in K]  # K -> -K + 1: the map back is the same
    write(tmp_path / "ref.npz", {1: (p, dn, tw, K), 2: (p, dn, tw, K)})
    write(tmp_path / "b.npz", {1: (p, dn, tw, moved), 2: (q, dn, tw, moved)})
    table, alternation = es.main(["--states", f"ref={tmp_path / 'ref.npz'}", f"b={tmp_path / 'b.npz'}",
                                  "--reference", "ref", "--csv", str(tmp_path / "t.csv")])
    entropy = lambda x: float(-(x * np.log(x)).sum())  # noqa: E731
    r = table["ref"][1]
    assert r["S"] == pytest.approx(entropy(p))
    assert r["S_num"] == pytest.approx(entropy(np.array([0.7, 0.2, 0.1])))
    assert r["S_conf"] == pytest.approx(entropy(p) - entropy(np.array([0.7, 0.2, 0.1])))
    assert r["F_N"] == pytest.approx(0.3) and r["F_S"] == pytest.approx(0.2 * 0.25 + 0.1 * 0.25)
    assert table["b"][1]["tv"] == pytest.approx(0.0, abs=1e-14)
    assert table["b"][1]["tv_k"] == pytest.approx(0.0, abs=1e-14) and table["b"][1]["k_map"] == (-1, 1)
    assert table["b"][2]["tv"] == pytest.approx(0.0, abs=1e-14)  # the same sector weights, other levels
    assert table["b"][2]["tv_k"] == pytest.approx(0.1, abs=1e-12)
    assert alternation["ref"][(1, 2)]["S"] == pytest.approx(0.0, abs=1e-14)
    assert alternation["b"][(1, 2)]["S"] == pytest.approx(entropy(p) - entropy(q))
    assert (tmp_path / "t.csv").read_text().startswith("state,cut,quantity,value")

    nelec = (3, 3)
    vector = cf.random_sector_state(L, *nelec, np.random.default_rng(5))
    vector /= np.linalg.norm(vector)
    tensors, charges = cf.exact_mps(vector, L, *nelec)
    grams, norm = ent.cut_grams(tensors, charges, [LY])
    arrays = ent.es_arrays({LY: ent.cut_spectra(grams[LY], norm)}, "trial", Ly=LY, n_total=6, n_sites=L, U=U,
                           energy=0.0, symm="test")
    np.savez(tmp_path / "es_state.npz", **arrays)
    got = es.quantities(es.load_es(tmp_path / "es_state.npz")["cuts"][1])
    occ = cf.occupations(L)
    weight = np.abs(vector) ** 2
    sz = 0.5 * (occ[:, 0::2] - occ[:, 1::2])  # (4^L, L)
    n = occ[:, 0::2] + occ[:, 1::2]
    sz_left, sz_right = sz[:, :LY].sum(axis=1), sz[:, LY:].sum(axis=1)
    n_left, n_right = n[:, :LY].sum(axis=1) - 3, n[:, LY:].sum(axis=1) - 3
    assert got["F_S"] == pytest.approx(weight @ sz_left**2, abs=1e-10)
    assert got["F_S"] == pytest.approx(-(weight @ (sz_left * sz_right)), abs=1e-10)
    assert got["F_N"] == pytest.approx(weight @ n_left**2, abs=1e-10)
    assert got["F_N"] == pytest.approx(-(weight @ (n_left * n_right)), abs=1e-10)

    sym = _load_module("trial_symmetry", HOFSTADTER / "trial_symmetry.py")
    Lx4 = 4
    h4 = triangular_flux_cylinder(Lx4, LY)
    G = np.random.default_rng(2).normal(size=(2, Lx4 * LY, Lx4 * LY))
    assert sym.signed_dimerization_text(G, h4, Lx4, LY).startswith("signed dimerization")


def test_su2_es_and_one_body_match_the_sz_state(tmp_path, monkeypatch):
    """hofstadter_cylinder_trial.py --su2-es and --su2-one-body on a saved SU(2) ground state of the YC3 x 2 cylinder
    (U = 8, singlet), against the same state converted exactly to SZ (block2 mps_change_to_sz, exported to a Fock
    vector): the entanglement spectrum after ring 0 per (Delta N, 2 S^z) sector, each reduced SU(2) singular value
    spread over its 2S + 1 S^z levels (the sum of the reduced squares is 1: block2's normalisation), and the one-body
    G_s[i, j] = <c+_is c_js> of both spins (the orientation of block2's SU(2) 1-pdm)."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    from trot.gmps.block2_tools import from_block2_mps

    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    Lx, Ly, u = 2, 3, 8.0
    h1 = triangular_flux_cylinder(Lx, Ly, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")  # main()'s
    h = h1[0] if h1.ndim == 3 else h1
    n = Lx * Ly
    runs, scratch = tmp_path / "YC3x2", tmp_path / "b2"
    runs.mkdir()
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=2,
                        stack_mem=1 << 30)
    driver.initialize_system(n_sites=n, n_elec=n, spin=0)
    mpo = script.su2_hamiltonian_mpo(driver, h, u)
    identity = driver.get_identity_mpo()
    ket = driver.get_random_mps(tag="KET", bond_dim=32, nroots=1)
    driver.dmrg(mpo, ket, n_sweeps=12, bond_dims=[32] * 12, noises=[1e-4] * 4 + [0.0] * 8, thrds=[1e-12] * 12,
                iprint=0)
    energy = script.expectation_energy(driver, mpo, identity, ket).real
    script.save_state(driver, scratch, ket, runs / "gs_su2_mps")
    np.savez(runs / "gs_su2.npz", Lx=Lx, Ly=Ly, U=u, energy=np.array([energy]), discarded=np.array([0.0]),
             done=np.array(["converged"]))
    driver.mps_change_to_sz(ket, "ZKET")
    sz = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ | SymmetryTypes.CPX, n_threads=2,
                    stack_mem=1 << 30)
    try:
        sz.initialize_system(n_sites=n, n_elec=n, spin=0)
        tensors, _ = from_block2_mps(sz, sz.load_mps("ZKET"), cpx=True)
    finally:
        sz.finalize()
    vector = cf.mps_vector(tensors)
    vector /= np.linalg.norm(vector)
    assert np.vdot(vector, cf.hamiltonian(h, u) @ vector).real == pytest.approx(energy, abs=1e-8)

    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "main"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    es_path, one_body_path = tmp_path / "es_su2.npz", tmp_path / "one_body_su2.npz"
    script.main(["--Lx", str(Lx), "--Ly", str(Ly), "--su2-mps", str(runs / "gs_su2_mps"), "--su2-es", str(es_path),
                 "--su2-one-body", str(one_body_path), "--cuts", str(Ly)])
    with np.load(es_path) as z:
        p, dN, twoS, weight = np.exp(-z["eps_1"]), z["dN_1"], z["twoS_1"], float(z["weight_1"])
        assert float(z["entropy_1"]) == pytest.approx(float(-(p * np.log(p)).sum()), abs=1e-10)
    assert weight == pytest.approx(1.0, abs=1e-8)
    psi = vector.reshape(4**Ly, -1)
    n_up, n_dn = _left_sector_labels(Ly)
    for nu, nd in sorted(set(zip(n_up.tolist(), n_dn.tolist()))):
        s2 = np.linalg.svd(psi[(n_up == nu) & (n_dn == nd)], compute_uv=False) ** 2
        have = p[(dN == nu + nd - Ly) & (twoS == nu - nd)]
        np.testing.assert_allclose(np.sort(have[have > 1e-10]), np.sort(s2[s2 > 1e-10]), atol=1e-8)
    with np.load(one_body_path) as z:
        G = z["one_body"]
    for s in (0, 1):
        fock = np.array([[np.vdot(vector, cf.cdag(n, i, s) @ (cf.c(n, j, s) @ vector)) for j in range(n)]
                         for i in range(n)])
        np.testing.assert_allclose(G[s], fock, atol=1e-8)


def test_su2_fidelity_reward_moves_toward_the_loaded_state(tmp_path, monkeypatch, capsys):
    """hofstadter_cylinder_trial.py --su2-fidelity-reward on a saved SU(2) ground state of the YC3 x 2 cylinder: SU(2)
    sweeps at 2 multiplets in <H> - lambda |<loaded|psi>|^2. Without the reward the sweeps minimise the energy; with a
    large one the swept state has at least that fidelity with the loaded state and at least the compression's (block2's
    projection term with a negative weight rewards the overlap, it does not penalise it), at an energy no lower. Every
    swept state's fidelity is printed; --ring-modulation runs together with the reward; a negative reward is refused."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    Lx, Ly, u = 2, 3, 8.0
    h1 = triangular_flux_cylinder(Lx, Ly, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")  # main()'s
    h = h1[0] if h1.ndim == 3 else h1
    n = Lx * Ly
    runs, scratch = tmp_path / "YC3x2", tmp_path / "b2"
    runs.mkdir()
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=2,
                        stack_mem=1 << 30)
    try:
        driver.initialize_system(n_sites=n, n_elec=n, spin=0)
        mpo = script.su2_hamiltonian_mpo(driver, h, u)
        ket = driver.get_random_mps(tag="KET", bond_dim=32, nroots=1)
        driver.dmrg(mpo, ket, n_sweeps=12, bond_dims=[32] * 12, noises=[1e-4] * 4 + [0.0] * 8, thrds=[1e-12] * 12,
                    iprint=0)
        energy = script.expectation_energy(driver, mpo, driver.get_identity_mpo(), ket).real
        script.save_state(driver, scratch, ket, runs / "gs_su2_mps")
        np.savez(runs / "gs_su2.npz", Lx=Lx, Ly=Ly, U=u, energy=np.array([energy]), discarded=np.array([0.0]),
                 done=np.array(["converged"]))
    finally:
        driver.finalize()
    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "main"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    base = ["--Lx", str(Lx), "--Ly", str(Ly), "--su2-mps", str(runs / "gs_su2_mps"), "--su2-bond", "2", "--no-trial"]

    def swept(*extra):
        script.main(base + ["--su2-noisy-sweeps", "2", "--su2-max-sweeps", "8", *extra])
        out = capsys.readouterr().out
        fidelity = float(re.search(r"swept state against the loaded one: \|<loaded\|trial>\| / norms = ([0-9.]+)",
                                   out).group(1))
        e = float(re.search(r"SU\(2\) DMRG at 2 multiplets: .*?<H> = (-?\d+\.\d+)", out).group(1))
        return fidelity, e

    script.main(base + ["--su2-noisy-sweeps", "0", "--su2-max-sweeps", "0"])
    compression = float(re.search(r"compression only \(no sweeps\): \|<loaded\|trial>\| / norms = ([0-9.]+)",
                                  capsys.readouterr().out).group(1))
    f_energy, e_energy = swept()
    # the energy-optimised state at this bond is far less faithful than the compression (the premise of the study);
    # the reward moves the sweeps towards the loaded state at a higher energy. It need not reach the compression's
    # fidelity at 2 multiplets (job 7543579: 0.739 against 0.953; the energy optimum 0.052)
    assert f_energy < compression
    f_reward, e_reward = swept("--su2-fidelity-reward", "50")
    assert f_reward > f_energy + 0.1
    assert e_energy <= e_reward + 1e-8
    assert 0.0 < f_energy <= 1.0 + 1e-12 and 0.0 < f_reward <= 1.0 + 1e-12
    f_mod, _ = swept("--su2-fidelity-reward", "50", "--ring-modulation", "0.3")
    assert 0.0 < f_mod <= 1.0 + 1e-12
    with pytest.raises(SystemExit):
        script.main(base + ["--su2-fidelity-reward", "-1"])


# ---------------------------------------------------------------------------------------------
# 8. The better-trial tests (notes/trial_fidelity_and_symmetry.md Section 11): block2 options
# ---------------------------------------------------------------------------------------------


def _saved_su2_ground_state(tmp_path, script, u, name="gs_su2", done="converged"):
    """An SU(2) ground state of the YC3 x 2 cylinder (divic gauge, main()'s for --su2-mps), saved in cylinder_pumping.py's
    format with its run npz, and its Fock vector (exact SZ conversion, from_block2_mps). Returns (mps dir, <H>, vector,
    h1)."""
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    from trot.gmps.block2_tools import from_block2_mps

    h1 = triangular_flux_cylinder(LX, LY, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    h = h1[0] if h1.ndim == 3 else h1
    runs, scratch = tmp_path / "YC3x2", tmp_path / f"b2_{name}"
    runs.mkdir(exist_ok=True)
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=2,
                        stack_mem=1 << 30)
    driver.initialize_system(n_sites=L, n_elec=L, spin=0)
    mpo = script.su2_hamiltonian_mpo(driver, h, u)
    ket = driver.get_random_mps(tag="KET", bond_dim=32, nroots=1)
    driver.dmrg(mpo, ket, n_sweeps=12, bond_dims=[32] * 12, noises=[1e-4] * 4 + [0.0] * 8, thrds=[1e-12] * 12,
                iprint=0)
    energy = script.expectation_energy(driver, mpo, driver.get_identity_mpo(), ket).real
    script.save_state(driver, scratch, ket, runs / f"{name}_mps")
    np.savez(runs / f"{name}.npz", Lx=LX, Ly=LY, U=u, energy=np.array([energy]), discarded=np.array([0.0]),
             done=np.array([done]))
    driver.mps_change_to_sz(ket, "ZKET")
    sz = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ | SymmetryTypes.CPX, n_threads=2,
                    stack_mem=1 << 30)
    try:
        sz.initialize_system(n_sites=L, n_elec=L, spin=0)
        tensors, _ = from_block2_mps(sz, sz.load_mps("ZKET"), cpx=True)
    finally:
        sz.finalize()
    vector = cf.mps_vector(tensors)
    return runs / f"{name}_mps", energy, vector / np.linalg.norm(vector), h


def _fock_translations(vector):
    shift = lambda site: (site // LY) * LY + (site % LY + 1) % LY  # noqa: E731
    powers = [vector]
    for _ in range(LY - 1):
        powers.append(_translate(powers[-1], shift))
    return np.array([np.vdot(vector, p) for p in powers])


def test_reference_fidelity_translation_overlaps_and_measured_trials(tmp_path, monkeypatch, capsys):
    """hofstadter_cylinder_trial.py --reference-su2 / --translation-overlaps / --measure-trials on the YC3 x 2
    cylinder: a saved SU(2) ground state measured as it is (--no-trial) has fidelity 1 with itself and the Fock
    space's <psi|T_y^m|psi> (ring_translation.py's block transfer on the block2 state, the D1000 path); a trial file
    of another state (the U = 4 ground state, run at U = 8) gets its Fock <H>, fidelity with the reference and
    translation overlaps, and --rewrite-dir writes it again with block2's one-body (the Fock one)."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    ref_dir, energy, ref_vector, h = _saved_su2_ground_state(tmp_path, script, 8.0)
    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "main"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    capsys.readouterr()
    translation = tmp_path / "translation_ref.json"
    script.main(["--Lx", str(LX), "--Ly", str(LY), "--su2-mps", str(ref_dir), "--no-trial", "--reference-su2",
                 str(ref_dir), "--translation-overlaps", str(translation)])
    out = capsys.readouterr().out
    assert float(re.search(r"\|<ref\|state>\| / norms = ([0-9.]+)", out).group(1)) == pytest.approx(1.0, abs=1e-8)
    (state,) = json.loads(translation.read_text())["states"]
    got = np.array([complex(*x) for x in state["overlaps"]])
    np.testing.assert_allclose(got, _fock_translations(ref_vector), atol=1e-8)
    assert sum(state["k_weights"]) == pytest.approx(1.0, abs=1e-10)

    other = cf.ground_state(h, 4.0, 3, 3)[1]  # a trial that is not the reference
    tensors, charges = cf.exact_mps(other, L, 3, 3)
    trial_file = save_trial_file(tmp_path / "trials" / "other.npz", tensors, charges, h1=h, u=8.0, nelec=(3, 3),
                                 meta=dict(Lx=LX, Ly=LY, note="U = 4 ground state"))
    measured, rewrite = tmp_path / "measured.json", tmp_path / "rewritten"
    script.main(["--Lx", str(LX), "--Ly", str(LY), "--U", "8", "--gauge", "divic", "--measure-trials",
                 str(trial_file), "--reference-su2", str(ref_dir), "--translation-overlaps",
                 str(tmp_path / "unused.json"), "--measure-out", str(measured), "--rewrite-dir", str(rewrite),
                 "--expectations", "one_body"])
    (row,) = json.loads(measured.read_text())["trials"]
    assert row["energy"] == pytest.approx(np.vdot(other, cf.hamiltonian(h, 8.0) @ other).real, abs=1e-8)
    assert row["reference_fidelity"] == pytest.approx(abs(np.vdot(ref_vector, other)), abs=1e-8)
    assert row["reference_fidelity"] < 1 - 1e-4
    np.testing.assert_allclose([complex(*x) for x in row["translation"]["overlaps"]], _fock_translations(other),
                               atol=1e-8)
    from trot.gmps.trial_files import read_trial_file

    data = read_trial_file(rewrite / "other.npz")
    assert data["rdm1"] is not None and data["meta"]["measured_from"] == str(trial_file)
    G = data["expectations"]["one_body"]
    for s in (0, 1):
        fock = np.array([[np.vdot(other, cf.cdag(L, i, s) @ (cf.c(L, j, s) @ other)) for j in range(L)]
                         for i in range(L)])
        np.testing.assert_allclose(G[s], fock, atol=1e-8)
    with pytest.raises(SystemExit):  # measurements of trial files only
        script.main(["--Lx", str(LX), "--Ly", str(LY), "--U", "8", "--measure-trials", str(trial_file), "--out",
                     str(tmp_path / "x.npz")])


def test_spin_model_and_sw_dressing_match_the_fock_space(tmp_path, monkeypatch, capsys):
    """hofstadter_cylinder_trial.py --spin-model 3 --sw-dress on the YC3 x 2 cylinder at U = 20: the DMRG state is the
    ground state M of the third-order effective spin model (strong_coupling.py, singly occupied), and the trial is
    e^S |M> (block2 td_dmrg) as the Fock space's expm(S) M, with its Hubbard <H> as the trial energy."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    import scipy.linalg

    from tests.test_strong_coupling import _direct_series, _expressions_operator, _sector, sc
    from trot.gmps.trial_files import read_trial_file

    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    u = 20.0
    h = triangular_flux_cylinder(LX, LY, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    idx, doublons = _sector(L, singlet_sector=True)
    P = doublons == 0
    (H2, H3), _, _ = _direct_series(h, u, 3, singlet_sector=True)
    e, W = np.linalg.eigh(H2 + H3)
    assert e[1] - e[0] > 1e-3 * abs(e[0])  # a unique M
    M = np.zeros(len(idx), dtype=complex)
    M[P] = W[:, 0]
    S = _expressions_operator(L, sc.sw_generator_terms(h, u))[idx][:, idx].toarray()
    expected = np.zeros(4**L, dtype=complex)
    expected[idx] = scipy.linalg.expm(S) @ M
    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "main"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    out_file = tmp_path / "sw.npz"
    script.main(["--Lx", str(LX), "--Ly", str(LY), "--U", str(u), "--gauge", "divic", "--n-up", "3", "--n-down", "3",
                 "--spin-model", "3", "--bond-dims", "64", "--sweeps", "4", "--final-sweeps", "8", "--sw-dress",
                 "--sw-steps", "8", "--sw-bond", "256", "--expectations", "one_body", "--out", str(out_file)])
    out = capsys.readouterr().out
    assert "spin-model state M" in out and "--sw-dress: e^S |M>" in out
    data = read_trial_file(out_file)
    v = cf.mps_vector(data["tensors"])
    v /= np.linalg.norm(v)
    assert abs(np.vdot(expected, v)) == pytest.approx(1.0, abs=1e-6)
    assert data["energy"] == pytest.approx(np.vdot(v, cf.hamiltonian(h, u) @ v).real, abs=1e-8)
    assert data["meta"]["spin_model"] == 3 and data["meta"]["sw_dress"]
    assert data["meta"]["spin_double"] < 1e-8  # M singly occupied
    assert data["meta"]["sw_norm_ratio"] == pytest.approx(1.0, abs=1e-6)  # unitary, no truncation at bond 256
    with pytest.raises(SystemExit):  # the dressing needs a spin-model state
        script.main(["--Lx", str(LX), "--Ly", str(LY), "--U", str(u), "--sw-dress", "--out", str(out_file)])


def test_su2_final_noise_and_an_unconverged_parent(tmp_path, monkeypatch, capsys):
    """--su2-final-noise keeps the noise on in the last SU(2) sweeps (test 2); a state swept a fixed number of times
    (--su2-tol 0, a short parent: test 1) is saved as not converged, which --su2-mps refuses unless
    --allow-unconverged."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    gs_dir, _, _, _ = _saved_su2_ground_state(tmp_path, script, 8.0)
    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "main"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    capsys.readouterr()
    parent = tmp_path / "YC3x2" / "gs_short_mps"
    script.main(["--Lx", str(LX), "--Ly", str(LY), "--su2-mps", str(gs_dir), "--su2-bond", "2", "--su2-noisy-sweeps",
                 "0", "--su2-max-sweeps", "4", "--su2-tol", "0", "--su2-final-noise", "1e-2", "--su2-save-mps",
                 str(parent), "--no-trial"])
    out = capsys.readouterr().out
    assert "with noise 0.01 (--su2-final-noise)" in out and "NOT CONVERGED" in out
    with np.load(parent.with_name("gs_short.npz")) as z:
        assert [str(x) for x in z["done"]] == ["not converged"]
    with pytest.raises(SystemExit):
        script.main(["--Lx", str(LX), "--Ly", str(LY), "--su2-mps", str(parent), "--no-trial"])
    script.main(["--Lx", str(LX), "--Ly", str(LY), "--su2-mps", str(parent), "--allow-unconverged", "--no-trial"])
    assert "loaded anyway (--allow-unconverged" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # the final noise belongs to the --su2-bond sweeps
        script.main(["--Lx", str(LX), "--Ly", str(LY), "--su2-mps", str(gs_dir), "--su2-final-noise", "1e-3",
                     "--no-trial"])


# ---------------------------------------------------------------------------------------------
# 9. Reference-free trial optimisation at the trial bond (notes/trial_fidelity_and_symmetry.md Section 12)
# ---------------------------------------------------------------------------------------------


def _su2_to_fock(driver, scratch, states):
    """The Fock vectors (normalised) of SU(2) states of the YC3 x 2 singlet sector: each converted exactly to SZ
    (mps_change_to_sz) and exported by an SZ driver on the same scratch (as _saved_su2_ground_state)."""
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    from trot.gmps.block2_tools import from_block2_mps

    for k, state in enumerate(states):
        driver.mps_change_to_sz(state, f"ZFOCK{k}")
    sz = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ | SymmetryTypes.CPX, n_threads=2,
                    stack_mem=1 << 30)
    vectors = []
    try:
        sz.initialize_system(n_sites=L, n_elec=L, spin=0)
        for k in range(len(states)):
            tensors, _ = from_block2_mps(sz, sz.load_mps(f"ZFOCK{k}"), cpx=True, tag=f"EXPORT{k}")
            v = cf.mps_vector(tensors)
            vectors.append(v / np.linalg.norm(v))
    finally:
        sz.finalize()
    return vectors


def test_su2_spin_dot_gives_s2_and_the_cut_fluctuation(tmp_path):
    """The SU(2) spin terms of --su2-cut-spin (hofstadter_cylinder_trial.SU2_SPIN_DOT): sum_ij S_i . S_j built from
    them is S^2 = 2 on any S = 1 state (block2's get_spin_square_mpo agrees), and on the singlet ground state the
    cut sum of cut_spin_weights is 3 F_S = 3 <(S^z_L)^2> of the Fock space at the cut after ring 0, the number
    cut_fs_meter prints. cut_spin_weights counts the cuts left of which both sites lie."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    Lx4, Ly3 = 4, 3
    w = script.cut_spin_weights(Lx4, Ly3)
    ring = np.arange(Lx4 * Ly3) // Ly3
    want = np.array([[sum(max(ring[i], ring[j]) < c for c in range(1, Lx4)) for j in range(Lx4 * Ly3)]
                     for i in range(Lx4 * Ly3)], dtype=float)
    np.testing.assert_array_equal(w, want)
    np.testing.assert_array_equal(script.cut_spin_weights(Lx4, Ly3, [2]), (np.maximum.outer(ring, ring) < 2) * 1.0)
    assert script.bulk_ring_cuts(40) == list(range(10, 31)) and script.bulk_ring_cuts(2) == [1]

    triplet = DMRGDriver(scratch=str(tmp_path / "b2t"), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=2,
                         stack_mem=1 << 30)
    try:
        triplet.initialize_system(n_sites=L, n_elec=L, spin=2)  # S = 1
        identity = triplet.get_identity_mpo()
        ket = triplet.get_random_mps(tag="KET", bond_dim=16, nroots=1)
        b = triplet.expr_builder()
        ii, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
        script.add_su2_spin_dot(b, ii.ravel(), jj.ravel(), np.ones(L * L))
        total = triplet.get_mpo(b.finalize(), iprint=0)
        norm = complex(triplet.expectation(ket, identity, ket)).real
        assert complex(triplet.expectation(ket, total, ket)).real / norm == pytest.approx(2.0, abs=1e-8)
        assert script.spin_square(triplet, triplet.get_spin_square_mpo(iprint=0), identity, ket) == pytest.approx(
            2.0, abs=1e-8)
    finally:
        triplet.finalize()

    h = triangular_flux_cylinder(LX, LY, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    h = h[0] if h.ndim == 3 else h
    scratch = tmp_path / "b2s"
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=2,
                        stack_mem=1 << 30)
    driver.initialize_system(n_sites=L, n_elec=L, spin=0)
    identity = driver.get_identity_mpo()
    ket = driver.get_random_mps(tag="KET", bond_dim=32, nroots=1)
    driver.dmrg(script.su2_hamiltonian_mpo(driver, h, 8.0), ket, n_sweeps=12, bond_dims=[32] * 12,
                noises=[1e-4] * 4 + [0.0] * 8, thrds=[1e-12] * 12, iprint=0)
    b = driver.expr_builder()
    script.su2_cut_spin_terms(b, LX, LY, 1.0)
    cut_mpo = driver.get_mpo(b.finalize(), iprint=0)
    norm = complex(driver.expectation(ket, identity, ket)).real
    cut_sum = complex(driver.expectation(ket, cut_mpo, ket)).real / norm
    meter = script.cut_fs_meter(driver, identity, LX, LY)(ket)
    (vector,) = _su2_to_fock(driver, scratch, [ket])
    occ = cf.occupations(L)
    sz_left = 0.5 * (occ[:, 0:2 * LY:2] - occ[:, 1:2 * LY:2]).sum(axis=1)
    f_s = float(np.abs(vector) ** 2 @ sz_left**2)
    assert f_s > 0.1  # a cut through singlet bonds: the check below is not trivial
    assert cut_sum == pytest.approx(3.0 * f_s, abs=1e-8)
    assert meter == pytest.approx(f_s, abs=1e-8)


@pytest.mark.parametrize("method", ["tdvp", "rk4"])
def test_imaginary_time_filter_matches_the_fock_space(tmp_path, method):
    """filtered_fixed_point's imaginary-time step at a bond that truncates nothing (the YC3 x 2 cylinder, 32
    multiplets): from the U = 4 singlet ground state, one iteration at U = 8 gives the Fock space's
    expm(-tau H) |start> (normalised) and its energy, for TDVP and RK4 (block2 td_dmrg with a real step).

    Not to machine precision: td-DMRG evolves inside the bond structure the start state has (a ground state has
    Schmidt ranks below 32 at some bonds), and both integrators leave the same 1e-5 infidelity at dt = 0.005 (job
    7597057: 8.0e-6 TDVP, 1.05e-5 RK4), the projection error, not the step. So: the overlap to 1e-4, block2's <H>
    equal to the Fock energy of the same vector, and 99% of the exact filter's energy drop."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    h = triangular_flux_cylinder(LX, LY, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    h = h[0] if h.ndim == 3 else h
    tau = 0.4
    scratch = tmp_path / "b2"
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=2,
                        stack_mem=1 << 30)
    driver.initialize_system(n_sites=L, n_elec=L, spin=0)
    identity = driver.get_identity_mpo()
    mpo = script.su2_hamiltonian_mpo(driver, h, 8.0)
    start = driver.get_random_mps(tag="START", bond_dim=32, nroots=1)
    driver.dmrg(script.su2_hamiltonian_mpo(driver, h, 4.0), start, n_sweeps=12, bond_dims=[32] * 12,
                noises=[1e-4] * 4 + [0.0] * 8, thrds=[1e-12] * 12, iprint=0)
    filtered, info = script.filtered_fixed_point(driver, mpo, identity, driver.copy_mps(start, tag="KET"), tau=tau,
                                                 dt=0.005, bond=32, filter_bond=32, iters=1, tol=0.0, method=method,
                                                 say=lambda line: None)
    (row,) = info["su2_filter_iterations"]
    v_start, v_filtered = _su2_to_fock(driver, scratch, [start, filtered])
    idx = cf.sector_indices(L, 3, 3)
    H = cf.hamiltonian(h, 8.0)[idx][:, idx].toarray()
    w = scipy.linalg.expm(-tau * H) @ v_start[idx]
    w /= np.linalg.norm(w)
    e_start, e_exact = np.vdot(v_start[idx], H @ v_start[idx]).real, np.vdot(w, H @ w).real
    assert e_start - e_exact > 1e-2  # the filter does something
    assert abs(np.vdot(w, v_filtered[idx])) == pytest.approx(1.0, abs=1e-4)
    e_filtered = np.vdot(v_filtered[idx], H @ v_filtered[idx]).real
    assert row["filtered_energy"] == pytest.approx(e_filtered, abs=1e-8)  # block2's <H> of the same state
    assert abs(row["filtered_energy"] - e_exact) < 0.01 * (e_start - e_exact)
    assert row["energy"] == pytest.approx(row["filtered_energy"], abs=1e-8)  # bond 32 truncates nothing
    assert info["su2_filter_steps"] == 80 and info["su2_filter_method"] == method


def test_filtered_fixed_point_and_cut_spin_reward_at_a_small_bond(tmp_path, monkeypatch, capsys):
    """hofstadter_cylinder_trial.py --su2-filter-tau and --su2-cut-spin at 2 multiplets on the YC3 x 2 cylinder
    (U = 8). Energy sweeps at this bond lose the fidelity the compression has (0.05 against 0.95, the premise of
    Section 12); the filtered fixed point (tau 5, working bond 32) keeps it. The cut-spin reward does not lower the
    swept state's bulk F_S, at an energy no lower than without it (the variational order of the two minima). Options
    in the wrong combination are refused."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    gs_dir, _, _, _ = _saved_su2_ground_state(tmp_path, script, 8.0)
    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "main"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    capsys.readouterr()
    base = ["--Lx", str(LX), "--Ly", str(LY), "--su2-mps", str(gs_dir), "--su2-bond", "2", "--no-trial"]
    number = r"(-?\d+\.\d+(?:e[-+]\d+)?)"

    script.main(base + ["--su2-noisy-sweeps", "0", "--su2-max-sweeps", "0"])
    compression = float(re.search(r"compression only \(no sweeps\): \|<loaded\|trial>\| / norms = " + number,
                                  capsys.readouterr().out).group(1))
    script.main(base + ["--su2-noisy-sweeps", "2", "--su2-max-sweeps", "8"])
    swept = float(re.search(r"swept state against the loaded one: \|<loaded\|trial>\| / norms = " + number,
                            capsys.readouterr().out).group(1))
    script.main(base + ["--su2-noisy-sweeps", "0", "--su2-max-sweeps", "0", "--su2-filter-tau", "5",
                        "--su2-filter-bond", "32", "--su2-filter-dt", "0.05", "--su2-filter-iters", "4"])
    out = capsys.readouterr().out
    assert "filter iteration 1:" in out and "bulk mean F_S" in out
    filtered = float(re.search(r"SU\(2\) filtered trial: .*?\|<loaded\|trial>\| / norms = " + number, out).group(1))
    assert swept < compression
    assert filtered > 0.8 and filtered > swept + 0.3

    def cut_run(mu):
        script.main(base + ["--su2-noisy-sweeps", "2", "--su2-max-sweeps", "8", "--su2-cut-spin", mu])
        text = capsys.readouterr().out
        f_s = float(re.search(r"SU\(2\) swept state: bulk mean F_S = " + number, text).group(1))
        energy = float(re.search(r"SU\(2\) DMRG at 2 multiplets: .*?<H> = " + number, text).group(1))
        return f_s, energy

    f_none, e_none = cut_run("1e-9")
    f_cut, e_cut = cut_run("5")
    assert f_cut >= f_none - 1e-6
    assert e_cut >= e_none - 1e-8
    for bad in (["--su2-noisy-sweeps", "2", "--su2-filter-tau", "1"],  # the fixed point, not swept
                ["--su2-noisy-sweeps", "2", "--su2-cut-spin", "-1"],  # a reward
                ["--su2-noisy-sweeps", "0", "--su2-max-sweeps", "0", "--su2-filter-bond", "8"]):  # without tau
        with pytest.raises(SystemExit):
            script.main(base + bad)


def test_windowed_cut_spin_is_local_and_matches_the_fock_space(tmp_path):
    """--su2-cut-spin-window W (windowed_cut_spin_weights): sum_c -S_L^W(c) . S_R^W(c), the spin of the W rings on
    each side of each cut.

    (1) The weights: -1/2 per ordered pair and cut from a direct count; none inside a ring or 2 W rings apart or more;
    at W = 2 the pairs 1, 2, 3 rings apart straddle 1, 2, 1 windowed cuts. The largest row sum does not grow with the
    length, while the full cut_spin_weights' grows as Lx^2 (the runaway of notes Section 12).
    (2) On a singlet (the U = 8 ground state of the 6 sites, read as 3 rings of 2 sites), the SU(2) MPO of the windowed
    sum and cut_fs_meter's windowed mean equal the Fock space's -3 sum_c sum_{i in L_W(c), j in R_W(c)} <S^z_i S^z_j>
    (<S_i . S_j> = 3 <S^z_i S^z_j> in a singlet), counted directly. At W = 1 this differs from the full F_S (rings 0
    and 2 are correlated); at W >= Lx it equals it."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    for lx, ly, window in ((6, 2, 1), (6, 2, 2), (8, 3, 3), (3, 2, 5)):
        w = script.windowed_cut_spin_weights(lx, ly, window)
        ring = np.arange(lx * ly) // ly
        want = np.zeros((lx * ly, lx * ly))
        for i in range(lx * ly):
            for j in range(lx * ly):
                a, b = sorted((ring[i], ring[j]))
                want[i, j] = -0.5 * sum(c - window <= a < c <= b < c + window for c in range(1, lx))
        np.testing.assert_array_equal(w, want)
        apart = np.abs(np.subtract.outer(ring, ring))
        assert not w[(apart == 0) | (apart >= 2 * window)].any()
    chain = script.windowed_cut_spin_weights(8, 1, 2)
    assert [-2 * chain[3, j] for j in (4, 5, 6, 7)] == [1.0, 2.0, 1.0, 0.0]

    def widest(weights):
        return np.abs(weights).sum(axis=1).max()

    assert widest(script.windowed_cut_spin_weights(10, 3, 2)) == widest(script.windowed_cut_spin_weights(40, 3, 2))
    assert widest(script.cut_spin_weights(40, 3)) > 10 * widest(script.cut_spin_weights(10, 3))

    h = triangular_flux_cylinder(LX, LY, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    h = h[0] if h.ndim == 3 else h
    scratch = tmp_path / "b2w"
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=2,
                        stack_mem=1 << 30)
    driver.initialize_system(n_sites=L, n_elec=L, spin=0)
    identity = driver.get_identity_mpo()
    ket = driver.get_random_mps(tag="KET", bond_dim=32, nroots=1)
    driver.dmrg(script.su2_hamiltonian_mpo(driver, h, 8.0), ket, n_sweeps=12, bond_dims=[32] * 12,
                noises=[1e-4] * 4 + [0.0] * 8, thrds=[1e-12] * 12, iprint=0)
    norm = complex(driver.expectation(ket, identity, ket)).real
    lx, ly = 3, 2  # the same 6 sites, read as 3 rings of 2
    b = driver.expr_builder()
    script.su2_cut_spin_terms(b, lx, ly, 1.0, window=1)
    windowed_sum = complex(driver.expectation(ket, driver.get_mpo(b.finalize(), iprint=0), ket)).real / norm
    meter = {window: script.cut_fs_meter(driver, identity, lx, ly, window)(ket) for window in (0, 1, 3)}
    (vector,) = _su2_to_fock(driver, scratch, [ket])
    occ = cf.occupations(L)
    sz = 0.5 * (occ[:, 0::2] - occ[:, 1::2])  # site i: columns 2 i (up) and 2 i + 1 (down)
    zz = sz.T @ (np.abs(vector)[:, None] ** 2 * sz)  # <S^z_i S^z_j>
    ring = np.arange(L) // ly

    def direct(window):  # -sum_c <S_L^W(c) . S_R^W(c)> over the cuts 1, 2 (bulk_ring_cuts(3))
        total = 0.0
        for c in (1, 2):
            left = np.nonzero((ring >= c - window) & (ring < c))[0]
            right = np.nonzero((ring >= c) & (ring < c + window))[0]
            total -= 3.0 * zz[np.ix_(left, right)].sum()
        return total

    assert script.bulk_ring_cuts(lx) == [1, 2]
    assert windowed_sum == pytest.approx(direct(1), abs=1e-8)
    assert meter[1] == pytest.approx(direct(1) / 3.0 / 2, abs=1e-8)
    f_s = [float(np.abs(vector) ** 2 @ sz[:, ring < c].sum(axis=1) ** 2) for c in (1, 2)]
    assert meter[0] == pytest.approx(np.mean(f_s), abs=1e-8)  # the full F_S
    assert meter[3] == pytest.approx(meter[0], abs=1e-8)  # windows covering the cylinder: the full sum on a singlet
    assert abs(meter[1] - meter[0]) > 1e-4  # the window matters here


def test_windowed_cut_spin_reward_options(tmp_path, monkeypatch, capsys):
    """hofstadter_cylinder_trial.py --su2-cut-spin MU --su2-cut-spin-window W at 2 multiplets on the YC3 x 2 cylinder
    (2 rings: W = 1 covers it, so the windowed and the full F_S agree on the singlet): the sweeps run, the log gives
    both F_S values before and after and the reference's (--reference-su2), the reward does not lower the windowed
    F_S, and the window is refused without the reward or below 0."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    gs_dir, _, _, _ = _saved_su2_ground_state(tmp_path, script, 8.0)
    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "main"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    capsys.readouterr()
    base = ["--Lx", str(LX), "--Ly", str(LY), "--su2-mps", str(gs_dir), "--su2-bond", "2", "--no-trial",
            "--su2-noisy-sweeps", "2", "--su2-max-sweeps", "8"]
    number = r"(-?\d+\.\d+(?:e[-+]\d+)?)"

    def windowed_run(mu, *extra):
        script.main(base + ["--su2-cut-spin", mu, "--su2-cut-spin-window", "1", *extra])
        text = capsys.readouterr().out
        assert "--su2-cut-spin-window 1: the sweeps minimise" in text and "WARNING: unbounded" not in text
        swept = re.search(r"SU\(2\) swept state: bulk mean F_S = " + number + r" .*?within 1 rings of the cut "
                          + number, text)
        return text, float(swept.group(1)), float(swept.group(2))

    text, f_none, f_none_w = windowed_run("1e-9", "--reference-su2", str(gs_dir))
    assert f_none_w == pytest.approx(f_none, abs=1e-8)
    reference = re.search(r"reference .*?: bulk mean F_S = " + number + r", within 1 rings of the cut " + number,
                          text)
    assert reference is not None
    assert float(reference.group(2)) == pytest.approx(float(reference.group(1)), abs=1e-8)
    _, f_cut, f_cut_w = windowed_run("5")
    assert f_cut_w >= f_none_w - 1e-6
    script.main(base + ["--su2-cut-spin", "1e-9"])
    assert "WARNING: unbounded" in capsys.readouterr().out
    for bad in (["--su2-cut-spin-window", "1"], ["--su2-cut-spin", "1", "--su2-cut-spin-window", "-1"]):
        with pytest.raises(SystemExit):
            script.main(base + bad)


def test_state_averaged_root_extraction_is_the_ground_state(tmp_path, monkeypatch, capsys):
    """hofstadter_cylinder_trial.py --nroots 3 on the YC3 x 2 cylinder (U = 8, singlet sector, bond 64: no truncation):
    extract_lowest_root keeps the extracted root closest to the lowest state-averaged energy, and the trial is the
    Fock ground state with its energy; every candidate is in the meta."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    from trot.gmps.trial_files import read_trial_file

    script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    h = triangular_flux_cylinder(LX, LY, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    h = h[0] if h.ndim == 3 else h
    e0, psi = cf.ground_state(h, 8.0, 3, 3)
    idx = cf.sector_indices(L, 3, 3)
    levels = np.linalg.eigvalsh(cf.hamiltonian(h, 8.0)[idx][:, idx].toarray())
    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "main"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    out_file = tmp_path / "sa.npz"
    script.main(["--Lx", str(LX), "--Ly", str(LY), "--U", "8", "--gauge", "divic", "--n-up", "3", "--n-down", "3",
                 "--nroots", "3", "--root-weights", "0.6", "0.2", "0.2", "--bond-dims", "64", "--sweeps", "6",
                 "--final-sweeps", "10", "--expectations", "one_body", "--out", str(out_file)])
    out = capsys.readouterr().out
    assert "extracted lowest root" in out
    data = read_trial_file(out_file)
    v = cf.mps_vector(data["tensors"])
    v /= np.linalg.norm(v)
    assert data["energy"] == pytest.approx(e0, abs=1e-7)
    if levels[1] - levels[0] > 1e-6:
        assert abs(np.vdot(psi, v)) == pytest.approx(1.0, abs=1e-6)
    sa = data["meta"]["state_averaged"]
    assert sa["nroots"] == 3 and len(sa["extraction"]) >= 3
    np.testing.assert_allclose(sorted(sa["root_energies"]), levels[:3], atol=1e-6)


def test_trial_compare_split_only(tmp_path):
    """trial_compare.py --split-only on a trial file and a --su2-one-body style file of the same YC3 x 2 state: the
    kinetic energy (total and per family) is sum_s h_s G_s, the double occupancy per site the Fock space's, the bulk
    per-bond means and anisotropies are those of the bond energies, missing files are skipped, the CSV is written."""
    tc = _load_module("trial_compare", HOFSTADTER / "trial_compare.py")
    from trot.gmps.hofstadter.hofstadter_observables import bond_energies, x_bonds

    h = triangular_flux_cylinder(LX, LY, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    h = h[0] if h.ndim == 3 else h
    _, vector = cf.ground_state(h, 8.0, 3, 3)
    G = cf.one_body_mixed(vector, vector, L)
    energy = float(np.vdot(vector, cf.hamiltonian(h, 8.0) @ vector).real)
    tensors, charges = cf.exact_mps(vector, L, 3, 3)
    trial = save_trial_file(tmp_path / "t.npz", tensors, charges, h1=h, u=8.0, nelec=(3, 3), energy=energy,
                            meta=dict(Lx=LX, Ly=LY), expectations=dict(one_body=G))
    np.savez(tmp_path / "ob.npz", one_body=G, h1=h, u=np.asarray(8.0), Lx=LX, Ly=LY, energy=energy)
    csv_path = tmp_path / "split.csv"
    rows = tc.main(["--split-only", "--states", f"trial={trial}", f"one_body={tmp_path / 'ob.npz'}",
                    f"gone={tmp_path / 'missing.npz'}", "--skip-missing", "--csv", str(csv_path)])
    assert [r["label"] for r in rows] == ["trial", "one_body"]
    kinetic = sum(np.real(np.sum(h * G[s])) for s in (0, 1))
    occ = cf.occupations(L)
    double = float(np.abs(vector) ** 2 @ (occ[:, 0::2] * occ[:, 1::2]).sum(axis=1)) / L
    a1, a1a2, ring = x_bonds(LX, LY)
    for r in rows:
        assert r["kinetic"] == pytest.approx(kinetic, abs=1e-10)
        assert r["kinetic_a1"] + r["kinetic_a1a2"] + r["kinetic_ring"] == pytest.approx(kinetic, abs=1e-10)
        assert r["double"] == pytest.approx(double, abs=1e-10)
        assert r["bulk_ring"] == pytest.approx(float(np.mean(bond_energies(G, h, ring))), abs=1e-12)
        assert r["bulk_a1"] == pytest.approx(float(np.mean(bond_energies(G, h, a1))), abs=1e-12)
        assert r["aniso_ring"] == pytest.approx(r["bulk_ring"] / r["bulk_a1"] - 1.0, abs=1e-12)
    assert csv_path.read_text().splitlines()[0].startswith("label,path,energy,kinetic")
    with pytest.raises(SystemExit):
        tc.main(["--split-only", "--states", f"gone={tmp_path / 'missing.npz'}"])
