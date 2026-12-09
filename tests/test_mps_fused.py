"""The fused sector measurement (one walker conversion for the energy and every observable,
trot.meas.mps.sector_fused_measurement) and the "two_point" energy kernel (no H|trial>: the local energy from the mixed
one-body G within the hopping range and the double occupancy, trot.gmps.engine.two_point_energy).

Oracles: Fock-space vectors (tests/helpers/complex_fock.py) for the energies, and the separately tested per-observable
kernels (BATCHED_OBSERVABLES, kernels.energies) for the fused values.
"""

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.helpers import complex_fock as cf
from trot.core.ops import k_energy
from trot.core.system import System
from trot.gmps import engine
from trot.gmps.driver import prepare_mps_cpmc, run_prepared
from trot.ham.flux_lattices import cylinder_u_ramp, triangular_flux_cylinder
from trot.ham.hubbard import HamHubbard, square_hopping_matrix
from trot.meas import mps as meas_mps
from trot.meas.mps import BATCHED_OBSERVABLES, EntanglementSpec, TwoPointSpec, make_mps_meas_ops_hubbard
from trot.prop.types import QmcParamsMps
from trot.trial.mps import make_mps_trial, make_walker_plan_from_reference, natural_orbitals

LX, LY = 2, 3
L = LX * LY
NELEC = (3, 2)
NAMES = ("szsz", "spin_density", "one_body", "spsm", "entanglement")


def _model(kind):
    """(h1, u) of the complex cylinder (spin flux, per-site U) or a real square lattice."""
    if kind == "complex":
        return triangular_flux_cylinder(LX, LY, phi_up=0.4, phi_dn=-0.4), cylinder_u_ramp(LX, LY, 3.0, 5.0)
    return square_hopping_matrix(LX, LY, 1.0, "open", "periodic"), 4.0


def _ham(h1, u):
    return HamHubbard(h1=jnp.asarray(h1), u=u if np.ndim(u) == 0 else jnp.asarray(u))


def _trial(kind, seed):
    """A random complex trial, or the real model's ground state with noise on its nonzero entries (real tensors)."""
    rng = np.random.default_rng(seed)
    if kind == "real":
        from tests.helpers import hubbard_fock as hf

        h1, u = _model("real")
        _, psi = hf.ground_state(h1, u, *NELEC)
        tensors, labels = hf.exact_mps_from_sector_state(psi, L, *NELEC)
        noisy = [np.asarray(A) + 0.05 * rng.standard_normal(np.shape(A)) * (np.asarray(A) != 0) for A in tensors]
        trial = make_mps_trial(noisy, labels, nelec=NELEC)
        assert not trial.is_complex
        return trial
    return make_mps_trial(*cf.exact_mps(cf.random_sector_state(L, *NELEC, rng), L, *NELEC), nelec=NELEC)


def _plan(trial):
    rdm1 = np.asarray(trial.rdm1)
    reference = tuple(natural_orbitals(rdm1[s], n)[0] for s, n in enumerate(NELEC))
    return make_walker_plan_from_reference(*reference, orbital_plan="maximal", walker_channel_chi=None)


def _walkers(kind, rng, n=3):
    out = []
    for _ in range(n):
        if kind == "real":
            wa = np.linalg.qr(rng.standard_normal((L, NELEC[0])))[0]
            wb = rng.standard_normal((L, NELEC[1]))
        else:
            wa = cf.random_unitary_columns(L, NELEC[0], rng)
            wb = cf.random_unitary_columns(L, NELEC[1], rng) @ (np.eye(NELEC[1]) + 0.2 * rng.standard_normal(
                (NELEC[1],) * 2))
        out.append((wa, wb))
    return out


def test_hopping_range():
    for Ly in (3, 4, 5):
        assert engine.hopping_range(triangular_flux_cylinder(6, Ly)) == 2 * Ly - 1
        assert engine.hopping_range(triangular_flux_cylinder(6, Ly, gauge="divic", phi_up=0.3, phi_dn=-0.3)) \
            == 2 * Ly - 1
    assert engine.hopping_range(square_hopping_matrix(4, 4, 1.0, "open", "open")) == 4
    assert engine.hopping_range(np.diag(np.ones(5))) == 1


@pytest.mark.parametrize("kind", ["complex", "real"])
def test_mpo_trial_energy_is_the_fock_expectation(kind):
    from trot.gmps import dense_engine
    from trot.meas.mps import hubbard_mpo_from_h1

    h1, u = _model(kind)
    trial = _trial(kind, 1)
    T = cf.mps_vector(trial.tensors)
    mpo = dense_engine.mpo_site_tensors(hubbard_mpo_from_h1(h1, u))
    expected = np.vdot(T, cf.hamiltonian(h1, u) @ T).real / np.vdot(T, T).real
    assert dense_engine.mpo_trial_energy(mpo, [np.asarray(A) for A in trial.tensors]) == pytest.approx(expected,
                                                                                                       abs=1e-10)


@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("max_entries", [1, 50, 400])
def test_mpo_trial_energy_in_slices_of_the_right_bond(kind, max_entries):
    """mpo_trial_energy with its intermediates bounded (max_entries: the bra's right bond in slices of 1 or a few
    states, as the chi_T 4096 trial needs) gives the unsliced value."""
    from trot.gmps import dense_engine
    from trot.meas.mps import hubbard_mpo_from_h1

    h1, u = _model(kind)
    tensors = [np.asarray(A) for A in _trial(kind, 1).tensors]
    mpo = dense_engine.mpo_site_tensors(hubbard_mpo_from_h1(h1, u))
    assert max(A.shape[2] for A in tensors) > 1  # some bond is cut into slices
    whole = dense_engine.mpo_trial_energy(mpo, tensors)
    assert dense_engine.mpo_trial_energy(mpo, tensors, max_entries=max_entries) == pytest.approx(whole, abs=1e-12)


@pytest.mark.parametrize("kind", ["complex", "real"])
def test_two_point_energy_is_the_local_energy(kind):
    """<T|H|W>/<T|W> without H|trial>, per walker and batched, against the Fock space and the blocked kernel; the
    context's trial energy is <T|H|T>."""
    h1, u = _model(kind)
    ham = _ham(h1, u)
    trial = _trial(kind, 2)
    T = cf.mps_vector(trial.tensors)
    H = cf.hamiltonian(h1, u)
    plan = _plan(trial)
    two = make_mps_meas_ops_hubbard(plan, energy_kernel="two_point")
    ctx = two.build_meas_ctx(ham, trial)
    assert ctx.kernel == "two_point" and ctx.h_charges == engine.hopping_range(h1) and ctx.h_bond_dims == ()
    assert ctx.trial_energy == pytest.approx(np.vdot(T, H @ T).real / np.vdot(T, T).real, abs=1e-10)
    blocked = make_mps_meas_ops_hubbard(plan, energy_kernel="blocked")
    bctx = blocked.build_meas_ctx(ham, trial)
    walkers = _walkers(kind, np.random.default_rng(3))
    for wa, wb in walkers:
        walker = (jnp.asarray(wa), jnp.asarray(wb))
        e = complex(np.asarray(two.kernels[k_energy](walker, ham, ctx, trial)))
        assert e == pytest.approx(cf.mixed(T, cf.sd_vector(wa, wb), H), abs=1e-9)
        assert e == pytest.approx(complex(np.asarray(blocked.kernels[k_energy](walker, ham, bctx, trial))), abs=1e-9)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))
    np.testing.assert_allclose(np.asarray(ctx.kernels.energies(ca, cb, ctx.data())),
                               np.asarray(bctx.kernels.energies(ca, cb, bctx.data())), atol=1e-9)


@pytest.mark.parametrize("kernel", ["blocked", "two_point"])
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("max_range", [0, 2])
def test_fused_sector_measurement_equals_the_separate_kernels(kernel, kind, max_range):
    """One conversion for the energy and all observables gives what kernels.energies and BATCHED_OBSERVABLES give
    (each converting again). With the two_point energy a one_body range shorter than the hopping's is widened to it
    and the family blocks are shared."""
    h1, u = _model(kind)
    ham = _ham(h1, u)
    trial = _trial(kind, 4)
    ops = make_mps_meas_ops_hubbard(_plan(trial), energy_kernel=kernel, two_point=TwoPointSpec(("one_body", "spsm"),
                                                                                              max_range),
                                    entanglement=EntanglementSpec((2, 3, 4)))
    ctx = ops.build_meas_ctx(ham, trial).measurement
    if kernel == "two_point" and max_range:
        assert ctx.two_point_spec.max_range == engine.hopping_range(h1)
        assert ctx.two_point[0] is ctx.h_blocks[3]  # the energy's one_body family blocks, not a copy
    data = ctx.data()
    fused = meas_mps.fused_measurement(ctx, NAMES, data)
    assert fused is not None
    walkers = _walkers(kind, np.random.default_rng(5), n=4)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))
    got = fused(ca, cb, data)
    np.testing.assert_allclose(np.asarray(got[0]), np.asarray(ctx.kernels.energies(ca, cb, data)), atol=1e-9)
    for value, name in zip(got[1:], NAMES):
        expected = np.asarray(BATCHED_OBSERVABLES[name](ctx)(ca, cb, data))
        assert np.shape(value) == expected.shape, name
        np.testing.assert_allclose(np.asarray(value), expected, atol=1e-9, err_msg=name)
    chunked = fused.chunked(ca, cb, data, 2)
    for a, b in zip(chunked, got):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12)
    with pytest.MonkeyPatch.context() as patch:  # the switch back to one conversion per quantity
        patch.setattr(meas_mps, "FUSE_SECTOR", False)
        assert meas_mps.fused_measurement(ctx, NAMES, data) is None
    assert meas_mps.fused_measurement(ctx, ("pairing",), data) is None


@pytest.mark.parametrize("kernel", ["blocked", "two_point"])
@pytest.mark.parametrize("kind", ["complex", "real"])
def test_sweep_barrier_gives_the_same_values(kernel, kind):
    """engine.SWEEP_BARRIER (TROT_SWEEP_BARRIER, the default since 2026-11-17: an optimization barrier after every site
    of sector_sweep, so that XLA does not keep many sites' family stacks alive): the fused measurement and the
    energies, eager and compiled, are those without it (the same operations). max_range 2: the stacks drop members."""
    h1, u = _model(kind)
    ham = _ham(h1, u)
    trial = _trial(kind, 4)
    ops = make_mps_meas_ops_hubbard(_plan(trial), energy_kernel=kernel, two_point=TwoPointSpec(("one_body", "spsm"), 2),
                                    entanglement=EntanglementSpec((2, 3, 4)))
    ctx = ops.build_meas_ctx(ham, trial).measurement
    data = ctx.data()
    walkers = _walkers(kind, np.random.default_rng(5), n=4)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))

    def measure(barrier):  # fresh closures: SWEEP_BARRIER is read when sector_sweep runs or is traced
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(engine, "SWEEP_BARRIER", barrier)
            fused = meas_mps.fused_measurement(ctx, NAMES, data)
            return (fused(ca, cb, data), jax.jit(lambda a, b, d: fused(a, b, d))(ca, cb, data),
                    ctx.kernels.energies(ca, cb, data))

    want, got = measure(False), measure(True)
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-12)


@pytest.mark.parametrize("barrier", [False, True])
@pytest.mark.parametrize("kind", ["complex", "real"])
def test_hopping_pairs_give_the_same_energies(kind, barrier):
    """TROT_TWO_POINT_PAIRS=hopping (engine.TWO_POINT_PAIRS: the two_point energy's one_body families measure only h1's
    pairs, the open members in one stack per lifetime): the local energies, fused and from kernels.energies, are the
    range sweep's and the Fock space's, and the one_body observable sharing those families is the range sweep's on
    h1's pairs and the diagonal, and zero on the other pairs."""
    h1, u = _model(kind)
    ham = _ham(h1, u)
    trial = _trial(kind, 4)
    reach = engine.hopping_range(h1)
    walkers = _walkers(kind, np.random.default_rng(5), n=4)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))

    def measure(pairs):  # a fresh plan each time: the pairs are registered on it when its context is built
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(engine, "TWO_POINT_PAIRS", pairs)
            patch.setattr(engine, "SWEEP_BARRIER", barrier)
            ops = make_mps_meas_ops_hubbard(_plan(trial), energy_kernel="two_point",
                                            two_point=TwoPointSpec(("one_body",), reach))
            ctx = ops.build_meas_ctx(ham, trial).measurement
            data = ctx.data()
            kernel = engine.two_point_kernel_cached(ctx.plan, ctx.trial_charges, "one_body", reach)
            energies, G = meas_mps.fused_measurement(ctx, ("one_body",), data)(ca, cb, data)
            return kernel, np.asarray(energies), np.asarray(G), np.asarray(ctx.kernels.energies(ca, cb, data))

    k_range, e_range, G_range, en_range = measure("range")
    k_pairs, e_pairs, G_pairs, en_pairs = measure("hopping")
    assert k_range.pairs is None and k_pairs.pairs
    np.testing.assert_allclose(e_pairs, e_range, rtol=0, atol=1e-10)
    np.testing.assert_allclose(en_pairs, en_range, rtol=0, atol=1e-10)
    T, H = cf.mps_vector(trial.tensors), cf.hamiltonian(h1, u)
    np.testing.assert_allclose(e_pairs, [cf.mixed(T, cf.sd_vector(wa, wb), H) for wa, wb in walkers], atol=1e-9)
    mask = np.eye(L, dtype=bool)
    for i, j in k_pairs.pairs:
        mask[i, j] = mask[j, i] = True
    np.testing.assert_array_equal(k_pairs.measured_mask(), mask)
    sites = np.arange(L)
    np.testing.assert_array_equal(k_range.measured_mask(), np.abs(sites[:, None] - sites) <= reach)
    assert not mask.all(), "the comparison needs pairs that are not h1's"
    np.testing.assert_allclose(G_pairs[..., mask], G_range[..., mask], rtol=0, atol=1e-10)
    assert np.all(G_pairs[..., ~mask] == 0)


def test_reused_plan_keeps_each_hamiltonians_hopping_pairs(monkeypatch):
    # The two Hamiltonians have the same maximum range but different nonzero bonds.
    monkeypatch.setattr(engine, "TWO_POINT_PAIRS", "hopping")
    trial = _trial("complex", 3)
    a = np.zeros((L, L), complex)
    a[0, 2], a[2, 0] = 1j, -1j
    b = a.copy()
    b[1, 2] = b[2, 1] = 0.8
    plan = _plan(trial)
    spec = TwoPointSpec(("one_body",), 2)
    ops = make_mps_meas_ops_hubbard(plan, energy_kernel="two_point", two_point=spec)
    contexts = [ops.build_meas_ctx(_ham(h, 4.), trial) for h in (a, b)]
    walkers = _walkers("complex", np.random.default_rng(4), n=2)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))
    T = cf.mps_vector(trial.tensors)
    # Evaluate the second context first, then the first one after the registration has changed.
    for ctx, h in zip(reversed(contexts), (b, a)):
        data = ctx.data()
        h_fock = cf.hamiltonian(h, 4.)
        want = np.array([cf.mixed(T, cf.sd_vector(wa, wb), h_fock) for wa, wb in walkers])
        energies, G = meas_mps.fused_measurement(ctx, ("one_body",), data)(ca, cb, data)
        np.testing.assert_allclose(energies, want, rtol=0, atol=1e-9)
        np.testing.assert_allclose(ctx.kernels.energies(ca, cb, data), want, rtol=0, atol=1e-9)
        if h is a:
            np.testing.assert_array_equal(np.asarray(G)[..., 1, 2], 0)


def test_converting_once_per_half_step_gives_the_same_steps():
    """TROT_CONVERT_ONCE=1 (engine.CONVERT_ONCE): with walker chunks, one conversion of all walkers per half step and
    only the right environments and the field sweep in chunks. Four half steps (two with the field sweep) give the
    walkers, weights and overlaps of one chunk and of converting per chunk (a complex run, two_point energy)."""
    h1, u = _model("complex")
    trial = _trial("complex", 6)
    run = prepare_mps_cpmc(sys=System(norb=L, nelec=NELEC, walker_kind="unrestricted"), params=_params("two_point"),
                           ham_data=_ham(h1, u), trial=trial, verbose=False)
    kernels, data = run.meas_ctx.kernels, run.meas_ctx.data(run.prop_ctx)
    assert kernels.convert_batch is not None and not engine.CONVERT_ONCE

    def steps(n_chunks, once):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(engine, "CONVERT_ONCE", once)
            half = engine.make_half_step(kernels, run.params, n_chunks)
            return jax.jit(lambda s: jax.lax.scan(lambda st, i: (half(st, i, data), None), s, jnp.arange(4))[0])(
                run.state)

    want = steps(1, False)
    for n_chunks, once in ((2, False), (2, True), (4, True)):
        got = steps(n_chunks, once)
        for a, b in zip((*got.walkers, got.weights, got.overlaps), (*want.walkers, want.weights, want.overlaps)):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-13,
                                       err_msg=f"n_chunks {n_chunks}, once {once}")


def test_jacobi_sector_eigh_gives_the_same_walkers():
    """TROT_SECTOR_EIGH=jacobi (the conversion's truncating eigh by cuSOLVER's batched Jacobi; the CPU keeps the
    default): the same local energies and overlaps through a truncated walker plan."""
    h1, u = _model("complex")
    ham = _ham(h1, u)
    trial = _trial("complex", 9)
    rdm1 = np.asarray(trial.rdm1)
    reference = tuple(natural_orbitals(rdm1[s], n)[0] for s, n in enumerate(NELEC))
    walkers = _walkers("complex", np.random.default_rng(10), n=4)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))

    def measure():  # a fresh plan: the kernels are compiled per plan and read SECTOR_EIGH when traced
        plan = make_walker_plan_from_reference(*reference, orbital_plan="adaptive", walker_channel_chi=2)
        ctx = make_mps_meas_ops_hubbard(plan, energy_kernel="two_point").build_meas_ctx(ham, trial)
        return (np.asarray(ctx.kernels.energies(ca, cb, ctx.data())),
                np.asarray(ctx.kernels.overlaps(ca, cb, ctx.data())))

    energies, overlaps = measure()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "SECTOR_EIGH", "jacobi")
        energies_j, overlaps_j = measure()
    np.testing.assert_allclose(energies_j, energies, rtol=1e-9)
    np.testing.assert_allclose(overlaps_j, overlaps, rtol=1e-9)


def _params(kernel, **overrides):
    values = dict(dt=0.05, n_walkers=8, n_prop_steps=3, n_eql_blocks=1, n_blocks=4, seed=11, auto_n_chunks=False,
                  n_chunks=1, orbital_plan="maximal", walker_channel_chi=None, weight_floor=1e-3,
                  energy_kernel=kernel)
    values.update(overrides)
    return QmcParamsMps(**values)


def _run(kernel, trial, ham, names, fuse=True):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(meas_mps, "FUSE_SECTOR", fuse)
        run = prepare_mps_cpmc(sys=System(norb=L, nelec=NELEC, walker_kind="unrestricted"), params=_params(kernel),
                               ham_data=ham, trial=trial, verbose=False, two_point=TwoPointSpec(("one_body",), 0),
                               entanglement=EntanglementSpec((3,)))
        return run_prepared(run, observable_names=names)


def test_runs_agree_across_energy_kernels_and_fusion():
    """A complex run: blocked or two_point energy, fused or one conversion per quantity, the same blocks to rounding
    (the energies steer the population control, so the trajectories are the same only if they agree)."""
    h1, u = _model("complex")
    ham = _ham(h1, u)
    trial = _trial("complex", 6)
    names = ("spin_density", "one_body", "entanglement")
    reference = _run("blocked", trial, ham, names, fuse=False)
    assert np.ptp(np.asarray(reference.block_energies)[1:]) > 1e-4, "the comparison needs a stochastic run"
    for kernel, fuse in (("blocked", True), ("two_point", True), ("two_point", False)):
        result = _run(kernel, trial, ham, names, fuse)
        np.testing.assert_allclose(np.asarray(result.block_energies), np.asarray(reference.block_energies),
                                   rtol=1e-8, err_msg=f"{kernel} fused={fuse}")
        np.testing.assert_allclose(np.asarray(result.block_weights), np.asarray(reference.block_weights), rtol=1e-8)
        for name in names:
            np.testing.assert_allclose(np.asarray(result.block_observables[name]),
                                       np.asarray(reference.block_observables[name]), atol=1e-8, err_msg=name)


def test_run_mps_cpmc_with_the_two_point_energy(tmp_path):
    """The command line: --energy two_point with a trial file needs no H|trial> cache; the exact trial gives E0 with
    zero variance."""
    from trot.gmps import run_mps_cpmc
    from trot.gmps.trial_files import save_trial_file

    h1, u = _model("complex")
    e0, psi = cf.ground_state(h1, u, *NELEC)
    trial = make_mps_trial(*cf.exact_mps(psi, L, *NELEC), nelec=NELEC)
    G = cf.one_body_mixed(psi, psi, L)
    path = save_trial_file(tmp_path / "exact.npz", list(trial.tensors), trial.charge_arrays(), h1=h1, u=u,
                           nelec=NELEC, energy=e0, meta=dict(Lx=LX, Ly=LY),
                           expectations=dict(one_body=G, spin_density=np.real(np.stack([np.diag(G[0]),
                                                                                        np.diag(G[1])]))))
    record = run_mps_cpmc.main(["--trial-file", str(path), "--trial-chi", "16", "--chi-w", "0", "--walkers", "8",
                                "--eql", "1", "--blocks", "3", "--steps", "3", "--dt", "0.05", "--orbital-plan",
                                "maximal", "--n-chunks", "1", "--energy", "two_point", "--observables", "one_body",
                                "entanglement", "--two-point-range", "2", "--compile-cache", "",
                                "--out", str(tmp_path / "run")])
    assert record["energy"] == "two_point" and record["cpmc_energy"] == pytest.approx(e0, abs=1e-8)
    assert record["trial_energy"] == pytest.approx(e0, abs=1e-10)
    assert record["two_point_range"] == engine.hopping_range(h1)  # widened from 2 to the hopping's
