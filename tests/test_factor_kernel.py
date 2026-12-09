"""The conversion's factorisations in one CUDA kernel (TROT_FACTOR_KERNEL, trot.gmps.factor_kernel,
cublas_ext/factor_op.cu).

The kernel factors every sector on its exact size; its Q and R are engine.factor_sectors' up to the phase of each new
bond column, so the checks compare what that gauge leaves alone: the product Q R (the sector's exact factorisation, or
its best rank-k approximation for a truncating op), where Q and R are nonzero, the orthonormality of each sector's Q
columns, and through the whole conversion the overlaps and energies of the converted walkers and a whole run.

CPU (always): the kernel's arithmetic in numpy (factor_kernel.reference_factor) on FactorOp.sectors against
factor_sectors for every op of an exact and a truncating conversion circuit, complex and real. GPU (with the library
built): the kernel itself per op (one walker and a vmapped batch), the conversion's self-check, the overlaps, energies
and step of the engine, and a whole complex run.
"""

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_mps_fused import L, NELEC, _ham, _model, _params, _trial, _walkers
from trot.core.system import System
from trot.gmps import engine, factor_kernel
from trot.gmps.driver import prepare_mps_cpmc, run_prepared
from trot.meas.mps import EntanglementSpec, TwoPointSpec, make_mps_meas_ops_hubbard
from trot.trial.mps import make_walker_plan_from_reference, natural_orbitals

GPU = pytest.mark.skipif(not factor_kernel.available(),
                         reason="needs a GPU and cublas_ext/libtrot_factor_op.so (sbatch cublas_ext/build.sh)")


def _plan(trial, chi):
    rdm1 = np.asarray(trial.rdm1)
    reference = tuple(natural_orbitals(rdm1[s], n)[0] for s, n in enumerate(NELEC))
    return make_walker_plan_from_reference(*reference, orbital_plan="maximal", walker_channel_chi=chi)


def _ops(kind, chi):
    """Every op of the conversions of two trials' plans (seed 6 is the engine tests' trial)."""
    ops = []
    for seed in (3, 6):
        converter = engine.converter_for(_plan(_trial(kind, seed), chi))
        ops += [op for circuit in converter.circuits for op in circuit.ops]
    return ops


def _random_m(op, rng, complex_):
    shape = (len(op.q_index), op.n_rows, op.n_cols)
    M = rng.standard_normal(shape)
    return M + 1j * rng.standard_normal(shape) if complex_ else M


def _products(Q, R):
    return np.einsum("snk,skm->snm", np.asarray(Q), np.asarray(R))


def _check_op(op, Q, R, Q0, R0, name, rtol=1e-11):
    """Q R and the zero pattern equal factor_sectors' (Q0, R0); every sector's Q columns orthonormal (qr, eigh)."""
    Q, R, Q0, R0 = (np.asarray(x) for x in (Q, R, Q0, R0))
    want = _products(Q0, R0)
    np.testing.assert_allclose(_products(Q, R), want, rtol=rtol, atol=rtol * max(np.abs(want).max(), 1.0),
                               err_msg=f"{name}: Q R")
    np.testing.assert_array_equal(np.abs(Q) > 0, np.abs(Q0) > 0, err_msg=f"{name}: where Q is nonzero")
    for sigma, kind, rows, cols, rank, offset in op.sectors:
        if factor_kernel.KINDS[kind] in ("qr", "eigh_rows", "eigh_cols"):
            q = Q[sigma][np.ix_(rows, np.arange(offset, offset + rank))]
            np.testing.assert_allclose(q.conj().T @ q, np.eye(rank), atol=1e-10, err_msg=f"{name}: Q^H Q")


@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("chi", [None, 2])
def test_reference_factor_is_factor_sectors(kind, chi, monkeypatch):
    """reference_factor (the kernel's arithmetic, on FactorOp.sectors' exact blocks) against factor_sectors (padded
    classes, cuSOLVER's or LAPACK's factorisations) on random matrices for every op of an exact (chi None) and a
    truncating (chi 2) conversion; the truncating circuit has every sector kind."""
    monkeypatch.setattr(engine, "FACTOR_KERNEL", False)  # factor_sectors: the XLA path (the kernel is the default)
    ops = _ops(kind, chi)
    kinds = {factor_kernel.KINDS[s[1]] for op in ops for s in op.sectors}
    assert {"row1", "col1"} <= kinds
    assert ("qr" in kinds) if chi is None else bool(kinds & {"eigh_rows", "eigh_cols"}), kinds
    rng = np.random.default_rng(1)
    for i, op in enumerate(ops):
        M = _random_m(op, rng, kind == "complex")
        Q0, R0 = engine.factor_sectors(jnp.asarray(M), op)
        Q, R = factor_kernel.reference_factor(M, op)
        _check_op(op, Q, R, Q0, R0, f"op {i} ({op.kind})")


def test_op_meta():
    """OpMeta: one job per sector with its rows and columns in `index`, cached per op."""
    for op in _ops("complex", 2):
        meta = factor_kernel.op_meta(op)
        assert factor_kernel.op_meta(op) is meta
        assert meta.jobs.shape == (len(op.sectors), 8)
        for job, (sigma, kind, rows, cols, rank, offset) in zip(meta.jobs, op.sectors):
            assert tuple(job[:6]) == (sigma, kind, len(rows), len(cols), rank, offset)
            start = job[6]
            assert meta.index[start:start + len(rows)].tolist() == list(rows)
            assert meta.index[start + len(rows):start + len(rows) + len(cols)].tolist() == list(cols)
        assert meta.max_dim == max(max(len(s[2]), len(s[3])) for s in op.sectors)


# ---------------------------------------------------------------------------------------------------------------------
# The CUDA kernel (GPU)
# ---------------------------------------------------------------------------------------------------------------------

@GPU
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("chi", [None, 2])
@pytest.mark.parametrize("warp_max_dim", [32, 0])
@pytest.mark.parametrize("variant", [1, 2, 3])
def test_kernel_factor_op(kind, chi, warp_max_dim, variant, monkeypatch):
    """factor_op per op, one walker and a vmapped batch of three (the outputs per walker), against factor_sectors; a
    warp per sector (these sectors are small) and, with warp_max_dim 0, a thread block per sector."""
    monkeypatch.setattr(factor_kernel, "WARP_MAX_DIM", warp_max_dim)
    monkeypatch.setattr(factor_kernel, "VARIANT", variant)
    monkeypatch.setattr(engine, "FACTOR_KERNEL", False)  # factor_sectors: the XLA path (the kernel is the default)
    rng = np.random.default_rng(2)
    for i, op in enumerate(_ops(kind, chi)):
        Ms = np.stack([_random_m(op, rng, kind == "complex") for _ in range(3)])
        one = jax.jit(lambda m: factor_kernel.factor_op(m, op))
        assert factor_kernel.factor_op(jnp.asarray(Ms[0]), op) is not None
        assert variant == 1 or factor_kernel._STATE["v2"], "the library has no TrotFactorOp2: rebuild"
        assert variant < 3 or factor_kernel._STATE.get("v3"), "the library has no TrotFactorOp3: rebuild"
        Q0, R0 = engine.factor_sectors(jnp.asarray(Ms[0]), op)
        Q, R = one(jnp.asarray(Ms[0]))
        _check_op(op, Q, R, Q0, R0, f"op {i} ({op.kind})")
        Qs, Rs = jax.jit(jax.vmap(lambda m: factor_kernel.factor_op(m, op)))(jnp.asarray(Ms))
        for w in range(3):
            Q0, R0 = engine.factor_sectors(jnp.asarray(Ms[w]), op)
            _check_op(op, Qs[w], Rs[w], Q0, R0, f"op {i} ({op.kind}), walker {w}")


def _engine_values(kind, flag, chi):
    """Overlaps, energies, the step with its field sweep and the conversion self-check of five walkers, on a fresh
    plan with TROT_FACTOR_KERNEL set to flag."""
    h1, u = _model(kind)
    trial = _trial(kind, 6)
    walkers = _walkers(kind, np.random.default_rng(7), n=5)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))
    randoms = jnp.asarray(np.random.default_rng(8).random((len(walkers), L)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "FACTOR_KERNEL", flag)
        plan = _plan(trial, chi)
        ctx = make_mps_meas_ops_hubbard(plan, energy_kernel="two_point").build_meas_ctx(_ham(h1, u), trial)
        kernels = ctx.kernels
        hs = jnp.asarray(np.array([[1.3, 0.8], [0.7, 1.25]]))
        data = engine.DeviceData(ctx.data().trial, ctx.data().htrial, (), None, hs)
        overlaps = jax.jit(kernels.overlaps)(ca, cb, data)
        energies = jax.jit(kernels.energies)(ca, cb, data)
        step = jax.jit(lambda a, b, r, d: kernels.step_batch(a, b, r, True, d, 1e-8))(ca, cb, randoms, data)
        probe = jax.jit(kernels.probe)(ca[0], cb[0], data)
        errors = engine.conversion_self_check(kernels, plan.orbital_plans, plan.bond_plans, probe)
        return [np.asarray(overlaps), np.asarray(energies)] + [np.asarray(x) for x in step], errors


@GPU
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("chi", [None, 2])
@pytest.mark.parametrize("variant", [1, 2, 3])
def test_kernel_conversion_through_the_engine(kind, chi, variant, monkeypatch):
    """TROT_FACTOR_KERNEL=1: the converted walkers' overlaps, two_point energies and step (fields, weights, the new
    walkers) equal the default's, and the conversion passes its self-check against the host channel MPS."""
    monkeypatch.setattr(factor_kernel, "VARIANT", variant)
    want, want_errors = _engine_values(kind, False, chi)
    got, errors = _engine_values(kind, True, chi)
    print(f"self-check against the host channel MPS: default {want_errors}, kernel {errors}")
    for name, a, b in zip(("overlaps", "energies", "ca", "cb", "now", "after", "factor", "nodes"), got, want):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * max(np.abs(b).max(), 1e-300), err_msg=name)
    # job 7461861: the kernel's alpha self-check was 0.06 / 0.83 at chi 2 (beta 1e-16) while every per-op check
    # passed; compared with the default path's own error to tell a tie in a truncation from a bug
    assert max(errors) < max(1e-9, 10 * max(want_errors)), (errors, want_errors)


@GPU
@pytest.mark.parametrize("variant", [1, 2, 3])
def test_kernel_gives_the_same_run(variant, monkeypatch):
    """A whole complex run (walker bond 2, measurement bond 64, two_point energy and observables) with the kernel
    gives the default run's blocks to rounding."""
    monkeypatch.setattr(factor_kernel, "VARIANT", variant)
    h1, u = _model("complex")
    names = ("one_body", "entanglement", "spin_density")

    def run(flag):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(engine, "FACTOR_KERNEL", flag)
            prepared = prepare_mps_cpmc(sys=System(norb=L, nelec=NELEC, walker_kind="unrestricted"),
                                        params=_params("two_point", walker_channel_chi=2, measure_channel_chi=64,
                                                       orbital_plan="adaptive"),
                                        ham_data=_ham(h1, u), trial=_trial("complex", 14), verbose=False,
                                        two_point=TwoPointSpec(("one_body",), 0), entanglement=EntanglementSpec((3,)))
            return run_prepared(prepared, observable_names=names)

    reference, result = run(False), run(True)
    assert np.ptp(np.asarray(reference.block_energies)[1:]) > 1e-4, "the comparison needs a stochastic run"
    np.testing.assert_allclose(np.asarray(result.block_energies), np.asarray(reference.block_energies), rtol=1e-8)
    np.testing.assert_allclose(np.asarray(result.block_weights), np.asarray(reference.block_weights), rtol=1e-8)
    for name in names:
        np.testing.assert_allclose(np.asarray(result.block_observables[name]),
                                   np.asarray(reference.block_observables[name]), atol=1e-8, err_msg=name)
