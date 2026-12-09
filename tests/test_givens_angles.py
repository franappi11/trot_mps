"""The conversion's Givens angles in one CUDA kernel (TROT_ANGLES_KERNEL=1, trot.gmps.factor_kernel.givens_angles,
cublas_ext/factor_op.cu GivensAngles, 2026-11-20).

engine.device_channel_angles runs the orbital plan's windows one after the other in XLA (a Gram matrix, a batched
eigh and B - 1 Givens rotations per window); the kernel does every window of a (walker, spin channel) in one warp:
variant 1 with Jacobi in place of cuSOLVER, variant 2 (TrotGivensAngles2, the default) with Householder
tridiagonalisation, multisection and inverse iteration for the one eigenvector it needs. Its gates and rotated rows must
equal the XLA path's to rounding wherever the windows' extreme eigenvalues are not degenerate (the walkers here have
generic spectra).

CPU (always): the kernel's tables (factor_kernel.angles_meta) and its algorithm on them in numpy
(factor_kernel.reference_angles) against utils.channel_angles, complex and real, for a local chain plan (small windows)
and a dense one (windows of L - N + 1 rows, rank counting); variant 2's eigensolver in numpy
(factor_kernel.reference_extreme_eigenvector) against eigh; the plans the kernel declines. GPU (with the rebuilt
library), both variants: the kernel against the XLA path, one walker, a vmapped batch and a doubly vmapped one, windows
up to 37 rows (more than a warp's lanes, odd); the engine's overlaps, energies, step and conversion self-check; a whole
complex run.
"""

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_mps_fused import L as FUSED_L
from tests.test_mps_fused import NELEC, _ham, _model, _params, _trial
from tests.test_mps_fused import _walkers as _fused_walkers
from trot.core.system import System
from trot.gmps import engine, factor_kernel
from trot.gmps.driver import prepare_mps_cpmc, run_prepared
from trot.gmps.utils import channel_angles, make_orbital_plan
from trot.meas.mps import EntanglementSpec, TwoPointSpec, make_mps_meas_ops_hubbard
from trot.trial.mps import make_walker_plan_from_reference, natural_orbitals

GPU = pytest.mark.skipif(not factor_kernel.available(),
                         reason="needs a GPU and cublas_ext/libtrot_factor_op.so (sbatch cublas_ext/build.sh)")

# (L, N): a chain with local windows; a dense random hopping (windows of L - N + 1 rows); a wide one (37 > 32 lanes)
MODELS = {"chain": (30, 11), "dense": (24, 12), "wide": (72, 36), "wide-even": (71, 36)}


def _setup(model, complex_, seed=1, spins=2):
    """(reference R (L, N), the plans of `spins` channels sharing its block sizes, rng) for a random hopping of the
    model: a chain with random (complex) nearest- and next-nearest-neighbour hops, or a dense random Hermitian matrix."""
    L, N = MODELS[model]
    rng = np.random.default_rng(seed)

    def noise(shape):
        x = rng.standard_normal(shape)
        return x + 1j * rng.standard_normal(shape) if complex_ else x

    if model == "chain":
        h = np.zeros((L, L), complex if complex_ else float)
        for d, scale in ((1, 1.0), (2, 0.3)):
            hops = scale * noise(L - d)
            h += np.diag(hops, d) + np.diag(hops.conj(), -d)
        h += np.diag(0.5 * rng.standard_normal(L))
    else:
        A = noise((L, L))
        h = (A + A.conj().T) / 2
    R = np.linalg.eigh(h)[1][:, :N]
    plan = make_orbital_plan(R, "adaptive", 1e-10)
    assert not plan.exact_for_all_walkers and np.any(np.asarray(plan.block_sizes) > 1)
    return R, [plan] * spins, rng


def _walkers(R, rng, n, spins, complex_, scale=0.3):
    """n walkers (n, spins, L, N): orthonormal columns near the reference, each channel its own."""
    out = np.empty((n, spins) + R.shape, complex if complex_ else float)
    for w in range(n):
        for s in range(spins):
            X = rng.standard_normal(R.shape) + (1j * rng.standard_normal(R.shape) if complex_ else 0.0)
            out[w, s] = np.linalg.qr(R + scale * X)[0]
    return out


def _channel_gates(angles, complex_):
    """channel_angles' gates as the kernel writes them: (n_gates, 2), (c, s) or (theta, 0)."""
    gates = np.zeros((len(angles), 2), complex if complex_ else float)
    for g, (_, gate) in enumerate(angles):
        gates[g] = gate if complex_ else (gate, 0.0)
    return gates


# ---------------------------------------------------------------------------------------------------------------------
# CPU: the tables and the algorithm
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("complex_", [True, False])
@pytest.mark.parametrize("model", ["chain", "dense"])
def test_angles_meta_tables(model, complex_):
    """One row per window of B > 1 in plan order with its reference's offset and first gate; occupied and refs per
    channel; n_gates is the circuit's gate count; cached per plan objects."""
    _, plans, _ = _setup(model, complex_)
    meta = factor_kernel.angles_meta(plans, complex_)
    assert factor_kernel.angles_meta(plans, complex_) is meta
    windows = [(k, int(B)) for k, B in enumerate(plans[0].block_sizes) if B > 1]
    assert [tuple(int(x) for x in row[:2]) for row in meta.blocks] == windows
    sizes = np.array([B for _, B in windows])
    np.testing.assert_array_equal(meta.blocks[:, 2], np.concatenate(([0], np.cumsum(sizes)[:-1])))
    np.testing.assert_array_equal(meta.blocks[:, 3], np.concatenate(([0], np.cumsum(sizes - 1)[:-1])))
    assert meta.n_gates == int(np.sum(sizes - 1)) == len(engine.gate_sites(plans[0]))
    assert meta.max_b == int(sizes.max())
    for s, p in enumerate(plans):
        np.testing.assert_array_equal(meta.occupied[s], [int(p.occupation[k]) for k, _ in windows])
        for (k, B), (_, _, r0, _) in zip(windows, meta.blocks):
            np.testing.assert_allclose(meta.refs[s, r0:r0 + B], np.asarray(p.references[k]), rtol=0, atol=0)
    assert meta.refs.dtype == (np.complex128 if complex_ else np.float64)


@pytest.mark.parametrize("complex_", [True, False])
@pytest.mark.parametrize("model", ["chain", "dense"])
def test_reference_angles_is_channel_angles(model, complex_):
    """The kernel's algorithm on its tables (numpy) gives channel_angles' gates and rotated rows, per channel."""
    R, plans, rng = _setup(model, complex_)
    for C in _walkers(R, rng, 2, len(plans), complex_):
        gates, rows = factor_kernel.reference_angles(C, plans)
        for s, p in enumerate(plans):
            angles, want_rows = channel_angles(C[s], p, xp=np)
            np.testing.assert_allclose(gates[s], _channel_gates(angles, complex_), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(rows[s], np.stack(want_rows), rtol=1e-12, atol=1e-12)


def _extreme_cases(complex_, rng):
    """Hermitian matrices for variant 2's eigensolver: random ones of several sizes (odd, even, above 32), Gram matrices
    of windows of a random isometry (eigenvalues 0 and 1 by rank counting, the rest in between: the angles' case), a
    diagonal one (nothing to reduce) and a block-diagonal one (a zero column below the subdiagonal)."""
    def noise(shape):
        x = rng.standard_normal(shape)
        return x + 1j * rng.standard_normal(shape) if complex_ else x

    cases = []
    for n in (2, 3, 5, 8, 17, 25, 33, 40):
        A = noise((n, n))
        cases.append((f"random {n}", (A + A.conj().T) / 2))
    for L, N, k, B in ((24, 12, 3, 13), (60, 30, 10, 25), (40, 10, 5, 12)):
        X = np.linalg.qr(noise((L, N)))[0]
        W = X[k:k + B]
        cases.append((f"window {B} of {L}x{N}", W @ W.conj().T))
    cases.append(("diagonal", np.diag(rng.standard_normal(6)).astype(complex if complex_ else float)))
    A = noise((4, 4))
    block = np.zeros((7, 7), complex if complex_ else float)
    block[:4, :4] = (A + A.conj().T) / 2
    block[4:, 4:] = np.diag([3.0, -1.0, 0.5])
    cases.append(("block diagonal", block))
    return cases


@pytest.mark.parametrize("complex_", [True, False])
def test_reference_extreme_eigenvector_is_eigh(complex_):
    """Variant 2's arithmetic (factor_kernel.reference_extreme_eigenvector) gives eigh's extreme eigenvalue to rounding
    and its eigenvector up to a phase (|<v, v_eigh>| = 1), with a residual at rounding, for both extremes."""
    rng = np.random.default_rng(3)
    for name, G in _extreme_cases(complex_, rng):
        w, V = np.linalg.eigh(G)
        norm = max(np.abs(w).max(), 1e-300)
        for occupied in (True, False):
            lam, v = factor_kernel.reference_extreme_eigenvector(G, occupied)
            k = -1 if occupied else 0
            assert abs(lam - w[k]) <= 1e-13 * norm, (name, occupied, lam, w[k])
            np.testing.assert_allclose(np.linalg.norm(v), 1.0, atol=1e-12, err_msg=name)
            np.testing.assert_allclose(np.linalg.norm(G @ v - w[k] * v), 0.0, atol=1e-11 * norm,
                                       err_msg=f"{name}: residual")
            gap = w[k] - w[k - 1] if occupied else w[1] - w[0]
            if gap > 1e-4 * norm:  # the eigenvector to ~eps norm / gap
                assert abs(abs(np.vdot(V[:, k], v)) - 1.0) < 1e-10, (name, occupied)


def test_angles_kernel_declines():
    """Exact plans (null_mode empty modes) and single-precision walkers keep the XLA path."""
    R, plans, _ = _setup("chain", True)
    exact = [make_orbital_plan(R, "maximal")] * 2
    assert factor_kernel.angles_meta(exact, True) is None
    assert factor_kernel.givens_angles(jnp.zeros((2,) + R.shape, jnp.complex64), plans) is None
    assert factor_kernel.givens_angles(jnp.zeros((2,) + R.shape, jnp.complex128), exact) is None


# ---------------------------------------------------------------------------------------------------------------------
# GPU: the kernel
# ---------------------------------------------------------------------------------------------------------------------

def _require_symbol(variant=1):
    factor_kernel._register()
    symbol = "angles" if variant == 1 else f"angles{variant}"
    assert factor_kernel._STATE.get(symbol), f"the library has no angles variant {variant}: rebuild with cublas_ext/build.sh"
    assert factor_kernel.angles_variant() == variant


def _flatten(out, complex_):
    """(gates (..., spins, n_gates, 2), rows (..., spins, L, N)) of device_channel_angles' lists: (c, s) per gate (a
    real gate's angle as (cos, sin), free of atan2's +-pi branch)."""
    angles, rows = out
    if complex_:
        gates = jnp.stack([jnp.stack(g, axis=-1) for g in angles], axis=-2)
    else:
        gates = jnp.stack([jnp.stack((jnp.cos(t), jnp.sin(t)), axis=-1) for t in angles], axis=-2)
    return np.asarray(gates), np.asarray(jnp.stack(rows, axis=-2))


@GPU
@pytest.mark.parametrize("variant", [1, 2])
@pytest.mark.parametrize("complex_", [True, False])
@pytest.mark.parametrize("model", ["chain", "dense", "wide"])
def test_kernel_angles_equal_the_xla_path(model, complex_, variant, monkeypatch):
    """givens_angles against device_channel_angles' XLA path: one walker, five vmapped, and 2 x 3 doubly vmapped (the
    kernel's leading batch dimensions); the wide model's windows have 37 rows (more than a warp, odd)."""
    monkeypatch.setattr(factor_kernel, "ANGLES_VARIANT", variant)
    _require_symbol(variant)
    R, plans, rng = _setup(model, complex_)
    if model == "wide":
        assert factor_kernel.angles_meta(plans, complex_).max_b > 32
    Cs = jnp.asarray(_walkers(R, rng, 6, len(plans), complex_))
    assert factor_kernel.givens_angles(Cs[0], plans) is not None
    monkeypatch.setattr(factor_kernel, "ANGLES", False)
    xla = lambda C: engine.device_channel_angles(C, plans)  # noqa: E731
    kernel = lambda C: factor_kernel.givens_angles(C, plans)  # noqa: E731
    tol = dict(rtol=1e-9, atol=1e-9)  # Jacobi vs cuSOLVER eigenvectors (~1e-14 / gap) carried through ~70 windows

    want = _flatten(jax.jit(xla)(Cs[0]), complex_)
    got = _flatten(jax.jit(kernel)(Cs[0]), complex_)
    for name, a, b in zip(("gates", "rows"), got, want):
        np.testing.assert_allclose(a, b, err_msg=f"one walker: {name}", **tol)

    want = _flatten(jax.jit(jax.vmap(xla))(Cs[:5]), complex_)
    got = _flatten(jax.jit(jax.vmap(kernel))(Cs[:5]), complex_)
    for name, a, b in zip(("gates", "rows"), got, want):
        np.testing.assert_allclose(a, b, err_msg=f"vmapped: {name}", **tol)

    pairs = Cs.reshape((2, 3) + Cs.shape[1:])
    want = _flatten(jax.jit(jax.vmap(jax.vmap(xla)))(pairs), complex_)
    got = _flatten(jax.jit(jax.vmap(jax.vmap(kernel)))(pairs), complex_)
    for name, a, b in zip(("gates", "rows"), got, want):
        np.testing.assert_allclose(a, b, err_msg=f"doubly vmapped: {name}", **tol)


@GPU
@pytest.mark.parametrize("complex_", [True, False])
@pytest.mark.parametrize("model,parity", [("wide", 1), ("wide-even", 0)])
def test_compact_angles_match_variant2(model, parity, complex_, monkeypatch):
    """Match the gates and rows when the reflector workspace aliases G, with and without row padding."""
    reference, plans, rng = _setup(model, complex_)
    meta = factor_kernel.angles_meta(plans, complex_)
    assert meta.max_b > 32 and meta.max_b % 2 == parity
    walkers = jnp.asarray(_walkers(reference, rng, 6, len(plans), complex_))
    walkers = walkers.reshape((2, 3) + walkers.shape[1:])

    def evaluate(variant):
        monkeypatch.setattr(factor_kernel, "ANGLES_VARIANT", variant)
        _require_symbol(variant)
        apply = jax.jit(jax.vmap(jax.vmap(lambda C: factor_kernel.givens_angles(C, plans))))
        return _flatten(apply(walkers), complex_)

    want, got = evaluate(2), evaluate(3)
    for name, actual, expected in zip(("gates", "rows"), got, want):
        # Wide complex windows amplify roundoff between the two CUDA layouts to about 3e-12 (job 7611638).
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11, err_msg=name)


def _adaptive_plan(trial, chi):
    rdm1 = np.asarray(trial.rdm1)
    reference = tuple(natural_orbitals(rdm1[s], n)[0] for s, n in enumerate(NELEC))
    return make_walker_plan_from_reference(*reference, orbital_plan="adaptive", walker_channel_chi=chi)


def _engine_values(kind, flag, chi):
    """Overlaps, energies, the step and the conversion self-check of five walkers on a fresh adaptive plan with
    TROT_ANGLES_KERNEL set to flag; also whether the kernel took the conversion's angles."""
    h1, u = _model(kind)
    trial = _trial(kind, 6)
    walkers = _fused_walkers(kind, np.random.default_rng(7), n=5)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))
    randoms = jnp.asarray(np.random.default_rng(8).random((len(walkers), FUSED_L)))
    used = []
    original = factor_kernel.givens_angles

    def counted(C, plans):
        out = original(C, plans)
        used.append(out is not None)
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(factor_kernel, "ANGLES", flag)
        patch.setattr(factor_kernel, "givens_angles", counted)
        plan = _adaptive_plan(trial, chi)
        ctx = make_mps_meas_ops_hubbard(plan, energy_kernel="two_point").build_meas_ctx(_ham(h1, u), trial)
        kernels = ctx.kernels
        hs = jnp.asarray(np.array([[1.3, 0.8], [0.7, 1.25]]))
        data = engine.DeviceData(ctx.data().trial, ctx.data().htrial, (), None, hs)
        overlaps = jax.jit(kernels.overlaps)(ca, cb, data)
        energies = jax.jit(kernels.energies)(ca, cb, data)
        step = jax.jit(lambda a, b, r, d: kernels.step_batch(a, b, r, True, d, 1e-8))(ca, cb, randoms, data)
        probe = jax.jit(kernels.probe)(ca[0], cb[0], data)
        errors = engine.conversion_self_check(kernels, plan.orbital_plans, plan.bond_plans, probe)
        values = [np.asarray(overlaps), np.asarray(energies)] + [np.asarray(x) for x in step]
        return values, errors, any(used)


@GPU
@pytest.mark.parametrize("variant", [1, 2, 3])
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("chi", [None, 2])
def test_kernel_angles_through_the_engine(kind, chi, variant, monkeypatch):
    """TROT_ANGLES_KERNEL=1: the converted walkers' overlaps, two_point energies and step (fields, weights, the new
    walkers) equal the XLA path's, and the conversion passes its self-check against the host channel MPS."""
    monkeypatch.setattr(factor_kernel, "ANGLES_VARIANT", variant)
    _require_symbol(variant)
    want, want_errors, used_off = _engine_values(kind, False, chi)
    got, errors, used_on = _engine_values(kind, True, chi)
    assert used_on and not used_off, "the kernel must take the adaptive plan's angles (and only with the flag)"
    print(f"self-check against the host channel MPS: XLA angles {want_errors}, kernel {errors}")
    for name, a, b in zip(("overlaps", "energies", "ca", "cb", "now", "after", "factor", "nodes"), got, want):
        if variant == 3 and name == "energies":
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-8, err_msg=name)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * max(np.abs(b).max(), 1e-300), err_msg=name)
    assert max(errors) < max(1e-9, 10 * max(want_errors)), (errors, want_errors)


@GPU
@pytest.mark.parametrize("variant", [1, 2, 3])
def test_kernel_angles_give_the_same_run(variant, monkeypatch):
    """A whole complex run (adaptive plan, walker bond 2, measurement bond 64, two_point energy and observables) with
    the angles kernel gives the XLA path's blocks to rounding."""
    monkeypatch.setattr(factor_kernel, "ANGLES_VARIANT", variant)
    _require_symbol(variant)
    h1, u = _model("complex")
    names = ("one_body", "entanglement", "spin_density")

    def run(flag):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(factor_kernel, "ANGLES", flag)
            prepared = prepare_mps_cpmc(sys=System(norb=FUSED_L, nelec=NELEC, walker_kind="unrestricted"),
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
