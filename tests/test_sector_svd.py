"""The sector-blocked factorisations of the dense conversion: trot/gmps/sector_svd.py and dense_conversion's gates and
moves "sector" (gram fallback) and "sector_exact" (jw fallback), on CPU or GPU.

The references are never the code under test: numpy's SVD of the whole matrix (the best rank-K approximation and the
polar factor, unique for generic blocks), the round-robin schedule enumerated, and for whole conversions the host
oracle of the own-counts truncation (engine.channel_mps_host, as tests/test_dense_conversion.py), the jw conversion
(precise to rounding) and the enumerated local energies of tests/test_fd_energy.py. Small blocks (block 4) force the
sector path on the small test lattices, block 2 forces the dense fallback, and solver "jacobi" runs the JAX Jacobi SVD
also on CPUs.

    python -m pytest tests/test_sector_svd.py
"""
from trot import config

config.configure_once()

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_dense_conversion import CHI, CHI32, L32, _orthonormal, _orthonormal32, _overlap_with, plan, plan32  # noqa: F401
from tests.test_fd_energy import CHI as FD_CHI, U, _exact, model  # noqa: F401 (plan, plan32, model: fixtures)
from trot.gmps import dense_conversion as dc
from trot.gmps import engine, fd_energy, sector_svd, utils
from trot.meas.mps import build_mps_meas_ctx
from trot.trial.mps import make_dense_walker_plan

SOLVERS = ["lapack", "jacobi"]


def _options(gate="sector_exact", move="sector_exact", block=4, window=16, solver="lapack", spill=0.125):
    a, c = dc.polar_coefficients()
    return dc.Options(move, a, c, 1, 1.0e-10, 1.0e-7, "default", True, gate, 12, block, window, solver, spill)


def _dense_gate(K):
    """The jw gate (precise to rounding, snapped): the dense method of sector_exact."""
    options = _options(gate="jw")
    return lambda m, a, b: dc._factor_gate(m, a, b, K, options)[:3]


def _dense_move():
    options = _options(move="jw")
    return lambda m, a, b: dc._factor_move(m, a, b, options)[:3]


def _block_matrix(rng, blocks, shape, q0=2, deficient=()):
    """(M, c_row, c_col): one random block per charge q0 + q of the given (rows, columns), in a matrix of the given
    shape (the remaining rows and columns zero, with valid labels), rows and columns shuffled; blocks listed in
    deficient have rank 1."""
    R, C = shape
    M = np.zeros((R, C))
    c_row, c_col = np.empty(R), np.empty(C)
    r = c = 0
    for q, (nr, nc) in enumerate(blocks):
        block = rng.normal(size=(nr, 1)) @ rng.normal(size=(1, nc)) if q in deficient else rng.normal(size=(nr, nc))
        M[r:r + nr, c:c + nc] = block
        c_row[r:r + nr], c_col[c:c + nc] = q0 + q, q0 + q
        r, c = r + nr, c + nc
    c_row[r:] = q0 + rng.integers(0, len(blocks), R - r)  # zero rows and columns: any label of the window
    c_col[c:] = q0 + rng.integers(0, len(blocks), C - c)
    rows, cols = rng.permutation(R), rng.permutation(C)
    return M[rows][:, cols], c_row[rows], c_col[cols]


def _best_rank(M, K):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if K < len(s):
        assert s[K - 1] - s[K] > 1e-6 * s[0]  # a gap at the cut: the truncation is unique
    return (U[:, :K] * s[:K]) @ Vt[:K]


def _check_gate(M, c_row, Q, R, new, K):
    Q, R, new = (np.asarray(x) for x in (Q, R, new))
    np.testing.assert_allclose(Q @ R, _best_rank(M, K), atol=1e-12 * np.abs(M).max())
    kept = np.abs(Q).sum(axis=0) > 0
    np.testing.assert_allclose(Q[:, kept].T @ Q[:, kept], np.eye(kept.sum()), atol=1e-12)
    for k in np.flatnonzero(kept):
        assert set(c_row[np.abs(Q[:, k]) > 0]) == {new[k]}  # every kept state lies in its labelled charge


# ---------------------------------------------------------------------------------------------
# The batched Jacobi SVD
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 4, 6, 8, 32])
def test_round_robin_meets_every_pair_once(n):
    perm, h = sector_svd.round_robin(n), n // 2
    columns, met = np.arange(n), []
    for _ in range(n - 1):
        met += [tuple(sorted((columns[i], columns[h + i]))) for i in range(h)]
        columns = columns[perm]
    assert sorted(met) == list(itertools.combinations(range(n), 2))
    assert sorted(perm) == list(range(n))


@pytest.mark.parametrize("n", [4, 32, 48])
def test_jacobi_svd_is_the_svd(n):
    """Random, rank-deficient (rank 3), zero, clustered (singular values 1 and 1e-12, both repeated) and tiny (1e-100)
    matrices in one batch: the singular values to 1e-12 of the largest, the vectors of the nonzero singular values
    orthonormal, and A = U diag(s) V^T to 1e-12 of the norm (Jacobi is backward stable: about sweeps n eps). Not 1e-150:
    on CPUs XLA flushes subnormal results to zero, and the products of such entries are subnormal (the GPU kernel
    test keeps 1e-150)."""
    rng = np.random.default_rng(n)
    Ua, _ = np.linalg.qr(rng.normal(size=(n, n)))
    Va, _ = np.linalg.qr(rng.normal(size=(n, n)))
    clustered = (Ua * np.where(np.arange(n) < n // 2, 1.0, 1e-12)) @ Va.T
    matrices = [rng.normal(size=(n, n)), rng.normal(size=(n, 3)) @ rng.normal(size=(3, n)), np.zeros((n, n)),
                clustered, 1e-100 * rng.normal(size=(n, n)), rng.normal(size=(n, n)) * np.logspace(0, -10, n)]
    A = jnp.asarray(np.stack(matrices).reshape(2, 3, n, n))
    U, s, Vt = (np.asarray(x).reshape((6,) + x.shape[2:]) for x in sector_svd.jacobi_svd(A))
    for k, M in enumerate(matrices):
        np.testing.assert_allclose(np.sort(s[k])[::-1], np.linalg.svd(M, compute_uv=False), rtol=0,
                                   atol=1e-12 * np.linalg.norm(M, 2) + 1e-300)
        np.testing.assert_allclose((U[k] * s[k]) @ Vt[k], M, atol=1e-12 * np.linalg.norm(M, 2) + 1e-300)
        np.testing.assert_allclose(Vt[k] @ Vt[k].T, np.eye(n), atol=1e-12)
        live = s[k] > 1e-10 * s[k].max() if s[k].max() > 0 else np.zeros(n, bool)
        np.testing.assert_allclose(U[k][:, live].T @ U[k][:, live], np.eye(live.sum()), atol=1e-12)


# ---------------------------------------------------------------------------------------------
# One gate and one move
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("solver", SOLVERS)
def test_sector_gate_keeps_the_largest_singular_states(solver):
    """A matrix of four charge blocks (one of rank 1, rows and columns shuffled, zero rows and columns) at K = 6: the
    gate's Q R is the best rank-6 approximation, Q's kept columns orthonormal and each inside its labelled charge."""
    rng = np.random.default_rng(1)
    M, c_row, c_col = _block_matrix(rng, [(3, 2), (4, 4), (2, 3), (3, 3)], (14, 13), deficient=(3,))
    factor = sector_svd.sector_factor("gate", _dense_gate(6), K=6, S=5, B=4, solver=solver, floor=dc.JW_FLOOR)
    Q, R, new, over = factor(jnp.asarray(M), jnp.asarray(c_row), jnp.asarray(c_col))
    assert not bool(over)
    _check_gate(M, c_row, Q, R, new, 6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_sector_move_is_the_polar_factor(solver):
    """A tall matrix of full column rank in charge blocks: Q is its polar factor U V^T (numpy's SVD of the whole
    matrix), Q R = M, and the labels are the columns'."""
    rng = np.random.default_rng(2)
    M, c_row, c_col = _block_matrix(rng, [(3, 2), (4, 3), (2, 2), (3, 1)], (14, 8))
    factor = sector_svd.sector_factor("polar", _dense_move(), S=5, B=4, solver=solver, floor=dc.JW_FLOOR)
    Q, R, new, over = (np.asarray(x) for x in factor(jnp.asarray(M), jnp.asarray(c_row), jnp.asarray(c_col)))
    assert not over
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    np.testing.assert_allclose(Q, U @ Vt, atol=1e-13)
    np.testing.assert_allclose(Q @ R, M, atol=1e-13)
    np.testing.assert_array_equal(new, c_col)


@pytest.mark.parametrize("n_over, spill", [(0, 0.25), (1, 0.25), (1, 0.0), (3, 0.25)])
def test_overflowing_matrices_take_the_dense_method(n_over, spill):
    """A batch of four gates, n_over of them with a charge block of 6 rows (above B = 4): the sector path alone (none
    over), the sector path plus the spill (one over, capacity 1), and the dense method for all (spill 0, or three
    over). Every matrix gets its best rank-K approximation whichever path runs, and over flags exactly the overflowing
    ones; also under a nested vmap."""
    rng = np.random.default_rng(3)
    K, shape = 5, (16, 14)
    batch = [_block_matrix(rng, [(6, 4), (3, 3), (3, 3)] if k < n_over else [(4, 3), (3, 3), (3, 4), (2, 2)], shape)
             for k in range(4)]
    M, c_row, c_col = (jnp.asarray(np.stack(x)) for x in zip(*batch))
    factor = sector_svd.sector_factor("gate", _dense_gate(K), K=K, S=5, B=4, solver="lapack", floor=dc.JW_FLOOR,
                                      spill=spill)
    Q, R, new, over = jax.jit(jax.vmap(factor))(M, c_row, c_col)
    np.testing.assert_array_equal(np.asarray(over), np.arange(4) < n_over)
    for k, (m, rows, _) in enumerate(batch):
        _check_gate(m, rows, Q[k], R[k], new[k], K)
    nested = jax.jit(jax.vmap(jax.vmap(factor)))(*(x.reshape((2, 2) + x.shape[1:]) for x in (M, c_row, c_col)))
    for x, y in zip(nested, (Q, R, new, over)):  # the same batch of four: the same path, the same numbers
        np.testing.assert_allclose(np.asarray(x).reshape(np.shape(y)), np.asarray(y), atol=1e-13)


# ---------------------------------------------------------------------------------------------
# Whole conversions
# ---------------------------------------------------------------------------------------------

def _oracle_error(Q, plan, chi, tensors, gauge):
    bond = utils.plan_bonds(Q, plan, chi)
    host, _, g_host = engine.channel_mps_host(Q, plan, bond)
    reference = g_host * engine.mps_overlap_host(host, host)
    error = abs(float(gauge) * engine.mps_overlap_host(host, [np.asarray(A) for A in tensors]) - reference)
    return error / abs(reference), bond.reference_discarded_weight


def _sector_ops(converter, gate, block):
    """How many of the converter's factorisations take the sector path (statically)."""
    count = 0
    for (kind, *_), (r, c) in zip(converter.ops, converter.shapes):
        if kind == "gate" or r > c:
            count += dc._sector_used(kind, gate, r, c, block)
    return count


@pytest.mark.parametrize("gate, solver", [("sector_exact", "lapack"), ("sector_exact", "jacobi"), ("sector", "lapack")])
def test_sector_conversion_keeps_each_walkers_own_states(plan, gate, solver):
    """Bond 4 on 8 sites with blocks of 4 (most factorisations through the blocks): the own-counts oracle's state and
    discarded weight (sector_exact: to 1e-12, as jw; sector: its small matrices take the gram method, 1e-7), the final
    tensors conserving the carried labels exactly, every factorisation's input exactly sector-structured."""
    converter = dc.make_dense_converter(plan, CHI, gate, gate=gate, snap=True, block=4, block_solver=solver)
    assert _sector_ops(converter, gate, 4) > 0
    run = jax.jit(lambda C: converter.convert(C, stats=True))
    tolerance = 1.0e-12 if gate == "sector_exact" else 1.0e-7
    for seed in range(4):
        Q = _orthonormal(seed)
        tensors, _, gauge, stats = run(jnp.asarray(Q))
        assert all(max(A.shape[0], A.shape[2]) <= CHI for A in tensors)
        error, discarded = _oracle_error(Q, plan, CHI, tensors, gauge)
        assert error <= tolerance
        assert abs((1.0 - float(dc.mps_norm2(tensors))) - discarded) <= tolerance
        assert float(stats["leakage"]) == 0.0 and float(jnp.max(stats["input_leak"])) == 0.0


def test_forced_fallback_is_the_dense_conversion(plan):
    """Blocks of 2 overflow at most factorisations: the dense method takes them (stats fallback > 0) and the walker is
    the jw conversion's to rounding."""
    converter = dc.make_dense_converter(plan, CHI, "sector_exact", gate="sector_exact", snap=True, block=2)
    jw = jax.jit(dc.make_dense_converter(plan, CHI, "jw", gate="jw", snap=True).convert)
    run = jax.jit(lambda C: converter.convert(C, stats=True))
    for seed in range(2):
        Q = jnp.asarray(_orthonormal(seed))
        tensors, _, gauge, stats = run(Q)
        reference, _, g_ref = jw(Q)
        assert float(jnp.max(stats["fallback"])) == 1.0
        overlap = engine.mps_overlap_host([np.asarray(A) for A in reference], [np.asarray(A) for A in tensors])
        norm = engine.mps_overlap_host([np.asarray(A) for A in reference], [np.asarray(A) for A in reference])
        assert abs(float(gauge) * overlap - float(g_ref) * norm) <= 1.0e-12 * abs(float(g_ref) * norm)


def test_sector_conversion_under_nested_vmap(plan):
    """Walkers x states (the FD energy's (n, 3) batches): the nested vmap pools into one batch and gives each walker
    its own conversion. The batch may take another path than a single walker (a batch-level fallback), which can flip
    the signs of states, so the comparison is gauge invariant: g <single|nested> against g <single|single>."""
    convert = dc.make_dense_converter(plan, CHI, "sector_exact", gate="sector_exact", snap=True, block=4).convert
    C = jnp.asarray(np.stack([_orthonormal(seed) for seed in range(6)]))
    tensors, _, gauge = jax.jit(jax.vmap(jax.vmap(convert)))(C.reshape((2, 3) + C.shape[1:]))
    for k in range(6):
        single, _, g_single = jax.jit(convert)(C[k])
        single = [np.asarray(A) for A in single]
        nested = [np.asarray(A[k // 3, k % 3]) for A in tensors]
        reference = float(g_single) * engine.mps_overlap_host(single, single)
        value = float(gauge[k // 3, k % 3]) * engine.mps_overlap_host(single, nested)
        assert abs(value - reference) <= 1.0e-12 * abs(reference)


@pytest.mark.parametrize("gate, solver", [("sector_exact", "lapack"), ("sector_exact", "jacobi"),
                                          ("sector_exact", "kernel"), ("sector", "lapack")])
def test_sector_conversion_beyond_32x32(plan32, gate, solver):
    """Bond 32 on 16 sites with the default blocks of 32 (the gates' 64 x 64 matrices through the blocks): the oracle's
    state (sector_exact to 1e-11 as jw; sector 1e-5 as gram, whose small moves it keeps), exact labels, and the
    walkers' overlap with a random trial through the carried labels."""
    converter = dc.make_dense_converter(plan32, CHI32, gate, gate=gate, snap=True, block_solver=solver)
    assert _sector_ops(converter, gate, 32) > 0
    run = jax.jit(lambda C: converter.convert(C, stats=True))
    tolerance = 1.0e-11 if gate == "sector_exact" else 1.0e-5
    for seed in range(2):
        Q = _orthonormal32(seed)
        tensors, _, gauge, stats = run(jnp.asarray(Q))
        error, discarded = _oracle_error(Q, plan32, CHI32, tensors, gauge)
        assert discarded > 1.0e-6 and error <= tolerance
        assert float(stats["leakage"]) == 0.0 and float(jnp.max(stats["input_leak"])) == 0.0
        assert float(jnp.max(stats["fallback"])) == 0.0  # the blocks of bond 32 fit 32
    rng = np.random.default_rng(5)
    dims = [1] + [6] * (L32 - 1) + [1]
    trial = [rng.normal(size=(dims[i], 4, dims[i + 1])) for i in range(L32)]
    blocks = engine.dense_trial_blocks(trial)
    convert = jax.jit(converter.convert)
    Qa, Qb = _orthonormal32(10), _orthonormal32(20)
    alpha, _, ga = convert(jnp.asarray(Qa))
    beta, qb, gb = convert(jnp.asarray(Qb))
    (ha, _, gha), (hb, qhb, ghb) = (engine.channel_mps_host(Q, plan32, utils.plan_bonds(Q, plan32, CHI32))
                                    for Q in (Qa, Qb))
    reference = gha * ghb * _overlap_with(blocks, ha, hb, qhb)
    assert abs(float(ga * gb) * _overlap_with(blocks, alpha, beta, qb) - reference) <= 10 * tolerance * abs(reference)


def test_block_stats_count_the_charge_blocks(plan32):
    """stats block and labels of the gram conversion (any method reports them): at bond 32 on 16 sites every block
    fits 32 and its side is at most the factored matrix's."""
    converter = dc.make_dense_converter(plan32, CHI32, "gram", snap=True)
    _, _, _, stats = jax.jit(lambda C: converter.convert(C, stats=True))(jnp.asarray(_orthonormal32(0)))
    block, labels = np.asarray(stats["block"]), np.asarray(stats["labels"])
    sides = np.array([max(shape) for shape in converter.shapes])
    assert (block >= 1).all() and (block <= sides).all() and (labels >= 1).all()
    assert block[sides == 64].max() <= 32


def test_sector_exact_fd_energy_is_the_exact_local_energy(model):
    """The FD energy with the sector_exact conversion (blocks of 4: the sector path on the 8-site lattices of
    tests/test_fd_energy.py) against the enumerated local energies at step 1e-6, to the exact (jw) conversion's
    tolerance there."""
    plan = make_dense_walker_plan(*model.reference, model.plan.orbital_plans, dc.DenseSpec(FD_CHI, block=4),
                                  walker_qr="native")
    ctx = build_mps_meas_ctx(model.ham, model.trials["sz"], plan=plan, kernel="mpo")
    fd = fd_energy.make_fd_energy(fd_energy.fd_plan(plan, "sector_exact"), ctx.kernels.overlap_plan.layout,
                                  ctx.kernels.batch_qr)
    eps = 1.0e-6
    E, _, E2, ok = (np.asarray(x) for x in jax.jit(lambda a, b, t, g, s, e: fd(a, b, t, g, s, e))(
        model.ca, model.cb, ctx.data().trial, fd_energy.interaction_gathers(model.h1, U), fd_energy.fd_steps(model.h1, eps),
        jnp.asarray(eps)))
    assert ok.all()
    np.testing.assert_allclose(E2, U * _exact(model, "sz", "double"), rtol=1.0e-8, atol=1.0e-10)
    np.testing.assert_allclose(E, _exact(model, "sz", "total"), rtol=1.0e-7, atol=1.0e-7)


# ---------------------------------------------------------------------------------------------
# The CUDA Jacobi kernel (cublas_ext/block_svd.cu; GPU only, after sbatch trot/gmps/cublas_ext/build.sh)
# ---------------------------------------------------------------------------------------------

gpu_only = pytest.mark.skipif(jax.default_backend() != "gpu", reason="the CUDA kernel runs on GPUs only")


def _ragged_blocks(rng, B, n):
    """n blocks of side B with their sizes: random m x k parts (m, k from 1 to B, a few full and a few 1 x 1), one of
    rank 2, one zero, one with clustered singular values (1 and 1e-12) and one of scale 1e-150; zeros elsewhere."""
    blocks, sizes = np.zeros((n, B, B)), np.zeros((n, 2), np.int32)
    for i in range(n):
        m, k = (B, B) if i < 2 else (1, 1) if i == 2 else (int(rng.integers(1, B + 1)), int(rng.integers(1, B + 1)))
        part = rng.normal(size=(m, k))
        if i == 3:
            part = rng.normal(size=(m, 2)) @ rng.normal(size=(2, k))
        elif i == 4:
            part = np.zeros((m, k))
        elif i == 5:
            u = np.linalg.qr(rng.normal(size=(m, m)))[0]
            v = np.linalg.qr(rng.normal(size=(k, k)))[0]
            values = np.where(np.arange(min(m, k)) < min(m, k) // 2, 1.0, 1e-12)
            part = (u[:, :len(values)] * values) @ v[:, :len(values)].T
        elif i == 6:
            part = 1e-150 * part
        blocks[i, :m, :k], sizes[i] = part, (m, k)
    return blocks, sizes


@gpu_only
@pytest.mark.parametrize("B", [32, 64, 128])
@pytest.mark.parametrize("with_v", [True, False])
def test_kernel_svd_is_the_svd(B, with_v):
    """The kernel on ragged blocks (sizes given, zeros beyond) in a batch of (4, 10): the singular values are numpy's
    to 1e-12 of the largest, U's columns orthonormal (for the nonzero values) and zero beyond the rows, Vt orthogonal
    and A = U diag(s) V^T to 1e-12 (with_v), Vt the identity without."""
    rng = np.random.default_rng(B)
    blocks, sizes = _ragged_blocks(rng, B, 40)
    U, s, Vt = (np.asarray(x).reshape((40,) + x.shape[2:]) for x in sector_svd.kernel_svd(
        jnp.asarray(blocks.reshape(4, 10, B, B)), jnp.asarray(sizes.reshape(4, 10, 2)), with_v=with_v))
    for i in range(40):
        A, (m, k) = blocks[i], sizes[i]
        scale = max(np.linalg.norm(A, 2), 1e-300)
        expected = np.zeros(B)
        expected[:min(m, k)] = np.linalg.svd(A[:m, :k], compute_uv=False)
        np.testing.assert_allclose(np.sort(s[i])[::-1], expected, rtol=0, atol=1e-12 * scale + 1e-300)
        live = s[i] > 1e-10 * s[i].max() if s[i].max() > 0 else np.zeros(B, bool)
        np.testing.assert_allclose(U[i][:, live].T @ U[i][:, live], np.eye(live.sum()), atol=1e-12)
        assert np.all(U[i][m:] == 0.0)
        if with_v:
            np.testing.assert_allclose(Vt[i] @ Vt[i].T, np.eye(B), atol=1e-12)
            np.testing.assert_allclose((U[i] * s[i]) @ Vt[i], A, atol=1e-12 * scale)
        else:
            np.testing.assert_array_equal(Vt[i], np.eye(B))


@gpu_only
@pytest.mark.parametrize("block", [32, 64])
def test_kernel_solver_conversion_is_the_lapack_one(plan32, block):
    """Bond 32 on 16 sites, sector_exact, the kernel with blocks of 32 and of 64 against cuSOLVER (jnp.linalg.svd) with
    blocks of 32, for a batch of walkers (gauge invariant: g <reference|kernel> against g <reference|reference>), and
    the kernel's walkers against the host oracle to 1e-11."""
    C = jnp.asarray(np.stack([_orthonormal32(seed) for seed in range(4)]))
    kernel = jax.jit(jax.vmap(dc.make_dense_converter(plan32, CHI32, "sector_exact", gate="sector_exact", snap=True,
                                                      block=block, block_solver="kernel").convert))
    lapack = jax.jit(jax.vmap(dc.make_dense_converter(plan32, CHI32, "sector_exact", gate="sector_exact", snap=True,
                                                      block=32, block_solver="lapack").convert))
    (tk, _, gk), (tl, _, gl) = kernel(C), lapack(C)
    for i in range(4):
        reference = [np.asarray(A[i]) for A in tl]
        value = float(gk[i]) * engine.mps_overlap_host(reference, [np.asarray(A[i]) for A in tk])
        expected = float(gl[i]) * engine.mps_overlap_host(reference, reference)
        assert abs(value - expected) <= 1.0e-12 * abs(expected)
        error, _ = _oracle_error(np.asarray(C[i]), plan32, CHI32, [A[i] for A in tk], gk[i])
        assert error <= 1.0e-11
