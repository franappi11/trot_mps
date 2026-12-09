"""Sector-blocked factorisations of the dense walker conversion (trot.gmps.dense_conversion, gates and moves "sector"
and "sector_exact"; notes/sector_svd_plan.md).

A factorisation's matrix M (r x c) carries a charge per row (c_row) and per column (c_col), and an entry is nonzero only
where the two are equal: M is a direct sum of one block per charge, the blocks' rows and columns scattered through M.
The SVD of M is the union of the blocks' SVDs. Here each charge's rows and columns are gathered into one padded B x B
block, S blocks per matrix (a window of S consecutive charges from the smallest charge with a nonzero row), and all the
blocks of a batch go through one batched SVD:
  - precise (singular values not squared) and the labels exact by construction (no charge shift, no snapping);
  - about sum_q s_q^3 work instead of (2 chi)^3, in small batched solvers instead of the dense eigh, which cuSOLVER
    batches only up to 32 x 32 (above that jaxlib loops over the matrices, one syevd per walker and gate: the "eigh"
    time of the block profiles);
  - exact rows and columns of zeros (the zero-weight states of narrow bonds) are left out of the blocks.

Gates (sector_gate): the K largest singular values over all blocks; Q's column k is its block's left singular vector
scattered back to M's rows (a zero column below floor times the largest), R = Q^T M, the new label the block's charge.
Moves (sector_polar): the polar factor W = sum_k u_k v_k^T of every block (singular values below floor times the
largest dropped), scattered back to M's rows and columns: Q = W carries M's column labels, R = Q^T M.

Block SVDs (block_svd): jnp.linalg.svd, which on the GPU is cuSOLVER's batched Jacobi SVD (gesvdjBatched) for blocks up
to 32 x 32; jacobi_svd, a batched one-sided Jacobi SVD written in JAX (every rotation step a pass over the batch in
global memory); or kernel_svd, the same algorithm as a CUDA kernel (cublas_ext/block_svd.cu, built by
cublas_ext/build.sh) with each block in shared memory for all its sweeps, its real rows and columns only (the blocks'
sizes) and its own stopping. solver "auto": LAPACK on CPUs; on GPUs cuSOLVER up to 32, the kernel above (jacobi_svd
where it is not built).

Capacity and fallback (sector_factor): a matrix whose charges do not fit (a block above B rows or columns, a nonzero
row or column outside the window) is factored by the dense method instead, so the capacity decides only the path,
never the result (the hybrid GEMM's rule). The decision is taken once per batch through a custom_vmap rule (vmaps of the
converter pool into one explicit batch, as grouped_gemm._pooled): no overflow, the sector path for all; up to a spill
capacity (a share of the batch), the sector path for all and the dense method for the overflowing ones (gathered, then
scattered back); more, the dense method for all. A vmapped lax.cond would run both branches; this runs one.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

SOLVERS = ("auto", "lapack", "jacobi", "kernel")
CUSOLVER_BATCHED = 32  # jax.lax.linalg's GPU SVD: gesvdjBatched up to 32 x 32, one gesvdj per matrix above
KERNEL_MAX = 128  # cublas_ext/block_svd.cu: the largest block (its shared memory)
BLOCK_SVD_LIB = os.environ.get("TROT_BLOCK_SVD_LIB",
                               str(Path(__file__).resolve().parent / "cublas_ext" / "libtrot_block_svd.so"))
_FFI_TARGET = "trot_block_svd"
_FFI = {}  # the loaded library once its target is registered


# ============================================================================
# Batched one-sided Jacobi SVD
# ============================================================================

def round_robin(n):
    """The column permutation perm (new column s = old column perm[s]) of the circle method for even n: the columns sit
    in pairs (s, n/2 + s), and after each of n - 1 permutations every pair of the original columns has met exactly
    once (position 0 fixed, the other positions of the circle rotated by one)."""
    if n % 2:
        raise ValueError(f"round_robin needs an even size, got {n}")
    h = n // 2
    circle_of = np.array([s if s < h else h + (n - 1 - s) for s in range(n)])  # slot -> circle position
    slot_of = np.empty(n, int)
    slot_of[circle_of] = np.arange(n)
    source = np.concatenate(([0, n - 1], np.arange(1, n - 1)))[:n]  # new circle position p takes old source[p]
    return slot_of[source[circle_of]]


def jacobi_svd(A, tol=None, max_sweeps=30):
    """(U, s, Vt) of a batch of square matrices A (..., n, n), n even, by one-sided (Hestenes) Jacobi: pairs of columns
    rotated until orthogonal, n / 2 disjoint pairs per step in the round-robin order, n - 1 steps per sweep, sweeps until
    every pair's |a_i . a_j| / (|a_i| |a_j|) of the whole batch is below tol (default n eps) or max_sweeps. A = U diag(s)
    V^T with the singular values in no particular order; s holds the final columns' norms (high relative accuracy) and U
    the columns over their norms (a zero column for a zero norm). The rotations are elementwise, a reduction and a fixed
    permutation per step, over the whole batch at once: no per-matrix launches."""
    *batch, m, n = A.shape
    if m != n or n % 2:
        raise ValueError(f"jacobi_svd takes square matrices of even size, got {A.shape[-2:]}")
    h = n // 2
    perm = jnp.asarray(round_robin(n))
    tol = float(n * np.finfo(np.float64).eps) if tol is None else float(tol)
    V = jnp.broadcast_to(jnp.eye(n, dtype=A.dtype), tuple(batch) + (n, n))

    def rotate(Y, c, s):
        a, b = Y[..., :h], Y[..., h:]
        return jnp.concatenate([c * a - s * b, s * a + c * b], axis=-1)[..., perm]

    def step(carry, _):
        X, V, off = carry
        a, b = X[..., :h], X[..., h:]
        alpha, beta, gamma = jnp.sum(a * a, axis=-2), jnp.sum(b * b, axis=-2), jnp.sum(a * b, axis=-2)
        na, nb = jnp.sqrt(alpha), jnp.sqrt(beta)
        scale = na * nb  # not sqrt(alpha beta): that underflows for tiny columns
        safe = jnp.where(scale > 0, scale, 1.0)
        rel = jnp.abs(gamma) / safe
        turn = (scale > 0) & (rel > tol)
        # zeta = (beta - alpha) / (2 gamma) from ratios of normal numbers: with tiny columns 2 gamma itself can be
        # subnormal, which the CPU flushes to zero (0 / 0: a NaN that ended the batch's sweeps early, job 7399833)
        g = jnp.where(turn, gamma / safe, 1.0)
        ratio = jnp.where(turn, nb / jnp.where(na > 0, na, 1.0), 1.0)
        zeta = (ratio - 1.0 / ratio) / (2.0 * g)
        t = jnp.where(zeta >= 0, 1.0, -1.0) / (jnp.abs(zeta) + jnp.hypot(1.0, zeta))
        t = jnp.where(jnp.isfinite(t), t, 0.0)
        c = jnp.where(turn, 1.0 / jnp.sqrt(1.0 + t * t), 1.0)[..., None, :]
        s = jnp.where(turn, t, 0.0)[..., None, :] * c
        off = jnp.maximum(off, jnp.max(jnp.where((scale > 0) & jnp.isfinite(rel), rel, 0.0)))
        return (rotate(X, c, s), rotate(V, c, s), off), None

    def sweep(carry):
        X, V, _, count = carry
        (X, V, off), _ = lax.scan(step, (X, V, jnp.zeros((), A.dtype)), None, length=n - 1)
        return X, V, off, count + 1

    def going(carry):
        return (carry[2] > tol) & (carry[3] < max_sweeps)

    X, V, _, _ = lax.while_loop(going, sweep, (A, V, jnp.asarray(np.inf, A.dtype), 0))
    s = jnp.sqrt(jnp.sum(X * X, axis=-2))
    U = X * jnp.where(s > 0, 1.0 / jnp.where(s > 0, s, 1.0), 0.0)[..., None, :]
    return U, s, jnp.swapaxes(V, -1, -2)


def kernel_available() -> bool:
    """Whether the CUDA Jacobi kernel can run here: a GPU backend and the built library (cublas_ext/build.sh)."""
    return jax.default_backend() == "gpu" and Path(BLOCK_SVD_LIB).exists()


def _register_ffi():
    if _FFI:
        return
    if not Path(BLOCK_SVD_LIB).exists():
        raise RuntimeError(f"block_solver 'kernel' needs {BLOCK_SVD_LIB}: build it first (sbatch "
                           "trot/gmps/cublas_ext/build.sh, see there), or set TROT_BLOCK_SVD_LIB")
    library = ctypes.cdll.LoadLibrary(BLOCK_SVD_LIB)
    jax.ffi.register_ffi_target(_FFI_TARGET, jax.ffi.pycapsule(library.TrotBlockSvd), platform="CUDA")
    _FFI["library"] = library


def kernel_svd(blocks, sizes=None, with_v=True, tol=0.0, max_sweeps=30):
    """(U, s, Vt) of a batch of square blocks (..., B, B), B <= KERNEL_MAX, by the CUDA kernel of
    cublas_ext/block_svd.cu: jacobi_svd's algorithm with each matrix in shared memory for all its sweeps, stopping per
    matrix. sizes (..., 2) int32: each matrix's rows and columns (the entries beyond must be zero; default the whole
    block), the work runs on those only. with_v False skips V (Vt the identity). tol 0: B eps. Off the GPU, jacobi_svd
    (the same singular values and vectors up to their order and signs; even B)."""
    *batch, B, B2 = blocks.shape
    if B != B2 or B > KERNEL_MAX:
        raise ValueError(f"kernel_svd takes square blocks up to {KERNEL_MAX}, got {blocks.shape[-2:]}")
    if jax.default_backend() != "gpu":
        return jacobi_svd(blocks)  # even B only, as everywhere in the conversion
    if sizes is None:
        sizes = jnp.full(tuple(batch) + (2,), B, jnp.int32)
    _register_ffi()
    shapes = (jax.ShapeDtypeStruct(blocks.shape, blocks.dtype), jax.ShapeDtypeStruct(tuple(batch) + (B,), blocks.dtype),
              jax.ShapeDtypeStruct(blocks.shape, blocks.dtype))
    call = jax.ffi.ffi_call(_FFI_TARGET, shapes, vmap_method="broadcast_all")
    return call(blocks, sizes.astype(jnp.int32), tol=np.float64(tol), max_sweeps=np.int64(max_sweeps),
                with_v=np.int64(bool(with_v)))


def block_svd(blocks, solver="auto", sizes=None, with_v=True):
    """(U, s, Vt) of a batch of square blocks (..., B, B): jnp.linalg.svd (LAPACK on CPUs, cuSOLVER's batched Jacobi
    for B <= 32 on GPUs), jacobi_svd, or the CUDA kernel (kernel_svd; sizes and with_v are its: the other solvers
    ignore them). "auto": on GPUs cuSOLVER up to 32, above it the kernel where it is built (jacobi_svd otherwise); on
    CPUs LAPACK."""
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
    B = blocks.shape[-1]
    gpu = jax.default_backend() == "gpu"
    if solver == "auto" and gpu and B > CUSOLVER_BATCHED:
        solver = "kernel" if kernel_available() and B <= KERNEL_MAX else "jacobi"
    if solver == "kernel":
        return kernel_svd(blocks, sizes, with_v)
    if solver == "jacobi":
        return jacobi_svd(blocks)
    return jnp.linalg.svd(blocks, full_matrices=False)


# ============================================================================
# Blocks of one matrix
# ============================================================================

def _slots(labels, nonzero, q0, S, B):
    """(index (S, B), over) of one side's lines: index[q, j] the j-th nonzero line (row or column) of charge q0 + q in
    M's order, padded with the sentinel len(labels) (a zero line of the padded M); over when a charge has more than B
    nonzero lines or a nonzero line lies outside the window [q0, q0 + S)."""
    n = labels.shape[0]
    q = jnp.round(labels - q0).astype(jnp.int32)
    inside = nonzero & (q >= 0) & (q < S)
    key = jnp.where(inside, q, S)  # zero lines and lines outside the window: an extra bucket, never gathered
    order = jnp.argsort(key, stable=True).astype(jnp.int32)
    counts = jnp.bincount(key, length=S + 1)
    start = jnp.cumsum(counts) - counts
    ordered = key[order]
    slot = jnp.arange(n, dtype=jnp.int32) - start[ordered]
    index = jnp.full((S + 1, B), n, jnp.int32).at[ordered, slot].set(order, mode="drop")[:S]
    over = jnp.any(counts[:S] > B) | jnp.any(nonzero & ~inside)
    return index, over


def sector_index(M, c_row, c_col, S, B):
    """(row index (S, B), column index (S, B), q0, over) of one matrix's blocks (_slots): the window starts at the
    smallest charge of a nonzero row. A charge's nonzero rows and nonzero columns are its block's; an exact zero line
    is left out (its singular vectors are zero there)."""
    rows, cols = jnp.any(M != 0, axis=1), jnp.any(M != 0, axis=0)
    q0 = jnp.min(jnp.where(rows, c_row, jnp.inf))
    q0 = jnp.where(jnp.isfinite(q0), q0, 0.0)
    ri, over_rows = _slots(c_row, rows, q0, S, B)
    ci, over_cols = _slots(c_col, cols, q0, S, B)
    return ri, ci, q0, over_rows | over_cols


def gather_blocks(M, ri, ci):
    """The (S, B, B) blocks M[ri[q]][:, ci[q]], zero at the sentinels."""
    padded = jnp.pad(M, ((0, 1), (0, 1)))
    return padded[ri[:, :, None], ci[:, None, :]]


def assemble_gate(M, U, s, ri, q0, K, floor):
    """(Q, R, new) of one gate from its blocks' SVD: the K largest singular values over all blocks (missing ones, when
    the blocks hold fewer than K values, and those at most floor times the largest are zero columns labelled as the
    strongest state), each left vector scattered to its block's rows of M."""
    S, B = ri.shape
    flat = s.reshape(-1)
    if S * B < K:
        flat = jnp.concatenate([flat, -jnp.ones(K - S * B, flat.dtype)])
    top, index = lax.top_k(flat, K)
    valid = index < S * B
    q = jnp.where(valid, index // B, 0)
    j = jnp.where(valid, index % B, 0)
    keep = valid & (top > floor * top[0])
    vectors = U[q, :, j] * keep[:, None]  # (K, B): column j of block q
    r = M.shape[0]
    Q = jnp.zeros((r + 1, K), M.dtype).at[ri[q], jnp.arange(K)[:, None]].add(vectors)[:r]
    new = q0 + q.astype(M.dtype)
    return Q, Q.T @ M, jnp.where(keep, new, new[0])


def assemble_polar(M, c_col, U, s, Vt, ri, ci, floor):
    """(Q, R, new) of one move from its blocks' SVD: every block's polar factor (singular values at most floor times the
    largest of the matrix dropped) scattered back to M's rows and columns; new = c_col."""
    keep = s > floor * jnp.max(s)
    W = (U * keep[:, None, :]) @ Vt
    r, c = M.shape
    Q = jnp.zeros((r + 1, c + 1), M.dtype).at[ri[:, :, None], ci[:, None, :]].add(W)[:r, :c]
    return Q, Q.T @ M, c_col


# ============================================================================
# Batch-level dispatch
# ============================================================================

def _spill_capacity(n, spill):
    return min(n, max(1, math.ceil(spill * n))) if spill > 0 else 0


def sector_factor(kind, dense, *, K=None, S, B, solver="auto", floor, spill=0.125):
    """factor(M, c_row, c_col) of one matrix -> (Q, R, new, over): the sector gate (kind "gate", K states) or move
    (kind "polar") with S blocks of B x B, the dense method dense(M, c_row, c_col) -> (Q, R, new) for the matrices that
    do not fit (module docstring, "Capacity and fallback"); over is True for those. Under vmap (any depth) the calls pool
    into one batch, decided once: the sector path, the sector path plus the dense method for up to spill * batch
    overflowing matrices, or the dense method for all."""
    if kind not in ("gate", "polar"):
        raise ValueError(kind)

    def factor_batch(M, c_row, c_col):
        n = M.shape[0]
        ri, ci, q0, over = jax.vmap(lambda m, a, b: sector_index(m, a, b, S, B))(M, c_row, c_col)
        capacity = _spill_capacity(n, spill)

        def sector():
            r, c = M.shape[1:]
            sizes = jnp.stack([jnp.sum(ri < r, axis=-1), jnp.sum(ci < c, axis=-1)], axis=-1)  # each block's lines
            U, s, Vt = block_svd(jax.vmap(gather_blocks)(M, ri, ci), solver, sizes, with_v=kind == "polar")
            if kind == "gate":
                return jax.vmap(lambda m, u, w, i, q: assemble_gate(m, u, w, i, q, K, floor))(M, U, s, ri, q0)
            return jax.vmap(lambda m, b, u, w, v, i, j: assemble_polar(m, b, u, w, v, i, j, floor))(
                M, c_col, U, s, Vt, ri, ci)

        def everything_dense():
            return jax.vmap(dense)(M, c_row, c_col)

        def spilled():
            Q, R, new = sector()
            _, pick = lax.top_k(over.astype(jnp.int32), capacity)  # every overflowing matrix (and others: harmless)
            Qd, Rd, nd = jax.vmap(dense)(M[pick], c_row[pick], c_col[pick])
            return Q.at[pick].set(Qd), R.at[pick].set(Rd), new.at[pick].set(nd)

        n_over = jnp.sum(over)
        if capacity:
            case = jnp.where(n_over == 0, 0, jnp.where(n_over <= capacity, 1, 2))
            Q, R, new = lax.switch(case, [sector, spilled, everything_dense])
        else:
            Q, R, new = lax.cond(n_over == 0, sector, everything_dense)
        return Q, R, new, over

    @jax.custom_batching.custom_vmap
    def pooled(M, c_row, c_col):
        return factor_batch(M, c_row, c_col)

    @pooled.def_vmap
    def pool(axis_size, in_batched, M, c_row, c_col):
        args = [x if batched else jnp.broadcast_to(x, (axis_size,) + x.shape)
                for x, batched in zip((M, c_row, c_col), in_batched)]
        out = pooled(*(x.reshape((-1,) + x.shape[2:]) for x in args))
        out = tuple(y.reshape((axis_size, -1) + y.shape[1:]) for y in out)
        return out, tuple(True for _ in out)

    def factor(M, c_row, c_col):
        Q, R, new, over = pooled(M[None], c_row[None], c_col[None])
        return Q[0], R[0], new[0], over[0]

    return factor
