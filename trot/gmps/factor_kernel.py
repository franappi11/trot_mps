"""One factorisation of the walker-to-MPS conversion in one CUDA kernel, on the sectors' exact sizes
(TROT_FACTOR_KERNEL=1).

engine.factor_sectors splits M = Q R of every conversion op into charge sectors, groups them in padded classes (row1,
col1, exact QR, truncating eigh of the smaller Gram matrix), and runs each class as XLA gathers, cuSOLVER calls (syevd,
geqrf/orgqr) and scatters, batched over the walkers. On YC3x40 at walker bond 16 a conversion is ~2200 such ops of
sectors of at most 10 x 10, so the ~4e6 small kernels per CPMC block cost ~85 s of 245 (eigh ~50 s, QR ~22 s; job
7460630). Here every op is one launch (cublas_ext/factor_op.cu): a warp per (walker, sector) (a thread block for
sectors above WARP_MAX_DIM) loads the sector, factors it in shared memory (Householder QR, cyclic Jacobi of the Gram
matrix) and writes its block of Q and R; the outputs are zeroed first. The factors are factor_sectors' up to the phase of each new bond column (a gauge the MPS
contractions do not see: the tests compare Q R and the converted MPS's overlaps).

    Q, R = factor_op(M, op)   # M (spins, n_rows, n_cols) per walker (vmap: expand_dims); None if the kernel cannot

The sectors come from FactorOp.sectors (engine._group_op). Ops whose largest sector needs more shared memory than the
budget keep factor_sectors (factor_op returns None). reference_factor is the kernel's arithmetic in numpy (the CPU
tests check the sector tables with it).

Build: sbatch cublas_ext/build.sh (from trot/gmps), into cublas_ext/libtrot_factor_op.so (or TROT_FACTOR_KERNEL_LIB).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

LIB = os.environ.get("TROT_FACTOR_KERNEL_LIB",
                     str(Path(__file__).resolve().with_name("cublas_ext") / "libtrot_factor_op.so"))
_TARGET = "trot_factor_op"
_TARGET2 = "trot_factor_op2"
_TARGET3 = "trot_factor_op3"
_TARGET_ANGLES = "trot_givens_angles"
_TARGET_ANGLES2 = "trot_givens_angles2"
_TARGET_ANGLES3 = "trot_givens_angles3"
_STATE = {}
SMEM_BUDGET = int(os.environ.get("TROT_FACTOR_KERNEL_SMEM", 200 * 1024))
MAX_SWEEPS = int(os.environ.get("TROT_FACTOR_KERNEL_SWEEPS", 30))
TOL = float(os.environ.get("TROT_FACTOR_KERNEL_TOL", 1e-15))
# An op whose largest sector has at most WARP_MAX_DIM rows and columns runs one warp per (walker, sector), several per
# thread block (warp-synchronous); larger ones one thread block per sector. The first, block-per-sector kernel took
# 118 us per op at walker bond 16 (sectors <= 10) and 419 us at the measurement's bond 64 (job 7462416): every Jacobi
# step and Householder reflector synchronised a whole block for a 10 x 10 matrix.
WARP_MAX_DIM = int(os.environ.get("TROT_FACTOR_KERNEL_WARP_DIM", 32))
WARP_SMEM = 96 * 1024  # shared memory per thread block of warps: warps_per_block = this / one sector's workspace
# Variant 2 (TROT_FACTOR_KERNEL_VARIANT=2, the target trot_factor_op2, 2026-11-13; THE DEFAULT since 2026-11-13 eve:
# 112.9 -> 101.7 s/block alone on YC3x40 U8 T256, job 7465336, energies identical; 1 is the earlier Jacobi): the same
# op with each Jacobi round's rotations applied in one pass of 2 x 2 blocks (factor_op.cu JacobiFused: one pass and two
# warp synchronisations per round instead of two passes and three, and no integer division in the pairing). A warp per
# sector issues instructions for ~2200 ops per conversion, so the round's instruction count is what a 400-walker op
# waits on.
# Variant 3 (TROT_FACTOR_KERNEL_VARIANT=3, the target trot_factor_op3, 2026-11-16; opt-in until timed): variant 2 with
# teams of 8 or 16 lanes for the sectors of at most 4 or 8 rows and columns (factor_op.cu FactorTeams; the teams of a
# warp are consecutive walkers of one sector) and at most 80 registers (three blocks per SM).
VARIANT = int(os.environ.get("TROT_FACTOR_KERNEL_VARIANT", "2"))
KINDS = ("row1", "col1", "qr", "eigh_rows", "eigh_cols")  # engine.SECTOR_KINDS


def available() -> bool:
    if "available" not in _STATE:
        _STATE["available"] = jax.default_backend() == "gpu" and Path(LIB).exists()
    return _STATE["available"]


def _register():
    if "lib" in _STATE:
        return
    if not Path(LIB).exists():
        raise RuntimeError(f"TROT_FACTOR_KERNEL=1 needs {LIB}: build it first (from trot/gmps: sbatch "
                           "cublas_ext/build.sh), or set TROT_FACTOR_KERNEL_LIB")
    library = ctypes.cdll.LoadLibrary(LIB)
    jax.devices()  # the CUDA context exists before the shared-memory opt-in
    status = int(library.TrotFactorOpInit())
    if status != 0:
        raise RuntimeError(f"TrotFactorOpInit failed with CUDA error {status}")
    jax.ffi.register_ffi_target(_TARGET, jax.ffi.pycapsule(library.TrotFactorOp), platform="CUDA")
    _STATE["v2"] = hasattr(library, "TrotFactorOp2")  # libraries built before 2026-11-13 evening: variant 1 only
    if _STATE["v2"]:
        jax.ffi.register_ffi_target(_TARGET2, jax.ffi.pycapsule(library.TrotFactorOp2), platform="CUDA")
    _STATE["v3"] = hasattr(library, "TrotFactorOp3")  # 2026-11-16: teams of lanes per sector
    if _STATE["v3"]:
        jax.ffi.register_ffi_target(_TARGET3, jax.ffi.pycapsule(library.TrotFactorOp3), platform="CUDA")
    _STATE["angles"] = hasattr(library, "TrotGivensAngles")  # 2026-11-20: the conversion's Givens angles
    if _STATE["angles"]:
        jax.ffi.register_ffi_target(_TARGET_ANGLES, jax.ffi.pycapsule(library.TrotGivensAngles), platform="CUDA")
    _STATE["angles2"] = hasattr(library, "TrotGivensAngles2")  # 2026-11-20: one eigenpair per window
    if _STATE["angles2"]:
        jax.ffi.register_ffi_target(_TARGET_ANGLES2, jax.ffi.pycapsule(library.TrotGivensAngles2), platform="CUDA")
    _STATE["angles3"] = hasattr(library, "TrotGivensAngles3")
    if _STATE["angles3"]:
        jax.ffi.register_ffi_target(_TARGET_ANGLES3, jax.ffi.pycapsule(library.TrotGivensAngles3), platform="CUDA")
    _STATE["lib"] = library


class OpMeta(NamedTuple):
    """An op's sectors as the kernel reads them: jobs (n_jobs, 8) int32 (channel, kind, nr, nc, rank, offset, start of
    the rows in index, 0), index (sum nr + nc,) int32 (rows of M, then columns), max_dim (largest nr or nc)."""
    jobs: np.ndarray
    index: np.ndarray
    max_dim: int


_META = {}


def op_meta(op) -> OpMeta | None:
    """The OpMeta of a FactorOp (cached per op object), None for an op without its sector list."""
    key = id(op)
    hit = _META.get(key)
    if hit is not None and hit[0] is op:
        return hit[1]
    if not op.sectors:
        return None
    jobs, index, max_dim = [], [], 1
    for sigma, kind, rows, cols, rank, offset in op.sectors:
        rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
        jobs.append((sigma, kind, len(rows), len(cols), rank, offset, len(index), 0))
        index.extend(rows.tolist())
        index.extend(cols.tolist())
        max_dim = max(max_dim, len(rows), len(cols))
    meta = OpMeta(np.asarray(jobs, np.int32).reshape(-1, 8), np.asarray(index, np.int32), int(max_dim))
    _META[key] = (op, meta)
    return meta


def shared_bytes(max_dim, itemsize):
    """One sector's shared-memory workspace for sectors up to max_dim (cublas_ext/factor_op.cu ItemBytes)."""
    raw = 3 * max_dim * max_dim * itemsize + 2 * max_dim * itemsize + 2 * max_dim * 8 + 4 * max_dim
    return (raw + 15) // 16 * 16


def warps_per_block(max_dim, itemsize):
    return max(1, min(8, WARP_SMEM // shared_bytes(max_dim, itemsize)))


def factor_op(M, op):
    """(Q (spins, n_rows, K), R (spins, K, n_cols)) of M (spins, n_rows, n_cols) for the op, or None where the kernel
    cannot take it (dtype, shared memory, no sector list)."""
    if M.dtype not in (jnp.dtype(jnp.float64), jnp.dtype(jnp.complex128)):
        return None
    meta = op_meta(op)
    if meta is None or shared_bytes(meta.max_dim, M.dtype.itemsize) > SMEM_BUDGET:
        return None
    _register()
    spins, n_rows, n_cols = M.shape
    out = (jax.ShapeDtypeStruct((spins, n_rows, op.K), M.dtype), jax.ShapeDtypeStruct((spins, op.K, n_cols), M.dtype))
    target = (_TARGET3 if VARIANT == 3 and _STATE["v3"] else _TARGET2 if VARIANT >= 2 and _STATE["v2"] else _TARGET)
    call = jax.ffi.ffi_call(target, out, vmap_method="expand_dims")
    return call(M, jnp.asarray(meta.jobs), jnp.asarray(meta.index), max_dim=np.int64(meta.max_dim),
                max_sweeps=np.int64(MAX_SWEEPS), tol=np.float64(TOL), warp_max_dim=np.int64(WARP_MAX_DIM),
                warps_per_block=np.int64(warps_per_block(meta.max_dim, M.dtype.itemsize)))


# ---------------------------------------------------------------------------------------------------------------------
# The conversion's Givens angles in one launch (TROT_ANGLES_KERNEL=1, 2026-11-20; cublas_ext/factor_op.cu GivensAngles)
# ---------------------------------------------------------------------------------------------------------------------
# engine.device_channel_angles runs the plan's windows one after the other (each takes the rows the previous ones
# rotated): per window an XLA Gram matrix, a batched cuSOLVER Jacobi eigh (n <= 32) and B - 1 Givens rotations of rows.
# On YC5x40 U15 (174 windows, B <= 32) that was 276 of the conversion's 727 ms per call at 200 walkers (job 7506940,
# 174 syevj calls of ~1 ms and ~1800 small kernels). The kernel does all windows of a (walker, spin channel) in one warp.
# Opt-in until timed and validated (tests/test_givens_angles.py); the exact plans (rank_exact, maximal: null_mode for
# their empty modes) keep the XLA path.
ANGLES = os.environ.get("TROT_ANGLES_KERNEL", "0").strip().lower() not in ("", "0", "false", "no")
# Variant 1 (TrotGivensAngles): JacobiFused on every window's Gram matrix, a full eigendecomposition for one vector. On
# YC5x40 U15 one 162 ms launch at 200 walkers (21.7e9 instructions, job 7510241), 326 ms at 400 against the XLA
# path's 406 (jobs 7510239/40). Variant 2 (TrotGivensAngles2, the default): Householder tridiagonalisation, multisection
# for the extreme eigenvalue and inverse iteration for its vector (reference_extreme_eigenvector is its arithmetic in
# numpy), ~30x fewer operations per window at n = 25.
# Variant 3 uses the same eigensolver with the reflectors stored in the Gram workspace and one warp per block.
ANGLES_VARIANT = int(os.environ.get("TROT_ANGLES_KERNEL_VARIANT", "2"))
ANGLE_CHUNK = 16  # factor_op.cu kAngleChunk: the window's columns staged per pass
ANGLE_SMEM = 96 * 1024  # factor_op.cu kAngleSmem: shared memory per block of warps
ANGLE_MAX_B = int(os.environ.get("TROT_ANGLES_KERNEL_MAX_B", 64))  # larger windows keep the XLA path


class AnglesMeta(NamedTuple):
    """A channel group's orbital plans as the angles kernel reads them: blocks (n_blocks, 4) int32 per window with
    B > 1 in plan order (k, B, offset of its reference in refs, its first gate), occupied (spins, n_blocks) int32,
    refs (spins, sum of B) the windows' reference modes, max_b, n_gates (sum of B - 1)."""
    blocks: np.ndarray
    occupied: np.ndarray
    refs: np.ndarray
    max_b: int
    n_gates: int


_ANGLES_META = {}


def angles_meta(plans, complex_) -> AnglesMeta | None:
    """The AnglesMeta of a group of orbital plans sharing block sizes (cached per plan objects), None for plans the
    kernel does not take: exact plans (their empty modes are null_mode's), no window of B > 1, or complex references
    for real walkers."""
    key = (tuple(id(p) for p in plans), bool(complex_))
    hit = _ANGLES_META.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], plans)):
        return hit[1]
    meta = None
    sizes = np.asarray(plans[0].block_sizes, int)
    if not any(p.exact_for_all_walkers for p in plans) and np.any(sizes > 1):
        blocks, occupied, refs, offset, gate = [], [[] for _ in plans], [[] for _ in plans], 0, 0
        for k, B in enumerate(sizes):
            if B == 1:
                continue
            blocks.append((k, int(B), offset, gate))
            for s, p in enumerate(plans):
                occupied[s].append(int(bool(p.occupation[k])))
                refs[s].append(np.asarray(p.references[k]).ravel())
            offset += int(B)
            gate += int(B) - 1
        ref = np.stack([np.concatenate(r) for r in refs])
        if complex_ or not np.iscomplexobj(ref) or not np.any(ref.imag):
            ref = ref.astype(np.complex128) if complex_ else np.real(ref).astype(np.float64)
            meta = AnglesMeta(np.asarray(blocks, np.int32).reshape(-1, 4), np.asarray(occupied, np.int32), ref,
                              int(sizes.max()), gate)
    _ANGLES_META[key] = (tuple(plans), meta)
    return meta


def angles_shared_bytes(max_b, itemsize, variant=1):
    """One warp's shared workspace for windows up to max_b rows (factor_op.cu AngleItemBytes, Angle2ItemBytes)."""
    d = int(max_b)
    if variant in (2, 3):
        staged = d * (ANGLE_CHUNK + 1 if variant == 3 else ANGLE_CHUNK)
        matrices = d * (d | 1) if variant == 3 else 2 * d * d
        return ((staged + matrices + 5 * d) * itemsize + 9 * d * 8 + d * 4 + 15) // 16 * 16
    scalars = d * ANGLE_CHUNK + 2 * d * d + 3 * d + d // 2 + 1
    return (scalars * itemsize + (d + 2) * 8 + 15) // 16 * 16


def angle_warps_per_block(max_b, itemsize, variant=1):
    if variant == 3:
        return 1
    return max(1, min(8, ANGLE_SMEM // angles_shared_bytes(max_b, itemsize, variant)))


def angles_variant():
    """Use the requested angles kernel where present, falling back for older libraries."""
    if ANGLES_VARIANT == 3 and _STATE.get("angles3"):
        return 3
    return 2 if ANGLES_VARIANT in (2, 3) and _STATE.get("angles2") else 1


def givens_angles(C, plans):
    """engine.device_channel_angles' (angles, rows) of one walker's channel group C (spins, L, N) from one kernel call
    (vmap: expand_dims), or None where the kernel cannot take it (dtype, plans, windows above ANGLE_MAX_B or the shared
    memory budget, a library without TrotGivensAngles). angles: per gate, theta (spins,) (real) or (c, s) (complex), in
    channel_angles' order; rows: per site the rotated rows (spins, N)."""
    if C.dtype not in (jnp.dtype(jnp.float64), jnp.dtype(jnp.complex128)) or C.ndim != 3:
        return None
    complex_ = C.dtype == jnp.dtype(jnp.complex128)
    meta = angles_meta(plans, complex_)
    if meta is None or meta.max_b > ANGLE_MAX_B:
        return None
    _register()
    if not _STATE.get("angles"):
        return None
    variant = angles_variant()
    if angles_shared_bytes(meta.max_b, C.dtype.itemsize, variant) > SMEM_BUDGET:
        return None
    spins, L, N = C.shape
    out = (jax.ShapeDtypeStruct((spins, meta.n_gates, 2), C.dtype), jax.ShapeDtypeStruct((spins, L, N), C.dtype))
    target = (_TARGET_ANGLES, _TARGET_ANGLES2, _TARGET_ANGLES3)[variant - 1]
    call = jax.ffi.ffi_call(target, out, vmap_method="expand_dims")
    gates, rows = call(C, jnp.asarray(meta.blocks), jnp.asarray(meta.occupied), jnp.asarray(meta.refs, C.dtype),
                       max_b=np.int64(meta.max_b), max_sweeps=np.int64(MAX_SWEEPS), tol=np.float64(TOL),
                       warps_per_block=np.int64(angle_warps_per_block(meta.max_b, C.dtype.itemsize, variant)))
    if complex_:
        angles = [(gates[:, g, 0], gates[:, g, 1]) for g in range(meta.n_gates)]
    else:
        angles = [gates[:, g, 0] for g in range(meta.n_gates)]
    return angles, [rows[:, i, :] for i in range(L)]


def _sturm_count(d, f2, x, pivmin):
    """factor_op.cu SturmCount: the eigenvalues below x of the symmetric tridiagonal (d, f2 = off-diagonals^2)."""
    q = d[0] - x
    q = -pivmin if abs(q) < pivmin else q
    count = int(q < 0)
    for i in range(1, len(d)):
        q = d[i] - x - f2[i - 1] / q
        q = -pivmin if abs(q) < pivmin else q
        count += int(q < 0)
    return count


def reference_extreme_eigenvector(G, occupied):
    """Variant 2's arithmetic (factor_op.cu ExtremeVector2) in numpy for one Hermitian G (n x n): (eigenvalue, unit
    eigenvector) of its largest eigenvalue (occupied) or smallest, by Householder tridiagonalisation, real off-diagonals
    by diagonal phases, 33-point multisection with Sturm counts, two inverse-iteration solves (LU with partial
    pivoting) and the back-transform. The CPU tests check it against numpy's eigh."""
    A = np.array(G, dtype=np.result_type(G, np.float64), copy=True)
    n = A.shape[0]
    complex_ = np.iscomplexobj(A)
    eps, tiny = np.finfo(float).eps, np.finfo(float).tiny
    us, betas = [None] * max(n - 2, 0), [0.0] * max(n - 2, 0)
    esub = np.zeros(max(n - 1, 0), A.dtype)
    for j in range(n - 2):
        x = A[j + 1:, j].copy()
        s = np.sqrt(np.sum(np.abs(x) ** 2))
        if not s > 0:
            continue
        x0, ax0 = x[0], abs(x[0])
        phi = (x0 / ax0 if ax0 > 0 else 1.0) if complex_ else (-1.0 if x0 < 0 else 1.0)
        u = x.copy()
        u[0] = x0 + phi * s
        b = 1.0 / (s * (s + ax0))
        sub = A[j + 1:, j + 1:]
        p = sub @ u
        w = b * p - 0.5 * b * b * np.real(np.vdot(u, p)) * u
        A[j + 1:, j + 1:] = sub - np.outer(u, w.conj()) - np.outer(w, u.conj())
        esub[j] = -phi * s
        us[j], betas[j] = u, b
    if n >= 2:
        esub[n - 2] = A[n - 1, n - 2]
    d = np.real(np.diag(A)).copy()
    f = np.abs(esub)
    f2 = f * f
    phases = np.ones(n, A.dtype)
    for j in range(n - 1):
        phases[j + 1] = phases[j] * (esub[j] / f[j] if f[j] > 0 else 1.0)
    r = np.zeros(n)
    r[:-1] += f
    r[1:] += f
    lo, hi = float(np.min(d - r)), float(np.max(d + r))
    scale = max(abs(lo), abs(hi))
    lo -= 4 * eps * scale + tiny
    hi += 4 * eps * scale + tiny
    pivmin = tiny * max(1.0, float(f2.max()) if n > 1 else 0.0)
    target = n if occupied else 1
    for _ in range(64):
        width = hi - lo
        if not width > 2 * eps * max(abs(lo), abs(hi)) + tiny:
            break
        xs = [lo + width * ((l + 1) / 33.0) for l in range(32)]
        hits = [l for l, x in enumerate(xs) if _sturm_count(d, f2, x, pivmin) >= target]
        if not hits:
            nlo, nhi = lo + width * (32 / 33.0), hi
        else:
            l = hits[0]
            nhi, nlo = xs[l], (lo if l == 0 else xs[l - 1])
        if nlo == lo and nhi == hi:
            break
        lo, hi = nlo, nhi
    lam = 0.5 * (lo + hi)
    # inverse iteration: T' - lam, LU with partial pivoting
    pert = 4 * eps * max(abs(lam), scale) + tiny
    a = d - lam
    up1, low, up2, piv = f.copy(), f.copy(), np.zeros(max(n - 1, 0)), np.zeros(max(n - 1, 0), bool)
    for i in range(n - 1):
        if abs(a[i]) >= abs(low[i]):
            if abs(a[i]) < pert:
                a[i] = -pert if a[i] < 0 else pert
            low[i] = low[i] / a[i]
            a[i + 1] -= low[i] * up1[i]
        else:
            piv[i] = True
            mult = a[i] / low[i]
            a[i] = low[i]
            old = a[i + 1]
            a[i + 1] = up1[i] - mult * old
            if i + 2 < n:
                up2[i] = up1[i + 1]
                up1[i + 1] = -mult * up1[i + 1]
            up1[i] = old
            low[i] = mult
    if abs(a[n - 1]) < pert:
        a[n - 1] = -pert if a[n - 1] < 0 else pert
    y = 1.0 + 0.5 * np.sin(1.0 + np.arange(n))
    for _ in range(2):
        for i in range(n - 1):
            if piv[i]:
                y[i], y[i + 1] = y[i + 1], y[i]
            y[i + 1] -= low[i] * y[i]
        y[n - 1] /= a[n - 1]
        if n >= 2:
            y[n - 2] = (y[n - 2] - up1[n - 2] * y[n - 1]) / a[n - 2]
        for i in range(n - 3, -1, -1):
            y[i] = (y[i] - up1[i] * y[i + 1] - up2[i] * y[i + 2]) / a[i]
        y /= np.linalg.norm(y) or 1.0
    z = phases * y
    for j in range(n - 3, -1, -1):
        if betas[j] == 0.0:
            continue
        z[j + 1:] -= us[j] * (betas[j] * np.vdot(us[j], z[j + 1:]))
    return lam, z


def reference_angles(C, plans):
    """The angles kernel's algorithm in numpy on angles_meta's tables, one walker's group C (spins, L, N): gates
    (spins, n_gates, 2) as the kernel writes them ((c, s) complex, (theta, 0) real) and the rotated rows (spins, L, N);
    numpy's eigh in place of Jacobi. The CPU tests check the tables with it against utils.channel_angles."""
    C = np.asarray(C)
    complex_ = np.iscomplexobj(C)
    meta = angles_meta(plans, complex_)
    if meta is None:
        raise ValueError("these plans have no angles kernel tables (exact plans, or no window of B > 1)")
    spins, L, N = C.shape
    gates = np.zeros((spins, meta.n_gates, 2), C.dtype)
    rows = C.copy()
    for s in range(spins):
        x = rows[s]
        for b, (k, B, r0, g0) in enumerate(meta.blocks):
            W = x[k:k + B]
            _, V = np.linalg.eigh(W @ W.conj().T)
            v = V[:, -1] if meta.occupied[s, b] else V[:, 0]
            ref = meta.refs[s, r0:r0 + B]
            if complex_:
                dot = np.sum(ref.conj() * v)
                v = v * np.conj(dot / abs(dot)) if abs(dot) > 0 else v
            elif np.sum(v * ref) < 0:
                v = -v
            carry, chain = v[B - 1], []
            for j in range(B - 1, 0, -1):
                a = v[j - 1]
                if complex_:
                    r = np.sqrt(abs(a) ** 2 + abs(carry) ** 2)
                    c, sg = (np.conj(a) / r, np.conj(carry) / r) if r > 0 else (1.0 + 0.0j, 0.0j)
                    gates[s, g0 + B - 1 - j] = (c, sg)
                else:
                    theta = np.arctan2(carry, a)
                    c, sg = np.cos(theta), np.sin(theta)
                    gates[s, g0 + B - 1 - j] = (theta, 0.0)
                carry = c * a + sg * carry
                chain.append((c, sg))
            bottom = x[k + B - 1].copy()
            for slot, j in enumerate(range(B - 1, 0, -1)):
                c, sg = chain[slot]
                p = k + j - 1
                top = x[p].copy()
                x[p + 1] = np.conj(c) * bottom - np.conj(sg) * top
                bottom = c * top + sg * bottom
            x[k] = bottom
    return gates, rows


def reference_factor(M, op):
    """The kernel's arithmetic in numpy, one walker: Q (spins, n_rows, K), R (spins, K, n_cols) per sector from its
    exact block (numpy's QR and eigh in place of Householder and Jacobi)."""
    M = np.asarray(M)
    spins, n_rows, n_cols = M.shape
    dtype = np.result_type(M, np.float64)
    Q, R = np.zeros((spins, n_rows, op.K), dtype), np.zeros((spins, op.K, n_cols), dtype)
    for sigma, kind, rows, cols, rank, offset in op.sectors:
        B = M[sigma][np.ix_(rows, cols)]
        name = KINDS[kind]
        if name == "row1":
            q, r = np.ones((1, 1), dtype), B
        elif name == "col1":
            norm = np.linalg.norm(B)
            q = B / norm if norm > 0 else np.eye(len(rows), 1, dtype=dtype)
            r = np.full((1, 1), norm, dtype)
        elif name == "qr":
            q, r = np.linalg.qr(B)
            q, r = q[:, :rank], r[:rank]
        else:
            rows_side = name == "eigh_rows"
            G = B @ B.conj().T if rows_side else B.conj().T @ B
            w, V = np.linalg.eigh(G)
            top = np.argsort(-w, kind="stable")[:rank]
            Vk = V[:, top]
            if rows_side:
                q, r = Vk, Vk.conj().T @ B
            else:
                sk = np.sqrt(np.maximum(w[top], 0.0))
                q, r = (B @ Vk) / np.where(sk > 0, sk, 1.0)[None, :], sk[:, None] * Vk.conj().T
        Q[sigma][np.ix_(rows, np.arange(offset, offset + rank))] = q[:, :rank]
        R[sigma][np.ix_(np.arange(offset, offset + rank), cols)] = r[:rank]
    return Q, R
