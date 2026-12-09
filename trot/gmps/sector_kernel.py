"""The sector engine's site contraction in one CUDA kernel, on the exact block sizes (TROT_SECTOR_KERNEL=1).

The uniform overlap layout (trot.gmps.engine.make_factorized_layout) pads every transition of a site to the site's
largest blocks, and each site step is a chain of XLA ops around three batched GEMMs (engine._local, _legs, _gathered):
the gather of each transition's environment E[src], the three legs (alpha, beta, trial), the sign, and the sum into the
outgoing labels (engine._reduce: a gather of every label's transitions). On YC3x40 at trial bond 256 (job 7454790,
296 s per block) these GEMMs and the data movement around them were ~185 s, at ~344 W of the H100's 550 W: the GEMMs
multiply ~4.5x padding (overlap plans: 0.48 M exact of 2.3 M padded entries at walker bond 16, 6.4 M of 28.7 M at the
measurement's 64), and the gathers and sums copy every intermediate.

Here one kernel launch does a whole site: one thread block per (walker, output slot, tile of Kt output trial columns)
loops over the slot's transitions (sorted, so the sum has a fixed order), reads each one's input environment block in
place, contracts the trial leg, then the alpha and the beta leg on the transition's exact sizes (sizes, from the site
plan's walker_shapes and fixed_shapes), and accumulates sign x weight x the result in shared memory; the tile is written
once, zero beyond the exact sizes, in the layout's padded shape. Nothing else is written: no E[src], no per-transition
intermediate, no gather for the sum. Every entry is the same sum of the same products as engine._gathered's, in another
order (rounding).

Modes of the one primitive (the FFI target "trot_sector_apply", cublas_ext/sector_apply.cu):
- write (mode 0): the summed environments of the output labels, forward (left environments: transition t reads E[src],
  sums into dst; slots = the outgoing labels, sp.into) or backward (right environments: reads E[dst], sums into src;
  slots = sp.outof's labels). Optional per-transition weights scale each transition (the field sweep's diagonal factor
  of the chosen field: weights = sign x diagonal[physical]).
- dot (mode 1): slots keyed by (label, physical index) and, instead of writing, the dot product of each slot's sum with
  R[label] (the right environment of the outgoing bond), per walker, slot and K tile: the site marginals of the field
  sweep and of the measurement's left sweep (engine._plain_step) without the per-physical environments in memory.
The closings of the two-point families need neither: engine._family_step (TROT_FAMILY_CLOSE=right) moves the right
environment back through the closing insertion once (write, backward) and takes inner products with the open stack.

    out = site_apply(E, sp, (Wa, Wb, F), forward=True)       # == engine._gathered([engine._local(E, part)], ...)
    m = site_marginal(E, sp, (Wa, Wb, F), R)                  # (4,) == the field sweep's marginal

Inputs per walker (jax.vmap with vmap_method="expand_dims": the handler broadcasts every input's leading dimensions,
so the trial blocks shared by the walkers are not copied per walker): E (n_in, Pa, Pb, Pt), the walker gathers Wa
(T, Pa, Pa'), Wb (T, Pb, Pb') and the fixed blocks F (T, Pt, Pt') of a uniform layout's SitePlan; float64 or complex128.
Size-bucketed plans, the dense engine and anything the kernel cannot take (dtypes, shared memory) keep the XLA path:
site_apply / site_marginal return None and the engine falls back.

reference_apply is the kernel's algorithm in numpy (the tiles, the exact-size reads, the slot order): the CPU tests
check it, and the meta it reads, against engine._gathered; the GPU tests check the kernel against both.

TROT_SECTOR_KERNEL_VARIANT=2 (2026-11-13, the default since that evening) runs the target trot_sector_apply2: the same
inputs, outputs and per-entry sums, organised for instruction-level parallelism after Nsight Compute showed variant 1
latency-bound (job 7463816: one instruction per warp every 12 cycles, 37% of the stalls on L1 reads, 2 blocks per SM):
quads of 4 trial columns per thread, the tile in registers, 3 barriers per transition, and wider tiles (k_tile2).

Build: sbatch cublas_ext/build.sh (from trot/gmps), into cublas_ext/libtrot_sector_apply.so (or TROT_SECTOR_KERNEL_LIB).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

LIB = os.environ.get("TROT_SECTOR_KERNEL_LIB",
                     str(Path(__file__).resolve().with_name("cublas_ext") / "libtrot_sector_apply.so"))
_TARGET = "trot_sector_apply"
_TARGET2 = "trot_sector_apply2"
_TARGET2_DUAL = "trot_sector_apply2_dual"
_TARGET3 = "trot_sector_apply3"
_TARGET3_DUAL = "trot_sector_apply3_dual"
_TARGET4 = "trot_sector_apply4"
_TARGET4_DUAL = "trot_sector_apply4_dual"
_TARGET5 = "trot_sector_apply5"
_TARGET5_DUAL = "trot_sector_apply5_dual"
_TARGET_STACK = "trot_sector_apply_stack"
_STATE = {}  # "lib": the loaded library once its target is registered; "v2": its variant-2 target is too

# Dynamic shared memory per thread block at most (bytes): the tile Kt is the largest of TILES that fits. Two blocks of
# 96 KB share an H100 SM (227 KB); the kernel opts in above 48 KB (TrotSectorApplyInit).
SMEM_BUDGET = int(os.environ.get("TROT_SECTOR_KERNEL_SMEM", 96 * 1024))
TILES = (16, 8, 4, 2, 1)

# Variant 2 (TROT_SECTOR_KERNEL_VARIANT=2, the target trot_sector_apply2, 2026-11-13; THE DEFAULT since 2026-11-13 eve:
# YC3x40 U8 T256 112.9 -> 94.5 s/block alone, 83.1 with the factor kernel's variant 2, energies identical, jobs
# 7465334-6; TROT_SECTOR_KERNEL_VARIANT=1 is the earlier kernel):
# the same sums, per entry in the same order, arranged for instruction-level parallelism (cublas_ext/sector_apply.cu,
# SiteApply2: quads of 4 trial columns per thread, the tile in registers, 3 barriers per transition). Its tiles: k_tile2
# within SMEM_BUDGET2 and QMAX_CAP quads per thread (1, 2 or 4). MIN_BLOCKS:
# the resident blocks per SM the kernel is compiled for (__launch_bounds__): 2 (up to 128 registers) by default; 3
# keeps to 80 registers, which spilled 56-152 bytes per thread in the complex kernels (build 7464991), and takes at
# most 2 quads per thread.
VARIANT = int(os.environ.get("TROT_SECTOR_KERNEL_VARIANT", "2"))
QMAX_CAP = int(os.environ.get("TROT_SECTOR_KERNEL_QMAX", 2))
MIN_BLOCKS = int(os.environ.get("TROT_SECTOR_KERNEL_MINB", 2))
# Variant 2's tile budget: 110 KB when compiled for two blocks per SM (the default: at 128 registers per thread two
# blocks fill the SM's registers whatever the shared memory, so a 75 KB budget only narrowed the tiles: YC5x40 at trial
# bond 1024 took 6 tiles of 21 trial columns where 110 KB takes 4 of 31; YC3x40's tiles are the same at both, 2026-11-16),
# 75 KB for three.
SMEM_BUDGET2 = int(os.environ.get("TROT_SECTOR_KERNEL_SMEM2", (75 if MIN_BLOCKS == 3 else 110) * 1024))
# Variant 3 (TROT_SECTOR_KERNEL_VARIANT=3, the targets trot_sector_apply3 and _dual, 2026-11-16; opt-in until timed):
# variant 2 with coalesced global reads and writes and bank-conflict-free shared stores (sector_apply.cu SiteApply3;
# Nsight Compute job 7481385: 72% of the global sectors variant 2 moved at the measurement's bond 64 were unused).
# Its tiles (k_tile3) within SMEM_BUDGET3: two blocks per H100 SM.
SMEM_BUDGET3 = int(os.environ.get("TROT_SECTOR_KERNEL_SMEM3", 110 * 1024))
# Variant 4 (TROT_SECTOR_KERNEL_VARIANT=4, the targets trot_sector_apply4 and _dual, 2026-11-17; opt-in until tested and
# timed): variant 2 with y1, the trial leg (80% of the exact work at walker bond 16, 53% at the measurement's bond 64 on
# YC5x40), on the FP64 tensor cores (mma.sync.m8n8k4, sector_apply.cu SiteApply2<..., MMA=true>); variant 2's tiles
# (k_tile2), shared memory and launch bounds. A library without its targets falls back to variant 2.
QMAXES = (1, 2, 4)
THREADS = 256  # sector_apply.cu kThreads
WARPS = THREADS // 32  # sector_apply.cu kWarps
MAX_TILE = 64  # the handlers' k_tile bound
# Variant 5 (TROT_SECTOR_KERNEL_VARIANT=5, the targets trot_sector_apply5 and _dual, 2026-11-17; opt-in until tested
# and timed): all three legs on the FP64 tensor cores (sector_apply.cu SiteApply5): y1 as variant 4, the alpha and the
# beta leg as 8 x 8 mma.sync tiles, the tile kept by each warp as UMAX "units" of 8 output rows B x 8 columns (A, j) in
# MMA fragment layout across the transitions. Its tiles: k_tile5, ceil(Pob / 8) x ceil(Poa Kt / 8) units within UMAX_CAP
# per warp (UMAXES; 4 units hold as many registers as variant 2's 2 quads per thread) and _entries5 within
# SMEM_BUDGET2; two blocks per SM. The fused field-sweep step takes at most DUAL_UMAX_CAP (the two fields' tiles in
# registers: 2 units each as variant 2's dual one quad). A library without its targets falls back to variant 4.
UMAXES = (1, 2, 4, 8)
UMAX_CAP = int(os.environ.get("TROT_SECTOR_KERNEL_UMAX", 4))
DUAL_UMAX_CAP = int(os.environ.get("TROT_FIELD_FUSED_UMAX", 2))


def available() -> bool:
    """The kernel can run here: a GPU backend and the built library (looked up once: the engine asks at every site
    while it traces)."""
    if "available" not in _STATE:
        _STATE["available"] = jax.default_backend() == "gpu" and Path(LIB).exists()
    return _STATE["available"]


def _register():
    if "lib" in _STATE:
        return
    if not Path(LIB).exists():
        raise RuntimeError(f"TROT_SECTOR_KERNEL=1 needs {LIB}: build it first (from trot/gmps: sbatch "
                           "cublas_ext/build.sh), or set TROT_SECTOR_KERNEL_LIB")
    library = ctypes.cdll.LoadLibrary(LIB)
    jax.devices()  # the CUDA context exists before the kernel's shared-memory opt-in
    status = int(library.TrotSectorApplyInit())
    if status != 0:
        raise RuntimeError(f"TrotSectorApplyInit failed with CUDA error {status}")
    jax.ffi.register_ffi_target(_TARGET, jax.ffi.pycapsule(library.TrotSectorApply), platform="CUDA")
    _STATE["v2"] = hasattr(library, "TrotSectorApply2")  # libraries built before 2026-11-13 evening have variant 1 only
    if _STATE["v2"]:
        jax.ffi.register_ffi_target(_TARGET2, jax.ffi.pycapsule(library.TrotSectorApply2), platform="CUDA")
    _STATE["dual"] = hasattr(library, "TrotSectorApply2Dual")  # 2026-11-13 late: the fused field-sweep step
    if _STATE["dual"]:
        jax.ffi.register_ffi_target(_TARGET2_DUAL, jax.ffi.pycapsule(library.TrotSectorApply2Dual), platform="CUDA")
    _STATE["v3"] = hasattr(library, "TrotSectorApply3")  # 2026-11-16: coalesced, bank-conflict-free variant
    if _STATE["v3"]:
        jax.ffi.register_ffi_target(_TARGET3, jax.ffi.pycapsule(library.TrotSectorApply3), platform="CUDA")
        jax.ffi.register_ffi_target(_TARGET3_DUAL, jax.ffi.pycapsule(library.TrotSectorApply3Dual), platform="CUDA")
    _STATE["v4"] = hasattr(library, "TrotSectorApply4")  # 2026-11-17: the trial leg on the tensor cores
    if _STATE["v4"]:
        jax.ffi.register_ffi_target(_TARGET4, jax.ffi.pycapsule(library.TrotSectorApply4), platform="CUDA")
        jax.ffi.register_ffi_target(_TARGET4_DUAL, jax.ffi.pycapsule(library.TrotSectorApply4Dual), platform="CUDA")
    _STATE["v5"] = hasattr(library, "TrotSectorApply5")  # 2026-11-17: all three legs on the tensor cores
    if _STATE["v5"]:
        jax.ffi.register_ffi_target(_TARGET5, jax.ffi.pycapsule(library.TrotSectorApply5), platform="CUDA")
        jax.ffi.register_ffi_target(_TARGET5_DUAL, jax.ffi.pycapsule(library.TrotSectorApply5Dual), platform="CUDA")
    _STATE["stack"] = hasattr(library, "TrotSectorApplyStack")
    if _STATE["stack"]:
        jax.ffi.register_ffi_target(_TARGET_STACK, jax.ffi.pycapsule(library.TrotSectorApplyStack), platform="CUDA")
    _STATE["lib"] = library


def _variant() -> int:
    """The variant that runs: TROT_SECTOR_KERNEL_VARIANT where the library has its target, else variant 2 (or 1; with
    a warning once). Variants 4 and 5 do not fall back to 3 (a regression, kept for reference); 5 falls back to 4."""
    if VARIANT < 2:
        return 1
    _register()
    if VARIANT >= 5 and _STATE.get("v5"):
        have = 5
    elif VARIANT >= 4 and _STATE.get("v4"):
        have = 4
    elif VARIANT == 3 and _STATE.get("v3"):
        have = 3
    else:
        have = 2 if _STATE["v2"] else 1
    if have < VARIANT and not _STATE.get("warned"):
        import warnings

        warnings.warn(f"TROT_SECTOR_KERNEL_VARIANT={VARIANT} but {LIB} lacks its target (rebuild: sbatch "
                      f"cublas_ext/build.sh); using variant {have}")
        _STATE["warned"] = True
    return have


def _variant2() -> bool:
    """Variant 2 or 3 runs (the targets with qmax and k_tile2 / k_tile3 tiles)."""
    return _variant() >= 2


class SiteMeta(NamedTuple):
    """A site plan's transitions as the kernel reads them, for one direction and slot keying (host arrays, int32).
    in_index: (T,) the input label of each transition (src forward, dst backward); offsets (n_slots + 1,) and ids (T,):
    the transitions of each output slot, in increasing transition order; sizes (T, 6): the exact (in_a, out_a, in_b,
    out_b, in_k, out_k) of each transition in the direction's terms; group: slots per label (4 when keyed by the
    physical index too: slot = label x 4 + physical)."""
    in_index: np.ndarray
    offsets: np.ndarray
    ids: np.ndarray
    sizes: np.ndarray
    n_slots: int
    group: int


_META = {}  # (id(site plan), forward, physical) -> (site plan, SiteMeta): the plan is kept, so its id is not reused


def site_meta(sp, forward=True, physical=False) -> SiteMeta:
    """The SiteMeta of a SitePlan (engine._site_plan), cached per plan object."""
    key = (id(sp), bool(forward), bool(physical))
    hit = _META.get(key)
    if hit is not None and hit[0] is sp:
        return hit[1]
    src, dst = np.asarray(sp.src, np.int64), np.asarray(sp.dst, np.int64)
    walker = np.asarray(sp.walker_shapes, np.int64).reshape(len(src), 4)
    fixed = np.asarray(sp.fixed_shapes, np.int64).reshape(len(src), 2)
    ra, ca, rb, cb = walker.T
    rt, ct = fixed.T
    if forward:
        in_index, base, n_labels = src, dst, len(sp.into)
        sizes = np.stack([ra, ca, rb, cb, rt, ct], axis=1)
    else:
        in_index, base, n_labels = dst, src, len(sp.outof)
        sizes = np.stack([ca, ra, cb, rb, ct, rt], axis=1)
    group = 4 if physical else 1
    slot = base * group + (np.asarray(sp.physical, np.int64) if physical else 0)
    n_slots = int(n_labels) * group
    ids = np.argsort(slot, kind="stable")
    offsets = np.concatenate([[0], np.cumsum(np.bincount(slot, minlength=n_slots))])
    meta = SiteMeta(in_index.astype(np.int32), offsets.astype(np.int32), ids.astype(np.int32),
                    sizes.astype(np.int32), n_slots, group)
    _META[key] = (sp, meta)
    return meta


def k_tile(in_pads, out_pads, itemsize, budget=None):
    """The tile Kt of output trial columns per thread block: the largest of TILES (at most the next power of two of
    the output's trial padding) whose shared memory (the kernel's acc, y1, y2, the alpha, beta and trial tiles) fits
    the budget; None if not even Kt = 1 does."""
    budget = SMEM_BUDGET if budget is None else budget
    (pia, pib, pik), (poa, pob, pok) = (tuple(int(x) for x in p) for p in (in_pads, out_pads))
    cap = 1 << int(np.ceil(np.log2(max(pok, 1))))
    for kt in TILES:
        if kt > cap:
            continue
        entries = (poa * pob + pia * pib + poa * pib + pik) * kt + pia * poa + pib * pob
        if entries * itemsize <= budget:
            return kt
    return None


def k_tile2(in_pads, out_pads, itemsize, budget=None, qmax_cap=None):
    """Variant 2's tile: (Kt, qmax) with the fewest equal tiles of the output's trial padding whose Poa x ceil(Kt / 4)
    x Pob quads fit qmax x 256 (qmax in QMAXES, at most qmax_cap) and whose shared memory (y1, y2, the trial tile, the
    alpha block, two beta blocks; kp = 4 ceil(Kt / 4) columns) fits the budget; None if not even Kt = 1 does. At walker
    bond 16 / trial bond 256 (pads (6, 6, 37)) one tile of 37 columns, at the measurement's bond 64 ((20, 20, 37))
    ten of 4."""
    return _k_tile(in_pads, out_pads, itemsize, SMEM_BUDGET2 if budget is None else budget, qmax_cap,
                   MIN_BLOCKS == 3, _entries2)


def k_tile3(in_pads, out_pads, itemsize, budget=None, qmax_cap=None):
    """Variant 3's tile: as k_tile2 with variant 3's shared memory (_entries3: y1 and y2 rows of odd stride, the output
    stage) within SMEM_BUDGET3 (two blocks per SM). At (6, 6, 37) one tile of 37 columns, at (20, 20, 37) ten of 4."""
    return _k_tile(in_pads, out_pads, itemsize, SMEM_BUDGET3 if budget is None else budget, qmax_cap, False,
                   _entries3)


def k_tile4(in_pads, out_pads, itemsize, budget=None, qmax_cap=None):
    """Variant 4's tile: as k_tile2 with variant 4's shared memory (_entries4: at least the output stage)."""
    return _k_tile(in_pads, out_pads, itemsize, SMEM_BUDGET2 if budget is None else budget, qmax_cap,
                   MIN_BLOCKS == 3, _entries4)


def k_tile5(in_pads, out_pads, itemsize, budget=None, umax_cap=None):
    """Variant 5's tile: (Kt, umax) with the fewest equal tiles of the output's trial padding whose ceil(Pob / 8) x
    ceil(Poa Kt / 8) MMA units fit umax x 8 warps (umax in UMAXES, at most umax_cap, default UMAX_CAP) and whose shared
    memory (_entries5, by dtype: itemsize 16 complex, 8 real) fits the budget (default SMEM_BUDGET2); None if not even
    Kt = 1 does. At (6, 6, 37) complex, 4 units: one tile of 37 columns; at (20, 20, 37): ten of 4."""
    budget = SMEM_BUDGET2 if budget is None else budget
    cap = UMAX_CAP if umax_cap is None else umax_cap
    (pia, pib, pik), (poa, pob, pok) = (tuple(int(x) for x in p) for p in (in_pads, out_pads))
    if pok < 1:
        return None
    previous = None
    for n_tiles in range(1, pok + 1):
        kt = -(-pok // n_tiles)
        if kt > MAX_TILE or kt == previous:
            continue
        previous = kt
        units = -(-pob // 8) * -(-(poa * kt) // 8)
        need = -(-units // WARPS)
        umax = next((u for u in UMAXES if u >= need), None)
        if umax is None or umax > cap:
            continue
        if _entries5(pia, pib, pik, poa, pob, kt, itemsize) * itemsize <= budget:
            return kt, umax
    return None


def _spread5(s, itemsize):
    """sector_apply.cu Spread5: the smallest stride >= s whose 4 rows x 8 (complex) or 4 x 4 (real) consecutive entries
    fall into distinct shared-memory banks."""
    if itemsize == 16:
        while s % 8 not in (2, 6):
            s += 1
    else:
        while s % 16 not in (4, 12):
            s += 1
    return s


def _entries5(pia, pib, pik, poa, pob, kt, itemsize):
    """sector_apply.cu TileEntries for variant 5 (Strides5): y1 (Pia rows of sa1), y2 (Poa rows of sa2), the trial
    block (Pik rows of smk), the alpha block (Pia rows of sma), two beta blocks (Pib rows of smb), or the output stage
    (Poa Pob rows of Kt + 1) if larger."""
    sa1 = _spread5(pib * kt, itemsize)
    rs2 = _spread5(kt, itemsize)
    sa2 = _spread5(pib * rs2, itemsize)
    smk = _spread5(kt, itemsize)
    sma = _spread5(poa, itemsize)
    smb = _spread5(pob, itemsize)
    entries = pia * sa1 + poa * sa2 + pik * smk + pia * sma + 2 * pib * smb
    return max(entries, poa * pob * (kt + 1))


def _entries2(pia, pib, pik, poa, pob, kp):
    return (pia * pib + poa * pib + pik) * kp + pia * poa + 2 * pib * pob


def _entries4(pia, pib, pik, poa, pob, kp):
    """sector_apply.cu TileEntries for variant 4: variant 2's, or the output stage (Poa Pob rows of kp + 1) if larger."""
    return max(_entries2(pia, pib, pik, poa, pob, kp), poa * pob * (kp + 1))


def _entries3(pia, pib, pik, poa, pob, kp):
    """sector_apply.cu TileEntries for variant 3."""
    rs = kp + 1
    sa = pib * rs + (1 if (pib * rs) % 2 == 0 else 0)
    return max(pia * pib * rs + poa * sa + pik * kp + pia * poa + 2 * pib * pob, poa * pob * rs)


def _k_tile(in_pads, out_pads, itemsize, budget, qmax_cap, two_quads, entries_of):
    cap = QMAX_CAP if qmax_cap is None else qmax_cap
    if two_quads:  # the 80-register instantiations: one or two quads per thread
        cap = min(cap, 2)
    (pia, pib, pik), (poa, pob, pok) = (tuple(int(x) for x in p) for p in (in_pads, out_pads))
    if pok < 1:
        return None
    previous = None
    for n_tiles in range(1, pok + 1):
        kt = -(-pok // n_tiles)
        if kt > MAX_TILE or kt == previous:
            continue
        previous = kt
        nq = -(-kt // 4)
        need = -(-(poa * pob * nq) // THREADS)
        qmax = next((q for q in QMAXES if q >= need), None)
        if qmax is None or qmax > cap:
            continue
        entries = entries_of(pia, pib, pik, poa, pob, 4 * nq)
        if entries * itemsize <= budget:
            return kt, qmax
    return None


def _shapes(E, blocks, forward):
    """(in pads, out pads) of a site step: E (n_in, Pa, Pb, Pt) and the blocks' other sides."""
    Wa, Wb, F = blocks
    axis = -1 if forward else -2
    return tuple(E.shape[1:]), (Wa.shape[axis], Wb.shape[axis], F.shape[axis])


def _dtype(*arrays):
    dtype = jnp.result_type(*arrays)
    return dtype if dtype in (jnp.dtype(jnp.float64), jnp.dtype(jnp.complex128)) else None


def _call(E, blocks, weights, R, meta, forward, out_shape, kt, mode, dtype, qmax=None, variant=2):
    """One launch: variant 1 (qmax None), or variant 2 / 3 / 4 / 5 (trot_sector_apply2 / 3 / 4 with qmax quads per
    thread, trot_sector_apply5 with qmax MMA units per warp)."""
    _register()
    Wa, Wb, F = (x if x.dtype == dtype else x.astype(dtype) for x in blocks)
    E = E if E.dtype == dtype else E.astype(dtype)
    if qmax is None:
        target, extra = _TARGET, {}
    else:
        target = {3: _TARGET3, 4: _TARGET4, 5: _TARGET5}.get(variant, _TARGET2)
        extra = dict(qmax=np.int64(qmax), min_blocks=np.int64(2 if variant in (3, 5) else MIN_BLOCKS))
    call = jax.ffi.ffi_call(target, jax.ShapeDtypeStruct(out_shape, dtype), vmap_method="expand_dims")
    return call(E, Wa, Wb, F, weights, R, jnp.asarray(meta.in_index), jnp.asarray(meta.offsets),
                jnp.asarray(meta.ids), jnp.asarray(meta.sizes), forward=np.int64(bool(forward)),
                k_tile=np.int64(kt), mode=np.int64(mode), group=np.int64(meta.group), **extra)


def _tile(in_pads, out_pads, itemsize):
    """(Kt, qmax, variant) of the variant that runs (qmax None: variant 1; variant 5: qmax the MMA units per warp), or
    None if no variant takes the site; a site variant 5, 3 (or 2) cannot take falls back to the next lower variant (5
    to 4)."""
    variant = _variant()
    if variant == 5:
        tile = k_tile5(in_pads, out_pads, itemsize)
        if tile is not None:
            return tile + (5,)
    if variant == 3:
        tile = k_tile3(in_pads, out_pads, itemsize)
        if tile is not None:
            return tile + (3,)
    if variant in (4, 5):  # variant 2's tiles, with the output stage's shared memory
        tile = k_tile4(in_pads, out_pads, itemsize)
        if tile is not None:
            return tile + (4,)
    if variant >= 2:
        tile = k_tile2(in_pads, out_pads, itemsize)
        if tile is not None:
            return tile + (2,)
    kt = k_tile(in_pads, out_pads, itemsize)
    return None if kt is None else (kt, None, 1)


def _weights(sp, dtype, scale=None):
    weights = jnp.asarray(np.asarray(sp.sign, np.float64).reshape(-1)).astype(dtype)
    if scale is not None:
        weights = weights * jnp.asarray(scale)[np.asarray(sp.physical)].astype(dtype)
    return weights


def site_apply(E, sp, blocks, forward=True, scale=None):
    """The site's transitions applied to the environments E and summed into the output labels (n_out, *out pads):
    engine._gathered([engine._local(E, (sp, blocks), forward)], ...) with table "into" (forward) or "outof"
    (backward). scale: per-physical factors (4,) on the transitions (the field sweep's diagonal of the chosen field).
    None when the kernel cannot take it (dtype, shared memory)."""
    dtype = _dtype(E, *blocks) if scale is None else _dtype(E, *blocks, scale)
    if dtype is None:
        return None
    in_pads, out_pads = _shapes(E, blocks, forward)
    tile = _tile(in_pads, out_pads, jnp.dtype(dtype).itemsize)
    if tile is None:
        return None
    kt, qmax, variant = tile
    meta = site_meta(sp, forward, physical=False)
    return _call(E, blocks, _weights(sp, dtype, scale), jnp.zeros((1,), dtype), meta, forward,
                 (meta.n_slots,) + tuple(out_pads), kt, 0, dtype, qmax, variant)


def site_apply_stack(stack, first, moved, left, opened):
    """Move the surviving members and append one opening directly into the output stack.

    `moved` and `opened` are (SitePlan, blocks) pairs. Both launches use the same contractions and per-entry sums
    as site_apply. The CUDA handler reads the surviving suffix in place and writes the two outputs side by side.
    """
    _register()
    if not _STATE["stack"] or VARIANT < 2:
        return None
    move_plan, move_blocks = moved
    open_plan, open_blocks = opened
    dtype = _dtype(stack, *move_blocks)
    if dtype is None or dtype != _dtype(left, *open_blocks):
        return None
    move_pads = (stack.shape[2:], tuple(block.shape[-1] for block in move_blocks))
    open_pads = _shapes(left, open_blocks, True)
    move_tile = _tile(*move_pads, jnp.dtype(dtype).itemsize)
    open_tile = _tile(*open_pads, jnp.dtype(dtype).itemsize)
    if move_tile is None or open_tile is None or min(move_tile[2], open_tile[2]) < 2:
        return None
    move_meta, open_meta = site_meta(move_plan), site_meta(open_plan)
    if move_pads[1] != open_pads[1] or move_meta.n_slots != open_meta.n_slots:
        return None

    def operands(E, sp, blocks, meta, stack_axis=False):
        arrays = (*blocks, _weights(sp, dtype))
        if stack_axis:  # the shift uses the same site operands for every member of one walker
            arrays = tuple(x[None] for x in arrays)
        return (E.astype(dtype), *(x.astype(dtype) for x in arrays), jnp.asarray(meta.in_index),
                jnp.asarray(meta.offsets), jnp.asarray(meta.ids), jnp.asarray(meta.sizes))

    def attributes(tile, prefix):
        kt, qmax, variant = tile
        min_blocks = 2 if variant in (3, 5) else MIN_BLOCKS
        return {f"{prefix}_{key}": np.int64(value) for key, value in
                (("k_tile", kt), ("qmax", qmax), ("min_blocks", min_blocks), ("variant", variant))}

    shape = (stack.shape[0] - first + 1, move_meta.n_slots, *move_pads[1])
    call = jax.ffi.ffi_call(_TARGET_STACK, jax.ShapeDtypeStruct(shape, dtype), vmap_method="expand_dims")
    return call(*operands(stack, move_plan, move_blocks, move_meta, stack_axis=True),
                *operands(left, open_plan, open_blocks, open_meta), first=np.int64(first),
                **attributes(move_tile, "move"), **attributes(open_tile, "open"))


def site_marginal(E, sp, blocks, R):
    """(4,): sum over the transitions t of <sign_t legs(E[src_t]), R[dst_t]> by physical index, the forward step's
    marginal (engine.field_sweep, engine._plain_step) with R the right environment of the outgoing bond. None when the
    kernel cannot take it."""
    dtype = _dtype(E, *blocks, R)
    if dtype is None:
        return None
    in_pads, out_pads = _shapes(E, blocks, True)
    if tuple(R.shape[1:]) != tuple(out_pads):
        return None
    tile = _tile(in_pads, out_pads, jnp.dtype(dtype).itemsize)
    if tile is None:
        return None
    kt, qmax, variant = tile
    meta = site_meta(sp, True, physical=True)
    n_tiles = -(-int(out_pads[2]) // kt)
    R = R if R.dtype == dtype else R.astype(dtype)
    out = _call(E, blocks, _weights(sp, dtype), R, meta, True, (meta.n_slots, n_tiles), kt, 1, dtype, qmax, variant)
    return out.reshape(meta.n_slots // 4, 4, n_tiles).sum(axis=(0, 2))


# The fused field-sweep step (engine.FIELD_FUSED, TROT_FIELD_FUSED=1; 2026-11-13 late, opt-in until timed): its tiles
# take at most DUAL_QMAX_CAP quads per thread (each thread keeps both fields' tiles in registers).
DUAL_QMAX_CAP = int(os.environ.get("TROT_FIELD_FUSED_QMAX", 1))


def site_apply_dual(E, sp, blocks, R, diagonal):
    """The field sweep's site in one launch of variant 2 or 3 (the targets trot_sector_apply2_dual, _3_dual): (E0, E1,
    proposals) with E_f = site_apply(E, sp, blocks, True, scale=diagonal[f]) for both fields f (diagonal (2, 4): each field's factor
    per physical index) and proposals (2,) = <E_f, R> = diagonal @ site_marginal(E, sp, blocks, R), the dot products
    taken in the same launch (each tile against R before it is written). The field sweep (engine.field_sweep) then
    needs no marginal launch: the two candidate environments are computed once and the chosen one kept. None where
    the kernel cannot take it (variant 1, an older library, dtype, shared memory)."""
    variant = _variant()
    if variant < 2 or not _STATE.get("dual"):
        return None
    dtype = _dtype(E, *blocks, R, diagonal)
    if dtype is None:
        return None
    in_pads, out_pads = _shapes(E, blocks, True)
    if tuple(R.shape[1:]) != tuple(out_pads):
        return None
    tile = None
    if variant == 5:  # variant 5's dual target (units per warp); a site it cannot take falls back to variant 4's
        tile = k_tile5(in_pads, out_pads, jnp.dtype(dtype).itemsize, umax_cap=min(DUAL_UMAX_CAP, 4))
        target = _TARGET5_DUAL
    if variant == 3:  # variant 3's dual target; a site it cannot take falls back to variant 2's
        tile = k_tile3(in_pads, out_pads, jnp.dtype(dtype).itemsize, qmax_cap=min(DUAL_QMAX_CAP, 2))
        target = _TARGET3_DUAL
    if tile is None:
        variant = 4 if variant == 5 else variant
        tiles = k_tile4 if variant == 4 else k_tile2
        tile = tiles(in_pads, out_pads, jnp.dtype(dtype).itemsize, qmax_cap=min(DUAL_QMAX_CAP, 2))
        target = _TARGET4_DUAL if variant == 4 else _TARGET2_DUAL
    if tile is None:
        return None
    kt, qmax = tile
    meta = site_meta(sp, True, physical=False)
    n_tiles = -(-int(out_pads[2]) // kt)
    weights = jnp.concatenate([_weights(sp, dtype, diagonal[0]), _weights(sp, dtype, diagonal[1])])
    Wa, Wb, F = (x if x.dtype == dtype else x.astype(dtype) for x in blocks)
    E = E if E.dtype == dtype else E.astype(dtype)
    R = R if R.dtype == dtype else R.astype(dtype)
    shapes = (jax.ShapeDtypeStruct((2, meta.n_slots) + tuple(out_pads), dtype),
              jax.ShapeDtypeStruct((2, meta.n_slots, n_tiles), dtype))
    call = jax.ffi.ffi_call(target, shapes, vmap_method="expand_dims")
    out, dots = call(E, Wa, Wb, F, weights, R, jnp.asarray(meta.in_index), jnp.asarray(meta.offsets),
                     jnp.asarray(meta.ids), jnp.asarray(meta.sizes), k_tile=np.int64(kt), qmax=np.int64(qmax),
                     min_blocks=np.int64(2))
    return out[0], out[1], dots.sum(axis=(1, 2))


def reference_apply(E, blocks, weights, meta: SiteMeta, forward, out_pads, kt, R=None):
    """The kernel's algorithm in numpy, one walker (no batch): per slot and tile of kt output trial columns, the
    slot's transitions in order, each read on its exact sizes; write mode (R None): (n_slots, *out_pads), dot mode:
    (n_slots, n_tiles) of the slot sums' dot products with R[slot // group]."""
    Wa, Wb, F = (np.asarray(x) for x in blocks)
    E, weights = np.asarray(E), np.asarray(weights)
    poa, pob, pok = (int(x) for x in out_pads)
    n_tiles = -(-pok // kt)
    dtype = np.result_type(E, Wa, Wb, F, weights, np.float64)
    out = (np.zeros((meta.n_slots, poa, pob, pok), dtype) if R is None
           else np.zeros((meta.n_slots, n_tiles), np.result_type(dtype, R)))
    for slot in range(meta.n_slots):
        for z in range(n_tiles):
            k0 = z * kt
            acc = np.zeros((poa, pob, kt), dtype)
            for t in meta.ids[meta.offsets[slot]:meta.offsets[slot + 1]]:
                ia, oa, ib, ob, ik, ok = (int(x) for x in meta.sizes[t])
                width = min(kt, ok - k0)
                if width <= 0:
                    continue
                Ma = Wa[t][:ia, :oa] if forward else Wa[t].T[:ia, :oa]
                Mb = Wb[t][:ib, :ob] if forward else Wb[t].T[:ib, :ob]
                Mk = (F[t] if forward else F[t].T)[:ik, k0:k0 + width]
                Y1 = np.einsum("abk,kj->abj", E[meta.in_index[t], :ia, :ib, :ik], Mk)
                Y2 = np.einsum("aA,abj->Abj", Ma, Y1)
                acc[:oa, :ob, :width] += weights[t] * np.einsum("bB,Abj->ABj", Mb, Y2)
            width = min(kt, pok - k0)
            if R is None:
                out[slot, :, :, k0:k0 + width] = acc[:, :, :width]
            else:
                out[slot, z] = np.sum(acc[:, :, :width] * np.asarray(R)[slot // meta.group, :, :, k0:k0 + width])
    return out
