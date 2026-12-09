"""Batched engine for MPS-CPMC with Slater-determinant walkers, on CPU and GPU alike.

trot's MPS ops (trot.trial.mps, trot.meas.mps, trot.prop.mps_cpmc) run on it: kernels_for(plan, ...) builds, and
caches on the walker plan, the conversion circuit, the contraction layouts and the jitted kernels; the trial and
H|trial> blocks come from meas_ctx and exp(-dt K/2) and the HS factors from prop_ctx, assembled as DeviceData.

The algorithm is that of the host conversion (trot.gmps.utils.channel_mps, channel_mps_host below, the oracle of the
self-check and the tests): the walkers stay Slater determinants, each spin channel is converted to a charge-labelled
d=2 MPS with Fishman-White gates, truncating gate by gate with the orthogonality centre on the gate. What changes is
the layout, built for batches:

* compile_circuit turns every centre move and split into static gathers into padded batches of charge-sector
  blocks; each sector is factored by the reference method (_factor_block: closed form for one row/column, QR when
  exact, the Gram eigh when truncating), batched over walkers x spins x sectors per kind; both spin channels run
  in one batch when their gate sequences match (spin_batch), and size buckets keep the padding small.
* walker-trial contractions never form the d=4 walker: factorized (alpha, beta, trial) blocks per shared label,
  Pa*Pb*Pt*(Pa+Pb+Pt) per transition (make_factorized_plan, left_contract, right_environments, field_sweep).
  The trial may carry (N_up, N_dn) labels or particle-number labels only (a spin-rotated MpsTrial used as it is,
  see number_labels): then each walker label (N_alpha, N_beta) meets the trial's N_alpha + N_beta sector.
* walker QR by CholeskyQR2 with a Householder fallback (make_batch_qr("cholesky")).
* everything large (trial and H|trial> blocks, exp(-dt K/2), HS factors) is a jit argument (DeviceData), not an
  HLO constant; walkers are chunked with lax.map in params.n_chunks pieces (chunked; trot's run_qmc picks n_chunks
  from the compiled memory).

Host-side primitives (orbital and bond plans, sector plans, block factorisation) come from trot.gmps.utils.
"""
from __future__ import annotations

import itertools
import os
from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np
from jax import lax

from trot.gmps.utils import (
    BondPlan,
    OrbitalPlan,
    _abs2,
    _assemble,
    _block_plan,
    _factor_block,
    _is_complex,
    _key,
    _move_centre,
    align_mode,
    channel_angles,
    combine_channels,
    contract_real,
    gate_cs,
    gate_pair,
    givens,
    label_array,
    null_mode,
    rotate_rows,
    sector_plan,
)
from trot.gmps import factor_kernel, sector_kernel
from trot.prop.hubbard_cpmc_ops import sample_hs_field
from trot.prop.types import PropState, QmcParams
from trot.walkers import _qr as qr_with_det

def constrain_ratio(ratio, weight_floor):
    """trot's cpmc_step rule: zero every overlap ratio at or below the floor; a real weight factor.

    This is also the constrained-path condition (a sign change gives ratio <= 0),
    so it cannot be dropped; weight_floor=0 keeps only the constraint.

    Complex ratios (complex trial or h1: a phase problem instead of a sign problem) are projected with the
    phaseless / constrained-phase rule |r| max(0, cos arg r) = max(0, Re r) (Zhang and Krakauer, PRL 90, 136401),
    the factor CPMC uses with twisted boundary conditions: the walker keeps its complex overlap, its weight takes
    Re r, and walkers whose overlap phase turns by more than pi/2 in one step are killed. For a real ratio this is
    exactly the sign rule above.

    A ratio that is not finite (0/0 or x/0: a walker whose old overlap is 0, e.g. truncated out of the trial's
    sectors, or a NaN overlap) gives 0, as trot.prop.cpmc._importance: the walker dies instead of carrying a NaN
    weight, which the population-control mean spread to every walker (YC5x40 U15, 7490144, from block 12).
    """
    finite = jnp.isfinite(ratio)
    if _is_complex(ratio):
        ratio = jnp.real(ratio)
    return jnp.where(finite & (ratio > weight_floor), ratio, 0.0)


def _charge_index(labels):
    grouped = {}
    for i, charge in enumerate(map(tuple, np.asarray(labels).tolist())):
        grouped.setdefault(charge, []).append(i)
    return {charge: np.asarray(indices, int) for charge, indices in grouped.items()}


def channel_mps_host(C, plan: OrbitalPlan, bond_plan: BondPlan | None = None):
    """channel_mps run eagerly in NumPy: the original per-sector QR/eigh algorithm,
    used as an independent reference for the device conversion."""
    tensors = [np.eye(2)[int(o)].reshape(1, 2, 1) for o in plan.occupation]
    charges = [np.zeros(1, int)]
    for o in plan.occupation:
        charges.append(charges[-1] + int(o))
    C = np.asarray(C)
    angles, rows = channel_angles(C if np.iscomplexobj(C) else C.astype(float), plan, xp=np)
    centre = None
    for gate_index, (site, theta) in enumerate(reversed(angles)):
        centre = _move_centre(tensors, charges, centre, site, xp=np)
        kept = None if bond_plan is None else bond_plan.kept_per_sector[gate_index]
        pair = gate_pair(tensors[site], tensors[site + 1], theta, xp=np)
        Dl, _, _, Dr = pair.shape
        matrix = pair.reshape(2 * Dl, 2 * Dr)
        split = sector_plan(charges[site], charges[site + 2], kept)
        left, right = [], []
        for r, c, rank in split.sectors:
            q, rr = _factor_block(matrix[np.ix_(r, c)], rank, rank < min(len(r), len(c)), np)
            left.append(q)
            right.append(rr)
        A, B = _assemble(left, right, split, xp=np)
        tensors[site], tensors[site + 1] = A.reshape(Dl, 2, -1), B.reshape(-1, 2, Dr)
        charges[site + 1] = split.middle_charges
        centre = site + 1
    gauge = np.linalg.det(np.stack([rows[i] for i in np.flatnonzero(plan.occupation)]))
    return tensors, charges, (complex(gauge) if np.iscomplexobj(gauge) else float(gauge))


def mps_overlap_host(a, b):
    """<a|b> on the host, conjugating a (a float for real MPS, a complex otherwise)."""
    env = np.ones((1, 1))
    for x, y in zip(a, b):
        env = np.einsum("ab,apc,bpd->cd", env, np.conj(np.asarray(x)), np.asarray(y))
    value = env.reshape(())
    return complex(value) if np.iscomplexobj(value) else float(value)


# ============================================================================
# Static circuit: every centre move and split of channel_mps, as gather maps
# ============================================================================
#
# One compiled circuit converts a group of spin channels (both, whenever they
# share a gate sequence) in one batched pass. Each channel keeps its own charge
# sectors and kept ranks: tensors are stored zero-padded to the largest bond of
# the group and every op gathers each channel's sector blocks with its own index
# maps. Every sector is factored by the method trot.gmps.utils._factor_block uses
# for it, batched over all sectors of that kind in the op:
#   row1       single row:                Q = 1, R = block             (closed form)
#   col1       single column:             Q = block/|block|, R = |block| (closed form)
#   qr         exact (moves, full splits): reduced QR
#   eigh_rows  truncated, rows <= cols:   top eigenvectors of block block^T
#   eigh_cols  truncated, rows > cols:    top eigenvectors of block^T block
# Padding leaves each factorisation mathematically unchanged: padded rows and
# columns are zero, and each Gram matrix gets -trace on its padded diagonal
# entries, so padded directions decouple and sort below every real eigenvalue.

SECTOR_KINDS = ("row1", "col1", "qr", "eigh_rows", "eigh_cols")


class SectorClass(NamedTuple):
    kind: str
    gather: np.ndarray  # (spins, S, r, c) flat indices into the padded matrix (sentinel: its size)
    pad: np.ndarray | None  # (spins, S, n, n) ones on the padded diagonal of the Gram matrix (eigh kinds)
    k: int  # columns of Q (rows of R) per sector


class FactorOp(NamedTuple):
    """One factorisation M = Q R of the conversion, for every channel of a group.

    kind "move" is the exact QR (step +1) or LQ (step -1) that shifts the
    orthogonality centre; "gate" splits a gated pair, truncating to the kept ranks.
    """
    kind: str
    site: int
    step: int  # +1 / -1 for moves, 0 for gates
    gate: int  # index into the applied gate sequence, -1 for moves
    n_rows: int  # padded matrix shape, shared by the group
    n_cols: int
    K: int  # padded new bond dimension (the largest in the group)
    classes: tuple  # one SectorClass per sector kind present
    q_index: np.ndarray  # (spins, n_rows, K) flat indices into the concatenated Q blocks (sentinel: size)
    r_index: np.ndarray  # (spins, K, n_cols) flat indices into the concatenated R blocks
    # every real sector, unpadded: (channel, SECTOR_KINDS index, rows of M, columns of M, rank, first column of Q /
    # row of R); Q[rows, offset:offset+rank] and R[offset:offset+rank, columns] are its factors, zero elsewhere
    # (factor_kernel: the factorisation on these exact sizes)
    sectors: tuple = ()


class Circuit(NamedTuple):
    occupation: np.ndarray  # (spins, L)
    gate_sites: tuple  # gate sites in application order, shared by the group
    ops: tuple
    charges: tuple  # per channel: final bond labels, i.e. the walker channel labels
    pads: tuple  # final padded bond dimensions


def gate_sites(plan: OrbitalPlan):
    """Sites of channel_angles' rotations in planning order (its static output)."""
    sites = []
    for k, B in enumerate(plan.block_sizes):
        for j in range(int(B) - 1, 0, -1):
            sites.append(k + j - 1)
    return sites


def _sector_kind(n_rows, n_cols, truncate):
    """The branch trot.gmps.utils._factor_block takes for a block of this shape."""
    if min(n_rows, n_cols) == 1:
        return "row1" if n_rows == 1 else "col1"
    if not truncate:
        return "qr"
    return "eigh_rows" if n_rows <= n_cols else "eigh_cols"


def _bucket(name, n_rows, n_cols, buckets):
    """The size bucket of a sector of kind `name`: the index of the first bound in `buckets` that its size (the
    Gram dimension for eigh kinds, the larger side for QR) does not exceed, len(buckets) above all of them.
    buckets=None puts every sector of a kind in bucket 0: one class per kind, the original layout."""
    if buckets is None or name in ("row1", "col1"):
        return 0
    size = n_rows if name == "eigh_rows" else n_cols if name == "eigh_cols" else max(n_rows, n_cols)
    return next((i for i, bound in enumerate(buckets) if size <= bound), len(buckets))


def _group_op(kind, site, step, gate, specs, n_rows, n_cols, buckets=None) -> FactorOp:
    """specs: per channel (row_map, col_map, SectorPlan, truncate flags), where the
    maps take the channel's own row/column indices to the padded matrix.

    buckets: increasing size bounds. Each kind's sectors are split by size into one class per bucket, each padded
    to its own largest member instead of the op's largest: the same factorisations on smaller padded matrices
    (and smaller cuSOLVER kernels, e.g. the 16x16 batched Jacobi instead of the 32x32 one)."""
    spins = len(specs)
    K = max(len(plan.middle_charges) for _, _, plan, _ in specs)
    members = {}  # (kind, bucket) -> per channel, its sectors of that class
    sector_list = []  # FactorOp.sectors
    for sigma, (row_map, col_map, plan, truncate) in enumerate(specs):
        offset = 0
        for (ri, ci, rank), trunc in zip(plan.sectors, truncate):
            name = _sector_kind(len(ri), len(ci), trunc)
            key = (name, _bucket(name, len(ri), len(ci), buckets))
            per_spin = members.setdefault(key, [[] for _ in range(spins)])
            per_spin[sigma].append((row_map[ri], col_map[ci], rank, offset))
            sector_list.append((sigma, SECTOR_KINDS.index(name), np.asarray(row_map[ri], int),
                                np.asarray(col_map[ci], int), int(rank), int(offset)))
            offset += rank
        assert offset == len(plan.middle_charges)

    classes = []
    q_index = np.full((spins, n_rows, K), -1, np.int64)
    r_index = np.full((spins, K, n_cols), -1, np.int64)
    q_base = r_base = 0
    for key in sorted(members, key=lambda kb: (SECTOR_KINDS.index(kb[0]), kb[1])):
        name, per_spin = key[0], members[key]
        S = max(len(x) for x in per_spin)
        found = [m for x in per_spin for m in x]
        r = max(len(m[0]) for m in found)
        c = max(len(m[1]) for m in found)
        k = 1 if name in ("row1", "col1") else max(m[2] for m in found)
        gather = np.full((spins, S, r, c), n_rows * n_cols, np.int64)
        n_gram = r if name == "eigh_rows" else c
        pad = np.zeros((spins, S, n_gram, n_gram)) if name.startswith("eigh") else None
        for sigma, sectors in enumerate(per_spin):
            for s in range(S):
                if s >= len(sectors):  # padding sector of a channel with fewer sectors of this kind
                    if pad is not None:
                        pad[sigma, s] = np.eye(n_gram)
                    continue
                rows, cols, rank, offset = sectors[s]
                gather[sigma, s, :len(rows), :len(cols)] = rows[:, None] * n_cols + cols[None, :]
                if pad is not None:
                    valid = len(rows) if name == "eigh_rows" else len(cols)
                    idx = np.arange(valid, n_gram)
                    pad[sigma, s, idx, idx] = 1.0
                for j in range(rank):
                    q_index[sigma, rows, offset + j] = q_base + s * r * k + np.arange(len(rows)) * k + j
                    r_index[sigma, offset + j, cols] = r_base + s * k * c + j * c + np.arange(len(cols))
        classes.append(SectorClass(name, gather, pad, k))
        q_base += S * r * k
        r_base += S * k * c
    q_index[q_index < 0] = q_base  # the zero appended after the concatenated blocks
    r_index[r_index < 0] = r_base
    return FactorOp(kind, site, step, gate, n_rows, n_cols, K, tuple(classes), q_index, r_index, tuple(sector_list))


def _move_op(charges, pads, site, step, buckets=None):
    """The static part of _shift_centre for every channel; updates labels and pads."""
    Pl, Pr = pads[site], pads[site + 1]
    specs = []
    for q in charges:
        ql, qr = q[site], q[site + 1]
        Dl, Dr = len(ql), len(qr)
        if step > 0:  # M = A.reshape(2 Dl, Dr): row a*2 + p, column b
            rows, columns = (ql[:, None] + np.arange(2)).ravel(), qr
            row_map, col_map = np.arange(2 * Dl), np.arange(Dr)
        else:  # M = A.reshape(Dl, 2 Dr).T: row p*Dr + b, column a
            rows, columns = (qr[None, :] - np.arange(2)[:, None]).ravel(), ql
            row_map, col_map = (np.arange(2)[:, None] * Pr + np.arange(Dr)[None, :]).ravel(), np.arange(Dl)
        plan = _block_plan(_key(rows), _key(columns))
        specs.append((row_map, col_map, plan, [False] * len(plan.sectors)))
    n_rows, n_cols = (2 * Pl, Pr) if step > 0 else (2 * Pr, Pl)
    op = _group_op("move", site, step, -1, specs, n_rows, n_cols, buckets=buckets)
    bond = site + 1 if step > 0 else site
    for q, (_, _, plan, _) in zip(charges, specs):
        q[bond] = plan.middle_charges
    pads[bond] = op.K
    return op


def _gate_op(charges, pads, site, gate, kept, buckets=None):
    """The static part of split_pair for every channel; updates labels and pads."""
    Pl, Pr = pads[site], pads[site + 2]
    specs = []
    for q, kept_q in zip(charges, kept):
        ql, qr = q[site], q[site + 2]
        Dl, Dr = len(ql), len(qr)
        split = sector_plan(ql, qr, kept_q)
        truncate = [rank < min(len(r), len(c)) for r, c, rank in split.sectors]
        # M = pair.reshape(2 Dl, 2 Dr): row a*2 + p, column q*Dr + b
        row_map = np.arange(2 * Dl)
        col_map = (np.arange(2)[:, None] * Pr + np.arange(Dr)[None, :]).ravel()
        specs.append((row_map, col_map, split, truncate))
    op = _group_op("gate", site, 0, gate, specs, 2 * Pl, 2 * Pr, buckets)
    for q, (_, _, split, _) in zip(charges, specs):
        q[site + 1] = split.middle_charges
    pads[site + 1] = op.K
    return op


def compile_circuit(plans, bond_plans, buckets=None) -> Circuit:
    """Replay channel_mps symbolically for a group of channels sharing one gate
    sequence. Bond labels depend only on the orbital plans and the frozen kept
    counts, so the whole conversion (which tensor is factored, in which charge
    sectors, by which method, keeping how many vectors) is fixed here once.

    buckets: size bounds for splitting each factorisation's sector classes (see _group_op); None keeps one
    class per sector kind. The arithmetic per sector is the same either way."""
    sites = gate_sites(plans[0])[::-1]
    if any(gate_sites(p)[::-1] != sites for p in plans[1:]):
        raise ValueError("channels of one group must share their gate sequence")
    charges = []
    for plan in plans:
        q = [np.zeros(1, int)]
        for o in plan.occupation:
            q.append(q[-1] + int(o))
        charges.append(q)
    pads = [1] * len(charges[0])
    ops, centre = [], None
    for g, site in enumerate(sites):
        if centre is not None:  # None: the initial product state is already canonical
            while centre != site:
                step = -1 if centre > site else 1
                ops.append(_move_op(charges, pads, centre, step, buckets))
                centre += step
        kept = [None if b is None else b.kept_per_sector[g] for b in bond_plans]
        ops.append(_gate_op(charges, pads, site, g, kept, buckets))
        centre = site + 1
    return Circuit(np.stack([np.asarray(p.occupation) for p in plans]), tuple(sites), tuple(ops),
                   tuple(tuple(q) for q in charges), tuple(pads))


def padding_stats(circuit: Circuit):
    """How much of the batched factorisation work is padding, per walker and conversion.

    Every class pads its sectors (and the channels' missing sectors) to one shape. The work of a matrix is
    n^3 for an eigh of an n x n Gram matrix and r c min(r, c) for a QR of an r x c block; *_waste is the share
    of the padded total that falls on padding. eigh_le16 counts the batched eigh calls whose matrices fit
    cuSOLVER's 16x16 Jacobi kernel (the 32x32 one costs about 6x more per call); eigh_n_* describe the real
    Gram sizes (median, 90th percentile, largest)."""
    eigh_real = eigh_padded = qr_real = qr_padded = 0
    sizes, le16 = [], 0
    for op in circuit.ops:
        sentinel = op.n_rows * op.n_cols
        for cls in op.classes:
            real = cls.gather != sentinel  # (spins, S, r, c): the sectors' own entries
            rows, cols = real.any(axis=-1).sum(axis=-1), real.any(axis=-2).sum(axis=-1)
            spins, S, r, c = cls.gather.shape
            if cls.pad is not None:
                n = cls.pad.shape[-1]
                own = rows if cls.kind == "eigh_rows" else cols
                eigh_padded += spins * S * n ** 3
                eigh_real += int(np.sum(own.astype(np.int64) ** 3))
                sizes += own[own > 0].tolist()
                le16 += n <= 16
            elif cls.kind == "qr":
                qr_padded += spins * S * r * c * min(r, c)
                qr_real += int(np.sum(rows * cols * np.minimum(rows, cols)))
    waste = lambda real, padded: round(1.0 - real / padded, 3) if padded else 0.0
    sizes = np.asarray(sizes if sizes else [0])
    return dict(eigh_waste=waste(eigh_real, eigh_padded), qr_waste=waste(qr_real, qr_padded), eigh_le16=int(le16),
                eigh_n_median=int(np.median(sizes)), eigh_n_p90=int(np.percentile(sizes, 90)),
                eigh_n_max=int(sizes.max()))


def circuit_stats(circuit: Circuit):
    classes = [cls for op in circuit.ops for cls in op.classes]
    eigh = [cls.pad.shape[-1] for cls in classes if cls.pad is not None]
    qr = [max(cls.gather.shape[-2:]) for cls in classes if cls.kind == "qr"]
    return dict(spins=int(circuit.occupation.shape[0]), ops=len(circuit.ops), gates=len(circuit.gate_sites),
                moves=sum(op.kind == "move" for op in circuit.ops),
                closed_form_batches=sum(cls.kind in ("row1", "col1") for cls in classes),
                qr_calls=len(qr), eigh_calls=len(eigh), max_qr=max(qr, default=0), max_eigh=max(eigh, default=0),
                eigh_over_32=sum(n > 32 for n in eigh), max_bond=max(circuit.pads), **padding_stats(circuit))


# ============================================================================
# Device: batched factorisation and conversion
# ============================================================================

ONE_HOT = np.array([[[1.0], [0.0]], [[0.0], [1.0]]])[:, None]  # [occupation] -> (1, 2, 1)

# Production defaults since 2026-11-13 (YC3x40 U8, trial bond 256, walker bond 16, measurement bond 64, 400 walkers:
# 298 -> 113 s per block with all four on, energies equal to 10 digits; jobs 7454790 -> 7462988): TROT_GATHER_FILL,
# TROT_FACTOR_KERNEL, TROT_SECTOR_KERNEL (1 by default; 0 for the earlier path) and TROT_FAMILY_CLOSE (right by
# default; move for the earlier one). The kernels need a GPU and the libraries of cublas_ext/build.sh, and fall back
# to the XLA path without them (CPU runs and tests take that path). Since the evening of 2026-11-13 both kernels run
# their variant 2 by default (sector_kernel.VARIANT, factor_kernel.VARIANT; TROT_*_KERNEL_VARIANT=1 for the earlier
# ones): 113 -> 83 s per block, energies equal to 10 digits (jobs 7465334-6); since 2026-11-16 TROT_FIELD_FUSED too
# (83 -> 78.6 s, job 7466311).

# The zero sentinels of the gathers (a transition's padding in _gather_flat, a label's missing transitions in _reduce,
# a sector's padding in factor_sectors) point one past the array. TROT_GATHER_FILL=0: a zero is appended to the array
# first, a copy of the whole array before every such gather (_reduce's copied every site's transitions: part of the
# 33 s _reduce took of a YC3x40 block, job 7454790); 1 (default): the gather fills out-of-range indices with zero
# itself, no copy. The same values either way.
GATHER_FILL = os.environ.get("TROT_GATHER_FILL", "1").strip().lower() not in ("", "0", "false", "no")

# TROT_FACTOR_KERNEL=1 (default): every factorisation of the conversion (factor_sectors) as one CUDA kernel on the
# sectors' exact sizes (trot.gmps.factor_kernel, cublas_ext/factor_op.cu) instead of XLA's gathers and cuSOLVER's
# batched syevd / geqrf per padded class. GPU only, with the library built; other ops keep the XLA path.
FACTOR_KERNEL = os.environ.get("TROT_FACTOR_KERNEL", "1").strip().lower() not in ("", "0", "false", "no")


def _gather_flat(x, index, n_axes):
    """Gather from the last n_axes of x, flattened, with a zero for the sentinel index (one past the end)."""
    lead = x.shape[:x.ndim - n_axes]
    flat = x.reshape(lead + (-1,))
    if GATHER_FILL:
        return jnp.take(flat, jnp.asarray(index), axis=-1, mode="fill", fill_value=0)
    flat = jnp.concatenate((flat, jnp.zeros(lead + (1,), x.dtype)), axis=-1)
    return jnp.take(flat, jnp.asarray(index), axis=-1, mode="clip")


def _take_per_channel(flat, index, fill=False):
    """flat (spins, n), index (spins, ...): each channel gathers with its own indices; fill: indices past the end
    give zero (flat without the appended zero sentinel)."""
    shape = index.shape
    index = jnp.asarray(index.reshape(shape[0], -1))
    if fill:
        taken = jnp.take_along_axis(flat, index, axis=-1, mode="fill", fill_value=0)
    else:
        taken = jnp.take_along_axis(flat, index, axis=-1, mode="clip")
    return taken.reshape(shape)


# The eigh of factor_sectors' truncating classes: "default" (jnp.linalg.eigh; on the GPU cuSOLVER syevd, one call per
# class of every circuit op: 19% of a YC3x40 block in job 7452599, 2.7e6 calls of ~23 us on matrices of at most 10 x 10)
# or "jacobi" (lax.linalg.eigh with the Jacobi implementation: cuSOLVER's batched syevj, for small matrices; GPU only,
# the CPU keeps the default). TROT_SECTOR_EIGH.
SECTOR_EIGH = os.environ.get("TROT_SECTOR_EIGH", "default").strip().lower()


def _sector_eigh(A):
    """(eigenvalues ascending, eigenvectors) of a batch of Hermitian matrices, by SECTOR_EIGH."""
    if SECTOR_EIGH == "jacobi" and jax.default_backend() == "gpu":
        V, w = lax.linalg.eigh(A, implementation=lax.linalg.EighImplementation.JACOBI)
        return w, V
    if SECTOR_EIGH not in ("default", "jacobi"):
        raise ValueError(f"TROT_SECTOR_EIGH must be 'default' or 'jacobi', not {SECTOR_EIGH!r}")
    return jnp.linalg.eigh(A)


def factor_sectors(M, op: FactorOp):
    """Q and R of M (spins, n_rows, n_cols) for every channel and charge sector,
    each sector by the same method as trot.gmps.utils._factor_block, one batched
    call per sector kind. TROT_FACTOR_KERNEL=1: the whole op in one CUDA kernel on the sectors' exact sizes
    (trot.gmps.factor_kernel), the same factors up to the phases of the new bond's columns."""
    if FACTOR_KERNEL and factor_kernel.available():
        out = factor_kernel.factor_op(M, op)
        if out is not None:
            return out
    spins = M.shape[0]
    zero = jnp.zeros((spins, 1), M.dtype)
    if GATHER_FILL:  # the sentinel index (one past M's entries) gathers a zero without appending one
        flat = M.reshape(spins, -1)
    else:
        flat = jnp.concatenate((M.reshape(spins, -1), zero), axis=-1)
    parts = []  # per class: Q (spins, S, r, k), R (spins, S, k, c)
    for cls in op.classes:
        B = _take_per_channel(flat, cls.gather, fill=GATHER_FILL)  # (spins, S, r, c)
        if cls.kind == "row1":  # _vector_qr, one row
            Q, R = jnp.ones(B.shape[:-2] + (1, 1), B.dtype), B
        elif cls.kind == "col1":  # _vector_qr, one column
            norm = jnp.sqrt(jnp.sum(_abs2(B), axis=(-2, -1), keepdims=True))
            first = jnp.zeros(B.shape[-2:], B.dtype).at[0, 0].set(1.0)
            Q = jnp.where(norm > 0, B / jnp.where(norm > 0, norm, 1.0), first)
            R = norm.astype(B.dtype)
        elif cls.kind == "qr":  # untruncated: reduced QR
            q, r = jnp.linalg.qr(B, mode="reduced")
            Q, R = q[..., :cls.k], r[..., :cls.k, :]
        else:  # truncated: eigh of the smaller Gram matrix (B B^dagger or B^dagger B)
            rows_side = cls.kind == "eigh_rows"
            Bt = jnp.conj(jnp.swapaxes(B, -1, -2))
            G = B @ Bt if rows_side else Bt @ B
            shift = jnp.real(jnp.trace(G, axis1=-2, axis2=-1))[..., None, None] + 1.0e-300
            w, V = _sector_eigh(G - cls.pad * shift)
            Vk = V[..., ::-1][..., :cls.k]
            values = w[..., ::-1][..., :cls.k]
            Vh = jnp.conj(jnp.swapaxes(Vk, -1, -2))
            if rows_side:
                Q, R = Vk, Vh @ B
            else:
                sk = jnp.sqrt(jnp.maximum(values, 0.0))
                Q = (B @ Vk) / jnp.where(sk > 0, sk, 1.0)[..., None, :]
                R = sk[..., :, None] * Vh
        parts.append((Q, R))
    Qs = [Q.reshape(spins, -1) for Q, _ in parts]
    Rs = [R.reshape(spins, -1) for _, R in parts]
    if GATHER_FILL:
        return (_take_per_channel(jnp.concatenate(Qs, axis=-1), op.q_index, fill=True),
                _take_per_channel(jnp.concatenate(Rs, axis=-1), op.r_index, fill=True))
    return (_take_per_channel(jnp.concatenate(Qs + [zero], axis=-1), op.q_index),
            _take_per_channel(jnp.concatenate(Rs + [zero], axis=-1), op.r_index))


def gate_pair_batched(A, B, theta):
    """gate_pair with leading batch axes (spin) on the tensors and the gate: an angle (real gate) or a (c, s) pair
    (complex gate), each of shape (spins,)."""
    c, s = gate_cs(theta)
    c, s = c[..., None, None], s[..., None, None]
    t00 = A[..., :, 0, :] @ B[..., :, 0, :]
    t01 = A[..., :, 0, :] @ B[..., :, 1, :]
    t10 = A[..., :, 1, :] @ B[..., :, 0, :]
    t11 = A[..., :, 1, :] @ B[..., :, 1, :]
    return jnp.stack((jnp.stack((t00, c * t01 + jnp.conj(s) * t10), axis=-2),
                      jnp.stack((-s * t01 + jnp.conj(c) * t10, t11), axis=-2)), axis=-3)


def run_circuit(circuit: Circuit, thetas, dtype=None):
    """Apply the compiled conversion to a group of channels; `thetas` are the gates in application order, angles
    of shape (spins,) or, for complex walkers, (c, s) pairs (utils.givens). dtype: the walkers' dtype (a complex one
    starts the product state complex, so every site keeps one dtype). Returns each channel's tensors cut back to
    its own bond dimensions."""
    spins = circuit.occupation.shape[0]
    L = circuit.occupation.shape[1]
    tensors = [jnp.asarray(np.stack([ONE_HOT[int(o)] for o in circuit.occupation[:, i]])) for i in range(L)]
    if dtype is not None and jnp.issubdtype(dtype, jnp.complexfloating):
        tensors = [A.astype(dtype) for A in tensors]
    for op in circuit.ops:
        site = op.site
        if op.kind == "gate":
            pair = gate_pair_batched(tensors[site], tensors[site + 1], thetas[op.gate])
            Dl, Dr = pair.shape[1], pair.shape[-1]
            M = pair.reshape(spins, 2 * Dl, 2 * Dr)
        else:
            _, Dl, _, Dr = tensors[site].shape
            if op.step > 0:
                M = tensors[site].reshape(spins, 2 * Dl, Dr)
            else:
                M = jnp.swapaxes(tensors[site].reshape(spins, Dl, 2 * Dr), -1, -2)
        assert M.shape[1:] == (op.n_rows, op.n_cols), (M.shape, op.n_rows, op.n_cols)
        Q, R = factor_sectors(M, op)
        if op.kind == "gate":
            tensors[site] = Q.reshape(spins, Dl, 2, op.K)
            tensors[site + 1] = R.reshape(spins, op.K, 2, Dr)
        elif op.step > 0:
            tensors[site] = Q.reshape(spins, Dl, 2, op.K)
            tensors[site + 1] = jnp.einsum("skd,sdpe->skpe", R, tensors[site + 1])
        else:
            tensors[site] = jnp.swapaxes(Q, -1, -2).reshape(spins, op.K, 2, Dr)
            tensors[site - 1] = jnp.einsum("sapd,skd->sapk", tensors[site - 1], R)
    out = []
    for sigma in range(spins):
        dims = [len(q) for q in circuit.charges[sigma]]
        out.append([A[sigma, :dims[i], :, :dims[i + 1]] for i, A in enumerate(tensors)])
    return out


def device_channel_angles(C, plans):
    """channel_angles for a group of channels C (spins, L, N) that share block
    sizes: the same null-space / eigh choice per channel as channel_angles, the
    channel's own occupied/empty choice and reference sign. TROT_ANGLES_KERNEL=1 (factor_kernel.ANGLES, opt-in
    since 2026-11-20): all windows in one CUDA kernel (factor_kernel.givens_angles) where it takes the plans."""
    if factor_kernel.ANGLES and factor_kernel.available():
        fused = factor_kernel.givens_angles(C, plans)
        if fused is not None:
            return fused
    rows = [C[:, i, :] for i in range(C.shape[-2])]
    angles = []
    for k, B in enumerate(plans[0].block_sizes):
        B = int(B)
        if B == 1:
            continue
        block = jnp.stack(rows[k:k + B], axis=-2)  # (spins, B, N)
        occupied = np.array([bool(p.occupation[k]) for p in plans])
        null_step = np.array([bool(p.exact_for_all_walkers and not p.occupation[k]) for p in plans])
        if null_step.any():
            # exact plans: the block is rank-deficient, and any vector of null(block^dagger) is the required empty mode
            v_null = null_mode(block)
        if not null_step.all():
            _, vectors = jnp.linalg.eigh(block @ jnp.conj(jnp.swapaxes(block, -1, -2)))
            v_eigh = jnp.where(occupied[:, None], vectors[..., -1], vectors[..., 0])
        if null_step.all():
            v = v_null
        elif not null_step.any():
            v = v_eigh
        else:
            v = jnp.where(null_step[:, None], v_null, v_eigh)
        reference = np.stack([np.asarray(p.references[k]) for p in plans])
        v = align_mode(v, reference)
        v = [v[:, j] for j in range(B)]
        for j in range(B - 1, 0, -1):
            gate, c, s = givens(v[j - 1], v[j])
            v[j - 1] = c * v[j - 1] + s * v[j]
            p = k + j - 1
            rows[p], rows[p + 1] = rotate_rows(rows[p], rows[p + 1], c[:, None], s[:, None])
            angles.append(gate)
    return angles, rows


class Converter(NamedTuple):
    convert: Callable  # (qa, qb) orthonormal (L, N) -> alpha tensors, beta tensors, (gauge_a, gauge_b)
    charges: tuple  # (alpha bond labels, beta bond labels)
    circuits: tuple  # one Circuit per channel group
    spin_batched: bool


def _can_group(plan_a, plan_b):
    """Both channels in one batch: same particle number and gate sequence. Kept
    counts and bond labels may differ (e.g. alpha and beta breaking a tie between
    degenerate Schmidt values differently); each keeps its own."""
    return (int(plan_a.occupation.sum()) == int(plan_b.occupation.sum())
            and np.array_equal(plan_a.block_sizes, plan_b.block_sizes)
            and plan_a.exact_for_all_walkers == plan_b.exact_for_all_walkers)


def make_converter(plan_a, plan_b, bond_a=None, bond_b=None, spin_batch=True, buckets=None) -> Converter:
    """The walker conversion of two spin channels: one compiled circuit per channel group (both channels in one
    batch when spin_batch and their gate sequences match). buckets: size bounds for the sector classes of every
    factorisation (compile_circuit)."""
    plans, bonds = (plan_a, plan_b), (bond_a, bond_b)
    if spin_batch and _can_group(plan_a, plan_b):
        groups = [((0, 1), compile_circuit(plans, bonds, buckets))]
    else:
        groups = [((0,), compile_circuit((plan_a,), (bond_a,), buckets)),
                  ((1,), compile_circuit((plan_b,), (bond_b,), buckets))]
    labels = [None, None]
    for channels, circuit in groups:
        for j, s in enumerate(channels):
            labels[s] = circuit.charges[j]
            if bonds[s] is not None and not all(np.array_equal(x, y) for x, y in zip(labels[s], bonds[s].charges)):
                raise AssertionError("compiled circuit labels differ from plan_bonds' dry run")
    occupied = [np.flatnonzero(p.occupation) for p in plans]

    def convert(qa, qb):
        C, tensors, gauges = (qa, qb), [None, None], [None, None]
        for channels, circuit in groups:
            group_plans = [plans[s] for s in channels]
            group = jnp.stack([C[s] for s in channels])
            angles, rows = device_channel_angles(group, group_plans)
            out = run_circuit(circuit, angles[::-1], dtype=group.dtype)
            rotated = jnp.stack(rows, axis=-2)  # (spins, L, N)
            for j, s in enumerate(channels):
                tensors[s] = out[j]
                gauges[s] = jnp.linalg.det(rotated[j][occupied[s]])
        return tensors[0], tensors[1], (gauges[0], gauges[1])

    return Converter(convert, tuple(labels), tuple(c for _, c in groups), len(groups) == 1)


def _cholesky_qr(C):
    """C = Q R from C^dagger C = L L^dagger (R = L^dagger, real positive diagonal): Q^dagger = L^-1 C^dagger. Returns
    Q and det R, a real array (the product of L's diagonal) also for complex C."""
    Ch = jnp.conj(jnp.swapaxes(C, -1, -2))
    chol = jnp.linalg.cholesky(Ch @ C)  # C^T C = L L^T, R = L^T when real
    Q = jnp.conj(jnp.swapaxes(jax.scipy.linalg.solve_triangular(chol, Ch, lower=True), -1, -2))
    return Q, jnp.real(jnp.prod(jnp.diagonal(chol, axis1=-2, axis2=-1), axis=-1))


def cholesky_qr2(C):
    """C = Q R with diag(R) > 0 and det(R), as trot.walkers._qr, from GEMMs, a
    Cholesky and a triangular solve (all batched on GPUs). The second pass makes Q
    orthonormal to machine precision for condition numbers up to ~1e7."""
    Q1, d1 = _cholesky_qr(C)
    Q2, d2 = _cholesky_qr(Q1)
    return Q2, d1 * d2


def make_batch_qr(mode):
    """Orthonormalise a batch of (L, N) walkers: (Q, det R). CholeskyQR2 falls
    back to Householder QR for the whole batch if any walker is too ill-conditioned."""
    native = jax.vmap(qr_with_det)
    if mode == "native":
        return native
    if mode != "cholesky":
        raise ValueError("walker_qr must be 'cholesky' or 'native'")

    def batch_qr(C):
        Q, d = jax.vmap(cholesky_qr2)(C)
        ok = jnp.all(jnp.isfinite(Q)) & jnp.all(jnp.isfinite(d)) & jnp.all(d > 0)

        def fallback():  # trot's _qr: det R with C's dtype (its diagonal is real), as real as the Cholesky one
            Qn, dn = native(C)
            return Qn, jnp.real(dn).astype(d.dtype)
        return lax.cond(ok, lambda: (Q, d), fallback)
    return batch_qr


# ============================================================================
# Factorized charge-blocked walker-trial contraction
# ============================================================================

PHYSICAL = ((0, 0), (1, 0), (0, 1), (1, 1))  # p = n_alpha + 2 n_beta
_LEGS = ("aA", "bB", "kK")  # alpha, beta, trial: (lower, upper) block indices


class SitePlan(NamedTuple):
    src: np.ndarray  # (T,) incoming shared-label index of each transition
    dst: np.ndarray  # (T,) outgoing shared-label index
    physical: np.ndarray  # (T,) p = n_alpha + 2 n_beta
    sign: np.ndarray  # (T, 1, 1, 1) alpha/beta reordering sign (-1)^(n_alpha * N_beta)
    onehot: np.ndarray  # (T, 4) physical index one-hot, for the marginal
    gather_a: np.ndarray  # (T, Pa, Pa') flat indices into the alpha tensor (+ zero sentinel)
    gather_b: np.ndarray  # (T, Pb, Pb') flat indices into the beta tensor
    into: np.ndarray  # (n_out, deg) transitions feeding each outgoing label (sentinel T)
    outof: np.ndarray  # (n_in, deg) transitions leaving each incoming label (sentinel T)
    left_order: tuple  # leg order for left environments, cheapest first
    right_order: tuple
    left_fma: int
    right_fma: int
    peak: int  # largest per-transition intermediate, in entries, over both directions
    fixed_rows: np.ndarray  # (T, Pt) rows of the fixed MPS's block of each transition (fill: its left bond dimension)
    fixed_cols: np.ndarray  # (T, Pt') columns (fill: its right bond dimension)
    fixed_keys: tuple  # (left label, p, right label) of each transition, for block-form fixed MPS
    fixed_shapes: tuple  # (rows, columns) of each transition's unpadded block
    walker_shapes: np.ndarray  # (T, 4) unpadded (alpha rows, alpha columns, beta rows, beta columns) of each transition


class ContractionPlan(NamedTuple):
    sites: tuple
    shared: tuple  # shared (N_alpha, N_beta) labels per bond
    pads: tuple  # (Pa, Pb, Pt) per bond
    blocks: tuple | None  # (T, Pt, Pt') blocks of the fixed MPS (trial or H|trial>); None in a bare layout
    stats: dict
    shift: tuple = (0, 0)  # walker label c meets the fixed MPS's label key(c + shift) (_fixed_key)


def _index_1d(labels):
    grouped = {}
    for i, q in enumerate(np.asarray(labels).tolist()):
        grouped.setdefault(int(q), []).append(i)
    return {q: np.asarray(v, int) for q, v in grouped.items()}


def _leg_order(T, start, end, prefer=(0, 1, 2), tolerance=1.25):
    """Cheapest order to contract the alpha, beta and trial legs of a (T, a, b, k)
    environment block from sizes `start` to `end`; returns (order, FMAs, peak).

    `prefer` (an order, or None) is kept when it costs at most `tolerance` times the cheapest: contracting the
    legs in the order a, b, k takes the leg that comes first in the block every time, which _legs does as pure
    batched GEMMs, while any other order costs it a transpose of the whole block (36% of the right environments'
    time and 24% of the field sweep's in the doped 6x6 profile, one pass over every site's block per leg)."""
    found = {}
    for order in itertools.permutations(range(3)):
        size, cost, peak = list(start), 0, T * int(np.prod(start))
        for leg in order:
            cost += T * int(np.prod(size)) * end[leg]
            size[leg] = end[leg]
            peak = max(peak, T * int(np.prod(size)))
        found[order] = (order, cost, peak)
    best = min(found.values(), key=lambda entry: entry[1])
    if prefer is not None and found[tuple(prefer)][1] <= tolerance * best[1]:
        return found[tuple(prefer)]
    return best


def _table(keys, n):
    deg = max(np.bincount(keys, minlength=n).max(), 1)
    table = np.full((n, deg), len(keys), np.int32)
    fill = np.zeros(n, int)
    for t, key in enumerate(keys):
        table[key, fill[key]] = t
        fill[key] += 1
    return table


N_PHYSICAL = np.array([0, 1, 1, 2])  # n_alpha + n_beta of p = n_alpha + 2 n_beta


def _fixed_key(width, shift=(0, 0)):
    """The fixed MPS's label that a walker label pair c = (N_alpha, N_beta) contracts
    with: c itself for (N_up, N_dn) labels, (N_alpha + N_beta,) for N labels. With a shift the walker label
    is moved first, to c + shift: the label of the walker once operators acting on it have removed (or added)
    electrons left of the bond (trot.meas.mps_pairing)."""
    s0, s1 = int(shift[0]), int(shift[1])
    if width == 2:
        if s0 == 0 and s1 == 0:
            return lambda c: c
        return lambda c: (c[0] + s0, c[1] + s1)
    if width == 1:
        return lambda c: (c[0] + c[1] + s0 + s1,)
    raise ValueError(f"fixed MPS labels must be (N_up, N_dn) pairs or particle numbers, got width {width}")


# (walker physical p, fixed physical p', coefficient, Jordan-Wigner sign): the plain transitions, p' = p
IDENTITY_MOVES = tuple((p, p, 1.0, False) for p in range(4))


def _layout_index(qa, qb, fixed_charges):
    """Label -> indices of the walker channels and of the fixed MPS, per bond."""
    fixed_charges = [label_array(q) for q in fixed_charges]
    return ([_index_1d(q) for q in qa], [_index_1d(q) for q in qb], [_charge_index(q) for q in fixed_charges],
            fixed_charges)


def _site_plan(site, qa, qb, index, shared_in, shared_out, pads_in, pads_out, key_in, key_out, moves,
               allow_empty=False):
    """The transitions of one site between the shared labels of bond `site` (key_in) and bond `site` + 1
    (key_out). moves: (p_walker, p_fixed, coefficient, jw) tuples. The walker side (src, dst, gather_a/b) follows
    p_walker; the fixed side (physical, fixed rows/cols/keys) follows p_fixed; the sign carries the coefficient,
    the walker's interleave sign (-1)^(n_alpha N_beta) and, if jw, the Jordan-Wigner sign (-1)^(N_alpha + N_beta)
    of the walker label left of the site (a fermion operator acting on the walker there). Plain transitions:
    IDENTITY_MOVES. Returns None for no transition if allow_empty."""
    ia, ib, it, fixed_charges = index
    (Pa, Pb, Pt), (Pa2, Pb2, Pt2) = pads_in, pads_out
    out_index = {c: j for j, c in enumerate(shared_out)}
    Dla, Dra = len(qa[site]), len(qa[site + 1])
    Dlb, Drb = len(qb[site]), len(qb[site + 1])
    Dlt, Drt = len(fixed_charges[site]), len(fixed_charges[site + 1])
    src, dst, physical, sign, ga, gb, rows, cols, keys, shapes, walker = [], [], [], [], [], [], [], [], [], [], []
    for s, c in enumerate(shared_in):
        for p_walker, p_fixed, coefficient, jw in moves:
            na, nb = PHYSICAL[p_walker]
            c2 = (c[0] + na, c[1] + nb)
            if c2 not in out_index:
                continue
            ra, ca_ = ia[site][c[0]], ia[site + 1][c2[0]]
            rb, cb_ = ib[site][c[1]], ib[site + 1][c2[1]]
            rt, ct = it[site][key_in(c)], it[site + 1][key_out(c2)]
            a = np.full((Pa, Pa2), Dla * 2 * Dra, np.int32)
            a[:len(ra), :len(ca_)] = ra[:, None] * 2 * Dra + na * Dra + ca_[None, :]
            b = np.full((Pb, Pb2), Dlb * 2 * Drb, np.int32)
            b[:len(rb), :len(cb_)] = rb[:, None] * 2 * Drb + nb * Drb + cb_[None, :]
            r = np.full(Pt, Dlt, np.int32)
            r[:len(rt)] = rt
            k = np.full(Pt2, Drt, np.int32)
            k[:len(ct)] = ct
            src.append(s)
            dst.append(out_index[c2])
            physical.append(p_fixed)
            sign.append(coefficient * (-1.0) ** (na * c[1]) * ((-1.0) ** (c[0] + c[1]) if jw else 1.0))
            ga.append(a)
            gb.append(b)
            rows.append(r)
            cols.append(k)
            keys.append((key_in(c), p_fixed, key_out(c2)))
            shapes.append((len(rt), len(ct)))
            walker.append((len(ra), len(ca_), len(rb), len(cb_)))
    T = len(src)
    if T == 0:
        if allow_empty:
            return None
        raise AssertionError(f"no allowed transition at site {site}: the walker and trial share no path")
    src, dst, physical = np.asarray(src), np.asarray(dst), np.asarray(physical)
    left_order, left_fma, left_peak = _leg_order(T, (Pa, Pb, Pt), (Pa2, Pb2, Pt2))
    right_order, right_fma, right_peak = _leg_order(T, (Pa2, Pb2, Pt2), (Pa, Pb, Pt))
    return SitePlan(
        src=src, dst=dst, physical=physical,
        sign=np.asarray(sign).reshape(T, 1, 1, 1), onehot=np.eye(4)[physical],
        gather_a=np.stack(ga), gather_b=np.stack(gb),
        into=_table(dst, len(shared_out)), outof=_table(src, len(shared_in)),
        left_order=left_order, right_order=right_order, left_fma=left_fma, right_fma=right_fma,
        peak=max(left_peak, right_peak), fixed_rows=np.stack(rows), fixed_cols=np.stack(cols),
        fixed_keys=tuple(keys), fixed_shapes=tuple(shapes), walker_shapes=np.asarray(walker, int).reshape(T, 4))


def make_factorized_layout(qa, qb, fixed_charges, shift=(0, 0), allow_empty=False) -> ContractionPlan:
    """Layout of <fixed MPS|walker> with the walker kept as its two spin channels.

    Environments at bond i are (n_shared, Pa, Pb, Pt): one padded (alpha, beta,
    fixed) block per shared (N_alpha, N_beta) label. A transition moves label
    (a, b) to (a + n_alpha, b + n_beta) through physical p; its alpha, beta and
    fixed blocks are gathered separately, so the d=4 walker is never formed.

    fixed_charges are (N_up, N_dn) labels, or particle-number labels N (width 1:
    a spin-rotated trial used as it is, see number_labels). With N labels the walker
    label (a, b) meets the fixed MPS's whole N = a + b sector: the walker's channels
    and the interleave sign (-1)^(n_alpha N_beta) keep their own labels, so nothing
    else changes. The layout depends on the labels only; fixed_blocks gathers the
    blocks of any fixed MPS with these labels (blocks is None here).

    shift: the walker label c meets the fixed label key(c + shift) (_fixed_key), for walkers on which operators
    have removed electrons left of every bond (default: none). The walker side is unchanged. A shifted layout can
    have no shared label at the first or last bonds: with allow_empty their site plans are None.
    """
    n = len(qa) - 1
    index = _layout_index(qa, qb, fixed_charges)
    ia, ib, it, fixed_charges = index
    key = _fixed_key(fixed_charges[0].shape[1], shift)
    shared = [sorted(c for c in itertools.product(ia[i], ib[i]) if key(c) in it[i]) for i in range(n + 1)]
    pads = [(max((len(ia[i][c[0]]) for c in shared[i]), default=1),
             max((len(ib[i][c[1]]) for c in shared[i]), default=1),
             max((len(it[i][key(c)]) for c in shared[i]), default=1)) for i in range(n + 1)]

    exact = sum(len(ia[i][c[0]]) * len(ib[i][c[1]]) * len(it[i][key(c)]) for i in range(n + 1) for c in shared[i])
    padded = sum(len(shared[i]) * int(np.prod(pads[i])) for i in range(n + 1))
    sites = [_site_plan(site, qa, qb, index, shared[site], shared[site + 1], pads[site], pads[site + 1], key, key,
                        IDENTITY_MOVES, allow_empty) for site in range(n)]
    stats = dict(exact_entries=exact, padded_entries=padded, transitions=sum(len(s.src) for s in sites if s),
                 env_entries=padded, contraction_fma=sum(s.left_fma for s in sites if s),
                 max_pads=tuple(int(max(p[j] for p in pads)) for j in range(3)))
    return ContractionPlan(tuple(sites), tuple(shared), tuple(pads), None, stats, (int(shift[0]), int(shift[1])))


def insertion_site_plan(qa, qb, fixed_charges, layout_in: ContractionPlan, layout_out: ContractionPlan, site,
                        moves):
    """The transitions of `site` from layout_in's bond `site` to layout_out's bond `site` + 1 for an operator
    acting on the walker there: moves (p_walker, p_fixed, coefficient, jw) as in _site_plan, layout_out.shift =
    layout_in.shift + charge(p_fixed) - charge(p_walker). Both layouts must pair the walker with the same fixed
    labels (fixed_charges). None if no transition is allowed. For contractions only, not for field_sweep or
    szsz_contract, which read the site plan's physical index as the walker's."""
    index = _layout_index(qa, qb, fixed_charges)
    width = index[3][0].shape[1]
    return _site_plan(site, qa, qb, index, layout_in.shared[site], layout_out.shared[site + 1],
                      layout_in.pads[site], layout_out.pads[site + 1], _fixed_key(width, layout_in.shift),
                      _fixed_key(width, layout_out.shift), moves, allow_empty=True)


def fixed_blocks(fixed, plan: ContractionPlan, xp=jnp, device=False) -> tuple:
    """The zero-padded (T, Pt, Pt') blocks of a fixed MPS (the trial, or H|trial>) for a factorized layout.

    Dense site tensors are gathered; with xp=jnp this also works on traced tensors (trial data inside jit),
    with xp=np it stays on the host. Sites in block form ({(left label, p, right label): block}, trot.gmps.trials
    for 6x6 and larger lattices) are assembled on the host.

    device=True (with xp=np): every site is copied to the device as soon as it is assembled, so the host holds one
    padded site at a time instead of all of them (the padded H|trial> blocks of the doped 6x6 at chi_T 512 are
    38 GB, which with the rotated block form ran a 64 GB host out of memory) and the copy of one site overlaps the
    assembly of the next.
    """
    return site_fixed_blocks(fixed, plan.sites, xp=xp, device=device)


def site_fixed_blocks(fixed, sites, xp=jnp, device=False) -> tuple:
    """fixed_blocks for a sequence of site plans (SitePlan, or None for a site without transitions, which gets None):
    the layouts' sites, or the insertion plans of the two-point kernels. A site given as a tuple of SizeClass (a
    size-bucketed two-point family, bucket_two_point_kernel) gets a tuple of its classes' blocks."""
    out = []
    for A, sp in zip(fixed, sites):
        if sp is None:
            out.append(None)
        elif isinstance(sp, SitePlan):
            out.append(_spec_fixed_block(A, sp, xp, device))
        else:
            out.append(tuple(_spec_fixed_block(A, c, xp, device) for c in sp))
    return tuple(out)


def _spec_fixed_block(A, sp, xp, device):
    """The zero-padded (T, rows, cols) fixed blocks of one site plan or size class (both carry fixed_rows / cols /
    keys / shapes and physical) from the site tensor A, dense or in block form."""
    if isinstance(A, dict):
        B = np.zeros((len(sp.src), sp.fixed_rows.shape[1], sp.fixed_cols.shape[1]), _block_dtype(A))
        for t, (key, (n_rows, n_cols)) in enumerate(zip(sp.fixed_keys, sp.fixed_shapes)):
            block = A.get(key)
            if block is not None:
                B[t, :n_rows, :n_cols] = block
        return jnp.asarray(B) if device or xp is not np else B
    if xp is np:
        padded = np.pad(np.asarray(A), ((0, 1), (0, 0), (0, 1)))
        site = padded[sp.fixed_rows[:, :, None], sp.physical[:, None, None], sp.fixed_cols[:, None, :]]
        return jnp.asarray(site) if device else site
    return jnp.asarray(A).at[sp.fixed_rows[:, :, None], sp.physical[:, None, None],
                             sp.fixed_cols[:, None, :]].get(mode="fill", fill_value=0.0)


def _block_dtype(blocks: dict):
    """float64, or complex128 when a block of a block-form site is complex."""
    return np.dtype(complex) if any(np.iscomplexobj(B) for B in blocks.values()) else np.dtype(float)


def make_factorized_plan(qa, qb, fixed_np, fixed_charges) -> ContractionPlan:
    """make_factorized_layout with the host blocks of fixed_np (dense or block-form sites)."""
    layout = make_factorized_layout(qa, qb, fixed_charges)
    return layout._replace(blocks=fixed_blocks(fixed_np, layout, xp=np))


# ---------------------------------------------------------------------------------------------
# Size-bucketed fixed blocks (the energy's H|trial>; the trial's with TROT_OVERLAP_BUCKET_RATIO)
# ---------------------------------------------------------------------------------------------
#
# fixed_blocks pads every transition of a site to the site's largest incoming and outgoing label groups. The groups
# of the (N_up, N_dn) labels are small, but a trial used as it is (rotated, particle-number labels N) has one group
# per N that merges several (N_up, N_dn) sectors, and their sizes differ by an order of magnitude along a bond: for
# the doped 6x6 at chi_T 512 the padded H|trial> blocks are 101 GiB (XLA: "the byte size of input/output
# arguments exceeds the base limit"), about 5x the blocks' own entries. Here each transition is padded to the
# largest of its own size class instead (geometric size bounds, one class per pair of row and column bounds), and its
# walker blocks to the class's largest: the same sums, regrouped, so memory and the FLOPs of the contraction drop by
# about the padding factor. The environments keep the bond's uniform shape: a class reads the corner of them its
# blocks span and its sums are padded back (_local, _gathered).


class SizeClass(NamedTuple):
    """The transitions of one site whose fixed blocks have similar sizes. The fields the contractions read have the
    names of SitePlan's: a site of a uniform plan is its own single class (_parts)."""
    idx: np.ndarray  # (T_c,) their indices among the site's transitions
    rows: int  # padded fixed block shape of the class: the largest incoming and outgoing group among its members
    cols: int
    src: np.ndarray  # (T_c,) incoming shared-label index
    dst: np.ndarray  # (T_c,) outgoing shared-label index
    physical: np.ndarray  # (T_c,) fixed MPS physical index
    sign: np.ndarray  # (T_c, 1, 1, 1)
    onehot: np.ndarray  # (T_c, 4)
    into: np.ndarray  # (n_out, deg) class positions of the transitions feeding each outgoing label (sentinel T_c)
    outof: np.ndarray  # (n_in, deg) class positions of the transitions leaving each incoming label (sentinel T_c)
    left_order: tuple  # leg orders of the class's contractions
    right_order: tuple
    gather_a: np.ndarray  # (T_c, pa, pa') the site's walker gathers, cut to the class's largest walker blocks
    gather_b: np.ndarray  # (T_c, pb, pb')
    fixed_rows: np.ndarray  # (T_c, rows) rows of the fixed MPS's block of each transition (fill: left bond dimension)
    fixed_cols: np.ndarray  # (T_c, cols)
    fixed_keys: tuple  # (left label, p, right label) of each transition, for block-form fixed MPS
    fixed_shapes: tuple  # (rows, columns) of each transition's unpadded block
    unique: np.ndarray | None = None  # (T_c,) index of each transition's fixed block among the class's distinct ones
    unique_first: np.ndarray | None = None  # (U_c,) the first transition (class position) of each distinct block


class BucketedPlan(NamedTuple):
    """A ContractionPlan whose fixed blocks are stored per size class (bucket_plan). dedup: the blocks are stored
    once per distinct (left label, p, right label) of a class (bucketed_blocks) and gathered per transition by
    left_contract, the only contraction that takes such a plan (the energy's numerator)."""
    layout: ContractionPlan  # the uniform layout: labels and the environments' shapes (pads)
    sites: tuple  # per site, a tuple of SizeClass
    stats: dict  # the layout's, with the fixed blocks' entries (exact, uniformly padded, bucketed, unique) and the FMAs
    dedup: bool = False


def _size_bounds(maximum, ratio, minimum):
    bounds, b = [], max(int(minimum), 1)
    while b < maximum:
        bounds.append(b)
        b = max(b + 1, int(np.ceil(b * ratio)))
    bounds.append(int(maximum))
    return bounds


def _distinct(keys):
    """(index of each key among the distinct keys in order of appearance, the position of each distinct key's first
    appearance)."""
    order, index, first = {}, [], []
    for position, key in enumerate(keys):
        if key not in order:
            order[key] = len(order)
            first.append(position)
        index.append(order[key])
    return np.asarray(index, np.int32), np.asarray(first, int)


def bucket_plan(layout: ContractionPlan, ratio=1.5, minimum=8, bounds=None, dedup=False, walker=False) -> BucketedPlan:
    """The size-bucketed form of a layout's fixed blocks. Block sizes are cut at the geometric bounds minimum,
    minimum * ratio, ... (or the given increasing `bounds`); a class is a pair (row bound, column bound) and is padded
    to its members' largest fixed blocks and largest walker blocks, so a fixed block wastes at most about ratio**2 of
    its entries. walker: the classes are also cut by the walker's block sizes (bucket_site, TROT_BUCKET_WALKER).

    dedup: store each distinct fixed block of a class once (BucketedPlan.dedup). With particle-number labels every walker
    label pair (N_alpha, N_beta) with the same N_alpha + N_beta meets the same fixed block, so the transitions repeat
    the same H|trial> blocks many times (doped 6x6, chi_T 512, walker bond 64: 59 GB of copies of a 5 GB H|trial>);
    stats["fixed_unique_entries"] counts what dedup stores."""
    sites, counts = [], np.zeros(6, np.int64)
    for sp in layout.sites:
        classes, site_counts = bucket_site(sp, ratio, minimum, bounds, walker)
        sites.append(classes)
        counts += site_counts
    exact, uniform, bucketed, unique_entries, fma, n_classes = (int(x) for x in counts)
    stats = dict(layout.stats, fixed_exact_entries=exact, fixed_uniform_entries=uniform,
                 fixed_bucketed_entries=bucketed, fixed_unique_entries=unique_entries,
                 contraction_fma_uniform=layout.stats["contraction_fma"], contraction_fma=fma, classes=n_classes)
    return BucketedPlan(layout, tuple(sites), stats, bool(dedup))


# TROT_BUCKET_WALKER=1: the size classes of the measurement's buckets (TROT_MEASURE_BUCKET_RATIO, two-point families
# included) are also cut by the walker's block sizes (the largest of alpha and beta, incoming and outgoing), not only by
# the fixed MPS's: at the measurement's walker bond (64) the walker's label groups are as large as the trial's (18 vs
# 33 on the YC3x40 at chi_T 256), so a class keyed on the trial alone still pads them to the site's largest. More
# classes, more (smaller) kernels. Off by default.
BUCKET_WALKER = os.environ.get("TROT_BUCKET_WALKER", "0").strip().lower() not in ("", "0", "false", "no")
# The smallest size bound of the walker plans' classes (overlap_plan_for, two_point_kernel_cached): blocks up to it
# share one class. TROT_BUCKET_MINIMUM, 8 (bucket_plan's default).
BUCKET_MINIMUM = int(os.environ.get("TROT_BUCKET_MINIMUM", 8))


def bucket_site(sp, ratio=1.5, minimum=8, bounds=None, walker=False):
    """The size classes of one site plan (a layout's SitePlan or a two-point insertion's): (tuple of SizeClass,
    counts) with counts the site's (exact, uniform, bucketed, unique) fixed-block entries, its FMAs and its number of
    classes (bucket_plan's stats). Classes are keyed by the fixed blocks' (rows, columns) bounds, and with walker also
    by the bounds of the walker's largest incoming and outgoing block (max of alpha and beta)."""
    T = len(sp.src)
    shapes = np.asarray(sp.fixed_shapes, dtype=int).reshape(T, 2)
    n_in, n_out = sp.outof.shape[0], sp.into.shape[0]
    largest = max(sp.fixed_rows.shape[1], sp.fixed_cols.shape[1])
    if walker:
        largest = max(largest, sp.gather_a.shape[1], sp.gather_a.shape[2], sp.gather_b.shape[1], sp.gather_b.shape[2])
    edges = list(bounds) if bounds is not None else _size_bounds(largest, ratio, minimum)
    keys_of = [np.searchsorted(edges, shapes[:, 0]), np.searchsorted(edges, shapes[:, 1])]
    if walker:
        ws = np.asarray(sp.walker_shapes, int).reshape(T, 4)  # (alpha rows, alpha columns, beta rows, beta columns)
        keys_of += [np.searchsorted(edges, np.maximum(ws[:, 0], ws[:, 2])),
                    np.searchsorted(edges, np.maximum(ws[:, 1], ws[:, 3]))]
    keys_of = np.stack(keys_of, axis=1)
    classes, bucketed, unique_entries, fma = [], 0, 0, 0
    for key in sorted(set(map(tuple, keys_of.tolist()))):
        members = np.flatnonzero(np.all(keys_of == np.asarray(key), axis=1))
        rows, cols = int(shapes[members, 0].max()), int(shapes[members, 1].max())
        pa, pa2, pb, pb2 = (int(m) for m in sp.walker_shapes[members].max(axis=0))
        left_order, cost, _ = _leg_order(len(members), (pa, pb, rows), (pa2, pb2, cols))
        right_order, _, _ = _leg_order(len(members), (pa2, pb2, cols), (pa, pb, rows))
        fixed_keys = tuple(sp.fixed_keys[t] for t in members)
        unique, first = _distinct(fixed_keys)
        classes.append(SizeClass(
            idx=members, rows=rows, cols=cols, src=sp.src[members], dst=sp.dst[members],
            physical=sp.physical[members], sign=sp.sign[members], onehot=sp.onehot[members],
            into=_table(sp.dst[members], n_out), outof=_table(sp.src[members], n_in),
            left_order=left_order, right_order=right_order,
            gather_a=sp.gather_a[members][:, :pa, :pa2], gather_b=sp.gather_b[members][:, :pb, :pb2],
            fixed_rows=sp.fixed_rows[members][:, :rows], fixed_cols=sp.fixed_cols[members][:, :cols],
            fixed_keys=fixed_keys, fixed_shapes=tuple(sp.fixed_shapes[t] for t in members),
            unique=unique, unique_first=first))
        bucketed += len(members) * rows * cols
        unique_entries += len(first) * rows * cols
        fma += cost
    counts = (int(np.sum(shapes[:, 0] * shapes[:, 1])), T * sp.fixed_rows.shape[1] * sp.fixed_cols.shape[1],
              bucketed, unique_entries, fma, len(classes))
    return tuple(classes), np.asarray(counts, np.int64)


def bucket_site_plans(sites, ratio=1.5, minimum=8, walker=False) -> tuple:
    """bucket_site for a sequence of site plans (None stays None): per site a tuple of SizeClass."""
    return tuple(None if sp is None else bucket_site(sp, ratio, minimum, walker=walker)[0] for sp in sites)


def bucketed_blocks(fixed, plan: BucketedPlan, xp=np, device=False) -> tuple:
    """The zero-padded blocks of a fixed MPS per site and class, as fixed_blocks: dense site tensors or block-form
    sites on the host (xp=np; device=True copies every class to the device as it is assembled, so the host holds one
    padded class at a time), or dense tensors gathered with xp=jnp (also traced, inside jit). For a dedup plan, one
    block per distinct (left label, p, right label) of each class (SizeClass.unique_first), in the order of
    SizeClass.unique."""
    out = []
    for A, classes in zip(fixed, plan.sites):
        site = []
        for c in classes:
            sel = c.unique_first if plan.dedup else np.arange(len(c.idx))
            if isinstance(A, dict):
                B = np.zeros((len(sel), c.rows, c.cols), _block_dtype(A))
                for j, t in enumerate(sel):
                    n_rows, n_cols = c.fixed_shapes[t]
                    block = A.get(c.fixed_keys[t])
                    if block is not None:
                        B[j, :n_rows, :n_cols] = block
                site.append(jnp.asarray(B) if device or xp is not np else B)
            elif xp is np:
                padded = np.pad(np.asarray(A), ((0, 1), (0, 0), (0, 1)))
                B = padded[c.fixed_rows[sel][:, :, None], c.physical[sel][:, None, None], c.fixed_cols[sel][:, None, :]]
                site.append(jnp.asarray(B) if device else B)
            else:
                site.append(jnp.asarray(A).at[c.fixed_rows[sel][:, :, None], c.physical[sel][:, None, None],
                                              c.fixed_cols[sel][:, None, :]].get(mode="fill", fill_value=0.0))
        out.append(tuple(site))
    return tuple(out)


class DensePlan(NamedTuple):
    """The overlap plan of a dense walker plan (MpsWalkerPlan.dense, trot.gmps.dense_engine): the walkers' bonds carry
    no frozen sectors, so only the trial has a layout. layout None: the trial enters as plain matrices
    (dense_trial_blocks); a dense_engine.SectorLayout: as blocks between its particle-number sectors
    (dense_engine.sector_trial_blocks)."""
    norb: int
    stats: dict = {}
    layout: object = None


def dense_trial_blocks(fixed, xp=jnp, device=False) -> tuple:
    """Per site the two matrices the dense contractions multiply, from the trial tensor A (Dl, 4, Dr): A as
    (Dl, 4 Dr) (rows t, columns (p, t'): the left environments) and its transpose as (Dr, 4 Dl) (rows t', columns
    (p, t): the right environments). xp and device as fixed_blocks."""
    out = []
    for A in fixed:
        A = xp.asarray(A)
        forward = A.reshape(A.shape[0], -1)
        backward = xp.transpose(A, (2, 1, 0)).reshape(A.shape[2], -1)
        out.append((jnp.asarray(forward), jnp.asarray(backward)) if device else (forward, backward))
    return tuple(out)


def plan_blocks(fixed, plan, xp=jnp, device=False) -> tuple:
    """The blocks of a fixed MPS for a plan: fixed_blocks for a uniform ContractionPlan, bucketed_blocks (per site
    and class) for a BucketedPlan, dense_trial_blocks for a DensePlan; xp and device as there."""
    if isinstance(plan, DensePlan):
        if plan.layout is not None:
            from trot.gmps import dense_engine  # imports this module

            return dense_engine.sector_trial_blocks(fixed, plan.layout, xp=xp, device=device)
        return dense_trial_blocks(fixed, xp=xp, device=device)
    if isinstance(plan, BucketedPlan):
        return bucketed_blocks(fixed, plan, xp=xp, device=device)
    return fixed_blocks(fixed, plan, xp=xp, device=device)


def energy_numerator(alpha, beta, htrial, energy_plan):
    """<H trial|walker channels>: the walker against H|trial> through an energy plan, uniform (ContractionPlan with
    fixed_blocks) or size-bucketed (BucketedPlan with bucketed_blocks)."""
    return left_contract(walker_blocks(alpha, beta, energy_plan), htrial, energy_plan)


ENERGY_BUCKET_RATIO = float(os.environ.get("TROT_ENERGY_BUCKET_RATIO", 1.5))  # size bounds of the energy's classes
# TROT_ENERGY_DEDUP=1: the energy plan stores each distinct H|trial> block once (bucket_plan(dedup=True)); off by default
# until it has replaced the duplicated blocks in production
ENERGY_DEDUP = os.environ.get("TROT_ENERGY_DEDUP", "0").strip().lower() not in ("", "0", "false", "no")


def energy_plan_for(plan, h_charges) -> BucketedPlan:
    """The size-bucketed energy plan of a walker plan for an H|trial> with these (hashable) bond labels, cached on
    the plan; the kernels and the context's blocks (meas.mps.build_mps_meas_ctx) both take it from here. A smaller
    TROT_ENERGY_BUCKET_RATIO means more classes and less padding, a larger one fewer, larger kernels."""
    if plan.dense is not None:
        raise ValueError("a dense walker plan has no energy plan: measure with a sector plan (measure_channel_chi)")
    key = ("energy_plan", h_charges, ENERGY_DEDUP)
    bucketed = plan.caches.get(key)
    if bucketed is None:
        bucketed = bucket_plan(layout_for(plan, h_charges), ratio=ENERGY_BUCKET_RATIO, dedup=ENERGY_DEDUP)
        plan.caches[key] = bucketed
    return bucketed


# Size classes for the trial's blocks too (the step's right environments and field sweep, the overlaps, the energy's
# denominator, szsz), off by default (0). At the doped 6x6 the overlap plan is padded 4x (chi_T 256: 1.54M
# environment entries against 0.39M exact), but its contractions are small batched GEMMs and the classes add kernels.
OVERLAP_BUCKET_RATIO = float(os.environ.get("TROT_OVERLAP_BUCKET_RATIO", 0))
# The same size bucketing for the propagation only: a walker plan marked PROPAGATION_ONLY (trot.gmps.driver marks it
# when the energy and observables have their own measurement plan, QmcParamsMps.measure_channel_chi) takes the
# bucketed overlap plan at this ratio, while the measurement plan keeps the uniform layout its two-point, entanglement
# and fused measurements need. The propagation's environments are padded ~4.8x on the YC3x40 at chi_T 256 (2.3M
# entries for 0.48M exact; ~80 s of a 347 s block, job 7452599). Off by default (0). TROT_PROP_BUCKET_RATIO.
PROP_BUCKET_RATIO = float(os.environ.get("TROT_PROP_BUCKET_RATIO", 0))
PROPAGATION_ONLY = "propagation_only"  # the plan.caches flag
# The same for the measurement plan (marked MEASUREMENT_ONLY by trot.gmps.driver): its overlap layout (the right
# environments and the left sweep of the fused measurement, szsz, the entanglement cuts) AND the two-point families'
# insertions and shifted layouts (one_body, spsm, the two_point energy) are cut into size classes; the environments
# keep the bond's uniform shape, so the cut matrices and the families read them as before. The measurement's padded
# per-transition blocks are its time (env GEMMs ~90 s of a 330 s block) and its memory (~10 GB per walker of a
# measurement chunk at chi_T 256, bond 64: chunks of 10 ran out of the 94 GB H100, jobs 7452822-25, 7453263-64).
# Off by default (0). TROT_MEASURE_BUCKET_RATIO.
MEASURE_BUCKET_RATIO = float(os.environ.get("TROT_MEASURE_BUCKET_RATIO", 0))
MEASUREMENT_ONLY = "measurement_only"  # the plan.caches flag


def bucket_settings(plan) -> tuple:
    """(ratio, walker, minimum) of a walker plan's size classes, (0.0, False, 0) for the uniform layout. ratio:
    TROT_OVERLAP_BUCKET_RATIO for any plan, else TROT_PROP_BUCKET_RATIO for a plan marked PROPAGATION_ONLY or
    TROT_MEASURE_BUCKET_RATIO for one marked MEASUREMENT_ONLY. walker (classes cut by the walker's block sizes too):
    TROT_BUCKET_WALKER, for a plan that measures. minimum: the smallest size bound (TROT_BUCKET_MINIMUM, 8: blocks up
    to 8 share one class). Read when the plans and blocks are built: the flags and settings must not change after."""
    ratio = OVERLAP_BUCKET_RATIO
    if ratio <= 0 and plan.caches.get(PROPAGATION_ONLY):
        ratio = PROP_BUCKET_RATIO
    if ratio <= 0 and plan.caches.get(MEASUREMENT_ONLY):
        ratio = MEASURE_BUCKET_RATIO
    if ratio <= 0:
        return 0.0, False, 0
    return float(ratio), bool(BUCKET_WALKER and not plan.caches.get(PROPAGATION_ONLY)), int(BUCKET_MINIMUM)


def overlap_plan_for(plan, charges):
    """The overlap plan of a walker plan for a trial with these (hashable) bond labels: its uniform layout
    (layout_for), or that layout size-bucketed (bucket_settings: TROT_OVERLAP_BUCKET_RATIO, TROT_PROP_BUCKET_RATIO,
    TROT_MEASURE_BUCKET_RATIO, TROT_BUCKET_WALKER, TROT_BUCKET_MINIMUM), cached on the plan. The kernels and the
    context's trial blocks (meas.mps.build_mps_meas_ctx, plan_blocks) both take it from here, so the flag must be set
    before either is built. A dense walker plan (plan.dense) has a DensePlan: the trial's sector layout for these
    labels, or none (dense_engine.dense_overlap_plan)."""
    if plan.dense is not None:
        from trot.gmps import dense_engine  # imports this module

        return dense_engine.dense_overlap_plan(plan, charges)
    layout = layout_for(plan, charges)
    ratio, walker, minimum = bucket_settings(plan)
    if ratio <= 0:
        return layout
    key = ("overlap_plan", charges, ratio, walker, minimum)
    bucketed = plan.caches.get(key)
    if bucketed is None:
        bucketed = bucket_plan(layout, ratio=ratio, minimum=minimum, walker=walker)
        plan.caches[key] = bucketed
    return bucketed


def walker_blocks(alpha, beta, plan):
    """Per-transition (alpha, beta) blocks gathered straight from the channel tensors: per site for a uniform plan,
    per site and class for a BucketedPlan (each class's blocks cut to its largest)."""
    if isinstance(plan, BucketedPlan):
        return tuple(tuple((_gather_flat(A, c.gather_a, 3), _gather_flat(B, c.gather_b, 3)) for c in classes)
                     for A, B, classes in zip(alpha, beta, plan.sites))
    return tuple((_gather_flat(A, sp.gather_a, 3), _gather_flat(B, sp.gather_b, 3))
                 for A, B, sp in zip(alpha, beta, plan.sites))


def _legs(X, operands, order, forward):
    """Contract the environment block X with the alpha, beta and fixed blocks one
    leg at a time; forward maps lower to upper indices (left environments),
    backward upper to lower (right environments).

    Every einsum is written in the order of dot_general's output, (t, the legs not yet contracted, the new one),
    so no transpose sits between the legs, and with the legs taken in the order a, b, k (_leg_order's default)
    each step contracts the first leg of the block and the block ends in its canonical order (t, A, B, K) or
    (t, a, b, k) untouched. Any other order costs one transpose at the end (the earlier code transposed after
    every leg)."""
    cur, final = ("abk", "ABK") if forward else ("ABK", "abk")
    for leg in order:
        lo, up = _LEGS[leg]
        old, new = (lo, up) if forward else (up, lo)
        nxt = cur.replace(old, "") + new
        X = jnp.einsum(f"t{cur},t{lo}{up}->t{nxt}", X, operands[leg])
        cur = nxt
    if cur != final:
        X = jnp.einsum(f"t{cur}->t{final}", X)
    return X


def _reduce(Y, table):
    """Sum transitions into labels by gathering (deterministic, no atomics); the sentinel T gives zero."""
    if GATHER_FILL:  # jnp.asarray: host (numpy) transitions too (job 7463166: numpy has no .at)
        return jnp.sum(jnp.asarray(Y).at[jnp.asarray(table)].get(mode="fill", fill_value=0), axis=1)
    Y = jnp.concatenate((Y, jnp.zeros((1,) + Y.shape[1:], Y.dtype)), axis=0)
    return jnp.sum(Y[table], axis=1)


# The contractions below take a uniform ContractionPlan or a size-bucketed BucketedPlan alike, with the walker blocks
# (walker_blocks) and fixed blocks (plan_blocks) of that plan: each site is a list of parts, its size classes, or the
# site itself as one class whose blocks span the whole environment (no cut, no padding: the uniform graph as is).


def _layout(plan) -> ContractionPlan:
    return plan.layout if isinstance(plan, BucketedPlan) else plan


def _parts(wblocks, fixed_blocks, plan):
    """Per site, its parts (class, (Wa, Wb, F)): the SizeClass of a BucketedPlan, the SitePlan of a uniform one."""
    if isinstance(plan, BucketedPlan) and plan.dedup:
        raise ValueError("a deduplicated plan's blocks are contracted by left_contract only")
    if isinstance(plan, BucketedPlan):
        return [[(c, (Wa, Wb, F)) for (Wa, Wb), F, c in zip(w, b, classes)]
                for w, b, classes in zip(wblocks, fixed_blocks, plan.sites)]
    return [[(sp, (Wa, Wb, F))] for (Wa, Wb), F, sp in zip(wblocks, fixed_blocks, plan.sites)]


def _cut(X, shape):
    """The corner (:, :a, :b, :k) of a stack of environment blocks."""
    shape = tuple(shape)
    return X if X.shape[1:] == shape else X[:, :shape[0], :shape[1], :shape[2]]


def _local(E, part, forward=True):
    """A part's transitions applied to an environment: to the left one E (forward) they give (T_c, upper legs), to
    the right one (T_c, lower legs). The part reads the corner of E its blocks span."""
    c, operands = part
    axis = 1 if forward else 2
    X = _cut(E[c.src if forward else c.dst], (W.shape[axis] for W in operands))
    return _legs(X, operands, c.left_order if forward else c.right_order, forward) * c.sign


def _gathered(Ys, parts, table, shape):
    """The parts' transitions Ys summed into the labels of a bond (table "into": the outgoing labels, "outof": the
    incoming ones), each padded back to the bond's environment blocks `shape` (Pa, Pb, Pt)."""
    shape, total = tuple(shape), None
    for Y, (c, _) in zip(Ys, parts):
        Z = _reduce(Y, getattr(c, table))
        if Z.shape[1:] != shape:
            Z = jnp.pad(Z, ((0, 0),) + tuple((0, int(s) - z) for s, z in zip(shape, Z.shape[1:])))
        total = Z if total is None else total + Z
    return total


def _total(values):
    total = values[0]
    for value in values[1:]:
        total = total + value
    return total


# TROT_SECTOR_KERNEL=1 (default): a site step of a uniform layout (left_contract, right_environments, the field
# sweep, the measurement's left sweep and two-point families) runs as one CUDA kernel on the exact block sizes
# (trot.gmps.sector_kernel, cublas_ext/sector_apply.cu) instead of the padded batched GEMMs and the gathers around
# them. GPU only, with the library built; size-bucketed plans and whatever the kernel cannot take keep this path.
SECTOR_KERNEL = os.environ.get("TROT_SECTOR_KERNEL", "1").strip().lower() not in ("", "0", "false", "no")

# How a two-point family closes its open members at a site (_family_step): "move" moves every member through the
# closing insertion and takes its dot product with the right environment; "right" (default) moves the right
# environment back through the insertion once and takes inner products with the members (TROT_FAMILY_CLOSE).
FAMILY_CLOSE = os.environ.get("TROT_FAMILY_CLOSE", "right").strip().lower()
if FAMILY_CLOSE not in ("move", "right"):
    raise ValueError(f"TROT_FAMILY_CLOSE must be 'move' or 'right', not {FAMILY_CLOSE!r}")


def _kernel_part(parts):
    """The site's single (SitePlan, blocks) part when TROT_SECTOR_KERNEL sends it to the kernel, else None."""
    if not SECTOR_KERNEL or len(parts) != 1 or not isinstance(parts[0][0], SitePlan):
        return None
    return parts[0] if sector_kernel.available() else None


def _apply(E, parts, table, shape, forward=True, scale=None):
    """The site's transitions applied to E and summed into the labels of the other bond (table "into" forward, "outof"
    backward), padded to the bond's environment blocks `shape`: _gathered over _local, or the sector kernel. scale:
    per-physical factors (4,) on the transitions (the field sweep's diagonal of the chosen field)."""
    part = _kernel_part(parts)
    if part is not None:
        out = sector_kernel.site_apply(E, part[0], part[1], forward, scale)
        if out is not None:
            assert out.shape[1:] == tuple(int(s) for s in shape), (out.shape, shape)
            return out
    Ys = [_local(E, p, forward) for p in parts]
    if scale is not None:
        Ys = [scale[c.physical][:, None, None, None] * Y for Y, (c, _) in zip(Ys, parts)]
    return _gathered(Ys, parts, table, shape)


def _kernel_marginal(E, parts, right):
    """The forward step's marginal (4,) from the sector kernel (dot mode against the outgoing bond's right
    environments), or None where the kernel does not take the site."""
    part = _kernel_part(parts)
    return None if part is None else sector_kernel.site_marginal(E, part[0], part[1], right)


# TROT_FIELD_FUSED (default 1 since 2026-11-16: 83.1 -> 78.6 s per block on YC3x40 U8 T256, job 7466311, energies
# identical; 0 for the two launches): the field sweep's site in one kernel launch
# (sector_kernel.site_apply_dual) instead of two (the marginal in dot mode, then the chosen field's update): both
# fields' candidate environments and their proposals at once, the chosen one kept. Same values (the update is the
# same sum; the proposals are the same dot products summed in another order).
FIELD_FUSED = os.environ.get("TROT_FIELD_FUSED", "1").strip().lower() not in ("", "0", "false", "no")


def _kernel_field_pair(E, parts, right, diagonal):
    """(E0, E1, proposals / prefactor) of the field sweep's site from one launch, or None (FIELD_FUSED off, or the
    kernel does not take the site)."""
    part = _kernel_part(parts) if FIELD_FUSED else None
    return None if part is None else sector_kernel.site_apply_dual(E, part[0], part[1], right, diagonal)


def left_contract(wblocks, fixed_blocks, plan):
    """<fixed|walker channels> streaming left to right; no environment is stored.

    With a dedup BucketedPlan (the energy's, TROT_ENERGY_DEDUP) fixed_blocks hold each class's distinct blocks once and
    every transition gathers its own (SizeClass.unique). A site gathers them only once the previous site's environment
    exists (an optimization barrier on both): at most one site's gathered blocks are alive at a time, and none is
    loop-invariant, so none is hoisted out of the measurement's chunk loop and kept."""
    pads = _layout(plan).pads
    E = jnp.ones((1, 1, 1, 1))
    if isinstance(plan, BucketedPlan) and plan.dedup:
        for site, (w, unique, classes) in enumerate(zip(wblocks, fixed_blocks, plan.sites)):
            unique, E = lax.optimization_barrier((unique, E))
            parts = [(c, (Wa, Wb, U[c.unique])) for (Wa, Wb), U, c in zip(w, unique, classes)]
            E = _gathered([_local(E, part) for part in parts], parts, "into", pads[site + 1])
        return E[0, 0, 0, 0]
    for site, parts in enumerate(_parts(wblocks, fixed_blocks, plan)):
        E = _apply(E, parts, "into", pads[site + 1])
    return E[0, 0, 0, 0]


def right_environments(wblocks, fixed_blocks, plan):
    pads = _layout(plan).pads
    sites = _parts(wblocks, fixed_blocks, plan)
    right = [jnp.ones((1, 1, 1, 1))]
    for site in range(len(sites) - 1, -1, -1):
        right.append(_apply(right[-1], sites[site], "outof", pads[site], forward=False))
    return right[::-1]


def hs_diagonal(h):
    """HS diagonal in physical order (empty, up, down, double), with optional leading site axis."""
    up, down = h[..., 0], h[..., 1]
    diagonal = jnp.stack((jnp.ones_like(up), up, down, up * down), axis=-1)
    return diagonal * h[..., 2:3] if h.shape[-1] == 3 else diagonal


def apply_fields(ca, cb, hs, fields):
    """One walker ((L, N_up), (L, N_dn)) after its sampled fields (L,): row i of each spin times the chosen field's
    factor (hs (2, 2|3) or per site (L, 2, 2|3)); with the charge decomposition's scalars (hs[..., 2]) also their
    product on the first orbital of the up spin (of the down spin without up electrons), so that the determinant, and
    its recomputed overlap, carry the factor the sweep's proposals included."""
    chosen = hs[jnp.arange(fields.shape[0]), fields] if hs.ndim == 3 else hs[fields]  # (L, 2|3)
    ca, cb = ca * chosen[:, 0][:, None], cb * chosen[:, 1][:, None]
    if hs.shape[-1] == 3:
        scalar = jnp.prod(chosen[:, 2])
        if ca.shape[1] > 0:
            ca = ca.at[:, 0].multiply(scalar)
        else:
            cb = cb.at[:, 0].multiply(scalar)
    return ca, cb


def check_hs_walkers(hs, walker):
    """The charge decomposition's complex factors need complex walkers (a static check on the dtypes)."""
    if hs.shape[-1] == 3 and not jnp.iscomplexobj(walker):
        raise ValueError("the charge HS decomposition (hs_channel='charge') has complex fields: it needs complex "
                         "walkers (a complex h1 or trial)")


def field_sweep(ca, cb, randoms, wblocks, prefactor, right, overlap_in, *, hs, weight_floor,
                fixed_blocks, plan):
    """The diagonal HS sweep of one walker on the factorized environments: at each
    site the four physical marginals give both field proposals, one field is
    sampled, and the left environment absorbs the chosen diagonal factor.

    hs: the HS factors (2, 2) [field, spin], or (L, 2, 2) per site (a site-dependent U); (2, 3) / (L, 2, 3) with the
    charge decomposition's per-field scalar (hs_diagonal, apply_fields). With complex walkers or trial the
    proposals are complex: constrain_ratio's phaseless factor max(0, Re r) samples the field and weights the walker,
    and the overlap keeps the chosen proposal's complex value."""
    check_hs_walkers(hs, ca)
    diagonals = hs_diagonal(hs)
    pads = _layout(plan).pads
    left = jnp.ones((1, 1, 1, 1))
    overlap, log_weight = overlap_in, jnp.zeros(())
    nodes = jnp.zeros((), jnp.int64)
    fields = []
    for site, parts in enumerate(_parts(wblocks, fixed_blocks, plan)):
        diagonal = diagonals[site] if hs.ndim == 3 else diagonals
        pair = _kernel_field_pair(left, parts, right[site + 1], diagonal)
        if pair is not None:  # TROT_FIELD_FUSED: both candidates and their proposals from one launch
            proposed = prefactor * pair[2]
            ratios = constrain_ratio(proposed / overlap, weight_floor)
            nodes += jnp.sum(ratios <= 0.0, dtype=jnp.int64)
            field, norm = sample_hs_field(ratios[0], ratios[1], randoms[site])
            overlap = proposed[field]
            log_weight += jnp.log(norm)
            fields.append(field)
            left = jnp.where(field == 0, pair[0], pair[1])
            continue
        marginal = _kernel_marginal(left, parts, right[site + 1])
        if marginal is None:
            local = [_local(left, part) for part in parts]
            marginal = _total([jnp.sum(Y * _cut(right[site + 1][c.dst], Y.shape[1:]), axis=(1, 2, 3)) @ c.onehot
                               for Y, (c, _) in zip(local, parts)])

            def update(d, local=local, parts=parts, site=site):
                return _gathered([d[c.physical][:, None, None, None] * Y for Y, (c, _) in zip(local, parts)],
                                 parts, "into", pads[site + 1])
        else:  # the kernel again, with the chosen field's diagonal on the transitions (no per-transition blocks kept)
            def update(d, left=left, parts=parts, site=site):
                return _apply(left, parts, "into", pads[site + 1], scale=d)

        proposed = prefactor * (diagonal @ marginal)
        ratios = constrain_ratio(proposed / overlap, weight_floor)
        nodes += jnp.sum(ratios <= 0.0, dtype=jnp.int64)
        field, norm = sample_hs_field(ratios[0], ratios[1], randoms[site])
        overlap = proposed[field]
        log_weight += jnp.log(norm)
        fields.append(field)
        left = update(diagonal[field])
    ca, cb = apply_fields(ca, cb, hs, jnp.stack(fields))
    return ca, cb, overlap, jnp.exp(log_weight), nodes


# ============================================================================
# Spin correlations <trial| S^z_i S^z_j |walker> / <trial|walker>
# ============================================================================

SZ_LOCAL = np.array([0.0, 0.5, -0.5, 0.0])  # S^z on |0>, |up>, |dn>, |up dn> (p = n_alpha + 2 n_beta)


def _symmetric_matrix(diagonal, pairs):
    """(L, L) matrix with `diagonal` on the diagonal and pairs[k] = values at (i, k) for i < k, mirrored."""
    n = len(diagonal)
    diagonal = jnp.stack(diagonal)
    dtype = jnp.result_type(diagonal, *(values for values in pairs[1:]))  # complex for complex walkers or trial
    C = jnp.zeros((n, n), dtype).at[jnp.arange(n), jnp.arange(n)].set(diagonal)
    for k, values in enumerate(pairs):
        if k:
            C = C.at[jnp.arange(k), k].set(values).at[k, jnp.arange(k)].set(values)
    return C


def szsz_contract(wblocks, fixed_blocks, plan, right=None):
    """<fixed|S^z_i S^z_j|walker channels> / <fixed|walker channels> as an (L, L) matrix.

    S^z is diagonal in the local basis, so an insertion is the weight SZ_LOCAL[p] on each transition of the
    factorized layout; the walker, the fixed MPS and their labels (width 2 or 1) are those of left_contract. One
    left sweep carries the plain environment and a stack of environments with one S^z already inserted at an
    earlier site i; closing the stack at site k gives the pair (i, k) against the right environments, and the
    diagonal (k, k) is the double insertion SZ_LOCAL**2. The gauges and det R of the walker cancel in the ratio.
    right: the right environments if they are at hand (right_environments of the same blocks), else computed here.
    """
    if right is None:
        right = right_environments(wblocks, fixed_blocks, plan)
    pads = _layout(plan).pads
    sz, sz2 = jnp.asarray(SZ_LOCAL), jnp.asarray(SZ_LOCAL**2)
    left = jnp.ones((1, 1, 1, 1))
    stack = None  # (k, n_shared, Pa, Pb, Pt): left environments holding one S^z at sites 0..k-1
    diagonal, pairs = [], [jnp.zeros(0)]
    for site, parts in enumerate(_parts(wblocks, fixed_blocks, plan)):
        into = lambda Ys: _gathered(Ys, parts, "into", pads[site + 1])
        local = [_local(left, part) for part in parts]
        close = [_cut(right[site + 1][c.dst], Y.shape[1:]) for Y, (c, _) in zip(local, parts)]
        weight = [sz[c.physical][:, None, None, None] for c, _ in parts]
        diagonal.append(_total([jnp.sum(sz2[c.physical][:, None, None, None] * Y * C)
                                for Y, C, (c, _) in zip(local, close, parts)]))
        opened = into([w * Y for w, Y in zip(weight, local)])
        if stack is None:
            stack = opened[None]
        else:
            moved = [jax.vmap(partial(_local, part=part))(stack) for part in parts]
            pairs.append(_total([jnp.sum(w[None] * M * C[None], axis=(1, 2, 3, 4))
                                 for w, M, C in zip(weight, moved, close)]))
            stack = jnp.concatenate((jax.vmap(lambda *Ms: into(list(Ms)))(*moved), opened[None]), axis=0)
        left = into(local)
    overlap = right[0][0, 0, 0, 0]
    return _symmetric_matrix(diagonal, pairs) / overlap


def szsz_dense(tensors, fixed):
    """szsz_contract for dense d=4 tensors (the combined walker) against a dense fixed MPS."""
    sz, sz2 = jnp.asarray(SZ_LOCAL), jnp.asarray(SZ_LOCAL**2)
    right = [jnp.ones((1, 1))]
    for A, B in zip(reversed(tensors), reversed(fixed)):
        right.append(jnp.einsum("apr,bps,rs->ab", A, B, right[-1]))
    right = right[::-1]
    left = jnp.ones((1, 1))
    stack = None
    diagonal, pairs = [], [jnp.zeros(0)]
    for site, (A, B) in enumerate(zip(tensors, fixed)):
        close = right[site + 1]
        diagonal.append(jnp.einsum("ab,apr,bps,p,rs->", left, A, B, sz2, close))
        opened = jnp.einsum("ab,apr,bps,p->rs", left, A, B, sz)
        if stack is not None:
            moved = jnp.einsum("mab,apr,bps->mrs", stack, A, B)
            pairs.append(jnp.einsum("mab,apr,bps,p,rs->m", stack, A, B, sz, close))
            stack = jnp.concatenate((moved, opened[None]), axis=0)
        else:
            stack = opened[None]
        left = jnp.einsum("ab,apr,bps->rs", left, A, B)
    return _symmetric_matrix(diagonal, pairs) / right[0][0, 0]


# ============================================================================
# One-site diagonal operators and two-point operators <trial| A_i B_j |walker> / <trial|walker>
# ============================================================================
#
# trot.meas.mps's spin_density, one_body and spsm observables. The trial enters as its bra blocks (the conjugate of
# a complex trial, trot.trial.mps.conj_sites), so every contraction stays the bilinear sum of the overlap.

N_UP_LOCAL = np.array([0.0, 1.0, 0.0, 1.0])  # n_up on |0>, |up>, |dn>, |up dn>
N_DN_LOCAL = np.array([0.0, 0.0, 1.0, 1.0])
SPSM_LOCAL = np.array([0.0, 1.0, 0.0, 0.0])  # S^+ S^- = n_up (1 - n_dn) on one site


def site_weights_contract(wblocks, fixed_blocks, plan, weights):
    """<fixed|O^(w)_i|walker channels> / <fixed|walker channels> for diagonal one-site operators O^(w) with the
    values weights[w, p] on the local states (p = n_alpha + 2 n_beta): an array (W, L). One right sweep and one left
    sweep of the overlap layout (uniform or size-bucketed), like szsz_contract's diagonal."""
    right = right_environments(wblocks, fixed_blocks, plan)
    pads = _layout(plan).pads
    weights = jnp.asarray(weights)
    left = jnp.ones((1, 1, 1, 1))
    values = []
    for site, parts in enumerate(_parts(wblocks, fixed_blocks, plan)):
        local = [_local(left, part) for part in parts]
        marginal = _total([jnp.sum(Y * _cut(right[site + 1][c.dst], Y.shape[1:]), axis=(1, 2, 3)) @ c.onehot
                           for Y, (c, _) in zip(local, parts)])  # (4,): the overlap split by the physical state
        values.append(weights @ marginal)
        left = _gathered(local, parts, "into", pads[site + 1])
    return jnp.stack(values, axis=1) / right[0][0, 0, 0, 0]


def cut_environments(wblocks, fixed_blocks, plan, cuts):
    """The mixed reduced density matrix of every cut bond c in the fixed MPS's bond basis (trot.gmps.entanglement):
    per cut, (n_shared, Pt, Pt) blocks E_s[t', t] = sum_{a, b} L_c[s, a, b, t'] R_c[s, a, b, t] / <fixed|walker>,
    with L_c and R_c the overlap's left and right environments at bond c and s its shared labels (layout.shared[c]).
    Row and column i < n_s of block s are the fixed MPS's bond indices of the label key(s) (cut_sector_layout), the
    padding is zero, and the traces sum to 1. One right sweep and a left sweep up to the last cut, like
    site_weights_contract; uniform or size-bucketed overlap layouts."""
    right = right_environments(wblocks, fixed_blocks, plan)
    pads = _layout(plan).pads
    want = sorted({int(c) for c in cuts})
    left = jnp.ones((1, 1, 1, 1))
    found = {}
    for site, parts in enumerate(_parts(wblocks, fixed_blocks, plan)):
        if site in want:
            found[site] = jnp.einsum("sabt,sabu->stu", left, right[site])
        if site == want[-1]:
            break
        left = _apply(left, parts, "into", pads[site + 1])
    overlap = right[0][0, 0, 0, 0]
    return tuple(found[int(c)] / overlap for c in cuts)


def cut_sector_layout(qa, qb, fixed_charges, layout: ContractionPlan, cut):
    """Where cut_environments' blocks of bond `cut` sit: (keys (S, width), sizes (S,), gather), per shared label s
    the fixed MPS's label key(s) it meets and that label's number of bond indices n_s, and the flat indices of the
    n_s x n_s corners of the (S, Pt, Pt) blocks, row major, block after block (trot.gmps.entanglement.unpack_cut)."""
    _, _, it, fixed = _layout_index(qa, qb, fixed_charges)
    key = _fixed_key(fixed[0].shape[1], layout.shift)
    Pt = layout.pads[cut][2]
    keys, sizes, gather = [], [], []
    for s, c in enumerate(layout.shared[cut]):
        k = key(c)
        n = len(it[cut][k])
        rows = np.arange(n)
        keys.append(tuple(int(x) for x in k))
        sizes.append(n)
        gather.append(((s * Pt + rows[:, None]) * Pt + rows[None, :]).ravel())
    width = fixed[0].shape[1]
    return (np.asarray(keys, int).reshape(len(keys), width), np.asarray(sizes, int),
            np.concatenate(gather).astype(np.int32) if gather else np.zeros(0, np.int32))


# Local operators as insertion moves (p_walker, p_fixed, coefficient): O|p_walker> = coefficient |p_fixed>, with the
# intra-site sign of |up dn> = c+_up c+_dn |0> (trot.trial.mps.one_rdm's create_a and create_b).
CREATE_MOVES = (((0, 1, 1.0), (2, 3, 1.0)),  # c+_up: |0> -> |up>, |dn> -> |up dn>
                ((0, 2, 1.0), (1, 3, -1.0)))  # c+_dn: |0> -> |dn>, |up> -> -|up dn>
ANNIHILATE_MOVES = tuple(tuple((q, p, c) for p, q, c in moves) for moves in CREATE_MOVES)
RAISE_MOVES = ((2, 1, 1.0),)  # S^+ = c+_up c_dn: |dn> -> |up>
LOWER_MOVES = ((1, 2, 1.0),)  # S^- = c+_dn c_up: |up> -> |dn>


class TwoPointFamily(NamedTuple):
    """The terms <A_m B_M> (m < M) of one operator pair, with A acting at the lower site m and B at the upper M:
    the plain layout's left environment at bond m, the insertion of A at m (into the layout with the walker labels
    shifted by what A adds), the shifted layout's plain transitions through m+1 .. M-1, the insertion of B at M (back
    into the plain layout) and the plain right environment at bond M+1. upper: the entry is [m, M] of the matrix
    (else [M, m]); sign: the overall sign (the Jordan-Wigner string of c+_i c_j for i > j).

    Size-bucketed (bucket_two_point_kernel): opening and closing hold per site a tuple of SizeClass instead of the
    SitePlan, and shifted_classes the shifted layout's sites as such tuples; shifted keeps the uniform layout (its
    bonds' environment shapes, pads)."""
    shift: tuple
    upper: bool
    sign: float
    shifted: ContractionPlan  # layout between the operators (allow_empty: its sites may be None)
    opening: tuple  # per site: SitePlan of A (plain bond site -> shifted bond site + 1), or None
    closing: tuple  # per site: SitePlan of B (shifted bond site -> plain bond site + 1), or None
    shifted_classes: tuple | None = None  # per site: tuple of SizeClass of the shifted layout's site, or None


def _shifted_sites(family: TwoPointFamily) -> tuple:
    """The family's shifted transitions per site: the uniform SitePlans, or the size classes if bucketed."""
    return family.shifted.sites if family.shifted_classes is None else family.shifted_classes


def _spec_parts(spec, w, f):
    """The parts (class, (Wa, Wb, F)) of one site of a two-point family: a SitePlan as its own single class (blocks
    (Wa, Wb) and F), or its size classes with per-class blocks (tuples)."""
    if isinstance(spec, SitePlan):
        return [(spec, (*w, f))]
    return [(c, (*wc, fc)) for c, wc, fc in zip(spec, w, f)]


def bucket_two_point_kernel(kernel, ratio=1.5, minimum=8, walker=False):
    """The kernel with every family's insertions and shifted layout cut into size classes (bucket_site): the same
    values, each transition padded to its class's largest blocks instead of the site's. The plain layout and the
    environments' shapes are unchanged."""
    return kernel._replace(families=tuple(
        f._replace(opening=bucket_site_plans(f.opening, ratio, minimum, walker),
                   closing=bucket_site_plans(f.closing, ratio, minimum, walker),
                   shifted_classes=bucket_site_plans(f.shifted.sites, ratio, minimum, walker))
        for f in kernel.families))


class TwoPointKernel(NamedTuple):
    """The static structure of a two-point observable for one walker plan and trial labelling (host data).
    families: the TwoPointFamily of every (operator pair, direction); diagonal: the (W, 4) weights of the i = j entries
    (one row per output matrix); matrices: for every output matrix the indices of its families; max_range: only
    pairs with |i - j| <= max_range (0: all)."""
    plain: ContractionPlan
    families: tuple
    diagonal: np.ndarray
    matrices: tuple
    max_range: int
    pairs: tuple | None = None  # TWO_POINT_PAIRS="hopping": the (i, j), i < j, it measures (family_reach), else None

    def measured_mask(self):
        """Site pairs present in the output matrix, including its diagonal."""
        n = len(self.plain.sites)
        if self.pairs is None:
            sites = np.arange(n)
            return np.abs(sites[:, None] - sites) <= (self.max_range or n)
        mask = np.eye(n, dtype=bool)
        for i, j in self.pairs:
            mask[i, j] = mask[j, i] = True
        return mask


# TROT_TWO_POINT_PAIRS (2026-11-17; "range" by default): which pairs the one_body kernel of the two_point energy measures.
# "range": every |i - j| <= the hopping range (2 Ly - 1 on a YC cylinder: 9 on YC5); a member of a family's stack, opened
# at site m, travels to m + range. "hopping": the pairs of h1 only (register_two_point_pairs): a member travels to its
# farthest hopping partner, and members of the same lifetime share a stack (dropped in order). On YC5 in the ring order
# only the y = 0 sites have a partner 9 sites on ((x, 0) - (x + 1, 4)); the others end at 5, so the member moves per site
# drop from 8 to 4.8 on average. The local energy is exact either way (it needs only the hopping pairs); the one_body
# observable sharing these families then holds the hopping pairs only (zero elsewhere), which is what the bond currents
# of hofstadter_observables.py read.
TWO_POINT_PAIRS = os.environ.get("TROT_TWO_POINT_PAIRS", "range").strip().lower()
if TWO_POINT_PAIRS not in ("range", "hopping"):
    raise ValueError(f"TROT_TWO_POINT_PAIRS must be 'range' or 'hopping', not {TWO_POINT_PAIRS!r}")


USE_PLAN_PAIRS = object()


def register_two_point_pairs(plan, h1, reach):
    """TWO_POINT_PAIRS="hopping": record h1's pairs on the walker plan (its caches), so that the one_body kernel at the
    hopping range `reach` (two_point_kernel_cached) measures only those. Called by the two_point energy's context
    (trot.meas.mps) before any kernel of the plan is made."""
    if TWO_POINT_PAIRS != "hopping":
        plan.caches.pop("two_point_pairs", None)
        return None
    blocks = np.asarray(h1)
    blocks = blocks if blocks.ndim == 3 else blocks[None]
    i, j = np.nonzero(np.any(blocks != 0, axis=0))
    pairs = tuple(sorted({(int(min(a, b)), int(max(a, b))) for a, b in zip(i, j) if a != b}))
    support = (int(reach), pairs)
    plan.caches["two_point_pairs"] = support
    return support


class PairReach:
    """The pairs a family measures (TWO_POINT_PAIRS="hopping"): partners[m], the sites above m that a member opened at
    m closes at, and lifetime[m], the farthest of them minus m (no entry: nothing to open at m)."""

    def __init__(self, pairs):
        partners = {}
        for i, j in pairs:
            partners.setdefault(int(i), set()).add(int(j))
        self.partners = {m: frozenset(v) for m, v in partners.items()}
        self.lifetime = {m: max(v) - m for m, v in self.partners.items()}


def family_reach(kernel: TwoPointKernel):
    """What _family_step takes as max_range for this kernel's families: its PairReach, or the range."""
    return PairReach(kernel.pairs) if kernel.pairs is not None else kernel.max_range


def two_point_family(qa, qb, charges, plain, shift, open_moves, close_moves, *, jw, upper, sign) -> TwoPointFamily:
    """One TwoPointFamily: open_moves / close_moves are (p_walker, p_fixed, coefficient) of the local operators at the
    lower / upper site, jw whether each is a fermion operator (the Jordan-Wigner sign of the walker's original label
    left of the site, trot.gmps.engine._site_plan)."""
    shifted = make_factorized_layout(qa, qb, charges, shift, allow_empty=True)
    n = len(qa) - 1
    opening = tuple(insertion_site_plan(qa, qb, charges, plain, shifted, site,
                                        tuple((p, q, c, jw) for p, q, c in open_moves)) for site in range(n))
    closing = tuple(insertion_site_plan(qa, qb, charges, shifted, plain, site,
                                        tuple((p, q, c, jw) for p, q, c in close_moves)) for site in range(n))
    return TwoPointFamily(tuple(int(x) for x in shift), bool(upper), float(sign), shifted, opening, closing)


def hopping_families(qa, qb, charges, plain):
    """The one-body Green's function G_s[i, j] = <c+_{i s} c_{j s}>, s = up, down: two families per spin.
    i < j: c+ opens at i (walker labels shifted by +e_s), c closes at j. i > j: c opens at j (shift -e_s), c+ closes at
    i, with a sign -1 (the string of c+_i passes the electron c_j removed). Both carry Jordan-Wigner signs."""
    families = []
    for s in (0, 1):
        e = (1, 0) if s == 0 else (0, 1)
        families.append(two_point_family(qa, qb, charges, plain, e, CREATE_MOVES[s], ANNIHILATE_MOVES[s], jw=True,
                                         upper=True, sign=1.0))
        families.append(two_point_family(qa, qb, charges, plain, (-e[0], -e[1]), ANNIHILATE_MOVES[s],
                                         CREATE_MOVES[s], jw=True, upper=False, sign=-1.0))
    return families


def spin_flip_families(qa, qb, charges, plain):
    """<S^+_i S^-_j>: S^+ at the lower site i < j (shift (+1, -1)) and S^- at j, or S^- at the lower site j < i
    (shift (-1, +1)) and S^+ at i. Both operators conserve the fermion parity: no strings, no signs."""
    return [two_point_family(qa, qb, charges, plain, (1, -1), RAISE_MOVES, LOWER_MOVES, jw=False, upper=True,
                             sign=1.0),
            two_point_family(qa, qb, charges, plain, (-1, 1), LOWER_MOVES, RAISE_MOVES, jw=False, upper=False,
                             sign=1.0)]


def two_point_kernel_cached(plan, charges, kind, max_range, *, pair_support=USE_PLAN_PAIRS) -> TwoPointKernel:
    """The two-point kernel of one kind ("one_body" or "spsm") for a plan and trial labelling on the plan's uniform
    overlap layout, cached on the plan (shared by the observables and the two_point energy); its families cut into
    size classes when the plan's overlap plan is (bucket_settings: the same ratio and walker keys)."""
    ratio, walker, minimum = bucket_settings(plan)
    if pair_support is USE_PLAN_PAIRS:  # direct callers can use the last registration; a context passes its own
        pair_support = plan.caches.get("two_point_pairs")
    pairs = pair_support[1] if pair_support is not None and kind == "one_body" and int(max_range) == pair_support[0] \
        else None
    key = ("two_point", charges, kind, int(max_range), ratio, walker, minimum, pairs)
    kernel = plan.caches.get(key)
    if kernel is None:
        if pairs is not None:
            base = two_point_kernel_cached(plan, charges, kind, max_range, pair_support=None)
            kernel = base._replace(pairs=pairs)
        else:
            qa, qb = converter_for(plan).charges
            kernel = make_two_point_kernel(qa, qb, charges, layout_for(plan, charges), (kind,), max_range)
            if ratio > 0:
                kernel = bucket_two_point_kernel(kernel, ratio, minimum, walker)
        plan.caches[key] = kernel
    return kernel


def make_two_point_kernel(qa, qb, charges, plain, kinds, max_range=0) -> TwoPointKernel:
    """kinds: "one_body" (two matrices, G_up and G_dn) and/or "spsm" (one matrix), in this order of the output."""
    families, diagonal, matrices = [], [], []
    for kind in kinds:
        if kind == "one_body":
            new = hopping_families(qa, qb, charges, plain)
            for s, weights in enumerate((N_UP_LOCAL, N_DN_LOCAL)):
                matrices.append((len(families) + 2 * s, len(families) + 2 * s + 1))
                diagonal.append(weights)
        elif kind == "spsm":
            new = spin_flip_families(qa, qb, charges, plain)
            matrices.append((len(families), len(families) + 1))
            diagonal.append(SPSM_LOCAL)
        else:
            raise ValueError(f"unknown two-point observable {kind!r} (one_body, spsm)")
        families += new
    return TwoPointKernel(plain, tuple(families), np.stack(diagonal), tuple(matrices), int(max_range))


class TwoPointBlocks(NamedTuple):
    """Per family, the per-site blocks of its shifted layout, openings and closings (None where the plan is None):
    the walker's (alpha, beta) gathers, or the bra trial's fixed blocks."""
    shifted: tuple
    opening: tuple
    closing: tuple


def _site_walker_blocks(alpha, beta, sites):
    """Per site the walker's (alpha, beta) gathers of a site plan, a tuple of them for a site given as size classes,
    or None."""
    def gathers(A, B, spec):
        return _gather_flat(A, spec.gather_a, 3), _gather_flat(B, spec.gather_b, 3)

    return tuple(None if sp is None else gathers(alpha[site], beta[site], sp) if isinstance(sp, SitePlan)
                 else tuple(gathers(alpha[site], beta[site], c) for c in sp)
                 for site, sp in enumerate(sites))


def two_point_walker_blocks(alpha, beta, kernel: TwoPointKernel) -> tuple:
    return tuple(TwoPointBlocks(_site_walker_blocks(alpha, beta, _shifted_sites(f)),
                                _site_walker_blocks(alpha, beta, f.opening),
                                _site_walker_blocks(alpha, beta, f.closing)) for f in kernel.families)


def two_point_fixed_blocks(bra, kernel: TwoPointKernel, xp=np, device=False) -> tuple:
    """The bra trial's blocks (dense or block-form sites) for every family of the kernel (site_fixed_blocks)."""
    return tuple(TwoPointBlocks(site_fixed_blocks(bra, _shifted_sites(f), xp, device),
                                site_fixed_blocks(bra, f.opening, xp, device),
                                site_fixed_blocks(bra, f.closing, xp, device)) for f in kernel.families)


class _FamilyState:
    """A family's open stack during a left sweep (_family_step) and the values it has closed so far. With a PairReach
    (_family_step_pairs) the open members sit in one stack per lifetime instead: classes {lifetime: (stack, members)}."""

    def __init__(self):
        self.stack, self.members, self.rows, self.cols, self.values = None, [], [], [], []
        self.classes = None

    def carry(self):
        """The open stacks (sector_sweep's barrier)."""
        return self.stack if self.classes is None else {d: stack for d, (stack, _) in self.classes.items()}

    def set_carry(self, carried):
        if self.classes is None:
            self.stack = carried
        else:
            self.classes = {d: (carried[d], members) for d, (_, members) in self.classes.items()}


# TROT_SECTOR_STACK=1 lets the GPU shift and open directly into one stack, without copying the surviving suffix
# or concatenating a full stack onto the opening. Keep the separate calls available for comparison and older libraries.
SECTOR_STACK = os.environ.get("TROT_SECTOR_STACK", "0") == "1"


def _advance_family_stack(stack, first, parts, pads, left, opening):
    if SECTOR_STACK and opening is not None:
        move_part, open_part = _kernel_part(parts), _kernel_part(opening)
        if move_part is not None and open_part is not None:
            advanced = sector_kernel.site_apply_stack(stack, first, move_part, left, open_part)
            if advanced is not None:
                return advanced
    survivors = stack[first:] if first else stack
    moved = jax.vmap(lambda E: _apply(E, parts, "into", pads))(survivors)
    if opening is None:
        return moved
    return jnp.concatenate((moved, _apply(left, opening, "into", pads)[None]), axis=0)


def _family_step_pairs(state: _FamilyState, family: TwoPointFamily, wb: TwoPointBlocks, fb: TwoPointBlocks, left,
                       right, site, reach: PairReach):
    """_family_step for the pairs of a PairReach (TWO_POINT_PAIRS="hopping"): at `site` close the open members that
    pair with it (against the right environment moved back through the closing insertion, as FAMILY_CLOSE="right"),
    drop the members whose last partner it was (in every stack a prefix: one lifetime per stack), move the rest
    through the site, and open a member at `site` from `left` if it has partners above, in the stack of its lifetime.
    The same values as the range sweep on these pairs: the same moves of each member, fewer members."""
    if FAMILY_CLOSE != "right":
        raise ValueError("TROT_TWO_POINT_PAIRS=hopping closes as TROT_FAMILY_CLOSE=right")
    if state.classes is None:
        state.classes = {}
    pads = family.shifted.pads
    sp = family.closing[site]
    back = None
    for d in sorted(state.classes):
        stack, members = state.classes[d]
        keep = [k for k, m in enumerate(members) if site in reach.partners[m]]
        if not keep or sp is None:
            continue
        if back is None:
            back = _apply(right[site + 1], _spec_parts(sp, wb.closing[site], fb.closing[site]), "outof", pads[site],
                          forward=False)  # shifted bond `site`
        kept = stack if len(keep) == len(members) else stack[np.asarray(keep)]
        state.values.append(jnp.sum(kept * back[None], axis=tuple(range(1, kept.ndim))))
        lower, upper = np.asarray(members)[keep], np.full(len(keep), site)
        state.rows.append(lower if family.upper else upper)
        state.cols.append(upper if family.upper else lower)
    lifetime, sp = reach.lifetime.get(site), family.opening[site]
    opening = _spec_parts(sp, wb.opening[site], fb.opening[site]) if lifetime is not None and sp is not None else None
    sp = _shifted_sites(family)[site]
    parts = _spec_parts(sp, wb.shifted[site], fb.shifted[site]) if sp is not None and state.classes else None
    for d, (stack, members) in list(state.classes.items()):
        # Finished members form a prefix because each stack has one lifetime and opens in site order.
        first = next((k for k, m in enumerate(members) if m + d > site), len(members))
        if first == len(members) or parts is None:
            del state.classes[d]
            continue
        append = opening if d == lifetime else None
        advanced = _advance_family_stack(stack, first, parts, pads[site + 1], left, append)
        members = members[first:]
        if append is not None:
            members.append(site)
            opening = None
        state.classes[d] = (advanced, members)
    if opening is not None:
        state.classes[lifetime] = (_apply(left, opening, "into", pads[site + 1])[None], [site])


def _family_step(state: _FamilyState, family: TwoPointFamily, wb: TwoPointBlocks, fb: TwoPointBlocks, left, right,
                 site, max_range):
    """One site of a family's sweep: close the open members at `site` against the plain right environment of bond
    site + 1, drop the members that cannot close any more (site + 1 - m > max_range), move the rest through the site,
    and open a member at `site` from `left` (the plain left environment of bond site); max_range 0: all pairs.

    Dropping the oldest members before the move keeps at most max_range members and avoids moving the expired
    member. TROT_SECTOR_STACK=1 lets the CUDA move read this surviving suffix directly when there is also an opening.

    A size-bucketed family (bucket_two_point_kernel) does each of the three per class: every class reads the corner
    of the (uniformly shaped) environments its blocks span, and its sums are padded back to the bond (_gathered).

    TROT_FAMILY_CLOSE=right closes the members against the right environment moved back through the closing insertion
    instead: sum_t <legs_t(stack_m[src_t]), R[dst_t]> = <stack_m, sum_t legs_t^T(R[dst_t]) into src_t>, one backward
    site step per site whatever the number of open members (up to max_range: 5 on YC3) instead of one forward step
    per member, and inner products. The same sums, in another order (rounding).

    max_range may also be a PairReach (family_reach of a kernel with TWO_POINT_PAIRS="hopping"): _family_step_pairs."""
    if isinstance(max_range, PairReach):
        return _family_step_pairs(state, family, wb, fb, left, right, site, max_range)
    pads = family.shifted.pads
    stack, members = state.stack, state.members
    sp = family.closing[site]
    keep = [k for k, m in enumerate(members) if not max_range or site - m <= max_range]
    if stack is not None and sp is not None and keep:
        parts = _spec_parts(sp, wb.closing[site], fb.closing[site])
        if FAMILY_CLOSE == "right":
            back = _apply(right[site + 1], parts, "outof", pads[site], forward=False)  # shifted bond `site`
            kept = stack if len(keep) == len(members) else stack[np.asarray(keep)]
            # a product and a row sum over the trailing axes, not an einsum: the trace of a YC3x40 block at walker bond
            # 64 (job 7466309) has one transpose of a stack-sized array (617 us) and one reduction (236 us) per site,
            # family and measurement chunk (~3.4 s per block), most likely XLA's dot for the einsum (2026-11-16, to be
            # confirmed by the next trace); the same sums, in another order
            state.values.append(jnp.sum(kept * back[None], axis=tuple(range(1, kept.ndim))))
        else:
            moved = [jax.vmap(partial(_local, part=part))(stack) for part in parts]  # (members, T_c, a, b, k) each
            closed = _total([jnp.sum(M * _cut(right[site + 1][c.dst], M.shape[2:])[None], axis=(1, 2, 3, 4))
                             for M, (c, _) in zip(moved, parts)])
            state.values.append(closed if len(keep) == len(members) else closed[np.asarray(keep)])
        lower, upper = np.asarray(members)[keep], np.full(len(keep), site)
        state.rows.append(lower if family.upper else upper)
        state.cols.append(upper if family.upper else lower)
    sp = family.opening[site]
    opening = _spec_parts(sp, wb.opening[site], fb.opening[site]) if sp is not None else None
    if stack is not None:
        first = 0
        if max_range:
            first = next((k for k, m in enumerate(members) if site + 1 - m <= max_range), len(members))
        sp = _shifted_sites(family)[site]
        if first == len(members) or sp is None:
            stack, members = None, []
        else:
            parts = _spec_parts(sp, wb.shifted[site], fb.shifted[site])
            stack = _advance_family_stack(stack, first, parts, pads[site + 1], left, opening)
            members = members[first:]
            if opening is not None:
                members.append(site)
                opening = None
    if opening is not None:
        stack = _apply(left, opening, "into", pads[site + 1])[None]
        members = members + [site]
    if max_range and len(members) > max_range:
        stack, members = stack[-max_range:], members[-max_range:]
    state.stack, state.members = stack, members


def _family_values(family: TwoPointFamily, wb: TwoPointBlocks, fb: TwoPointBlocks, lefts, right, max_range):
    """{(m, M): <fixed|A_m B_M|walker>} (before the overlap division) of one family for one walker: one left sweep
    that carries a stack of shifted environments, one per open lower site, closed at every upper site against the
    plain right environments."""
    state = _FamilyState()
    for site in range(len(lefts) - 1):
        _family_step(state, family, wb, fb, lefts[site], right, site, max_range)
    return state.rows, state.cols, state.values


def _plain_step(left, right, parts, pads_out):
    """One site of a plain left sweep: (the site's marginal (4,), the next left environment) for its parts (_parts)."""
    marginal = _kernel_marginal(left, parts, right)
    if marginal is not None:
        return marginal, _apply(left, parts, "into", pads_out)
    local = [_local(left, part) for part in parts]
    marginal = _total([jnp.sum(Y * _cut(right[c.dst], Y.shape[1:]), axis=(1, 2, 3)) @ c.onehot
                       for Y, (c, _) in zip(local, parts)])
    return marginal, _gathered(local, parts, "into", pads_out)


# TROT_SWEEP_BARRIER (default 1 since 2026-11-17; 0 removes it): an optimization barrier after every site of
# sector_sweep over the plain left environment, every family's open stack and the values it closed at that site. The
# sweep is unrolled over the sites, and XLA was free to put a site's closing sums (consumed only by the final scatter
# into the matrices) late, so it kept the moved member stacks of many sites alive: the YC5x40 T512 measurement at bond
# 64 (range 9: stacks c128[chunk, 8 members, ~30, ~19, ~19, ~63], 0.7 GB at 8 walkers) asked for 114 GiB, nearly all
# of it ~380 such stacks (job 7483658, its memory-usage report). With the barrier the next site cannot start before
# this site's closings are done, so each family holds about one stack: 37.1 GiB instead of 85 GiB at 8 walkers per
# chunk (job 7489276, 27.0 s per 40 walkers; 20 per chunk: 81.7 GiB, too much, 7489277). The same operations, the same
# values (tests/test_mps_fused.py: 21/21 on the GPU and the CPU, jobs 7489273/74).
SWEEP_BARRIER = os.environ.get("TROT_SWEEP_BARRIER", "1") == "1"


def _sweep_barrier(left, states, before):
    """sector_sweep's per-site barrier (SWEEP_BARRIER) over left, the families' stacks and the values each closed since
    `before` (its len(values) before the site); returns the new left and updates the states in place."""
    closed = [state.values[n:] for state, n in zip(states, before)]
    left, stacks, closed = jax.lax.optimization_barrier((left, [state.carry() for state in states], closed))
    for state, stack, values, n in zip(states, stacks, closed, before):
        state.set_carry(stack)
        state.values[n:] = values
    return left


def sector_sweep(wplain, fplain, plain, right, families=(), cuts=()):
    """Everything one left sweep of the overlap layout gives against precomputed right environments, nothing divided
    by the overlap (the measurements of trot.meas.mps's fused sector measurement, all from one conversion):
    - marginals (L, 4): the overlap split by the local state of each site (site_weights_contract's);
    - the cut matrices sum_ab L_c[s, a, b, t'] R_c[s, a, b, t] of every bond c in cuts (cut_environments');
    - per family, given as (TwoPointFamily, walker TwoPointBlocks, fixed TwoPointBlocks, max_range), its
      (rows, cols, values) of <fixed|A_m B_M|walker> (_family_values').
    The left environments are not stored: each family opens from the plain left environment as the sweep passes.
    plain: the uniform overlap layout or its size-bucketed form (BucketedPlan, not dedup) with the matching walker and
    fixed blocks; the environments have the uniform bond shapes either way, which the families and the cuts read."""
    want = {int(c) for c in cuts}
    states = [_FamilyState() for _ in families]
    pads = _layout(plain).pads
    left = jnp.ones((1, 1, 1, 1))
    marginals, found = [], {}
    for site, parts in enumerate(_parts(wplain, fplain, plain)):
        if site in want:
            found[site] = jnp.einsum("sabt,sabu->stu", left, right[site])
        before = [len(state.values) for state in states]
        for state, (family, wb, fb, max_range) in zip(states, families):
            _family_step(state, family, wb, fb, left, right, site, max_range)
        marginal, left = _plain_step(left, right[site + 1], parts, pads[site + 1])
        if SWEEP_BARRIER and states:
            left = _sweep_barrier(left, states, before)
        marginals.append(marginal)
    results = [(state.rows, state.cols, state.values) for state in states]
    return jnp.stack(marginals), tuple(found[int(c)] for c in cuts), results


def two_point_matrices(kernel: TwoPointKernel, marginals, results, dtype):
    """The kernel's (n_matrices, L, L) matrices before the overlap division: the diagonal weights of the marginals
    (L, 4) on the diagonal, the families' results (sector_sweep / _family_values, in kernel.families' order) off it."""
    n = marginals.shape[0]
    diagonal = jnp.asarray(kernel.diagonal) @ marginals.T  # (n_matrices, L)
    out = []
    for k, family_ids in enumerate(kernel.matrices):
        M = jnp.zeros((n, n), dtype).at[np.arange(n), np.arange(n)].set(diagonal[k])
        for f in family_ids:
            rows, cols, values = results[f]
            if values:
                M = M.at[np.concatenate(rows), np.concatenate(cols)].set(kernel.families[f].sign
                                                                         * jnp.concatenate(values))
        out.append(M)
    return jnp.stack(out)


def two_point_contract(wplain, fplain, wfamilies, ffamilies, kernel: TwoPointKernel, plain=None):
    """The kernel's matrices (n_matrices, L, L) of <fixed|A_i B_j|walker> / <fixed|walker> for one walker: the
    families' off-diagonal entries (within max_range, zero beyond) and the diagonal weights on the diagonal.
    wplain, fplain: the walker and fixed blocks of the plain layout `plain`: the overlap plan (kernel.plain, the
    uniform layout, by default; or its size-bucketed form)."""
    plain = kernel.plain if plain is None else plain
    if _layout(plain) is not kernel.plain:
        raise ValueError("the plain layout must be the kernel's (or its size-bucketed form)")
    pads = _layout(plain).pads
    right = right_environments(wplain, fplain, plain)
    lefts, marginals = [jnp.ones((1, 1, 1, 1))], []
    for site, parts in enumerate(_parts(wplain, fplain, plain)):
        marginal, left = _plain_step(lefts[-1], right[site + 1], parts, pads[site + 1])
        marginals.append(marginal)
        lefts.append(left)
    overlap = right[0][0, 0, 0, 0]
    results = [_family_values(family, wfamilies[f], ffamilies[f], lefts, right, family_reach(kernel))
               for f, family in enumerate(kernel.families)]
    marginals = jnp.stack(marginals)
    return two_point_matrices(kernel, marginals, results, jnp.result_type(marginals, overlap)) / overlap


DOUBLE_LOCAL = np.array([0.0, 0.0, 0.0, 1.0])  # n_up n_dn on |0>, |up>, |dn>, |up dn>


def hopping_range(h1) -> int:
    """The largest |i - j| with a nonzero h1[i, j] (either spin): the range the two-point energy needs (at least 1).
    A triangular YC cylinder in the ring order has 2 Ly - 1 (the bond (x, 0) -> (x + 1, Ly - 1))."""
    h1 = np.asarray(h1)
    blocks = h1 if h1.ndim == 3 else h1[None]
    i, j = np.nonzero(np.any(blocks != 0, axis=0))
    off = np.abs(i - j)
    return max(1, int(off.max()) if off.size else 1)


def two_point_energy(G, marginals, h_up, h_dn, u, overlap):
    """<fixed|H|walker> / <fixed|walker> of the Hubbard model from the one_body matrices G (2, L, L) =
    <fixed|c+_is c_js|walker> and the marginals (L, 4), both before the overlap division: H = sum_s sum_ij
    h_s[i, j] c+_is c_js + sum_i u_i n_i,up n_i,dn is linear in them, so this is exact when G holds every pair with
    h_s[i, j] != 0 (max_range >= hopping_range(h1))."""
    kinetic = jnp.sum(h_up * G[0]) + jnp.sum(h_dn * G[1])
    return (kinetic + jnp.sum(u * (marginals @ jnp.asarray(DOUBLE_LOCAL)))) / overlap


def two_point_dense(tensors, fixed, kinds):
    """two_point_contract for dense d=4 tensors (the combined walker) against dense bra tensors (all pairs), by
    explicit operator strings: the reference the tests check the blocked kernel with. kinds as make_two_point_kernel."""
    create = [np.zeros((4, 4)), np.zeros((4, 4))]
    for s in (0, 1):
        for p, q, c in CREATE_MOVES[s]:
            create[s][q, p] = c  # <q|c+_s|p>
    parity = np.diag([1.0, -1.0, -1.0, 1.0])
    raise_, lower = np.zeros((4, 4)), np.zeros((4, 4))
    raise_[1, 2] = lower[2, 1] = 1.0
    terms = []  # per matrix: (operator at i, operator at j, string between, diagonal weights)
    for kind in kinds:
        if kind == "one_body":
            terms += [(create[s], create[s].T, parity, w) for s, w in ((0, N_UP_LOCAL), (1, N_DN_LOCAL))]
        elif kind == "spsm":
            terms.append((raise_, lower, np.eye(4), SPSM_LOCAL))
        else:
            raise ValueError(f"unknown two-point observable {kind!r} (one_body, spsm)")
    n = len(tensors)
    right = [jnp.ones((1, 1))]
    for A, B in zip(reversed(tensors), reversed(fixed)):
        right.append(jnp.einsum("apr,bps,rs->ab", A, B, right[-1]))
    right = right[::-1]
    lefts = [jnp.ones((1, 1))]
    for A, B in zip(tensors, fixed):
        lefts.append(jnp.einsum("ab,apr,bps->rs", lefts[-1], A, B))
    site = lambda E, A, B, O: jnp.einsum("ab,apr,qp,bqs->rs", E, A, jnp.asarray(O), B)  # O acts on the walker (ket)
    out = []
    for first, second, string, weights in terms:
        M = []
        for i in range(n):
            row = []
            for j in range(n):
                if i == j:
                    row.append(jnp.einsum("ab,apr,p,bps,rs->", lefts[i], tensors[i], jnp.asarray(weights), fixed[i],
                                          right[i + 1]))
                    continue
                lo, hi = min(i, j), max(i, j)
                # c+_i c_j as local operators (Jordan-Wigner, strings S_k = prod_{l<k} P_l): i < j is
                # (a+_i P_i) P_{i+1..j-1} a_j, i > j is a+_i P_{j+1..i-1} (P_j a_j), P acting after a_j (see one_rdm).
                # S^+_i S^-_j has no strings.
                if i < j:
                    E = site(lefts[lo], tensors[lo], fixed[lo], first @ string if string is parity else first)
                    later = second
                else:
                    E = site(lefts[lo], tensors[lo], fixed[lo], string @ second if string is parity else second)
                    later = first
                for k in range(lo + 1, hi):
                    E = site(E, tensors[k], fixed[k], string)
                E = site(E, tensors[hi], fixed[hi], later)
                row.append(jnp.einsum("rs,rs->", E, right[hi + 1]))
            M.append(jnp.stack(row))
        out.append(jnp.stack(M))
    return jnp.stack(out) / right[0][0, 0]


# ============================================================================
# Pair operators on the walker: <tau| c_u c_v |walker> for bra states tau (trot.meas.mps_pairing)
# ============================================================================

PAIR_SHIFTS = ((0, 0), (-1, 0), (0, -1), (-1, -1))  # walker electrons removed left of the bond: none, up, down, both


class PairKernel(NamedTuple):
    """The static contraction structure of the pair kernel for one walker plan and one pair space (host data).

    A bra state tau (an MPS in the pair space: labelled slots that every term of the pairing observable shares)
    meets the walker with S_b = c_{u s} c_{v s'} (u < v) applied to it. The walker label c of the factorized
    layout is the label of the *original* walker; once c_u has acted (bonds u + 1 .. v) the operated walker has
    one electron fewer of spin s, and tau's label is matched to c + shift. So four layouts (PAIR_SHIFTS): plain
    sweeps with no operator yet, with c_u applied (shift -e_s), and after c_v the right environments (-(1, 1)).
    The operators are insertions between layouts: opening c_u (plain -> shift -e_s) and closing c_v (shift -e_s ->
    shift -(1, 1)); the walker's physical state p is replaced by p - e_s on the bra side.
    """

    n_sites: int
    n_bonds: int
    plain: tuple  # 4 layouts x sites: SitePlan or None where the schedule never uses it
    opening: tuple  # spin s x sites
    closing: tuple  # spin s x sites
    schedule: tuple  # per lower site u: (u, last partner site, ((v, bond index), ...))
    left_stop: int  # plain left environments are needed up to this bond
    right_stop: int  # right environments are needed down to this bond


class PairBlocks(NamedTuple):
    """Per-site gathered blocks, with the structure of a PairKernel's plans (None where the plan is None)."""

    plain: tuple
    opening: tuple
    closing: tuple


def make_pair_kernel(qa, qb, plabels, bonds, opening_moves, closing_moves) -> PairKernel:
    """plabels: the pair space's label arrays per bond (every bra term's slots, by true label); bonds: list of (u, v),
    u < v; opening_moves[s] / closing_moves[s]: the (p_walker, p_fixed, coefficient, True) moves of c_{.. s} acting on
    the walker at the opening / closing site (the coefficient of an opening includes the singlet's sign for s)."""
    n = len(qa) - 1
    layouts = [make_factorized_layout(qa, qb, plabels, shift, allow_empty=True) for shift in PAIR_SHIFTS]
    partners = {}
    for b, (u, v) in enumerate(bonds):
        partners.setdefault(u, []).append((v, b))
    left_stop = max(partners)
    right_stop = min(v for _, v in bonds) + 1
    need_plain = [set(range(left_stop)), set(), set(), set(range(right_stop, n))]
    need_open, need_close, schedule = [set(), set()], [set(), set()], []
    for u, plist in sorted(partners.items()):
        last = max(v for v, _ in plist)
        schedule.append((u, last, tuple(sorted(plist))))
        for s in (0, 1):
            need_open[s].add(u)
            need_plain[1 + s].update(range(u + 1, last))
            need_close[s].update(v for v, _ in plist)

    def pick(plans, needed, what):
        out = []
        for site, sp in enumerate(plans):
            if site in needed and sp is None:
                raise ValueError(f"the pair space and the walker share no path at site {site} ({what})")
            out.append(sp if site in needed else None)
        return tuple(out)

    plain = tuple(pick(layouts[k].sites, need_plain[k], f"plain, shift {PAIR_SHIFTS[k]}") for k in range(4))
    opening = tuple(pick([insertion_site_plan(qa, qb, plabels, layouts[0], layouts[1 + s], site, opening_moves[s])
                          if site in need_open[s] else None for site in range(n)], need_open[s], f"opening {s}")
                    for s in (0, 1))
    closing = tuple(pick([insertion_site_plan(qa, qb, plabels, layouts[1 + s], layouts[3], site, closing_moves[s])
                          if site in need_close[s] else None for site in range(n)], need_close[s], f"closing {s}")
                    for s in (0, 1))
    return PairKernel(n, len(bonds), plain, opening, closing, tuple(schedule), left_stop, right_stop)


def pair_walker_blocks(alpha, beta, kernel: PairKernel) -> PairBlocks:
    """The walker channels' gathered (alpha, beta) blocks of every plan the schedule uses."""
    def gather(plans):
        return tuple(None if sp is None else (_gather_flat(alpha[site], sp.gather_a, 3),
                                              _gather_flat(beta[site], sp.gather_b, 3))
                     for site, sp in enumerate(plans))
    return PairBlocks(tuple(gather(p) for p in kernel.plain), tuple(gather(p) for p in kernel.opening),
                      tuple(gather(p) for p in kernel.closing))


def pair_fixed_blocks(kernel: PairKernel, trial, slot_to_trial, phys_src, phys_sign) -> PairBlocks:
    """The bra term's blocks of every plan the schedule uses, gathered from the dense trial tensors.

    The term is the trial with a physical remap and sign per site (phys_src[site, p] is the trial's physical state
    that the term's local operator sends to p, phys_sign[site, p] the matrix element, zero if there is none), on a
    slot space shared by all terms: slot_to_trial[bond][slot] is the trial's bond index of that slot for this term,
    the trial's bond dimension (the zero fill) if the slot is unused. All plans of one bond share the slots."""
    def gather(plans):
        return tuple(None if sp is None else _pair_block(sp, site, trial, slot_to_trial, phys_src, phys_sign)
                     for site, sp in enumerate(plans))
    return PairBlocks(tuple(gather(p) for p in kernel.plain), tuple(gather(p) for p in kernel.opening),
                      tuple(gather(p) for p in kernel.closing))


def _pair_block(sp, site, trial, slot_to_trial, phys_src, phys_sign):
    """The (T, Pt, Pt') blocks of one plan of a bra term (see pair_fixed_blocks)."""
    rows = slot_to_trial[site][sp.fixed_rows]
    cols = slot_to_trial[site + 1][sp.fixed_cols]
    src, sign = phys_src[site][sp.physical], phys_sign[site][sp.physical]
    blocks = jnp.asarray(trial[site]).at[rows[:, :, None], src[:, None, None], cols[:, None, :]].get(
        mode="fill", fill_value=0.0)
    return blocks * sign[:, None, None]


def pair_term_values(kernel: PairKernel, wblocks: PairBlocks, fblocks: PairBlocks):
    """<tau| S_b |walker> (before dividing by <T|walker>) for every walker bond b = (u, v), one walker and one bra
    term tau; S_b = sum_s sign_s c_{u s} c_{v, 1-s}. Returns (n_bonds,).

    One right sweep (shift -(1, 1)) stores R[bond]; one plain left sweep gives the environment E[u] at every lower
    site. For every lower site u and spin s the member "c_u applied" opens at u from E[u], moves through the
    sites to the last partner in the shift -e_s layout and closes with c_v at each partner v against R[v + 1]."""
    n = kernel.n_sites

    right = {n: jnp.ones((1, 1, 1, 1))}
    for site in range(n - 1, kernel.right_stop - 1, -1):
        sp = kernel.plain[3][site]
        (Wa, Wb), F = wblocks.plain[3][site], fblocks.plain[3][site]
        Y = _legs(right[site + 1][sp.dst], (Wa, Wb, F), sp.right_order, False) * sp.sign
        right[site] = _reduce(Y, sp.outof)

    def move(env, plans, wfam, ffam, site):
        sp = plans[site]
        (Wa, Wb), F = wfam[site], ffam[site]
        return sp, _legs(env[sp.src], (Wa, Wb, F), sp.left_order, True) * sp.sign

    left = {0: jnp.ones((1, 1, 1, 1))}
    for site in range(kernel.left_stop):
        sp, Y = move(left[site], kernel.plain[0], wblocks.plain[0], fblocks.plain[0], site)
        left[site + 1] = _reduce(Y, sp.into)

    values = [jnp.zeros(()) for _ in range(kernel.n_bonds)]
    for u, last, partners in kernel.schedule:
        closes = dict(partners)
        for s in (0, 1):
            sp, Y = move(left[u], kernel.opening[s], wblocks.opening[s], fblocks.opening[s], u)
            member = _reduce(Y, sp.into)
            for site in range(u + 1, last + 1):
                if site in closes:
                    sp, Y = move(member, kernel.closing[s], wblocks.closing[s], fblocks.closing[s], site)
                    values[closes[site]] = values[closes[site]] + jnp.sum(Y * right[site + 1][sp.dst])
                if site < last:
                    sp, Y = move(member, kernel.plain[1 + s], wblocks.plain[1 + s], fblocks.plain[1 + s], site)
                    member = _reduce(Y, sp.into)
    return jnp.stack(values)


# Windowed pair kernel: a bra term differs from the trial only inside its bond's window, so the contractions outside
# the windows are shared by all terms.

class PairWindows(NamedTuple):
    """The static structure of the windowed pair kernel (host data; pair_window_values).

    The bra term c_{p s} c_{q, 1-s}|T> of the bond (p, q) is, on the pair space, the trial with nothing removed left
    of p and the trial with both electrons removed right of q: only its window [p, q] (the operators and the
    Jordan-Wigner string between them) is its own. The plans are those of PairKernel (four layouts, the insertions
    c_u and c_v), here for every site, so that the shared contractions can run in both directions.
    """

    n_sites: int
    bonds: tuple  # walker bonds (u, v), u < v
    plain: tuple  # 4 layouts x sites: SitePlan, None where the layout shares no label
    opening: tuple  # spin s x sites: c_{u s} at every lower site u of a walker bond, else None
    closing: tuple  # spin s x sites: c_{v, 1-s} at every upper site v
    lower: tuple  # (u, ((v, b), ...)) for every lower site u, increasing
    upper: tuple  # (v, ((u, b), ...)) for every upper site v, increasing
    windows: tuple  # (p, q) of every bra bond, in the order of the bra terms (spins 0 and 1 of each bond)


def make_pair_windows(qa, qb, plabels, bonds, windows, opening_moves, closing_moves) -> PairWindows:
    """As make_pair_kernel, with windows: the bonds (p, q) of the bra terms, two terms (spins 0, 1) per bond."""
    if not windows:
        raise ValueError("the pairing observable has no bra term")
    n = len(qa) - 1
    layouts = [make_factorized_layout(qa, qb, plabels, shift, allow_empty=True) for shift in PAIR_SHIFTS]
    lower, upper = {}, {}
    for b, (u, v) in enumerate(bonds):
        lower.setdefault(u, []).append((v, b))
        upper.setdefault(v, []).append((u, b))
    opening = tuple(tuple(insertion_site_plan(qa, qb, plabels, layouts[0], layouts[1 + s], site, opening_moves[s])
                          if site in lower else None for site in range(n)) for s in (0, 1))
    closing = tuple(tuple(insertion_site_plan(qa, qb, plabels, layouts[1 + s], layouts[3], site, closing_moves[s])
                          if site in upper else None for site in range(n)) for s in (0, 1))
    return PairWindows(n, tuple((int(u), int(v)) for u, v in bonds), tuple(layout.sites for layout in layouts),
                       opening, closing, tuple((u, tuple(sorted(p))) for u, p in sorted(lower.items())),
                       tuple((v, tuple(sorted(p))) for v, p in sorted(upper.items())),
                       tuple((int(p), int(q)) for p, q in windows))


def _pair_plan(kernel, family, k, site):
    sp = getattr(kernel, family)[k][site]
    if sp is None:
        raise ValueError(f"the pair space and the walker share no path at site {site} ({family} {k})")
    return sp


def _env_step(env, plan, forward=True):
    """Carry an environment over the plan's site: left to right (bond site -> site + 1) or right to left."""
    sp, (Wa, Wb), F = plan
    if forward:
        return _reduce(_legs(env[sp.src], (Wa, Wb, F), sp.left_order, True) * sp.sign, sp.into)
    return _reduce(_legs(env[sp.dst], (Wa, Wb, F), sp.right_order, False) * sp.sign, sp.outof)


def _env_close(env, plan, right):
    """A left environment carried over the plan's site and contracted with the right environment after it."""
    sp, (Wa, Wb), F = plan
    return jnp.sum(_legs(env[sp.src], (Wa, Wb, F), sp.left_order, True) * sp.sign * right[sp.dst])


def _push(stack, ids, new):
    """Append the environments new {walker bond: env} to a stack of environments of one bond."""
    if not new:
        return stack, ids
    keys = tuple(sorted(new))
    add = jnp.stack([new[b] for b in keys])
    return (add, keys) if stack is None else (jnp.concatenate((stack, add)), ids + keys)


def pair_window_values(kernel: PairWindows, wblocks: PairBlocks, trial, plain_maps, both_maps, window_maps):
    """<tau_t| S_b |walker> (before dividing by <T|walker>) for every bra term t and walker bond b of one walker:
    (n_terms, n_bonds), the terms in the order of kernel.windows (spins 0 and 1 of each bond).

    maps: (slot_to_trial per bond, phys_src (L, 4), phys_sign (L, 4)) as in pair_fixed_blocks; plain_maps / both_maps
    the trial on the pair space with nothing / both electrons removed, window_maps[i] the two terms of bra bond i (a
    leading axis 2 on every array; the window is evaluated for both at once). With Kl = max p and Kr = min q + 1:
      right of the windows, against both_maps down to bond Kr: the right environments R (shift -(1, 1)), the members
        "c_v applied" of every upper site v carried left (shift -e_s), and per bond the stack of the walker bonds
        that lie right of it (shift 0) -- the walker bonds right of a window;
      left of the windows, against plain_maps, one sweep up to bond Kl: the plain environment E, the members "c_u
        applied" of every lower site u (shift -e_s) and the stack of the walker bonds that lie left of the bond
        (shift -(1, 1)). A window (p, q) is evaluated when the sweep is at bond p.
    Only the window's sites are contracted with the term's own blocks: E and R through it, and the walker bonds that
    cross it (c_u before or inside, c_v inside or after) meet the shared objects at its edges. Every (b, t) pair is
    counted once: b left of the window (v < p), right of it (u > q), or crossing it.
    """
    n, bonds = kernel.n_sites, kernel.bonds
    lower = dict(kernel.lower)
    last = {u: max(v for v, _ in partners) for u, partners in kernel.lower}
    first = {v: min(u for u, _ in partners) for v, partners in kernel.upper}
    Kl = max(p for p, _ in kernel.windows)
    Kr = min(q for _, q in kernel.windows) + 1
    one = jnp.ones((1, 1, 1, 1))

    def plans(maps):
        """(plan, walker blocks, fixed blocks) of (family, layout or spin, site) for one bra MPS, gathered once."""
        cache = {}

        def at(family, k, site):
            if (family, k, site) not in cache:
                sp = _pair_plan(kernel, family, k, site)
                cache[family, k, site] = (sp, getattr(wblocks, family)[k][site],
                                          _pair_block(sp, site, trial, *maps))
            return cache[family, k, site]
        return at

    # Right of the windows: the trial with both electrons removed
    at = plans(both_maps)
    right = {n: one}
    for site in range(n - 1, Kr - 1, -1):
        right[site] = _env_step(right[site + 1], at("plain", 3, site), False)
    applied_v, right_of = {}, {}  # (v, s) -> {bond: env}; walker bond -> env at bond u (c_u and c_v applied)
    for v, partners in kernel.upper:
        if v < Kr:
            continue
        stop = max(first[v] + 1, Kr)
        for s in (0, 1):
            track = {v: _env_step(right[v + 1], at("closing", s, v), False)}
            for bond in range(v, stop - 1, -1):
                for u, b in partners:
                    if u == bond - 1 and u >= Kr:
                        env = _env_step(track[bond], at("opening", s, u), False)
                        right_of[b] = right_of[b] + env if b in right_of else env
                if bond > stop:
                    track[bond - 1] = _env_step(track[bond], at("plain", 1 + s, bond - 1), False)
            applied_v[v, s] = track
    right_stacks, stack, ids = {}, None, ()  # bond -> (stack of the walker bonds right of it, their indices)
    for site in range(n - 1, Kr - 1, -1):
        if stack is not None:
            plan = at("plain", 0, site)
            stack = jax.vmap(lambda env: _env_step(env, plan, False))(stack)
        stack, ids = _push(stack, ids, {b: env for b, env in right_of.items() if bonds[b][0] == site})
        if stack is not None:
            right_stacks[site] = (stack, ids)

    def window(p, q, env_p, applied_p, left_p, slots, src, sign):
        """The values of one bra term (one spin of the bond (p, q)), the left objects at bond p given."""
        at_w = plans((slots, src, sign))
        held = dict(applied_p)  # (u, s) -> env: the members c_u applied before p whose c_v is at p or later
        opens = [u for u in range(p, q + 1) if u in lower]
        closes = ({v for u, _ in held for v, _ in lower[u] if p <= v <= q}
                  | {v for u in opens for v, _ in lower[u] if v <= q})
        top = q + 1 if q + 1 in right_stacks else max(opens, default=p)
        bottom = p if left_p is not None else min((v + 1 for v in closes), default=q + 1)
        E = {p: env_p}
        for site in range(p, top):
            E[site + 1] = _env_step(E[site], at_w("plain", 0, site))
        R = {q + 1: right[q + 1]}
        for site in range(q, bottom - 1, -1):
            R[site] = _env_step(R[site + 1], at_w("plain", 3, site), False)
        index, values = [], []
        if left_p is not None:  # walker bonds left of the window
            index += left_p[1]
            values.append(jnp.tensordot(left_p[0], R[p], axes=R[p].ndim))
        if q + 1 in right_stacks:  # right of it
            stack_r, ids_r = right_stacks[q + 1]
            index += ids_r
            values.append(jnp.tensordot(stack_r, E[q + 1], axes=E[q + 1].ndim))
        for site in range(p, q + 1):  # crossing it
            moved = {}
            for (u, s), env in held.items():
                for v, b in lower[u]:
                    if v == site:
                        index.append(b)
                        values.append(_env_close(env, at_w("closing", s, site), R[site + 1])[None])
                if last[u] > site:
                    moved[u, s] = _env_step(env, at_w("plain", 1 + s, site))
            if site in lower:
                for s in (0, 1):
                    moved[site, s] = _env_step(E[site], at_w("opening", s, site))
            held = moved
        for (u, s), env in held.items():  # c_v after the window: the right members close them
            for v, b in lower[u]:
                if v > q:
                    index.append(b)
                    values.append(jnp.sum(env * applied_v[v, s][q + 1])[None])
        out = jnp.zeros(len(bonds))
        return out.at[np.asarray(index, int)].add(jnp.concatenate(values)) if index else out

    # Left of the windows: the plain trial, one sweep; each window when the sweep reaches its p
    at = plans(plain_maps)
    starts = {}
    for i, (p, _) in enumerate(kernel.windows):
        starts.setdefault(p, []).append(i)
    rows = [None] * len(kernel.windows)
    env, applied, stack, ids = one, {}, None, ()  # at bond k: E, members {(u, s): env}, left stack
    for k in range(Kl + 1):
        for i in starts.get(k, ()):
            p, q = kernel.windows[i]
            rows[i] = jax.vmap(partial(window, p, q, env, applied, None if stack is None else (stack, ids)))(
                *window_maps[i])
        if k == Kl:
            break
        closed, moved = {}, {}
        for (u, s), member in applied.items():
            for v, b in lower[u]:
                if v == k:
                    x = _env_step(member, at("closing", s, k))
                    closed[b] = closed[b] + x if b in closed else x
            if last[u] > k:
                moved[u, s] = _env_step(member, at("plain", 1 + s, k))
        if k in lower:
            for s in (0, 1):
                moved[k, s] = _env_step(env, at("opening", s, k))
        if stack is not None:
            plan = at("plain", 3, k)
            stack = jax.vmap(lambda e: _env_step(e, plan))(stack)
        stack, ids = _push(stack, ids, closed)
        env, applied = _env_step(env, at("plain", 0, k)), moved
    return jnp.concatenate(rows)


# ============================================================================
# Walker ops against a fixed trial
# ============================================================================

class DeviceData(NamedTuple):
    """Everything large the jitted code reads, passed as arguments (not constants). trot.prop.mps_cpmc assembles it
    from meas_ctx (trial and H|trial> blocks) and prop_ctx (exp(-dt K/2), HS factors); overlaps and energies leave
    the propagation fields None."""
    trial: tuple  # trial blocks of the overlap plan (plan_blocks): per site, or per site and size class
    htrial: tuple  # per-site blocks of the energy plan, or dense H|trial> for energy="dense"
    dense_trial: tuple  # dense trial tensors, energy="dense" only
    exp_h1_half: jax.Array | None
    hs: jax.Array | None


class Kernels(NamedTuple):
    """The batched engine for one walker plan and one trial / H|trial> labelling (make_kernels)."""
    converter: Converter
    overlap_plan: ContractionPlan | BucketedPlan  # the trial's (overlap_plan_for): its blocks come with the DeviceData
    energy_plan: BucketedPlan | ContractionPlan | None  # the size-bucketed layout of H|trial> (energy_plan_for)
    energy_kind: str
    batch_qr: Callable  # (n, L, N) -> Q, det R
    overlaps: Callable  # (ca, cb, data) -> overlaps of a walker batch
    energies: Callable  # (ca, cb, data) -> local energies of a walker batch
    step_batch: Callable  # (ca, cb, randoms, sweep, data, weight_floor) -> see make_kernels
    probe: Callable  # (ca, cb, data) for one walker -> dict with MPS, gauges, overlap, energy
    overlap_one: Callable  # (ca, cb, data) -> <trial|walker> of one walker
    energy_one: Callable  # (ca, cb, data) -> local energy of one walker
    jit_probe: Callable  # jax.jit(probe), compiled once per kernels
    # step_batch in two (make_half_step with CONVERT_ONCE): (ca, cb) -> (walker blocks, prefactor), and (ca, cb,
    # randoms, walker blocks, prefactor, sweep, data, weight_floor) -> step_batch's output; None: step_batch only
    convert_batch: Callable | None = None
    sweep_batch: Callable | None = None
    # (ca, cb, data) -> (local energies, overlaps <trial|walker>) from one conversion per walker: energies' values and
    # the overlaps with det R and the gauges, as overlaps gives them at this plan's bond (trot.prop.mps_cpmc's
    # reweighted estimator, TROT_MEASURE_REWEIGHT)
    energies_overlaps: Callable | None = None


def make_kernels(converter: Converter, overlap_plan: ContractionPlan | BucketedPlan,
                 energy_plan: BucketedPlan | ContractionPlan | None, energy="blocked",
                 walker_qr="cholesky", two_point: TwoPointKernel | None = None) -> Kernels:
    """Conversion, overlap, local energy and the half-step kernel against a fixed trial whose blocks (and those of
    H|trial>) arrive in the DeviceData argument. energy_plan: the layout of the charge-labelled H|trial> for
    energy="blocked", None for energy="dense" (the d=4 walker against the dense H|trial>, for validation), for
    energy="two_point" (no H|trial>: the one_body TwoPointKernel two_point gives the mixed G within the hopping range,
    and DeviceData.htrial holds (h_up, h_dn, u, the trial's family blocks); two_point_energy) and for energy=None
    (overlaps only: the trial ops)."""
    if energy not in ("blocked", "dense", "two_point", None):
        raise ValueError("energy must be 'blocked', 'dense', 'two_point' or None")
    if energy == "two_point" and (two_point is None or two_point.plain is not _layout(overlap_plan)):
        raise ValueError("energy='two_point' needs the one_body TwoPointKernel of the overlap plan's layout")
    convert = converter.convert
    qa_labels, qb_labels = converter.charges
    batch_qr = make_batch_qr(walker_qr)

    def energy_and_overlap(alpha, beta, data):
        """A converted walker's local energy and its denominator <T|W> (without det R and the gauges)."""
        if energy is None:
            raise ValueError("these kernels measure overlaps only (energy=None)")
        if energy == "dense":
            tensors, _ = combine_channels(alpha, qa_labels, beta, qb_labels)
            overlap = contract_real(tensors, data.dense_trial)
            return contract_real(tensors, data.htrial) / overlap, overlap
        if energy == "two_point":
            h_up, h_dn, u, fixed = data.htrial
            wplain = walker_blocks(alpha, beta, overlap_plan)
            right = right_environments(wplain, data.trial, overlap_plan)
            families = [(f, wb, fb, family_reach(two_point)) for f, wb, fb in
                        zip(two_point.families, two_point_walker_blocks(alpha, beta, two_point), fixed)]
            marginals, _, results = sector_sweep(wplain, data.trial, overlap_plan, right, families)
            overlap = right[0][0, 0, 0, 0]
            G = two_point_matrices(two_point, marginals, results, jnp.result_type(marginals, overlap))
            return two_point_energy(G, marginals, h_up, h_dn, u, overlap), overlap
        numerator = energy_numerator(alpha, beta, data.htrial, energy_plan)
        denominator = left_contract(walker_blocks(alpha, beta, overlap_plan), data.trial, overlap_plan)
        return numerator / denominator, denominator

    def local_energy(alpha, beta, data):
        return energy_and_overlap(alpha, beta, data)[0]

    def overlaps(ca, cb, data):
        qa, da = batch_qr(ca)
        qb, db = batch_qr(cb)

        def one(qa1, qb1):
            alpha, beta, (ga, gb) = convert(qa1, qb1)
            return ga * gb * left_contract(walker_blocks(alpha, beta, overlap_plan), data.trial, overlap_plan)
        return da * db * jax.vmap(one)(qa, qb)

    def energies(ca, cb, data):
        qa, _ = batch_qr(ca)
        qb, _ = batch_qr(cb)

        def one(qa1, qb1):
            alpha, beta, _ = convert(qa1, qb1)
            return local_energy(alpha, beta, data)
        return jax.vmap(one)(qa, qb)

    def energies_overlaps(ca, cb, data):
        """energies and the overlaps (as overlaps computes them) from the same conversion."""
        qa, da = batch_qr(ca)
        qb, db = batch_qr(cb)

        def one(qa1, qb1):
            alpha, beta, (ga, gb) = convert(qa1, qb1)
            e, overlap = energy_and_overlap(alpha, beta, data)
            return e, ga * gb * overlap
        e, overlap = jax.vmap(one)(qa, qb)
        return e, da * db * overlap

    def step_batch(ca, cb, randoms, sweep, data, weight_floor):
        """One conversion per walker, right environments and the overlap; with
        sweep (a traced or Python bool) also the HS field sweep. Returns walkers,
        overlap before and after the fields, weight factor and node count."""
        qa, da = batch_qr(ca)
        qb, db = batch_qr(cb)

        def one(qa1, qb1):
            alpha, beta, (ga, gb) = convert(qa1, qb1)
            wb = walker_blocks(alpha, beta, overlap_plan)
            return wb, right_environments(wb, data.trial, overlap_plan), ga * gb
        wb, right, gauge = jax.vmap(one)(qa, qb)
        prefactor = da * db * gauge
        now = prefactor * right[0][:, 0, 0, 0, 0]
        return fields(ca, cb, randoms, wb, prefactor, right, now, sweep, data, weight_floor)

    def fields(ca, cb, randoms, wb, prefactor, right, now, sweep, data, weight_floor):
        """step_batch's end: with sweep the HS field sweep, without it the walkers as they are."""
        def with_fields():
            sweep_one = partial(field_sweep, hs=data.hs, weight_floor=weight_floor,
                                fixed_blocks=data.trial, plan=overlap_plan)
            return jax.vmap(sweep_one)(ca, cb, randoms, wb, prefactor, right, now)

        def without():  # the weight factor is real also when the overlaps are complex
            return ca, cb, now, jnp.ones(now.shape, jnp.real(now).dtype), jnp.zeros(now.shape, jnp.int64)

        if isinstance(sweep, bool):
            ca2, cb2, after, factor, nodes = with_fields() if sweep else without()
        else:
            ca2, cb2, after, factor, nodes = lax.cond(sweep, with_fields, without)
        return ca2, cb2, now, after, factor, nodes

    def convert_batch(ca, cb):
        """step_batch's conversion alone, for all walkers at once (make_half_step with CONVERT_ONCE): the walker
        blocks of the overlap layout and the prefactor det(R_a) det(R_b) g_a g_b."""
        qa, da = batch_qr(ca)
        qb, db = batch_qr(cb)

        def one(qa1, qb1):
            alpha, beta, (ga, gb) = convert(qa1, qb1)
            return walker_blocks(alpha, beta, overlap_plan), ga * gb
        wb, gauge = jax.vmap(one)(qa, qb)
        return wb, da * db * gauge

    def sweep_batch(ca, cb, randoms, wb, prefactor, sweep, data, weight_floor):
        """step_batch after convert_batch, for a chunk of walkers: right environments, the overlap, the fields."""
        right = jax.vmap(lambda w: right_environments(w, data.trial, overlap_plan))(wb)
        now = prefactor * right[0][:, 0, 0, 0, 0]
        return fields(ca, cb, randoms, wb, prefactor, right, now, sweep, data, weight_floor)

    def probe(ca, cb, data):
        qa, da = qr_with_det(ca)
        qb, db = qr_with_det(cb)
        alpha, beta, (ga, gb) = convert(qa, qb)
        overlap = da * db * ga * gb * left_contract(walker_blocks(alpha, beta, overlap_plan), data.trial,
                                                    overlap_plan)
        return dict(qa=qa, qb=qb, alpha=alpha, beta=beta, gauges=(ga, gb), overlap=overlap,
                    energy=None if energy is None else local_energy(alpha, beta, data))

    def overlap_one(ca, cb, data):
        qa, da = qr_with_det(ca)
        qb, db = qr_with_det(cb)
        alpha, beta, (ga, gb) = convert(qa, qb)
        return da * db * ga * gb * left_contract(walker_blocks(alpha, beta, overlap_plan), data.trial, overlap_plan)

    def energy_one(ca, cb, data):
        qa, _ = qr_with_det(ca)
        qb, _ = qr_with_det(cb)
        alpha, beta, _ = convert(qa, qb)
        return local_energy(alpha, beta, data)

    return Kernels(converter, overlap_plan, energy_plan, energy, batch_qr, overlaps, energies, step_batch, probe,
                   overlap_one, energy_one, jax.jit(probe), convert_batch=convert_batch, sweep_batch=sweep_batch,
                   energies_overlaps=energies_overlaps)


# ============================================================================
# The engine of a walker plan (trot.trial.mps.MpsWalkerPlan), cached on the plan
# ============================================================================

def resolve_walker_qr(walker_qr="auto") -> str:
    """"auto": CholeskyQR2 on accelerators, Householder (trot's _qr) on CPU."""
    if walker_qr == "auto":
        return "native" if jax.default_backend() == "cpu" else "cholesky"
    if walker_qr not in ("cholesky", "native"):
        raise ValueError(f"walker_qr must be 'auto', 'cholesky' or 'native', got {walker_qr!r}")
    return walker_qr


def converter_for(plan) -> Converter:
    """The plan's compiled conversion circuit (batched sector factorisations, both spins in one batch when their
    gate sequences match, the plan's sector buckets)."""
    if plan.dense is not None:
        raise ValueError("a dense walker plan has no sector converter (see trot.gmps.dense_engine)")
    converter = plan.caches.get("converter")
    if converter is None:
        (plan_a, plan_b), (bond_a, bond_b) = plan.orbital_plans, plan.bond_plans
        converter = make_converter(plan_a, plan_b, bond_a, bond_b, spin_batch=True,
                                   buckets=tuple(plan.sector_buckets) or None)
        plan.caches["converter"] = converter
    return converter


def layout_for(plan, charges) -> ContractionPlan:
    """The factorized layout pairing the plan's walker channels with an MPS of these (hashable) bond labels."""
    key = ("layout", charges)
    layout = plan.caches.get(key)
    if layout is None:
        layout = make_factorized_layout(*converter_for(plan).charges, charges)
        plan.caches[key] = layout
    return layout


def kernels_for(plan, trial_charges, h_charges=None, energy="blocked", *, pair_support=USE_PLAN_PAIRS) -> Kernels:
    """The plan's kernels for a trial with these bond labels and an H|trial> with h_charges (energy="blocked"; for
    "dense" the dense H|trial> comes with the data, for None there is no energy). A dense walker plan (plan.dense)
    gets trot.gmps.dense_engine's kernels: overlaps and the CPMC step, and with energy="mpo" the local energies through
    the MPO (the MPO's site tensors come with the data as DeviceData.htrial)."""
    if plan.dense is not None:
        if energy not in (None, "mpo"):
            raise ValueError("a dense walker plan measures its energy through the MPO (energy='mpo'), or not at all: "
                             "the stored-H|trial> kernels need a sector measurement plan")
        from trot.gmps import dense_engine  # imports this module

        key = ("dense_kernels", trial_charges, energy, dense_engine.DENSE_LABELS)  # the layout's keys (sector_layout)
        kernels = plan.caches.get(key)
        if kernels is None:
            kernels = dense_engine.make_dense_kernels(plan, overlap_plan_for(plan, trial_charges), energy)
            plan.caches[key] = kernels
        return kernels
    two_point = None
    if energy == "two_point":  # h_charges is the hopping range. Different Hamiltonians can have that same range.
        two_point = two_point_kernel_cached(plan, trial_charges, "one_body", int(h_charges), pair_support=pair_support)
    key = ("kernels", trial_charges, h_charges, energy, bucket_settings(plan), ENERGY_DEDUP,
           None if two_point is None else two_point.pairs)
    kernels = plan.caches.get(key)
    if kernels is None:
        energy_plan = energy_plan_for(plan, h_charges) if energy == "blocked" else None
        kernels = make_kernels(converter_for(plan), overlap_plan_for(plan, trial_charges), energy_plan, energy,
                               resolve_walker_qr(plan.walker_qr), two_point)
        plan.caches[key] = kernels
    return kernels


def conversion_self_check(ops, plans, bonds, probe):
    """Relative error of the device channel MPS against channel_mps_host for one
    walker, per spin: |g_dev <host|dev> - g_host <host|host>| / |g_host <host|host>|."""
    errors = []
    for C, plan, bond, dev, g_dev in zip((probe["qa"], probe["qb"]), plans, bonds,
                                         (probe["alpha"], probe["beta"]), probe["gauges"]):
        host, _, g_host = channel_mps_host(np.asarray(C), plan, bond)
        reference = g_host * mps_overlap_host(host, host)
        g = np.asarray(g_dev).reshape(())[()]  # a complex gauge for complex walkers
        errors.append(float(abs(g * mps_overlap_host(host, dev) - reference) / abs(reference)))
    return errors


# ============================================================================
# Walker chunking
# ============================================================================

def chunked(fn, n_chunks, *args):
    """fn over the leading (walker) axis in n_chunks sequential pieces (lax.map); args may be pytrees of arrays."""
    if n_chunks == 1:
        return fn(*args)
    split = lambda x: x.reshape((n_chunks, x.shape[0] // n_chunks) + x.shape[1:])
    out = lax.map(lambda xs: fn(*xs), tuple(jax.tree_util.tree_map(split, a) for a in args))
    return jax.tree_util.tree_map(lambda y: y.reshape((-1,) + y.shape[2:]), out)


# ============================================================================
# CPMC: half steps, measurement block, driver
# ============================================================================

def spin_propagators(exp_h1_half):
    """(up, down) of exp(-dt K/2): the same matrix twice, or the two blocks of a (2, L, L) per-spin propagator."""
    if exp_h1_half.ndim == 3:
        return exp_h1_half[0], exp_h1_half[1]
    return exp_h1_half, exp_h1_half


# TROT_CONVERT_ONCE=1 (2026-11-17, off by default until tested): with walker chunks (n_chunks > 1), a half step converts
# all walkers in one batch (Kernels.convert_batch) and chunks only the right environments and the field sweep
# (sweep_batch), whose memory is what needs the chunks. The conversion is bound by the latency of its ~5000 dependent
# small operations (YC5x40 at walker bond 16: ~300 ms per call at 40 walkers as at 400), so converting per chunk paid
# that latency once per chunk: the T1024 runs need at least 2 chunks for their right environments (0.27 GB per walker).
# Each walker's conversion does not depend on the batch: the same values. Costs the walker blocks of all walkers at
# once (~14 MB per walker at YC5x40 chi_T 256).
CONVERT_ONCE = os.environ.get("TROT_CONVERT_ONCE", "0") == "1"


def make_half_step(ops: Kernels, params: QmcParams, n_chunks: int):
    """The CPMC step (trot.prop.mps_cpmc) split into its two halves around the one-body
    propagator, with one conversion call site. Even half steps: exp(-dt K/2), the
    overlap ratio, the HS sweep. Odd: exp(-dt K/2), the overlap ratio and the
    population-control shift. The RNG use and the order of trot.prop.cpmc's step.

    data.exp_h1_half is (L, L), or (2, L, L) per spin (a spin-dependent h1, e.g. a threaded spin flux). Complex
    walkers (complex h1 or trial) keep complex overlaps; their weights take the phaseless factor (constrain_ratio)."""
    floor, cap = float(params.weight_floor), float(params.weight_cap)
    damping, dt = float(params.pop_control_damping), float(params.dt)
    once = CONVERT_ONCE and n_chunks > 1 and ops.convert_batch is not None

    def step(wu, wd, randoms, even, data):
        if once:  # one conversion of all walkers, the environments and fields in chunks
            wb, prefactor = ops.convert_batch(wu, wd)
            return chunked(lambda a, b, r, w, p: ops.sweep_batch(a, b, r, w, p, even, data, floor), n_chunks,
                           wu, wd, randoms, wb, prefactor)
        return chunked(lambda a, b, r: ops.step_batch(a, b, r, even, data, floor), n_chunks, wu, wd, randoms)

    def half_step(state: PropState, index, data: DeviceData) -> PropState:
        even = index % 2 == 0
        nw, L = state.walkers[0].shape[:2]
        key, subkey = jax.random.split(state.rng_key)
        randoms = jax.random.uniform(subkey, (nw, L))
        key = jnp.where(even, key, state.rng_key)
        exp_up, exp_dn = spin_propagators(data.exp_h1_half)
        wu = exp_up @ state.walkers[0]
        wd = exp_dn @ state.walkers[1]
        ca, cb, now, after, factor, node_step = step(wu, wd, randoms, even, data)

        ratio = constrain_ratio(now / state.overlaps, floor)
        nodes = jnp.sum(ratio <= 0.0, dtype=jnp.int64) + jnp.sum(node_step, dtype=jnp.int64)
        weights = state.weights * ratio
        weights = jnp.where(weights > cap, 0.0, weights) * factor
        # a field-sweep factor that is not finite (a walker without overlap: its proposals' marginal is 0/0) kills the
        # walker too; 0 * NaN must not reach the population-control mean below
        finite = jnp.isfinite(weights)
        nodes = nodes + jnp.sum(~finite, dtype=jnp.int64)
        weights = jnp.where(finite, weights, 0.0)

        shifted = weights * jnp.exp(dt * state.pop_control_ene_shift)
        shifted = jnp.where(shifted > cap, 0.0, shifted)
        average = jnp.clip(jnp.mean(shifted), min=1.0e-300)
        shift = state.e_estimate - damping * jnp.log(average) / dt
        return PropState((ca, cb), jnp.where(even, weights, shifted), after, key,
                         jnp.where(even, state.pop_control_ene_shift, shift), state.e_estimate,
                         state.node_encounters + nodes)

    return half_step


# ============================================================================
# Helpers shared with the trot ops (trot.trial.mps, trot.meas.mps, trot.prop.mps_cpmc)
# ============================================================================

def divisor_at_least(n, k) -> int:
    """The smallest divisor of n that is >= k (chunked needs equal chunks; trot's chunk search may pick any k)."""
    for d in range(max(1, int(k)), n + 1):
        if n % d == 0:
            return d
    return n


MEASURE_CHUNK = int(os.environ.get("TROT_MEASURE_CHUNK", 20))  # walkers per chunk of the energy and observables


def measure_chunks(n, n_chunks) -> int:
    """Chunks for the energy and observable measurements of n walkers: at least n_chunks, and at most MEASURE_CHUNK
    walkers each (20, or the environment variable TROT_MEASURE_CHUNK). Their cost is linear in the walkers (no gain
    from batching: the doped 6x6 energy took 1.7 / 3.3 / 6.6 s for 100 / 200 / 400 walkers) while their
    contraction blocks grow with the chunk: about 13 GB of energy intermediates at 400 walkers, and the szsz
    observable's stack of environments, which at 100 walkers made XLA report that the block needs 70 GB (it cannot
    go below 40 GB by rematerialization). The steps, unlike these, gain from larger batches."""
    return divisor_at_least(n, max(int(n_chunks), -(-n // MEASURE_CHUNK)))


# walkers per conversion chunk of a fused measurement before its measurement chunks (0: each measurement chunk
# converts its own walkers), and an optimization barrier between conversion and measurement (trot.meas.mps.FusedMeasurement).
# Both on by default since 2026-10-29, from the 8x8 chi_T 2048 A/B of 200 walkers in chunks of 2 (jobs 7364939-41): the
# barrier 955 -> 929 s with bitwise the same values, converting first in chunks of 200 929 -> 764 s with local energies
# within 1.2e-6 relative of the per-chunk conversion (worst walker; median 1.6e-11), which the user accepted.
MEASURE_CONVERT_CHUNK = int(os.environ.get("TROT_MEASURE_CONVERT_CHUNK", 200))
MEASURE_BARRIER = os.environ.get("TROT_MEASURE_BARRIER", "1") == "1"


def convert_chunks(n) -> int:
    """Chunks of the walker conversion of a fused measurement of n walkers: at most MEASURE_CONVERT_CHUNK walkers each
    (200, or the environment variable TROT_MEASURE_CONVERT_CHUNK; it must be positive)."""
    return divisor_at_least(n, -(-n // MEASURE_CONVERT_CHUNK))


# TROT_MEASURE_CONVERT_GROUP = K > 0 (2026-11-16, off by default; with TROT_MEASURE_CONVERT_CHUNK=0): a fused
# measurement converts its walkers in groups of at most K, each group then measured in its measurement chunks. The
# conversion's factorisations then take K walkers per launch instead of a measurement chunk's few, while only one
# group's converted walkers are on the device (TROT_MEASURE_CONVERT_CHUNK converts all walkers first: the 400 YC3x40
# walkers at bond 64 asked for an 83 GiB buffer, jobs 7481384/7481736). At the measurement's bond 64 on YC3x40 a
# measurement chunk of 25 walkers left the conversion's largest sectors (one thread block each) at ~314 us per op
# (trace 7466309), and YC5's chunks are smaller still. The same values: each walker's conversion does not depend on
# the batch.
MEASURE_CONVERT_GROUP = int(os.environ.get("TROT_MEASURE_CONVERT_GROUP", 0))


def convert_groups(n, n_chunks) -> int:
    """Groups of a grouped conversion (MEASURE_CONVERT_GROUP) of n walkers measured in n_chunks chunks: the fewest
    groups that divide n_chunks with at most MEASURE_CONVERT_GROUP walkers each (n_chunks: no grouping)."""
    for g in range(1, n_chunks + 1):
        if n_chunks % g == 0 and n // g <= MEASURE_CONVERT_GROUP:
            return g
    return n_chunks
