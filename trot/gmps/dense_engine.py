"""CPMC half step with dense walker legs: the walker channels are converted at a fixed bond chi, each walker keeping its
own states (trot.gmps.dense_conversion), and contracted with the trial without any walker sector layout.

The sector engine (trot.gmps.engine) freezes the number of states each electron-number sector keeps at every gate, so
that the walker bonds, the factorized layouts and the contraction blocks are static. Here the static thing is the bond
size chi alone; the walker's bond labels are data (the beta channel's, for the fermionic sign) and the walker enters the
contractions as dense tensors.

Environments are (a, b, t): the alpha and beta bonds of the walker and the trial's bond. A site is applied as GEMMs
with the trial (E (ab, t) times T (t, (p, t')), the walkers batched into the rows), then the alpha tensor, then the
beta tensor dressed with the sign (-1)^(n_alpha N_beta) of combine_channels (N_beta, the beta electrons to the left of
the site, is the label of the beta bond index, rounded from the converter's charges). The trial's side is static, so it
keeps its particle-number structure (DenseSpec.trial):
  "sector"  (sector_layout) each trial bond's reached states sorted by particle number, so every sector is a contiguous
            slice of the environment's t index, and the unreached ones dropped (their environment entries are exactly
            zero). T[t, p, t'] vanishes unless N(t') = N(t) + n(p), so a site is one GEMM per left sector N with the
            blocks of all four physical states side by side (sector_trial_blocks; the right environments likewise per
            right sector): about 1 / n_sectors of the full matrices' multiply-adds.
  "dense"   the full trial matrices (engine.dense_trial_blocks): one GEMM per site, zeros multiplying zeros.
A trial with (N_up, N_dn) bond labels (an unrotated SZ trial, or an SU(2) singlet converted to SZ:
dmrg_trial_su2_block2.py) is blocked on both labels by default (TROT_DENSE_LABELS=pair, sector_layout): the sector of
(N_up, N_dn) is a contiguous slice keyed N_up stride + N_dn, the four physical states go to (N_up + n_up(p), N_dn +
n_dn(p)), and the walker's environment rows (a, b) meet only the sector of their own pair (n_a, n_b) (keyed_labels),
not every pair with the same sum. A spin-rotated trial has N labels alone and stays blocked on N.
The overlap, the right environments and the HS field sweep (engine.field_sweep) follow the sector engine's structure and
semantics, and the plan is used through the same Kernels interface (engine.kernels_for), so trot's step, block and
driver run on it unchanged. Local energies and observables are not available here: they come from a sector measurement
plan (QmcParamsMps.measure_channel_chi), which a dense plan requires.
"""
from __future__ import annotations

import os
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from trot.gmps import engine, grouped_gemm
from trot.gmps.dense_conversion import make_dense_converter
from trot.gmps.utils import label_array
from trot.walkers import _qr as qr_with_det

N_PHYSICAL = (0, 1, 1, 2)  # electrons of the local states p = n_alpha + 2 n_beta

# How a trial with (N_up, N_dn) bond labels is blocked (sector_layout, read when a layout is made): "pair" (the default
# since 2026-11-19) on both labels, each sector keyed N_up stride + N_dn; "number" on N = N_up + N_dn alone (the layout
# before, every (N_up, N_dn) of one N in one sector). A trial with particle-number labels alone (spin-rotated, used as
# it is) has number keys either way. The same products in both: pair only skips the rows and columns whose labels
# cannot match (exact zeros), so the energies agree to rounding.
DENSE_LABELS = os.environ.get("TROT_DENSE_LABELS", "pair")
DENSE_LABEL_MODES = ("pair", "number")
# stride = the largest N_dn label + PAIR_MARGIN: a row's key n_a stride + n_b + its MPO channel's offset (N_dn changes
# by at most 1 per channel, 2 allowed) never equals another (N_up, N_dn)'s key
PAIR_MARGIN = 3


# ============================================================================
# The trial in particle-number sectors
# ============================================================================

def label_stride(charges, mode=None) -> int:
    """The alpha stride of the sector keys of a trial with these bond labels: 1 (keys N = N_up + N_dn: labels of N
    alone, or mode "number") or, for (N_up, N_dn) labels in mode "pair", max N_dn + PAIR_MARGIN (keys N_up stride +
    N_dn). mode: DENSE_LABELS by default."""
    mode = DENSE_LABELS if mode is None else mode
    if mode not in DENSE_LABEL_MODES:
        raise ValueError(f"TROT_DENSE_LABELS must be one of {DENSE_LABEL_MODES}, not {mode!r}")
    qs = [label_array(q) for q in charges]
    if mode == "number" or any(q.shape[1] != 2 for q in qs):
        return 1
    return int(max(q[:, 1].max(initial=0) for q in qs)) + PAIR_MARGIN


def keyed_labels(labels, layout):
    """The walker's bond labels (dense_converter(plan, labelled=True): alpha per bond, beta per bond) as the grouped
    kernels read them: the alpha labels times the layout's stride, the beta ones as they are, so that a row (a, b)'s
    key n_a stride + n_b (plus an MPO channel's offset) is the key of the trial sector it can meet. Unchanged for
    number keys (stride 1), without labels or without a sector layout."""
    stride = getattr(layout, "stride", 1)
    if labels is None or stride == 1:
        return labels
    return [q * stride for q in labels[0]], labels[1]


def label_bound(layout, n_sites) -> int:
    """A bound on the keys n_a stride + n_b of the walker's rows (the fused kernel's label groups): 2 L + 1 for number
    keys (labels count electrons), (max N_up + 1) stride for pair keys."""
    groups = getattr(layout, "groups", 0)
    return int(groups) if getattr(layout, "stride", 1) > 1 else 2 * int(n_sites) + 1

class SiteLayout(NamedTuple):
    """One site's trial blocks. forward: per left sector with a target, (start, stop, cols) with cols the
    (p, right sector, column offset, width) of each physical state's block in that sector's matrix; backward: the same
    per right sector, cols naming left sectors. left_widths / right_widths: the sectors' sizes."""
    forward: tuple
    backward: tuple
    left_widths: tuple
    right_widths: tuple


class SectorLayout(NamedTuple):
    """The trial bonds' order and sectors: orders[k] the reached states of bond k sorted by their key (the
    environments' t index), sectors[k] its (key, start, stop) slices; sites[i] the SiteLayout of site i; stats for the
    diagnostics. stride: the keys' alpha stride (label_stride; 1: the key is N, else N_up stride + N_dn); groups: with
    pair keys the bound on the walker rows' keys (label_bound)."""
    orders: tuple
    sectors: tuple
    sites: tuple
    stats: dict
    stride: int = 1
    groups: int = 0


def physical_keys(stride=1) -> np.ndarray:
    """The key each local state p = n_alpha + 2 n_beta adds: n_alpha stride + n_beta (N_PHYSICAL for stride 1)."""
    return grouped_gemm.physical_keys(stride)


def sector_layout(charges, mode=None) -> SectorLayout:
    """The SectorLayout of a trial with these bond labels ((N_up, N_dn) pairs or N; negative entries mark unreached
    states, dropped), its sectors keyed by N or, for (N_up, N_dn) labels in mode "pair" (DENSE_LABELS by default), by
    N_up stride + N_dn (label_stride)."""
    stride = label_stride(charges, mode)
    shift = physical_keys(stride)
    orders, sectors = [], []
    up_max = 0
    for q in charges:
        q = label_array(q)
        n = q.sum(axis=1) if stride == 1 else q[:, 0] * stride + q[:, 1]
        reached = np.flatnonzero(np.all(q >= 0, axis=1))
        if stride > 1 and len(reached):
            up_max = max(up_max, int(q[reached, 0].max()))
        order = reached[np.argsort(n[reached], kind="stable")]
        values = n[order]
        bounds = []
        for N in np.unique(values):
            where = np.flatnonzero(values == N)
            bounds.append((int(N), int(where[0]), int(where[-1]) + 1))
        orders.append(order)
        sectors.append(tuple(bounds))
    sites, mac_dense, mac_sector = [], 0, 0
    for i in range(len(charges) - 1):
        left, right = sectors[i], sectors[i + 1]
        right_of = {N: k for k, (N, _, _) in enumerate(right)}
        left_of = {N: k for k, (N, _, _) in enumerate(left)}
        widths = lambda bonds: tuple(stop - start for _, start, stop in bonds)
        lw, rw = widths(left), widths(right)
        forward = []
        for N, start, stop in left:
            cols, offset = [], 0
            for p in range(4):
                k = right_of.get(N + int(shift[p]))
                if k is not None:
                    cols.append((p, k, offset, rw[k]))
                    offset += rw[k]
            if cols:
                forward.append((start, stop, tuple(cols)))
                mac_sector += (stop - start) * offset
        backward = []
        for N, start, stop in right:
            cols, offset = [], 0
            for p in range(4):
                k = left_of.get(N - int(shift[p]))
                if k is not None:
                    cols.append((p, k, offset, lw[k]))
                    offset += lw[k]
            if cols:
                backward.append((start, stop, tuple(cols)))
        sites.append(SiteLayout(tuple(forward), tuple(backward), lw, rw))
        mac_dense += len(label_array(charges[i])) * 4 * len(label_array(charges[i + 1]))
    stats = dict(trial_mac_dense=int(mac_dense), trial_mac_sector=int(mac_sector),
                 trial_mac_ratio=round(mac_dense / max(mac_sector, 1), 2),
                 sectors_max=max(len(s) for s in sectors),
                 sector_size_max=max(stop - start for s in sectors for _, start, stop in s),
                 unreached=int(sum(len(label_array(q)) for q in charges) - sum(len(o) for o in orders)),
                 labels="pair" if stride > 1 else "number")
    groups = (up_max + 1) * stride if stride > 1 else 0
    return SectorLayout(tuple(orders), tuple(sectors), tuple(sites), stats, stride, groups)


def sector_trial_blocks(fixed, layout: SectorLayout, xp=jnp, device=False) -> tuple:
    """Per site (forward matrices, backward matrices) of the trial tensors A (Dl, 4, Dr) in the layout: for a left
    sector, its rows of every physical state's block side by side (d_N, sum of widths); for a right sector, the
    transposed blocks side by side. xp and device as engine.fixed_blocks."""
    out = []
    for i, A in enumerate(fixed):
        A = xp.take(xp.take(xp.asarray(A), layout.orders[i], axis=0), layout.orders[i + 1], axis=2)
        site, left, right = layout.sites[i], layout.sectors[i], layout.sectors[i + 1]
        forward = tuple(xp.concatenate([A[start:stop, p, right[k][1]:right[k][2]] for p, k, _, _ in cols], axis=1)
                        for start, stop, cols in site.forward)
        backward = tuple(xp.concatenate([A[left[k][1]:left[k][2], p, start:stop].T for p, k, _, _ in cols], axis=1)
                         for start, stop, cols in site.backward)
        blocks = (forward, backward)
        out.append(jax.tree_util.tree_map(jnp.asarray, blocks) if device else blocks)
    return tuple(out)


def dense_overlap_plan(plan, charges) -> engine.DensePlan:
    """The DensePlan of a dense walker plan for a trial with these (hashable) labels, cached on the plan: with the
    trial's SectorLayout (DenseSpec.trial "sector"; its keys as DENSE_LABELS says) or without (the full matrices)."""
    key = ("dense_overlap_plan", charges, DENSE_LABELS)
    overlap_plan = plan.caches.get(key)
    if overlap_plan is None:
        if plan.dense.trial == "dense":
            overlap_plan = engine.DensePlan(int(plan.norb), dict(trial="dense"))
        else:
            layout = sector_layout(charges, DENSE_LABELS)
            overlap_plan = engine.DensePlan(int(plan.norb), dict(trial="sector", **layout.stats), layout)
        plan.caches[key] = overlap_plan
    return overlap_plan


def _assemble(pieces, widths, rows, dtype):
    """(rows, 4, sum of widths) from the pieces {(p, sector): (rows, width)}, zeros where a sector has no source."""
    return jnp.stack([jnp.concatenate([pieces[p, k] if (p, k) in pieces else jnp.zeros((rows, w), dtype)
                                       for k, w in enumerate(widths)], axis=1) for p in range(4)], axis=1)


def _trial_apply(X, matrices, entries, widths):
    """X (rows, D) times the trial's blocks, one GEMM per sector of X's bond: (rows, 4, D') on the other bond."""
    pieces = {}
    for (start, stop, cols), W in zip(entries, matrices):
        Y = X[:, start:stop] @ W
        for p, k, offset, width in cols:
            pieces[p, k] = Y[:, offset:offset + width]
    return _assemble(pieces, widths, X.shape[0], X.dtype)


# "dense" (_trial_apply: every row of an environment through every sector's GEMM) or "grouped" (trot.gmps.grouped_gemm:
# each row only through its own sector's, the rows found from the walker's bond labels; the same products, the zero ones
# skipped). Grouped runs where the walker's labels are passed: the MPO energy (mpo_contract) and szsz (szsz_gemm). 8x8
# chi_T 2048, walker bond 64, one trial GEMM (job 7372094): energy 27-33 -> 11.2-11.8 ms, overlap rows ~1.0 -> 0.5 ms,
# bitwise the same output; a block 1938 -> 1554 s with the energies unchanged (job 7373218). "fused": grouped, and the
# kernel also does what follows the trial GEMM (the MPO gather, szsz's weights, the sign, the walker GEMMs' layout:
# grouped_gemm.fused_trial_apply), so the trial GEMM's output is never written. "blocked": fused, and the walker GEMMs
# on label blocks too (grouped_gemm.contract_left / contract_right): no zero fill and no dense pass over the
# intermediates, only the site's output environment is zero-filled (szsz's stacks, which are read whole; mpo_contract's
# energy environments only at the last site, the next fused kernel reading nothing outside the rows' sectors).
# "cublas": blocked with the trial GEMM in cuBLAS, one DGEMM per sector through a custom call, and the rest of the
# fused kernel reading its products (grouped_gemm.cublas_fused_apply; the library built by cublas_ext/build.sh). 8x8
# blocked step (job 7388160): the Triton trial GEMM is 10.5 of 14.6 ms (energy), 5.3 of 7.9 (szsz transfer).
TRIAL_GEMM = os.environ.get("TROT_TRIAL_GEMM", "dense")
TRIAL_GEMMS = ("dense", "grouped", "fused", "blocked", "cublas")
BLOCKED = ("blocked", "cublas")  # the TRIAL_GEMMs with the walker contractions on label blocks


def _grouped_specs(layout, labels, direction):
    """The layout's TrialSpecs (TRIAL_GEMM grouped) or FusedSpecs (fused, blocked, cublas) in a direction, when the
    trial is in sector blocks and the walker's labels are given, else None."""
    if TRIAL_GEMM not in TRIAL_GEMMS:
        raise ValueError(f"TROT_TRIAL_GEMM must be one of {TRIAL_GEMMS}, not {TRIAL_GEMM!r}")
    if TRIAL_GEMM == "dense" or layout is None or labels is None:
        return None
    return grouped_gemm.layout_specs(layout, direction, fused=TRIAL_GEMM != "grouped")


def _fused(grouped):
    """Whether a site's grouped argument asks for the fused kernel: (n_first, n_second, FusedSpec, offsets, n_groups)
    and for the block contractions also the labels of the output bond's (first, second)."""
    return grouped is not None and isinstance(grouped[2], grouped_gemm.FusedSpec)


def _fused_apply(dtype=None):
    """The fused kernel of TRIAL_GEMM: the trial GEMM in Triton (fused_trial_apply) or, with cublas, in cuBLAS
    (cublas_fused_apply); the same arguments. The cuBLAS custom calls are float64 only: operands of another dtype
    (TROT_MEASURE_PRECISION's float32) take the Triton kernel, whose float32 dots follow grouped_gemm.dot_precision."""
    if TRIAL_GEMM == "cublas" and (dtype is None or jnp.dtype(dtype) == jnp.float64):
        return grouped_gemm.cublas_fused_apply
    return grouped_gemm.fused_trial_apply


def _site_rows(n_first, n_second, spec, offsets, bound, next_rows=None, fill=True):
    """A site's grouped argument: (labels, TrialSpec, offsets) for the grouped trial GEMM (the labels keyed_labels',
    the offsets in the same keys); for the fused kernel also the bound on the rows' keys (label_bound: 2 L + 1 for
    number keys) and with TRIAL_GEMM blocked (or cublas) the labels next_rows of the output bond, in the same (first,
    second) order as the output's rows, and with fill=False a last False: the energy step's output environment is then
    left undefined outside its rows' sectors (no zero fill; mpo_contract, whose next step reads nothing else)."""
    rows = (n_first, n_second, spec, offsets)
    if not isinstance(spec, grouped_gemm.FusedSpec):
        return rows
    if TRIAL_GEMM not in BLOCKED:
        return rows + (int(bound),)
    return rows + (int(bound),) + tuple(next_rows) + (() if fill else (False,))


def _trial_gemm(X, matrices, entries, widths, grouped=None):
    """_trial_apply(X, matrices, entries, widths), or with grouped = (n_first, n_second, spec, offsets) the grouped
    kernel on the rows that can be nonzero: X's rows are (first, second, member) with the walker bond labels n_first,
    n_second and the members' electron-number offsets (the MPO channels'; None: all 0, as for the szsz stacks)."""
    if grouped is None:
        return _trial_apply(X, matrices, entries, widths)
    n_first, n_second, spec, offsets = grouped[:4]
    if offsets is None:
        offsets = jnp.zeros(X.shape[0] // (n_first.shape[0] * n_second.shape[0]), jnp.int32)
    g = grouped_gemm.row_sectors(n_first, n_second, spec, offsets)
    packed = grouped_gemm.pack_blocks(matrices)
    if len(grouped) > 4 and grouped[4]:  # TROT_PROP_GEMM=cublas: the products in cuBLAS (_prop_rows)
        return grouped_gemm.cublas_grouped_apply(X, g, spec, packed)
    return grouped_gemm.grouped_trial_apply(X, g, spec, packed)  # vmapped: walkers pooled


# ============================================================================
# One site of an environment
# ============================================================================

def _parity_signs(q):
    """(D, 2) factors (-1)^(n_alpha q) of the beta bond labels q (floats holding integers), n_alpha = 0, 1."""
    return jnp.stack((jnp.ones_like(q), 1.0 - 2.0 * jnp.mod(jnp.round(q), 2.0)), axis=1)


def _dressed(B, signs):
    """The beta tensor B (Db, 2, Db') with the fermionic sign for each alpha occupation: (Db, n_beta, n_alpha, Db')."""
    return B[:, :, None, :] * signs[:, None, :, None]


def _forward(E, T, A, Bs, site=None, grouped=None):
    """One site of a left environment: E (Da, Db, Dt) through the trial's blocks T (the full matrices, or the sector
    blocks of SiteLayout `site`) and the walker's tensors to (Da', Db', p, Dt'), p = n_alpha + 2 n_beta. grouped:
    _trial_gemm's (the labels of a and b), or with a FusedSpec (n_a, n_b, FusedSpec, n_a', n_b', n_groups) the unit
    fused kernel and the walker einsums on label blocks (TROT_PROP_GEMM=blocked)."""
    Da, Db, Dt = E.shape
    X = E.reshape(Da * Db, Dt)
    if grouped is not None and isinstance(grouped[2], grouped_gemm.FusedSpec):
        n_a, n_b, fspec, n_c, n_d, n_groups = grouped
        Z = grouped_gemm.fused_trial_apply(X, n_a, n_b, None, grouped_gemm.unit_terms(), None, fspec,
                                           grouped_gemm.pack_blocks(T[0]), n_groups=n_groups, layout="left",
                                           fill=False)
        return grouped_gemm.forward_walker_blocks(Z, A, Bs[:, :, 0, :], _parity_signs(n_b), n_a, n_b, n_c, n_d,
                                                  fspec)  # Bs[:, :, 0, :]: B itself (the sign of n_alpha = 0 is 1)
    Z = X @ T[0] if site is None else _trial_gemm(X, T[0], site.forward, site.right_widths, grouped)
    Z = Z.reshape(Da, Db, 2, 2, -1)  # (a, b, n_beta, n_alpha, t')
    H = jnp.einsum("abjit,aic->cbjit", Z, A)
    Y = jnp.einsum("cbjit,bjid->cdjit", H, Bs)
    return Y.reshape(Y.shape[0], Y.shape[1], 4, Y.shape[4])


def _backward(R, T, A, Bs, site=None, grouped=None):
    """One site of a right environment: R (Da', Db', Dt') to (Da, Db, p, Dt), with the trial's T[1] (the transposed full
    matrix (Dt', 4 Dt), or the sector blocks of `site`). grouped: _trial_gemm's (the labels of a' and b'), or with a
    FusedSpec (n_a', n_b', FusedSpec, n_a, n_b, n_groups) the unit fused kernel and the walker einsums on label blocks
    (TROT_PROP_GEMM=blocked)."""
    Dc, Dd, Dt = R.shape
    X = R.reshape(Dc * Dd, Dt)
    if grouped is not None and isinstance(grouped[2], grouped_gemm.FusedSpec):
        n_c, n_d, fspec, n_a, n_b, n_groups = grouped
        U = grouped_gemm.fused_trial_apply(X, n_c, n_d, None, grouped_gemm.unit_terms(), None, fspec,
                                           grouped_gemm.pack_blocks(T[1]), n_groups=n_groups, layout="right",
                                           fill=False)
        return grouped_gemm.backward_walker_blocks(U, A, Bs[:, :, 0, :], _parity_signs(n_b), n_a, n_b, n_c, n_d,
                                                   fspec)
    U = X @ T[1] if site is None else _trial_gemm(X, T[1], site.backward, site.left_widths, grouped)
    U = U.reshape(Dc, Dd, 2, 2, -1)  # (c, d, n_beta, n_alpha, t)
    H = jnp.einsum("cdjit,aic->adjit", U, A)
    X = jnp.einsum("adjit,bjid->abjit", H, Bs)
    return X.reshape(X.shape[0], X.shape[1], 4, X.shape[4])


def _starts(widths):
    return np.concatenate(([0], np.cumsum(widths)))[:-1]


def _backward_summed(R, T, A, Bs, site=None, grouped=None):
    """_backward(R, T, A, Bs, site).sum(axis=2), the walker tensors first (right_environments by default,
    TROT_RIGHT_ENVS=walker): R (Dc, Dd, Dt') through the alpha tensor (one GEMM: (a, n_alpha, d, t')) and the dressed
    beta tensor (one GEMM batched over (a, n_alpha): (a, n_alpha, b, n_beta, t'), 4x the environment), then the trial's
    forward blocks with the sum over p inside the GEMM: per left sector one GEMM whose inner dimension is the right
    sectors of the four physical states side by side, gathered in the order of sector_trial_blocks' forward matrix (the
    dense trial: one GEMM with the full (Dt, 4 Dt') matrix). _backward instead writes the trial GEMM's 4x output, copies
    it into the zero-padded (rows, 4, Dt) layout and runs both walker einsums on 4x operands, which XLA transposes. The
    same products summed in another order. grouped = (n_a, n_b, SummedSpec): the labels of the left bond's (a, b) and
    the site's summed spec; each row (a, b) then goes through its own sector's GEMM only, read in place
    (grouped_gemm.summed_trial_apply; TROT_PROP_GEMM grouped or envs)."""
    Da, Db = A.shape[0], Bs.shape[0]
    H = jnp.tensordot(A, R, axes=([2], [0]))  # (a, n_alpha, d, t')
    Bb = jnp.broadcast_to(Bs.transpose(2, 0, 1, 3), (Da,) + Bs.shape[2:3] + Bs.shape[:2] + Bs.shape[3:])
    X = lax.dot_general(Bb, H, (((4,), (2,)), ((0, 1), (0, 1))))  # (a, n_alpha, b, n_beta, t')
    if grouped is not None:
        n_a, n_b, sspec = grouped[:3]
        g = grouped_gemm.row_sectors(n_a, n_b, sspec)
        packed = grouped_gemm.pack_blocks([W.T for W in T[0]])  # each block (K, width): read along the output
        if len(grouped) > 3 and grouped[3]:  # TROT_PROP_GEMM=cublas: the products in cuBLAS
            return grouped_gemm.cublas_summed_apply(X, g, sspec, packed).reshape(Da, Db, -1)
        return grouped_gemm.summed_trial_apply(X, g, sspec, packed).reshape(Da, Db, -1)
    if site is None:
        X = X.transpose(0, 2, 3, 1, 4).reshape(Da * Db, -1)  # columns (p, t'), p = n_alpha + 2 n_beta
        return (X @ T[0].T).reshape(Da, Db, -1)
    right = _starts(site.right_widths)
    blocks = {}
    for (start, _, cols), W in zip(site.forward, T[0]):
        G = jnp.concatenate([X[:, p % 2, :, p // 2, right[k]:right[k] + width] for p, k, _, width in cols], axis=2)
        blocks[start] = G.reshape(Da * Db, -1) @ W.T
    out = jnp.concatenate([blocks[s] if s in blocks else jnp.zeros((Da * Db, w), X.dtype)
                           for s, w in zip(_starts(site.left_widths), site.left_widths)], axis=1)
    return out.reshape(Da, Db, -1)


def _sites(layout, n):
    return layout.sites if layout is not None else (None,) * n


# ============================================================================
# <trial|H|walker> through the MPO: no stored H|trial>
# ============================================================================
#
# The local energy is <T|H|W>/<T|W>. The blocked kernels contract the walker with H|T> stored as an MPS (compressed, or
# uncompressed: bond (2 + 4 Ly) chi_T), whose distinct blocks are 18.9 GB at the doped 6x6's chi_T 512 and ~76 GB at 1024.
# Here H stays the automaton MPO of hubbard_mpo_from_h1 (bond 26 on the 6x6, a few MB) and is applied on the fly: the
# environments carry its bond, E (a, b, w, t), and a site is the trial's sector blocks on E's rows (a b w), then the MPO
# on (w, q) -> (p, w'), then the walker's alpha and beta tensors on (a, p) and (b, p). W[w, p, q, w'] acts on the trial's
# physical index q and leaves p for the walker, as apply_mpo / trial_times_h build H|T>, so the value is <H T|W> = <T|H|W>
# for the real symmetric H. The memory is the environments, ~436 MB per walker at the walker bond 64 and chi_T 512.
#
# Three contractions of a site: _forward_mpo applies the MPO as a dense (w, q) x (p, w') GEMM and the walker tensors as
# einsums (the reference, TROT_MPO_KERNEL=einsum); _forward_mpo_gather (the default) applies the MPO's few nonzero terms
# as one gather and the walker tensors as two GEMMs without transposes, and carries the overlap in the MPO's identity
# channel, so mpo_contract gives numerator and overlap in one sweep; _forward_mpo_walker (TROT_MPO_KERNEL=walker) does
# the same with the walker tensors before the trial (8x8, chi_T 2048, bond 64: the trial GEMMs' inner dimension is one
# sector, 230-540, and they ran at ~29 TFLOPS, job 7363725).

MPO_KERNEL = os.environ.get("TROT_MPO_KERNEL", "gather")  # "gather", "walker" (_forward_mpo_walker) or "einsum"


def mpo_site_tensors(W):
    """The MPO's site tensors W[w, p, q, w'] with the channels each bond never uses dropped (trot.meas.mps.trial_times_h's
    `active`): the first site keeps channel 0 on its left, the last the finished-term channel on its right."""
    W = np.asarray(W)
    n, D = len(W), W.shape[1]
    active = ([np.zeros(1, int)] + [np.flatnonzero(np.any(W[b - 1] != 0, axis=(0, 1, 2))) for b in range(1, n)]
              + [np.full(1, D - 1)])
    return tuple(W[k][active[k]][..., active[k + 1]] for k in range(n))


def _forward_mpo(E, T, A, Bs, W, site=None):
    """One site of the left environment of <trial|H|walker>: E (Da, Db, Dw, Dt) to (Da', Db', Dw', Dt')."""
    Da, Db, Dw, Dt = E.shape
    X = E.reshape(Da * Db * Dw, Dt)
    Z = X @ T[0] if site is None else _trial_apply(X, T[0], site.forward, site.right_widths)
    Z = Z.reshape(Da, Db, Dw, 4, -1)  # (a, b, w, q, t')
    Y = jnp.einsum("abwqt,wpqv->abpvt", Z, W)  # the MPO: (w, q) -> (p, w')
    Y = Y.reshape(Da, Db, 2, 2, W.shape[-1], -1)  # (a, b, n_beta, n_alpha, w', t'), p = n_alpha + 2 n_beta
    H = jnp.einsum("abjivt,aic->cbjivt", Y, A)
    return jnp.einsum("cbjivt,bjid->cdvt", H, Bs)


def mpo_numerator(alpha, dressed, trial, mpo, layout=None):
    """<trial|H|walker channels> (the walker's own scale: divide by left_contract for the local energy)."""
    E = jnp.ones((1, 1, 1, 1))
    for A, Bs, T, W, site in zip(alpha, dressed, trial, mpo, _sites(layout, len(alpha))):
        E = _forward_mpo(E, T, A, Bs, W, site)
    return E[0, 0, 0, 0]


class MpoGather(NamedTuple):
    """One site of the MPO as gathers (mpo_gathers). The output (p, v) of a channel with at most one term per p is
    single_coef[p, j] times the column single_src[p, j] = 4 w + q of the trial GEMM's (w, q) columns, j the channel's
    position among those; a channel with more terms sums multi_coef[k, p, j] times the column multi_src[k, p, j] over k
    (zero coefficients pad the shorter sums). The site's right bond lists the single channels, then the multi ones."""
    single_src: jax.Array  # (4, n1) int32
    single_coef: jax.Array  # (4, n1)
    multi_src: jax.Array  # (K, 4, n2) int32
    multi_coef: jax.Array  # (K, 4, n2)


class WalkerMpoGather(NamedTuple):
    """MpoGather from the walker's side, for _forward_mpo_walker: the output (q, v), q the trial's physical state, from
    the columns src = 4 w + p of the walker GEMMs' (w, p), the same channels in the same order."""
    single_src: jax.Array  # (4, n1) int32
    single_coef: jax.Array  # (4, n1)
    multi_src: jax.Array  # (K, 4, n2) int32
    multi_coef: jax.Array  # (K, 4, n2)


def mpo_gathers(mpo, device=True, side="trial") -> tuple:
    """The site tensors W[w, p, q, v] of mpo_site_tensors as one MpoGather per site, for _forward_mpo_gather.

    An output (p, v) is the sum over the (w, q) with W[w, p, q, v] != 0: one term for most channels of
    hubbard_mpo_from_h1 (the identity, a string carried on by Pa Pb, a string opened), none for half the outputs of an
    opening, a few for the finished-term channel (the closings, the on-site terms, the finished identity). Each site's
    right channels are put in the order single, then multi, and the next site's rows follow that order. The last site
    also keeps channel 0, the identity channel (W[0, p, q, 0] = delta_pq and nothing else feeds it, checked at every
    site), whose environment is <trial|walker>: the last bond is (overlap, finished term), so one sweep gives both
    (mpo_contract).

    side "walker": one WalkerMpoGather per site instead, the outputs (q, v) from the (w, p), for _forward_mpo_walker,
    with the same channel order. The automaton's operators have at most one nonzero per row and per column, so a
    channel that is single from the walker's side is single from the trial's (checked)."""
    if side not in ("trial", "walker"):
        raise ValueError(f"side must be 'trial' or 'walker', not {side!r}")
    n, out = len(mpo), []
    order, ident = np.arange(np.asarray(mpo[0]).shape[0]), 0  # the left bond's channels, the identity's position
    for k, W in enumerate(mpo):
        W = np.asarray(W, dtype=np.float64)[order]
        if k == n - 1:
            keep = np.zeros(W.shape[:3] + (1,))
            keep[ident, :, :, 0] = np.eye(4)
            W = np.concatenate([keep, W], axis=3)
        feed = np.zeros(W.shape[:3])
        feed[ident] = np.eye(4)
        if not np.array_equal(W[..., 0], feed):
            raise ValueError(f"site {k}: channel 0 is not the identity channel of hubbard_mpo_from_h1's automaton")
        counts = np.array([[np.count_nonzero(W[:, p, :, v]) for p in range(4)] for v in range(W.shape[3])])  # (Dv, 4)
        single, multi = np.flatnonzero(counts.max(axis=1) <= 1), np.flatnonzero(counts.max(axis=1) > 1)
        # terms[v][x]: the (w, y, coefficient) of output x, from the source physical state y
        if side == "trial":
            terms = [[[(int(w), int(q), W[w, p, q, v]) for w, q in np.argwhere(W[:, p, :, v])] for p in range(4)]
                     for v in range(W.shape[3])]
        else:
            terms = [[[(int(w), int(p), W[w, p, q, v]) for w, p in np.argwhere(W[:, :, q, v])] for q in range(4)]
                     for v in range(W.shape[3])]
            if any(len(terms[v][q]) > 1 for v in single for q in range(4)):
                raise ValueError(f"site {k}: a channel with one term per walker state has more per trial state")
        K = max((len(t) for v in multi for t in terms[v]), default=0)
        src = (np.zeros((4, len(single)), np.int32), np.zeros((K, 4, len(multi)), np.int32))
        coef = (np.zeros((4, len(single))), np.zeros((K, 4, len(multi))))
        for j, v in enumerate(single):
            for x in range(4):
                for w, y, c in terms[v][x]:
                    src[0][x, j], coef[0][x, j] = 4 * w + y, c
        for j, v in enumerate(multi):
            for x in range(4):
                for t, (w, y, c) in enumerate(terms[v][x]):
                    src[1][t, x, j], coef[1][t, x, j] = 4 * w + y, c
        order = np.concatenate([single, multi])
        ident = int(np.flatnonzero(order == 0)[0])
        out.append((MpoGather if side == "trial" else WalkerMpoGather)(src[0], coef[0], src[1], coef[1]))
    if order.tolist() != [0, 1]:
        raise ValueError(f"the last bond's channels came out as {order.tolist()}, not (overlap, finished term)")
    return tuple(type(g)(*map(jnp.asarray, g)) for g in out) if device else tuple(out)


def mpo_device_blocks(mpo) -> tuple:
    """DeviceData.htrial of the MPO energy for the site tensors of mpo_site_tensors: their gathers (mpo_gathers), with
    TROT_MPO_KERNEL=walker the walker-side gathers (_forward_mpo_walker), or with TROT_MPO_KERNEL=einsum the tensors
    themselves, for _forward_mpo."""
    if MPO_KERNEL == "einsum":
        return tuple(jnp.asarray(W) for W in mpo)
    if MPO_KERNEL not in ("gather", "walker"):
        raise ValueError(f"TROT_MPO_KERNEL must be 'gather', 'walker' or 'einsum', not {MPO_KERNEL!r}")
    return mpo_gathers(mpo, side="trial" if MPO_KERNEL == "gather" else "walker")


def is_mpo_gather(block) -> bool:
    """Whether a DeviceData.htrial entry is the MPO as gathers (mpo_contract), from either side."""
    return isinstance(block, (MpoGather, WalkerMpoGather))


def _forward_mpo_gather(E, T, A, B, signs, gather, site=None, grouped=None):
    """One site of the left environment of <trial|H|walker> with the MPO as gathers: E (Da, Db, Dw, Dt) to
    (Da', Db', Dv, Dt'). B is the beta tensor undressed, signs its (Db, 2) sign factors (_parity_signs). grouped:
    _trial_gemm's, for the trial GEMM on E's rows (a, b, w).

    _forward_mpo applies the MPO as a dense (w, q) x (p, v) GEMM (136 x 136 on the 8x8, nearly all zeros) and the walker
    tensors as einsums whose operands XLA transposes first: each of those passes reads and writes an intermediate of
    Da Db Dw 4 Dt' entries (4.6 GB per walker at walker bond 64, chi_T 1024, MPO bond 34). Here, after the same trial
    GEMM, one gather pass makes every (p, v) from its terms, applies the fermionic sign signs[b, n_alpha] and writes
    the layout (a, n_alpha, b, n_beta, v, t') that the next GEMM reads as it is. With the sign off the beta tensor the
    alpha tensor contracts (a, n_alpha) in one GEMM, and the beta tensor (b, n_beta) in one GEMM batched over a', which
    writes the next environment's layout. The same products, summed in another order."""
    Da, Db, Dw, Dt = E.shape
    X = E.reshape(Da * Db * Dw, Dt)
    if _fused(grouped):  # the gather and the sign inside the kernel, written in the layout below
        n_a, n_b, fspec, offsets, n_groups = grouped[:5]
        offsets = jnp.zeros(Dw, jnp.int32) if offsets is None else offsets
        offsets_out = grouped_gemm.channel_offsets(gather, offsets, fspec.alpha_stride)  # the next bond's channels
        blocked = len(grouped) > 5
        Y = _fused_apply(X.dtype)(X, n_a, n_b, offsets, grouped_gemm.mpo_terms(gather), signs, fspec,
                           grouped_gemm.pack_blocks(T[0]), n_groups=n_groups, layout="left",
                           offsets_out=offsets_out, fill=not blocked)
        if blocked:  # the walker GEMMs on label blocks too (grouped[7] False: no zero fill of the output)
            return grouped_gemm.contract_left(Y, A, B, n_a, n_b, *grouped[5:7], offsets_out, fspec,
                                              fill=len(grouped) <= 7 or bool(grouped[7]))
    else:
        Z = X @ T[0] if site is None else _trial_gemm(X, T[0], site.forward, site.right_widths, grouped)
        Z = Z.reshape(Da, Db, Dw * 4, -1)  # columns (w, q)

        def take(src):  # (a, b) + src.shape[-2:] + (t',)
            return jnp.take(Z, src.reshape(-1), axis=2, mode="clip").reshape((Da, Db) + src.shape[-2:] + (-1,))

        parts = []
        if gather.single_src.shape[-1]:
            parts.append(take(gather.single_src) * gather.single_coef[..., None])
        if gather.multi_src.shape[-1]:
            parts.append(sum(take(s) * c[..., None] for s, c in zip(gather.multi_src, gather.multi_coef)))
        Y = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=3)  # (a, b, p, v, t')
        Y = Y.reshape(Da, Db, 2, 2, Y.shape[3], -1) * signs[None, :, None, :, None, None]  # (a, b, j, i, v, t')
        Y = Y.transpose(0, 3, 1, 2, 4, 5)  # (a, n_alpha, b, n_beta, v, t')
    H = jnp.tensordot(A, Y, axes=([0, 1], [0, 1]))  # (a', b, n_beta, v, t')
    B = jnp.broadcast_to(B, (H.shape[0],) + B.shape)  # (a', b, n_beta, b'): a' is a batch dimension of the GEMM
    return lax.dot_general(B, H, (((1, 2), (1, 2)), ((0,), (0,))))  # (a', b', v, t')


def _forward_mpo_walker(E, T, A, B, signs, gather, site=None):
    """_forward_mpo_gather with the walker tensors first (TROT_MPO_KERNEL=walker; gather a WalkerMpoGather): E (Da, Db,
    Dw, Dt) through the alpha tensor ((n_alpha, a', b, w, t), one GEMM) and the beta tensor with the sign
    signs[b, n_alpha] on it ((n_alpha, a', n_beta, b', w, t), one GEMM batched over (n_alpha, a')), then the MPO from
    the walker's side, (w, p) -> (q, v), as one gather per right trial sector that writes that sector's GEMM operand
    ((a' b' v), (q, t)) with the left sectors of the four q side by side, in the order of sector_trial_blocks' backward
    matrix, and per right sector one GEMM with it. The trial GEMMs' inner dimension is then the four physical states'
    sectors (the forward kernel's is one sector) and they write the environment (Da', Db', Dv, Dt') itself instead of
    a 4x intermediate. The same products summed in another order."""
    Dw, Dt = E.shape[2:]
    Dc, Dd = A.shape[2], B.shape[2]
    Dv = gather.single_src.shape[-1] + gather.multi_src.shape[-1]
    H = jnp.tensordot(A, E, axes=([0], [0]))  # (n_alpha, a', b, w, t)
    Bt = B[None] * signs.T[:, :, None, None]  # (n_alpha, b, n_beta, b'): the sign on the beta tensor
    Bt = jnp.broadcast_to(Bt[:, None], (2, Dc) + B.shape)  # (n_alpha, a', b, n_beta, b'): a' a batch dimension
    X = lax.dot_general(Bt, H, (((2,), (2,)), ((0, 1), (0, 1))))  # (n_alpha, a', n_beta, b', w, t)
    X = X.transpose(1, 3, 4, 2, 0, 5).reshape(Dc, Dd, 4 * Dw, Dt)  # (a', b', (w, p), t), p = n_alpha + 2 n_beta

    def outputs(q, start, stop):  # the MPO's outputs (a', b', v, t) of the trial's physical state q, t in [start, stop)
        part = X[..., start:stop]
        take = lambda src: jnp.take(part, src, axis=2, mode="clip")
        parts = []
        if gather.single_src.shape[-1]:
            parts.append(take(gather.single_src[q]) * gather.single_coef[q][:, None])
        if gather.multi_src.shape[-1]:
            parts.append(sum(take(s[q]) * c[q][:, None] for s, c in zip(gather.multi_src, gather.multi_coef)))
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=2)

    if site is None:
        G = jnp.stack([outputs(q, 0, Dt) for q in range(4)], axis=3)  # (a', b', v, q, t)
        return (G.reshape(Dc * Dd * Dv, 4 * Dt) @ T[1].T).reshape(Dc, Dd, Dv, -1)
    left = _starts(site.left_widths)
    blocks = {}
    for (start, _, cols), W in zip(site.backward, T[1]):
        G = jnp.concatenate([outputs(q, left[k], left[k] + width) for q, k, _, width in cols], axis=3)
        blocks[start] = G.reshape(Dc * Dd * Dv, -1) @ W.T
    out = jnp.concatenate([blocks[s] if s in blocks else jnp.zeros((Dc * Dd * Dv, w), X.dtype)
                           for s, w in zip(_starts(site.right_widths), site.right_widths)], axis=1)
    return out.reshape(Dc, Dd, Dv, -1)


def mpo_contract(alpha, beta, signs, trial, gathers, layout=None, labels=None):
    """(<trial|walker channels>, <trial|H|walker channels>) in one sweep through the MPO's gathers (mpo_gathers), at
    the walker's own scale (it cancels in the local energy): the last bond holds the identity channel, whose
    environment is the overlap's, and the finished-term channel. beta and signs as dense_converter(plan, signed=True)
    gives them. Walker-side gathers (WalkerMpoGather) run the sites with _forward_mpo_walker. labels: the walker's bond
    labels (dense_converter(plan, labelled=True)); with TROT_TRIAL_GEMM=grouped the trial GEMMs then skip the rows
    that cannot be nonzero, each row (a, b, w) in its sector n_a + n_b + the channel's offset (grouped_gemm; with pair
    keys the sector of (n_a, n_b) plus the channel's (N_up, N_dn) offset)."""
    E = mpo_environment(alpha, beta, signs, trial, gathers, layout, labels)
    return E[0, 0, 0, 0], E[0, 0, 1, 0]


def mpo_environment(alpha, beta, signs, trial, gathers, layout=None, labels=None):
    """mpo_contract's last environment (Da, Db, Dw, 1): with walker channels whose last bonds hold several states (the
    tangent conversion's two, dense_tangent_converter), the overlap and the MPO's term of every pair of them."""
    step = _forward_mpo_walker if isinstance(gathers[0], WalkerMpoGather) else _forward_mpo_gather
    specs = _grouped_specs(layout, labels, "forward") if step is _forward_mpo_gather else None
    # pair keys: the alpha labels times the stride, the channels' offsets in the same keys (keyed_labels)
    labels, stride, bound = keyed_labels(labels, layout), getattr(layout, "stride", 1), label_bound(layout, len(alpha))
    E, offsets = jnp.ones((1, 1, 1, 1), alpha[0].dtype), jnp.zeros(1, jnp.int32)  # the walkers' dtype
    for i, (A, B, s, T, G, site) in enumerate(zip(alpha, beta, signs, trial, gathers, _sites(layout, len(alpha)))):
        if specs is None:
            E = step(E, T, A, B, s, G, site)
        else:
            E = step(E, T, A, B, s, G, site, grouped=_site_rows(labels[0][i], labels[1][i], specs[i], offsets,
                                                                bound, (labels[0][i + 1], labels[1][i + 1]),
                                                                fill=i == len(alpha) - 1))  # the last one is read
            offsets = grouped_gemm.channel_offsets(G, offsets, stride)  # the channels of the next bond
    return E


def mpo_trial_energy(mpo, trial, max_entries=2 ** 30):
    """<T|H|T> / <T|T> of the dense trial tensors (Dl, 4, Dr) and the MPO's site tensors W[w, p, q, w'] (p the bra's
    local state, q the ket's), on the device, one site at a time. A complex trial or MPO (Peierls phases) takes the
    conjugate on the bra side; the result is the real part (H is Hermitian).
    Each site's intermediates (w, u, p, t') and (u, t', q, w') are made for a slice of the bra's right bond t' at a
    time, at most max_entries entries each (8 GiB in float64): whole, they were 18 GB at the 8x8's chi_T 4096 (MPO
    bond 34), and that run's context died there (out of memory, jobs 7393556-58). The same sums per entry; up to
    chi_T 2048 (5.7e8 entries) one slice, exactly the computation before."""
    E, N = jnp.ones((1, 1, 1)), jnp.ones((1, 1))
    for W, A in zip(mpo, trial):
        A, W = jnp.asarray(A), jnp.asarray(W)
        bra = jnp.conj(A) if jnp.iscomplexobj(A) else A
        Dw, Du, Dt = E.shape[1], E.shape[2], bra.shape[2]
        width = max(1, min(Dt, int(max_entries) // max(1, Dw * Du * bra.shape[1])))
        parts = []
        for start in range(0, Dt, width):  # the bra's right bond t' in slices
            S = jnp.tensordot(E, bra[:, :, start:start + width], axes=([0], [0]))  # (w, u, p, t'_slice)
            S = jnp.tensordot(S, W, axes=([0, 2], [0, 1]))  # (u, t'_slice, q, w')
            parts.append(jnp.tensordot(S, A, axes=([0, 2], [0, 1])))  # (t'_slice, w', u')
            del S
        E = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)  # (t', w', u')
        del parts
        N = jnp.tensordot(jnp.tensordot(N, bra, axes=([0], [0])), A, axes=([0, 1], [0, 1]))  # (t', u')
    return float(jnp.real(E[0, 0, 0] / N[0, 0]))


def left_contract(alpha, dressed, trial, layout=None):
    """<trial|walker channels> streaming left to right (trial: per site blocks of the layout, or full matrices)."""
    E = jnp.ones((1, 1, 1))
    for A, Bs, T, site in zip(alpha, dressed, trial, _sites(layout, len(alpha))):
        E = _forward(E, T, A, Bs, site).sum(axis=2)
    return E[0, 0, 0]


SZSZ_GROUP = int(os.environ.get("TROT_SZSZ_GROUP", 4))  # stack members one site step moves at a time (szsz_contract)


def _move_stack(stack, step, closing, sz, group):
    """A stack (k, Da, Db, Dt) of environments one site on: (the next stack, the pair values (k,) of S^z at the members'
    sites and S^z at this site against `closing`). step is _forward (left environments, closing the right environment
    beyond the site) or _backward (right environments, closing the left environment before it); both keep the physical
    index p. `group` members at a time (a lax.map over the groups, the remainder in one vmap): all k at once holds k
    copies of every intermediate of the step (the trial GEMM's (rows, 4 Dt') output and its padded sector copies, both
    walker einsums), which peaked at 45.9 GB at chi_T 2048 and walker bond 16 with 5 walkers per chunk."""
    def one(E):
        Y = step(E)  # (a, b, p, t) on the other bond of the site
        return Y.sum(axis=2), jnp.einsum("cdpt,cdt,p->", Y, closing, sz)

    k = stack.shape[0]
    main = (k // group) * group
    moved, values = [], []
    if main:
        grouped = stack[:main].reshape((main // group, group) + stack.shape[1:])
        nxt, val = lax.map(jax.vmap(one), grouped)
        moved.append(nxt.reshape((main,) + nxt.shape[2:]))
        values.append(val.reshape(main))
    if main < k:
        nxt, val = jax.vmap(one)(stack[main:])
        moved.append(nxt)
        values.append(val)
    return jnp.concatenate(moved, axis=0), jnp.concatenate(values, axis=0)


def szsz_contract(alpha, dressed, trial, layout=None, group=None):
    """<trial|S^z_i S^z_j|walker> / <trial|walker> as an (L, L) matrix, on dense walker legs (engine.szsz_contract).

    S^z is diagonal in the local basis, so an insertion is the weight SZ_LOCAL[p] on the physical index p that _forward
    and _backward keep. Every pair (i, j) needs an environment with S^z at i carried to j, so a single sweep costs
    L (L - 1) / 2 site steps (630 on the 6x6, against 36 for an overlap). Here the two halves meet at the middle bond m:
    - a left sweep carries the plain environment (all the diagonals (k, k), the double insertion SZ_LOCAL**2 against the
      right environments) and, up to m, a stack of left environments with one S^z at sites i < m: moving it through site
      k gives the pairs (i, k), i < k < m;
    - a right sweep from the last site down to m carries a stack of right environments with one S^z at sites j >= m:
      moving it through site k gives the pairs (k, j), m <= k < j, against the plain left environment at bond k;
    - every pair (i, j), i < m <= j, is then the inner product of the two stacks at bond m.
    That is about L**2 / 4 + 3 L site steps (about 400 on the 6x6) instead of L**2 / 2 + L, with stacks of at most L / 2
    members; measured 1.29x faster at trial bond 2048 / measurement bond 16 and 1.37x at 1024 / 64 (the steps saved were
    near the chain's right end, where the bonds are small). An optimization barrier runs the right sweep after the left
    one. `group` stack members are moved at a time (default SZSZ_GROUP, _move_stack: it bounds the intermediates, not
    the result). The gauges of the walker cancel in the ratio, as in the local energy."""
    group = max(int(SZSZ_GROUP if group is None else group), 1)
    sz, sz2 = jnp.asarray(engine.SZ_LOCAL), jnp.asarray(engine.SZ_LOCAL ** 2)
    n = len(alpha)
    middle = n // 2
    sites = _sites(layout, n)
    right = right_environments(alpha, dressed, trial, layout)
    upper, diagonal = jnp.zeros((n, n)), []
    left, lefts = jnp.ones((1, 1, 1)), {}  # lefts[k]: the plain left environment at bond k, for k >= middle
    stack = None  # (k, Da, Db, Dt): left environments with one S^z at sites 0..k-1, k <= middle
    for site, (A, Bs, T, sl) in enumerate(zip(alpha, dressed, trial, sites)):
        if site >= middle:
            lefts[site] = left
        Y = _forward(left, T, A, Bs, sl)  # (a', b', p, t')
        diagonal.append(jnp.einsum("cdpt,cdt,p->", Y, right[site + 1], sz2))
        if site < middle:
            opened = jnp.einsum("cdpt,p->cdt", Y, sz)
            if stack is None:
                stack = opened[None]
            else:
                moved, values = _move_stack(stack, lambda E, T=T, A=A, Bs=Bs, sl=sl: _forward(E, T, A, Bs, sl),
                                            right[site + 1], sz, group)
                upper = upper.at[jnp.arange(site), site].set(values)
                stack = jnp.concatenate((moved, opened[None]), axis=0)
        left = Y.sum(axis=2)
    # The right sweep needs nothing of the left one but the plain left environments, so XLA may run both at once and
    # hold both sweeps' intermediates (the peak at walker bond 64, trial bond 1024, chunk 4 went 25.3 -> 48.5 GB). The
    # barrier starts the right sweep (all of whose inputs below come out of it) once the left one is done.
    stack, lefts, right, upper, diagonal = lax.optimization_barrier((stack, lefts, right, upper, diagonal))
    stack_right = None  # (n - k, Da, Db, Dt): right environments with one S^z at sites k..n-1, ascending
    for site in range(n - 1, middle - 1, -1):
        A, Bs, T, sl = alpha[site], dressed[site], trial[site], sites[site]
        opened = jnp.einsum("abpt,p->abt", _backward(right[site + 1], T, A, Bs, sl), sz)
        if stack_right is None:
            stack_right = opened[None]
        else:
            moved, values = _move_stack(stack_right, lambda R, T=T, A=A, Bs=Bs, sl=sl: _backward(R, T, A, Bs, sl),
                                        lefts[site], sz, group)
            upper = upper.at[site, jnp.arange(site + 1, n)].set(values)
            stack_right = jnp.concatenate((opened[None], moved), axis=0)
    upper = upper.at[:middle, middle:].set(jnp.einsum("iabt,jabt->ij", stack, stack_right))
    return (upper + upper.T + jnp.diag(jnp.stack(diagonal))) / right[0][0, 0, 0]


# ============================================================================
# <S^z_i S^z_j> with GEMMs: szsz_contract's stacks without the physical index
# ============================================================================
#
# szsz_contract moves every stack member with _forward / _backward, which keep the physical index p (4x the
# environment) through einsums XLA transposes first, and gets each pair value from that p-resolved output. Here a
# member only needs the plain transfer: the S^z of the pair's second site is a right (left) environment computed once
# per site (Rsz, Lsz below), and the pair value is the inner product of the member with it. The transfers apply the
# fermionic sign to the intermediate, as _forward_mpo_gather does, so each site is the trial GEMM, one elementwise pass
# and two GEMMs. Environments carry a member axis k: left (a, b, k, t), right (b, a, k, t), the layouts the batched
# GEMMs write.

SZSZ_KERNEL = os.environ.get("TROT_SZSZ_KERNEL", "gemm")  # "gemm" (szsz_gemm) or "einsum" (szsz_contract)
# TROT_SZSZ_FILL (default 0 since 2026-11-20; 1: the zero fills back): with the walker GEMMs on label blocks
# (TROT_TRIAL_GEMM blocked or cublas) szsz_gemm's transfers leave their outputs undefined outside the rows' sectors
# instead of zero-filling them (contract_left / contract_right with fill=False; the fills were 6.6% of a pair-key 8x8
# measurement, up to 1 GiB per stack move, profile 7506482). The einsums that read environments or stacks whole mask
# them to the rows' sectors (_sector_mask, a where: an unwritten entry, even NaN, never gets through); the transfers
# read nothing else. The same values. Part of the 455 -> 330 s of job 7509621 (with TROT_CUBLAS_GROUPED and
# TROT_FIELD_COMPACT; their shares: profiles 7509623 / 7509625).
SZSZ_FILL = os.environ.get("TROT_SZSZ_FILL", "0") != "0"
# TROT_SZSZ_BARRIER=1 (opt-in since 2026-11-20): szsz_gemm with an optimization barrier after every site step, so each
# step's pair values are computed before the next step and its stack dies there. Without it, the 10x10 measurement
# program (rotated chi_T 2048 trial, measurement bond 64, one walker per chunk) is 100.6 GiB, against 20.1 GiB
# without szsz (jobs 7512865 / 7512864). Its scheduled HLO (XLA dump of 7512865) runs the pair reductions
# "abmt,bat->m" and "abt,bamt->m" of every step at the end of their sweep. Each is fused with the concatenation of
# that step's stack pieces, so the stacks of all steps are alive at once: ~sum_k k environments, quadratic in the
# sites (64 MiB each at 10x10). The same values, summed in the same order.
# With the barriers alone (jobs 7513575 / 7513576, 2026-11-20): 10x10 measurement 100.57 -> 73.08 GiB; 8x8 rotated
# 27.92 -> 22.71 GiB, 683.7 s/block against 657.0 (+4%), energies identical. At the 10x10 peak (its buffer
# assignment) 38 GiB were the copies of lax.map's zero output buffer: one per stack move of 2-3 groups, all scheduled
# early in the sweep, before their steps ran, plus 5 GiB of the shared zeros. So with the flag _move_members maps
# through _map_from_data, whose buffer is made from the step's own data.
SZSZ_BARRIER = os.environ.get("TROT_SZSZ_BARRIER", "0") != "0"


def column_keys(layout, bond) -> np.ndarray:
    """(Dt,) int32: the sector key of each trial state of the bond in the environments' order (layout.sectors)."""
    sectors = layout.sectors[bond]
    if not sectors:
        return np.zeros(0, np.int32)
    return np.concatenate([np.full(stop - start, key, np.int32) for key, start, stop in sectors])


def row_keys(labels, bond):
    """(Da, Db) int32: the keys n_a stride + n_b of a walker's rows (a, b) on a bond, from keyed_labels' labels."""
    return (jnp.round(labels[0][bond]).astype(jnp.int32)[:, None]
            + jnp.round(labels[1][bond]).astype(jnp.int32)[None, :])


def _sector_mask(x, labels, layout, bond, transposed=False):
    """x (d1, d2, [members,] Dt) on a bond with rows (a, b) (transposed: (b, a)) zero outside each row's trial sector:
    what a zero-filled environment holds, from one without the fill."""
    key = row_keys(labels, bond)
    keep = (key.T if transposed else key)[:, :, None] == jnp.asarray(column_keys(layout, bond))[None, None, :]
    if x.ndim == 4:
        keep = keep[:, :, None, :]
    return jnp.where(keep, x, jnp.zeros((), x.dtype))
SZ_WEIGHTS = np.stack([np.ones(4), engine.SZ_LOCAL, engine.SZ_LOCAL ** 2])  # on p: 1, S^z, (S^z)^2


def _left_transfer(E, T, A, B, signs, weights, site=None, grouped=None):
    """Left environments E (Da, Db, k, Dt) through one site, each physical state p weighted by weights[w, p] (W, 4) and
    summed: (Da', Db', k W, Dt'), member m with weight w at m W + w. B is the beta tensor undressed, signs its (Db, 2)
    sign factors (_parity_signs). The trial GEMM on the rows (a, b, k); one elementwise pass applies the weights and
    signs[b, n_alpha] and writes (a, n_alpha, b, n_beta, k, W, t'); one GEMM contracts (a, n_alpha) with the alpha
    tensor, and one, batched over a', contracts (b, n_beta) with the beta tensor in the output's layout. grouped:
    _trial_gemm's (the labels of a and b)."""
    Da, Db, k, Dt = E.shape
    X = E.reshape(Da * Db * k, Dt)
    n_weights = weights.shape[0]
    if _fused(grouped):  # the weights and the sign inside the kernel, written in the layout below
        n_a, n_b, fspec, _, n_groups = grouped[:5]
        blocked = len(grouped) > 5
        Y = _fused_apply(X.dtype)(X, n_a, n_b, None, grouped_gemm.weight_terms(k, weights), signs, fspec,
                           grouped_gemm.pack_blocks(T[0]), n_groups=n_groups, layout="left",
                           fill=not blocked)
        if blocked:  # the walker GEMMs on label blocks too: (a', b', k W, t'); grouped[7] False: no zero fill
            return grouped_gemm.contract_left(Y, A, B, n_a, n_b, *grouped[5:7], None, fspec,
                                              fill=len(grouped) <= 7 or bool(grouped[7]))
        Y = Y.reshape(Da, 2, Db, 2, k, n_weights, -1)
    else:
        Z = X @ T[0] if site is None else _trial_gemm(X, T[0], site.forward, site.right_widths, grouped)
        Z = Z.reshape(Da, Db, k, 2, 2, 1, -1)  # (a, b, k, n_beta, n_alpha, 1, t'), p = n_alpha + 2 n_beta
        f = weights.reshape(n_weights, 2, 2).transpose(1, 2, 0)[None, None, None, :, :, :, None]  # (n_beta, n_alpha, W)
        Y = (Z * f * signs[None, :, None, None, :, None, None]).transpose(0, 4, 1, 3, 2, 5, 6)  # (a, i, b, j, k, W, t')
    H = jnp.tensordot(A, Y, axes=([0, 1], [0, 1]))  # (a', b, n_beta, k, W, t')
    Bc = jnp.broadcast_to(B, (H.shape[0],) + B.shape)  # (a', b, n_beta, b')
    out = lax.dot_general(Bc, H, (((1, 2), (1, 2)), ((0,), (0,))))  # (a', b', k, W, t')
    return out.reshape(out.shape[0], out.shape[1], k * n_weights, -1)


def _right_transfer(R, T, A, B, signs, weights, site=None, grouped=None):
    """Right environments R (Db', Da', k, Dt') through one site, weighted as _left_transfer: (Db, Da, k W, Dt), the
    beta bond first. The trial GEMM on the rows (b', a', k); one elementwise pass applies the weights and writes
    (n_beta, b', a', n_alpha, k, W, t); one GEMM contracts (n_beta, b') with the beta tensor; the sign
    signs[b, n_alpha] goes on the alpha tensor (a (Db, Da, Da', 2) array) and one GEMM, batched over b, contracts
    (a', n_alpha) in the output's layout. grouped: _trial_gemm's (the labels of b' and a', in that order)."""
    Dd, Dc, k, Dt = R.shape
    X = R.reshape(Dd * Dc * k, Dt)
    n_weights = weights.shape[0]
    if _fused(grouped):  # the weights inside the kernel, written in the layout below (the sign goes on A below)
        n_bp, n_ap, fspec, _, n_groups = grouped[:5]
        blocked = len(grouped) > 5
        V = _fused_apply(X.dtype)(X, n_bp, n_ap, None, grouped_gemm.weight_terms(k, weights), None, fspec,
                           grouped_gemm.pack_blocks(T[1]), n_groups=n_groups, layout="right",
                           fill=not blocked)
        if blocked:  # the walker GEMMs on label blocks too: (b, a, k W, t); next rows (n_b, n_a) of the left bond
            n_b, n_a = grouped[5:7]
            return grouped_gemm.contract_right(V, A, B, signs, n_a, n_b, n_ap, n_bp, fspec,
                                               fill=len(grouped) <= 7 or bool(grouped[7]))
        V = V.reshape(2, Dd, Dc, 2, k, n_weights, -1)
    else:
        U = X @ T[1] if site is None else _trial_gemm(X, T[1], site.backward, site.left_widths, grouped)
        U = U.reshape(Dd, Dc, k, 2, 2, 1, -1)  # (b', a', k, n_beta, n_alpha, 1, t)
        f = weights.reshape(n_weights, 2, 2).transpose(1, 2, 0)[None, None, None, :, :, :, None]
        V = (U * f).transpose(3, 0, 1, 4, 2, 5, 6)  # (n_beta, b', a', n_alpha, k, W, t)
    V = jnp.tensordot(B, V, axes=([1, 2], [0, 1]))  # (b, a', n_alpha, k, W, t)
    As = A.transpose(0, 2, 1)[None] * signs[:, None, None, :]  # (b, a, a', n_alpha)
    out = lax.dot_general(As, V, (((2, 3), (1, 2)), ((0,), (0,))))  # (b, a, k, W, t)
    return out.reshape(out.shape[0], out.shape[1], k * n_weights, -1)


def _map_from_data(f, xs):
    """lax.map(f, xs) over axis 0, with an output buffer that cannot exist before xs does. lax.map writes into a zero
    buffer that XLA shares among all maps of one shape (CSE) and copies once per map; in szsz_gemm XLA scheduled those
    copies at the start of the sweep (SZSZ_BARRIER: 38 GiB of the 10x10 peak). Here the first item is mapped outside
    the loop and broadcast into the buffer, and the loop writes the others (each entry once)."""
    first = f(xs[0])
    n = xs.shape[0]
    if n == 1:
        return first[None]
    out = jnp.broadcast_to(first[None], (n,) + first.shape)
    return lax.fori_loop(1, n, lambda i, buf: lax.dynamic_update_index_in_dim(buf, f(xs[i]), i, 0), out)


def _move_members(stack, transfer, group):
    """transfer (plain, one weight) of a stack's members (axis 2), `group` at a time: a lax.map over the groups and the
    remainder at once (it bounds the intermediates, ~4 environments per member, not the result). With
    TROT_SZSZ_BARRIER=1 the map is _map_from_data's."""
    k = stack.shape[2]
    main = (k // group) * group
    parts = []
    if main:
        grouped = jnp.moveaxis(stack[:, :, :main].reshape(stack.shape[:2] + (main // group, group) + stack.shape[3:]),
                               2, 0)
        moved = (_map_from_data if SZSZ_BARRIER else lax.map)(transfer, grouped)  # (groups, d1, d2, group, t')
        parts.append(jnp.moveaxis(moved, 0, 2).reshape(moved.shape[1:3] + (main,) + moved.shape[4:]))
    if main < k:
        parts.append(transfer(stack[:, :, main:]))
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=2)


def szsz_gemm(alpha, beta, signs, trial, layout=None, group=None, labels=None):
    """<trial|S^z_i S^z_j|walker> / <trial|walker> as an (L, L) matrix, szsz_contract's meet-in-the-middle with the
    transfers above (beta and signs as dense_converter(plan, signed=True) gives them; labels, the walker's bond labels
    of dense_converter(plan, labelled=True): with TROT_TRIAL_GEMM=grouped the trial GEMMs skip the rows that cannot be
    nonzero).

    A right sweep stores, at every bond k, Rsz[k] and Rsz2[k]: the right environment with S^z (and (S^z)^2) on site k,
    one transfer with three weights per site. A left sweep then gives the diagonal <Lplain[k], Rsz2[k]>, moves the
    stack of left environments with S^z at sites i < k up to the middle bond m (pairs (i, k): <stack, Rsz[k]>) and
    keeps Lsz[k], the left environment at bond k + 1 with S^z on site k, for k >= m. A right sweep from the last site
    down to m moves the stack of right environments with S^z at sites j > k (pairs (k, j): <Lsz[k], stack>), opened
    with Rsz[k]; the pairs across m are the inner products of the two stacks. Every pair is the same contraction as in
    szsz_contract, summed in another order. `group` stack members move at a time (default SZSZ_GROUP). With
    TROT_SZSZ_BARRIER=1 every site step ends in an optimization barrier, so at most one stack (and its move) is alive
    at a time (SZSZ_BARRIER)."""
    group = max(int(SZSZ_GROUP if group is None else group), 1)
    dtype = alpha[0].dtype  # float64, or float32 with TROT_MEASURE_PRECISION: every seed below in it
    weights, plain = jnp.asarray(SZ_WEIGHTS, dtype), jnp.ones((1, 4), dtype)
    n = len(alpha)
    middle = n // 2
    sites = _sites(layout, n)
    forward, backward = _grouped_specs(layout, labels, "forward"), _grouped_specs(layout, labels, "backward")
    labels, bound = keyed_labels(labels, layout), label_bound(layout, n)  # pair keys: alpha labels times the stride
    # TROT_SZSZ_FILL=0: the label-block transfers leave their outputs unfilled; what is read whole is masked
    nofill = not SZSZ_FILL and forward is not None and backward is not None and TRIAL_GEMM in BLOCKED

    def rows(transfer, k):  # the grouped argument of site k: left rows (a, b, member), right rows (b', a', member)
        if transfer is _left_transfer:
            return None if forward is None else _site_rows(labels[0][k], labels[1][k], forward[k], None, bound,
                                                           (labels[0][k + 1], labels[1][k + 1]), fill=not nofill)
        return None if backward is None else _site_rows(labels[1][k + 1], labels[0][k + 1], backward[k], None, bound,
                                                        (labels[1][k], labels[0][k]), fill=not nofill)

    def whole(x, bond, transposed=False):  # an environment or stack read whole: its rows' sectors (nofill only)
        return _sector_mask(x, labels, layout, bond, transposed) if nofill else x

    step_barrier = lax.optimization_barrier if SZSZ_BARRIER else (lambda x: x)  # TROT_SZSZ_BARRIER: see SZSZ_BARRIER
    R, Rsz, Rsz2 = jnp.ones((1, 1, 1, 1), dtype), [None] * n, [None] * n
    for k in range(n - 1, -1, -1):
        out = _right_transfer(R, trial[k], alpha[k], beta[k], signs[k], weights, sites[k],
                              rows(_right_transfer, k))  # (b, a, 3, t)
        R, Rsz[k], Rsz2[k] = step_barrier((out[:, :, 0:1], out[:, :, 1:2], out[:, :, 2:3]))  # slices stored, out freed
    overlap = R[0, 0, 0, 0]

    def mover(transfer, k):
        return lambda S: transfer(S, trial[k], alpha[k], beta[k], signs[k], plain, sites[k], rows(transfer, k))

    upper, diagonal = jnp.zeros((n, n)), []
    left, stack, Lsz = jnp.ones((1, 1, 1, 1), dtype), None, {}  # stack: (a, b, k, t), S^z at sites 0..k-1, at bond k
    for k in range(n):
        diagonal.append(jnp.einsum("abt,bat->", whole(left[:, :, 0], k), whole(Rsz2[k][:, :, 0], k, True)))
        if stack is not None and k < middle:
            upper = upper.at[jnp.arange(k), k].set(jnp.einsum("abmt,bat->m", whole(stack, k),
                                                              whole(Rsz[k][:, :, 0], k, True)))
        out = _left_transfer(left, trial[k], alpha[k], beta[k], signs[k], weights[:2], sites[k],
                             rows(_left_transfer, k))  # (a, b, 2, t')
        left, opened = out[:, :, 0:1], out[:, :, 1:2]
        if k < middle:
            stack = opened if stack is None else jnp.concatenate(
                (_move_members(stack, mover(_left_transfer, k), group), opened), axis=2)
        else:
            Lsz[k] = opened
        # this step's diagonal and pair values before the next step reads left / stack: the old stack dies here
        left, stack, Lsz, upper, diagonal = step_barrier((left, stack, Lsz, upper, diagonal))
    # As in szsz_contract: the right stack needs only stored environments, so the barrier keeps XLA from running it
    # alongside the left sweep (both sweeps' intermediates at once).
    if SZSZ_BARRIER:  # only the Rsz[k] the right sweep reads (k >= middle): the left sweep's died with their steps
        stack, Lsz, kept, upper, diagonal = lax.optimization_barrier((stack, Lsz, Rsz[middle:], upper, diagonal))
        Rsz = [None] * middle + list(kept)
    else:
        stack, Lsz, Rsz, upper, diagonal = lax.optimization_barrier((stack, Lsz, Rsz, upper, diagonal))
    stack_right = None  # (b, a, k, t): S^z at sites k..n-1, ascending, at bond k
    for k in range(n - 1, middle - 1, -1):
        if stack_right is None:
            stack_right = Rsz[k]
            continue
        upper = upper.at[k, jnp.arange(k + 1, n)].set(jnp.einsum("abt,bamt->m", whole(Lsz[k][:, :, 0], k + 1),
                                                                 whole(stack_right, k + 1, True)))
        stack_right = jnp.concatenate((Rsz[k], _move_members(stack_right, mover(_right_transfer, k), group)), axis=2)
        stack_right, upper = step_barrier((stack_right, upper))  # as in the left sweep
    upper = upper.at[:middle, middle:].set(jnp.einsum("abit,bajt->ij", whole(stack, middle),
                                                      whole(stack_right, middle, True)))
    return (upper + upper.T + jnp.diag(jnp.stack(diagonal))) / overlap


# ============================================================================
# Site-diagonal one-body observables (the densities) with szsz_gemm's transfers
# ============================================================================

DENSITY_WEIGHTS = np.stack([engine.N_UP_LOCAL, engine.N_DN_LOCAL])  # on p: n_up, n_dn (trot.meas.mps's spin_density)


def site_weights_gemm(alpha, beta, signs, trial, layout=None, weights=None, labels=None):
    """<trial|w_i|walker> / <trial|walker> for site-diagonal weights w (W, 4) on p = n_alpha + 2 n_beta, as a (W, L)
    array: by default DENSITY_WEIGHTS, the mixed <n_i,up>, <n_i,dn> of the spin_density observable (on dense walker
    legs; the sector engine's is engine.site_weights_contract). Two sweeps with szsz_gemm's transfers: a right sweep
    with the weights (1, w) at every site keeps, at every bond k, the right environment with w on site k (one transfer
    with 1 + W weights per site, the plain one carried on), and a plain left sweep closes each with the left environment
    at bond k. beta, signs and labels as szsz_gemm takes them (dense_converter(plan, labelled=True)); TROT_TRIAL_GEMM
    and TROT_SZSZ_FILL act as in szsz_gemm. The gauges of the walker cancel in the ratio."""
    dtype = alpha[0].dtype
    weights = jnp.asarray(DENSITY_WEIGHTS if weights is None else weights, dtype)
    plain = jnp.ones((1, 4), dtype)
    with_plain = jnp.concatenate([plain, weights], axis=0)  # (1 + W, 4): member 0 the plain environment
    n = len(alpha)
    sites = _sites(layout, n)
    forward, backward = _grouped_specs(layout, labels, "forward"), _grouped_specs(layout, labels, "backward")
    labels, bound = keyed_labels(labels, layout), label_bound(layout, n)
    nofill = not SZSZ_FILL and forward is not None and backward is not None and TRIAL_GEMM in BLOCKED

    def rows(transfer, k):  # as szsz_gemm's: left rows (a, b, member), right rows (b', a', member)
        if transfer is _left_transfer:
            return None if forward is None else _site_rows(labels[0][k], labels[1][k], forward[k], None, bound,
                                                           (labels[0][k + 1], labels[1][k + 1]), fill=not nofill)
        return None if backward is None else _site_rows(labels[1][k + 1], labels[0][k + 1], backward[k], None, bound,
                                                        (labels[1][k], labels[0][k]), fill=not nofill)

    def whole(x, bond, transposed=False):  # an environment read whole: its rows' sectors (nofill only)
        return _sector_mask(x, labels, layout, bond, transposed) if nofill else x

    R, Rw = jnp.ones((1, 1, 1, 1), dtype), [None] * n
    for k in range(n - 1, -1, -1):
        out = _right_transfer(R, trial[k], alpha[k], beta[k], signs[k], with_plain, sites[k],
                              rows(_right_transfer, k))  # (b, a, 1 + W, t)
        R, Rw[k] = out[:, :, 0:1], out[:, :, 1:]
    overlap = R[0, 0, 0, 0]
    left, values = jnp.ones((1, 1, 1, 1), dtype), []
    for k in range(n):
        values.append(jnp.einsum("abt,bamt->m", whole(left[:, :, 0], k), whole(Rw[k], k, True)))
        if k < n - 1:
            left = _left_transfer(left, trial[k], alpha[k], beta[k], signs[k], plain, sites[k],
                                  rows(_left_transfer, k))  # (a, b, 1, t)
    return jnp.stack(values, axis=1) / overlap


# "walker" (_backward_summed) or "trial" (_backward, then the sum). Walker-first by default since 2026-10-29: 4 half
# steps of 200 walkers on the 8x8 at chi_T 2048 9.73 -> 8.24 s (jobs 7364937-38), the compile 636 -> 1137 s.
RIGHT_ENVS = os.environ.get("TROT_RIGHT_ENVS", "walker")
# "dense" or "grouped": the propagation's trial GEMMs (right environments, field sweep) on the rows that can be nonzero
# (grouped_gemm, as TROT_TRIAL_GEMM=grouped does for the measurement; the walker's labels come from
# dense_converter(plan, labelled=True)). Grouped right environments follow TROT_RIGHT_ENVS: walker-first through
# grouped_gemm.summed_trial_apply (the sum over the physical index inside the kernel, X read in place), or trial-first
# (_backward with the grouped trial GEMM, then the sum). "envs": the right environments grouped, the field sweep dense.
# 8x8 at walker bond 16: about 21% of the trial GEMMs' multiply-adds can be nonzero (job 7366493).
# "blocked": the unit fused kernel (no zero fill) and the walker einsums on label blocks too
# (grouped_gemm.forward_walker_blocks / backward_walker_blocks), the right environments trial-first.
# 8x8, 4 half steps of 200 walkers (jobs 7375439-41): dense 8.23 s, grouped (trial-first) 8.87, blocked 10.23, each
# walker's rows in tiles of their own (a few dozen rows per sector). Grouped trial-first with the walkers' rows pooled
# under vmap (grouped_gemm.grouped_trial_apply): 8.79 s (job 7388161). In the dense half step the trial GEMMs are 55% of
# the kernel time, the eigh 17%, the rest XLA fusions (trace 7388162). The walker-first grouped step is not timed yet.
# "cublas": grouped with the products in cuBLAS on the walkers' pooled rows (grouped_gemm.cublas_summed_apply for the
# walker-first right environments, the operand gathered through its column map by the custom call TrotMappedProducts;
# cublas_grouped_apply for the field sweep and the trial-first right environments). Written 2026-11-03, not timed.
PROP_GEMM = os.environ.get("TROT_PROP_GEMM", "dense")
PROP_GEMMS = ("dense", "grouped", "envs", "blocked", "cublas")


def _prop_mode(layout, labels):
    """PROP_GEMM where it applies (the trial in sector blocks, the walker's labels given), else None."""
    if PROP_GEMM not in PROP_GEMMS:
        raise ValueError(f"TROT_PROP_GEMM must be one of {PROP_GEMMS}, not {PROP_GEMM!r}")
    return None if PROP_GEMM == "dense" or layout is None or labels is None else PROP_GEMM


def _prop_specs(layout, labels, direction):
    """The layout's TrialSpecs (PROP_GEMM grouped, envs) or FusedSpecs (blocked) in a direction when the propagation's
    trial GEMMs run grouped, else None."""
    mode = _prop_mode(layout, labels)
    return None if mode is None else grouped_gemm.layout_specs(layout, direction, fused=mode == "blocked")


def _prop_rows(labels, spec, bond, other, bound, cublas=False):
    """A propagation step's grouped argument: rows on `bond` (labels (alpha, beta), keyed_labels'), the step's output
    on `other`: (n_alpha, n_beta, TrialSpec, None, cublas) for the grouped trial GEMM (cublas: its products in cuBLAS,
    TROT_PROP_GEMM=cublas), (n_alpha, n_beta, FusedSpec, n_alpha', n_beta', bound) for the blocked step (bound:
    label_bound, 2 L + 1 for number keys)."""
    if isinstance(spec, grouped_gemm.FusedSpec):
        return labels[0][bond], labels[1][bond], spec, labels[0][other], labels[1][other], int(bound)
    return labels[0][bond], labels[1][bond], spec, None, bool(cublas)


def right_environments(alpha, dressed, trial, layout=None, labels=None):
    """The right environments, right[k] for the sites k.. (right[L] = 1): each site the walker tensors first and the
    sum over the physical index inside the trial GEMM (_backward_summed), or with TROT_RIGHT_ENVS=trial the trial first
    and the physical index summed after the walker tensors (_backward). labels: the walker's bond labels; with
    TROT_PROP_GEMM=grouped or envs the trial GEMMs on the rows that can be nonzero: walker-first each row (a, b) through
    the left sector of n_a + n_b (summed_trial_apply), trial-first each row (a', b') through the right sector of
    n_a' + n_b'; blocked: trial-first on label blocks. With pair keys (sector_layout) a row's sector is that of its
    (n_a, n_b) itself (keyed_labels)."""
    if RIGHT_ENVS not in ("trial", "walker"):
        raise ValueError(f"TROT_RIGHT_ENVS must be 'trial' or 'walker', not {RIGHT_ENVS!r}")
    mode = _prop_mode(layout, labels)
    cublas = mode == "cublas"
    summed = (grouped_gemm.layout_specs(layout, "summed")
              if mode in ("grouped", "envs", "cublas") and RIGHT_ENVS == "walker" else None)
    specs = None if summed is not None else _prop_specs(layout, labels, "backward")
    labels, bound = keyed_labels(labels, layout), label_bound(layout, len(alpha))
    right = [jnp.ones((1, 1, 1))]
    sites = _sites(layout, len(alpha))
    for k in range(len(alpha) - 1, -1, -1):
        A, Bs, T, site = alpha[k], dressed[k], trial[k], sites[k]
        if summed is not None:  # rows (a, b) on bond k
            right.append(_backward_summed(right[-1], T, A, Bs, site, (labels[0][k], labels[1][k], summed[k], cublas)))
        elif specs is not None:
            grouped = _prop_rows(labels, specs[k], k + 1, k, bound, cublas)
            right.append(_backward(right[-1], T, A, Bs, site, grouped).sum(axis=2))
        elif RIGHT_ENVS == "walker":
            right.append(_backward_summed(right[-1], T, A, Bs, site))
        else:
            right.append(_backward(right[-1], T, A, Bs, site).sum(axis=2))
    return right[::-1]


# TROT_FIELD_COMPACT (default 1 since 2026-11-20, with TROT_PROP_GEMM=cublas; 0: the dense sweep; part of the 455 ->
# 330 s of job 7509621 with TROT_CUBLAS_GROUPED and TROT_SZSZ_FILL=0, energies identical): the field sweep's
# environments with sector-relative columns. A walker row (a, b) of a left environment is nonzero only in the trial sector of its key
# n_a stride + n_b, so it is stored from column 0 at the width of the bond's widest sector (W, 530 of 2048 on the 8x8 at
# chi_T 2048 with pair keys, 1033 with number keys) instead of the bond's Dt columns. The walker tensors keep the
# alignment: A[a, i, c] vanishes unless n_c = n_a + i and B[b, j, i, d] unless n_d = n_b + j, so every a (b) a row
# (c, b) ((c, d)) sums over has the same target sector, at the same relative columns. The trial GEMM reads the
# compact rows (start 0) and writes its products sector-relative (grouped_gemm.compact_grouped_apply), the right
# environment is gathered to the same columns, and both walker einsums (28 of ~160 s of an 8x8 block's propagation,
# profile 7505468) and the marginals run on W instead of Dt columns. The same products and sums, without the zeros.
FIELD_COMPACT = os.environ.get("TROT_FIELD_COMPACT", "1") == "1"
_COMPACT = {}  # id(layout) -> (layout, tables): a SectorLayout holds a dict, so it is not hashable


class CompactSite(NamedTuple):
    """A site of the compact field sweep: spec, the forward TrialSpec with sector-relative input columns (start 0,
    in_cols w_in); columns, grouped_gemm.compact_columns of its forward entries; w_in, w_out the widest sectors of
    its left and right bonds."""
    spec: object
    columns: np.ndarray
    w_in: int
    w_out: int


def compact_tables(layout):
    """(sites, bonds) of the compact field sweep, cached per layout: per site a CompactSite, per bond (lo, start,
    width), the start and width of the sector of key lo + i in the environments' columns (width 0: no such sector)."""
    cached = _COMPACT.get(id(layout))
    if cached is not None and cached[0] is layout:
        return cached[1]
    widths = [max((stop - start for _, start, stop in sectors), default=1) for sectors in layout.sectors]
    specs = grouped_gemm.layout_specs(layout, "forward")
    sites = tuple(CompactSite(spec._replace(start=(0,) * len(spec.N), in_cols=int(widths[i])),
                              grouped_gemm.compact_columns(site.forward, len(spec.N), int(widths[i + 1])),
                              int(widths[i]), int(widths[i + 1]))
                  for i, (site, spec) in enumerate(zip(layout.sites, specs)))
    bonds = []
    for sectors in layout.sectors:
        keys = [key for key, _, _ in sectors] or [0]
        lo, hi = min(keys), max(keys)
        start, width = np.zeros(hi - lo + 1, np.int64), np.zeros(hi - lo + 1, np.int64)
        for key, first, stop in sectors:
            start[key - lo], width[key - lo] = first, stop - first
        bonds.append((int(lo), start, width))
    tables = (sites, tuple(bonds))
    _COMPACT[id(layout)] = (layout, tables)
    return tables


def compact_rows(E, key, bond_table, w):
    """E (Da, Db, Dt) gathered sector-relative: (Da, Db, w), row (a, b) its sector's columns of key[a, b] from 0,
    zeros past the sector's width (and for a key with no sector)."""
    lo, start, width = bond_table
    index = key - lo
    inside = (index >= 0) & (index < len(start))
    index = jnp.clip(index, 0, len(start) - 1)
    first = jnp.where(inside, jnp.asarray(start)[index], 0)
    size = jnp.where(inside, jnp.asarray(width)[index], 0)
    u = jnp.arange(w)
    column = jnp.clip(first[:, :, None] + u, 0, E.shape[2] - 1)
    return jnp.where(u < size[:, :, None], jnp.take_along_axis(E, column, axis=2), jnp.zeros((), E.dtype))


def _field_sweep_compact(ca, cb, randoms, alpha, dressed, prefactor, right, overlap_in, labels, *, hs, diagonal,
                         weight_floor, trial, layout):
    """field_sweep with sector-relative environments (FIELD_COMPACT): labels keyed (keyed_labels). The same proposals,
    fields, overlap, weight and nodes as the dense sweep, the sums over the trial bond taken over the rows' sectors."""
    sites, bonds = compact_tables(layout)
    left = jnp.ones((1, 1, 1))  # bond 0: one sector of width 1
    overlap, log_weight = overlap_in, jnp.zeros(())
    nodes = jnp.zeros((), jnp.int64)
    fields = []
    for site, (A, Bs, T, cs) in enumerate(zip(alpha, dressed, trial, sites)):
        Da, Db = A.shape[0], Bs.shape[0]
        g = grouped_gemm.row_sectors(labels[0][site], labels[1][site], cs.spec)
        Z = grouped_gemm.compact_grouped_apply(left.reshape(Da * Db, cs.w_in), g, cs.spec,
                                               grouped_gemm.pack_blocks(T[0]), cs.columns)
        Z = Z.reshape(Da, Db, 2, 2, cs.w_out)  # (a, b, n_beta, n_alpha, u), p = n_alpha + 2 n_beta
        H = jnp.einsum("abjiu,aic->cbjiu", Z, A)
        Y = jnp.einsum("cbjiu,bjid->cdjiu", H, Bs)
        Y = Y.reshape(Y.shape[0], Y.shape[1], 4, cs.w_out)  # (c, d, p, u)
        R = compact_rows(right[site + 1], row_keys(labels, site + 1), bonds[site + 1], cs.w_out)
        marginal = jnp.einsum("cdpu,cdu->p", Y, R)
        site_diagonal = diagonal[site] if hs.ndim == 3 else diagonal
        proposed = prefactor * (site_diagonal @ marginal)
        ratios = engine.constrain_ratio(proposed / overlap, weight_floor)
        nodes += jnp.sum(ratios <= 0.0, dtype=jnp.int64)
        field, norm = engine.sample_hs_field(ratios[0], ratios[1], randoms[site])
        overlap = proposed[field]
        log_weight += jnp.log(norm)
        fields.append(field)
        left = jnp.einsum("p,cdpu->cdu", site_diagonal[field], Y)
    ca, cb = engine.apply_fields(ca, cb, hs, jnp.stack(fields))
    return ca, cb, overlap, jnp.exp(log_weight), nodes


def field_sweep(ca, cb, randoms, alpha, dressed, prefactor, right, overlap_in, labels=None, *, hs, weight_floor, trial,
                layout=None):
    """The diagonal HS sweep of one walker (engine.field_sweep) on dense environments: at each site the four physical
    marginals give both field proposals, one field is sampled, and the left environment absorbs the chosen diagonal
    factor. labels: the walker's bond labels, for the grouped trial GEMMs of TROT_PROP_GEMM=grouped or blocked (envs
    keeps the sweep dense); with TROT_PROP_GEMM=cublas and TROT_FIELD_COMPACT=1 the environments sector-relative
    (_field_sweep_compact)."""
    engine.check_hs_walkers(hs, ca)
    diagonal = engine.hs_diagonal(hs)  # (2, 4) or (L, 2, 4), including the charge-field scalar
    mode = _prop_mode(layout, labels)
    if FIELD_COMPACT and mode == "cublas":
        return _field_sweep_compact(ca, cb, randoms, alpha, dressed, prefactor, right, overlap_in,
                                    keyed_labels(labels, layout), hs=hs, diagonal=diagonal,
                                    weight_floor=weight_floor, trial=trial, layout=layout)
    specs = None if mode == "envs" else _prop_specs(layout, labels, "forward")
    labels, bound = keyed_labels(labels, layout), label_bound(layout, len(alpha))
    left = jnp.ones((1, 1, 1))
    overlap, log_weight = overlap_in, jnp.zeros(())
    nodes = jnp.zeros((), jnp.int64)
    fields = []
    for site, (A, Bs, T, sl) in enumerate(zip(alpha, dressed, trial, _sites(layout, len(alpha)))):
        grouped = None if specs is None else _prop_rows(labels, specs[site], site, site + 1, bound,
                                                        mode == "cublas")
        Y = _forward(left, T, A, Bs, sl, grouped)  # (a', b', p, t')
        marginal = jnp.einsum("cdpt,cdt->p", Y, right[site + 1])
        site_diagonal = diagonal[site] if hs.ndim == 3 else diagonal
        proposed = prefactor * (site_diagonal @ marginal)
        ratios = engine.constrain_ratio(proposed / overlap, weight_floor)
        nodes += jnp.sum(ratios <= 0.0, dtype=jnp.int64)
        field, norm = engine.sample_hs_field(ratios[0], ratios[1], randoms[site])
        overlap = proposed[field]
        log_weight += jnp.log(norm)
        fields.append(field)
        left = jnp.einsum("p,cdpt->cdt", site_diagonal[field], Y)
    ca, cb = engine.apply_fields(ca, cb, hs, jnp.stack(fields))
    return ca, cb, overlap, jnp.exp(log_weight), nodes


# ============================================================================
# The kernels of a dense walker plan
# ============================================================================

def dense_converter(plan, signed=False, labelled=False):
    """convert(qa, qb) of a dense walker plan for one orthonormal walker: the alpha tensors, the beta tensors dressed
    with the fermionic sign of their labels, and the gauge product. signed=True: (alpha, beta, signs, gauge) instead,
    the beta tensors undressed and the (Db, 2) sign factors of their left labels (_parity_signs), which the MPO energy
    applies to its intermediate (_forward_mpo_gather). labelled=True: (alpha, beta, signs, gauge, labels), labels the
    bond labels (n_alpha per bond, n_beta per bond) for the grouped trial GEMMs (mpo_contract, szsz_gemm). Cached on
    the plan, all sharing the channel converters."""
    key = "dense_converter_labelled" if labelled else "dense_converter_signed" if signed else "dense_converter"
    convert = plan.caches.get(key)
    if convert is None:
        converters = _channel_converters(plan)

        def convert(qa, qb):
            alpha, alpha_charges, ga = converters[0].convert(qa)
            beta, charges, gb = converters[1].convert(qb)
            signs = [_parity_signs(q) for q in charges[:-1]]  # the labels left of each site
            if labelled:
                return alpha, beta, signs, ga * gb, (list(alpha_charges), list(charges))
            if signed:
                return alpha, beta, signs, ga * gb
            return alpha, [_dressed(B, s) for B, s in zip(beta, signs)], ga * gb

        plan.caches[key] = convert
    return convert


# "" (default): the plan's own gates and moves; "sector" or "sector_exact": every gram gate and move of a dense plan
# replaced by the sector-blocked SVD (trot.gmps.sector_svd), for the propagation's and the measurement's conversions alike
DENSE_FACTOR = os.environ.get("TROT_DENSE_FACTOR", "").strip()
if DENSE_FACTOR not in ("", "sector", "sector_exact"):
    raise ValueError(f"TROT_DENSE_FACTOR must be '', 'sector' or 'sector_exact', got {DENSE_FACTOR!r}")
# TROT_DENSE_BLOCK / TROT_DENSE_BLOCK_SOLVER: the sector blocks' side and solver for every dense plan (0 / "": the spec's);
# blocks above 32 run sector_svd.jacobi_svd on GPUs (cuSOLVER batches only up to 32)
DENSE_BLOCK = int(os.environ.get("TROT_DENSE_BLOCK", 0))
DENSE_BLOCK_SOLVER = os.environ.get("TROT_DENSE_BLOCK_SOLVER", "").strip()


def _channel_converters(plan):
    """The DenseConverter of each channel of a dense walker plan, made once and cached on the plan."""
    converters = plan.caches.get("dense_channel_converters")
    if converters is None:
        spec = plan.dense
        gate, move = spec.gate, spec.move
        if DENSE_FACTOR:  # TROT_DENSE_FACTOR: the gram gates and moves replaced, in the propagation and the measurement
            gate = DENSE_FACTOR if gate == "gram" else gate
            move = DENSE_FACTOR if move == "gram" else move
        converters = tuple(make_dense_converter(p, spec.chi, move, cans_lo=spec.cans_lo,
                                                gram_floor=spec.gram_floor, charge_gap=spec.gap(), eigh=spec.eigh,
                                                snap=spec.snap, gate=gate, block=DENSE_BLOCK or spec.block,
                                                window=spec.window,
                                                block_solver=DENSE_BLOCK_SOLVER or spec.block_solver,
                                                spill=spec.spill)
                           for p in plan.orbital_plans)
        plan.caches["dense_channel_converters"] = converters
    return converters


def dense_tangent_converter(plan):
    """convert(qa, qb, xa, xb, weight) of a dense walker plan for one orthonormal walker and directions x orthogonal to
    it: (alpha, beta, signs, labels, gauge, scales), the channels' tangent conversions (DenseConverter.tangent) as
    dense_converter(plan, labelled=True) gives a walker, each channel's last bond holding the walker and its
    derivative; scales (2,) the channels' scales. mpo_environment of them has the overlap at [0, 0], scale_a times the
    alpha derivative's at [1, 0], scale_b times the beta one's at [0, 1]. Cached on the plan."""
    key = "dense_tangent_converter"
    convert = plan.caches.get(key)
    if convert is None:
        converters = _channel_converters(plan)

        def convert(qa, qb, xa, xb, weight=1.0):
            alpha, alpha_charges, ga, sa = converters[0].tangent(qa, xa, weight)
            beta, charges, gb, sb = converters[1].tangent(qb, xb, weight)
            signs = [_parity_signs(q) for q in charges[:-1]]  # the labels left of each site
            return alpha, beta, signs, (list(alpha_charges), list(charges)), ga * gb, jnp.stack([sa, sb])

        plan.caches[key] = convert
    return convert


def dense_study_converter(plan, window=0, frozen=False, tie=0.0):
    """convert(qa, qb, counts=None) of a dense walker plan for one orthonormal walker, as dense_converter(plan,
    labelled=True), plus (the FD study and the frozen FD energy, fd_energy): (alpha, beta, signs, gauge, labels,
    spectra, counts) with
      spectra  per channel the Schmidt spectrum of every gate around its cut (DenseConverter.convert(spectrum=window),
               window states either side; empty dicts with window 0);
      counts   frozen: per channel (gates, charges) the kept states per charge at every gate (the frozen choice,
               dense_conversion._choose): chosen by the walker itself (its K largest, minus near-ties inside a charge
               within relative gap tie) with counts None, the given ones imposed otherwise; not frozen: None.
    Gram or jw gates for frozen. Cached on the plan per setting."""
    key = f"dense_study_converter_{int(window)}_{bool(frozen)}_{float(tie)!r}"
    convert = plan.caches.get(key)
    if convert is None:
        converters = _channel_converters(plan)

        def convert(qa, qb, counts=None):
            outs = []
            for c, q in enumerate((qa, qb)):
                options = dict(spectrum=window)
                if frozen:
                    options.update(counts=None if counts is None else counts[c], tie=float(tie))
                outs.append(converters[c].convert(q, **options))
            (alpha, alpha_charges, ga), (beta, charges, gb) = outs[0][:3], outs[1][:3]
            signs = [_parity_signs(q) for q in charges[:-1]]  # the labels left of each site
            spectra = (outs[0][3], outs[1][3]) if window else ({}, {})
            chosen = (outs[0][-1], outs[1][-1]) if frozen else None
            return alpha, beta, signs, ga * gb, (list(alpha_charges), list(charges)), spectra, chosen

        plan.caches[key] = convert
    return convert


def dense_excitation_converter(plan):
    """convert(qa, qb) of a dense walker plan for one walker's orthonormal determinants per channel, qa (1 + Na, L, Na)
    and qb (1 + Nb, L, Nb), the walker's own first: every determinant converted once by its channel's converter (its
    own truncation), then paired as (walker, walker), (alpha m, walker beta) for m = 1..Na and (walker alpha, beta m)
    for m = 1..Nb. Returns (alpha, beta, signs, gauge, labels) as dense_converter(plan, labelled=True) gives a walker,
    every leaf with a leading axis of the 1 + Na + Nb pairs: the excitation energy's overlaps
    (fd_energy.make_excitation_energy). Cached on the plan."""
    key = "dense_excitation_converter"
    convert = plan.caches.get(key)
    if convert is None:
        converters = _channel_converters(plan)

        def pair(alpha, alpha_charges, ga, beta, charges, gb):
            signs = [_parity_signs(q) for q in charges[:-1]]  # the labels left of each site
            return alpha, beta, signs, ga * gb, (list(alpha_charges), list(charges))

        def convert(qa, qb):
            na, nb = qa.shape[0] - 1, qb.shape[0] - 1
            ia = np.concatenate([np.arange(na + 1), np.zeros(nb, dtype=int)])  # each pair's alpha determinant
            ib = np.concatenate([np.zeros(na + 1, dtype=int), np.arange(1, nb + 1)])
            take = lambda tree, index: jax.tree_util.tree_map(lambda x: x[index], tree)
            alpha = take(jax.vmap(converters[0].convert)(qa), ia)
            beta = take(jax.vmap(converters[1].convert)(qb), ib)
            return jax.vmap(pair)(*alpha, *beta)

        plan.caches[key] = convert
    return convert


def make_dense_kernels(plan, overlap_plan: engine.DensePlan | None = None, energy=None) -> engine.Kernels:
    """The engine.Kernels of a dense walker plan (plan.dense a DenseSpec) for a trial whose blocks follow overlap_plan
    (dense_overlap_plan; None: the full matrices): batch_qr, overlaps, step_batch, probe and the one-walker overlap.
    energy "mpo": also the local energies <T|H|W>/<T|W> through the MPO (DeviceData.htrial holds mpo_device_blocks: the
    MPO's gathers, or its site tensors); None: the energies raise (use a measurement plan)."""
    overlap_plan = engine.DensePlan(int(plan.norb), dict(trial="dense")) if overlap_plan is None else overlap_plan
    layout = overlap_plan.layout
    convert = dense_converter(plan)
    labelled = dense_converter(plan, labelled=True)  # the labels feed the grouped trial GEMMs (TROT_TRIAL_GEMM)
    batch_qr = engine.make_batch_qr(engine.resolve_walker_qr(plan.walker_qr))

    def overlaps(ca, cb, data):
        qa, da = batch_qr(ca)
        qb, db = batch_qr(cb)

        def one(qa1, qb1):
            alpha, dressed, gauge = convert(qa1, qb1)
            return gauge * left_contract(alpha, dressed, data.trial, layout)
        return da * db * jax.vmap(one)(qa, qb)

    def step_batch(ca, cb, randoms, sweep, data, weight_floor):
        """As engine.make_kernels' step_batch: one conversion per walker, right environments and the overlap, with
        sweep also the HS field sweep. Returns walkers, overlap before and after the fields, weight factor, nodes."""
        qa, da = batch_qr(ca)
        qb, db = batch_qr(cb)

        def one(qa1, qb1):  # the labelled conversion: the labels feed the grouped trial GEMMs (TROT_PROP_GEMM)
            alpha, beta, signs, gauge, labels = labelled(qa1, qb1)
            dressed = [_dressed(B, s) for B, s in zip(beta, signs)]
            return alpha, dressed, labels, right_environments(alpha, dressed, data.trial, layout, labels), gauge
        alpha, dressed, labels, right, gauge = jax.vmap(one)(qa, qb)
        prefactor = da * db * gauge
        now = prefactor * right[0][:, 0, 0, 0]
        return fields(ca, cb, randoms, (alpha, dressed, labels), prefactor, right, now, sweep, data, weight_floor)

    def fields(ca, cb, randoms, converted, prefactor, right, now, sweep, data, weight_floor):
        """step_batch's end: with sweep the HS field sweep, without it the walkers as they are."""
        alpha, dressed, labels = converted

        def with_fields():
            sweep_one = partial(field_sweep, hs=data.hs, weight_floor=weight_floor, trial=data.trial, layout=layout)
            return jax.vmap(sweep_one)(ca, cb, randoms, alpha, dressed, prefactor, right, now, labels)

        def without():
            return ca, cb, now, jnp.ones_like(now), jnp.zeros(now.shape, jnp.int64)

        if isinstance(sweep, bool):
            ca2, cb2, after, factor, nodes = with_fields() if sweep else without()
        else:
            ca2, cb2, after, factor, nodes = lax.cond(sweep, with_fields, without)
        return ca2, cb2, now, after, factor, nodes

    def convert_batch(ca, cb):
        """step_batch's conversion alone, for all walkers at once (engine.make_half_step with TROT_CONVERT_ONCE=1 and
        walker chunks): the converted walkers (alpha tensors, dressed beta tensors, bond labels) and the prefactor
        det(R_a) det(R_b) gauge. As the sector engine's: each walker's conversion does not depend on the batch, so the
        values are step_batch's; the converted walkers of all of them are held at once (at walker bond 16 on the 8x8
        ~1 MB each), the right environments still in chunks."""
        qa, da = batch_qr(ca)
        qb, db = batch_qr(cb)

        def one(qa1, qb1):
            alpha, beta, signs, gauge, labels = labelled(qa1, qb1)
            return (alpha, [_dressed(B, s) for B, s in zip(beta, signs)], labels), gauge
        converted, gauge = jax.vmap(one)(qa, qb)
        return converted, da * db * gauge

    def sweep_batch(ca, cb, randoms, converted, prefactor, sweep, data, weight_floor):
        """step_batch after convert_batch, for a chunk of walkers: right environments, the overlap, the fields."""
        alpha, dressed, labels = converted
        right = jax.vmap(lambda a, d, n: right_environments(a, d, data.trial, layout, n))(alpha, dressed, labels)
        now = prefactor * right[0][:, 0, 0, 0]
        return fields(ca, cb, randoms, converted, prefactor, right, now, sweep, data, weight_floor)

    def energy_and_overlap(alpha, beta, signs, data, labels=None):
        """One converted walker's <T|H|W>/<T|W> and <T|W> (without det R and the gauge): one sweep through the MPO's
        gathers (the trial GEMMs grouped with TROT_TRIAL_GEMM=grouped), or with its site tensors
        (TROT_MPO_KERNEL=einsum) the einsum numerator over left_contract."""
        if is_mpo_gather(data.htrial[0]):
            overlap, numerator = mpo_contract(alpha, beta, signs, data.trial, data.htrial, layout, labels)
            return numerator / overlap, overlap
        dressed = [_dressed(B, s) for B, s in zip(beta, signs)]
        overlap = left_contract(alpha, dressed, data.trial, layout)
        return mpo_numerator(alpha, dressed, data.trial, data.htrial, layout) / overlap, overlap

    def local_energy(alpha, beta, signs, data, labels=None):
        return energy_and_overlap(alpha, beta, signs, data, labels)[0]

    def probe(ca, cb, data):
        qa, da = qr_with_det(ca)
        qb, db = qr_with_det(cb)
        alpha, beta, signs, gauge, labels = labelled(qa, qb)
        dressed = [_dressed(B, s) for B, s in zip(beta, signs)]
        overlap = da * db * gauge * left_contract(alpha, dressed, data.trial, layout)
        return dict(qa=qa, qb=qb, alpha=alpha, beta=dressed, gauges=gauge, overlap=overlap,
                    energy=None if energy is None else local_energy(alpha, beta, signs, data, labels))

    def overlap_one(ca, cb, data):
        return probe(ca, cb, data)["overlap"]

    def no_energy(*_):
        raise ValueError("this dense walker plan has no local energy: set measure_channel_chi (a sector measurement "
                         "plan) or energy_kernel='mpo'")

    if energy is None:
        energies = energy_one = energies_overlaps = no_energy
    else:
        def energies(ca, cb, data):
            qa, _ = batch_qr(ca)
            qb, _ = batch_qr(cb)

            def one(qa1, qb1):
                alpha, beta, signs, _, labels = labelled(qa1, qb1)
                return local_energy(alpha, beta, signs, data, labels)
            return jax.vmap(one)(qa, qb)

        def energies_overlaps(ca, cb, data):
            """energies and the overlaps (as overlaps computes them) from the same conversion."""
            qa, da = batch_qr(ca)
            qb, db = batch_qr(cb)

            def one(qa1, qb1):
                alpha, beta, signs, gauge, labels = labelled(qa1, qb1)
                e, overlap = energy_and_overlap(alpha, beta, signs, data, labels)
                return e, gauge * overlap
            e, overlap = jax.vmap(one)(qa, qb)
            return e, da * db * overlap

        def energy_one(ca, cb, data):
            qa, _ = qr_with_det(ca)
            qb, _ = qr_with_det(cb)
            alpha, beta, signs, _, labels = labelled(qa, qb)
            return local_energy(alpha, beta, signs, data, labels)

    return engine.Kernels(None, overlap_plan, None, energy, batch_qr, overlaps, energies, step_batch, probe,
                          overlap_one, energy_one, jax.jit(probe), convert_batch=convert_batch,
                          sweep_batch=sweep_batch, energies_overlaps=energies_overlaps)
