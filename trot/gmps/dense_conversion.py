"""Dense-bond conversion of a Slater-determinant channel to a charge-labelled MPS: every walker keeps its own states.

The batched engine (trot.gmps.engine) freezes, at every gate, how many states each electron-number sector keeps
(BondPlan.kept_per_sector), so that the shapes are static. Here the shapes are static in another way: the bonds are dense
and have a fixed size chi, and each walker keeps the chi largest Schmidt states of the gate's two-site matrix whatever
their electron number. That is the truncation of channel_mps with plan_bonds(..., chi_max=chi) walker by walker (the
"own counts" of trot.gmps.allocation.walker_allocation), without counts to train or to freeze.

The bond labels become data: bond index k of walker w carries the electron number charges[bond][k] (float array of
integers, one per bond index). They are what the contraction with a number-labelled trial needs (the fermionic sign of
combine_channels depends on the beta bond's number). A two-site matrix is block diagonal in the electron number; the
factorisations below keep every kept state inside one sector:

  gate   eigh of the smaller Gram matrix, as engine.factor_sectors, after adding a shift charge_gap * trace(G) * charge
         to each index: the shift separates eigenvalues of different sectors (so the eigenvectors cannot mix across
         sectors even where the spectra are degenerate) and leaves the eigenvectors of each sector unchanged. The states
         are ranked by their true Rayleigh quotients, the label of a kept state is the rounded mean charge of its
         eigenvector. Measured on the H100: with matrices up to 32 x 32 (chi <= 16, the Jacobi eigh) the labels are exact
         (impurity exactly 0 at every factorisation of every walker); with 64 x 64 matrices (chi = 32) mislabeled states
         are common (a quarter of the factorisations), under a gap of 1e-7 and also of 2 (disjoint sector bands, which
         rules out accidental coincidences of shifted eigenvalues), and the large gap also corrupts the states (8x8
         overlap error 0.16). So the failure is not an accident the shift can remove. Snapping (snap, the default of
         DenseSpec) restores the blocks' zeros after every factorisation and makes the labels exact at bond 32.
  move   the exact factorisation M = Q R that shifts the orthogonality centre, three ways:
           "qr"    dense Householder QR. Exact, but a dependent column (zero-weight padding, a sector with more columns
                   than rows) gets an arbitrary completion that later columns are orthogonalised against: the labels
                   of weighted states can be wrong. Kept as the speed and accuracy floor of the moves.
           "gram"  polar factor W = M (M^T M)^(-1/2) from one eigh of the Gram matrix, Q = W, R = W^T M. W is a function
                   of M, so it is block structured whatever the eigenvectors do inside degenerate eigenspaces.
           "cans"  the same polar factor by an odd cubic polynomial iteration (Chebyshev-optimal coefficients on
                   [lo, 1], polar_coefficients; the idea of https://github.com/fallnlove/cans_svd): matrix products
                   only, a fixed number of steps, zero singular values stay exactly zero.
           "jw"    the same polar factor from the singular triplets of the jw gates below (polar_jw): the singular
                   values are not squared, so it is precise to rounding.
         Q = W has the charges of M's columns, so the labels carry over exactly. A move that cannot lose rank (fewer rows
         than columns) is Q = 1, R = M for every method.
  gate   (the gate option, DenseSpec.gate) "gram", the eigh of the Gram matrix above, or two that do not square the
         singular values, for overlaps precise to rounding (the finite-difference energy of trot.gmps.fd_energy divides
         the overlaps' noise by its step; fd_local_energy_4x4.ipynb: 1e-9 at bond 64 with the gram gates and moves,
         3e-15 with one SVD per sector and QR moves):
           "jw"    one symmetric eigh of the Jordan-Wielandt matrix [[0, M~], [M~^T, 0]], M~ the gate's matrix with
                   the rows of each charge sector q scaled by 1 + delta q (the scales in [1, 1.25]): its eigenpairs
                   (u, v) / sqrt(2), +sigma are M~'s singular triplets, so the singular values keep the precision of
                   an SVD, and scaling a sector block keeps its singular vectors exactly while it splits degeneracies
                   across sectors. The batched syevd of today's gates at twice the size (cuSOLVER batches its SVD only
                   up to 32 x 32).
           "svd"   the notebook's reference: M masked to each possible charge, one batched SVD of all the masked
                   copies, the K largest singular values. Exact, but the copies cost a factor of the charges.
  sector  gates and moves "sector" and "sector_exact" (trot.gmps.sector_svd): each charge's rows and columns gathered
         into one small block, one batched SVD of all the blocks of all the walkers, the K largest singular values over
         the blocks (gates) or every block's polar factor (moves), scattered back. Precise to rounding, labels exact by
         construction, and the blocks fit the GPU's batched solvers where the dense eigh does not (above 32 x 32 jaxlib
         runs one syevd per walker and matrix). A matrix whose blocks do not fit (DenseSpec.block, .window), or one too
         small to gain, takes the dense method SECTOR_FALLBACK ("sector": gram gates and moves; "sector_exact": jw),
         decided once per batch (sector_svd.sector_factor); the stats count those (fallback) and give the blocks' sizes
         (block, labels) of any method.
Precision: the polar factors resolve singular values down to a relative lo (cans_lo, gram_floor) and drop what lies
below, an amplitude error of that size; the Gram eigh of a gate has the squared-value precision of the engine's
truncating eigh (about 1e-8 in amplitude).

make_dense_converter(plan, chi, move) returns convert(C) for one orthonormal L x N channel: (tensors, charges, gauge),
padded zero-weight states included; vmap it over walkers. The orbital plan (gates) is that of the frozen walker plan, so
the angles, gauge and the state before truncation are the engine's.

Tangent (DenseConverter.tangent, the one-body energy of trot.gmps.fd_energy.make_tangent_energy): for X orthogonal to C,
d/dlam |det(C + lam X)> is the sum of single excitations of |C>, carried through the same circuit as |C> itself. The
circuit is |C> = gauge U |ref> with U the Fock image of the orbital rotation V of channel_angles (V^T C lives on the
occupied rows, R0 = (V^T C)[occupied], gauge = det R0), so d/dlam |det(C + lam X)> = gauge U sum_{a, k} x[a, k]
c+_a c_{o_k} |ref>, x = (V^T X)[empty] R0^-1. Both start together as one MPS whose last bond holds two states,
|ref> |0> + scale (the excitations) |1> (tangent_reference, scale = weight / |x|_F: both of norm 1 at weight 1), made
canonical around the first gate, and go through convert's gates and moves. Every truncation then keeps the chi largest
Schmidt states of the pair (the reduced density matrix of |C> plus scale^2 that of the derivative): one set of kept
states for both, chosen with the derivative at full size. A finite difference of the truncated overlap instead loses the
derivative's new directions, of size eps, against the walker's own discarded ones (notes/fd_energy_findings.md). No
step, no angle derivatives (the circuit is the walker's own), exact without truncation.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import lax

from trot.gmps import sector_svd
from trot.gmps.engine import device_channel_angles, gate_sites
from trot.gmps.utils import OrbitalPlan, gate_pair

MOVES = ("qr", "gram", "cans", "jw", "sector", "sector_exact")
GATES = ("gram", "jw", "svd", "sector", "sector_exact")
# the sector gates and moves (trot.gmps.sector_svd): one SVD per charge block, batched; a matrix that does not fit the
# blocks, or too small to gain (its dense factorisation at most block x block), takes this dense method instead
SECTOR_FALLBACK = {"sector": "gram", "sector_exact": "jw"}
EIGH = ("default", "jacobi")  # jnp.linalg.eigh, or jax.lax.linalg.eigh(implementation=JACOBI) (GPU only)
JW_FLOOR = 1.0e-14  # jw gates: a kept state with a singular value below this times the largest becomes a zero column


class DenseSpec(NamedTuple):
    """The settings of a dense walker plan (MpsWalkerPlan.dense): bond size, centre-move method, the gate eigh's charge
    gap (None: 1e-7), the polar-factor precision options, the eigh implementation and snapping (make_dense_converter).
    Measured on the H100 (bench_dense_conversion.py, 6x6 and 8x8 walkers): at chi <= 16 (gate matrices <= 32 x 32, the
    Jacobi eigh) the carried charge labels are exact; at chi = 32 they are not under either gap, and a gap of 2 (disjoint
    sector bands) also damages the states themselves (8x8 overlap error 0.16). Snapping (the default) or eigh="jacobi"
    makes them exact at bond 32 too (bench_dense_conversion.py --variants, 6x6 and 8x8: state error 1.6e-7 / 1.1e-7,
    the sign check at its floor), snapping at no measurable cost."""
    chi: int
    move: str = "gram"
    charge_gap: float | None = None
    gram_floor: float = 1.0e-10
    cans_lo: float = 1.0e-9
    eigh: str = "default"
    snap: bool = True  # exact sector blocks at any bond (no-op up to 16; the bond-32 fix, at no measurable cost)
    trial: str = "sector"  # the trial in the contractions: "sector" blocks (dense_engine.sector_layout) or "dense" matrices
    gate: str = "gram"  # the gates' factorisation (GATES, module docstring): "gram", or "jw" / "svd" precise to rounding
    block: int = 32  # sector gates and moves: the blocks' side B (32: cuSOLVER's batched Jacobi SVD on GPUs)
    window: int = 16  # sector gates and moves: charges per matrix S (at most the bond's span of electron numbers)
    block_solver: str = "auto"  # sector_svd.block_svd: "auto", "lapack" (jnp.linalg.svd), "jacobi" or "kernel" (CUDA)
    spill: float = 0.125  # sector: the share of a batch the dense method may take without taking the whole batch

    def gap(self) -> float:
        return float(self.charge_gap) if self.charge_gap is not None else 1.0e-7


WEIGHT_FLOOR = 1.0e-20  # a kept state lighter than this (squared norm) is a zero mode: its label is irrelevant
BAD_IMPURITY = 1.0e-9  # a kept state mixing charges by more than this (sum Q^2 (label - charge)^2) is mislabeled
MISLABEL = 1.0e-6  # impurity above which a kept state's sign in a contraction is wrong by more than ~1e-3 of its amplitude
# per factorisation: _diagnostics, input_leak (_leak), fallback (a sector factorisation's matrix went to the dense
# method: 1, else 0), block and labels (_block_stats: the largest charge block's side and the number of charges with a
# nonzero row, of any method: the sector blocks' sizes)
STATS = ("impurity", "offlabel", "mislabeled_weight", "input_leak", "fallback", "block", "labels")
# per truncating gate with convert(spectrum=w): _cut_spectrum, the gate's Schmidt spectrum around its cut (the FD study,
# fd_energy.make_overlap_scan); an exact tie at the cut is floored at CUT_FLOOR relative (amplification 1e12)
CUT_STATS = ("weights", "charges", "counts", "kept", "discarded", "excess")
CUT_FLOOR = 1.0e-12
CUT_WEIGHT = 1.0e-14  # _cut_spectrum's counts: kept states lighter than this (relative) are zero modes, any label


def _eigh(A, eigh):
    """(eigenvalues ascending, eigenvectors) of a symmetric matrix: jnp.linalg.eigh (XLA picks the solver: batched
    Jacobi up to 32 x 32 on GPUs, a QR-type solver above, LAPACK on CPUs) or the Jacobi solver forced at any size."""
    if eigh == "jacobi":
        V, w = lax.linalg.eigh(A, implementation=lax.linalg.EighImplementation.JACOBI)
        return w, V
    return jnp.linalg.eigh(A)


# ============================================================================
# Polar factor
# ============================================================================

def polar_coefficients(lo=1.0e-9, tol=1.0e-14, max_steps=64):
    """Coefficients (a_k, c_k) of the odd cubics p_k(x) = a_k x - c_k x^3 whose composition sends [lo, 1] to 1 within tol.

    Each cubic is the one that minimises max |1 - p| on the interval [l, u] its predecessor left (closed form by
    equioscillation: p(l) = p(u) = 1 - E, p(sqrt((u^2 + u l + l^2) / 3)) = 1 + E); the next interval is [1 - E, 1 + E].
    From lo = 1e-9 about 15 steps (the first steps multiply small values by about 5, the last ones are Newton-Schulz)."""
    l, u = float(lo), 1.0
    a, c = [], []
    for _ in range(max_steps):
        S = u * u + u * l + l * l
        m = np.sqrt(S / 3.0)
        ck = 2.0 / (2.0 * S * m / 3.0 + S * l - l ** 3)
        ak = ck * S
        error = 2.0 * ak * m / 3.0 - 1.0
        a.append(ak)
        c.append(ck)
        l, u = 1.0 - error, 1.0 + error
        if error < tol:
            break
    return np.asarray(a), np.asarray(c)


def polar_cans(M, a, c, unroll=1):
    """The partial-isometry polar factor of a tall matrix M by the cubic iteration X <- a X - c X (X^T X) of
    polar_coefficients, from M / ||M||_F. Singular values below lo ||M||_F stay below 1 (an amplitude error of at most
    that); zero singular values stay zero."""
    norm = jnp.sqrt(jnp.sum(M * M))
    X = M / jnp.where(norm > 0, norm, 1.0)

    def step(X, coefficients):
        ak, ck = coefficients
        return ak * X - ck * (X @ (X.T @ X)), None

    X, _ = lax.scan(step, X, (jnp.asarray(a), jnp.asarray(c)), unroll=unroll)
    return X


def polar_gram(M, floor, eigh="default"):
    """The polar factor of a tall matrix M from the eigh of M^T M; singular values below floor times the largest are
    dropped (zero modes included)."""
    w, V = _eigh(M.T @ M, eigh)
    s = jnp.sqrt(jnp.maximum(w, 0.0))
    keep = s > floor * jnp.max(s)
    inverse = jnp.where(keep, 1.0 / jnp.where(keep, s, 1.0), 0.0)
    return (M @ (V * inverse)) @ V.T


# ============================================================================
# Factorisations
# ============================================================================

class Options(NamedTuple):
    move: str
    a: np.ndarray
    c: np.ndarray
    unroll: int
    gram_floor: float
    charge_gap: float
    eigh: str
    snap: bool
    gate: str = "gram"
    n_labels: int = 0  # the svd gates' charges 0 .. n_labels - 1 (a channel's electrons + 1)
    block: int = 32  # the sector gates' and moves' block side, window (charges per matrix), solver and spill share
    window: int = 16
    block_solver: str = "auto"
    spill: float = 0.125


def _leak(M, c_row, c_col):
    """The share of M's squared entries outside its sector blocks (row label != column label): exactly 0 when the input
    of a factorisation respects the labels it carries."""
    outside = c_row[:, None] != c_col[None, :]
    return jnp.sum(jnp.where(outside, M * M, 0.0)) / (jnp.sum(M * M) + 1.0e-300)


def _diagnostics(Q, labels, new, weight):
    """One factorisation's new states before snapping, as a dict of scalars:
      impurity           the largest sum_i Q_ik^2 (label_i - new_k)^2 over the kept states heavier than WEIGHT_FLOOR;
      offlabel           the largest |Q_ik| with label_i != new_k over every kept state: exactly 0 while every step keeps
                         the zeros of the sector blocks, the seed of a mislabeling when not;
      mislabeled_weight  the largest weight (squared norm) of a kept state whose impurity exceeds MISLABEL. Every
                         factorisation acts at the orthogonality centre, so this is a share of the walker's norm."""
    outside = labels[:, None] != new[None, :]
    spread = jnp.sum(Q * Q * (labels[:, None] - new[None, :]) ** 2, axis=0)
    weight = jnp.maximum(weight, 0.0)
    return dict(impurity=jnp.max(jnp.where(weight > WEIGHT_FLOOR, spread, 0.0)),
                offlabel=jnp.max(jnp.where(outside, jnp.abs(Q), 0.0)),
                mislabeled_weight=jnp.max(jnp.where(spread > MISLABEL, weight, 0.0)))


def _snap(Q, labels, new):
    """Q with every entry outside its column's sector set to zero: the sector blocks' zeros restored exactly."""
    return jnp.where(labels[:, None] == new[None, :], Q, 0.0)


def _block_stats(M, c_row, c_col, n_labels):
    """The charge blocks of one factored matrix: block, the largest number of nonzero rows or nonzero columns of one
    charge (the side a sector block needs), and labels, the number of charges with a nonzero row."""
    def counts(labels, nonzero):
        q = jnp.clip(jnp.round(labels), 0, n_labels - 1).astype(jnp.int32)
        return jnp.bincount(jnp.where(nonzero, q, n_labels), length=n_labels + 1)[:n_labels]

    rows = counts(c_row, jnp.any(M != 0, axis=1))
    cols = counts(c_col, jnp.any(M != 0, axis=0))
    return dict(block=jnp.maximum(jnp.max(rows), jnp.max(cols)).astype(M.dtype),
                labels=jnp.sum(rows > 0).astype(M.dtype))


def _cut_spectrum(M, c_row, c_col, K, window, gap, n_labels):
    """The Schmidt spectrum of one gate's matrix M around its cut K (the kept states), for the FD study
    (fd_energy.make_overlap_scan): every state's weight sigma^2 / ||M||_F^2 from the eigh of the smaller Gram matrix
    with the gram gate's per-charge shift (gap * trace per charge: sector-pure vectors, so a state's charge is defined,
    and the true weights by the Rayleigh quotient), sorted descending. M sits at the orthogonality centre, so these are
    the Schmidt weights of the walker as converted so far across the gate's bond. Independent of the gate's own method.
      weights    (2 window,) the weights of the states K - window .. K + window - 1: the last `window` kept ones and the
                 first `window` dropped ones; NaN outside the spectrum;
      charges    (2 window,) their charges (electrons left of the bond; NaN outside);
      counts     (n_labels,) the kept states per charge (those heavier than CUT_WEIGHT): where it changes between two
                 steps of the FD study, a kept state was traded for a dropped one of another charge, a crossing at the
                 cut (states of one charge do not cross: they repel);
      kept       K;
      discarded  the sum of the dropped weights;
      excess     sum over the dropped states d of s_d w / (w - w_d), s_d = sqrt(w_d) and w the last kept weight: each
                 dropped amplitude amplified by its gap to the last kept state. First-order perturbation theory of the
                 kept subspace: a change of the matrix moves the truncated state along a dropped direction by about
                 this amplitude times the factor, where the walker's own error is the amplitude alone. So it measures
                 how far the derivative of the truncated walker (the FD energy) can stray beyond the truncated walker's
                 error (the MPO energy); a tie diverges (floored at CUT_FLOOR)."""
    r, c = M.shape
    rows_side = r <= c
    B = M if rows_side else M.T
    labels = c_row if rows_side else c_col
    G = B @ B.T
    trace = jnp.trace(G)
    scale = jnp.where(trace > 0, trace, 1.0)
    _, V = jnp.linalg.eigh(G + jnp.diag(labels * (gap * scale)))
    weight = jnp.maximum(jnp.sum(V * (G @ V), axis=0), 0.0) / scale
    charge = jnp.sum(V * V * labels[:, None], axis=0)
    order = jnp.argsort(-weight)
    weight, charge = weight[order], charge[order]
    pad = jnp.full((window,), jnp.nan, M.dtype)

    def around_cut(x):  # padded index i + window is spectrum index i: K - window .. K + window - 1
        return jnp.concatenate([pad, x, pad])[K:K + 2 * window]

    q = jnp.clip(jnp.round(charge[:K]), 0, n_labels - 1).astype(jnp.int32)
    counts = jnp.bincount(jnp.where(weight[:K] > CUT_WEIGHT, q, n_labels), length=n_labels + 1)[:n_labels]
    last, dropped = weight[K - 1], weight[K:]
    denominator = jnp.maximum(last - dropped, CUT_FLOOR * last)
    amplification = jnp.where(denominator > 0, last / jnp.where(denominator > 0, denominator, 1.0), 0.0)
    return dict(weights=around_cut(weight), charges=around_cut(charge), counts=counts.astype(M.dtype),
                kept=jnp.asarray(K, M.dtype), discarded=jnp.sum(dropped),
                excess=jnp.sum(jnp.sqrt(dropped) * amplification))


def _sector_used(kind, method, r, c, block):
    """Whether a sector gate or move factors an r x c matrix through blocks: only where the dense method's matrix would
    be larger than a block (gram: the smaller Gram matrix, a move's columns; jw: the r + c Jordan-Wielandt matrix);
    smaller ones take the dense method directly."""
    dense = SECTOR_FALLBACK[method]
    size = r + c if dense == "jw" else (min(r, c) if kind == "gate" else c)
    return size > block


def _sector(kind, M, c_row, c_col, K, options: Options, window):
    """(Q, R, new, info) of a sector gate or move (sector_svd.sector_factor) with the dense fallback of its method; info's
    fallback flags the matrices factored by the dense method."""
    method = options.gate if kind == "gate" else options.move
    dense = options._replace(gate=SECTOR_FALLBACK[method], move=SECTOR_FALLBACK[method])
    if kind == "gate":
        fallback = lambda m, a, b: _factor_gate(m, a, b, K, dense)[:3]
    else:
        fallback = lambda m, a, b: _factor_move(m, a, b, dense)[:3]
    factor = sector_svd.sector_factor("gate" if kind == "gate" else "polar", fallback, K=K, S=int(window),
                                      B=int(options.block), solver=options.block_solver, floor=JW_FLOOR,
                                      spill=options.spill)
    Q, R, new, over = factor(M, c_row, c_col)
    zero = jnp.zeros((), M.dtype)
    return Q, R, new, dict(impurity=zero, offlabel=zero, mislabeled_weight=zero, fallback=over.astype(M.dtype))


def _factor_move(M, c_row, c_col, options: Options, window=None):
    """M = Q R exactly, the new bond's labels and the diagnostics of the new states (with options.snap, Q is snapped to
    its sectors and R = Q^T M). Moves "sector" and "sector_exact": _sector with window charges per matrix."""
    r, c = M.shape
    if r <= c:  # the rows span everything: no rank is lost
        zero = jnp.zeros((), M.dtype)
        return jnp.eye(r, dtype=M.dtype), M, c_row, dict(impurity=zero, offlabel=zero, mislabeled_weight=zero)
    if options.move in SECTOR_FALLBACK:
        if _sector_used("move", options.move, r, c, options.block):
            return _sector("move", M, c_row, c_col, None, options, window or options.window)
        return _factor_move(M, c_row, c_col, options._replace(move=SECTOR_FALLBACK[options.move]))
    if options.move == "qr":
        Q, R = jnp.linalg.qr(M, mode="reduced")
        new = jnp.round(jnp.sum(Q * Q * c_row[:, None], axis=0))
    else:
        if options.move == "gram":
            Q = polar_gram(M, options.gram_floor, options.eigh)
        elif options.move == "jw":
            Q = polar_jw(M, c_row, options.eigh)
        else:
            Q = polar_cans(M, options.a, options.c, options.unroll)
        R = Q.T @ M
        new = c_col
    info = _diagnostics(Q, c_row, new, jnp.sum(R * R, axis=1))
    if options.snap:
        Q = _snap(Q, c_row, new)
        R = Q.T @ M
    return Q, R, new, info


def _choose(weight, label, K, n_labels, counts=None, tie=0.0):
    """The kept states of a gate by charge, for the FD energy's frozen choice (fd_energy.make_fd_energy(freeze=True)):
    weight (m,) the states' weights, label (m,) their charges.
      counts None: the K largest states, counted per charge (states lighter than CUT_WEIGHT times the largest not
        counted: zero modes, any label); then, tie > 0, a charge whose last kept state is within a relative gap tie of
        its next one (a near-tie inside one charge: states of one charge repel, and the step would rotate the kept one
        into the dropped one) keeps one state fewer, twice at most. The walker's own choice at e = 0.
      counts (n_labels,) given: the counts[q] largest states of each charge q. The same choice imposed on exp(+-e h1) W:
        no kept state is ever traded for one of another charge, so the truncated overlap has no jumps.
    Returns (index (K,), keep (K,) bool, counts): the kept states (heaviest first), then the zero modes (heaviest first:
    kept as they are, so that without a dropped near-tie the choice at e = 0 is the top K itself), then fillers with
    keep False (zero columns: a state of a charge whose count is full, or a dropped near-tie), and the counts used."""
    m = weight.shape[0]
    q = jnp.clip(jnp.round(label), 0, n_labels - 1).astype(jnp.int32)
    position = jnp.arange(m)
    heavier = (weight[None, :] > weight[:, None]) | ((weight[None, :] == weight[:, None])
                                                      & (position[None, :] < position[:, None]))
    rank = jnp.sum((q[:, None] == q[None, :]) & heavier, axis=1)  # the place among its charge's states, heaviest 0
    alive = weight > CUT_WEIGHT * jnp.max(weight)
    if counts is None:
        _, top = lax.top_k(weight, K)
        chosen = jnp.zeros(m, bool).at[top].set(True) & alive
        counts = jnp.bincount(jnp.where(chosen, q, n_labels), length=n_labels + 1)[:n_labels]
        if tie:
            table = jnp.zeros((n_labels, m + 1), weight.dtype).at[q, rank].set(weight)  # each charge's weights by rank
            charges = jnp.arange(n_labels)
            for _ in range(2):
                last, following = table[charges, jnp.maximum(counts - 1, 0)], table[charges, counts]
                counts = counts - ((counts > 0) & (following > (1.0 - tie) * last)).astype(counts.dtype)
    counts = jnp.asarray(counts).astype(jnp.int32)
    kept = (rank < counts[q]) & alive
    largest = jnp.maximum(jnp.max(weight), 1e-300)
    score = jnp.where(kept, weight, jnp.where(alive, -3.0 - position / m, -1.0 + weight / largest))
    _, index = lax.top_k(score, K)  # the kept states, then the zero modes, then fillers
    return index, (kept | ~alive)[index], counts


def _factor_gate(M, c_row, c_col, K, options: Options, window=None, choice=None):
    """The top K Schmidt states of M (the smaller Gram matrix's eigenvectors, sector-pure through the charge shift):
    M ~ Q R with Q isometric, the new bond's labels and the diagnostics of the kept states (with options.snap, the
    eigenvectors are snapped to their sectors first). options.gate "jw" or "svd": _factor_gate_jw, _factor_gate_svd;
    "sector" and "sector_exact": _sector with window charges per matrix. choice (counts or None, tie): the kept states
    by _choose instead of the top K (gram and jw gates), the counts used in the diagnostics' "counts"."""
    if choice is not None and options.gate not in ("gram", "jw"):
        raise ValueError(f"the frozen choice needs gram or jw gates, not {options.gate!r}")
    if options.gate in SECTOR_FALLBACK:
        r, c = M.shape
        if _sector_used("gate", options.gate, r, c, options.block):
            return _sector("gate", M, c_row, c_col, K, options, window or options.window)
        return _factor_gate(M, c_row, c_col, K, options._replace(gate=SECTOR_FALLBACK[options.gate]))
    if options.gate == "jw":
        return _factor_gate_jw(M, c_row, c_col, K, options, choice)
    if options.gate == "svd":
        return _factor_gate_svd(M, c_row, c_col, K, options)
    r, c = M.shape
    rows_side = r <= c
    B = M if rows_side else M.T
    labels = c_row if rows_side else c_col
    G = B @ B.T
    trace = jnp.trace(G)
    unit = options.charge_gap * jnp.where(trace > 0, trace, 1.0)
    _, V = _eigh(G + jnp.diag(labels * unit), options.eigh)
    rayleigh = jnp.sum(V * (G @ V), axis=0)  # the true eigenvalues, free of the shift
    if choice is None:
        top, index = lax.top_k(rayleigh, K)
        Vk = V[:, index]
        new = jnp.round(jnp.sum(Vk * Vk * labels[:, None], axis=0))
    else:  # a filler is a zero column with its own (valid) sector label
        index, kept, counts = _choose(rayleigh, jnp.sum(V * V * labels[:, None], axis=0), K, options.n_labels, *choice)
        new = jnp.round(jnp.sum(V[:, index] ** 2 * labels[:, None], axis=0))
        Vk, top = V[:, index] * kept, jnp.where(kept, rayleigh[index], 0.0)
    info = _diagnostics(Vk, labels, new, top)
    if choice is not None:
        info["counts"] = counts
    if options.snap:
        Vk = _snap(Vk, labels, new)
    if rows_side:
        Q, R = Vk, Vk.T @ M
    else:
        s = jnp.sqrt(jnp.maximum(top, 0.0))
        keep = s > options.gram_floor * jnp.max(s)
        inverse = jnp.where(keep, 1.0 / jnp.where(keep, s, 1.0), 0.0)
        Q, R = (M @ Vk) * inverse, (s * keep)[:, None] * Vk.T
    return Q, R, new, info


def _jw_triplets(M, c_row, eigh):
    """The m = min(r, c) singular triplets of a sector-structured M (r x c) from one eigh of the Jordan-Wielandt matrix
    of M~, M with the rows of each charge q scaled by 1 + delta q (module docstring, gate "jw"): U (r, m) and V (c, m),
    the u- and v-parts of the eigenvectors of the m largest eigenvalues, each normalised (a zero column where its part
    vanishes: a null vector of one side), and the true singular values |M^T u| (m,). Scaling a whole sector block keeps
    its singular vectors; it splits singular values of different sectors by at least 0.2 / (charges + 1) relatively,
    and a vector that mixes small singular values stays among small ones."""
    r, c = M.shape
    m = min(r, c)
    delta = 0.25 / (jnp.max(c_row) + 1.0)
    scaled = M * (1.0 + delta * c_row)[:, None]
    J = jnp.block([[jnp.zeros((r, r), M.dtype), scaled], [scaled.T, jnp.zeros((c, c), M.dtype)]])
    _, W = _eigh(J, eigh)  # eigenvalues ascending: the last m are the +sigma of M~ (and zeros)
    W = W[:, r + c - m:]

    def normalised(X):  # a (u, v) pair has |u|^2 = |v|^2 = 1/2
        norm2 = jnp.sum(X * X, axis=0)
        proper = norm2 > 1.0e-8
        return X * jnp.where(proper, 1.0 / jnp.sqrt(jnp.where(proper, norm2, 1.0)), 0.0)

    U, V = normalised(W[:r]), normalised(W[r:])
    return U, V, jnp.sqrt(jnp.sum((M.T @ U) ** 2, axis=0))


def polar_jw(M, c_row, eigh="default"):
    """The partial-isometry polar factor sum_k u_k v_k^T of a tall sector-structured M from _jw_triplets, the singular
    values below JW_FLOOR times the largest dropped: the gram polar factor without squaring the singular values."""
    U, V, sigma = _jw_triplets(M, c_row, eigh)
    keep = sigma > JW_FLOOR * jnp.max(sigma)
    return (U * keep) @ V.T


def _factor_gate_jw(M, c_row, c_col, K, options: Options, choice=None):
    """The top K Schmidt states of M from _jw_triplets (gate "jw"): M ~ Q R with Q the left singular vectors of the K
    largest true singular values (a zero column below JW_FLOOR times the largest), labelled by their rounded mean
    charge and snapped (options.snap); R = Q^T M. choice (counts or None, tie): the kept states by _choose."""
    del c_col  # the blocks pair equal row and column charges: the row scale scales whole blocks
    U, _, sigma = _jw_triplets(M, c_row, options.eigh)
    if choice is None:
        top, index = lax.top_k(sigma, K)
        keep = top > JW_FLOOR * top[0]
    else:
        index, kept, counts = _choose(sigma * sigma, jnp.sum(U * U * c_row[:, None], axis=0), K, options.n_labels,
                                      *choice)
        top = jnp.where(kept, sigma[index], 0.0)
        keep = kept & (top > JW_FLOOR * jnp.max(sigma))
    Qk = U[:, index] * keep
    new = jnp.round(jnp.sum(Qk * Qk * c_row[:, None], axis=0))
    new = jnp.where(keep, new, new[0])  # a zero column takes the strongest state's label (any valid label would do)
    info = _diagnostics(Qk, c_row, new, top * top)
    if choice is not None:
        info["counts"] = counts
    if options.snap:
        Qk = _snap(Qk, c_row, new)
    return Qk, Qk.T @ M, new, info


def _factor_gate_svd(M, c_row, c_col, K, options: Options):
    """The top K Schmidt states of M by one SVD per charge (module docstring, gate "svd"; fd_local_energy_4x4.ipynb's
    factor_gate_svd): M masked to each charge 0 .. options.n_labels - 1, one batched SVD, the K largest singular values
    over all charges, each left vector snapped to its charge; R = Q^T M. No diagnostics (zeros)."""
    qs = jnp.arange(options.n_labels, dtype=M.dtype)
    rmask = c_row[None, :] == qs[:, None]
    cmask = c_col[None, :] == qs[:, None]
    blocks = jnp.where(rmask[:, :, None] & cmask[:, None, :], M[None], 0.0)
    U, s, _ = jnp.linalg.svd(blocks, full_matrices=False)  # (charges, rows, k), (charges, k)
    k = s.shape[1]
    _, index = lax.top_k(s.reshape(-1), K)
    q_index, k_index = index // k, index % k
    Q = jnp.where(rmask[q_index].T, U[q_index, :, k_index].T, 0.0)
    zero = jnp.zeros((), M.dtype)
    return Q, Q.T @ M, qs[q_index], dict(impurity=zero, offlabel=zero, mislabeled_weight=zero)


# ============================================================================
# The tangent conversion's start
# ============================================================================

def rotate_rows(X, angles, sites):
    """V^T X: the rows of X (L, N) rotated as channel_angles rotates the walker's (angles in its planning order, at
    gate_sites), so that V^T C is the walker in the reference frame."""
    rows = [X[i] for i in range(X.shape[0])]
    for theta, p in zip(angles, sites):
        c, s = jnp.cos(theta), jnp.sin(theta)
        rows[p], rows[p + 1] = c * rows[p] + s * rows[p + 1], -s * rows[p] + c * rows[p + 1]
    return jnp.stack(rows)


def tangent_reference(occupation, x, scale):
    """(tensors, charges) of the d=2 MPS |ref> |0> + scale sum_{a, k} x[a, k] c+_a c_{o_k} |ref> |1>: |ref> the
    occupation's product state, a the empty sites and o_k the occupied ones (x's rows and columns, in site order), the
    second factor the last bond (two states, both labelled N). A finite automaton, each bond holding the states that can
    still complete: R0 (the reference, |0>), R1 (|1>, nothing excited yet), D (|1>, the excitation made), H_k (the hole
    at o_k made, its particle to come) and P_a (the particle at a made, its hole to come); bond 0 is R0 + R1. While a
    hole or a particle is open, each occupied site passed gives the Jordan-Wigner sign -1. Exact sector labels: the
    electrons left of the bond, one less for H, one more for P."""
    occ = np.asarray(occupation, int)
    L, N = len(occ), int(occ.sum())
    rank = np.zeros(L, int)
    rank[occ == 1] = np.arange(N)
    rank[occ == 0] = np.arange(L - N)
    n_left = np.concatenate(([0], np.cumsum(occ)))

    def states(b):  # the bond's automaton states, in index order
        if b == 0:
            return [("S", -1)]
        if b == L:
            return [("A0", -1), ("A1", -1)]
        occ_right, empty_right = occ[b:].sum() > 0, (occ[b:] == 0).sum() > 0
        out = [("R0", -1)]
        if occ_right and empty_right:
            out.append(("R1", -1))
        if occ[:b].sum() > 0 and (occ[:b] == 0).sum() > 0:
            out.append(("D", -1))
        out += [("H", s) for s in range(b) if occ[s] and empty_right]
        out += [("P", s) for s in range(b) if not occ[s] and occ_right]
        return out

    def label(kind, b):
        return N if kind in ("A0", "A1") else n_left[b] - (kind == "H") + (kind == "P")

    def moves(kind, k, s):  # (n, right kind, right site, constant, x index or None) from a left state at site s
        o = int(occ[s])
        if kind == "S":
            return moves("R0", -1, s) + moves("R1", -1, s)
        if kind in ("R0", "D"):
            return [(o, kind, -1, 1.0, None)]
        if kind == "R1":
            return [(o, "R1", -1, 1.0, None), (0, "H", s, 1.0, None) if o else (1, "P", s, 1.0, None)]
        if kind == "H":  # the particle may come at an empty site
            return [(1, "H", k, -1.0, None)] if o else [(0, "H", k, 1.0, None), (1, "D", -1, 1.0, (rank[s], rank[k]))]
        return [(1, "P", k, -1.0, None), (0, "D", -1, 1.0, (rank[k], rank[s]))] if o else [(0, "P", k, 1.0, None)]

    gather = x.size > 0
    tensors, charges = [], [jnp.asarray([float(label(kind, 0)) for kind, _ in states(0)])]
    for s in range(L):
        left, right = states(s), states(s + 1)
        index = {key: i for i, key in enumerate(right)}
        ls, ns, rs, const, xa, xk, use_x, last = [], [], [], [], [], [], [], []
        for i, (kind, k) in enumerate(left):
            for n, rkind, rk, c, xi in moves(kind, k, s):
                if s == L - 1:  # the last bond: R0 -> |0>, D -> scale |1>, the rest cannot complete
                    if rkind not in ("R0", "D"):
                        continue
                    key = ("A0", -1) if rkind == "R0" else ("A1", -1)
                else:
                    key = (rkind, rk)
                    if key not in index:  # pruned: cannot complete
                        continue
                ls.append(i), ns.append(n), rs.append(index[key]), const.append(c), last.append(key == ("A1", -1))
                use_x.append(xi is not None)
                xa.append(xi[0] if xi is not None else 0), xk.append(xi[1] if xi is not None else 0)
        values = jnp.asarray(np.asarray(const, float), x.dtype)
        if gather and any(use_x):
            values = values * jnp.where(np.asarray(use_x), x[np.asarray(xa), np.asarray(xk)], 1.0)
        values = values * jnp.where(np.asarray(last, bool), scale, 1.0)
        A = jnp.zeros((len(left), 2, len(right)), x.dtype)
        if ls:
            A = A.at[np.asarray(ls), np.asarray(ns), np.asarray(rs)].add(values)
        tensors.append(A)
        charges.append(jnp.asarray([float(label(kind, s + 1)) for kind, _ in right]))
    return tensors, charges


# ============================================================================
# The converter of one channel
# ============================================================================

class DenseConverter(NamedTuple):
    # (C, stats=False, spectrum=0, counts=None, tie=None) -> tensors, charges, gauge
    # [, stats: {STATS name: (n_ops,), "leakage": ()}] [, spectra: {CUT_STATS name: (n_gates, ...)}, spectrum > 0]
    # [, counts (n_gates, n_labels): the kept states per charge, with counts imposed or tie (a float) given]
    convert: Callable
    ops: tuple  # (kind, site, step, gate) in application order
    move: str
    chi: int
    polar_steps: int  # iterations of the cans polar factor
    shapes: tuple  # per op, the (rows, columns) of the matrix it factors (a gate's eigh has the smaller size)
    tangent: Callable | None = None  # (C, X, weight=1.0) -> tensors, charges, gauge, scale (make_dense_converter)


def dense_shapes(plan: OrbitalPlan, chi: int, ops=None) -> tuple:
    """The (rows, columns) of the matrix each factorisation of make_dense_converter factors, from the bond sizes it
    produces (a host dry run of convert's shapes)."""
    ops = dense_ops(plan) if ops is None else ops
    dims = [1] * (len(plan.occupation) + 1)
    shapes = []
    for kind, site, step, _ in ops:
        if kind == "gate":
            r, c = 2 * dims[site], 2 * dims[site + 2]
            dims[site + 1] = min(int(chi), r, c)
        elif step > 0:
            r, c = 2 * dims[site], dims[site + 1]
            dims[site + 1] = min(r, c)
        else:
            r, c = 2 * dims[site + 1], dims[site]
            dims[site] = min(r, c)
        shapes.append((r, c))
    return tuple(shapes)


def dense_ops(plan: OrbitalPlan):
    """The factorisations of channel_mps in application order: ("move", site, step, -) shifting the orthogonality
    centre onto the next gate (engine.compile_circuit's sequence) and ("gate", site, 0, index)."""
    ops, centre = [], None
    for gate, site in enumerate(gate_sites(plan)[::-1]):
        if centre is not None:
            while centre != site:
                step = -1 if centre > site else 1
                ops.append(("move", centre, step, -1))
                centre += step
        ops.append(("gate", site, 0, gate))
        centre = site + 1
    return tuple(ops)


def make_dense_converter(plan: OrbitalPlan, chi: int, move: str = "cans", *, cans_lo=1.0e-9, cans_tol=1.0e-14,
                         gram_floor=1.0e-10, charge_gap=1.0e-7, unroll=1, eigh="default",
                         snap=False, gate="gram", block=32, window=16, block_solver="auto",
                         spill=0.125) -> DenseConverter:
    """convert(C) of one orthonormal L x N channel for the gates of `plan`, bonds of size at most chi (see the module
    docstring for move, gate, the options and the labels; charge_gap is the per-charge shift of the gram gate's eigh in
    units of trace(G)).

    eigh: "default" (XLA's choice: Jacobi up to 32 x 32 on GPUs) or "jacobi" (forced at every size; GPU only), for the
      gram and jw gates and the gram moves.
    snap: zero every entry of each new isometry outside its column's sector (and recompute R = Q^T M), so that every
      factorisation hands on exactly sector-structured tensors whatever the eigensolver does (at the price of the
      dropped entries, which are the solver's off-sector noise when the labels are right).
    block, window, block_solver, spill: the sector gates' and moves' block side, charges per matrix (at most each
      bond's span of electron numbers, plus one on either side for the tangent's holes and particles), block SVD and
      spill share (trot.gmps.sector_svd).

    stats=True also returns a dict of per-factorisation arrays, in the order of ops: _diagnostics' impurity, offlabel and
    mislabeled_weight (of the new states, before snapping), and input_leak, the share of the factored matrix outside
    its carried sector blocks (_leak); and "leakage", the share of the final tensors' squared entries that violates
    charge conservation (charge_leakage, unweighted). spectrum=w > 0 also returns (last) a dict of per-gate arrays,
    in the gates' order (CUT_STATS, _cut_spectrum): each gate's Schmidt weights and charges w states either side of its
    cut, its kept count, discarded weight and the excess of the dropped amplitudes near a tie (the FD study). Without
    it nothing of this is traced. counts or tie (gram and jw gates): the frozen choice (_choose), each gate keeping
    its states by charge: tie (a float, 0 allowed) chooses the counts (the K largest, minus near-ties inside a charge
    within relative gap tie), counts (n_gates, n_labels) imposes them; the counts used are returned last."""
    if move not in MOVES:
        raise ValueError(f"move must be one of {MOVES}, got {move!r}")
    if eigh not in EIGH:
        raise ValueError(f"eigh must be one of {EIGH}, got {eigh!r}")
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}, got {gate!r}")
    if block_solver not in sector_svd.SOLVERS:
        raise ValueError(f"block_solver must be one of {sector_svd.SOLVERS}, got {block_solver!r}")
    if int(block) < 2 or int(block) % 2 or int(window) < 1:
        raise ValueError(f"block must be even and at least 2, window at least 1; got {block}, {window}")
    occupation = np.asarray(plan.occupation, int)
    ops = dense_ops(plan)
    a, c = polar_coefficients(cans_lo, cans_tol)
    options = Options(move, a, c, unroll, float(gram_floor), float(charge_gap), eigh, bool(snap), gate,
                      int(occupation.sum()) + 2,  # row charges reach the electrons + 1 (rows that stay zero)
                      int(block), int(window), block_solver, float(spill))
    start = [np.array([float(q)]) for q in np.concatenate(([0], np.cumsum(occupation)))]
    occupied, empty = np.flatnonzero(occupation), np.flatnonzero(occupation == 0)
    chi = int(chi)
    n_sites, n_electrons = len(occupation), int(occupation.sum())
    # the electron numbers a bond's states can carry: those left of bond b lie in [max(0, N - (L - b)), min(b, N)]; one
    # more on either side for the tangent conversion's holes and particles
    span = [min(b, n_electrons) - max(0, n_electrons - (n_sites - b)) + 3 for b in range(n_sites + 1)]
    windows = [min(int(window), s) for s in span]

    def run(tensors, charges, thetas, op_list, spectra=None, spectrum=0, counts=None, tie=None, chosen=None):
        """The factorisations of op_list on the MPS (tensors, charges), in place: the gates with their angles
        (thetas, in the ops' gate order), truncating to chi, and the exact centre moves. Returns the per-op
        diagnostics and input leaks; with a list `spectra`, each gate's _cut_spectrum (spectrum states either side
        of the cut) is appended to it; with a list `chosen`, each gate keeps its states by charge (_choose: counts
        (gates, charges) imposed, or chosen with tie) and the counts used are appended to it."""
        two = jnp.arange(2.0)
        infos, leaks = [], []
        for kind, site, step, gate in op_list:
            if kind == "gate":
                pair = gate_pair(tensors[site], tensors[site + 1], thetas[gate])
                Dl, Dr = pair.shape[0], pair.shape[3]
                M = pair.reshape(2 * Dl, 2 * Dr)
                c_row = (charges[site][:, None] + two).ravel()  # row (a, p): the bond's charge after the site
                c_col = (charges[site + 2][None, :] - two[:, None]).ravel()  # column (q, b)
                K = min(chi, 2 * Dl, 2 * Dr)
                if spectra is not None:  # the gate's Schmidt spectrum before its truncation (the FD study)
                    spectra.append(_cut_spectrum(M, c_row, c_col, K, spectrum, options.charge_gap, options.n_labels))
                choice = None if chosen is None else (None if counts is None else counts[gate], tie or 0.0)
                Q, R, new, info = _factor_gate(M, c_row, c_col, K, options, windows[site + 1], choice)
                if chosen is not None:
                    chosen.append(info.pop("counts"))
                tensors[site] = Q.reshape(Dl, 2, -1)
                tensors[site + 1] = R.reshape(-1, 2, Dr)
                charges[site + 1] = new
            elif step > 0:
                Dl, Dr = tensors[site].shape[0], tensors[site].shape[2]
                M = tensors[site].reshape(2 * Dl, Dr)
                c_row, c_col = (charges[site][:, None] + two).ravel(), charges[site + 1]
                Q, R, new, info = _factor_move(M, c_row, c_col, options, windows[site + 1])
                tensors[site] = Q.reshape(Dl, 2, -1)
                tensors[site + 1] = jnp.einsum("kd,dpe->kpe", R, tensors[site + 1])
                charges[site + 1] = new
            else:
                Dl, Dr = tensors[site].shape[0], tensors[site].shape[2]
                M = tensors[site].reshape(Dl, 2 * Dr).T  # row (p, b)
                c_row, c_col = (charges[site + 1][None, :] - two[:, None]).ravel(), charges[site]
                Q, R, new, info = _factor_move(M, c_row, c_col, options, windows[site])
                tensors[site] = Q.T.reshape(-1, 2, Dr)
                tensors[site - 1] = jnp.einsum("apd,kd->apk", tensors[site - 1], R)
                charges[site] = new
            info = {"fallback": jnp.zeros((), M.dtype), **info, **_block_stats(M, c_row, c_col, options.n_labels)}
            infos.append(info)
            leaks.append(_leak(M, c_row, c_col))
        return infos, leaks

    def convert(C, stats=False, spectrum=0, counts=None, tie=None):
        angles, rows = device_channel_angles(C[None], [plan])
        thetas = [t[0] for t in angles[::-1]]
        tensors = [jnp.asarray(np.eye(2)[int(o)].reshape(1, 2, 1)) for o in occupation]
        charges = [jnp.asarray(q) for q in start]
        spectra = [] if spectrum else None
        chosen = [] if counts is not None or tie is not None else None
        infos, leaks = run(tensors, charges, thetas, ops, spectra, int(spectrum), counts, tie, chosen)
        gauge = jnp.linalg.det(jnp.stack(rows, axis=-2)[0][occupied])
        out = (tensors, charges, gauge)
        if stats:
            report = {name: jnp.stack([info[name] for info in infos]) for name in STATS if name != "input_leak"}
            report["input_leak"] = jnp.stack(leaks)
            report["leakage"] = charge_leakage(tensors, charges)
            out += (report,)
        if spectrum:  # per gate, in the gates' order: (gates, 2 spectrum) windows, (gates,) the rest
            out += ({name: jnp.stack([s[name] for s in spectra]) for name in CUT_STATS} if spectra else {},)
        if chosen is not None:  # (gates, charges) the kept states per charge at every gate
            out += (jnp.stack(chosen) if chosen else jnp.zeros((0, options.n_labels), jnp.int32),)
        return out

    sites = gate_sites(plan)  # the angles' sites, in channel_angles' (planning) order
    L = len(occupation)
    first = ops[0][1] if ops else 0  # the first gate's left site: the joint start is made canonical around it
    canonical = tuple(("move", s, 1, -1) for s in range(first)) + tuple(("move", s, -1, -1)
                                                                        for s in range(L - 1, first + 1, -1))

    def tangent(C, X, weight=1.0):
        """The tangent conversion (module docstring, "Tangent"): C orthonormal (L, N), X (L, N) orthogonal to it.
        Returns (tensors, charges, gauge, scale): the joint MPS, whose last bond holds two states (both labelled
        N), the converted |C> / gauge in the first and scale d/dlam |det(C + lam X)> / gauge in the second, both
        truncated together; gauge as convert's, scale = weight / |x|_F."""
        angles, rows = device_channel_angles(C[None], [plan])
        thetas = [t[0] for t in angles[::-1]]
        rotated = rotate_rows(X, [t[0] for t in angles], sites)  # V^T X
        R0 = jnp.stack(rows, axis=-2)[0][occupied]  # V^T C lives on the occupied rows: |C> = det(R0) U |ref>
        if len(occupied) and len(empty):
            x = jnp.linalg.solve(R0.T, rotated[empty].T).T  # (empty, occupied)
        else:
            x = jnp.zeros((len(empty), len(occupied)), C.dtype)
        norm = jnp.sqrt(jnp.sum(x * x))
        scale = weight / jnp.where(norm > 0, norm, 1.0)
        tensors, charges = tangent_reference(occupation, x, scale)
        run(tensors, charges, thetas, (canonical + ops) if ops else ())
        return tensors, charges, jnp.linalg.det(R0), scale

    return DenseConverter(convert, ops, move, chi, len(a), dense_shapes(plan, chi, ops), tangent)


# ============================================================================
# Checks
# ============================================================================

def mps_norm2(tensors):
    """<MPS|MPS> of a real d=2 MPS (1 minus the discarded weight of a conversion of a normalised channel)."""
    env = jnp.ones((1, 1))
    for A in tensors:
        env = jnp.einsum("ab,apc,bpd->cd", env, A, A)
    return env[0, 0]


def charge_leakage(tensors, charges):
    """The share of the tensors' squared entries that break charge conservation under the carried labels: A[a, p, b]
    must vanish unless charges[i][a] + p == charges[i + 1][b] (zero-weight states have zero rows, whatever their label)."""
    wrong = total = 0.0
    for i, A in enumerate(tensors):
        expected = charges[i][:, None, None] + jnp.arange(2.0)[None, :, None]
        violating = jnp.round(expected) != jnp.round(charges[i + 1])[None, None, :]
        wrong = wrong + jnp.sum(jnp.where(violating, A * A, 0.0))
        total = total + jnp.sum(A * A)
    return wrong / total
