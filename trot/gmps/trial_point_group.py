"""Point-group symmetry of an MPS trial on the open L x L square, and the trial projected onto each symmetry sector
(2026-12-07, the doped 8x8 error budget: symmetric nodes for the constrained path).

The open square has the 8 operations of C4v (sites y L + x, the trials' order): E, the rotations C4 (x, y) ->
(L-1-y, x), C2, C4^3, the axis mirrors sigma_x (x -> L-1-x), sigma_y (y -> L-1-y) and the diagonal mirrors sigma_d
(x <-> y), sigma_d' (x, y) -> (L-1-y, L-1-x). R_g c+_{i,s} R_g^+ = c+_{g(i),s}: the content of site i moves to g(i).
A non-degenerate ground state is in one irrep Gamma, so its nodes are invariant under all of them; a trial that breaks
one (a vertical stripe breaks C4 and the diagonal mirrors; the U_eff = 4 singlet's holes break sigma_y and C2) cannot
have exact nodes. P_Gamma T = (d/8) sum_g chi_Gamma(g) R_g T restores that part of the nodal structure.

Irreps (classes E, C2, {C4, C4^3}, {sigma_x, sigma_y}, {sigma_d, sigma_d'}):
    A1  1  1  1  1  1        B1  1  1 -1  1 -1   (d_{x^2-y^2}: even under the axis mirrors, odd under the diagonal ones)
    A2  1  1  1 -1 -1        B2  1  1 -1 -1  1   (d_xy)
    E   2 -2  0  0  0

The copies R_g T, built once in charge-sector block form (block2_tools.site_blocks' {(left (N_up, N_dn), p): matrix}):
  - C2 is the reversal of the site order (site i -> L^2-1-i in row-major order): the tensors in reverse order and
    transposed, each doubly occupied component times -1, a global (-1)^(N(N-1)/2): exact and free;
  - sigma_x reverses every row, sigma_d moves column c of the lattice to row c: adjacent fermionic swaps ((-1)^(N_i
    N_j), as hofstadter/trial_symmetry.swap_sites) in insertion-sort order (the minimal number: 28 per row for
    sigma_x, 784 for sigma_d on 8x8), each two-site block split by an SVD per middle sector with the orthogonality
    centre on the pair, so every truncation is the optimal one at that bond. The bonds that cross the row cuts keep
    their size for sigma_x; sigma_d passes through orderings whose cuts are L-shaped (longer boundaries) and the bonds
    grow: they are cut at --swap-max-bond (default 2 x the trial's) and at --swap-tol (relative singular value), the
    discarded weight summed and printed;
  - sigma_y = C2 sigma_x, sigma_d' = C2 sigma_d, C4 = sigma_x sigma_d (sigma_x on the sigma_d copy), C4^3 = C2 C4.
Each copy is normalised. Their Gram matrix G[g, h] = <R_g T|R_h T> must equal c[g^-1 h] (c_g = <T|R_g T>): its largest
deviation is printed as the copies' error. It sees nothing when the characters vanish (a trial without symmetry), so
each swapped copy's own energy <R_g T|H|R_g T> is also measured (2026-12-08): H commutes with R_g, so an exact copy has
<T|H|T>, and the difference (copies.<g>.energy_error) is the swaps' truncation error. Larger --swap-max-bond (and
--sum-max-bond, which must hold two copies) lowers both.

Spin flip. An SZ trial (UHF-seeded, magnetic) is used turned by 90 degrees about y, and the walkers have S^z = 0:
U_y F U_y^+ = exp(+-i pi S^z) = 1 there for F = exp(-i pi S^x), so the CPMC sees (1 + F) T / 2 whatever T is (F = the
exchange up <-> down, each doublon times -1, a global (-1)^(N/2)). The weights and energies "effective" are those of
(1 + F) P_Gamma T: c_eff(g) = (c_g + <F T|R_g T>) / (1 + <F T|T>), and the same for <T|H R_g|T>. For a singlet F T = T
and nothing changes. The projected trial files hold P_Gamma T (unrotated); ex_8x8_doped.py rotates the SZ ones as
always.

Per trial:
  1. the characters c_g, <F T|R_g T>, and <T|H R_g|T>, <F T|H R_g|T> (block2, the file's U), the weight of every
     irrep w_Gamma = <T|P_Gamma|T> / <T|T> = (d/8) sum_g chi(g) c_g and its projected energy E_Gamma = sum chi h / sum
     chi c, plain and effective; the parent's own densities and <S^z S^z> (block2 npdm) and how much they change under
     each operation; the reference correlations' (--reference) asymmetry;
  2. for every 1D irrep with effective weight >= --min-weight (or --irreps): P_Gamma T as one MPS, the copies added one
     at a time (direct sum of the blocks, then a QR sweep and an SVD sweep keeping at most --sum-max-bond, default 4 x
     the trial's bond), finally compressed to --chi (default the trial's own bond: the same CPMC cost); its overlap
     with the exact sum of the copies |<X|P T>| / (|X| |P T|) (the compression's fidelity), <H> at U and at the
     DMRG U (meta dmrg_u), <S^2>, the npdm, the largest change of n_i and of <S^z_i S^z_j> under the 8 operations
     (~0 for a symmetric state), double occupancy, holes, natural occupations, and the <S^z S^z> errors against the
     reference (gutzwiller_scan.correlation_report);
  3. --save best (default: the projected irrep of lowest effective energy), all or none: trial files
     <parent stem>_pg<irrep>.npz in --trial-dir (default the parent's folder), as gutzwiller_scan.py's (rdm1, the
     energy at U, the npdm, meta point_group_irrep, spin_square: rotation 90 for the SZ trials, 0 for singlets).
Writes <out-dir>/point_group_<label>.json (every number) and .npz (the projected trials' maps, C, one-body matrices,
natural occupations; the characters and Gram matrix). --collect DIR prints the table of all of them and writes
DIR/summary.json.

A determinant trial (--trial an npz with Ca, Cb: pyscf uhf.npz, safire_trial_to_npz.py's files; 2026-12-08, the SAFIRE
UHF trials for comparison) takes an exact NumPy path (analyse_determinant): its copies are determinants of permuted
orbital rows, the projections sums of 8 determinants, so nothing is truncated (fidelity 1); the Hamiltonian is the open
square at --u. Same JSON / npz keys (kind "determinant"), no trial files, no block2 needed.

    cd /mnt/home/fnappi/trot_mps/trot/gmps
    OMP_NUM_THREADS=32 STACK_GB=64 python trial_point_group.py --label ueff4_S2048 \\
        --trial /mnt/ceph/users/fnappi/trot_trials/su2_8x8_U8/ueff4_S2048.npz --out-dir plots/point_group_8x8
    python trial_point_group.py --collect plots/point_group_8x8

Needs block2 (~/.trot312_block2: B2_SCRATCH or TMPDIR, OMP_NUM_THREADS, STACK_GB); --collect is NumPy only.
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root

from trot.gmps import error_budget_8x8 as budget  # noqa: E402  (NumPy only)
from trot.gmps.gutzwiller_scan import (  # noqa: E402  (NumPy at import; block2_tools inside the functions)
    REFERENCE,
    block_overlap,
    correlation_report,
    derived,
    normalised_right_canonical,
    trial_blocks,
)

OPERATIONS = ("E", "C4", "C2", "C4^3", "sigma_x", "sigma_y", "sigma_d", "sigma_d'")
CLASS = {"E": "E", "C2": "C2", "C4": "C4", "C4^3": "C4", "sigma_x": "sigma_v", "sigma_y": "sigma_v",
         "sigma_d": "sigma_d", "sigma_d'": "sigma_d"}
CHARACTERS = {  # chi(class), classes E, C2, C4, sigma_v (axis mirrors), sigma_d (diagonal mirrors)
    "A1": dict(E=1, C2=1, C4=1, sigma_v=1, sigma_d=1),
    "A2": dict(E=1, C2=1, C4=1, sigma_v=-1, sigma_d=-1),
    "B1": dict(E=1, C2=1, C4=-1, sigma_v=1, sigma_d=-1),
    "B2": dict(E=1, C2=1, C4=-1, sigma_v=-1, sigma_d=1),
    "E": dict(E=2, C2=-2, C4=0, sigma_v=0, sigma_d=0),
}
ODD = (False, True, True, False)  # an odd number of electrons in the local state p = n_up + 2 n_dn
FLIP = (0, 2, 1, 3)  # p after up <-> down


def chi(irrep, op):
    return CHARACTERS[irrep][CLASS[op]]


def dimension(irrep):
    return CHARACTERS[irrep]["E"]


# ---------------------------------------------------------------- the group on the lattice

def point_group(side):
    """{name: perm} for the 8 operations: perm[i] = the site the content of site i moves to (sites y side + x)."""
    n, r = side * side, side - 1
    x, y = np.arange(n) % side, np.arange(n) // side
    images = {"E": (x, y), "C4": (r - y, x), "C2": (r - x, r - y), "C4^3": (y, r - x), "sigma_x": (r - x, y),
              "sigma_y": (x, r - y), "sigma_d": (y, x), "sigma_d'": (r - y, r - x)}
    return {name: np.asarray(b * side + a) for name, (a, b) in images.items()}


def compose(g, h):
    """The permutation of 'h, then g'."""
    return np.asarray(g)[np.asarray(h)]


def check_group(perms, h1):
    """The construction's identities (C2 = the reversal, C4 = sigma_x after sigma_d, the C2 partners) and that every
    operation is a symmetry of h1 (h1[g(i), g(j)] = h1[i, j])."""
    n = len(perms["E"])
    assert np.array_equal(perms["C2"], n - 1 - np.arange(n)), "C2 is not the reversal of the site order"
    assert np.array_equal(compose(perms["sigma_x"], perms["sigma_d"]), perms["C4"])
    for g, h in (("sigma_y", "sigma_x"), ("sigma_d'", "sigma_d"), ("C4^3", "C4")):
        assert np.array_equal(compose(perms["C2"], perms[h]), perms[g]), g
    hs = h1 if np.ndim(h1) == 3 else [h1]
    for name, p in perms.items():
        for h in hs:
            if not np.allclose(np.asarray(h)[np.ix_(p, p)], h):
                raise SystemExit(f"{name} is not a symmetry of h1: not the open square with sites y L + x")


def group_tables(perms):
    """(index of g^-1 h for every pair, names) for the Gram-matrix check."""
    names = list(perms)
    key = {tuple(p): k for k, p in enumerate(perms.values())}
    inverse = {}
    for name, p in perms.items():
        q = np.empty_like(p)
        q[p] = np.arange(len(p))
        inverse[name] = q
    table = np.array([[key[tuple(compose(inverse[g], perms[h]))] for h in names] for g in names])
    return table, names


def weights_and_energies(c, h):
    """{irrep: (w, E)} from c[g] = <T|R_g T> / <T|T> and h[g] = <T|H R_g|T> / <T|T> (dicts by operation)."""
    out = {}
    for irrep in CHARACTERS:
        num = sum(chi(irrep, g) * h[g] for g in OPERATIONS)
        den = sum(chi(irrep, g) * c[g] for g in OPERATIONS)
        w = dimension(irrep) / 8.0 * den
        out[irrep] = (float(np.real(w)), float(np.real(num / den)) if abs(den) > 1e-12 else float("nan"))
    return out


def effective_of(c, h, cF, hF):
    """weights_and_energies of (1 + F) P_Gamma T, what the walkers of a trial turned by 90 degrees see:
    c_eff(g) = (c_g + <F T|R_g T>) / (1 + <F T|T>), the same for h."""
    norm_F = 1.0 + cF["E"]
    return weights_and_energies({g: (c[g] + cF[g]) / norm_F for g in OPERATIONS},
                                {g: (h[g] + hF[g]) / norm_F for g in OPERATIONS})


# ---------------------------------------------------------------- block-form MPS operations

def _shift(sector, p):
    from trot.gmps.block2_tools import shift

    return shift(sector, p)


def _qr_right(sites, i):
    """Site i left-canonical (a QR per right sector), its R factors into site i + 1."""
    by_right = {}
    for key in sites[i]:
        by_right.setdefault(_shift(*key), []).append(key)
    new, factors = {}, {}
    for t, keys in by_right.items():
        Q, R = np.linalg.qr(np.vstack([sites[i][k] for k in keys]))
        row = 0
        for k in keys:
            h = sites[i][k].shape[0]
            new[k] = Q[row:row + h]
            row += h
        factors[t] = R
    sites[i] = new
    sites[i + 1] = {(t, q): factors[t] @ B for (t, q), B in sites[i + 1].items() if t in factors}


def _lq_left(sites, i):
    """Site i right-canonical (an LQ per left sector), its L factors into site i - 1."""
    by_left = {}
    for key in sites[i]:
        by_left.setdefault(key[0], []).append(key)
    new, factors = {}, {}
    for s, keys in by_left.items():
        Q_t, R_t = np.linalg.qr(np.hstack([sites[i][k] for k in keys]).T)
        Q, col = Q_t.T, 0
        for k in keys:
            w = sites[i][k].shape[1]
            new[k] = Q[:, col:col + w]
            col += w
        factors[s] = R_t.T
    sites[i] = new
    sites[i - 1] = {(s, p): B @ factors[_shift(s, p)] for (s, p), B in sites[i - 1].items() if _shift(s, p) in factors}


def move_center(sites, center, target):
    while center < target:
        _qr_right(sites, center)
        center += 1
    while center > target:
        _lq_left(sites, center)
        center -= 1
    return center


def _truncate(spectra, tol, max_bond):
    """Kept counts per piece: singular values above tol x the largest, at most max_bond of them overall (the largest);
    and the discarded fraction of sum s^2."""
    if not spectra:
        return [], 0.0
    largest = max((float(s[0]) for s in spectra if len(s)), default=0.0)
    counts = [int(np.sum(s > tol * largest)) for s in spectra]
    if max_bond is not None and sum(counts) > max_bond:
        flat = np.concatenate([s[:k] for s, k in zip(spectra, counts)])
        owner = np.repeat(np.arange(len(spectra)), counts)
        top = np.argsort(-flat, kind="stable")[:int(max_bond)]
        counts = np.bincount(owner[top], minlength=len(spectra)).tolist()
    total = sum(float(np.sum(s ** 2)) for s in spectra)
    kept = sum(float(np.sum(s[:k] ** 2)) for s, k in zip(spectra, counts))
    return counts, (total - kept) / total if total > 0 else 0.0


def swap_pair(sites, i, direction, tol, max_bond):
    """Exchange the contents of sites i and i + 1 (in place on the list): the two-site blocks with the local indices
    exchanged and (-1)^(N_i N_j), split by an SVD per new middle sector; the orthogonality centre must be on i or i + 1
    and goes to i ("left": U S | V) or i + 1 ("right": U | S V). Returns the discarded fraction of the weight."""
    A, B = sites[i], sites[i + 1]
    rows, cols, products = {}, {}, []
    for (a, p), Ab in A.items():
        m = _shift(a, p)
        for q in range(4):
            Bb = B.get((m, q))
            if Bb is None:
                continue
            block = Ab @ Bb
            if ODD[p] and ODD[q]:
                block = -block
            middle, c = _shift(a, q), _shift(m, q)
            rows.setdefault(middle, {})[(a, q)] = Ab.shape[0]
            cols.setdefault(middle, {})[(p, c)] = Bb.shape[1]
            products.append((middle, (a, q), (p, c), block))
    layout = {}
    for middle in rows:
        r_off, c_off, r, c = {}, {}, 0, 0
        for key, h in sorted(rows[middle].items()):
            r_off[key] = (r, h)
            r += h
        for key, w in sorted(cols[middle].items()):
            c_off[key] = (c, w)
            c += w
        layout[middle] = (r_off, c_off, np.zeros((r, c)))
    for middle, row_key, col_key, block in products:
        r_off, c_off, M = layout[middle]
        (r0, h), (c0, w) = r_off[row_key], c_off[col_key]
        M[r0:r0 + h, c0:c0 + w] += block
    pieces = []
    for middle, (r_off, c_off, M) in layout.items():
        U, s, Vh = np.linalg.svd(M, full_matrices=False)
        pieces.append((middle, r_off, c_off, U, s, Vh))
    counts, discarded = _truncate([piece[4] for piece in pieces], tol, max_bond)
    new_A, new_B = {}, {}
    for (middle, r_off, c_off, U, s, Vh), k in zip(pieces, counts):
        if k == 0:
            continue
        left, right = (U[:, :k] * s[:k], Vh[:k]) if direction == "left" else (U[:, :k], s[:k, None] * Vh[:k])
        for (a, q), (r0, h) in r_off.items():
            new_A[(a, q)] = left[r0:r0 + h]
        for (p, c), (c0, w) in c_off.items():
            new_B[(middle, p)] = right[:, c0:c0 + w]
    sites[i], sites[i + 1] = new_A, new_B
    return discarded


def permute(sites, perm, center, tol=1e-12, max_bond=None, log=None):
    """R_g T for perm (the content of site i moves to perm[i]) by adjacent swaps in insertion-sort order: position j
    takes its content from wherever it is (k >= j), carried left by k - j swaps with the centre in front of it.
    Returns (sites, centre, swaps, summed discarded weight, largest bond seen)."""
    sites = list(sites)
    n = len(sites)
    want = np.empty(n, dtype=int)
    want[np.asarray(perm)] = np.arange(n)  # want[j] = the original site whose content ends at j
    order = list(range(n))  # order[k] = the original site whose content is at position k now
    swaps, discarded, largest = 0, 0.0, 0  # largest: the bonds the swaps made
    for j in range(n):
        k = order.index(int(want[j]))
        if k == j:
            continue
        center = move_center(sites, center, k)
        for m in range(k - 1, j - 1, -1):
            discarded += swap_pair(sites, m, "left", tol, max_bond)
            order[m], order[m + 1] = order[m + 1], order[m]
            center = m
            swaps += 1
            largest = max(largest, sum(B.shape[1] for key, B in _right_blocks(sites[m])))
        if log and (j + 1) % max(1, n // 8) == 0:
            log(f"    position {j + 1}/{n}: {swaps} swaps, bonds max {largest}, discarded {discarded:.2e}")
    return sites, center, swaps, discarded, largest


def _right_blocks(site):
    """One block per right sector (key, block): their widths sum to the right bond."""
    seen = {}
    for key, B in site.items():
        seen.setdefault(_shift(*key), (key, B))
    return list(seen.values())


def max_bond_of(sites):
    return max((sum(B.shape[1] for _, B in _right_blocks(site)) for site in sites), default=1)


def reversed_sites(sites, nelec):
    """C2 = the reversal of the site order (row-major L x L): position n-1-i holds site i's content, each block
    transposed with its sectors counted from the other end, doublons times -1, a global (-1)^(N(N-1)/2): the
    fermionic sign (-1)^(sum_{i<j} N_i N_j) = (-1)^(N(N-1)/2 - D) of reversing the site-ordered creation strings."""
    target = tuple(int(x) for x in nelec)
    N = sum(target)
    out = []
    for site in reversed(sites):
        new = {}
        for (s, p), B in site.items():
            t = _shift(s, p)
            block = B.T.copy()
            new[((target[0] - t[0], target[1] - t[1]), p)] = -block if p == 3 else block
        out.append(new)
    if (N * (N - 1) // 2) % 2:
        out[0] = {k: -B for k, B in out[0].items()}
    return out


def flipped_sites(sites, nelec):
    """F = exp(-i pi S^x) for even N: up <-> down on every site (the labels (n_up, n_dn) -> (n_dn, n_up)), each doublon
    times -1 (c+_dn c+_up = -c+_up c+_dn), a global (-1)^(N/2) ((-i)^N)."""
    N = int(sum(nelec))
    out = [{((s[1], s[0]), FLIP[p]): (-B if p == 3 else B) for (s, p), B in site.items()} for site in sites]
    if (N // 2) % 2:
        out[0] = {k: -B for k, B in out[0].items()}
    return out


def scaled(sites, factor):
    out = list(sites)
    out[0] = {k: factor * B for k, B in out[0].items()}
    return out


def normalised(sites):
    norm2 = block_overlap(sites, sites).real
    return scaled(sites, 1.0 / math.sqrt(norm2)), norm2


def direct_sum(states, coefficients):
    """sum_k c_k |state_k> as one block MPS: every bond's sector holds the states' sector spaces side by side (block
    diagonal), the two boundary bonds shared; the coefficients on site 0."""
    n = len(states[0])
    dims = [[{} for _ in range(n + 1)] for _ in states]
    for c, state in enumerate(states):
        for i, site in enumerate(state):
            for (s, p), B in site.items():
                dims[c][i][s] = B.shape[0]
                dims[c][i + 1][_shift(s, p)] = B.shape[1]
    offsets = []
    for bond in range(n + 1):
        off, total = {}, {}
        for sector in set().union(*(d[bond] for d in dims)):
            o = 0
            for c in range(len(states)):
                off[(c, sector)] = 0 if bond in (0, n) else o
                o += dims[c][bond].get(sector, 0)
            total[sector] = 1 if bond in (0, n) else o
        offsets.append((off, total))
    out = []
    for i in range(n):
        (l_off, l_tot), (r_off, r_tot) = offsets[i], offsets[i + 1]
        site = {}
        for c, state in enumerate(states):
            for (s, p), B in state[i].items():
                t = _shift(s, p)
                if (s, p) not in site:
                    site[(s, p)] = np.zeros((l_tot[s], r_tot[t]))
                r0, c0 = l_off[(c, s)], r_off[(c, t)]
                site[(s, p)][r0:r0 + B.shape[0], c0:c0 + B.shape[1]] += (coefficients[c] * B) if i == 0 else B
        out.append(site)
    return out


def compress(sites, max_bond, tol=1e-12):
    """A QR sweep (left-canonical, the norm on the last site), then an SVD sweep from the right keeping per bond the
    largest singular values above tol x the largest, at most max_bond (compress_mps_qn in block form). Returns the
    right-canonical sites (norm on site 0) and the summed discarded fraction of the weight."""
    sites = list(sites)
    for i in range(len(sites) - 1):
        _qr_right(sites, i)
    discarded = 0.0
    for i in range(len(sites) - 1, 0, -1):
        by_left = {}
        for key in sites[i]:
            by_left.setdefault(key[0], []).append(key)
        pieces = []
        for s, keys in by_left.items():
            U, sv, Vh = np.linalg.svd(np.hstack([sites[i][k] for k in keys]), full_matrices=False)
            pieces.append((s, keys, U, sv, Vh))
        counts, dropped = _truncate([piece[3] for piece in pieces], tol, max_bond)
        discarded += dropped
        new, factors = {}, {}
        for (s, keys, U, sv, Vh), k in zip(pieces, counts):
            if k == 0:
                continue
            col = 0
            for key in keys:
                w = sites[i][key].shape[1]
                new[key] = Vh[:k, col:col + w]
                col += w
            factors[s] = U[:, :k] * sv[:k]
        sites[i] = new
        sites[i - 1] = {(s, p): B @ factors[_shift(s, p)] for (s, p), B in sites[i - 1].items()
                        if _shift(s, p) in factors}
    return sites, discarded


def projected(copies, coefficients, sum_max_bond, chi, tol, log=None):
    """sum_g a_g copy_g as one MPS: the copies added one at a time (direct sum, compressed to sum_max_bond after each
    addition), then compressed to chi. Returns (sites, discarded weight of the additions, of the last compression)."""
    total, state = 0.0, None
    for coef, copy in zip(coefficients, copies):
        if coef == 0:
            continue
        if state is None:
            state = scaled(copy, coef)
            continue
        state, dropped = compress(direct_sum([state, copy], [1.0, coef]), sum_max_bond, tol)
        total += dropped
    state, last = compress(state, chi, tol)
    if log:
        log(f"    added {sum(1 for a in coefficients if a)} copies (discarded {total:.2e} at <= {sum_max_bond}), "
            f"compressed to {chi} (discarded {last:.2e})")
    return state, total, last


# ---------------------------------------------------------------- observables

def asymmetry(perms, n_up, n_dn, C):
    """{op: largest |n_s[g(i)] - n_s[i]| and |C[g(i), g(j)] - C[i, j]|}: 0 for a state of a 1D irrep (and for any
    state symmetric under op)."""
    out = {}
    for name, p in perms.items():
        out[name] = dict(density=float(max(np.abs(n_up[p] - n_up).max(), np.abs(n_dn[p] - n_dn).max())),
                         szsz=float(np.abs(C[np.ix_(p, p)] - C).max()))
    return out


def summary_of(d, metrics, perms):
    holes = 1.0 - d["n_up"] - d["n_dn"]
    return dict(s2=d["s2"], double_mean=float(d["double"].mean()), double_min=float(d["double"].min()),
                double_max=float(d["double"].max()), holes_min=float(holes.min()), holes_max=float(holes.max()),
                holes_std=float(holes.std()), natural=[s for _, s in d["naturals"]], metrics=metrics,
                asymmetry=asymmetry(perms, d["n_up"], d["n_dn"], d["C"]))


def arrays_of(prefix, d):
    holes = 1.0 - d["n_up"] - d["n_dn"]
    return {f"{prefix}_n_up": d["n_up"], f"{prefix}_n_dn": d["n_dn"], f"{prefix}_double": d["double"],
            f"{prefix}_holes": holes, f"{prefix}_C": d["C"], f"{prefix}_C_x": d["C_x"],
            f"{prefix}_one_body": d["gamma"], f"{prefix}_natural": np.stack([o for o, _ in d["naturals"]])}


# ---------------------------------------------------------------- the analysis of one trial

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, default=None,
                        help="the trial file (dense charge-labelled MPS), or a determinant: an npz with Ca, Cb "
                             "(exact NumPy path, no block2)")
    parser.add_argument("--u", type=float, default=8.0,
                        help="U of the Hamiltonian for a determinant (its file has none; default 8). MPS trial files "
                             "carry their own")
    parser.add_argument("--label", default=None, help="its name in the outputs (default: the file's stem)")
    parser.add_argument("--out-dir", type=Path, default=None, help="point_group_<label>.json / .npz (keep it in home)")
    parser.add_argument("--chi", type=int, default=None, help="bond of the projected trials (default: the trial's)")
    parser.add_argument("--swap-max-bond", type=int, default=None,
                        help="largest bond kept by the swaps (default 2 x the trial's bond)")
    parser.add_argument("--swap-tol", type=float, default=1e-10, help="relative singular value cut of the swaps")
    parser.add_argument("--sum-max-bond", type=int, default=None,
                        help="largest bond while the copies are added (default 4 x --chi)")
    parser.add_argument("--tol", type=float, default=1e-12, help="relative singular value cut of the compressions")
    parser.add_argument("--irreps", nargs="*", default=None,
                        help="1D irreps to project on (default: those with effective weight >= --min-weight)")
    parser.add_argument("--min-weight", type=float, default=0.01)
    parser.add_argument("--save", choices=["best", "all", "none"], default="best",
                        help="trial files of the projected trials: the lowest effective energy, every one, or none")
    parser.add_argument("--trial-dir", type=Path, default=None, help="where the trial files go (default: the parent's)")
    parser.add_argument("--reference", type=Path, default=REFERENCE, help="as error_budget_8x8.py shells' --reference")
    parser.add_argument("--reference-key", default=None)
    parser.add_argument("--collect", type=Path, default=None, metavar="DIR",
                        help="no analysis: the table of DIR's point_group_*.json")
    args = parser.parse_args(argv)
    if args.collect is None and (args.trial is None or args.out_dir is None):
        parser.error("give --trial and --out-dir (or --collect DIR)")
    if args.irreps:
        bad = [g for g in args.irreps if g not in CHARACTERS or dimension(g) != 1]
        if bad:
            parser.error(f"--irreps takes 1D irreps (A1 A2 B1 B2), not {bad}")
    return args


def analyse(args):
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    from trot.gmps.block2_tools import from_block2_mps, prune_sectors, to_block2_mps
    from trot.gmps.hofstadter.hofstadter_cylinder_trial import (check_conversion, expectation_energy,
                                                                hamiltonian_mpo, measure_expectations)
    from trot.gmps.trial_files import save_trial_file

    clock = time.perf_counter
    start = clock()

    def log(text):
        print(f"[{clock() - start:7.0f} s] {text}", flush=True)

    label = args.label or args.trial.stem
    base, info = trial_blocks(args.trial)
    if any(np.iscomplexobj(B) for site in base for B in site.values()):
        raise SystemExit("complex trials are not supported (block2 SZ, real)")
    h1, u, nelec, meta = info["h1"], info["u"], tuple(info["nelec"]), info["meta"]
    n = h1.shape[-1]
    side = int(round(math.sqrt(n)))
    if side * side != n:
        raise SystemExit(f"{n} sites: not a square")
    perms = point_group(side)
    check_group(perms, h1)
    u_dmrg = meta.get("dmrg_u")
    parent_bond = max_bond_of(base)
    chi_target = args.chi or parent_bond
    swap_cap = args.swap_max_bond or 2 * parent_bond
    sum_cap = args.sum_max_bond or 4 * chi_target
    T, norm2 = normalised(normalised_right_canonical(base))
    del base
    log(f"{label}: {args.trial}, {side}x{side}, (N_up, N_dn) = {nelec}, U = {np.mean(u):g} (DMRG U {u_dmrg}), "
        f"bond {parent_bond}, saved <H> {info['energy']}; swaps keep <= {swap_cap} (tol {args.swap_tol:g}), sums "
        f"<= {sum_cap}, projected trials at {chi_target}")

    # ---- the copies R_g T -----------------------------------------------------------------------------------------
    copies, stats = {"E": T}, {"E": dict(swaps=0, discarded=0.0, bond=parent_bond)}
    copies["C2"] = reversed_sites(T, nelec)
    stats["C2"] = dict(swaps=0, discarded=0.0, bond=parent_bond)
    for name, source, perm_name in (("sigma_x", "E", "sigma_x"), ("sigma_d", "E", "sigma_d"),
                                    ("C4", "sigma_d", "sigma_x")):
        t0 = clock()
        log(f"{name}: {perm_name} on the {source} copy")
        state, _, swaps, discarded, largest = permute(copies[source], perms[perm_name], center=0, tol=args.swap_tol,
                                                      max_bond=swap_cap, log=log)
        prune_sectors(state)
        state = normalised_right_canonical(state)  # centre back on site 0 (the next permutation starts there)
        copies[name], _ = normalised(state)
        stats[name] = dict(swaps=swaps, discarded=discarded + stats[source]["discarded"],
                           bond=max_bond_of(copies[name]),
                           largest_during=largest, seconds=clock() - t0)
        log(f"{name}: {swaps} swaps, bonds max {largest} during, {stats[name]['bond']} after, discarded "
            f"{discarded:.3e} ({clock() - t0:.0f} s)")
    for name, partner in (("sigma_y", "sigma_x"), ("sigma_d'", "sigma_d"), ("C4^3", "C4")):
        copies[name] = reversed_sites(copies[partner], nelec)
        stats[name] = dict(stats[partner], swaps=stats[partner]["swaps"])

    # ---- characters, Gram matrix, spin flip -----------------------------------------------------------------------
    t0 = clock()
    gram = np.array([[block_overlap(copies[g], copies[h]).real for h in OPERATIONS] for g in OPERATIONS])
    table, names = group_tables({g: perms[g] for g in OPERATIONS})
    c = {g: gram[0, k] for k, g in enumerate(OPERATIONS)}
    gram_error = float(np.max(np.abs(gram - gram[0][table])))
    flip = nelec[0] == nelec[1]
    FT = flipped_sites(T, nelec) if flip else None
    cF = {g: block_overlap(FT, copies[g]).real for g in OPERATIONS} if flip else None
    singlet = flip and abs(cF["E"] - 1.0) < 1e-10
    log("characters <T|R_g T>: " + ", ".join(f"{g} {c[g]:+.6f}" for g in OPERATIONS)
        + f"; Gram matrix vs the group table: largest deviation {gram_error:.2e} ({clock() - t0:.0f} s)")
    if flip:
        log("with the spin flip <F T|R_g T>: " + ", ".join(f"{g} {cF[g]:+.6f}" for g in OPERATIONS)
            + (" (a singlet: F T = T)" if singlet else ""))

    threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch /= f"block2_point_group_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    scratch.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trial_dir = args.trial_dir or args.trial.parent
    ref = None
    if args.reference and Path(args.reference).exists():
        ref = budget.load_reference(args.reference, args.reference_key)
        if ref.shape != (n, n):
            raise SystemExit(f"{args.reference}: correlations {ref.shape}, the trial has {n} sites")
    result = dict(label=label, parent=str(args.trial), side=side, nelec=list(nelec), u=float(np.mean(u)),
                  u_dmrg=u_dmrg, parent_energy=info["energy"], parent_bond=parent_bond, chi=chi_target,
                  swap_max_bond=swap_cap, swap_tol=args.swap_tol, sum_max_bond=sum_cap, tol=args.tol,
                  operations=list(OPERATIONS), copies=stats, characters=c, characters_flip=cF, singlet=singlet,
                  gram_error=gram_error, reference=str(args.reference) if ref is not None else None)
    arrays = dict(gram=gram, perms=np.stack([perms[g] for g in OPERATIONS]))
    if ref is not None:
        result["reference_asymmetry"] = {g: float(np.abs(ref[np.ix_(p, p)] - ref).max()) for g, p in perms.items()}
        log("reference <S.S>/3 asymmetry: " + ", ".join(f"{g} {v:.1e}" for g, v in
                                                         result["reference_asymmetry"].items()))
    try:
        driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ, n_threads=threads,
                            stack_mem=int(os.environ.get("STACK_GB", 32)) << 30)
        driver.initialize_system(n_sites=n, n_elec=sum(nelec), spin=nelec[0] - nelec[1])
        h_up, h_dn = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
        identity = driver.get_identity_mpo()
        mpo = hamiltonian_mpo(driver, h_up, h_dn, u)
        mpo_dmrg = (hamiltonian_mpo(driver, h_up, h_dn, u_dmrg)
                    if u_dmrg is not None and not np.allclose(u_dmrg, u) else None)

        def b2(sites, tag):
            sites = list(sites)
            prune_sectors(sites)
            return to_block2_mps(normalised_right_canonical(sites), *nelec, driver, tag=tag)

        def element(bra, op, ket):
            return complex(driver.expectation(bra, op, ket)
                           / np.sqrt(driver.expectation(bra, identity, bra) * driver.expectation(ket, identity, ket)))

        # ---- <T|H R_g|T> ------------------------------------------------------------------------------------------
        t0 = clock()
        ket_T = b2(T, "PGT")
        kets = {"E": ket_T}
        for k, g in enumerate(OPERATIONS[1:], start=1):
            kets[g] = b2(copies[g], f"PGC{k}")
        h = {g: element(ket_T, mpo, kets[g]).real for g in OPERATIONS}
        hF = None
        if flip and not singlet:
            ket_F = b2(FT, "PGF")
            hF = {g: element(ket_F, mpo, kets[g]).real for g in OPERATIONS}
        elif singlet:
            hF = dict(h)
        log("<T|H R_g|T>: " + ", ".join(f"{g} {h[g]:+.6f}" for g in OPERATIONS) + f" ({clock() - t0:.0f} s)")

        # ---- the copies' own energies: H commutes with every R_g, so an exact copy has <R_g T|H|R_g T> = <T|H|T>.
        # The difference is the swaps' truncation error, reference-free (the Gram check needs nonzero characters and
        # sees nothing in a trial without symmetry). C2 is exact; the C2 partners share their copy's energy.
        t0 = clock()
        e_T = h["E"]
        stats["E"].update(energy=e_T, energy_error=0.0)
        stats["C2"].update(energy=e_T, energy_error=0.0)
        for name, partner in (("sigma_x", "sigma_y"), ("sigma_d", "sigma_d'"), ("C4", "C4^3")):
            e = element(kets[name], mpo, kets[name]).real
            for g in (name, partner):
                stats[g].update(energy=e, energy_error=e - e_T)
        log("copies' energies <R_g T|H|R_g T> - <T|H|T> (0 for exact copies): " + ", ".join(
            f"{g} {stats[g]['energy_error']:+.6f}" for g in ("sigma_x", "sigma_d", "C4")) + f" ({clock() - t0:.0f} s)")
        plain = weights_and_energies(c, h)
        effective = effective_of(c, h, cF, hF) if flip else plain
        result.update(h=h, h_flip=hF, weights={k: v[0] for k, v in plain.items()},
                      energies={k: v[1] for k, v in plain.items()},
                      weights_effective={k: v[0] for k, v in effective.items()},
                      energies_effective={k: v[1] for k, v in effective.items()})
        log(f"{'irrep':6s} {'weight':>10s} {'E_Gamma':>14s} {'weight eff':>11s} {'E_Gamma eff':>14s}  (eff: (1 + F) "
            f"P_Gamma T, what the rotated SZ trial's walkers see)")
        for irrep in CHARACTERS:
            log(f"{irrep:6s} {plain[irrep][0]:10.6f} {plain[irrep][1]:14.8f} {effective[irrep][0]:11.6f} "
                f"{effective[irrep][1]:14.8f}")

        # ---- the parent's own observables --------------------------------------------------------------------------
        t0 = clock()
        parent_d = derived(measure_expectations(driver, ket_T, "all", nelec), nelec)
        result["parent_observables"] = summary_of(parent_d, correlation_report(parent_d["C"], ref, side)
                                                  if ref is not None else {}, perms)
        arrays.update(arrays_of("parent", parent_d))
        log("parent: largest change under g of n_i / <S^z S^z>: " + ", ".join(
            f"{g} {v['density']:.1e}/{v['szsz']:.1e}" for g, v in result["parent_observables"]["asymmetry"].items())
            + f" ({clock() - t0:.0f} s)")

        # ---- projected trials ---------------------------------------------------------------------------------------
        irreps = args.irreps or [g for g in ("A1", "A2", "B1", "B2")
                                 if effective[g][0] >= args.min_weight]
        projections = {}
        for irrep in irreps:
            if effective[irrep][0] < 1e-8 or plain[irrep][0] < 1e-8:
                log(f"{irrep}: weight {plain[irrep][0]:.1e} (effective {effective[irrep][0]:.1e}): not projected")
                continue
            t0 = clock()
            a = np.array([chi(irrep, g) / 8.0 for g in OPERATIONS])
            log(f"{irrep}: projecting (weight {plain[irrep][0]:.6f}, effective {effective[irrep][0]:.6f})")
            X, dropped_sum, dropped_last = projected([copies[g] for g in OPERATIONS], a, sum_cap, chi_target, args.tol,
                                                     log=log)
            X, _ = normalised(X)
            overlaps = np.array([block_overlap(X, copies[g]).real for g in OPERATIONS])
            exact_norm2 = float(a @ gram @ a)
            fidelity = abs(float(a @ overlaps)) / math.sqrt(exact_norm2)
            ket = b2(X, f"PGX{irrep}")
            energy = float(expectation_energy(driver, mpo, identity, ket).real)
            energy_dmrg = (float(expectation_energy(driver, mpo_dmrg, identity, ket).real)
                           if mpo_dmrg is not None else None)
            expectations = measure_expectations(driver, ket, "all", nelec)
            d = derived(expectations, nelec)
            metrics = correlation_report(d["C"], ref, side) if ref is not None else {}
            record = dict(weight=plain[irrep][0], weight_effective=effective[irrep][0],
                          energy_exact_projection=plain[irrep][1], energy_effective=effective[irrep][1],
                          exact_norm2=exact_norm2, fidelity=fidelity, discarded_sum=dropped_sum,
                          discarded_last=dropped_last, bond=max_bond_of(X), energy=energy, energy_dmrg=energy_dmrg,
                          **summary_of(d, metrics, perms))
            arrays.update(arrays_of(f"proj_{irrep}", d))
            worst = max(max(v["density"], v["szsz"]) for v in record["asymmetry"].values())
            log(f"{irrep}: bond {record['bond']}, fidelity to the exact projection {fidelity:.8f} (|P T|^2 "
                f"{exact_norm2:.6f} vs weight {plain[irrep][0]:.6f}), <H> at U = {np.mean(u):g} {energy:.8f}"
                + (f", at U = {u_dmrg:g} {energy_dmrg:.8f}" if energy_dmrg is not None else "")
                + f", <S^2> {d['s2']:.4f}, largest asymmetry left {worst:.1e}, double occupancy "
                f"{record['double_mean']:.4f}, holes std {record['holes_std']:.4f}, natural gap "
                f"{record['natural'][0]['gap']:.4f}"
                + (f", <S^z S^z> 474 pairs {metrics['short']:.5f} ({metrics['relative_short']:.2f} %)"
                   if metrics else "") + f" ({clock() - t0:.0f} s)")
            projections[irrep] = (record, ket, expectations, d)
        result["projections"] = {k: v[0] for k, v in projections.items()}

        # ---- trial files -----------------------------------------------------------------------------------------
        if projections and args.save != "none":
            ranked = sorted(projections, key=lambda k: projections[k][0]["energy_effective"])
            chosen = ranked if args.save == "all" else ranked[:1]
            for irrep in chosen:
                t0 = clock()
                record, ket, expectations, d = projections[irrep]
                tensors, labels = from_block2_mps(driver, ket, tag=f"EPG{irrep}")
                check_conversion(tensors, expectations, n)
                rdm1 = np.stack([expectations["one_body"][0].T, expectations["one_body"][1].T]).real
                trial_meta = dict(meta)
                trial_meta.update(code="trial_point_group.py: P_Gamma T (C4v of the open square), compressed",
                                  point_group_irrep=irrep, point_group_parent=str(args.trial),
                                  parent_energy=info["energy"], point_group_weight=record["weight"],
                                  point_group_weight_effective=record["weight_effective"],
                                  point_group_fidelity=record["fidelity"], spin_square=d["s2"],
                                  sz_bond_max=int(max(A.shape[2] for A in tensors)))
                if record["energy_dmrg"] is not None:
                    trial_meta["energy_at_dmrg_u"] = record["energy_dmrg"]
                path = trial_dir / f"{args.trial.stem}_pg{irrep}.npz"
                save_trial_file(path, tensors, labels, h1=h1, u=u, nelec=nelec, rdm1=rdm1, energy=record["energy"],
                                meta=trial_meta, expectations=expectations)
                record["trial_file"] = str(path)
                del tensors
                log(f"{irrep}: saved {path} ({clock() - t0:.0f} s)")
        driver.finalize()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        out_json = args.out_dir / f"point_group_{label}.json"
        out_json.write_text(json.dumps(result, indent=1, default=float))
        np.savez(args.out_dir / f"point_group_{label}.npz", **arrays)
        log(f"wrote {out_json} and its .npz")


# ---------------------------------------------------------------- a determinant trial (NumPy, exact)

def is_determinant(path):
    """An npz of occupied orbitals Ca, Cb (pyscf uhf.npz, safire_trial_to_npz.py, det_cpmc_8x8.py orbitals.npz)."""
    with np.load(path) as z:
        return "Ca" in z.files and "Cb" in z.files


def determinant_state(gamma, C, C_x, nelec):
    """derived()'s dict for a state given by its one-body matrices and <S^z S^z>, <S^x S^x> (spsm = 2 C_x gives C_x
    back: C_x is symmetric and its diagonal is diag C in any state)."""
    return derived(dict(one_body=gamma, szsz=C, spsm=2.0 * np.asarray(C_x)), nelec)


def analyse_determinant(args):
    """The determinant path: the same numbers and files as analyse, exactly. R_g |D> is the determinant of the
    permuted orbital rows (det_cpmc_8x8.image_orbitals: no swaps, no truncation, Gram error ~1e-15); the characters
    <D|R_g D>, <D|H R_g|D> and with the spin flip by nonorthogonal Wick (det_cpmc_8x8.uhf_pair), F |SD(Ca, Cb)> =
    +|SD(Cb, Ca)> for N_up = N_dn ((-i)^N (-1)^(N_up N_dn) = 1); the 1D projections sum_g chi(g) / 8 R_g |D> as sums of
    determinants (det_cpmc_8x8.multi_det_correlations: energy, C, C_x, one-body matrices), fidelity 1. H is the open
    square's hopping (det_cpmc_8x8.square_h1) with U = --u (the files carry no Hamiltonian). No trial files: the
    projected determinant trial is built by det_cpmc_8x8.py --symmetrize itself."""
    from trot.gmps import det_cpmc_8x8 as det

    clock = time.perf_counter
    start = clock()

    def log(text):
        print(f"[{clock() - start:7.0f} s] {text}", flush=True)

    label = args.label or args.trial.stem
    with np.load(args.trial) as z:
        orbitals = [np.asarray(z["Ca"]), np.asarray(z["Cb"])]
    for C in orbitals:
        if np.iscomplexobj(C) and np.abs(C.imag).max() > 1e-10:
            raise SystemExit(f"{args.trial}: complex orbitals")
    Ca, Cb = (np.real(C) for C in orbitals)
    n = Ca.shape[0]
    side = int(round(math.sqrt(n)))
    if side * side != n or Cb.shape[0] != n:
        raise SystemExit(f"{args.trial}: orbitals on {Ca.shape[0]} / {Cb.shape[0]} sites, not a square lattice")
    nelec = (Ca.shape[1], Cb.shape[1])
    u = float(args.u)
    h1 = det.square_h1(side)
    perms = point_group(side)
    check_group(perms, h1)
    Qa, Qb = np.linalg.qr(Ca)[0], np.linalg.qr(Cb)[0]
    D = (Qa, Qb)
    energy = det.determinant_energy(h1, Qa, Qb, u)
    sz = 0.5 * (np.sum(Qa ** 2, axis=1) - np.sum(Qb ** 2, axis=1))
    stag = (-1.0) ** (np.arange(n) % side + np.arange(n) // side)
    moments = dict(max_abs=float(np.abs(sz).max()), mean_abs=float(np.abs(sz).mean()), m_s=float(np.mean(stag * sz)))
    log(f"{label}: determinant {args.trial}, {side}x{side}, (N_up, N_dn) = {nelec}, U = {u:g}: <D|H|D> "
        f"{energy:.8f}, <S^2> {det.spin_square(Qa, Qb):.4f}, |S^z_i| max {moments['max_abs']:.4f} mean "
        f"{moments['mean_abs']:.4f}, staggered m {moments['m_s']:+.5f}")

    images = {g: det.image_orbitals(Qa, Qb, perms[g]) for g in OPERATIONS}
    pairs = {g: det.uhf_pair(h1, u, D, images[g]) for g in OPERATIONS}
    c = {g: pairs[g][0] for g in OPERATIONS}
    h = {g: pairs[g][1] for g in OPERATIONS}
    gram = np.array([[det.uhf_pair(h1, u, images[g], images[k])[0] for k in OPERATIONS] for g in OPERATIONS])
    table, _ = group_tables({g: perms[g] for g in OPERATIONS})
    gram_error = float(np.max(np.abs(gram - gram[0][table])))
    flip = nelec[0] == nelec[1]
    cF = hF = None
    if flip:
        flipped = {g: det.uhf_pair(h1, u, (Qb, Qa), images[g]) for g in OPERATIONS}
        cF = {g: flipped[g][0] for g in OPERATIONS}
        hF = {g: flipped[g][1] for g in OPERATIONS}
    singlet = flip and abs(cF["E"] - 1.0) < 1e-10
    log("characters <D|R_g D>: " + ", ".join(f"{g} {c[g]:+.6f}" for g in OPERATIONS)
        + f"; Gram matrix vs the group table: largest deviation {gram_error:.2e} (exact copies)")
    if flip:
        log("with the spin flip <F D|R_g D>: " + ", ".join(f"{g} {cF[g]:+.6f}" for g in OPERATIONS)
            + (" (a closed shell: F D = D)" if singlet else ""))
    log("<D|H R_g|D>: " + ", ".join(f"{g} {h[g]:+.6f}" for g in OPERATIONS))
    plain = weights_and_energies(c, h)
    effective = effective_of(c, h, cF, hF) if flip else plain
    log(f"{'irrep':6s} {'weight':>10s} {'E_Gamma':>14s} {'weight eff':>11s} {'E_Gamma eff':>14s}  (eff: (1 + F) "
        f"P_Gamma D, what the walkers of the determinant turned by 90 degrees see; plain: as used unrotated)")
    for irrep in CHARACTERS:
        log(f"{irrep:6s} {plain[irrep][0]:10.6f} {plain[irrep][1]:14.8f} {effective[irrep][0]:11.6f} "
            f"{effective[irrep][1]:14.8f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ref = None
    if args.reference and Path(args.reference).exists():
        ref = budget.load_reference(args.reference, args.reference_key)
        if ref.shape != (n, n):
            raise SystemExit(f"{args.reference}: correlations {ref.shape}, the trial has {n} sites")
    result = dict(label=label, kind="determinant", parent=str(args.trial), side=side, nelec=list(nelec), u=u,
                  u_dmrg=None, parent_energy=energy, parent_bond=None, chi=None, swap_max_bond=None, swap_tol=None,
                  sum_max_bond=None, tol=None, operations=list(OPERATIONS),
                  copies={g: dict(swaps=0, discarded=0.0, bond=None) for g in OPERATIONS}, characters=c,
                  characters_flip=cF, singlet=singlet, gram_error=gram_error, moments=moments,
                  reference=str(args.reference) if ref is not None else None, h=h, h_flip=hF,
                  weights={k: v[0] for k, v in plain.items()}, energies={k: v[1] for k, v in plain.items()},
                  weights_effective={k: v[0] for k, v in effective.items()},
                  energies_effective={k: v[1] for k, v in effective.items()})
    arrays = dict(gram=gram, perms=np.stack([perms[g] for g in OPERATIONS]))
    if ref is not None:
        result["reference_asymmetry"] = {g: float(np.abs(ref[np.ix_(p, p)] - ref).max()) for g, p in perms.items()}

    C, C_x = budget.determinant_correlations(Qa, Qb)
    parent_d = determinant_state(np.stack([Qa @ Qa.T, Qb @ Qb.T]), C, C_x, nelec)
    result["parent_observables"] = summary_of(parent_d, correlation_report(parent_d["C"], ref, side)
                                              if ref is not None else {}, perms)
    arrays.update(arrays_of("parent", parent_d))
    log("parent: largest change under g of n_i / <S^z S^z>: " + ", ".join(
        f"{g} {v['density']:.1e}/{v['szsz']:.1e}" for g, v in result["parent_observables"]["asymmetry"].items()))

    irreps = args.irreps or [g for g in ("A1", "A2", "B1", "B2")
                             if max(plain[g][0], effective[g][0]) >= args.min_weight]
    projections = {}
    for irrep in irreps:
        if plain[irrep][0] < 1e-8:
            log(f"{irrep}: weight {plain[irrep][0]:.1e}: P D = 0, not projected")
            continue
        a = np.array([chi(irrep, g) / 8.0 for g in OPERATIONS])
        C, C_x, e_proj, extra = det.multi_det_correlations(h1, u, [images[g] for g in OPERATIONS], a, log=log,
                                                           details=True)
        d = determinant_state(extra["gamma"], C, C_x, nelec)
        metrics = correlation_report(d["C"], ref, side) if ref is not None else {}
        record = dict(weight=plain[irrep][0], weight_effective=effective[irrep][0],
                      energy_exact_projection=plain[irrep][1], energy_effective=effective[irrep][1],
                      exact_norm2=float(a @ gram @ a), fidelity=1.0, discarded_sum=0.0, discarded_last=0.0, bond=None,
                      energy=float(e_proj), energy_dmrg=None, smallest_singular_value=extra["smallest"],
                      **summary_of(d, metrics, perms))
        arrays.update(arrays_of(f"proj_{irrep}", d))
        worst = max(max(v["density"], v["szsz"]) for v in record["asymmetry"].values())
        log(f"{irrep}: exact projection (8 determinants), |P D|^2 {record['exact_norm2']:.6f} (weight "
            f"{plain[irrep][0]:.6f}), <H> at U = {u:g} {e_proj:.8f} (E_Gamma {plain[irrep][1]:.8f}), <S^2> "
            f"{d['s2']:.4f}, largest asymmetry left {worst:.1e}, double occupancy {record['double_mean']:.4f}, holes "
            f"std {record['holes_std']:.4f}, natural gap {record['natural'][0]['gap']:.4f}"
            + (f", <S^z S^z> 474 pairs {metrics['short']:.5f} ({metrics['relative_short']:.2f} %)" if metrics else ""))
        projections[irrep] = record
    result["projections"] = projections
    out_json = args.out_dir / f"point_group_{label}.json"
    out_json.write_text(json.dumps(result, indent=1, default=float))
    np.savez(args.out_dir / f"point_group_{label}.npz", **arrays)
    log(f"wrote {out_json} and its .npz")


# ---------------------------------------------------------------- --collect

def collect(args):
    files = sorted(args.collect.glob("point_group_*.json"))
    if not files:
        raise SystemExit(f"{args.collect}: no point_group_*.json")
    rows = [json.loads(f.read_text()) for f in files]
    nan = float("nan")
    print(f"{'trial':26s} {'E_T':>11s} {'swap cap':>8s} {'copies: discarded (sigma_d, C4)':>32s} "
          f"{'dE copy (sigma_d, C4)':>22s} {'Gram dev':>9s}   " + " ".join(f"{'w_' + g:>8s}" for g in CHARACTERS)
          + "   (effective weights; dE copy = <R_g T|H|R_g T> - <T|H|T>, 0 for exact copies)")
    for r in rows:
        st = r["copies"]
        w = r.get("weights_effective", {})
        cap = "-" if r.get("swap_max_bond") is None else str(r["swap_max_bond"])
        print(f"{r['label']:26s} {r['parent_energy'] or nan:11.5f} {cap:>8s} "
              f"{st['sigma_d']['discarded']:15.2e} {st['C4']['discarded']:15.2e}  "
              f"{st['sigma_d'].get('energy_error', nan):+10.4f} {st['C4'].get('energy_error', nan):+10.4f}  "
              f"{r['gram_error']:9.1e}   " + " ".join(f"{w.get(g, nan):8.4f}" for g in CHARACTERS))
    print(f"\n{'trial':26s} {'irrep':5s} {'E_Gamma eff':>12s} {'E_T(X)':>11s} {'fidelity':>9s} {'<S^2>':>7s} "
          f"{'asym':>8s} {'d':>7s} {'holes std':>9s} {'gap':>6s} {'474 L1':>8s} {'rel %':>6s}  file")
    for r in rows:
        for irrep, p in r.get("projections", {}).items():
            worst = max(max(v["density"], v["szsz"]) for v in p["asymmetry"].values())
            m = p.get("metrics") or {}
            print(f"{r['label']:26s} {irrep:5s} {p['energy_effective']:12.5f} {p['energy']:11.5f} "
                  f"{p['fidelity']:9.6f} {p['s2']:7.3f} {worst:8.1e} {p['double_mean']:7.4f} {p['holes_std']:9.4f} "
                  f"{p['natural'][0]['gap']:6.4f} {m.get('short', float('nan')):8.5f} "
                  f"{m.get('relative_short', float('nan')):6.2f}  {p.get('trial_file', '-')}")
        po = r.get("parent_observables")
        if po:
            worst = max(max(v["density"], v["szsz"]) for v in po["asymmetry"].values())
            m = po.get("metrics") or {}
            print(f"{r['label']:26s} {'(T)':5s} {'':12s} {r['parent_energy'] or float('nan'):11.5f} {'':9s} "
                  f"{po['s2']:7.3f} {worst:8.1e} {po['double_mean']:7.4f} {po['holes_std']:9.4f} "
                  f"{po['natural'][0]['gap']:6.4f} {m.get('short', float('nan')):8.5f} "
                  f"{m.get('relative_short', float('nan')):6.2f}")
    summary = args.collect / "summary.json"
    summary.write_text(json.dumps(rows, indent=1, default=float))
    print(f"\nwrote {summary}")


def main(argv=None):
    args = parse_args(argv)
    if args.collect is not None:
        collect(args)
    elif is_determinant(args.trial):
        analyse_determinant(args)
    else:
        analyse(args)


if __name__ == "__main__":
    main()
