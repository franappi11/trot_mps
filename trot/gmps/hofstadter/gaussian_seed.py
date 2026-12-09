"""A complex Slater determinant as a block2 SZ|CPX MPS: the U = 0 seed of cylinder_pumping.py.

arXiv:2510.19907 starts its DMRG from the exact U = 0 integer-quantum-Hall state, made into an MPS by the
Fishman-White algorithm (PRB 92, 075132), and then raises U. trot's Fishman-White code (trot/gmps/utils.py,
sd_to_gmps) is real-only, but at pi/2 flux per triangle the orbitals are complex (no real gauge exists). This module
is a seed-only complex port of its NumPy reference path (make_orbital_plan, gate_pair, split_pair, plan_bonds):
the Givens rotations carry a phase and every transpose is Hermitian. utils.py and the CPMC engine are not touched.

Conventions as in utils.py and block2_tools.py:
- a spin channel is the determinant prod_k (sum_i C[i, k] c+_i)|0> of an L x N matrix C;
- the local basis is |0>, |up>, |dn>, |up dn>, indexed p = n_up + 2 n_dn;
- fermion modes are ordered site by site, up before down;
- bond labels count the particles to the left of the bond.

    C_up, info_up = fill_orbitals(h_up, n_up, x, take="left")
    up = channel_mps(C_up, chi=48)
    dn = channel_mps(fill_orbitals(h_dn, n_dn, x, take="right")[0], chi=48)
    sites = spinful_site_blocks(up, dn)            # then block2_tools.prune_sectors / right_canonicalize
    ket = to_block2_mps_cpx(sites, n_up, n_dn, driver)

Only fill_orbitals, channel_mps and spinful_site_blocks are needed without block2; to_block2_mps_cpx imports it.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

PHYSICAL = [(0, 0), (1, 0), (0, 1), (1, 1)]  # (n_up, n_dn) of the local states |0>, |up>, |dn>, |up dn>


# ----------------------------------------------------------------------------------------------------------------------
# Free-fermion orbitals
# ----------------------------------------------------------------------------------------------------------------------

def fill_orbitals(h, m, x, take="lowest", tol=1.0e-6):
    """The m lowest orbitals of H0 = sum_ij h[i, j] c+_i c_j, as an L x m matrix, and a report dict.

    If levels m-1 and m (0-based) are degenerate within tol, the degenerate levels are rotated into modes of
    definite position: the eigenvectors of x (one number per site, e.g. its ring) inside the degenerate space. An open
    cylinder has such levels in its edge states (the "two E = 0 states" of arXiv:2510.19907). take picks the
    leftmost modes ("left"), the rightmost ("right"), or keeps eigh's order ("lowest").
    """
    h = np.asarray(h)
    eps, vecs = np.linalg.eigh(h)
    report = {"gap": float(eps[m] - eps[m - 1]) if m < len(eps) else np.inf, "degenerate": 0, "filled": 0,
              "mode_x": []}
    if m == 0 or m == len(eps) or eps[m] - eps[m - 1] >= tol:
        C = vecs[:, :m]
    else:
        lo = int(np.searchsorted(eps, eps[m - 1] - tol))
        hi = int(np.searchsorted(eps, eps[m] + tol, side="right"))
        V = vecs[:, lo:hi]
        xs, W = np.linalg.eigh(V.conj().T @ (np.asarray(x, float)[:, None] * V))  # ascending <x>
        n_fill = m - lo
        if take == "left":
            chosen = V @ W[:, :n_fill]
        elif take == "right":
            chosen = V @ W[:, len(xs) - n_fill:]
        elif take == "lowest":
            chosen = V[:, :n_fill]
        else:
            raise ValueError("take must be 'left', 'right' or 'lowest'")
        C = np.hstack([vecs[:, :lo], chosen])
        report.update(degenerate=hi - lo, filled=n_fill, mode_x=[float(v) for v in xs])
    report["energy"] = float(np.real(np.trace(C.conj().T @ h @ C)))
    return C, report


def densities(C):
    """<n_i> of the determinant of C (orthonormal columns)."""
    return np.sum(np.abs(C) ** 2, axis=1)


# ----------------------------------------------------------------------------------------------------------------------
# One spin channel by Fishman-White
# ----------------------------------------------------------------------------------------------------------------------

class ChannelMps(NamedTuple):
    tensors: list      # (D_left, 2, D_right) complex, normalized
    labels: list       # L+1 int arrays: particles to the left of every bond index
    discarded: float   # squared norm the truncations removed (0 when exact)
    norm2: float       # squared norm before the final normalization: 1 - discarded, up to rounding


def _plan(U, eps):
    """Adaptive orbital plan, as utils.make_orbital_plan(mode="adaptive"), complex.

    At each site k, take the smallest block U[k:k+B] whose correlation matrix U U^H has an eigenvalue within eps of 0
    or 1. Rotate that pure mode onto site k with nearest-neighbour Givens rotations of the rows, and record each
    rotation as (p, c, s): rows p and p+1 go to (c r_p + s r_q, -conj(s) r_p + c r_q).
    Returns the occupation of the decoupled sites and the rotations, in the order they were made.
    """
    U = U.copy()
    L, N = U.shape
    occ = np.zeros(L, int)
    gates = []
    for k in range(L - 1):
        for B in range(2, L - k + 1):
            block = U[k:k + B]
            values, vectors = np.linalg.eigh(block @ block.conj().T)
            if min(values[0], 1.0 - values[-1]) < eps:
                break
        occupied = values[0] > 1.0 - values[-1]
        v = vectors[:, -1 if occupied else 0].copy()
        occ[k] = int(occupied)
        for j in range(B - 1, 0, -1):
            a, b = v[j - 1], v[j]
            # g = [[c, s], [-conj(s), c]] with c = cos(theta), s = sin(theta) e^{i phi} sends (a, b) to (r e^{i arg a}, 0)
            theta = np.arctan2(abs(b), abs(a))
            c, s = np.cos(theta), np.sin(theta) * np.exp(1j * (np.angle(a) - np.angle(b)))
            v[j - 1], v[j] = c * a + s * b, 0.0
            p = k + j - 1
            rp, rq = U[p].copy(), U[p + 1].copy()
            U[p], U[p + 1] = c * rp + s * rq, -np.conj(s) * rp + c * rq
            gates.append((p, c, s))
    occ[-1] = int(round(float(np.vdot(U[-1], U[-1]).real)))
    if occ.sum() != N:
        raise AssertionError("particle number lost while planning the orbital rotations")
    return occ, gates


def _sectors(row_q, col_q):
    """(charge, rows, columns) of every charge shared by the rows and the columns."""
    out = []
    for q in sorted(set(row_q.tolist()) & set(col_q.tolist())):
        out.append((q, np.flatnonzero(row_q == q), np.flatnonzero(col_q == q)))
    return out


def _shift_right(tensors, labels, i):
    """Centre from site i to i+1: charge-blocked QR of site i (exact)."""
    A = tensors[i]
    Dl, _, Dr = A.shape
    M = A.reshape(2 * Dl, Dr)
    row_q = (labels[i][:, None] + np.arange(2)).ravel()
    blocks = []
    for q, rows, cols in _sectors(row_q, labels[i + 1]):
        Q, R = np.linalg.qr(M[np.ix_(rows, cols)])
        blocks.append((q, rows, cols, Q, R))
    D = sum(Q.shape[1] for *_, Q, _ in blocks)
    left, right, new, col = np.zeros((2 * Dl, D), complex), np.zeros((D, Dr), complex), [], 0
    for q, rows, cols, Q, R in blocks:
        k = Q.shape[1]
        left[rows, col:col + k] = Q
        right[col:col + k][:, cols] = R
        new += [q] * k
        col += k
    tensors[i] = left.reshape(Dl, 2, D)
    tensors[i + 1] = np.tensordot(right, tensors[i + 1], axes=1)
    labels[i + 1] = np.asarray(new, int)


def _shift_left(tensors, labels, i):
    """Centre from site i to i-1: charge-blocked LQ of site i, the QR of its conjugate transpose (exact)."""
    A = tensors[i]
    Dl, _, Dr = A.shape
    M = A.reshape(Dl, 2 * Dr)
    col_q = (labels[i + 1][None, :] - np.arange(2)[:, None]).ravel()
    blocks = []
    for q, rows, cols in _sectors(labels[i], col_q):
        Qh, Rh = np.linalg.qr(M[np.ix_(rows, cols)].conj().T)  # M = Rh^H Qh^H: L = Rh^H, rows of Qh^H orthonormal
        blocks.append((q, rows, cols, Qh.conj().T, Rh.conj().T))
    D = sum(Q.shape[0] for *_, Q, _ in blocks)
    right, left, new, row = np.zeros((D, 2 * Dr), complex), np.zeros((Dl, D), complex), [], 0
    for q, rows, cols, Q, Lf in blocks:
        k = Q.shape[0]
        right[row:row + k][:, cols] = Q
        left[rows, row:row + k] = Lf
        new += [q] * k
        row += k
    tensors[i] = right.reshape(D, 2, Dr)
    tensors[i - 1] = np.tensordot(tensors[i - 1], left, axes=1)
    labels[i] = np.asarray(new, int)


def _gate_and_split(tensors, labels, p, c, s, chi, cutoff):
    """Apply the two-site gate of the row rotation (c, s) to sites p, p+1 (centre on the pair), then split by
    charge-blocked SVDs keeping the global top-chi Schmidt values above cutoff * the largest. Leaves the centre on
    p+1 and returns the discarded squared norm.

    The many-body gate of g = [[c, s], [-conj(s), c]] (it implements d+_i = sum_j conj(g_ij) c+_j) maps
    |10> -> c|10> + conj(s)|01>, |01> -> -s|10> + c|01>, |11> -> det(g)* |11> = |11>: for real s this is
    utils.gate_pair.
    """
    A, B = tensors[p], tensors[p + 1]
    Dl, Dr = A.shape[0], B.shape[2]
    T = np.einsum("anb,bmc->anmc", A, B)
    t01, t10 = T[:, 0, 1, :].copy(), T[:, 1, 0, :].copy()
    T[:, 1, 0, :] = c * t10 - s * t01
    T[:, 0, 1, :] = np.conj(s) * t10 + c * t01
    M = T.reshape(2 * Dl, 2 * Dr)
    row_q = (labels[p][:, None] + np.arange(2)).ravel()
    col_q = (labels[p + 2][None, :] - np.arange(2)[:, None]).ravel()
    blocks = [(q, rows, cols, *np.linalg.svd(M[np.ix_(rows, cols)], full_matrices=False))
              for q, rows, cols in _sectors(row_q, col_q)]
    flat = np.concatenate([sv for *_, sv, _ in blocks])
    order = np.argsort(-flat, kind="stable")
    count = len(flat) if chi is None else min(int(chi), len(flat))
    keep = order[:count]
    if cutoff:
        keep = keep[flat[keep] > cutoff * flat[order[0]]]
    mask = np.zeros(len(flat), bool)
    mask[keep] = True
    discarded = float(np.sum(flat[~mask] ** 2))
    kept, offset = [], 0
    for *_, sv, _ in blocks:
        kept.append(int(mask[offset:offset + len(sv)].sum()))
        offset += len(sv)
    D = sum(kept)
    left, right, new, col = np.zeros((2 * Dl, D), complex), np.zeros((D, 2 * Dr), complex), [], 0
    for (q, rows, cols, u, sv, vh), k in zip(blocks, kept):
        if not k:
            continue
        left[rows, col:col + k] = u[:, :k]
        right[col:col + k][:, cols] = sv[:k, None] * vh[:k]
        new += [q] * k
        col += k
    tensors[p] = left.reshape(Dl, 2, D)
    tensors[p + 1] = right.reshape(D, 2, Dr)
    labels[p + 1] = np.asarray(new, int)
    return discarded


def channel_mps(C, chi=None, cutoff=0.0, eps=1.0e-10) -> ChannelMps:
    """One spin channel (L x N, any full-rank complex columns) as a d=2 charge-labelled MPS by Fishman-White.

    The plan rotates the determinant onto an occupation state |n> with 2-site gates 1..M. The state is then the
    gates applied to |n> in reverse order (the last one first), each followed by a truncating split with the centre
    on the pair. So chi (max bond) and cutoff (relative Schmidt value) truncate optimally gate by gate. Equals the
    determinant up to a constant when nothing is discarded.
    """
    U, _ = np.linalg.qr(np.asarray(C, complex))
    L, N = U.shape
    if N == 0:
        return ChannelMps([np.array([1.0, 0.0], complex).reshape(1, 2, 1)] * L, [np.zeros(1, int)] * (L + 1), 0.0, 1.0)
    occ, gates = _plan(U, eps)
    tensors = [np.eye(2, dtype=complex)[o].reshape(1, 2, 1) for o in occ]
    labels = [np.zeros(1, int)]
    for o in occ:
        labels.append(labels[-1] + o)
    centre, discarded = None, 0.0  # None: the product state, where every site can be the centre
    for p, c, s in reversed(gates):
        if centre is not None:
            while centre > p:
                _shift_left(tensors, labels, centre)
                centre -= 1
            while centre < p:
                _shift_right(tensors, labels, centre)
                centre += 1
        discarded += _gate_and_split(tensors, labels, p, c, s, chi, cutoff)
        centre = p + 1
    norm2 = 1.0
    if centre is not None:  # all other sites are isometries, so the centre carries the norm
        norm2 = float(np.vdot(tensors[centre], tensors[centre]).real)
        tensors[centre] = tensors[centre] / np.sqrt(norm2)
    return ChannelMps(tensors, labels, discarded, norm2)


# ----------------------------------------------------------------------------------------------------------------------
# Both spins, and block2
# ----------------------------------------------------------------------------------------------------------------------

def spinful_site_blocks(up: ChannelMps, dn: ChannelMps):
    """The d=4 MPS of the two channels as one {((N_up, N_dn) on the left, p): block} dict per site, the format of
    block2_tools.site_blocks, built block by block without the dense chi_up*chi_dn bonds.

    The block of left sector (na, nb) and p = pa + 2 pb is (-1)^(pa nb) kron(A_up[na rows, pa, na+pa columns],
    A_dn[nb rows, pb, nb+pb columns]): rows and columns are (up index, down index) pairs, up-major. This is the
    sign and the order of utils.combine_channels and combined_charges, so the blocks equal block2_tools.site_blocks
    of sd_to_gmps's dense tensors.
    """
    sites = []
    for Aa, qal, qar, Ab, qbl, qbr in zip(up.tensors, up.labels[:-1], up.labels[1:],
                                          dn.tensors, dn.labels[:-1], dn.labels[1:]):
        blocks = {}
        for na in np.unique(qal):
            ra = np.flatnonzero(qal == na)
            for nb in np.unique(qbl):
                rb = np.flatnonzero(qbl == nb)
                for pa in (0, 1):
                    ca = np.flatnonzero(qar == na + pa)
                    Ba = Aa[np.ix_(ra, [pa], ca)][:, 0, :]
                    if not Ba.size or not np.any(Ba):
                        continue
                    for pb in (0, 1):
                        cb = np.flatnonzero(qbr == nb + pb)
                        Bb = Ab[np.ix_(rb, [pb], cb)][:, 0, :]
                        if not Bb.size or not np.any(Bb):
                            continue
                        blocks[((int(na), int(nb)), pa + 2 * pb)] = (-1) ** (pa * int(nb)) * np.kron(Ba, Bb)
        sites.append(blocks)
    return sites


def dense_tensors(sites, n_up, n_dn):
    """Dense (D, 4, D) tensors of per-site blocks, sectors laid out in sorted order: for tests on small systems."""
    shift = lambda s, p: (s[0] + PHYSICAL[p][0], s[1] + PHYSICAL[p][1])
    dims = [{(0, 0): 1}]
    for site in sites:
        dims.append({shift(s, p): B.shape[1] for (s, p), B in site.items()})
    offsets = []
    for d in dims:
        off, start = {}, 0
        for s in sorted(d):
            off[s] = (start, d[s])
            start += d[s]
        offsets.append((off, start))
    out = []
    for i, site in enumerate(sites):
        A = np.zeros((offsets[i][1], 4, offsets[i + 1][1]), complex)
        for (s, p), B in site.items():
            if s not in offsets[i][0]:  # a left sector the previous site never reaches: zero amplitude
                continue
            r0, _ = offsets[i][0][s]
            c0, _ = offsets[i + 1][0][shift(s, p)]
            A[r0:r0 + B.shape[0], p, c0:c0 + B.shape[1]] = B
        out.append(A)
    assert set(dims[-1]) == {(n_up, n_dn)}, "the MPS does not end in the target sector"
    return out


def to_block2_mps_cpx(sites, n_up, n_dn, driver, tag="KET"):
    """Right-canonical complex sector blocks as a block2 SZ|CPX MPS (centre at site 0, then two-site form).

    A copy of block2_tools.to_block2_mps for a complex driver: the tensors come from driver.bw.bs (block2.cpx.sz) and
    driver.bw.bx (block2.cpx), the quantum-number bookkeeping from block2.sz, as pyblock2/algebra/io.py does. The
    blocks must already be pruned and right-canonical (block2_tools.prune_sectors, right_canonicalize).
    """
    from block2 import SZ as BSZ
    from block2 import Global, VectorMKLInt
    from block2.sz import MPSInfo, StateInfo, VectorStateInfo

    bs, bx = driver.bw.bs, driver.bw.bx
    shift = lambda s, p: (s[0] + PHYSICAL[p][0], s[1] + PHYSICAL[p][1])
    n = len(sites)
    left = [{s: B.shape[0] for (s, _), B in site.items()} for site in sites]
    right = [{shift(s, p): B.shape[1] for (s, p), B in site.items()} for site in sites]
    for i in range(n - 1):
        assert left[i + 1] == right[i], f"bond {i + 1}: the two neighbouring sites disagree on its sectors"
    assert left[0] == {(0, 0): 1} and right[-1] == {(n_up, n_dn): 1}, "the MPS does not run from vacuum to target"

    q = lambda s: BSZ(s[0] + s[1], s[0] - s[1], 0)

    def state_info(dims):
        info = StateInfo()
        info.allocate(len(dims))
        for ix, (s, count) in enumerate(sorted(dims.items())):
            info.quanta[ix] = q(s)
            info.n_states[ix] = count
        info.sort_states()
        return info

    vacuum, target = BSZ(0, 0, 0), BSZ(n_up + n_dn, n_up - n_dn, 0)
    basis = [state_info({s: 1 for s in PHYSICAL}) for _ in range(n)]
    minfo = MPSInfo(n, vacuum, target, VectorStateInfo(basis))
    minfo.set_bond_dimension_full_fci(vacuum, vacuum)
    minfo.left_dims[0] = StateInfo(vacuum)
    for i in range(n):
        info = minfo.left_dims[i + 1]
        info.allocate(len(right[i]))
        for ix, (s, count) in enumerate(sorted(right[i].items())):
            info.quanta[ix] = q(s)
            info.n_states[ix] = count
        info.sort_states()
    minfo.right_dims[n] = StateInfo(vacuum)
    for i in range(n):
        info = minfo.right_dims[i]
        info.allocate(len(left[i]))
        for ix, (s, count) in enumerate(sorted(left[i].items())):
            info.quanta[ix] = target - q(s)
            info.n_states[ix] = count
        info.sort_states()
    minfo.tag = tag
    minfo.bond_dim = minfo.get_max_bond_dimension()
    minfo.save_mutable()
    minfo.save_data(f"{Global.frame.save_dir}/{tag}-mps_info.bin")

    tensors = []
    for site, local in zip(sites, basis):
        tensor = bs.SparseTensor()
        tensor.data = bs.VectorVectorPSSTensor([bs.VectorPSSTensor() for _ in range(local.n)])
        for (s, p), B in site.items():
            im = local.find_state(q(PHYSICAL[p]))
            assert im != -1
            tensor.data[im].append(((q(s), q(shift(s, p))), bx.Tensor(VectorMKLInt([B.shape[0], 1, B.shape[1]]))))
            np.array(tensor.data[im][-1][1], copy=False)[:] = B[:, None, :]
        tensors.append(tensor)
    umps = bs.UnfusedMPS()
    umps.info = minfo
    umps.n_sites = n
    umps.canonical_form = "K" + "R" * (n - 1)
    umps.center = 0
    umps.dot = 1
    umps.tensors = bs.VectorSpTensor(tensors)
    ket = umps.finalize()
    ket, _ = driver.adjust_mps(ket, dot=2)
    return ket
