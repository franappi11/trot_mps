"""Test-only Fock-space oracles for complex (Peierls-phase) Hubbard models, independent of the MPS code.

Conventions match trot.trial.mps and tests/helpers/hubbard_fock.py: the 4^L interleaved basis with site 0 the most
significant base-4 digit, local index p = n_up + 2 n_dn, fermion modes m = 2 i + s ordered site by site with up first,
a basis state being prod_{occupied m, increasing} c+_m |0>. Here everything is built from explicit sparse mode
operators with their Jordan-Wigner signs, complex throughout: H with a complex or per-spin h1 and a per-site U,
determinants of complex orbitals (as products of creation operators), mixed estimators <T|O|W> / <T|W>, and exact
charge-labelled MPS of any state with definite (N_up, N_dn).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp


@lru_cache(maxsize=None)
def occupations(L):
    """(4^L, 2L) mode occupations of the basis states."""
    states = np.arange(4**L)
    occ = np.zeros((4**L, 2 * L), dtype=np.int64)
    for s in range(L):
        p = (states // 4 ** (L - 1 - s)) % 4
        occ[:, 2 * s] = p % 2
        occ[:, 2 * s + 1] = p // 2
    return occ


@lru_cache(maxsize=None)
def annihilators(L):
    """The 2L annihilation operators c_m (sparse, complex): c_m |n> = (-1)^{sum_{m' < m} n_m'} |n - e_m>."""
    occ = occupations(L)
    dim = 4**L
    states = np.arange(dim)
    ops = []
    for m in range(2 * L):
        site, spin = divmod(m, 2)
        src = states[occ[:, m] == 1]
        dst = src - (1 if spin == 0 else 2) * 4 ** (L - 1 - site)
        sign = (-1.0) ** occ[src][:, :m].sum(axis=1)
        ops.append(sp.csr_matrix((sign.astype(complex), (dst, src)), shape=(dim, dim)))
    return tuple(ops)


def c(L, i, s):
    return annihilators(L)[2 * i + s]


def cdag(L, i, s):
    return annihilators(L)[2 * i + s].conj().T.tocsr()


def number(L, i, s):
    return (cdag(L, i, s) @ c(L, i, s)).tocsr()


def hamiltonian(h1, u):
    """sum_s sum_ij h1_s[i, j] c+_is c_js + sum_i u_i n_i,up n_i,dn; h1 (L, L) or (2, L, L), u scalar or (L,)."""
    h1 = np.asarray(h1)
    h = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    L = h[0].shape[0]
    u = np.broadcast_to(np.asarray(u, dtype=float), (L,))
    H = sp.csr_matrix((4**L, 4**L), dtype=complex)
    for s in (0, 1):
        for i, j in zip(*np.nonzero(h[s])):
            H = H + h[s][i, j] * (cdag(L, i, s) @ c(L, j, s))
    for i in range(L):
        H = H + u[i] * (number(L, i, 0) @ number(L, i, 1))
    return H.tocsr()


def vacuum(L):
    v = np.zeros(4**L, dtype=complex)
    v[0] = 1.0
    return v


def sd_vector(Ca, Cb):
    """(prod_k a+_k)(prod_l b+_l)|0>, a+_k = sum_i Ca[i, k] c+_i,up: the alpha-block determinant of hubbard_fock."""
    L = Ca.shape[0]
    v = vacuum(L)
    for C, s in ((Cb, 1), (Ca, 0)):  # the beta block acts first
        for k in reversed(range(C.shape[1])):
            op = sum(C[i, k] * cdag(L, i, s) for i in range(L))
            v = op @ v
    return v


def ghf_vector(C):
    """g+_0 g+_1 ... g+_{N-1} |0>, g+_k = sum_i C[i, k] c+_i,up + C[L + i, k] c+_i,dn for GHF orbitals C (2L, N), up rows
    first (trot.trial.ghf): the ordering of sd_vector, which a block-diagonal C (up columns first) reproduces, so
    <ghf_vector(C)|sd_vector(Wu, Wd)> = det([C_up^+ Wu, C_dn^+ Wd]) (trot.trial.ghf.overlap_u)."""
    L = C.shape[0] // 2
    v = vacuum(L)
    for k in reversed(range(C.shape[1])):
        op = sum(C[i, k] * cdag(L, i, 0) + C[L + i, k] * cdag(L, i, 1) for i in range(L))
        v = op @ v
    return v


def mps_vector(tensors):
    """Dense 4^L vector of an MPS (D_left, 4, D_right) with boundary bonds of dimension 1."""
    v = np.ones((1, 1), dtype=complex)
    for A in tensors:
        A = np.asarray(A)
        v = np.einsum("xa,apb->xpb", v, A).reshape(-1, A.shape[2])
    return v[:, 0]


def sector_indices(L, nup, ndn):
    occ = occupations(L)
    return np.flatnonzero((occ[:, 0::2].sum(axis=1) == nup) & (occ[:, 1::2].sum(axis=1) == ndn))


def ground_state(h1, u, nup, ndn):
    """(E0, normalised 4^L vector) of H in the (nup, ndn) sector (dense eigh of the sector block)."""
    L = np.shape(h1)[-1]
    idx = sector_indices(L, nup, ndn)
    H = hamiltonian(h1, u)[idx][:, idx].toarray()
    energies, vectors = np.linalg.eigh(H)
    v = np.zeros(4**L, dtype=complex)
    v[idx] = vectors[:, 0]
    return float(energies[0]), v


def random_sector_state(L, nup, ndn, rng):
    v = np.zeros(4**L, dtype=complex)
    idx = sector_indices(L, nup, ndn)
    v[idx] = rng.standard_normal(len(idx)) + 1j * rng.standard_normal(len(idx))
    return v / np.linalg.norm(v)


def exact_mps(vector, L, nup, ndn, tolerance=1.0e-13, dtype=complex):
    """Exact charge-labelled d=4 MPS (tensors, (N_up, N_dn) labels) of a state with definite (nup, ndn): a left-to-
    right SVD sweep factoring every bond charge sector separately (complex SVDs; dtype=float: real SVDs of a real
    vector, real tensors, as block2's real drivers need)."""
    physical = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    M = np.asarray(vector, dtype=dtype).reshape(1, -1)
    left_labels = np.zeros((1, 2), dtype=int)
    tensors, charges = [], [left_labels]
    scale = np.linalg.norm(M)
    for _ in range(L - 1):
        D = M.shape[0]
        R = M.reshape(D * 4, -1)
        row_labels = (left_labels[:, None, :] + physical[None]).reshape(-1, 2)
        columns, labels, remainder = [], [], []
        for label in sorted(set(map(tuple, row_labels.tolist()))):
            rows = np.flatnonzero(np.all(row_labels == label, axis=1))
            u, sv, vh = np.linalg.svd(R[rows], full_matrices=False)
            for k in np.flatnonzero(sv > tolerance * scale):
                column = np.zeros(D * 4, dtype=dtype)
                column[rows] = u[:, k]
                columns.append(column)
                labels.append(label)
                remainder.append(sv[k] * vh[k])
        tensors.append(np.stack(columns, axis=1).reshape(D, 4, -1))
        left_labels = np.asarray(labels, dtype=int)
        charges.append(left_labels)
        M = np.stack(remainder)
    last = M.reshape(M.shape[0], 4, 1).copy()
    allowed = np.all(left_labels[:, None, :] + physical[None] == np.array([nup, ndn]), axis=-1)
    last[~allowed] = 0.0
    tensors.append(last)
    charges.append(np.array([[nup, ndn]]))
    return tensors, tuple(charges)


def mixed(trial, walker, operator):
    """<trial|O|walker> / <trial|walker> (complex)."""
    return complex(np.vdot(trial, operator @ walker) / np.vdot(trial, walker))


def one_body_mixed(trial, walker, L):
    """G_s[i, j] = <T|c+_is c_js|W> / <T|W>, (2, L, L) complex."""
    overlap = np.vdot(trial, walker)
    G = np.zeros((2, L, L), dtype=complex)
    for s in (0, 1):
        for j in range(L):
            cw = c(L, j, s) @ walker
            for i in range(L):
                G[s, i, j] = np.vdot(trial, cdag(L, i, s) @ cw) / overlap
    return G


def spsm_mixed(trial, walker, L):
    """<T|S^+_i S^-_j|W> / <T|W>, S^+ = c+_up c_dn, S^- = c+_dn c_up."""
    overlap = np.vdot(trial, walker)
    plus = [cdag(L, i, 0) @ c(L, i, 1) for i in range(L)]
    minus = [cdag(L, i, 1) @ c(L, i, 0) for i in range(L)]
    return np.array([[np.vdot(trial, plus[i] @ (minus[j] @ walker)) / overlap for j in range(L)] for i in range(L)])


def szsz_mixed(trial, walker, L):
    overlap = np.vdot(trial, walker)
    sz = [0.5 * (number(L, i, 0) - number(L, i, 1)) for i in range(L)]
    return np.array([[np.vdot(trial, sz[i] @ (sz[j] @ walker)) / overlap for j in range(L)] for i in range(L)])


def density_mixed(trial, walker, L):
    """<n_i,s> mixed, (2, L)."""
    overlap = np.vdot(trial, walker)
    return np.array([[np.vdot(trial, number(L, i, s) @ walker) / overlap for i in range(L)] for s in (0, 1)])


def random_unitary_columns(L, n, rng):
    """n orthonormal complex columns."""
    q, _ = np.linalg.qr(rng.standard_normal((L, n)) + 1j * rng.standard_normal((L, n)))
    return q
