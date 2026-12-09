"""Strong-coupling (t/U) tools for the half-filled Hubbard model with complex hoppings (the pi/2-flux Hofstadter-Hubbard
cylinders), NumPy only: the Schrieffer-Wolff (SW) dressed trial e^S |M> of test 4 of the trial study
(notes/trial_fidelity_and_symmetry.md, Section 11): the charge fluctuations go into e^S, the MPS bond of M into spin
entanglement only.

H = H_U + T, H_U = U sum_i n_i,up n_i,dn, T = sum_{i != j, s} h_s[i, j] c+_is c_js. At half filling T splits by the change
of the doublon number: T = T_0 + T_+1 + T_-1, T_+1 = sum h_s[i, j] n_i,-s c+_is c_js (1 - n_j,-s) (a doublon at i, a
holon at j), T_-1 = T_+1^dagger, [H_U, T_m] = m U T_m. The first-order SW generator

    S = (T_-1 - T_+1) / U = (1 / U) sum_{i != j, s} h_s[i, j] (n_j,-s - n_i,-s) c+_is c_js        (anti-Hermitian)

(the n n parts of T_+1 and T_-1 cancel) removes T_+-1 at first order, and the ground state is e^S |M> + O(t^2 / U^2)
with M in the singly occupied (spin) space: on a spin state, S |M> = -T_+1 |M> / U, the first-order admixture of
doublon-holon pairs. sw_generator_terms gives S as block2 SZ expressions (hofstadter_cylinder_trial.py --sw-dress
applies e^S = exp(-t K) with K = i S, t = i, by block2's td_dmrg).

M optimises the effective spin Hamiltonian, the canonical SW series on the singly occupied space (P its projector,
H_U = 0 there; R = Q / (0 - H_U), Q = 1 - P; P T P = 0 at half filling):

    H2 = P T R T P,   H3 = P T R T R T P,   H4 = P T R T R T R T P - (P T R^2 T P  P T R T P + h.c.) / 2.

An order-k term is a sum of processes of k hops on at most k sites. effective_spin_terms computes it exactly on every
connected cluster of at most `order` sites (cluster_series: the cluster's own Fock space and hoppings, all orders up to
`order`) and sums the cluster weights W(C) = H(C) - sum of the weights of the connected proper sub-clusters of C
(inclusion-exclusion: the SW series is linked, so a disconnected union adds nothing). Each weight is an operator on
the cluster's spins, expanded in products of S^z, S^+, S^- (spin_expansion; on singly occupied sites the fermion
bilinears act as plain spin matrices in the basis c+_1,s1 ... c+_n,sn |0>, whatever the fermion ordering), and becomes
block2 SZ expressions (spin_expressions: c, d up creation / annihilation, C, D down; S^z = (cd - CD) / 2, S^+ = cD,
S^- = Cd; hofstadter_cylinder_trial.py's conventions). At second order this is sum (4 |h_ij|^2 / U) (S_i . S_j - 1/4);
at third order the scalar chirality S_i . (S_j x S_k) of every triangle with flux (|coefficient| 24 |h h h| / U^2 at
pi/2); at fourth order ring exchange and further-neighbour couplings. The signs and conventions are those of the
numerics, not of a formula (tests/test_strong_coupling.py checks the series against exact large-U spectra and the
cluster sum against the series of the whole YC3 x 2 cylinder).
"""

from __future__ import annotations

import itertools
from functools import lru_cache, reduce

import numpy as np

_SPIN_BASIS = (np.eye(2), np.diag([0.5, -0.5]), np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [1.0, 0.0]]))
_SPIN_NORM2 = (2.0, 0.5, 1.0, 1.0)  # tr(b^H b) of 1, S^z, S^+, S^- (an orthogonal basis of the 2 x 2 matrices)
SPIN_NAMES = ("1", "Sz", "S+", "S-")
SPIN_STRINGS = {1: (("cd", 0.5), ("CD", -0.5)), 2: (("cD", 1.0),), 3: (("Cd", 1.0),)}


# ---------------------------------------------------------------------------------------------
# One cluster
# ---------------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def cluster_space(n):
    """The half-filled (N = n) sector of n sites: hops {(i, j, s): c+_is c_js (dim x dim)} (i != j), the per-site
    doublon occupations (dim, n) and the rows of the singly occupied states ordered as the spin basis (site 0 the most
    significant bit, up = 0, down = 1). Modes m = 2 i + s, a basis state prod_{occupied m, increasing} c+_m |0>."""
    dim = 4 ** n
    shifts = 2 * n - 1 - np.arange(2 * n)
    occ = (np.arange(dim)[:, None] >> shifts[None, :]) & 1
    sector = np.flatnonzero(occ.sum(axis=1) == n)
    index = -np.ones(dim, dtype=int)
    index[sector] = np.arange(len(sector))
    occ = occ[sector]
    hops = {}
    for i, j in itertools.permutations(range(n), 2):
        for s in (0, 1):
            a, b = 2 * i + s, 2 * j + s
            M = np.zeros((len(sector), len(sector)))
            for k in np.flatnonzero((occ[:, b] == 1) & (occ[:, a] == 0)):
                o = occ[k].copy()
                sign = (-1) ** int(o[:b].sum())
                o[b] = 0
                sign *= (-1) ** int(o[:a].sum())
                o[a] = 1
                M[index[int(np.sum(o << shifts))], k] = sign
            hops[(i, j, s)] = M
    doublons = occ[:, 0::2] & occ[:, 1::2]
    rows = np.flatnonzero(((occ[:, 0::2] + occ[:, 1::2]) == 1).all(axis=1))
    spin_index = (occ[rows, 1::2] * (1 << (n - 1 - np.arange(n)))[None, :]).sum(axis=1)
    return hops, doublons, rows[np.argsort(spin_index)]


def cluster_series(h_up, h_dn, u, order):
    """[H2, ..., H_order] of one cluster (the module docstring's series) as (2^n, 2^n) matrices in its spin basis;
    h_up, h_dn (n, n) the hoppings inside the cluster (zero diagonal), u a scalar or (n,)."""
    n = len(h_up)
    hops, doublons, P = cluster_space(n)
    T = np.zeros(next(iter(hops.values())).shape, dtype=complex)
    for (i, j, s), M in hops.items():
        amplitude = (h_up if s == 0 else h_dn)[i, j]
        if amplitude != 0:
            T += amplitude * M
    energy = doublons @ np.broadcast_to(np.asarray(u, dtype=float), (n,))
    r = np.zeros(len(energy))
    r[energy > 0] = -1.0 / energy[energy > 0]
    TP = T[:, P]
    X1 = r[:, None] * TP  # R T P
    H2 = T[P, :] @ X1
    out = [H2]
    if order >= 3:
        X2 = r[:, None] * (T @ X1)  # R T R T P
        out.append(T[P, :] @ X2)
    if order >= 4:
        X3 = r[:, None] * (T @ X2)
        A = T[P, :] @ ((r ** 2)[:, None] * TP)  # P T R^2 T P
        out.append(T[P, :] @ X3 - 0.5 * (A @ H2 + H2 @ A))
    return out


@lru_cache(maxsize=None)
def _operator_basis(n):
    keys = list(itertools.product(range(4), repeat=n))
    rows = np.array([reduce(np.kron, [_SPIN_BASIS[k] for k in key]).ravel() for key in keys])
    norms = np.array([np.prod([_SPIN_NORM2[k] for k in key]) for key in keys])
    return keys, rows, norms


def spin_expansion(H, sites, tol=1.0e-13):
    """{((site, k), ...): coefficient} of a (2^n, 2^n) spin operator in products of 1, S^z, S^+, S^- (k = 0 .. 3; the
    identities left out of the key, () for the constant), sites the cluster's sites in its basis order."""
    keys, rows, norms = _operator_basis(len(sites))
    coefficients = (rows.conj() @ np.asarray(H).ravel()) / norms
    return {tuple((sites[a], k) for a, k in enumerate(key) if k): c
            for key, c in zip(keys, coefficients) if abs(c) > tol}


# ---------------------------------------------------------------------------------------------
# The lattice
# ---------------------------------------------------------------------------------------------


def connected_clusters(adjacency, max_size):
    """Every connected induced subgraph of 2 .. max_size sites of a graph (adjacency (L, L) bool), as sorted tuples."""
    L = len(adjacency)
    neighbours = [set(np.flatnonzero(adjacency[i]).tolist()) - {i} for i in range(L)]
    current, out = {frozenset([i]) for i in range(L)}, []
    for _ in range(2, max_size + 1):
        grown = set()
        for c in current:
            for i in c:
                for j in neighbours[i] - c:
                    grown.add(c | {j})
        out += sorted(tuple(sorted(c)) for c in grown)
        current = grown
    return out


def _hoppings(h1):
    h1 = np.asarray(h1)
    h_up, h_dn = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    if max(np.abs(np.diag(h_up)).max(), np.abs(np.diag(h_dn)).max()) > 1e-12:
        raise ValueError("strong_coupling: h1 has on-site terms; the series here is for hoppings only")
    return h_up, h_dn


def effective_spin_terms(h1, u, order, tol=1.0e-12):
    """The effective spin Hamiltonian to `order` (2, 3 or 4) on the lattice of h1 ((L, L) or per spin (2, L, L)) at
    on-site U (scalar or (L,)): {((site, k), ...): coefficient} summed over the connected clusters' weights, the
    constant under the key (). Returns (terms, stats) with stats the numbers of clusters per size."""
    if order not in (2, 3, 4):
        raise ValueError(f"order must be 2, 3 or 4, not {order}")
    h_up, h_dn = _hoppings(h1)
    L = len(h_up)
    u_sites = np.broadcast_to(np.asarray(u, dtype=float), (L,))
    adjacency = (np.abs(h_up) > tol) | (np.abs(h_dn) > tol)
    clusters = connected_clusters(adjacency, order)
    weights, total = {}, {}
    for C in clusters:  # by size: every sub-cluster's weight is known when its cluster comes
        idx = np.array(C)
        H = sum(cluster_series(h_up[np.ix_(idx, idx)], h_dn[np.ix_(idx, idx)], u_sites[idx], order))
        W = spin_expansion(H, C)
        for size in range(2, len(C)):
            for sub in itertools.combinations(C, size):
                for key, c in weights.get(sub, {}).items():
                    W[key] = W.get(key, 0.0) - c
        W = {key: c for key, c in W.items() if abs(c) > tol}
        weights[C] = W
        for key, c in W.items():
            total[key] = total.get(key, 0.0) + c
    total = {key: c for key, c in total.items() if abs(c) > tol}
    stats = {size: sum(len(C) == size for C in clusters) for size in range(2, order + 1)}
    return total, stats


def spin_expressions(terms, tol=1.0e-12):
    """effective_spin_terms' dict as block2 SZ expressions: (constant, {expr: (flat site indices, coefficients)}),
    every S^z expanded into (cd - CD) / 2, S^+ = cD, S^- = Cd, the sites in increasing order (each factor an even
    on-site pair: no fermionic sign between sites)."""
    constant = complex(terms.get((), 0.0))
    out = {}
    for key, c in terms.items():
        if not key or abs(c) <= tol:
            continue
        for combo in itertools.product(*[SPIN_STRINGS[k] for _, k in key]):
            expr = "".join(s for s, _ in combo)
            sites, coefficient = out.setdefault(expr, ([], []))
            for site, _ in key:
                sites += [site, site]
            coefficient.append(c * np.prod([f for _, f in combo]))
    return constant, out


def term_summary(terms, h1):
    """A few numbers of the effective model for the printout: the mean nearest-neighbour S^z S^z coupling (J), the
    largest further-neighbour two-spin coupling, the largest three-spin S^z S^+ S^- coefficient (i K / 2 for a
    chirality K S_i . (S_j x S_k)), the largest four-spin coefficient and the term counts by support size."""
    h_up, _ = _hoppings(h1)
    nn, far, three, four = [], [0.0], [0.0], [0.0]
    counts = {}
    for key, c in terms.items():
        counts[len(key)] = counts.get(len(key), 0) + 1
        if len(key) == 2 and key[0][1] == 1 and key[1][1] == 1:
            (i, _), (j, _) = key
            (nn if abs(h_up[i, j]) > 0 else far).append(c.real)
        elif len(key) == 3 and sorted(k for _, k in key) == [1, 2, 3]:
            three.append(abs(c))
        elif len(key) == 4:
            four.append(abs(c))
    return dict(J_nn=float(np.mean(nn)) if nn else 0.0, J_far_max=float(np.max(np.abs(far))),
                chiral_max=2 * float(np.max(three)), four_spin_max=float(np.max(four)),
                counts={int(k): int(v) for k, v in sorted(counts.items())})


def sw_generator_terms(h1, u):
    """S = (1 / U) sum_{i != j, s} h_s[i, j] (n_j,-s - n_i,-s) c+_is c_js as block2 SZ expressions {expr: (flat
    sites, coefficients)}: up, c+_i,up c_j,up n_j,dn = "cdCD" (i, j, j, j) and n_i,dn c+_i,up c_j,up = "CDcd" (i, i, i,
    j); down, c+_i,dn c_j,dn n_j,up = "CDcd" (i, j, j, j) and n_i,up c+_i,dn c_j,dn = "cdCD" (i, i, i, j). U uniform."""
    if np.ndim(u) != 0:
        raise ValueError("the SW generator here needs a uniform U")
    h_up, h_dn = _hoppings(h1)
    out = {}

    def add(expr, sites, coefficients):
        s, c = out.setdefault(expr, ([], []))
        s += list(np.asarray(sites).ravel())
        c += list(coefficients)

    for h, (same_after, other_before) in ((h_up, ("cdCD", "CDcd")), (h_dn, ("CDcd", "cdCD"))):
        i, j = np.nonzero(h)
        keep = i != j
        i, j = i[keep], j[keep]
        amplitude = h[i, j] / float(u)
        add(same_after, np.column_stack([i, j, j, j]), amplitude)  # c+_is c_js n_j,-s
        add(other_before, np.column_stack([i, i, i, j]), -amplitude)  # n_i,-s c+_is c_js
    return out


def add_expressions(builder, expressions, scale=1.0):
    """Every (expr, (sites, coefficients)) into a block2 expression builder, the coefficients times scale."""
    for expr, (sites, coefficients) in expressions.items():
        if len(coefficients):
            builder.add_term(expr, np.asarray(sites, dtype=int), scale * np.asarray(coefficients, dtype=complex))
