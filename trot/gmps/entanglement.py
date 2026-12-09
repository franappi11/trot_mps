"""Entanglement spectra and entropies of MPS-CPMC runs and of MPS trials, NumPy only (importable without JAX: block2's
venv and the analysis scripts use it).

The CPMC state |Psi> = sum_k w_k |W_k> / <T|W_k> is a stochastic sum of determinants; its reduced density matrix is
not a walker average. What the walkers give is the mixed estimator of the reduced density matrix of the left block A
(sites 0 .. c-1, a prefix of the Jordan-Wigner order, so the fermionic and the MPS reduced density matrices agree):

    rho_mix = Tr_B |Psi><T| / <T|Psi> = sum_k w_k Tr_B |W_k><T| / <T|W_k> / sum_k w_k.

Write the trial across bond c as |T> = sum_t |TL_t> |TR_t> (t the trial's bond index; no canonical form needed) and a
walker as |W> = sum_a |L_a> |R_a>. Tr_B |W><T| = sum_{a,t} |L_a><TL_t| <TR_t|R_a> has rank <= chi_T, and in the span of
the trial's left states it is the chi_T x chi_T matrix

    E[t', t] = sum_a <TL_t'|L_a> <TR_t|R_a>,   Tr E = <T|W>,

the product of the left and right environments of the overlap at bond c (trot.gmps.engine.cut_environments). E is
block diagonal in the bond label ((N_up, N_dn) left of the cut), so every level of the spectrum carries N_L and 2 S^z_L
as in arXiv:2510.19907 Fig. 4. The run averages M = E / <T|W> per walker with the CPMC weights, block by block (the
"entanglement" observable of trot.meas.mps, saved by run_mps_cpmc.py).

In an orthonormal basis of the trial's left space, with the left Gram matrix G_L[t', t] = <TL_t'|TL_t> = U g U^H and
W = U g^(1/2):
- trial:        rho_T = W^H G_R^T W / <T|T>  (G_R[t, s] = <TR_t|TR_s>), its eigenvalues the squared Schmidt values;
- mixed:        A = W^-1 M W has the eigenvalues of rho_mix exactly (rho_mix's range lies outside the trial's span, its
                co-range does not); the levels below are those of its Hermitian part (A + A^H)/2, the mixed estimator
                of a Hermitian matrix (as the real part of a complex run's local energy);
- extrapolated: A + A^H - rho_T = 2 mixed - trial, correct to first order in |Psi> - |T> within the trial's span.
  The first-order terms between the span and its complement move the levels only at second order.
Levels are eps = -ln lambda (lambda the eigenvalues; the paper's -ln lambda^2 with lambda its Schmidt values), the
entropies S_vN = -sum lambda ln lambda and S_2 = -ln sum lambda^2 of the eigenvalues normalised to trace 1 (negative
eigenvalues of the extrapolated matrix, statistical noise, are dropped and their weight reported).

The walkers' MPS are truncated (walker channel bond chi_w): a trial sector no walker label reaches at the cut has no
mixed estimate. Its trial block stands in for the mixed one there (so it adds nothing to the extrapolation), and the
trial weight of such sectors is reported (`uncovered`).
"""

from __future__ import annotations

import numpy as np

PHYSICAL_CHARGE = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])  # (n_up, n_dn) of |0>, |up>, |dn>, |up dn>
KINDS = ("trial", "mixed", "extrapolated")


def labels_of(q) -> np.ndarray:
    """Bond labels as an int (D, width) array: (N_up, N_dn) pairs (width 2) or particle numbers (width 1)."""
    q = np.asarray(q, dtype=int)
    return q.reshape(len(q), -1)


def physical_charge(width: int) -> np.ndarray:
    if width == 2:
        return PHYSICAL_CHARGE
    if width == 1:
        return PHYSICAL_CHARGE.sum(axis=1, keepdims=True)
    raise ValueError(f"bond labels must be (N_up, N_dn) pairs or particle numbers, got width {width}")


def sector_index(labels) -> dict:
    """{label tuple: its bond indices, increasing} (the order trot.gmps.engine's layouts use)."""
    out = {}
    for i, q in enumerate(map(tuple, labels_of(labels).tolist())):
        out.setdefault(q, []).append(i)
    return {q: np.asarray(v, int) for q, v in out.items()}


def default_cuts(Lx, Ly) -> tuple:
    """The cuts of arXiv:2510.19907 as numbers of sites left of the cut (the ring order x * Ly + y): after Lx/4 and
    Lx/4 + 1 rings (Fig. 4, entanglement spectra) and after Lx/2 and Lx/2 + 1 rings (Figs. 5-6, entropies)."""
    rings = sorted({Lx // 4, Lx // 4 + 1, Lx // 2, Lx // 2 + 1})
    return tuple(r * Ly for r in rings if 0 < r < Lx)


# ---------------------------------------------------------------------------------------------
# The trial's side: Gram matrices at the cuts
# ---------------------------------------------------------------------------------------------


def cut_grams(tensors, charges, cuts):
    """The trial's Gram matrices at every cut bond c (0 < c < L), per label of bond c:

        G_L[t', t] = <TL_t'|TL_t>,  G_R[t, s] = <TR_t|TR_s>  for |T> = sum_t |TL_t> |TR_t>,

    from charge-blocked sweeps (one left sweep to the last cut, one right sweep to the first; each block product is
    one sector's, so chi_T = 1000 on 120 sites takes seconds). Returns ({c: {label: (indices, G_L, G_R)}}, <T|T>);
    indices are the label's bond indices (sector_index order), the blocks complex."""
    A = [np.asarray(t) for t in tensors]
    Q = [labels_of(q) for q in charges]
    L = len(A)
    cuts = sorted({int(c) for c in cuts})
    if not cuts or cuts[0] <= 0 or cuts[-1] >= L:
        raise ValueError(f"cuts must lie in 1 .. {L - 1}, got {cuts}")
    phys = physical_charge(Q[0].shape[1])
    groups = [sector_index(q) for q in Q]

    def block(i, rows, p, cols):
        return A[i][np.ix_(rows, [p], cols)][:, 0, :]

    lefts, G = {}, {tuple(Q[0][0]): np.ones((1, 1), complex)}
    for bond in range(cuts[-1] + 1):
        if bond in cuts:
            lefts[bond] = G
        if bond == cuts[-1]:
            break
        new = {}
        for a, Ga in G.items():
            for p in range(4):
                b = tuple(int(x) for x in np.add(a, phys[p]))
                cols = groups[bond + 1].get(b)
                if cols is None:
                    continue
                X = block(bond, groups[bond][a], p, cols)
                term = X.conj().T @ Ga @ X
                new[b] = new[b] + term if b in new else term
        G = new
    rights, G = {}, {tuple(Q[L][0]): np.ones((1, 1), complex)}
    for bond in range(L, cuts[0] - 1, -1):
        if bond in cuts:
            rights[bond] = G
        if bond == cuts[0]:
            break
        new = {}
        for b, Gb in G.items():
            for p in range(4):
                a = tuple(int(x) for x in np.subtract(b, phys[p]))
                rows = groups[bond - 1].get(a)
                if rows is None:
                    continue
                X = block(bond - 1, rows, p, groups[bond][b])
                term = X.conj() @ Gb @ X.T
                new[a] = new[a] + term if a in new else term
        G = new
    out = {}
    for c in cuts:
        sectors = {}
        for label, idx in groups[c].items():
            zero = np.zeros((len(idx), len(idx)), complex)
            sectors[label] = (idx, lefts[c].get(label, zero), rights[c].get(label, zero))
        out[c] = sectors
    first = out[cuts[0]]
    norm = float(np.real(sum(np.sum(GL * GR) for _, GL, GR in first.values())))  # Tr G_L G_R^T
    return out, norm


# ---------------------------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------------------------


def _hermitian(X):
    return 0.5 * (X + X.conj().T)


def _left_basis(GL, cutoff):
    """W = U g^(1/2) and its left inverse g^(-1/2) U^H over the eigenvalues g > cutoff of G_L."""
    g, U = np.linalg.eigh(_hermitian(GL))
    keep = g > cutoff
    root = np.sqrt(g[keep])
    return U[:, keep] * root, (U[:, keep] / root).conj().T


def cut_spectra(sectors, norm, mixed=None, relative_cutoff=1.0e-13):
    """The levels at one cut. sectors: cut_grams' {label: (indices, G_L, G_R)}; mixed: optional {label: M}, the
    walkers' mean of E / <T|W> per trial label (unpack_cut).

    Returns {kind: (labels (n, width), eigenvalues (n,))} for "trial" and, with mixed, "mixed" (the Hermitian part) and
    "extrapolated" (2 mixed - trial), and "uncovered", the trial weight of the sectors no walker label reaches (their
    trial blocks stand in for the mixed ones). Directions of G_L below relative_cutoff x its largest eigenvalue at the
    cut (states of zero norm) are dropped."""
    largest = max((np.linalg.eigvalsh(_hermitian(GL)).max(initial=0.0) for _, GL, _ in sectors.values()), default=0.0)
    cutoff = relative_cutoff * max(largest, 1e-300)
    found = {kind: ([], []) for kind in KINDS}
    uncovered = 0.0
    for label, (_, GL, GR) in sorted(sectors.items()):
        W, W_inv = _left_basis(GL, cutoff)
        if W.shape[1] == 0:
            continue
        trial = _hermitian(W.conj().T @ GR.T @ W) / norm
        values = {"trial": np.linalg.eigvalsh(trial)}
        if mixed is not None:
            M = mixed.get(label)
            if M is None:
                uncovered += float(np.real(np.trace(trial)))
                values["mixed"] = values["extrapolated"] = values["trial"]
            else:
                A = W_inv @ M @ W
                values["mixed"] = np.linalg.eigvalsh(_hermitian(A))
                values["extrapolated"] = np.linalg.eigvalsh(A + A.conj().T - trial)
        for kind, v in values.items():
            found[kind][0].extend([label] * len(v))
            found[kind][1].extend(v.tolist())
    out = {kind: (labels_of(np.asarray(labels).reshape(len(labels), -1)), np.asarray(v))
           for kind, (labels, v) in found.items() if labels}
    if mixed is not None:
        out["uncovered"] = uncovered
    return out


def entropies(values, floor=1.0e-300):
    """(S_vN, S_2, negative weight, trace) of a spectrum: the positive eigenvalues normalised to trace 1."""
    values = np.asarray(values, dtype=float)
    trace = float(values.sum())
    negative = float(-values[values < 0].sum())
    p = values[values > floor]
    p = p / p.sum()
    return float(-(p * np.log(p)).sum()), float(-np.log(np.sum(p**2))), negative, trace


def levels(labels, values, n_left, n_total=None, n_sites=None, floor=1.0e-14):
    """The spectrum as arXiv:2510.19907 plots it, lowest first: eps = -ln lambda (lambda normalised to trace 1, those
    above floor), N_L, Delta N = N_L - n_left x (electrons per site) and 2 S^z_L (0 for particle-number labels)."""
    labels, values = labels_of(labels), np.asarray(values, dtype=float)
    keep = values > floor * max(values.max(initial=0.0), 1e-300)
    p = values[keep] / values[values > 0].sum()
    labels = labels[keep]
    N = labels.sum(axis=1)
    twos = labels[:, 0] - labels[:, 1] if labels.shape[1] == 2 else np.zeros(len(N), int)
    filling = 1.0 if n_total is None or n_sites is None else n_total / n_sites
    dn = N - n_left * filling
    dn = np.rint(dn).astype(int) if np.allclose(dn, np.rint(dn)) else dn
    order = np.argsort(-p, kind="stable")
    return dict(eps=-np.log(p[order]), N=N[order], dN=dn[order], twoS=twos[order])


# ---------------------------------------------------------------------------------------------
# The walkers' side: the compact vectors of the "entanglement" observable
# ---------------------------------------------------------------------------------------------


def unpack_cut(vector, labels, sizes) -> dict:
    """The mixed blocks of one cut from the observable's compact complex vector: block s (size n_s x n_s, row major)
    belongs to the trial label labels[s]; blocks of the same trial label (particle-number labels) are summed."""
    labels, sizes = labels_of(labels), np.asarray(sizes, int)
    out, start = {}, 0
    for label, n in zip(map(tuple, labels.tolist()), sizes):
        M = np.asarray(vector[start:start + n * n]).reshape(n, n)
        start += n * n
        out[label] = out[label] + M if label in out else M.copy()
    if start != len(vector):
        raise ValueError(f"the vector has {len(vector)} entries, the layout {start}")
    return out


def split_cuts(vector, layouts) -> list:
    """The observable's complex vector (all cuts) split into unpack_cut's dicts, one per cut."""
    out, start = [], 0
    for labels, sizes in layouts:
        size = int(np.sum(np.asarray(sizes, int) ** 2))
        out.append(unpack_cut(vector[start:start + size], labels, sizes))
        start += size
    if start != len(vector):
        raise ValueError(f"the vector has {len(vector)} entries, the layouts {start}")
    return out


def mixed_cut_matrix_dense(walker, trial, cut) -> np.ndarray:
    """Reference: E / <T|W> at bond `cut` as a full (D_T, D_T) matrix, from dense d=4 tensors of the walker and of
    the trial (the ket: conjugated here). E[t', t] = sum_a <TL_t'|L_a> <TR_t|R_a>."""
    left = np.ones((1, 1), complex)
    for A, T in zip(walker[:cut], trial[:cut]):
        left = np.einsum("wt,wpa,tpb->ab", left, np.asarray(A), np.conj(np.asarray(T)), optimize=True)
    right = np.ones((1, 1), complex)
    for A, T in zip(walker[cut:][::-1], trial[cut:][::-1]):
        right = np.einsum("apw,bpt,wt->ab", np.asarray(A), np.conj(np.asarray(T)), right, optimize=True)
    E = left.T @ right  # [t', t] = sum_a left[a, t'] right[a, t]
    return E / np.trace(E)


# ---------------------------------------------------------------------------------------------
# Storage (run_mps_cpmc.py's observables file) and the analysis of a run
# ---------------------------------------------------------------------------------------------


def pack(cuts, layouts, grams, norm) -> dict:
    """npz arrays of the entanglement observable's layout and of the trial's Gram matrices: ent_cuts, ent_norm, and
    per cut k: ent{k}_labels / ent{k}_sizes (the walkers' blocks), ent{k}_glabels / ent{k}_gsizes / ent{k}_gleft /
    ent{k}_gright (the trial's Gram blocks, flat, row major)."""
    out = dict(ent_cuts=np.asarray(cuts, int), ent_norm=float(norm))
    for k, (c, (labels, sizes)) in enumerate(zip(cuts, layouts)):
        out[f"ent{k}_labels"], out[f"ent{k}_sizes"] = labels_of(labels), np.asarray(sizes, int)
        items = sorted(grams[c].items())
        out[f"ent{k}_glabels"] = labels_of(np.asarray([label for label, _ in items]).reshape(len(items), -1))
        out[f"ent{k}_gsizes"] = np.asarray([len(idx) for _, (idx, _, _) in items], int)
        out[f"ent{k}_gleft"] = np.concatenate([GL.ravel() for _, (_, GL, _) in items])
        out[f"ent{k}_gright"] = np.concatenate([GR.ravel() for _, (_, _, GR) in items])
    return out


def unpack(arrays):
    """pack's inverse: (cuts, layouts [(labels, sizes)], {cut: {label: (None, G_L, G_R)}}, norm) from a dict-like."""
    cuts = [int(c) for c in np.asarray(arrays["ent_cuts"])]
    layouts, grams = [], {}
    for k, c in enumerate(cuts):
        layouts.append((labels_of(arrays[f"ent{k}_labels"]), np.asarray(arrays[f"ent{k}_sizes"], int)))
        sectors, start = {}, 0
        left, right = np.asarray(arrays[f"ent{k}_gleft"]), np.asarray(arrays[f"ent{k}_gright"])
        for label, n in zip(map(tuple, labels_of(arrays[f"ent{k}_glabels"]).tolist()),
                            np.asarray(arrays[f"ent{k}_gsizes"], int)):
            sectors[label] = (None, left[start:start + n * n].reshape(n, n), right[start:start + n * n].reshape(n, n))
            start += n * n
        grams[c] = sectors
    return cuts, layouts, grams, float(arrays["ent_norm"])


def _weighted_mean(blocks, weights):
    weights = np.asarray(weights, dtype=float)
    return np.tensordot(weights, blocks, axes=1) / weights.sum()


def analyse(blocks, weights, cuts, layouts, grams, norm, bin_size=10):
    """A run's entanglement per cut, from the observable's block means blocks (n_blocks, 2, K) [Re, Im] and the block
    weights. Per cut: the spectra (cut_spectra) of the weighted mean over all blocks and of the last block alone (the
    final population), and per kind (S_vN, S_2) of the mean with jackknife errors over bins of bin_size blocks (nan
    with fewer than two bins). Returns {cut: dict(spectra, final, entropy {kind: (S_vN, S_2)}, error {kind: (dS_vN,
    dS_2)}, final_entropy, uncovered, negative {kind: weight})}."""
    blocks = np.asarray(blocks)
    vectors = blocks[:, 0] + 1j * blocks[:, 1]
    weights = np.asarray(weights, dtype=float)

    def per_cut(vector):
        return split_cuts(vector, layouts)

    mean = per_cut(_weighted_mean(vectors, weights))
    final = per_cut(vectors[-1])
    n_bins = len(weights) // bin_size
    jack = []
    if n_bins >= 2:
        v, w = vectors[:n_bins * bin_size], weights[:n_bins * bin_size]
        for j in range(n_bins):
            keep = np.ones(len(w), bool)
            keep[j * bin_size:(j + 1) * bin_size] = False
            jack.append(per_cut(_weighted_mean(v[keep], w[keep])))
    out = {}
    for k, c in enumerate(cuts):
        spectra = cut_spectra(grams[c], norm, mean[k])
        last = cut_spectra(grams[c], norm, final[k])
        entropy = {kind: entropies(spectra[kind][1])[:2] for kind in KINDS}
        error = {kind: (np.nan, np.nan) for kind in KINDS}
        if jack:
            samples = []
            for J in jack:
                spectra_j = cut_spectra(grams[c], norm, J[k])
                samples.append([entropies(spectra_j[kind][1])[:2] for kind in KINDS])
            samples = np.array(samples)  # (n_bins, kinds, 2)
            spread = np.sqrt((n_bins - 1) / n_bins * np.sum((samples - samples.mean(axis=0)) ** 2, axis=0))
            error = {kind: tuple(float(x) for x in spread[i]) for i, kind in enumerate(KINDS)}
        out[c] = dict(spectra=spectra, final=last, entropy=entropy, error=error,
                      final_entropy={kind: entropies(last[kind][1])[:2] for kind in KINDS},
                      uncovered=spectra["uncovered"],
                      negative={kind: entropies(spectra[kind][1])[2] for kind in KINDS})
    return out


def es_arrays(spectra_by_cut, kind, *, Ly, n_total, n_sites, U, energy, symm):
    """The arrays of cylinder_pumping.py's es_*.npz (plot_entanglement_spectrum.py) for one kind of spectrum:
    cuts in rings when every cut is a whole number of rings (else in sites), eps_/N_/dN_/twoS_/K_/entropy_<cut>."""
    cuts = sorted(spectra_by_cut)
    rings = all(c % Ly == 0 for c in cuts)
    out = dict(U=U, Lx=n_sites // Ly, Ly=Ly, symm=symm, energy=energy,
               cuts=np.array([c // Ly if rings else c for c in cuts]))
    for c in cuts:
        labels, values = spectra_by_cut[c][kind]
        ell = c // Ly if rings else c
        lv = levels(labels, values, c, n_total, n_sites)
        for key, value in lv.items():
            out[f"{key}_{ell}"] = value
        out[f"K_{ell}"] = np.full(len(lv["eps"]), -1)
        out[f"entropy_{ell}"] = entropies(values)[0]
    return out
