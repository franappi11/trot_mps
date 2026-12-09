"""The ring translation symmetry of a cylinder trial: how much an MPS trial breaks it, and the trial projected onto one
momentum sector K_y and compressed back to its bond.

On the YC cylinder (site x Ly + y, y periodic) the Hofstadter-Hubbard Hamiltonian commutes with the translation T_y,
y -> y + 1 on every ring (the gauge depends on the ring only, flux_lattices.triangular_flux_cylinder), so the ground
state has a momentum K_y = 2 pi k / Ly. A real-space DMRG trial at finite bond need not: its weights in the sectors,
w_k = <T|P_k|T> / <T|T> with P_k = (1/Ly) sum_m exp(-2 pi i k m / Ly) T_y^m, measure that. The projected trial
P_k|T> is the sum of Ly translated copies (bond Ly x chi), compressed back to chi (trot.trial.mps.compress_mps_qn):
a trial with the exact symmetry, approximately, at the same bond (the IQH/CSL study: symmetry without a larger bond).

T_y on an MPS: on every ring the cyclic shift of its Ly sites as Ly - 1 adjacent fermionic swaps, each a two-site
update split by a sector-wise SVD (swap_sites), exact up to --tol. Fermion modes are ordered site by site, up before
down (trot's convention), so exchanging two sites' contents gives the sign (-1)^(N_i N_j) of their electron numbers.

--momentum-es (momentum_spectra): the momentum-resolved entanglement spectrum at ring cuts. T_L, the translation of the
rings left of the cut only, commutes with the reduced density matrix rho_L when the state has a momentum, and its
projectors P_K = (1/Ly) sum_m exp(-2 pi i K m / Ly) T_L^m then label every Schmidt level with a K_y (the CSL's chiral
counting 1, 1, 2, 3, 5, ... of arXiv:2510.19907 Fig. 4; the --ky DMRG states of cylinder_pumping.py carry these
labels from their basis). For any state, the levels written are the eigenvalues of P_K rho_L P_K (rho_L dephased in
K: exact, they sum to 1), and the coherence Tr rho_L^2 - sum_K Tr (P_K rho_L P_K)^2 >= 0 measures how much rho_L
breaks the symmetry (0 iff [rho_L, T_L] = 0). From the MPS: |psi> = sum_a |l_a> |r_a> across the cut, the left
environments E_m[a, b] = <l_a|T_L^m|l_b> (ring_transfer: the ket's physical indices rotated by m sites within each
ring, the bra's first m kept open until the ket's last m sites close them; exact, no SVD) and the right Gram matrix
G_R; in an orthonormal basis of the left states rho_L and P_K are small matrices (entanglement.cut_grams' blocks).
The pass continues to the last ring for the trial's own K_y weights <T|P_K|T> and the translation overlaps
<T|T_y^m|T> (the direct symmetry test), without translated copies of the MPS.

    python trial_symmetry.py --trial trials/yc3x40_U15_su2D100.npz [--project auto|K] [--chi CHI] [--out FILE]
    python trial_symmetry.py --trial trials/yc3x40_U15_chi2048.npz --no-sectors   # one_body diagnostics only
    python trial_symmetry.py --trial trials/yc5x40_U15_su2D200.npz --momentum-es results/es_k_yc5x40_U15_su2D200.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent))  # parton_trial, next to this script

from parton_trial import hubbard_energy, overlap, site_densities  # noqa: E402
from ring_translation import translation_overlap_text  # noqa: E402,F401  (re-exported: the trials' printout)

from trot.gmps import entanglement as ent  # noqa: E402
from trot.gmps.trial_files import read_trial_file, save_trial_file  # noqa: E402
from trot.trial.mps import compress_mps_qn, one_rdm, rdm1_from_gamma  # noqa: E402

CHARGE = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])  # (n_up, n_dn) of the local states p = n_up + 2 n_dn
ODD = np.array([False, True, True, False])  # an odd number of electrons on the site


def swap_sites(tensors, charges, i, tol=1.0e-13):
    """Exchange the contents of sites i and i + 1 (the fermionic swap, in place on the lists): the two-site tensor
    with its local indices exchanged and (-1)^(N_i N_j), split again by an SVD per middle (N_up, N_dn) sector,
    keeping the singular values above tol times the largest; the right factor carries the norm."""
    A, B = np.asarray(tensors[i]), np.asarray(tensors[i + 1])
    q_left, q_right = np.asarray(charges[i]), np.asarray(charges[i + 2])
    theta = np.swapaxes(np.einsum("apm,mqb->apqb", A, B), 1, 2)  # theta'(a, q1, q2, b) = theta(a, q2, q1, b)
    theta = theta * np.where(ODD[:, None] & ODD[None, :], -1.0, 1.0)[None, :, :, None]
    Dl, Dr = theta.shape[0], theta.shape[3]
    matrix = theta.reshape(Dl * 4, 4 * Dr)
    row_label = (q_left[:, None, :] + CHARGE[None, :, :]).reshape(Dl * 4, 2)  # (a, q1): a's label plus q1's charge
    col_label = (q_right[None, :, :] - CHARGE[:, None, :]).reshape(4 * Dr, 2)  # (q2, b): b's label minus q2's
    pieces = []
    for m in sorted(set(map(tuple, row_label)) & set(map(tuple, col_label))):
        rows = np.flatnonzero((row_label == m).all(axis=1))
        cols = np.flatnonzero((col_label == m).all(axis=1))
        block = matrix[np.ix_(rows, cols)]
        if np.any(block):
            U, s, Vh = np.linalg.svd(block, full_matrices=False)
            pieces.append((m, rows, cols, U, s, Vh))
    largest = max((p[4][0] for p in pieces), default=0.0)
    kept = [(m, rows, cols, U[:, :k], s[:k], Vh[:k]) for m, rows, cols, U, s, Vh in pieces
            for k in [int(np.sum(s > tol * largest))] if k]
    Dm = sum(len(s) for *_, s, _ in kept)
    left = np.zeros((Dl * 4, Dm), dtype=matrix.dtype)
    right = np.zeros((Dm, 4 * Dr), dtype=matrix.dtype)
    labels, col = [], 0
    for m, rows, cols, U, s, Vh in kept:
        k = len(s)
        left[rows, col:col + k] = U
        right[col:col + k, cols] = s[:, None] * Vh
        labels += [m] * k
        col += k
    tensors[i] = left.reshape(Dl, 4, Dm)
    tensors[i + 1] = right.reshape(Dm, 4, Dr)
    charges[i + 1] = np.asarray(labels, dtype=np.int64).reshape(-1, 2)


def ring_shift(tensors, charges, Lx, Ly, tol=1.0e-13):
    """T_y|T> (new lists): on every ring the content of site y moves to y + 1 (mod Ly), as the swaps (Ly-2, Ly-1),
    ..., (0, 1) of each ring, which carry the last site's content to the ring's first site."""
    tensors, charges = [np.asarray(A) for A in tensors], [np.asarray(q).reshape(-1, 2) for q in charges]
    for x in range(Lx):
        shift_ring(tensors, charges, x * Ly, Ly, tol)
    return tensors, tuple(charges)


def shift_ring(tensors, charges, first, Ly, tol=1.0e-13):
    """T_y on the one ring whose sites are first .. first + Ly - 1 (in place on the lists): the swaps (Ly-2, Ly-1),
    ..., (0, 1). The bonds left of the ring's first site and right of its last keep their index (swap_sites splits
    the two-site tensor with the outer indices unchanged), so a shifted ring contracts against the unshifted one."""
    for j in range(Ly - 2, -1, -1):
        swap_sites(tensors, charges, first + j, tol)


def ring_transfer(E, ring, m):
    """<l|T_y^m|l> carried through one ring, exactly and without SVDs: E (D_bra, D_ket) at the bond left of the ring
    becomes the matrix at the bond right of it; ring = the ring's Ly site tensors (D_l, 4, D_r) of the state (bra and
    ket are the same state); m >= 0 the shift (the content of site y moves to y + m).

    With s the configuration of the ring in the bra, the ket T^m|psi> has (T^m psi)(s) = sign psi(s_m, ..., s_{Ly-1},
    s_0, ..., s_{m-1}): the ket's site j carries the bra's site j + m, and its last m sites carry the bra's first m.
    The bra's first m physical indices are therefore kept open (a 4^m leg) until the ket's last m sites close them.
    The fermionic sign of moving the last m sites' contents to the front, past the other Ly - m sites, is
    (-1)^(parity of the open block x parity of each other site), applied as the other sites are contracted (the
    convention of swap_sites / ring_shift). Cost ~4^m x a plain transfer; momentum_spectra uses m <= Ly/2 and
    E_{Ly-m} = E_m^H."""
    Ly = len(ring)
    if m == 0:
        for A in ring:
            E = np.tensordot(A.conj(), np.tensordot(E, A, axes=(1, 0)), axes=((0, 1), (0, 1)))
        return E
    X = E[:, None, :]  # (bra, open, ket)
    parity = np.zeros(1, dtype=bool)  # parity of the open multi-index (first open index most significant)
    for j in range(m):  # the bra's first m sites: physical index left open
        X = np.tensordot(ring[j].conj(), X, axes=(0, 0))  # (p, x, open, ket)
        X = np.transpose(X, (1, 2, 0, 3))  # (x, open, p, ket)
        X = X.reshape(X.shape[0], -1, X.shape[3])  # open' = open * 4 + p
        parity = (parity[:, None] ^ ODD[None, :]).reshape(-1)
    sign = np.where(parity[:, None] & ODD[None, :], -1.0, 1.0)  # (open, p)
    for j in range(m, Ly):  # bra site j against ket site j - m (the same physical index)
        T = np.tensordot(X, ring[j - m], axes=(2, 0))  # (a, open, p, y)
        T = T * sign[None, :, :, None]
        X = np.tensordot(ring[j].conj(), T, axes=((0, 1), (0, 2)))  # (x, open, y)
    for i in range(m):  # the ket's last m sites take the open indices, the first open index first
        B = ring[Ly - m + i]
        X = X.reshape(X.shape[0], 4, -1, X.shape[2])  # (r, p, rest, y)
        X = np.tensordot(X, B, axes=((3, 1), (0, 1)))  # (r, rest, z)
    return X.reshape(X.shape[0], X.shape[2])


def _psd_root(X):
    """X^(1/2) of a Hermitian positive semidefinite matrix (negative rounding eigenvalues clipped)."""
    w, U = np.linalg.eigh(0.5 * (X + X.conj().T))
    return (U * np.sqrt(np.clip(w, 0.0, None))) @ U.conj().T


# translation_overlap_text (the printout of <T|T_y^m|T>) lives in ring_translation.py, NumPy only, so that
# hofstadter_cylinder_trial.py (block2's venv) prints the same line for states without a trial file


def momentum_spectra(tensors, charges, Lx, Ly, cut_rings, tol=1.0e-13, relative_cutoff=1.0e-13,
                     return_overlaps=False, direct_powers=False):
    """The momentum-resolved entanglement spectra at the ring cuts (see the module docstring), and the trial's own K_y
    weights. Returns ({ring: dict}, global_weights), per cut:
    - labels (n, 2) (N_up, N_dn of the left block), K (n,), values (n,): the eigenvalues of P_K rho_L P_K (sum 1);
    - true_labels, true_values: the spectrum of rho_L itself (entanglement.cut_spectra's);
    - weights {(N_up, N_dn, K): Tr P_K rho_L in that charge sector};
    - entropy (of rho_L), entropy_dephased (of the K-resolved levels, >= entropy), purity Tr rho_L^2, coherence
      Tr rho_L^2 - sum_K Tr (P_K rho_L P_K)^2 (0 iff rho_L commutes with T_L), resolution max |sum_K rho^(1/2) P_K
      rho^(1/2) - rho| in the left space (sum_K P_K = 1 up to the swaps' rounding, weighted by rho: directions of
      vanishing weight, where the orthonormalisation amplifies rounding, do not count).
    global_weights (Ly,): <T|P_K|T> / <T|T>. With return_overlaps, also the overlaps (Ly,) <T|T_y^m|T> / <T|T>
    (m = 0 .. Ly - 1; translation_overlap_text), the same left pass's last environments.
    The E_m are carried ring by ring by ring_transfer (exact, no SVD) for m <= Ly/2; the others are E_{Ly-m} = E_m^H
    (T_L^Ly = 1). direct_powers computes every m directly (tests: the adjoint relation and the open-index code at
    m > 1). tol is unused (the swap-based pass it controlled grew the bonds to ~4 D and was too slow on YC5)."""
    A = [np.asarray(t) for t in tensors]
    Q = [np.asarray(q).reshape(-1, 2) for q in charges]
    L = len(A)
    if L != Lx * Ly:
        raise ValueError(f"{L} sites, not Lx * Ly = {Lx * Ly}")
    rings = sorted({int(r) for r in cut_rings})
    if not rings or rings[0] < 1 or rings[-1] > Lx - 1:
        raise ValueError(f"cut rings must lie in 1 .. {Lx - 1}, got {rings}")
    grams, norm = ent.cut_grams(A, Q, [r * Ly for r in rings])
    computed = list(range(Ly)) if direct_powers else list(range(Ly // 2 + 1))
    E = {m: np.ones((1, 1), dtype=complex) for m in computed}  # E_m = <l|T_L^m|l> at the current bond

    def all_powers():
        return [E[m].copy() if m in E else E[Ly - m].conj().T for m in range(Ly)]

    at_cut = {}
    for x in range(Lx):
        ring = A[x * Ly:(x + 1) * Ly]
        for m in computed:
            E[m] = ring_transfer(E[m], ring, m)
        if x + 1 in rings:
            at_cut[x + 1] = all_powers()
    final = all_powers()
    c = np.array([complex(e[0, 0]) for e in final]) / complex(final[0][0, 0])  # <T|T_y^m|T>/<T|T>, all rings
    phases = np.exp(-2j * np.pi * np.outer(np.arange(Ly), np.arange(Ly)) / Ly)  # [K, m]
    global_weights = np.real(phases @ c) / Ly
    out = {}
    for ring in rings:
        sectors = grams[ring * Ly]
        largest = max((np.linalg.eigvalsh(0.5 * (GL + GL.conj().T)).max(initial=0.0) for _, GL, _ in sectors.values()),
                      default=0.0)
        cutoff = relative_cutoff * max(largest, 1e-300)
        labels, ks, values, true_labels, true_values, weights = [], [], [], [], [], {}
        purity = dephased_purity = resolution = 0.0
        for label, (idx, GL, GR) in sorted(sectors.items()):
            W, W_inv = ent._left_basis(GL, cutoff)
            if W.shape[1] == 0:
                continue
            rho = ent._hermitian(W.conj().T @ GR.T @ W) / norm
            lam = np.linalg.eigvalsh(rho)
            true_labels += [label] * len(lam)
            true_values += lam.tolist()
            purity += float(np.real(np.trace(rho @ rho)))
            root = _psd_root(rho)
            blocks = [at_cut[ring][m][np.ix_(idx, idx)] for m in range(Ly)]
            total = np.zeros_like(rho)
            for K in range(Ly):
                F = sum(phases[K, m] * blocks[m] for m in range(Ly)) / Ly  # <l|P_K|l>
                P = ent._hermitian(W_inv @ F @ W_inv.conj().T)
                block = ent._hermitian(root @ P @ root)
                total += block
                v = np.linalg.eigvalsh(block)
                labels += [label] * len(v)
                ks += [K] * len(v)
                values += v.tolist()
                weights[(*label, K)] = float(np.real(np.trace(block)))
                dephased_purity += float(np.real(np.trace(block @ block)))
            resolution = max(resolution, float(np.abs(total - rho).max()))
        values, true_values = np.asarray(values), np.asarray(true_values)
        out[ring] = dict(labels=ent.labels_of(np.asarray(labels).reshape(-1, 2)), K=np.asarray(ks, int), values=values,
                         true_labels=ent.labels_of(np.asarray(true_labels).reshape(-1, 2)), true_values=true_values,
                         weights=weights, entropy=ent.entropies(true_values)[0],
                         entropy_dephased=ent.entropies(values)[0], purity=purity, coherence=purity - dephased_purity,
                         resolution=resolution)
    return (out, global_weights, c) if return_overlaps else (out, global_weights)


def momentum_es_arrays(spectra, Ly, n_total, n_sites, U, energy, symm, global_weights=None, floor=1.0e-14,
                       overlaps=None):
    """momentum_spectra's levels as cylinder_pumping.py's es_*.npz arrays (cuts in rings; eps = -ln lambda, N, dN,
    twoS, K; entropy the true one of rho_L) plus entropy_dephased_/coherence_/purity_/resolution_<ring>,
    global_weights and translation_overlaps (complex, <T|T_y^m|T>/<T|T>): plot_entanglement_spectrum.py and
    es_symmetry.py read it like a --ky run's file."""
    rings = sorted(spectra)
    out = dict(U=U, Lx=n_sites // Ly, Ly=Ly, symm=symm, energy=energy, cuts=np.array(rings))
    if global_weights is not None:
        out["global_weights"] = np.asarray(global_weights)
    if overlaps is not None:
        out["translation_overlaps"] = np.asarray(overlaps, dtype=complex)
    filling = n_total / n_sites
    for ring in rings:
        s = spectra[ring]
        keep = s["values"] > floor * max(s["values"].max(initial=0.0), 1e-300)
        p = s["values"][keep] / s["values"][s["values"] > 0].sum()
        labels, K = s["labels"][keep], s["K"][keep]
        order = np.argsort(-p, kind="stable")
        N = labels.sum(axis=1)
        dn = N - ring * Ly * filling
        dn = np.rint(dn).astype(int) if np.allclose(dn, np.rint(dn)) else dn
        out.update({f"eps_{ring}": -np.log(p[order]), f"N_{ring}": N[order], f"dN_{ring}": dn[order],
                    f"twoS_{ring}": (labels[:, 0] - labels[:, 1])[order], f"K_{ring}": K[order],
                    f"entropy_{ring}": s["entropy"], f"entropy_dephased_{ring}": s["entropy_dephased"],
                    f"coherence_{ring}": s["coherence"], f"purity_{ring}": s["purity"],
                    f"resolution_{ring}": s["resolution"]})
    return out


def momentum_report(spectra, global_weights, Ly, levels=12):
    """The printout of --momentum-es: per cut the entropies, coherence and K weights of the largest sectors, and the
    lowest levels with their (Delta N, 2 S^z, K)."""
    print("trial K_y weights <T|P_K|T>/<T|T>: " + ", ".join(f"K={k}: {w:.8f}" for k, w in enumerate(global_weights))
          + f"; outside the largest {1.0 - global_weights.max():.3e}", flush=True)
    for ring, s in sorted(spectra.items()):
        print(f"cut after {ring} rings: S_vN {s['entropy']:.6f}, K-dephased {s['entropy_dephased']:.6f} (+"
              f"{s['entropy_dephased'] - s['entropy']:.2e}); coherence {s['coherence']:.3e} of purity "
              f"{s['purity']:.6f} (relative {s['coherence'] / max(s['purity'], 1e-300):.3e}); resolution "
              f"{s['resolution']:.1e}", flush=True)
        n_left = ring * Ly
        by_sector = {}
        for (n_up, n_dn, K), w in s["weights"].items():
            by_sector.setdefault((n_up + n_dn - n_left, n_up - n_dn), np.zeros(Ly))[K] += w
        top = sorted(by_sector.items(), key=lambda kv: -kv[1].sum())[:6]
        for (dn, twos), w in top:
            print(f"  sector dN {dn:+d}, 2Sz {twos:+d}: weight {w.sum():.6f}, per K " +
                  " ".join(f"{v:.6f}" for v in w), flush=True)
        order = np.argsort(-s["values"])[:levels]
        print("  lowest levels (eps = -ln lambda, dN, 2Sz, K): " + "; ".join(
            f"{-np.log(s['values'][i]):.4f} {s['labels'][i].sum() - n_left:+d} "
            f"{s['labels'][i][0] - s['labels'][i][1]:+d} {s['K'][i]}" for i in order if s["values"][i] > 0),
            flush=True)


def mps_sum(states, coefficients):
    """sum_k c_k |state_k> as one MPS (direct sum: the first site's tensors side by side, the last site's stacked, the
    others block diagonal) with the concatenated bond labels; states are (tensors, charges) of one (N_up, N_dn)."""
    n = len(states[0][0])
    dtype = np.result_type(*[A for tensors, _ in states for A in tensors], *coefficients, np.complex128)
    tensors, charges = [], [np.asarray(states[0][1][0])]
    for i in range(n):
        blocks = [np.asarray(t[i]) for t, _ in states]
        if i == 0:
            A = np.concatenate([c * B for c, B in zip(coefficients, blocks)], axis=2).astype(dtype)
        elif i == n - 1:
            A = np.concatenate(blocks, axis=0).astype(dtype)
        else:
            A = np.zeros((sum(B.shape[0] for B in blocks), 4, sum(B.shape[2] for B in blocks)), dtype=dtype)
            r = c = 0
            for B in blocks:
                A[r:r + B.shape[0], :, c:c + B.shape[2]] = B
                r, c = r + B.shape[0], c + B.shape[2]
        tensors.append(A)
        if i < n - 1:
            charges.append(np.concatenate([np.asarray(q[i + 1]).reshape(-1, 2) for _, q in states], axis=0))
    charges.append(np.asarray(states[0][1][n]))
    return tensors, tuple(charges)


def translations(tensors, charges, Lx, Ly, tol=1.0e-13):
    """[T_y^m |T> for m = 0 .. Ly - 1] as (tensors, charges) pairs."""
    out = [([np.asarray(A) for A in tensors], tuple(np.asarray(q).reshape(-1, 2) for q in charges))]
    for _ in range(Ly - 1):
        out.append(ring_shift(*out[-1], Lx, Ly, tol))
    return out


def sector_weights(tensors, copies):
    """w_k = <T|P_k|T> / <T|T> (k = 0 .. Ly - 1; they sum to 1) from the translated copies T_y^m |T>."""
    Ly = len(copies)
    norm = overlap(tensors, tensors).real
    c = np.array([overlap(tensors, t) for t, _ in copies]) / norm  # <T|T_y^m|T> / <T|T>
    return np.array([np.real(np.sum(np.exp(-2j * np.pi * k * np.arange(Ly) / Ly) * c)) / Ly for k in range(Ly)])


def project(copies, k, chi=None, tol=1.0e-13):
    """P_k|T> = (1/Ly) sum_m exp(-2 pi i k m / Ly) T_y^m |T>, compressed to bond chi (None: only rounding)."""
    Ly = len(copies)
    phases = [np.exp(-2j * np.pi * k * m / Ly) / Ly for m in range(Ly)]
    tensors, charges = mps_sum(copies, phases)
    tensors, charges = compress_mps_qn(tensors, charges, relative_tolerance=tol, max_bond=chi)
    return [np.asarray(A) for A in tensors], tuple(np.asarray(q) for q in charges)


def ring_variation(expectations, h1, Lx, Ly):
    """Max over rings of the spread (max - min) around the ring of the densities and of the ring-bond and a1-bond
    kinetic energies from the trial's one_body: 0 for a translation-invariant trial."""
    from hofstadter_observables import bond_energies, x_bonds

    G = np.asarray(expectations["one_body"])
    density = np.real(G[0].diagonal() + G[1].diagonal()).reshape(Lx, Ly)
    a1, _, ring = x_bonds(Lx, Ly)
    e_ring = bond_energies(G, h1, ring).reshape(Lx, Ly)
    e_a1 = bond_energies(G, h1, a1).reshape(Lx - 1, Ly)
    spread = lambda a: float(np.max(np.ptp(a, axis=1)))
    return dict(density=spread(density), ring_bonds=spread(e_ring), a1_bonds=spread(e_a1))


def signed_dimerization_text(one_body, h1, Lx, Ly):
    """The column dimerization with its sign: O_x of the a1 bond energies (hofstadter_observables.bond_dimerization,
    (-1)^x (E_x - E_x+1), the same sign on every x for one dimerization pattern) averaged over the middle half, and
    the bond energies of the a1 bonds between rings x and x + 1 at the middle (more negative = stronger). Which
    pattern a trial has decides the sign of hofstadter_cylinder_trial.py --dimer-field that counters it (the field
    scales the hops between rings x and x + 1 by 1 + delta (-1)^x)."""
    from hofstadter_observables import bond_dimerization, bond_energies, x_bonds

    a1, _, _ = x_bonds(Lx, Ly)
    E = bond_energies(np.asarray(one_body), h1, a1).reshape(Lx - 1, Ly).mean(axis=1)
    profile = bond_dimerization(bond_energies(np.asarray(one_body), h1, a1), Lx, Ly)
    middle = slice(Lx // 4, max(Lx // 4 + 1, Lx - 2 - Lx // 4))
    x0 = Lx // 2 - 1
    return (f"signed dimerization: mean O_x over the middle half {np.mean(profile[middle]):+.6f} (min "
            f"{profile[middle].min():+.6f}, max {profile[middle].max():+.6f}); a1 bond energy per bond, rings "
            + ", ".join(f"{x}-{x + 1}: {E[x]:+.6f}" for x in range(max(0, x0 - 2), min(x0 + 3, Lx - 1))))


def edge_report(one_body, Lx, Ly):
    """The left half's excess charge and S^z (hofstadter_observables.left_half_excess: Delta n = 1/2 in the IQH phase,
    0 in the CSL) and S^z of the first and last ring, from the trial's one_body diagonal: a free spin-1/2 at each end
    (the spinon sector of the CSL, <S^2> = 1 for up-down ends at S^z = 0) shows as S^z = +-1/2 on the left half."""
    from hofstadter_observables import left_half_excess, ring_profiles

    G = np.asarray(one_body)
    density = np.real(np.stack([G[0].diagonal(), G[1].diagonal()]))
    charge, sz = left_half_excess(density, Lx, Ly)
    _, sz_rings = ring_profiles(density, Lx, Ly)
    return (f"edges: left half excess charge {charge:+.4f}, S^z {sz:+.4f}; S^z of the first and last ring "
            f"{sz_rings[0]:+.4f}, {sz_rings[-1]:+.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trial", type=Path, required=True, help="a trial file of a YC cylinder")
    parser.add_argument("--Lx", type=int, default=None, help="default: the trial meta's")
    parser.add_argument("--Ly", type=int, default=None, help="default: the trial meta's")
    parser.add_argument("--project", default=None,
                        help="also write the trial projected onto sector k (an integer, or auto: the largest weight)")
    parser.add_argument("--chi", type=int, default=None, help="--project: bond of the projected trial (default the "
                                                                  "trial's largest)")
    parser.add_argument("--tol", type=float, default=1.0e-13, help="relative singular-value cut of the swaps")
    parser.add_argument("--out", type=Path, default=None, help="--project: the trial file to write")
    parser.add_argument("--no-sectors", action="store_true",
                        help="only the one_body diagnostics (ring spread, bond dimerization), without reading the MPS: "
                             "for trials too large to translate (bond 1000-2048), e.g. the dimerization of a "
                             "near-exact reference")
    parser.add_argument("--momentum-es", type=Path, default=None,
                        help="write the momentum-resolved entanglement spectra at --cut-rings (es_*.npz format with "
                             "K_y labels, see momentum_spectra) and print the trial's K_y weights; replaces the "
                             "translated copies of the default path (one ring in memory at a time)")
    parser.add_argument("--cut-rings", type=int, nargs="+", default=None,
                        help="--momentum-es: rings left of each cut (default Lx/4, Lx/4+1, Lx/2, Lx/2+1)")
    parser.add_argument("--levels", type=int, default=12, help="--momentum-es: lowest levels printed per cut")
    args = parser.parse_args(argv)
    if args.no_sectors and args.project is not None:
        parser.error("--project needs the sector weights (drop --no-sectors)")
    if args.momentum_es is not None and (args.no_sectors or args.project is not None):
        parser.error("--momentum-es reads the MPS and writes no projected trial: no --no-sectors or --project")

    clock = time.perf_counter
    start = clock()
    data = read_trial_file(args.trial, tensors=not args.no_sectors)
    Lx, Ly = args.Lx or int(data["meta"]["Lx"]), args.Ly or int(data["meta"]["Ly"])
    tensors, charges = data["tensors"], data["charges"]
    bonds = "not read" if tensors is None else max(np.shape(A)[2] for A in tensors)
    print(f"trial {args.trial}: YC{Ly} x {Lx}, bonds max {bonds}, energy {data['energy']}", flush=True)
    if data["expectations"].get("one_body") is not None:
        from hofstadter_observables import mean_bond_dimerization

        print(f"spread around the rings (max over rings): {ring_variation(data['expectations'], data['h1'], Lx, Ly)}",
              flush=True)
        if Lx >= 3:  # O_x needs three rings
            dimer = mean_bond_dimerization(data["expectations"]["one_body"], data["h1"], Lx, Ly)
            print(f"bond dimerization {dimer:.6f} (mean |O_x| of the a1 bond energies over the middle half, as "
                  f"hofstadter_cylinder_trial.py prints and hofstadter_observables.py summarises a CPMC run)",
                  flush=True)
            print(signed_dimerization_text(data["expectations"]["one_body"], data["h1"], Lx, Ly), flush=True)
        print(edge_report(data["expectations"]["one_body"], Lx, Ly), flush=True)
    elif args.no_sectors:
        print("no one_body expectation in the trial file: nothing to report", flush=True)
    if args.no_sectors:
        return
    if args.momentum_es is not None:
        rings = args.cut_rings or [c // Ly for c in ent.default_cuts(Lx, Ly)]
        spectra, global_weights, overlaps = momentum_spectra(tensors, charges, Lx, Ly, rings, args.tol,
                                                             return_overlaps=True)
        print(f"momentum-resolved spectra at rings {sorted(spectra)} ({clock() - start:.0f} s)", flush=True)
        print(translation_overlap_text(overlaps, Ly), flush=True)
        momentum_report(spectra, global_weights, Ly, args.levels)
        energy = np.nan if data["energy"] is None else float(data["energy"])
        arrays = momentum_es_arrays(spectra, Ly, int(sum(data["nelec"])), len(tensors), float(np.mean(data["u"])),
                                    energy, f"trial K-resolved {args.trial.stem}", global_weights,
                                    overlaps=overlaps)
        args.momentum_es.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.momentum_es, **arrays)
        print(f"written to {args.momentum_es}", flush=True)
        return
    chi = args.chi or bonds
    copies = translations(tensors, charges, Lx, Ly, args.tol)
    print(f"translated copies: bonds max {[max(np.shape(A)[2] for A in t) for t, _ in copies]} "
          f"({clock() - start:.0f} s)", flush=True)
    weights = sector_weights(tensors, copies)
    norm = overlap(tensors, tensors).real
    print(translation_overlap_text(np.array([overlap(tensors, t) for t, _ in copies]) / norm, Ly), flush=True)
    print("K_y sector weights <T|P_k|T>/<T|T>: " + ", ".join(f"k={k}: {w:.10f}" for k, w in enumerate(weights))
          + f" (sum {weights.sum():.10f}); outside the largest: {1.0 - weights.max():.3e}", flush=True)
    if args.project is None:
        return
    k = int(np.argmax(weights)) if args.project == "auto" else int(args.project)
    projected, labels = project(copies, k, chi, args.tol)
    norm = overlap(projected, projected).real
    fidelity = abs(overlap(tensors, projected)) ** 2 / (norm * overlap(tensors, tensors).real)
    gammas = one_rdm(projected)
    densities = site_densities(projected)
    energy, kinetic = hubbard_energy(data["h1"], data["u"], gammas, densities[2])
    after = sector_weights(projected, translations(projected, labels, Lx, Ly, args.tol))
    print(f"projected onto k = {k}, compressed to {chi}: bonds max {max(A.shape[2] for A in projected)}, <T|H|T> "
          f"{energy:.10f} (the trial's {data['energy']}), |<T|P T>|^2 / norms {fidelity:.10f}, sector weight after "
          f"compression {after[k]:.12f} ({clock() - start:.0f} s)", flush=True)
    if args.out is not None:
        meta = dict(data["meta"], trial_kind="ky_projected", ky_sector=k, ky_weights=weights.tolist(),
                    projected_from=str(args.trial), compressed_to=chi, state_energy=energy,
                    code="hofstadter/trial_symmetry.py")
        saved = save_trial_file(args.out, projected, labels, h1=data["h1"], u=data["u"], nelec=data["nelec"],
                                rdm1=rdm1_from_gamma(*gammas), energy=energy, meta=meta,
                                expectations=dict(one_body=np.stack(gammas), spin_density=densities[:2]))
        print(f"saved {saved}", flush=True)


if __name__ == "__main__":
    main()
