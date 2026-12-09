"""The ring translation overlaps <psi|T_y^m|psi> / <psi|psi> of a YC cylinder MPS in block-sparse form, NumPy only
(importable from block2's venv: hofstadter_cylinder_trial.py --translation-overlaps measures states that have no
trial file, such as the YC5 D1000 reference, whose dense SZ tensors would take ~100 GB).

Sites x Ly + y, ring after ring; T_y moves the content of site y to y + 1 (mod Ly) on every ring. The pass is
trial_symmetry.ring_transfer's (exact, no SVD): within a ring the bra's first m physical indices stay open until the
ket's last m sites close them, with the fermionic sign (-1)^(parity of the open block x parity of each other site),
but on the sector blocks {(left (N_up, N_dn), p): matrix} of block2_tools.site_blocks / from_block2_sites instead of
dense tensors. An environment is {sector: matrix (bra, ket)}; inside a ring a key (bra sector, open physical indices
(first open first), ket sector). Only m <= Ly / 2 is contracted: T_y^Ly = 1 (the fermionic sign of a permutation is a
homomorphism), so <psi|T_y^(Ly - m)|psi> = conj <psi|T_y^m|psi>.

The momentum weights w_K = <P_K> = (1/Ly) sum_m exp(-2 pi i K m / Ly) c_m (c_m the normalised overlaps) are the state's
K_y weights (they sum to 1, each in [0, 1]); a state with momentum K has c_m = exp(2 pi i K m / Ly) and w_K = 1.
"""

from __future__ import annotations

import numpy as np

PHYSICAL = ((0, 0), (1, 0), (0, 1), (1, 1))  # (n_up, n_dn) of the local states p = n_up + 2 n_dn
ODD = (False, True, True, False)  # an odd number of electrons on the site


def shift(sector, p):
    """The (n_up, n_dn) sector after adding the local state p."""
    return (sector[0] + PHYSICAL[p][0], sector[1] + PHYSICAL[p][1])


def dense_to_blocks(tensors, charges):
    """Dense charge-labelled d=4 tensors (D_left, 4, D_right) with (N_up, N_dn) bond labels as per-site block dicts
    {(left sector, p): matrix} (block2_tools.site_blocks without block2; the nonzero blocks only)."""
    sites = []
    for k, A in enumerate(tensors):
        A = np.asarray(A)
        q_left, q_right = np.asarray(charges[k]).reshape(-1, 2), np.asarray(charges[k + 1]).reshape(-1, 2)
        blocks = {}
        for left in sorted(set(tuple(int(x) for x in row) for row in q_left)):
            rows = np.flatnonzero((q_left == left).all(axis=1))
            for p in range(4):
                cols = np.flatnonzero((q_right == shift(left, p)).all(axis=1))
                if len(cols) == 0:
                    continue
                block = A[np.ix_(rows, [p], cols)][:, 0, :]
                if np.any(block):
                    blocks[(left, p)] = block
        sites.append(blocks)
    return sites


def _add(out, key, value):
    if key in out:
        out[key] = out[key] + value
    else:
        out[key] = value


def ring_transfer_blocks(E, ring, m):
    """trial_symmetry.ring_transfer on blocks: E {sector: (D_bra, D_ket)} at the bond left of the ring (bra and ket
    are the same state, so the sectors agree) -> the same at the bond right of it; ring = the ring's Ly site block
    dicts; m >= 0 the shift."""
    Ly = len(ring)
    if m == 0:
        for site in ring:
            new = {}
            for (s, p), B in site.items():
                if s in E:
                    _add(new, shift(s, p), B.conj().T @ E[s] @ B)
            E = new
        return E
    X = {(s, (), s): M for s, M in E.items()}
    for j in range(m):  # the bra's first m sites: physical index left open
        new = {}
        for (sa, opens, sb), M in X.items():
            for p in range(4):
                B = ring[j].get((sa, p))
                if B is not None:
                    _add(new, (shift(sa, p), opens + (p,), sb), B.conj().T @ M)
        X = new
    for j in range(m, Ly):  # bra site j against ket site j - m (the same physical index)
        new = {}
        for (sa, opens, sb), M in X.items():
            odd_open = sum(ODD[p] for p in opens) % 2 == 1
            for p in range(4):
                Bra, Ket = ring[j].get((sa, p)), ring[j - m].get((sb, p))
                if Bra is None or Ket is None:
                    continue
                value = Bra.conj().T @ M @ Ket
                _add(new, (shift(sa, p), opens, shift(sb, p)), -value if (odd_open and ODD[p]) else value)
        X = new
    for i in range(m):  # the ket's last m sites take the open indices, the first open index first
        site, new = ring[Ly - m + i], {}
        for (sa, opens, sb), M in X.items():
            B = site.get((sb, opens[0]))
            if B is not None:
                _add(new, (sa, opens[1:], shift(sb, opens[0])), M @ B)
        X = new
    out = {}
    for (sa, opens, sb), M in X.items():
        if opens or sa != sb:
            raise AssertionError(f"ring transfer ended in bra sector {sa}, ket sector {sb}, open {opens}")
        out[sa] = M
    return out


def _start(sites):
    lefts = {s for s, _ in sites[0]}
    if len(lefts) != 1:
        raise ValueError(f"the first bond has several sectors {sorted(lefts)}: not an MPS with a vacuum boundary")
    (s,) = lefts
    first = next(B for (q, _), B in sites[0].items())
    return {s: np.ones((first.shape[0], first.shape[0]), dtype=first.dtype)}


def _close(E):
    if len(E) != 1:
        raise AssertionError(f"the last bond has {len(E)} sectors")
    (M,) = E.values()
    return complex(np.trace(M))


def translation_overlaps_blocks(sites, Lx, Ly, say=None):
    """c_m = <psi|T_y^m|psi> / <psi|psi> for m = 0 .. Ly - 1 (c_0 = 1) of a YC MPS in block form, and <psi|psi>.
    say: optional print function for the progress (one line per m)."""
    if len(sites) != Lx * Ly:
        raise ValueError(f"{len(sites)} sites, not Lx x Ly = {Lx * Ly}")
    raw = {}
    for m in range(Ly // 2 + 1):
        E = _start(sites)
        for x in range(Lx):
            E = ring_transfer_blocks(E, sites[x * Ly:(x + 1) * Ly], m)
        raw[m] = _close(E)
        if say is not None:
            say(f"  <psi|T_y^{m}|psi> = {raw[m].real:+.12f} {raw[m].imag:+.12f}i")
    norm = raw[0].real
    c = np.zeros(Ly, dtype=complex)
    for m in range(Ly):
        c[m] = raw[m] / norm if m in raw else np.conj(raw[Ly - m]) / norm
    return c, norm


def momentum_weights(c):
    """w_K = (1/Ly) sum_m exp(-2 pi i K m / Ly) c_m, K = 0 .. Ly - 1 (real for c_(Ly - m) = conj c_m)."""
    c = np.asarray(c)
    Ly = len(c)
    m = np.arange(Ly)
    return np.array([np.real(np.sum(np.exp(-2j * np.pi * K * m / Ly) * c)) / Ly for K in range(Ly)])


def translation_overlap_text(c, Ly):
    """The direct symmetry test: the overlaps <T|T_y^m|T>/<T|T> (m = 1 .. Ly - 1) of a state with its translated
    copies. A state with momentum K has all of them on the unit circle, <T|T_y^m|T> = exp(2 pi i K m / Ly); 1 - |.|
    measures how much it breaks the ring translation (the K_y weights are their discrete Fourier transform), and
    arg <T|T_y|T> Ly / 2 pi its momentum."""
    c = np.asarray(c)
    parts = [f"m={m}: |.| {abs(c[m]):.10f} (1 - |.| {1.0 - abs(c[m]):.3e}), arg {np.angle(c[m]):+.6f}"
             for m in range(1, Ly)]
    k_eff = (np.angle(c[1]) * Ly / (2 * np.pi)) % Ly if Ly > 1 else 0.0
    k_eff = 0.0 if abs(k_eff - Ly) < 5e-4 else k_eff  # -0.00001 is K = 0, not Ly
    return ("translation overlaps <T|T_y^m|T>/<T|T>: " + "; ".join(parts)
            + f"; momentum arg <T|T_y|T> x Ly / 2 pi = {k_eff:.4f} (an integer K for an exact eigenstate)")


def momentum_weight_text(w):
    """The K_y weights as one line."""
    return "K_y weights <P_K>: " + ", ".join(f"K={K}: {x:.6f}" for K, x in enumerate(w))
