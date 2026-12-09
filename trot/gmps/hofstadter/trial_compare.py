"""Which structure makes one MPS trial a better CPMC trial than another at the same bond: each trial against a
near-exact reference state.

The case behind it (YC3x40, U = 15, the CSL): the bond-1000 ground state compressed to bond 256 leaves ~3% of its
energy error in MPS-CPMC, the DMRG ground state at bond 256 ~23%, although the DMRG state's energy is the lower one
(-45.137 against -45.102; exact -45.171). Their entanglement entropies at the central cuts already differ: the DMRG
state is 0.07 / 0.05 below the exact ones (5% / 3%), the compressed one 0.008 / 0.007. At U = 8 (the IQH) the DMRG
state at bond 256 is only 0.004 below. This script measures where the two kinds of trial differ.

Per trial, against the reference (from the trial files; NumPy only, CPU):
- energy: <H> (the file's), the kinetic energy per bond family (a1, a1 - a2, ring: hofstadter_observables.bond_energies
  of the stored one_body), the interaction <H> - kinetic, the mean double occupancy, the bond dimerization, and the a1
  bond energies' error along x;
- fidelity |<ref|T>| / norms (dense contraction), and between the trials;
- entanglement at every bond (S_vN, S_2 of the Schmidt spectrum; entanglement.cut_grams / cut_spectra) and, at the
  central ring cut, the Schmidt weight per sector (Delta N, 2 S^z of the left block) and the lowest levels
  eps = -ln lambda of the largest sectors;
- correlations against the ring distance r from the ring x0: the connected <S^z_i S^z_j> and <n_i n_j> from the MPS and
  the one-body G_s(i, j) from the stored one_body, as ring sums over the Ly x Ly pairs, with the trial's error.

Prints the tables, saves every array to --out (npz) and with --plot draws the entropy deficits, the bond-energy errors
and the correlation errors (keep plots in home, not Ceph).

    python trial_compare.py --reference trials/yc3x40_U15_chi2048.npz \\
        --trials trials/yc3x40_U15_chi256.npz trials/yc3x40_U15_cmp_chi256.npz --labels dmrg256 cmp256 \\
        --out results/trial_compare_U15.npz --plot results/trial_compare_U15.png

--split-only (split_only; notes Section 12, step 0): the energy split alone, of any number of states, with no
reference and no MPS read (the YC5 references have no dense trial file): trial files (their stored one_body, h1, u,
energy) and one-body files of hofstadter_cylinder_trial.py --su2-one-body (the D1000 reference). Per state: <H>, the
kinetic energy per bond family and its mean per bond over the middle half (rings Lx/4 .. Lx - Lx/4), the anisotropies
ring / a1 - 1 and a1a2 / a1 - 1 there (isotropy: 0), the interaction and the mean double occupancy (the charge
dressing), and the bond dimerization; a CSV with --csv.

    python trial_compare.py --split-only --states D200=trials/yc5x40_U15_su2D200.npz \\
        D1000=results/yc5_symmetry/one_body_YC5x40_U15_su2_D1000.npz --Lx 40 --Ly 5 --csv results/split.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent))  # hofstadter_observables, parton_trial, next to this script

from hofstadter_observables import bond_energies, mean_bond_dimerization, x_bonds  # noqa: E402
from parton_trial import overlap  # noqa: E402

from trot.gmps import entanglement as ent  # noqa: E402
from trot.gmps.trial_files import read_trial_file  # noqa: E402

SZ = np.array([0.0, 0.5, -0.5, 0.0])  # S^z of the local states p = n_up + 2 n_dn
DENSITY = np.array([0.0, 1.0, 1.0, 2.0])
OPERATORS = {"szsz": SZ, "nn": DENSITY}


# ---------------------------------------------------------------------------------------------
# MPS contractions (dense tensors (D_l, 4, D_r); bra = conj(ket))
# ---------------------------------------------------------------------------------------------


def site_transfer(E, A):
    """(4, D_r, D_r): the left environment E (D_l, D_l) carried through site A per physical state,
    M[p] = A_p^dagger E A_p with A_p = A[:, p, :] (bra index first)."""
    return np.stack([A[:, p, :].conj().T @ E @ A[:, p, :] for p in range(4)])


def right_environments(A):
    """R[x] (D_x, D_x), the contraction of the sites >= x (R[L] = 1, R[0] = <T|T>), bra index first."""
    R = [None] * (len(A) + 1)
    R[len(A)] = np.ones((1, 1), dtype=complex)
    for x in range(len(A) - 1, -1, -1):
        R[x] = sum(A[x][:, p, :].conj() @ R[x + 1] @ A[x][:, p, :].T for p in range(4))
    return R


def correlation_rows(A, sites, j_max, ops=OPERATORS):
    """Connected <O_i O_j> - <O_i><O_j> of the diagonal operators ops ({name: (4,)}), rows i in sites and columns
    j = i + 1 .. j_max ({name: (len(sites), L)}, NaN elsewhere), and the normalised local weights (L, 4) of the
    physical states. One right sweep, one left sweep, then one sweep per (operator, i)."""
    A = [np.asarray(t) for t in A]
    L = len(A)
    R = right_environments(A)
    norm = float(np.real(R[0][0, 0]))
    left, local, lefts = np.ones((1, 1), dtype=complex), np.zeros((L, 4)), {}
    for x in range(L):
        if x in sites:
            lefts[x] = left
        M = site_transfer(left, A[x])
        local[x] = [np.real(np.sum(M[p] * R[x + 1])) for p in range(4)]
        left = M.sum(axis=0)
    local /= norm
    out = {name: np.full((len(sites), L), np.nan) for name in ops}
    for name, op in ops.items():
        means = local @ op
        for a, i in enumerate(sites):
            E = np.tensordot(op, site_transfer(lefts[i], A[i]), axes=1)  # O_i inserted
            for j in range(i + 1, min(j_max, L - 1) + 1):
                M = site_transfer(E, A[j])
                value = sum(op[p] * np.sum(M[p] * R[j + 1]) for p in range(4))
                out[name][a, j] = float(np.real(value)) / norm - means[i] * means[j]
                E = M.sum(axis=0)
    return out, local


def fidelity(A, B, norm_a=None, norm_b=None):
    """|<A|B>| / sqrt(<A|A><B|B>) of two MPS in the same local basis (norms computed when not given)."""
    norm_a = float(np.real(overlap(A, A))) if norm_a is None else norm_a
    norm_b = float(np.real(overlap(B, B))) if norm_b is None else norm_b
    return float(abs(overlap(A, B)) / np.sqrt(norm_a * norm_b))


def entanglement_profile(tensors, charges, cuts=None):
    """S_vN and S_2 at the cuts (default every bond 1 .. L-1; arrays of length L + 1, NaN elsewhere), the Schmidt
    spectra {cut: (labels (n, 2) of the left block, values)} and <T|T>."""
    L = len(tensors)
    cuts = list(range(1, L)) if cuts is None else sorted(cuts)
    grams, norm = ent.cut_grams(tensors, charges, cuts)
    s_vn, s_2 = np.full(L + 1, np.nan), np.full(L + 1, np.nan)
    spectra = {}
    for c in cuts:
        labels, values = ent.cut_spectra(grams[c], norm)["trial"]
        s_vn[c], s_2[c] = ent.entropies(values)[:2]
        spectra[c] = (ent.labels_of(labels), np.asarray(values))
    return dict(s_vn=s_vn, s_2=s_2, spectra=spectra, norm=norm)


def sector_weights(labels, values, n_left, filling=1.0):
    """{(Delta N, 2 S^z): Schmidt weight} at a cut with n_left sites left of it (Delta N = N_L - n_left x filling)."""
    labels = ent.labels_of(labels)
    p = np.clip(np.asarray(values, dtype=float), 0.0, None)
    p = p / p.sum()
    out = {}
    for (n_up, n_dn), w in zip(labels, p):
        key = (int(round(n_up + n_dn - n_left * filling)), int(n_up - n_dn))
        out[key] = out.get(key, 0.0) + float(w)
    return out


def sector_levels(labels, values, n_left, sector, k, filling=1.0):
    """The k lowest levels eps = -ln lambda of one sector (Delta N, 2 S^z), lambda normalised over the whole cut."""
    lv = ent.levels(labels, values, n_left, n_total=n_left * filling, n_sites=n_left)
    keep = (lv["dN"] == sector[0]) & (lv["twoS"] == sector[1])
    return np.asarray(lv["eps"][keep][:k])


# ---------------------------------------------------------------------------------------------
# One trial
# ---------------------------------------------------------------------------------------------


def energy_split(data, Lx, Ly):
    """<H>, its kinetic part per bond family (stored one_body), the interaction <H> - kinetic, the mean double
    occupancy (uniform u: interaction / (u L)), the bond dimerization and the a1 bond energies (Lx - 1, Ly)."""
    G = np.asarray(data["expectations"]["one_body"])
    a1, a1a2, ring = x_bonds(Lx, Ly)
    kinetic = {name: float(np.sum(bond_energies(G, data["h1"], bonds)))
               for name, bonds in (("a1", a1), ("a1a2", a1a2), ("ring", ring))}
    total = sum(kinetic.values())
    energy = float(data["energy"])
    u = float(np.mean(data["u"]))
    out = dict(energy=energy, kinetic=total, interaction=energy - total,
               double=(energy - total) / (u * Lx * Ly) if u else np.nan,
               dimerization=mean_bond_dimerization(G, data["h1"], Lx, Ly) if Lx >= 3 else np.nan,
               a1_bonds=bond_energies(G, data["h1"], a1).reshape(Lx - 1, Ly))
    out.update({f"kinetic_{name}": value for name, value in kinetic.items()})
    return out


def ring_sums(C, sites, x0, Ly, R):
    """sum over i in ring x0 (the rows of C, in sites order) and j in ring x0 + r of C[i, j], r = 1 .. R."""
    out = np.full(R + 1, np.nan)
    for r in range(1, R + 1):
        cols = [(x0 + r) * Ly + y for y in range(Ly)]
        if cols[-1] < C.shape[1]:
            out[r] = float(np.nansum(C[:, cols]))
    return out


def analyse(data, Lx, Ly, x0, R, correlations=True):
    """Everything per trial except the fidelity: energy split, entanglement profile, correlations (ring sums)."""
    start = time.perf_counter()
    A = [np.asarray(t) for t in data["tensors"]]
    out = dict(split=energy_split(data, Lx, Ly), entanglement=entanglement_profile(A, data["charges"]))
    sites = [x0 * Ly + y for y in range(Ly)]
    G = np.asarray(data["expectations"]["one_body"])
    gsum = G[0] + G[1]
    out["one_body"] = np.array([np.nan] + [float(np.sum(np.abs(gsum[np.ix_(sites, [(x0 + r) * Ly + y for y in
                                                                                      range(Ly)])])))
                                           if (x0 + r) < Lx else np.nan for r in range(1, R + 1)])
    out["one_body_rows"] = gsum[sites]
    if correlations:
        rows, local = correlation_rows(A, sites, min((x0 + R + 1) * Ly - 1, len(A) - 1))
        out["rows"] = rows
        out["local"] = local
        out["ring"] = {name: ring_sums(C, sites, x0, Ly, R) for name, C in rows.items()}
    out["seconds"] = time.perf_counter() - start
    return out


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------


def report(names, results, fidelities, pair, Lx, Ly, x0, R, k_levels, n_sectors):
    ref = results[0]
    print("\n== energy (<H>, kinetic per bond family, interaction, mean double occupancy, dimerization, fidelity)")
    print(f"{'trial':>16} {'<H>':>12} {'dE':>9} {'K_a1':>10} {'K_a1a2':>10} {'K_ring':>10} {'E_U':>10} "
          f"{'D/site':>8} {'dimer':>7} {'|<ref|T>|':>10} {'a1 rms':>8}")
    middle = slice(Lx // 4, max(Lx // 4 + 1, Lx - 1 - Lx // 4))
    for name, res, f in zip(names, results, fidelities):
        s, s0 = res["split"], ref["split"]
        rms = float(np.sqrt(np.mean((s["a1_bonds"] - s0["a1_bonds"])[middle] ** 2)))
        print(f"{name:>16} {s['energy']:12.6f} {s['energy'] - s0['energy']:+9.5f} {s['kinetic_a1']:10.5f} "
              f"{s['kinetic_a1a2']:10.5f} {s['kinetic_ring']:10.5f} {s['interaction']:10.5f} {s['double']:8.5f} "
              f"{s['dimerization']:7.4f} {f:10.7f} {rms:8.5f}")
    print("   (a1 rms: the a1 bond energies' rms error over the middle half; dE and K_*, E_U against the first row)")

    print("\n== entanglement S_vN at ring cuts (sites left of the cut), and the mean deficit against the reference "
          "over the middle-half ring cuts")
    ring_cuts = [c for c in range(Ly, Lx * Ly, Ly)]
    show = [c for c in (Lx // 4 * Ly, (Lx // 4 + 1) * Ly, Lx // 2 * Ly, (Lx // 2 + 1) * Ly) if c in ring_cuts]
    inner = [c for c in ring_cuts if Lx // 4 * Ly <= c <= (Lx - Lx // 4) * Ly]
    even = [c for c in inner if (c // Ly) % 2 == 0]
    odd = [c for c in inner if (c // Ly) % 2 == 1]
    print(f"{'trial':>16} " + " ".join(f"{'S(' + str(c) + ')':>9}" for c in show)
          + f" {'dS even':>9} {'dS odd':>9} {'dS2 even':>9} {'dS2 odd':>9}")
    for name, res in zip(names, results):
        e, e0 = res["entanglement"], ref["entanglement"]
        dv = lambda cuts, key: float(np.mean([e[key][c] - e0[key][c] for c in cuts]))
        print(f"{name:>16} " + " ".join(f"{e['s_vn'][c]:9.5f}" for c in show)
              + f" {dv(even, 's_vn'):+9.5f} {dv(odd, 's_vn'):+9.5f} {dv(even, 's_2'):+9.5f} {dv(odd, 's_2'):+9.5f}")

    for c in (Lx // 2 * Ly, (Lx // 2 + 1) * Ly):
        print(f"\n== Schmidt weight per sector (Delta N, 2 S^z) at the cut after {c} sites ({c // Ly} rings)")
        weights = [sector_weights(*res["entanglement"]["spectra"][c], c) for res in results]
        top = sorted(weights[0], key=lambda key: -weights[0][key])[:n_sectors]
        print(f"{'sector':>10} " + " ".join(f"{name:>14}" for name in names))
        for key in top:
            print(f"{str(key):>10} " + " ".join(f"{w.get(key, 0.0):14.8f}" for w in weights))
        rest = [1.0 - sum(w.get(key, 0.0) for key in top) for w in weights]
        print(f"{'others':>10} " + " ".join(f"{x:14.8f}" for x in rest))
        print(f"   lowest {k_levels} levels eps = -ln lambda per sector:")
        for key in top[:3]:
            for name, res in zip(names, results):
                eps = sector_levels(*res["entanglement"]["spectra"][c], c, key, k_levels)
                print(f"   {str(key):>10} {name:>16}: " + " ".join(f"{x:7.3f}" for x in eps))

    print(f"\n== correlations from ring x0 = {x0}: ring sums over the {Ly} x {Ly} pairs (reference), then each "
          f"trial's error")
    kinds = [("one_body", "sum |G_up + G_dn|")]
    if "ring" in ref:
        kinds = [("szsz", "<S^z S^z>_c"), ("nn", "<n n>_c")] + kinds
    for key, title in kinds:
        print(f"-- {title}")
        print(f"{'r':>3} {'reference':>12} " + " ".join(f"{name:>14}" for name in names[1:]))
        for r in range(1, R + 1):
            values = [res["ring"][key][r] if key in ("szsz", "nn") else res["one_body"][r] for res in results]
            if not np.isfinite(values[0]):
                continue
            print(f"{r:3d} {values[0]:12.3e} " + " ".join(f"{v - values[0]:+14.3e}" for v in values[1:]))

    if len(names) > 2:
        print("\n== fidelity between the trials |<A|B>| / norms")
        print(f"{'':>16} " + " ".join(f"{name:>12}" for name in names[1:]))
        for a, name in enumerate(names[1:]):
            print(f"{name:>16} " + " ".join(f"{pair[a, b]:12.7f}" for b in range(len(names) - 1)))


def _log_values(values, floor=1.0e-14):
    """|values| for a log axis, NaN (not drawn) at or below floor: values down at 1e-300 make the log axis span
    hundreds of decades, whose tick labels overflow the glyph rasteriser (FT_Render_Glyph raster overflow)."""
    values = np.abs(np.asarray(values, dtype=float))
    return np.where(values > floor, values, np.nan)


def plot(path, names, results, Lx, Ly, R):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ref = results[0]
    ring_cuts = np.arange(Ly, Lx * Ly, Ly)
    for name, res in zip(names[1:], results[1:]):
        e, e0 = res["entanglement"], ref["entanglement"]
        axes[0, 0].plot(ring_cuts // Ly, e["s_vn"][ring_cuts] - e0["s_vn"][ring_cuts], ".-", label=name)
        axes[0, 1].plot(np.arange(Lx - 1), (res["split"]["a1_bonds"] - ref["split"]["a1_bonds"]).mean(axis=1), ".-",
                        label=name)
        r = np.arange(1, R + 1)
        if "ring" in ref:
            axes[1, 0].semilogy(r, _log_values(res["ring"]["szsz"][1:] - ref["ring"]["szsz"][1:]), ".-", label=name)
        axes[1, 1].semilogy(r, _log_values(res["one_body"][1:] - ref["one_body"][1:]), ".-", label=name)
    if "ring" in ref:
        axes[1, 0].semilogy(np.arange(1, R + 1), _log_values(ref["ring"]["szsz"][1:]), "k--", label=f"|{names[0]}|")
    axes[1, 1].semilogy(np.arange(1, R + 1), _log_values(ref["one_body"][1:]), "k--", label=f"|{names[0]}|")
    axes[0, 0].set(xlabel="cut after ring", ylabel="S_vN(trial) - S_vN(reference)", title="entanglement deficit")
    axes[0, 1].set(xlabel="x (a1 bond x -> x+1)", ylabel="bond energy error (mean over y)", title="a1 bond energies")
    axes[1, 0].set(xlabel="ring distance r", ylabel="|error| of the ring-summed <S^z S^z>_c", title="spin correlations")
    axes[1, 1].set(xlabel="ring distance r", ylabel="|error| of sum |G|", title="one-body correlations")
    for ax in axes.ravel():
        if ax.get_yscale() == "linear":  # a line at 0 on a log axis breaks its limits (FT_Render_Glyph overflow)
            ax.axhline(0.0, color="grey", lw=0.5)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"plot saved to {path}", flush=True)


SPLIT_COLUMNS = ("label", "path", "energy", "kinetic", "interaction", "double", "dimerization", "kinetic_a1",
                 "kinetic_a1a2", "kinetic_ring", "bulk_a1", "bulk_a1a2", "bulk_ring", "aniso_ring", "aniso_a1a2")


def split_source(path):
    """The dict energy_split takes (h1, u, energy, expectations one_body) and (Lx, Ly) or None, of a one-body file of
    hofstadter_cylinder_trial.py --su2-one-body (keys one_body, h1, u, Lx, Ly, energy) or of a trial file (its stored
    one_body; the MPS is not read)."""
    with np.load(path, allow_pickle=False) as z:
        if "one_body" in z.files:
            data = dict(h1=np.asarray(z["h1"]), u=np.asarray(z["u"], dtype=float), energy=float(z["energy"]),
                        expectations=dict(one_body=np.asarray(z["one_body"])))
            return data, (int(z["Lx"]), int(z["Ly"]))
    data = read_trial_file(path, tensors=False)
    if "one_body" not in data["expectations"] or data["energy"] is None:
        raise SystemExit(f"{path}: no stored one_body or energy (hofstadter_cylinder_trial.py --expectations one_body, "
                         "or --measure-trials --rewrite-dir)")
    meta = data["meta"]
    return data, ((int(meta["Lx"]), int(meta["Ly"])) if "Lx" in meta and "Ly" in meta else None)


def bulk_bond_means(data, Lx, Ly):
    """The mean kinetic energy per bond of each family over the middle half (rings lo .. hi - 1, lo = Lx / 4, hi =
    Lx - Lx / 4: the a1 and a1 - a2 bonds x -> x + 1 with both rings inside, the ring bonds of those rings), and the
    anisotropies ring / a1 - 1 and a1a2 / a1 - 1 (0 for an isotropic state)."""
    G = np.asarray(data["expectations"]["one_body"])
    a1, a1a2, ring = x_bonds(Lx, Ly)
    lo, hi = Lx // 4, max(Lx // 4 + 2, Lx - Lx // 4)
    hi = min(hi, Lx)
    e_a1 = bond_energies(G, data["h1"], a1).reshape(Lx - 1, Ly)[lo:hi - 1]
    e_a1a2 = bond_energies(G, data["h1"], a1a2).reshape(Lx - 1, Ly)[lo:hi - 1]
    e_ring = bond_energies(G, data["h1"], ring).reshape(Lx, Ly)[lo:hi]
    out = dict(bulk_a1=float(e_a1.mean()), bulk_a1a2=float(e_a1a2.mean()), bulk_ring=float(e_ring.mean()))
    out["aniso_ring"] = out["bulk_ring"] / out["bulk_a1"] - 1.0
    out["aniso_a1a2"] = out["bulk_a1a2"] / out["bulk_a1"] - 1.0
    return out


def split_only(args):
    """--split-only: the energy split of every --states LABEL=PATH (see the module docstring); returns the rows."""
    rows = []
    for spec in args.states:
        label, sep, path = spec.partition("=")
        if not sep:
            raise SystemExit(f"--states takes LABEL=PATH, not {spec}")
        path = Path(path)
        if not path.exists():
            if args.skip_missing:
                print(f"{label}: {path} MISSING, skipped", flush=True)
                continue
            raise SystemExit(f"{path} not found (--skip-missing skips it)")
        try:
            data, shape = split_source(path)
        except SystemExit as error:  # a file without one_body: skipped with --skip-missing, like a missing one
            if not args.skip_missing:
                raise
            print(f"{label}: {error}, skipped", flush=True)
            continue
        Lx, Ly = args.Lx or (shape or (None, None))[0], args.Ly or (shape or (None, None))[1]
        if Lx is None or Ly is None:
            raise SystemExit(f"{path}: give --Lx and --Ly (the file has no Lx, Ly)")
        split = energy_split(data, Lx, Ly)
        row = dict(label=label, path=str(path), **{k: split[k] for k in SPLIT_COLUMNS[2:10]},
                   **bulk_bond_means(data, Lx, Ly))
        rows.append(row)
    print("\n== energy split (kinetic per bond family: totals; bulk: mean per bond over the middle half; aniso: "
          "ring / a1 - 1 and a1a2 / a1 - 1 there; D/site: the mean double occupancy)")
    print(f"{'state':>14} {'<H>':>12} {'K':>11} {'E_U':>10} {'D/site':>8} {'dimer':>7} {'bulk a1':>9} "
          f"{'bulk a1a2':>9} {'bulk ring':>9} {'aniso r':>8} {'aniso a2':>8}")
    for r in rows:
        print(f"{r['label']:>14} {r['energy']:12.6f} {r['kinetic']:11.5f} {r['interaction']:10.5f} {r['double']:8.5f} "
              f"{r['dimerization']:7.4f} {r['bulk_a1']:9.5f} {r['bulk_a1a2']:9.5f} {r['bulk_ring']:9.5f} "
              f"{r['aniso_ring']:+8.4f} {r['aniso_a1a2']:+8.4f}")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w") as f:
            f.write(",".join(SPLIT_COLUMNS) + "\n")
            for r in rows:
                f.write(",".join(str(r[k]) for k in SPLIT_COLUMNS) + "\n")
        print(f"saved {args.csv}", flush=True)
    return rows


def results_from_npz(path):
    """(names, results, Lx, Ly, R) of a saved --out file, in the shape plot() takes."""
    data = np.load(path, allow_pickle=False)
    names = [str(x) for x in data["names"]]
    results = []
    for k in range(len(names)):
        res = dict(split=dict(a1_bonds=data[f"a1_bonds_{k}"]), entanglement=dict(s_vn=data[f"s_vn_{k}"]),
                   one_body=data[f"one_body_ring_{k}"])
        if f"szsz_ring_{k}" in data:
            res["ring"] = {"szsz": data[f"szsz_ring_{k}"], "nn": data[f"nn_ring_{k}"]}
        results.append(res)
    return names, results, int(data["Lx"]), int(data["Ly"]), int(data["range"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    if argv is None and "--replot" in sys.argv[1:] or argv is not None and "--replot" in argv:
        replot = argparse.ArgumentParser(description="redraw --plot from a saved --out file")
        replot.add_argument("--replot", type=Path, required=True, help="a trial_compare --out npz")
        replot.add_argument("--plot", type=Path, required=True)
        args = replot.parse_args(argv)
        plot(args.plot, *results_from_npz(args.replot))
        return
    if argv is None and "--split-only" in sys.argv[1:] or argv is not None and "--split-only" in argv:
        only = argparse.ArgumentParser(description="the energy split of states, no reference (module docstring)")
        only.add_argument("--split-only", action="store_true", required=True)
        only.add_argument("--states", nargs="+", required=True,
                          help="LABEL=PATH: trial files (stored one_body) or --su2-one-body files")
        only.add_argument("--Lx", type=int, default=None, help="default: each file's")
        only.add_argument("--Ly", type=int, default=None, help="default: each file's")
        only.add_argument("--csv", type=Path, default=None)
        only.add_argument("--skip-missing", action="store_true", help="skip files that do not exist (failed builds)")
        return split_only(only.parse_args(argv))
    parser.add_argument("--reference", type=Path, required=True, help="the near-exact trial file (e.g. bond 2048)")
    parser.add_argument("--trials", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", default=None, help="one per trial (default the file stems)")
    parser.add_argument("--Lx", type=int, default=None, help="default: the reference meta's")
    parser.add_argument("--Ly", type=int, default=None, help="default: the reference meta's")
    parser.add_argument("--x0", type=int, default=None, help="the correlations' reference ring (default Lx / 4)")
    parser.add_argument("--range", type=int, default=None, help="ring distances 1 .. range (default Lx / 2)")
    parser.add_argument("--no-correlations", action="store_true",
                        help="skip <S^z S^z> and <n n> (one sweep per operator and site of ring x0 on every MPS)")
    parser.add_argument("--levels", type=int, default=6, help="entanglement levels per sector to print")
    parser.add_argument("--sectors", type=int, default=8, help="sectors in the Schmidt-weight table")
    parser.add_argument("--out", type=Path, default=None, help="npz with every array")
    parser.add_argument("--plot", type=Path, default=None, help="PNG of the deficits and errors (keep it in home)")
    args = parser.parse_args(argv)
    if args.labels is not None and len(args.labels) != len(args.trials):
        parser.error("--labels needs one label per trial")

    clock = time.perf_counter
    ref = read_trial_file(args.reference)
    Lx, Ly = args.Lx or int(ref["meta"]["Lx"]), args.Ly or int(ref["meta"]["Ly"])
    x0 = Lx // 4 if args.x0 is None else args.x0
    R = Lx // 2 if args.range is None else args.range
    R = min(R, Lx - 1 - x0)
    names = ["reference"] + (args.labels or [p.stem for p in args.trials])
    print(f"reference {args.reference}: YC{Ly} x {Lx}, bonds max {max(np.shape(A)[2] for A in ref['tensors'])}, "
          f"<H> {ref['energy']}", flush=True)
    results = [analyse(ref, Lx, Ly, x0, R, not args.no_correlations)]
    print(f"reference analysed ({results[0]['seconds']:.0f} s)", flush=True)
    ref_tensors, ref_norm = [np.asarray(t) for t in ref["tensors"]], results[0]["entanglement"]["norm"]
    trials, fidelities = [], [1.0]
    for path, name in zip(args.trials, names[1:]):
        data = read_trial_file(path)
        if data["nelec"] != ref["nelec"] or np.shape(data["h1"]) != np.shape(ref["h1"]) or \
                not np.allclose(data["h1"], ref["h1"], atol=1e-12):
            raise SystemExit(f"{path}: not the reference's model (nelec, h1)")
        res = analyse(data, Lx, Ly, x0, R, not args.no_correlations)
        start = clock()
        tensors = [np.asarray(t) for t in data["tensors"]]
        fidelities.append(fidelity(ref_tensors, tensors, ref_norm, res["entanglement"]["norm"]))
        print(f"{name}: {path}, bonds max {max(np.shape(A)[2] for A in tensors)}, <H> {data['energy']}, "
              f"|<ref|T>| {fidelities[-1]:.8f} ({res['seconds'] + clock() - start:.0f} s)", flush=True)
        results.append(res)
        trials.append((tensors, res["entanglement"]["norm"]))
    pair = np.ones((len(trials), len(trials)))
    for a in range(len(trials)):
        for b in range(a + 1, len(trials)):
            pair[a, b] = pair[b, a] = fidelity(trials[a][0], trials[b][0], trials[a][1], trials[b][1])
    report(names, results, fidelities, pair, Lx, Ly, x0, R, args.levels, args.sectors)

    if args.out is not None:
        arrays = dict(names=np.array(names), fidelity=np.array(fidelities), pair_fidelity=pair, Lx=Lx, Ly=Ly, x0=x0,
                      range=R)
        for k, res in enumerate(results):
            for key in ("energy", "kinetic", "interaction", "double", "dimerization", "kinetic_a1", "kinetic_a1a2",
                        "kinetic_ring", "a1_bonds"):
                arrays[f"{key}_{k}"] = np.asarray(res["split"][key])
            arrays[f"s_vn_{k}"], arrays[f"s_2_{k}"] = res["entanglement"]["s_vn"], res["entanglement"]["s_2"]
            arrays[f"one_body_ring_{k}"], arrays[f"one_body_rows_{k}"] = res["one_body"], res["one_body_rows"]
            for c in (Lx // 2 * Ly, (Lx // 2 + 1) * Ly):
                labels, values = res["entanglement"]["spectra"][c]
                arrays[f"labels_{k}_cut{c}"], arrays[f"values_{k}_cut{c}"] = labels, values
            if "rows" in res:
                for name, C in res["rows"].items():
                    arrays[f"{name}_rows_{k}"], arrays[f"{name}_ring_{k}"] = C, res["ring"][name]
                arrays[f"local_{k}"] = res["local"]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, **arrays)
        print(f"saved {args.out}", flush=True)
    if args.plot is not None:
        plot(args.plot, names, results, Lx, Ly, R)


if __name__ == "__main__":
    main()
