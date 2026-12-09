"""Observables of MPS-CPMC runs of the triangular Hofstadter-Hubbard cylinder (arXiv:2510.19907), NumPy only.

Reads run_mps_cpmc.py's <tag>_observables.npz (block series of the mixed estimators: spin_density, one_body, szsz,
spsm; the trial file's own expectations when the run had one) and gives the paper's quantities per run:

* ring densities n(x) and S^z(x), the excess charge and spin of the left half (charge and spin pumping, Fig. of the
  flux insertion: Delta n ~ 1/2 in the IQH phase, 0 in the CSL);
* bond currents J_ij = i sum_s <t_ij exp(i A_ij) c+_is c_js - h.c.> (paper Eq. 11) from the one-body G;
* the dimerization O_x = (1/Ly) sum_y (-1)^x (S_{x,y} . S_{x+1,y} - S_{x+1,y} . S_{x+2,y}) (Eq. 6) from szsz and
  spsm (S_i . S_j = S^z S^z + (S^+_i S^-_j + S^-_i S^+_j) / 2; with szsz alone 3 S^z S^z, exact between singlets
  when no spin flux is threaded);
* with the entanglement observable, the entanglement entropies S_vN and S_2 at every cut (Figs. 5-6) of the trial, of
  the mixed and of the extrapolated reduced density matrix (trot.gmps.entanglement), over the sampling blocks with
  jackknife errors and for the final walker population (the last block); --es-dir writes their entanglement spectra
  (Fig. 4) as cylinder_pumping.py's es_*.npz, which plot_entanglement_spectrum.py plots.

Mixed estimators of operators that do not commute with H are biased by the trial; with the trial's own <O> in the
file, extrapolated = 2 mixed - trial removes the bias to first order (a back-propagated estimator is not implemented
for MPS trials). Every quantity is computed per block and averaged with the block weights over the sampling blocks;
the error is the standard error of bins of --bin blocks.

    python hofstadter_observables.py run_dir/*_observables.npz --Ly 3 [--bin 10] [--csv summary.csv] [--es-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root

from trot.gmps import entanglement as ent  # noqa: E402
from trot.ham.flux_lattices import cylinder_index  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Block series
# ---------------------------------------------------------------------------------------------


def load(path):
    """The sampling blocks of an observables file: dict with weights (n_blocks,), energies, the block arrays of every
    observable (block_<name>), trial_<name> when present, h1, u, nelec and two_point_range. trot's run_qmc puts the
    initial energy estimate before the equilibration blocks' energies and weights (one entry more than the
    observables), and drops the same outlier blocks from both."""
    with np.load(path, allow_pickle=False) as data:
        n_eq = int(data["n_equilibration"])
        out = dict(path=str(path), names=[str(x) for x in data["names"]], h1=np.asarray(data["h1"]),
                   u=np.asarray(data["u"]), nelec=tuple(int(x) for x in data["nelec"]),
                   two_point_range=int(data["two_point_range"]),
                   weights=np.asarray(data["block_weights"])[n_eq + 1:],
                   energies=np.asarray(data["block_energies"])[n_eq + 1:])
        for name in out["names"]:
            out[f"block_{name}"] = np.asarray(data[f"block_{name}"])[n_eq:]
        if "one_body_measured" in data:
            out["one_body_measured"] = np.asarray(data["one_body_measured"], dtype=bool)
        for key in data.files:
            if key.startswith("trial_") and key != "trial_file":
                out[key] = np.asarray(data[key])
        if "ent_cuts" in data.files:  # the entanglement observable's layout and the trial's Gram matrices
            out["entanglement"] = ent.unpack({k: data[k] for k in data.files
                                              if k in ("ent_cuts", "ent_norm") or re.match(r"ent\d+_", k)})
    return out


def binned_mean_error(values, weights, bin_size=10):
    """Weighted mean over blocks (leading axis) and the standard error of the means of consecutive bins of bin_size
    blocks (the last partial bin dropped; nan error with fewer than two bins)."""
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    shape = (-1,) + (1,) * (values.ndim - 1)
    mean = np.sum(values * weights.reshape(shape), axis=0) / np.sum(weights)
    n_bins = len(weights) // bin_size
    if n_bins < 2:
        return mean, np.full(mean.shape, np.nan)
    v = values[:n_bins * bin_size].reshape((n_bins, bin_size) + values.shape[1:])
    w = weights[:n_bins * bin_size].reshape(n_bins, bin_size)
    bins = np.sum(v * w.reshape((n_bins, bin_size) + (1,) * (values.ndim - 1)), axis=1) / np.sum(w, axis=1).reshape(
        (n_bins,) + (1,) * (values.ndim - 1))
    return mean, np.std(bins, axis=0, ddof=1) / np.sqrt(n_bins)


def extrapolated(mixed, trial):
    """2 <O>_mixed - <O>_trial: the trial's first-order bias removed."""
    return 2.0 * np.asarray(mixed) - np.asarray(trial)


# ---------------------------------------------------------------------------------------------
# The paper's quantities from one block's (or one averaged) observables
# ---------------------------------------------------------------------------------------------


def one_body_complex(one_body):
    """G_s[i, j] = <c+_is c_js> (2, L, L) complex from the stored (2, 2, L, L) [spin, (Re, Im)] (or complex input)."""
    one_body = np.asarray(one_body)
    if np.iscomplexobj(one_body) or one_body.ndim == 3:
        return one_body.astype(complex)
    return one_body[:, 0] + 1j * one_body[:, 1]


def spsm_complex(spsm):
    """<S^+_i S^-_j> (L, L) complex from the stored (2, L, L) (Re, Im) (or complex input)."""
    spsm = np.asarray(spsm)
    if np.iscomplexobj(spsm) or spsm.ndim == 2:
        return spsm.astype(complex)
    return spsm[0] + 1j * spsm[1]


def ring_profiles(spin_density, Lx, Ly):
    """n(x) and S^z(x): (Lx,) each, from <n_i,s> (2, L) in the ring order."""
    d = np.asarray(spin_density).reshape(2, Lx, Ly)
    return d.sum(axis=(0, 2)), 0.5 * (d[0] - d[1]).sum(axis=1)


def left_half_excess(spin_density, Lx, Ly):
    """(excess charge, S^z) of the left half (rings x < Lx / 2, the middle ring halved for odd Lx), relative to one
    electron per site: the paper's Delta n (1/2 in the IQH phase, 0 in the CSL) and the pumped spin."""
    n, sz = ring_profiles(spin_density, Lx, Ly)
    weights = np.where(np.arange(Lx) < Lx // 2, 1.0, 0.0)
    if Lx % 2:
        weights[Lx // 2] = 0.5
    return float(weights @ (n - Ly)), float(weights @ sz)


def bond_currents(G, h1, bonds):
    """J_ij for each bond (i, j) (Re of the mixed estimate): J_ij = -i sum_s (h_s[i, j] G_s[i, j] - h_s[j, i] G_s[j, i])
    with h1[i, j] = -t exp(i A_ij) the amplitude of c+_i c_j (the paper's Eq. 11, positive from j to i)."""
    h1 = np.asarray(h1)
    h = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    return np.array([np.real(-1j * sum(h[s][i, j] * G[s][i, j] - h[s][j, i] * G[s][j, i] for s in (0, 1)))
                     for i, j in bonds])


def bond_energies(G, h1, bonds):
    """The kinetic energy of each bond (i, j): sum_s (h_s[i, j] G_s[i, j] + h_s[j, i] G_s[j, i]) (real part), with
    h1[i, j] the amplitude of c+_i c_j and G_s[i, j] = <c+_is c_js>; summed over every bond it is <H_kin>."""
    h1 = np.asarray(h1)
    h = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    return np.array([np.real(sum(h[s][i, j] * G[s][i, j] + h[s][j, i] * G[s][j, i] for s in (0, 1)))
                     for i, j in bonds])


def bond_dimerization(E_a1, Lx, Ly):
    """O_x of the paper's Eq. 6 with the a1 bonds' kinetic energies in place of S_i . S_j (x = 0 .. Lx-3):
    (1/Ly) sum_y (-1)^x (E_{(x,y),(x+1,y)} - E_{(x+1,y),(x+2,y)}); E_a1 in x_bonds' a1 order. The column
    dimerization of the CSL on odd cylinders (arXiv:2406.15348, 2510.19907) shows in the bond energies too, so the
    runs' one_body observable measures it without szsz."""
    E = np.asarray(E_a1).reshape(Lx - 1, Ly)
    return np.array([(-1) ** x * np.mean(E[x] - E[x + 1]) for x in range(Lx - 2)])


def mean_bond_dimerization(G, h1, Lx, Ly):
    """One state's column dimerization from its one-body G (2, L, L): the mean |O_x| over the middle half of
    bond_dimerization of the a1 bond energies, the number summarize gives a CPMC run (the trials' own value)."""
    a1, _, _ = x_bonds(Lx, Ly)
    profile = bond_dimerization(bond_energies(np.asarray(G), h1, a1), Lx, Ly)
    middle = slice(Lx // 4, max(Lx // 4 + 1, Lx - 2 - Lx // 4))
    return float(np.mean(np.abs(profile[middle])))


def spin_dot(szsz, spsm=None):
    """<S_i . S_j> (L, L): S^z S^z + (S^+_i S^-_j + S^-_i S^+_j)/2 (real parts), or 3 S^z S^z without spsm."""
    szsz = np.asarray(szsz, dtype=float)
    if spsm is None:
        return 3.0 * szsz
    M = spsm_complex(spsm)
    return szsz + 0.5 * np.real(M + M.T)


def dimerization(SS, Lx, Ly):
    """O_x (x = 0 .. Lx-3) of the paper's Eq. 6 from <S_i . S_j>, the x bonds (x, y) - (x+1, y)."""
    bond = lambda x: np.array([SS[cylinder_index(x, y, Ly), cylinder_index(x + 1, y, Ly)] for y in range(Ly)])
    return np.array([(-1) ** x * np.mean(bond(x) - bond(x + 1)) for x in range(Lx - 2)])


def x_bonds(Lx, Ly):
    """The a1 bonds (x, y) -> (x+1, y) and the a1 - a2 bonds (x, y) -> (x+1, y-1), and the ring bonds."""
    a1 = [(cylinder_index(x, y, Ly), cylinder_index(x + 1, y, Ly)) for x in range(Lx - 1) for y in range(Ly)]
    a1a2 = [(cylinder_index(x, y, Ly), cylinder_index(x + 1, y - 1, Ly)) for x in range(Lx - 1) for y in range(Ly)]
    ring = [(cylinder_index(x, y, Ly), cylinder_index(x, y + 1, Ly)) for x in range(Lx) for y in range(Ly)]
    return a1, a1a2, ring


# ---------------------------------------------------------------------------------------------
# A run's summary
# ---------------------------------------------------------------------------------------------


def summarize(data, Ly, bin_size=10):
    """{quantity: (mean, error)} for one observables file: the energy, the left-half excess charge and S^z, the mean
    dimerization |O_x| over the middle half, the mean current on the ring bonds of the first and last ring (the edge
    currents), mixed and, where the trial's expectation is in the file, extrapolated."""
    weights = data["weights"]
    L = int(np.shape(data["h1"])[-1])
    Lx = L // Ly
    out = {"energy": binned_mean_error(data["energies"], weights, bin_size)}

    def series(fn, name):
        values = np.array([fn(block) for block in data[f"block_{name}"]])
        mean, error = binned_mean_error(values, weights, bin_size)
        result = {"mixed": (mean, error)}
        if f"trial_{name}" in data:
            trial_value = fn(data[f"trial_{name}"], trial=True)
            result["extrapolated"] = (extrapolated(mean, trial_value), 2.0 * error)
        return result

    if "spin_density" in data["names"]:
        for k, label in enumerate(("excess_charge", "excess_sz")):
            res = series(lambda d, trial=False, k=k: left_half_excess(d, Lx, Ly)[k], "spin_density")
            for kind, value in res.items():
                out[f"{label}_{kind}"] = value
    if "one_body" in data["names"]:
        _, _, ring = x_bonds(Lx, Ly)
        edges = [b for b in ring if b[0] // Ly in (0, Lx - 1)]

        def edge_current(block, trial=False):
            G = one_body_complex(block)
            J = bond_currents(G, data["h1"], edges)
            return float(np.mean(J[:Ly]) - np.mean(J[Ly:]))  # opposite edges circulate oppositely

        for kind, value in series(edge_current, "one_body").items():
            out[f"edge_current_{kind}"] = value
        if Lx >= 3:  # the bond-energy dimerization, mean |O_x| over the middle half (as the szsz one below)
            a1, _, _ = x_bonds(Lx, Ly)
            middle = slice(Lx // 4, max(Lx // 4 + 1, Lx - 2 - Lx // 4))

            def bond_profile(block, trial=False):
                return bond_dimerization(bond_energies(one_body_complex(block), data["h1"], a1), Lx, Ly)

            for kind, (mean, error) in series(bond_profile, "one_body").items():
                out[f"bond_dimerization_{kind}"] = (float(np.mean(np.abs(mean[middle]))),
                                                    float(np.mean(np.asarray(error)[middle])))
    if "szsz" in data["names"] and Lx >= 3:
        # O_x is linear in <S_i . S_j>: average (and extrapolate) O_x itself, then take the mean |O_x| over the middle
        # half of the cylinder (the edges are not in the bulk phase)
        middle = slice(Lx // 4, max(Lx // 4 + 1, Lx - 2 - Lx // 4))
        with_spsm = "spsm" in data["names"]
        profile = lambda szsz, spsm=None: dimerization(spin_dot(szsz, spsm), Lx, Ly)
        if with_spsm:
            values = np.array([profile(a, b) for a, b in zip(data["block_szsz"], data["block_spsm"])])
            trial = profile(data["trial_szsz"], data["trial_spsm"]) if "trial_spsm" in data and "trial_szsz" in data \
                else None
        else:
            values = np.array([profile(a) for a in data["block_szsz"]])
            trial = profile(data["trial_szsz"]) if "trial_szsz" in data else None
        mean, error = binned_mean_error(values, weights, bin_size)  # (Lx - 2,) each
        out["dimerization_mixed"] = (float(np.mean(np.abs(mean[middle]))), float(np.mean(error[middle])))
        if trial is not None:
            corrected = extrapolated(mean, trial)
            out["dimerization_extrapolated"] = (float(np.mean(np.abs(corrected[middle]))),
                                                float(2.0 * np.mean(error[middle])))
    if "entanglement" in data["names"] and "entanglement" in data:
        for c, r in entanglement(data, bin_size).items():
            for kind in ent.KINDS:
                for k, name in enumerate(("S_vN", "S_2")):
                    out[f"{name}_cut{c}_{kind}"] = (r["entropy"][kind][k], r["error"][kind][k])
                    if kind != "trial":
                        out[f"{name}_cut{c}_final_{kind}"] = (r["final_entropy"][kind][k], np.nan)
            out[f"uncovered_weight_cut{c}"] = (r["uncovered"], np.nan)
            out[f"negative_weight_cut{c}_extrapolated"] = (r["negative"]["extrapolated"], np.nan)
    return out


def entanglement(data, bin_size=10):
    """trot.gmps.entanglement.analyse of a loaded file's entanglement observable: per cut (sites left of it), the
    spectra and entropies of the trial, the mixed and the extrapolated reduced density matrix (mean over the sampling
    blocks, jackknife errors over bins of bin_size blocks) and of the final population (the last block)."""
    cuts, layouts, grams, norm = data["entanglement"]
    return ent.analyse(data["block_entanglement"], data["weights"], cuts, layouts, grams, norm, bin_size)


def write_spectra(data, path, Ly, bin_size, es_dir):
    """The spectra of one observables file as es_*.npz files for plot_entanglement_spectrum.py: es_<run>_<kind>.npz
    for the trial, mixed and extrapolated means and es_<run>_final_<kind>.npz for the last block."""
    found = entanglement(data, bin_size)
    n_sites = int(np.shape(data["h1"])[-1])
    u = np.asarray(data["u"], dtype=float)
    common = dict(Ly=Ly, n_total=int(sum(data["nelec"])), n_sites=n_sites, U=float(u if u.ndim == 0 else u.mean()),
                  energy=float(np.sum(data["energies"] * data["weights"]) / np.sum(data["weights"])))
    stem = Path(path).name.removesuffix("_observables.npz").removesuffix(".npz")
    es_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for which, key in (("", "spectra"), ("final_", "final")):
        for kind in ent.KINDS:
            if which and kind == "trial":
                continue
            spectra = {c: r[key] for c, r in found.items()}
            arrays = ent.es_arrays(spectra, kind, symm=f"CPMC {which.replace('_', ' ')}{kind}", **common)
            target = es_dir / f"es_{stem}_{which}{kind}.npz"
            np.savez(target, **arrays)
            written.append(target)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--Ly", type=int, required=True, help="the cylinder's circumference")
    parser.add_argument("--bin", type=int, default=10, help="blocks per bin of the error")
    parser.add_argument("--csv", type=Path, default=None, help="also write the table here")
    parser.add_argument("--es-dir", type=Path, default=None,
                        help="write the entanglement spectra (trial, mixed, extrapolated; mean and final population) "
                             "as es_<run>_<kind>.npz here, for plot_entanglement_spectrum.py")
    args = parser.parse_args(argv)
    rows = []
    for path in args.files:
        data = load(path)
        summary = summarize(data, args.Ly, args.bin)
        if args.es_dir is not None and "entanglement" in data:
            for target in write_spectra(data, path, args.Ly, args.bin, args.es_dir):
                print(f"wrote {target}")
        row = {"file": path.name}
        for key, (mean, error) in summary.items():
            row[key], row[f"{key}_err"] = float(np.real(mean)), float(np.real(error))
        rows.append(row)
        print(path.name)
        for key, (mean, error) in summary.items():
            print(f"  {key:32s} {float(np.real(mean)): .6f} +/- {float(np.real(error)):.6f}")
    if args.csv is not None:
        keys = sorted({k for row in rows for k in row}, key=lambda k: (k != "file", k))
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
