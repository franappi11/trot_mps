"""Charge and spin densities per site of MPS states of the Hofstadter-Hubbard cylinders, collected into one npz and
one CSV for plotting elsewhere.

Each state is LABEL=PATH, PATH either
- a trot trial file (hofstadter_cylinder_trial.py, trial_files.save_trial_file): <n_i,up>, <n_i,dn> from its stored
  spin_density (or the one_body diagonal); with the MPS also the double occupancy <n_i,up n_i,dn> (parton_trial.
  site_densities; --no-double skips it, which avoids reading the tensors: a bond-2048 YC3x40 file holds ~30 GB);
- a cylinder_pumping.py ground-state npz (gs_<name>.npz: n_up, n_dn of the converged state, no double occupancy), e.g.
  the YC5x40 SU(2) states at 1000 multiplets, which have no trial file; or the npz hofstadter_cylinder_trial.py
  --su2-mps STATE --su2-densities NPZ writes for such a state: the same keys plus its double occupancy.

Per site i (index x * Ly + y): n_up, n_dn, the charge n = n_up + n_dn, the spin density S^z = (n_up - n_dn) / 2, the
double occupancy D and the local moment <(S^z_i)^2> = (n - 2 D) / 4 (NaN without D). The ground states here have
S^z_total = 0 and are (near) singlets, so S^z_i is zero up to the states' accuracy (SU(2) states exactly); the charge
density carries the edge charge (Delta n = 1/2 in the IQH, 0 in the CSL). The summary printed per state: N, the
largest |S^z_i|, the left-half excess charge and S^z (hofstadter_observables.left_half_excess) and the mean D.

    python state_densities.py --state yc3_U15_D100=trials/yc3x40_U15_su2D100.npz \\
        --state yc5_U15_exact=.../YC5x40/gs_YC5x40_U15_su2.npz --out results/densities.npz --csv results/densities.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent))  # hofstadter_observables, parton_trial, next to this script

from hofstadter_observables import left_half_excess  # noqa: E402
from parton_trial import site_densities  # noqa: E402

from trot.gmps.trial_files import read_trial_file  # noqa: E402


def state_densities(path, double=True):
    """dict(n_up, n_dn, double (L,) or None, Lx, Ly, U, energy, kind) of a trial file or a cylinder_pumping gs npz."""
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        if "A0" not in files:  # cylinder_pumping.py's gs npz
            if "n_up" not in files:
                raise SystemExit(f"{path}: neither a trial file (A0, ...) nor a ground-state npz (n_up, n_dn)")
            n_up, n_dn = (np.asarray(data[k], dtype=float) for k in ("n_up", "n_dn"))
            if n_up.ndim != 1:
                raise SystemExit(f"{path}: n_up has shape {n_up.shape}, not one value per site (a flux file?)")
            double = np.asarray(data["double"], dtype=float) if "double" in files else None  # --su2-densities
            return dict(n_up=n_up, n_dn=n_dn, double=double, Lx=int(data["Lx"]), Ly=int(data["Ly"]),
                        U=float(data["U"]), energy=float(np.ravel(data["energy"])[-1]), kind="ground-state npz")
    trial = read_trial_file(path, tensors=double)
    expectations, meta = trial["expectations"], trial["meta"]
    if "spin_density" in expectations:
        n_up, n_dn = (np.asarray(x, dtype=float) for x in expectations["spin_density"])
    elif "one_body" in expectations:
        G = np.asarray(expectations["one_body"])
        n_up, n_dn = np.real(G[0].diagonal()), np.real(G[1].diagonal())
    else:
        n_up = n_dn = None
    densities = site_densities(trial["tensors"]) if double else None
    if n_up is None:
        if densities is None:
            raise SystemExit(f"{path}: no stored densities; drop --no-double to compute them from the MPS")
        n_up, n_dn = densities[0], densities[1]
    return dict(n_up=n_up, n_dn=n_dn, double=None if densities is None else densities[2], Lx=int(meta["Lx"]),
                Ly=int(meta["Ly"]), U=float(np.mean(trial["u"])), energy=trial["energy"], kind="trial file")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--state", action="append", required=True, metavar="LABEL=PATH",
                        help="one state (repeat): a trial file or a cylinder_pumping.py gs npz")
    parser.add_argument("--no-double", action="store_true",
                        help="skip the double occupancy (and the local moment): no MPS contraction, no tensors read")
    parser.add_argument("--out", type=Path, required=True, help="npz: labels, and <label>_<quantity> per state")
    parser.add_argument("--csv", type=Path, default=None, help="also one CSV row per (state, site)")
    args = parser.parse_args(argv)

    states = []
    for item in args.state:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            parser.error(f"--state takes LABEL=PATH, got {item!r}")
        states.append((label, Path(path)))
    if len({label for label, _ in states}) != len(states):
        parser.error("--state labels must be distinct")

    def save(arrays, rows):  # after every state: a time limit keeps the states already done
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, **arrays)
        if args.csv is not None:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with open(args.csv, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: (f"{v:.12g}" if isinstance(v, float) else v) for k, v in row.items()})

    arrays, rows, done = {}, [], []
    print(f"{'state':>18} {'kind':>17} {'U':>5} {'YC':>6} {'<H>':>14} {'N':>10} {'max|S^z|':>9} {'dQ left':>9} "
          f"{'dS^z left':>9} {'mean D':>8} {'seconds':>8}", flush=True)
    for label, path in states:
        start = time.perf_counter()
        s = state_densities(path, double=not args.no_double)
        Lx, Ly = s["Lx"], s["Ly"]
        n = s["n_up"] + s["n_dn"]
        sz = 0.5 * (s["n_up"] - s["n_dn"])
        double = np.full(Lx * Ly, np.nan) if s["double"] is None else np.asarray(s["double"], dtype=float)
        moment = 0.25 * (n - 2.0 * double)
        dq, dsz = left_half_excess(np.stack([s["n_up"], s["n_dn"]]), Lx, Ly)
        energy = np.nan if s["energy"] is None else float(s["energy"])
        print(f"{label:>18} {s['kind']:>17} {s['U']:5g} {Ly}x{Lx:<3} {energy:14.8f} {n.sum():10.6f} "
              f"{np.abs(sz).max():9.2e} {dq:+9.5f} {dsz:+9.5f} {np.nanmean(double):8.5f} "
              f"{time.perf_counter() - start:8.1f}", flush=True)
        for key, value in (("n_up", s["n_up"]), ("n_dn", s["n_dn"]), ("n", n), ("sz", sz), ("double", double),
                           ("sz2", moment)):
            arrays[f"{label}_{key}"] = np.asarray(value, dtype=float)
        arrays.update({f"{label}_Lx": Lx, f"{label}_Ly": Ly, f"{label}_U": s["U"], f"{label}_energy": energy,
                       f"{label}_source": str(path)})
        for i in range(Lx * Ly):
            rows.append(dict(state=label, U=s["U"], Ly=Ly, Lx=Lx, site=i, x=i // Ly, y=i % Ly, n_up=s["n_up"][i],
                             n_dn=s["n_dn"][i], n=n[i], sz=sz[i], double=double[i], sz2=moment[i]))
        done.append(label)
        arrays["labels"] = np.array(done)
        save(arrays, rows)
    print(f"saved {args.out}" + ("" if args.csv is None else f" and {args.csv} ({len(rows)} rows)"), flush=True)


if __name__ == "__main__":
    main()
