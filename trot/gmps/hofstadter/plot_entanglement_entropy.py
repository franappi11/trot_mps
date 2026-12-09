"""Topological entanglement entropy from cylinder_pumping.py results, as Fig. 6 of arXiv:2510.19907.

The von Neumann entropy at a centre cut of cylinders of several circumferences Ly is fitted to S = alpha Ly - gamma.
Expected gamma: 0 in the IQH, ln(sqrt 2) = 0.347 in the chiral spin liquid. The paper finds 0.421 with YC3, 5 and 7
(0.372 with YC3 and 5 only).

Inputs:
- free_*.npz: exact U = 0 (S_even, S_odd).
- gs_*.npz: DMRG. S at the cut after each bond-dimension step, with the discarded weight of that step. S is
  extrapolated to zero discarded weight, linear over the last two steps and quadratic over the last three, as the
  paper does with its last sweeps.

Runs are grouped by U (all free files form the U = 0 group). Use one cut parity throughout: even = Lx/2 rings on the
left (an even number of sites for odd Ly), odd = one ring more. In the CSL the odd cut carries a spin-1/2 and has a
larger S. Writes a PNG and a CSV in plots/ and prints the fits.

    python plot_entanglement_entropy.py .../YC3x40/gs_YC3x40_U15_ky.npz .../YC5x40/gs_YC5x40_U15_ky.npz \
        .../YC3x40/free_YC3x40.npz .../YC5x40/free_YC5x40.npz --parity even
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # one per U group: the first three slots of the validated palette
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def entropy_of(path, parity):
    """(U, Ly, S, S_lin, S_quad, note) of one file; S_lin/S_quad extrapolated in the discarded weight (gs files)."""
    d = np.load(path)
    Ly = int(d["Ly"])
    if path.name.startswith("free_"):
        s = float(d[f"S_{parity}"])
        return 0.0, Ly, s, s, s, "exact U=0"
    steps = [str(x) for x in d["step"]]
    S, dw = np.asarray(d[f"S_{parity}"], float), np.asarray(d["discarded"], float)
    keep = [i for i, st in enumerate(steps) if (st.startswith("M") or st == "converged") and np.isfinite(S[i])]
    if not keep:
        raise SystemExit(f"{path}: no entropies recorded (a gs run from before 2026-11-11?)")
    s_last = S[keep[-1]]
    x, y = dw[keep], S[keep]
    s_lin = np.polyval(np.polyfit(x[-2:], y[-2:], 1), 0.0) if len(keep) >= 2 and np.ptp(x[-2:]) > 0 else s_last
    s_quad = np.polyval(np.polyfit(x[-3:], y[-3:], 2), 0.0) if len(keep) >= 3 and np.ptp(x[-3:]) > 0 else s_lin
    return float(d["U"]), Ly, s_last, float(s_lin), float(s_quad), f"DMRG, last DW {dw[keep[-1]]:.1e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+", help="gs_*.npz and/or free_*.npz")
    parser.add_argument("--parity", choices=["even", "odd"], default="even")
    parser.add_argument("--use", choices=["last", "lin", "quad"], default="lin",
                        help="which DMRG value enters the fit: last step, or extrapolated (linear / quadratic)")
    parser.add_argument("--out", type=Path, default=None, help="PNG (default plots/tee_<parity>.png)")
    args = parser.parse_args()
    out = args.out or HERE / "plots" / f"tee_{args.parity}.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = [entropy_of(p, args.parity) for p in args.files]
    csv = ["U,Ly,S_last,S_lin,S_quad,note"]
    groups = {}
    for U, Ly, s, sl, sq, note in rows:
        csv.append(f"{U:g},{Ly},{s:.8f},{sl:.8f},{sq:.8f},{note}")
        print(f"U = {U:g}, Ly = {Ly}: S = {s:.6f} (extrapolated: linear {sl:.6f}, quadratic {sq:.6f}; {note})")
        groups.setdefault(U, []).append((Ly, {"last": s, "lin": sl, "quad": sq}[args.use]))

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for color, (U, pts) in zip(COLORS, sorted(groups.items())):
        pts.sort()
        Lys, S = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts])
        a.plot(Lys, S, "o", color=color, ms=7, mec="white", mew=1.2, label=f"U = {U:g}")
        b.plot(1 / Lys, S / Lys, "o", color=color, ms=7, mec="white", mew=1.2)
        if len(pts) >= 2:
            alpha, intercept = np.polyfit(Lys, S, 1)
            gamma = -intercept
            print(f"U = {U:g} ({args.parity} cut, {args.use}): S = {alpha:.4f} Ly - gamma, gamma = {gamma:.4f} "
                  f"(from Ly = {', '.join(str(int(x)) for x in Lys)}); ln sqrt2 = {0.5 * np.log(2):.4f}")
            xs = np.linspace(0, Lys.max() * 1.05, 50)
            a.plot(xs, alpha * xs + intercept, color=color, lw=1.2, alpha=0.6)
            a.annotate(rf"$\gamma = {gamma:.3f}$", (0, intercept), xytext=(6, 0), textcoords="offset points",
                       va="center", fontsize=8, color=INK)
            ix = np.linspace(1e-3, 1 / Lys.min() * 1.05, 50)
            b.plot(ix, alpha - gamma * ix, color=color, lw=1.2, alpha=0.6)
    a.axhline(0, color=MUTED, lw=1)
    a.set_xlabel(r"$L_y$")
    a.set_ylabel(r"$S$")
    a.legend(frameon=False, fontsize=8)
    b.set_xlabel(r"$1/L_y$")
    b.set_ylabel(r"$S/L_y$")
    for ax in (a, b):
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(rf"Entanglement entropy at the {args.parity} centre cut: $S = \alpha L_y - \gamma$", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    out.with_suffix(".csv").write_text("\n".join(csv) + "\n")
    print(f"saved {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
