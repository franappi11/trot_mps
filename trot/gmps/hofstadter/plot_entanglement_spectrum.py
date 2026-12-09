"""Plot entanglement spectra from cylinder_pumping.py --stage es, in the spirit of Fig. 4 of arXiv:2510.19907.

One row per cut (the paper's even and odd cuts), one column per charge sector Delta N of the left block (relative to
one electron per site). Each panel shows the lowest levels eps = -ln lambda^2 against the left block's momentum K_y
(--ky runs; folded to -Ly/2 .. Ly/2, units of 2pi/Ly) or against 2 S^z (SZ runs, which have no momentum). Colour is
|2 S^z|: 0, 1, 2+. The levels are also printed per sector with degeneracies within --tol, so you can check the
countings: chiral modes 1, 1, 2, 3, 5 (CSL), spinful IQH 1, 2, 5, 10.

    python plot_entanglement_spectrum.py /mnt/ceph/users/fnappi/hofstadter_cylinder/YC3x40/es_YC3x40_U15_ky.npz
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SPIN_COLOR = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a"}  # |2 S^z| = 0, 1, >=2: the first three palette slots
MUTED, GRID = "#52514e", "#e6e5e0"


def cut_levels(d, ell, n_levels):
    """The lowest n_levels of the cut after ell rings: eps, dN, 2S^z (s) and K_y folded to -Ly/2 .. Ly/2 (k; -1 for
    SZ runs, which have no momentum). Also used by plot_phase_summary.py."""
    Ly = int(d["Ly"])
    keep = np.argsort(d[f"eps_{ell}"])[:n_levels]
    k = d[f"K_{ell}"][keep]
    k = np.where(k > Ly // 2, k - Ly, k)
    return dict(eps=d[f"eps_{ell}"][keep], dN=d[f"dN_{ell}"][keep], s=d[f"twoS_{ell}"][keep], k=k)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", type=Path, help="es_<cylinder>_U<U>[_ky].npz")
    parser.add_argument("--levels", type=int, default=50, help="lowest levels per cut (the paper shows 50)")
    parser.add_argument("--tol", type=float, default=0.05, help="levels closer than this count as degenerate")
    parser.add_argument("--out", type=Path, default=None, help="PNG (default plots/<npz name>.png)")
    args = parser.parse_args()
    d = np.load(args.npz)
    out = args.out or HERE / "plots" / f"{args.npz.stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Ly, cuts = int(d["Ly"]), [int(c) for c in d["cuts"]]
    has_k = bool((d[f"K_{cuts[0]}"] >= 0).all())

    data = {}
    for ell in cuts:
        data[ell] = cut_levels(d, ell, args.levels)
    sectors = sorted({int(x) for v in data.values() for x in v["dN"]}, key=lambda x: (abs(x), x))[:5]
    sectors.sort()

    fig, axes = plt.subplots(len(cuts), len(sectors), figsize=(2.6 * len(sectors) + 0.6, 3.0 * len(cuts)),
                             squeeze=False, sharey=True)
    for r, ell in enumerate(cuts):
        v = data[ell]
        print(f"cut after {ell} rings ({'even' if ell % 2 == 0 else 'odd'}), S_vN = {float(d[f'entropy_{ell}']):.5f}")
        for c, dn in enumerate(sectors):
            ax = axes[r, c]
            sel = v["dN"] == dn
            x = v["k"][sel] if has_k else v["s"][sel]
            for mag, color in SPIN_COLOR.items():
                m = sel.copy()
                m[sel] = np.minimum(np.abs(v["s"][sel]), 2) == mag
                xs = v["k"][m] if has_k else v["s"][m]
                ax.scatter(xs, v["eps"][m], s=36, color=color, edgecolors="white", linewidths=1.0, zorder=3)
            ax.set_title(rf"$\Delta N = {dn:+d}$, cut {ell}", fontsize=9)
            ax.set_xlabel(r"$K_y\ (2\pi/L_y)$" if has_k else r"$2S^z_L$")
            if has_k:
                ax.set_xticks(range(-(Ly // 2), Ly // 2 + 1))
            if c == 0:
                ax.set_ylabel(r"$\varepsilon = -\ln \lambda^2$")
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            # degeneracy counting per (2 S^z, K) column of this sector, lowest first
            groups = {}
            for e, s, k in zip(v["eps"][sel], v["s"][sel], v["k"][sel]):
                groups.setdefault((int(s), int(k)), []).append(float(e))
            for (s, k), es in sorted(groups.items(), key=lambda kv: min(kv[1])):
                es.sort()
                clusters, start = [], 0
                for i in range(1, len(es) + 1):
                    if i == len(es) or es[i] - es[i - 1] > args.tol:
                        clusters.append((es[start], i - start))
                        start = i
                print(f"  dN {dn:+d}, 2Sz {s:+d}" + (f", K {k:+d}" if has_k else "") + ": "
                      + ", ".join(f"{e:.3f} (x{n})" for e, n in clusters))
            if not x.size:
                ax.text(0.5, 0.5, "none in the lowest levels", transform=ax.transAxes, ha="center", color=MUTED,
                        fontsize=8)
    axes[0, -1].legend(handles=[Line2D([], [], marker="o", ls="none", ms=6, color=col, mec="white",
                                       label=rf"$|2S^z_L| = {m}{'+' if m == 2 else ''}$")
                                for m, col in SPIN_COLOR.items()], frameon=False, fontsize=7)
    fig.suptitle(f"Entanglement spectrum, {args.npz.stem} (U = {float(d['U']):g}, {str(d['symm'])})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
