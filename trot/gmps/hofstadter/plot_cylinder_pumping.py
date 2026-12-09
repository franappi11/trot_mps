"""Plot the results of cylinder_pumping.py as in Fig. 7 of arXiv:2510.19907: charge and spin pumped into the left half
of the cylinder while the flux goes from 0 to 2 pi.

One column per U. Rows:
- the charge-flux runs, Delta Q_L (the SZ run and the SU(2) run, whichever exist);
- the spin-flux run, Delta S^z_L;
- where it went: the change per ring between the first and the last flux done.
The exact U = 0 adiabatic curves (thin, light, no markers) are the reference: Delta Q_L = 2 and Delta S^z_L = 1 in the
quantum Hall phase. Also writes the plotted numbers to a CSV next to the PNG and prints the pumped totals.

    python plot_cylinder_pumping.py /mnt/ceph/users/fnappi/hofstadter_cylinder/YC3x40
    python plot_cylinder_pumping.py /mnt/ceph/users/fnappi/hofstadter_cylinder/YC5x40 --U 8 15
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
# (kind, file suffix, legend name, colour): slots of the validated categorical palette, the K_y runs in violet
RUNS = [("charge", "", "SZ", "#eb6834"), ("charge", "_su2", "SU(2)", "#1baf7a"), ("charge", "_ky", "K_y", "#6250d6"),
        ("spin", "", "SZ", "#2a78d6"), ("spin", "_ky", "K_y", "#6250d6")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
LINE = dict(lw=2, marker="o", ms=6, mec="white", mew=1.2, solid_capstyle="round", solid_joinstyle="round")


def cycle_curves(run, index):
    """The 2pi cycle of a flux run, after any pre-threading: x = flux threaded since the cycle start (units of 2pi),
    y = the DMRG change of Q_L (index 0) or S^z_L (index 1), and the exact U = 0 adiabatic curve (x_free, y_free).
    None if the cycle has not started. Also used by plot_phase_summary.py."""
    c0 = int(run["cycle0"]) if "cycle0" in run else 0
    if len(run["phis"]) <= c0:
        return None
    x = (run["phis"][c0:] - run["phis"][c0]) / (2 * np.pi)
    y = (run["Q_L"] if index == 0 else run["Sz_L"])[c0:]
    x_free = (run["all_phis"][c0:] - run["all_phis"][c0]) / (2 * np.pi)
    y_free = run["free_adiabatic"][c0:, index] - run["free_adiabatic"][c0, index]
    return x, y - y[0], x_free, y_free


def load(folder, label, U, kind, suffix, path_tag=""):
    path = folder / f"flux_{label}_U{U:g}_{kind}{suffix}{path_tag}.npz"
    return np.load(path) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the cylinder's output folder, e.g. .../hofstadter_cylinder/YC3x40")
    parser.add_argument("--U", type=float, nargs="+", default=[8, 15])
    parser.add_argument("--out", type=Path, default=None, help="PNG (default plots/pumping_<cylinder><tag>.png)")
    parser.add_argument("--path-tag", default="", help="flux-path variant of cylinder_pumping.py, e.g. _s-0.25, "
                                                         "_s-0.25_n32x2 or _s-0.5_follow (the end of the flux file "
                                                         "names)")
    args = parser.parse_args()
    label = args.folder.name
    out = args.out or HERE / "plots" / f"pumping_{label}{args.path_tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, len(args.U), figsize=(4.2 * len(args.U), 8.0), squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1, 0.9]})
    csv = ["U,kind,symmetry,phi_over_2pi,delta_Q_L,delta_Sz_L,energy,discarded_weight"]
    shown = set()
    for col, U in enumerate(args.U):
        for kind, suffix, symm, color in RUNS:
            row, index = (0, 0) if kind == "charge" else (1, 1)
            ax = axes[row, col]
            run = load(args.folder, label, U, kind, suffix, args.path_tag)
            if run is None:
                continue
            shown.add((kind, symm))
            c0 = int(run["cycle0"]) if "cycle0" in run else 0  # start of the 2pi cycle (after any pre-threading)
            if len(run["phis"]) <= c0:
                continue
            free = run["free_adiabatic"][c0:, index] - run["free_adiabatic"][c0, index]
            ax.plot((run["all_phis"][c0:] - run["all_phis"][c0]) / (2 * np.pi), free, color=color, lw=1.2, alpha=0.45)
            x = (run["phis"][c0:] - run["phis"][c0]) / (2 * np.pi)  # flux threaded since the cycle start
            q, s = run["Q_L"][c0:] - run["Q_L"][c0], run["Sz_L"][c0:] - run["Sz_L"][c0]
            y = q if index == 0 else s
            ax.plot(x, y, color=color, **LINE)
            ax.annotate(f"{y[-1]:+.2f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
            for k in range(len(x)):
                csv.append(f"{U:g},{kind},{symm},{x[k]:.6f},{q[k]:.6f},{s[k]:.6f},{run['energies'][c0 + k]:.10f},"
                           f"{run['discarded'][c0 + k]:.2e}")
            print(f"U = {U:g} {kind} flux ({symm}{args.path_tag}): {len(x) - 1} of {len(run['all_phis']) - 1 - c0} "
                  f"cycle steps done, Delta Q_L = {q[-1]:+.4f}, Delta S^z_L = {s[-1]:+.4f} "
                  f"(U=0: {run['free_adiabatic'][-1, 0] - run['free_adiabatic'][c0, 0]:+.4f}, "
                  f"{run['free_adiabatic'][-1, 1] - run['free_adiabatic'][c0, 1]:+.4f}); "
                  f"E range {np.ptp(run['energies']):.2e}, max discarded {run['discarded'].max():.1e}")
            if "flags" in run and len(run["flags"]) > 1:  # cylinder_pumping.py's level-crossing checks
                names = {1: "DROP", 2: "RELAX", 4: "JUMP", 8: "OVERLAP", 16: "SPINON", 32: "FOLLOW"}
                phi_all = run["phis"] / (2 * np.pi)
                bad = [f"{phi_all[k]:.4f} ({'+'.join(v for b, v in names.items() if f & b)})"
                       for k, f in enumerate(run["flags"]) if f]
                print(f"    min |<previous|this>| = {np.nanmin(run['overlap'][1:]):.4f}; flagged steps: "
                      f"{', '.join(bad) if bad else 'none (adiabatic path)'}")
            if "n_proj" in run and run["n_proj"].any():  # --follow: how far above the projected branches it ran
                gap = run["energies"] - run["e_low"]
                print(f"    --follow: {int(run['redo'].sum())} redos, lower branches projected at "
                      f"{int((run['n_proj'] > 0).sum())} steps, max E - E_low = {np.nanmax(gap):.4f}")

            Ly, Lx = int(run["Ly"]), int(run["Lx"])  # where it went: change per ring, last flux minus first
            n = run["n_up"] + run["n_dn"] if kind == "charge" else 0.5 * (run["n_up"] - run["n_dn"])
            per_ring = n.reshape(len(n), Lx, Ly).sum(axis=2)
            axes[2, col].plot(np.arange(Lx), per_ring[-1] - per_ring[c0], color=color, lw=2, marker="o", ms=4,
                              mec="white", mew=0.8)
            axes[2, col].axvline(Lx / 2 - 0.5, color=MUTED, lw=1)
        for row, ylabel in enumerate((r"$\Delta Q_L\ (e)$", r"$\Delta S^z_L\ (\hbar)$")):
            ax = axes[row, col]
            if not ax.lines:
                ax.text(0.5, 0.5, "no run yet", transform=ax.transAxes, ha="center", color=MUTED)
            ax.set_xlim(0, 1)
            ax.set_ylabel(ylabel)
            ax.set_xlabel(r"$\Phi / 2\pi$")
        axes[0, col].set_title(rf"$U = {U:g}\,t$, {label}", fontsize=10)
        axes[2, col].set_xlabel("ring $x$")
        axes[2, col].set_ylabel(r"change per ring, $\Phi_{\rm last} - 0$")

    for ax in axes.ravel():
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles = []
    for kind, _, symm, color in RUNS:
        if (kind, symm) in shown:
            handles.append(Line2D([], [], color=color, **LINE, label=f"DMRG {symm}, {kind} flux"))
            handles.append(Line2D([], [], color=color, lw=1.2, alpha=0.45, label=f"U = 0 exact, {kind} flux"))
    if handles:
        axes[0, 0].legend(handles=handles, frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(r"$\pi/2$-flux Hofstadter-Hubbard cylinder: pumping into the left half", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    out.with_suffix(".csv").write_text("\n".join(csv) + "\n")
    print(f"saved {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
