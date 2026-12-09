"""The two phases of the pi/2-flux Hofstadter-Hubbard cylinder side by side, with the two diagnostics of
arXiv:2510.19907: flux threading (Fig. 7, charge and spin pumped into the left half over a 2pi cycle) and the
entanglement spectrum (Fig. 4, even and odd cuts).

One row per U (8: quantum Hall, 15: chiral spin liquid), four columns: charge pump, spin pump, entanglement spectrum
at the even cut, at the odd cut. Expected:
- quantum Hall: charge 2 and spin 1; the even and odd spectra alike up to relabelling N;
- chiral spin liquid: charge 0 and spin 1; even cut a singlet then a triplet, odd cut doublets.
The thin light curves are the exact U = 0 (free-fermion, quantum Hall) pumping, as a reference in both rows.

Give the cylinder's folder and the result files to show (flux_*.npz from cylinder_pumping.py --stage flux, es_*.npz
from --stage es). U and the kind of flux are read from each file, one file per panel:

    python plot_phase_summary.py /mnt/ceph/users/fnappi/hofstadter_cylinder/YC3x40 \
        flux_YC3x40_U8_charge_ky_s-0.25.npz flux_YC3x40_U8_spin_ky.npz es_YC3x40_U8_ky.npz \
        flux_YC3x40_U15_charge_ky.npz flux_YC3x40_U15_spin_ky_s-0.5_follow.npz es_YC3x40_U15_ky.npz

By default the pumping is drawn against the flux threaded since the start of the 2pi cycle, measured from that start,
with the U = 0 curve along the same path. --absolute draws it against the flux itself, measured from zero flux: a run
with a centred cycle (pre-threaded to -pi/2 or -pi first) then lies on the same curve as one started at zero flux.

A pumping curve stops before the first step in which its own quantity jumps by more than --jump: a level crossing to
another branch (the run's flags say more). The panel then says where. A run still going is drawn as far as it got.
Writes plots/phases_<cylinder>.png and, next to it, a CSV of the pumping curves.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_cylinder_pumping import cycle_curves
from plot_entanglement_spectrum import cut_levels

HERE = Path(__file__).resolve().parent
KIND_COLOR = {"charge": "#eb6834", "spin": "#2a78d6"}  # as in plot_cylinder_pumping.py
# entanglement levels: colour = charge sector of the left block (the first three palette slots, which stay apart in a
# scatter for every colour-vision type), grey for |dN| >= 2; marker = |2 S^z|
DN_COLOR = {0: "#2a78d6", -1: "#eb6834", 1: "#1baf7a"}
OTHER = "#9b9a94"
MARKER = {0: "o", 1: "^", 2: "s"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
SYMM = {"SZ": "SZ", "SU2": "SU(2)", "SAny": "K_y"}
PHASE = {8.0: "quantum Hall", 15.0: "chiral spin liquid"}
YLIM = {"charge": (-0.25, 2.35), "spin": (-0.15, 1.2)}  # the same per column, so the two phases compare directly


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def pump_panel(ax, path, run, kind, jump, csv, absolute=False):
    index = 0 if kind == "charge" else 1
    color = KIND_COLOR[kind]
    if absolute:  # against the flux itself, from zero flux: every run of a cylinder and U on the same curve
        x, x_free = run["phis"] / (2 * np.pi), run["all_phis"] / (2 * np.pi)
        y = (run["Q_L"] if index == 0 else run["Sz_L"]) - (run["Q_L"] if index == 0 else run["Sz_L"])[0]
        y_free = run["free_adiabatic"][:, index] - run["free_adiabatic"][0, index]
    else:  # against the flux threaded since the start of the 2pi cycle
        curves = cycle_curves(run, index)
        if curves is None:
            ax.text(0.5, 0.5, "pre-threading, cycle not started", transform=ax.transAxes, ha="center", color=MUTED)
            return
        x, y, x_free, y_free = curves
    ax.plot(x_free, y_free, color=color, lw=1.2, alpha=0.4)
    big = np.flatnonzero(np.abs(np.diff(y)) > jump)
    n = int(big[0]) + 1 if big.size else len(x)  # the points before the first jump
    ax.plot(x[:n], y[:n], color=color, lw=2, marker="o", ms=5, mec="white", mew=1.0, solid_capstyle="round")
    ax.annotate(f"{y[n - 1]:+.2f}", (x[n - 1], y[n - 1]), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=8, color=INK)
    symm = str(run["symm"]) if "symm" in run else "SZ"
    tag = path.stem.split(f"_{kind}", 1)[1]  # e.g. _ky_s-0.5_follow
    note = f"DMRG {SYMM.get(symm, symm)}" + (", followed branch" if "follow" in tag else "")
    if n < len(x):
        note += f"\nlevel crossing at {x[n]:.3g} x 2pi: stopped"
    elif len(run["phis"]) < len(run["all_phis"]):
        note += f"\nrunning: {len(run['phis']) - 1} of {len(run['all_phis']) - 1} steps"
    ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", fontsize=7.5, color=MUTED)
    if absolute:
        ax.set_xlim(float(x_free.min()), float(x_free.max()))
    for k in range(n):
        csv.append(f"{float(run['U']):g},{kind},{path.name},{x[k]:.6f},{y[k]:.6f}")
    # x and x_free are the same flux grid, so y_free[k] is the U=0 value at x[k]
    print(f"U = {float(run['U']):g} {kind}: {path.name}, {n - 1} steps shown of {len(x) - 1} done, "
          f"Delta = {y[n - 1]:+.4f} at {x[n - 1]:.4f} x 2pi (U=0: {y_free[n - 1]:+.4f})")


def es_panels(axes, path, d, n_levels):
    Ly = int(d["Ly"])
    cuts = [int(c) for c in d["cuts"]][:2]
    levels = [cut_levels(d, ell, n_levels) for ell in cuts]
    top = max(float(v["eps"].max()) for v in levels) + 0.4
    for ax, ell, v in zip(axes, cuts, levels):
        has_k = bool((d[f"K_{ell}"] >= 0).all())
        # within one K_y, a multiplet's 2S^z members are drawn slightly apart so its degeneracy can be counted
        x = v["k"] + 0.09 * v["s"] if has_k else v["s"]
        for dn in sorted(set(v["dN"].tolist())):
            for mag, marker in MARKER.items():
                sel = (v["dN"] == dn) & (np.minimum(np.abs(v["s"]), 2) == mag)
                if sel.any():
                    ax.scatter(x[sel], v["eps"][sel], s=34, marker=marker, color=DN_COLOR.get(int(dn), OTHER),
                               edgecolors="white", linewidths=0.8, zorder=3)
        parity = "even" if ell % 2 == 0 else "odd"
        ax.set_title(f"entanglement spectrum, {parity} cut ({ell} rings)", fontsize=9)
        ax.text(0.03, 0.97, f"S = {float(d[f'entropy_{ell}']):.3f}", transform=ax.transAxes, va="top", fontsize=7.5,
                color=MUTED)
        ax.set_ylim(min(0.0, float(v["eps"].min()) - 0.2), top)
        if has_k:
            ax.set_xticks(range(-(Ly // 2), Ly // 2 + 1))
            ax.set_xlabel(r"$K_y\ (2\pi/L_y)$")
        else:
            ax.set_xlabel(r"$2S^z_L$")
        ax.set_ylabel(r"$\varepsilon = -\ln\lambda^2$")
        print(f"U = {float(d['U']):g} {parity} cut: {path.name}, S = {float(d[f'entropy_{ell}']):.4f}, lowest "
              + ", ".join(f"{e:.3f} (dN {n:+d}, 2Sz {s:+d})" for e, n, s in
                          zip(v["eps"][:6], v["dN"][:6].astype(int), v["s"][:6].astype(int))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the cylinder's folder, e.g. .../hofstadter_cylinder/YC3x40")
    parser.add_argument("files", nargs="+", help="flux_*.npz and es_*.npz in that folder")
    parser.add_argument("--levels", type=int, default=40, help="lowest entanglement levels per cut")
    parser.add_argument("--jump", type=float, default=0.3,
                        help="a step larger than this in the plotted quantity ends the curve (a level crossing)")
    parser.add_argument("--absolute", action="store_true",
                        help="pumping against the flux itself, changes measured from zero flux (default: against the "
                             "flux threaded since the start of the 2pi cycle). Runs with different starts then lie on "
                             "the same curve")
    parser.add_argument("--out", type=Path, default=None, help="PNG (default plots/phases_<cylinder>.png)")
    args = parser.parse_args()
    label = args.folder.name
    out = args.out or HERE / "plots" / f"phases_{label}.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    flux, es = {}, {}
    for name in args.files:
        path = args.folder / name
        d = np.load(path)
        if path.name.startswith("flux_"):
            flux[(float(d["U"]), str(d["kind"]))] = (path, d)
        elif path.name.startswith("es_"):
            es[float(d["U"])] = (path, d)
        else:
            raise SystemExit(f"{name}: expected a flux_*.npz or an es_*.npz file")
    Us = sorted({U for U, _ in flux} | set(es))

    fig, axes = plt.subplots(len(Us), 4, figsize=(16, 3.5 * len(Us) + 0.7), squeeze=False)
    csv = ["U,kind,file,phi_over_2pi,delta"]
    for r, U in enumerate(Us):
        for c, kind in enumerate(("charge", "spin")):
            ax = axes[r, c]
            if not args.absolute:  # set first: a run drawn against the absolute flux sets its own range
                ax.set_xlim(0, 1)
                ax.set_ylim(*YLIM[kind])
            if (U, kind) in flux:
                pump_panel(ax, *flux[(U, kind)], kind, args.jump, csv, absolute=args.absolute)
            else:
                ax.text(0.5, 0.5, "no run yet", transform=ax.transAxes, ha="center", va="center", color=MUTED)
            ax.set_xlabel(r"flux $\Phi / 2\pi$" if args.absolute else r"flux threaded since the cycle start, "
                                                                      r"$\Phi / 2\pi$")
            ax.set_ylabel(r"$\Delta Q_L\ (e)$" if kind == "charge" else r"$\Delta S^z_L\ (\hbar)$")
            ax.set_title(f"U = {U:g} ({PHASE.get(U, 'U = ' + format(U, 'g'))}): {kind} pump" if c == 0
                         else f"{kind} pump", fontsize=9)
        if U in es:
            es_panels(axes[r, 2:], *es[U], args.levels)
        else:
            for ax in axes[r, 2:]:
                ax.text(0.5, 0.5, "no spectrum yet", transform=ax.transAxes, ha="center", va="center", color=MUTED)
        for ax in axes[r]:
            style(ax)

    pump_legend = [Line2D([], [], color=INK, lw=2, marker="o", ms=5, mec="white", label="DMRG"),
                   Line2D([], [], color=INK, lw=1.2, alpha=0.4, label="U = 0 exact")]
    axes[0, 0].legend(handles=pump_legend, frameon=False, fontsize=7, loc="center left")
    es_legend = [Line2D([], [], ls="none", marker="o", ms=6, color=col, mec="white", label=rf"$\Delta N = {dn:+d}$")
                 for dn, col in sorted(DN_COLOR.items())]
    es_legend += [Line2D([], [], ls="none", marker="o", ms=6, color=OTHER, mec="white", label=r"$|\Delta N| \geq 2$")]
    es_legend += [Line2D([], [], ls="none", marker=mk, ms=6, color=MUTED, mec="white",
                         label=rf"$|2S^z_L| = {m}{'+' if m == 2 else ''}$") for m, mk in MARKER.items()]
    axes[0, 3].legend(handles=es_legend, frameon=False, fontsize=7, loc="upper right", ncol=2)
    fig.suptitle(rf"{label}: $\pi/2$ flux per triangle, one electron per site. Flux threading and entanglement "
                 rf"spectrum in the two phases", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    out.with_suffix(".csv").write_text("\n".join(csv) + "\n")
    print(f"saved {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
