"""Charge and spin per ring (column x of the YC cylinder) along the flux cycle of cylinder_pumping.py: where the
pumped charge or S^z sits at every flux, and how fast it crosses the centre.

One column per flux file (cylinder_pumping.py --stage flux), three rows:
- DMRG: the change of each ring's charge (charge flux) or S^z (spin flux) since the start of the 2pi cycle, with the
  rings up the side and the flux along the bottom;
- the same for the exact U = 0 state followed adiabatically along the same flux path. It is recomputed here from the
  lattice and checked against the file's own U = 0 curve;
- the speed: the change of Q_L (or S^z_L, the left half) per unit of Phi/2pi in every step, DMRG and U = 0. Uniform
  pumping would be a flat line at the pumped total (2 for the quantum Hall charge, 1 for the spin).
Each map has its own colour scale, symmetric about zero (red: gained, blue: lost). The thin line is the centre cut,
the boundary of the left half. A K_y run's file holds ring totals only (its sites are momentum modes), so per-ring
numbers are what every run can give. A run still going is drawn as far as it got.

    python plot_ring_flow.py /mnt/ceph/users/fnappi/hofstadter_cylinder/YC3x40 \
        flux_YC3x40_U8_M2000_charge_ky_s-0.25_follow.npz flux_YC3x40_U8_M2000_spin_ky_follow.npz \
        flux_YC3x40_U15_M2000_charge_ky_follow.npz flux_YC3x40_U15_M2000_spin_ky_s-0.5_follow.npz

Writes plots/rings_<cylinder>.png (or --out) and, next to it, a CSV of the per-ring numbers. It also prints, at the
last flux done, how the change splits between the two edge regions and the bulk.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from gaussian_seed import densities, fill_orbitals
from plot_phase_summary import INK, KIND_COLOR, MUTED, PHASE, SYMM, style

HERE = Path(__file__).resolve().parent
# diverging: blue (lost) - neutral grey - red (gained), from the palette's blue and red arms
DIVERGING = LinearSegmentedColormap.from_list(
    "lost_gained", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f3b0af", "#e34948", "#8c1f1e"])
QUANTITY = {"charge": (r"$\Delta n_x$", r"$dQ_L\,/\,d(\Phi/2\pi)$"),
            "spin": (r"$\Delta S^z_x$", r"$dS^z_L\,/\,d(\Phi/2\pi)$")}


def hopping(Lx, Ly, phi, t=1.0):
    """The hopping matrix of cylinder_pumping.py (Divic gauge, flux phi through the cylinder): h[i, j] is the
    amplitude of c+_i c_j. A copy, since cylinder_pumping.py is a script; main() checks it against every file's own
    U = 0 curve."""
    site = lambda x, y: x * Ly + y % Ly
    h = np.zeros((Lx * Ly, Lx * Ly), complex)
    for x in range(Lx):
        for y in range(Ly):
            bonds = [(site(x, y), site(x, y + 1), np.pi * x, 1.0)]
            if x + 1 < Lx:
                bonds += [(site(x, y), site(x + 1, y), 0.0, 0.5),
                          (site(x, y), site(x + 1, y - 1), -np.pi * (x + 0.5), -0.5)]
            for i, j, a, dy in bonds:
                amp = -t * np.exp(1j * (a + phi * dy / Ly))
                h[j, i] += amp
                h[i, j] += np.conj(amp)
    return h


def free_rings(run):
    """(flux, spin, ring) particles per ring of the exact U = 0 state, followed adiabatically along the run's whole
    flux path as cylinder_pumping.free_pumping does: at every flux, the m levels with the most weight in the state of
    the flux before."""
    Lx, Ly = int(run["Lx"]), int(run["Ly"])
    m = Lx * Ly // 2
    ring = np.repeat(np.arange(Lx), Ly)
    signs = (1.0, 1.0) if str(run["kind"]) == "charge" else (1.0, -1.0)  # what (up, down) see, times phi
    out, previous = [], None
    for phi in run["all_phis"]:
        hs = [hopping(Lx, Ly, s * phi) for s in signs]
        if previous is None:  # zero flux: gapped at half filling (checked below through the U = 0 curve)
            Cs = [fill_orbitals(h, m, ring)[0] for h in hs]
        else:
            Cs = []
            for h, C_prev in zip(hs, previous):
                _, vecs = np.linalg.eigh(h)
                w = np.sum(np.abs(vecs.conj().T @ C_prev) ** 2, axis=1)  # weight of each level in the previous state
                Cs.append(vecs[:, np.argsort(-w)[:m]])
        previous = Cs
        out.append([densities(C).reshape(Lx, Ly).sum(axis=1) for C in Cs])
    return np.array(out)


def ring_map(ax, x, values, x_edges_all, Lx, label):
    """Heat map of values (flux, ring) at the fluxes x, cells one flux step wide, own symmetric colour scale."""
    dx = x_edges_all[1] - x_edges_all[0]
    v = max(float(np.abs(values).max()), 1e-3)
    mesh = ax.pcolormesh(np.append(x - dx / 2, x[-1] + dx / 2), np.arange(Lx + 1) - 0.5, values.T, shading="flat",
                         cmap=DIVERGING, vmin=-v, vmax=v, rasterized=True)
    ax.axhline(Lx / 2 - 0.5, color=INK, lw=0.8, alpha=0.5)
    cbar = ax.figure.colorbar(mesh, cax=ax.inset_axes([1.03, 0.0, 0.04, 1.0]))
    cbar.set_label(label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_visible(False)
    ax.set_ylim(-0.5, Lx - 0.5)
    ax.set_ylabel("ring $x$")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the cylinder's output folder, e.g. .../hofstadter_cylinder/YC3x40")
    parser.add_argument("files", nargs="+", help="flux_*.npz files in the folder, one column each")
    parser.add_argument("--out", type=Path, default=None, help="PNG (default plots/rings_<cylinder>.png)")
    args = parser.parse_args()
    out = args.out or HERE / "plots" / f"rings_{args.folder.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    n = len(args.files)
    fig, axes = plt.subplots(3, n, figsize=(4.4 * n, 9.6), squeeze=False, sharex="col",
                             gridspec_kw={"height_ratios": [1, 1, 0.7], "hspace": 0.35, "wspace": 0.55})
    csv = ["file,phi_over_2pi,ring,delta_charge,delta_Sz,delta_charge_U0,delta_Sz_U0"]
    for col, name in enumerate(args.files):
        run = np.load(args.folder / name)
        kind, U, Lx = str(run["kind"]), float(run["U"]), int(run["Lx"])
        index = 0 if kind == "charge" else 1
        color = KIND_COLOR[kind]
        c0 = int(run["cycle0"]) if "cycle0" in run else 0
        symm = str(run["symm"]) if "symm" in run else "SZ"
        bond = f", bond {int(run['bond'])}" if "bond" in run else ""
        tag = Path(name).stem.split(f"_{kind}", 1)[-1]

        free = free_rings(run)  # U = 0, the whole path
        f_q, f_s = free[:, 0] + free[:, 1], 0.5 * (free[:, 0] - free[:, 1])
        half = slice(0, Lx // 2)
        mismatch = float(np.abs(np.stack([f_q[:, half].sum(1), f_s[:, half].sum(1)], 1)
                                - run["free_adiabatic"]).max())
        ok_free = mismatch < 1e-6
        if not ok_free:
            print(f"WARNING {name}: the U = 0 recomputation differs from the file's U = 0 curve by {mismatch:.1e}; "
                  f"U = 0 map left out")

        x_all = run["all_phis"][c0:] / (2 * np.pi)  # the cycle, absolute flux
        x_lim = (x_all[0] - (x_all[1] - x_all[0]) / 2, x_all[-1] + (x_all[1] - x_all[0]) / 2)
        f_ring = (f_q if index == 0 else f_s)[c0:]
        f_ring = f_ring - f_ring[0]
        up = run["n_up"].reshape(len(run["n_up"]), Lx, -1).sum(axis=2)
        dn = run["n_dn"].reshape(len(run["n_dn"]), Lx, -1).sum(axis=2)
        d_q, d_s = (up + dn)[c0:], (0.5 * (up - dn))[c0:]  # empty if the cycle has not started
        done = len(d_q)
        if done:
            d_q, d_s = d_q - d_q[0], d_s - d_s[0]
        d_ring = d_q if index == 0 else d_s
        x = x_all[:done]
        steps = len(x_all) - 1

        # row 0: DMRG map
        ax = axes[0, col]
        phase = f" ({PHASE[U]})" if U in PHASE else ""
        detail = f", {tag.strip('_').replace('_', ' ')}" if tag.strip("_") else ""
        ax.set_title(f"U = {U:g}{phase}, {kind} flux\nDMRG {SYMM.get(symm, symm)}{bond}{detail}", fontsize=9,
                     color=INK)
        ax.set_ylim(-0.5, Lx - 0.5)
        if done:
            ring_map(ax, x, d_ring, x_all, Lx, QUANTITY[kind][0] + " since the cycle start")
        if done < len(x_all):
            ax.text((x[-1] + x_lim[1]) / 2 if done else np.mean(x_lim), Lx / 2,
                    f"running:\n{max(done - 1, 0)} of {steps}\nsteps" if done else "pre-threading,\ncycle not started",
                    ha="center", va="center", fontsize=8, color=MUTED)
        # row 1: U = 0 map
        ax = axes[1, col]
        ax.set_title("U = 0 exact, adiabatic", fontsize=9, color=INK)
        if ok_free:
            ring_map(ax, x_all, f_ring, x_all, Lx, QUANTITY[kind][0] + " since the cycle start")
        # row 2: speed of the pumping across the centre
        ax = axes[2, col]
        f_half = run["free_adiabatic"][c0:, index]
        mid_all = (x_all[1:] + x_all[:-1]) / 2
        ax.plot(mid_all, np.diff(f_half) / np.diff(x_all), color=color, lw=1.2, alpha=0.45, label="U = 0 exact")
        if done > 1:
            half_curve = (run["Q_L"] if index == 0 else run["Sz_L"])[c0:]
            speed = np.diff(half_curve) / np.diff(x)
            ax.plot((x[1:] + x[:-1]) / 2, speed, color=color, lw=2, marker="o", ms=5, mec="white", mew=1.0,
                    label="DMRG")
            if done == len(x_all):
                ax.axhline(half_curve[-1] - half_curve[0], color=MUTED, lw=1, ls=":", label="cycle average")
        ax.axhline(0.0, color=MUTED, lw=0.6)
        if "redo" in run and run["redo"][c0:].any():
            where = ", ".join(f"{v:.3f}" for v in run["phis"][c0:][run["redo"][c0:] > 0] / (2 * np.pi))
            ax.text(0.02, 0.97, f"followed branch: redone at {where}", transform=ax.transAxes, va="top", fontsize=7,
                    color=MUTED)
        ax.set_title("speed across the centre cut", fontsize=9, color=INK)
        ax.set_ylabel(QUANTITY[kind][1])
        ax.set_xlabel(r"$\Phi / 2\pi$")
        ax.set_xlim(*x_lim)
        if col == 0:
            ax.legend(frameon=False, fontsize=7, loc="lower right")
        style(ax)
        ax.grid(axis="x", visible=False)

        # numbers: CSV, and how the change splits between edges and bulk at the last flux done
        for k, phi in enumerate(x_all):
            for r in range(Lx):
                dmrg = f"{d_q[k, r]:.6f},{d_s[k, r]:.6f}" if k < done else ","
                csv.append(f"{name},{phi:.6f},{r},{dmrg},{f_q[c0 + k, r] - f_q[c0, r]:.6f},"
                           f"{f_s[c0 + k, r] - f_s[c0, r]:.6f}")
        edge = max(1, min(8, Lx // 4))
        if done > 1:
            def parts(d):
                return f"left {d[:edge].sum():+.3f}, bulk {d[edge:-edge].sum():+.3f}, right {d[-edge:].sum():+.3f}"

            print(f"{name}: at Phi/2pi = {x[-1]:+.4f} ({done - 1} of {steps} cycle steps), {kind} change in the "
                  f"{edge} edge rings and the bulk: DMRG {parts(d_ring[-1])}; U = 0 {parts(f_ring[done - 1])}; "
                  f"largest bulk ring |change| DMRG {np.abs(d_ring[:, edge:-edge]).max():.3f}, "
                  f"U = 0 {np.abs(f_ring[:done, edge:-edge]).max():.3f}; U = 0 check {mismatch:.1e}")
        else:
            print(f"{name}: cycle not started yet; U = 0 check {mismatch:.1e}")

    for ax in axes[:2].ravel():
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(rf"$\pi/2$-flux Hofstadter-Hubbard {args.folder.name}: charge or $S^z$ per ring along the flux "
                 "cycle", fontsize=11, color=INK)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    out.with_suffix(".csv").write_text("\n".join(csv) + "\n")
    print(f"saved {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
