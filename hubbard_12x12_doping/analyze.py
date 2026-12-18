"""Energy and spin correlations C^zz_d versus doping for the 12x12 sweep.

Reads n<N>/afqmc.results.h5 (N electrons per spin) for every finished doping, prints
the energy and C^zz_d for every back-propagation length (taken from n<N>/afqmc.json),
and saves the sign-corrected (-1)^(dx+dy) C^zz_d of the longest one in
czz_vs_doping.txt and czz_vs_doping.png (in the folder it is run from).

C^zz_d = 4 (<Sz_i Sz_j> - <Sz_i><Sz_j>), averaged over all sites i and the lattice
directions of the displacement d = j - i (periodic boundaries), as in arXiv:2502.00095.

Run it inside the job wrapper:
    first sweep:     sbatch -c 1 --mem=4G -t 00:15:00 job.sh python analyze.py
    rerun folders:   cd bp500 && sbatch -c 1 --mem=4G -t 00:15:00 ../job.sh python ../analyze.py
                     (same for steps18k)
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from safiretools import Results

L = 12
N_SITES = L * L
TIMESTEP = 0.01
DISTANCES = {"1": (1, 0), "sqrt2": (1, 1), "2": (2, 0)}

x, y = np.unravel_index(np.arange(N_SITES), (L, L))   # site index = x*L + y


def shifted(dx, dy):
    """Index of the site at displacement (dx, dy) from every site (periodic)."""
    return ((x + dx) % L) * L + (y + dy) % L


def czz(spincorr, onerdm, dx, dy):
    """C^zz_d from the back-propagated SpinCorr and OneRDM."""
    szsz = np.zeros((N_SITES, N_SITES))
    szsz[np.triu_indices(N_SITES)] = spincorr[1].real     # stored as i <= j, row by row
    szsz = szsz + szsz.T - np.diag(szsz.diagonal())
    sz = 0.5 * (onerdm[0].diagonal() - onerdm[1].diagonal()).real
    connected = szsz - np.outer(sz, sz)
    sites = np.arange(N_SITES)
    images = [(dx, dy), (dy, dx), (dx, -dy), (-dy, dx)]   # symmetry-equivalent directions
    return 4 * np.mean([connected[sites, shifted(*d)] for d in images])


table = []   # doping, E/site, error, then (sign-corrected C, error) per distance, longest BP
folders = sorted(glob.glob("n*/"), key=lambda f: -int(f[1:-1]))   # increasing doping
for folder in folders:
    N = int(folder[1:-1])
    doping = 1 - 2 * N / N_SITES
    path = folder + "afqmc.results.h5"
    if not os.path.exists(path):
        print(f"\n{folder}: no results yet")
        continue

    results = Results(path)
    E, E_err = results.average("Energy")
    print(f"\ndoping {doping:.4f} ({N}+{N} electrons):  "
          f"E/site = {E.real / N_SITES:.6f} +- {E_err.real / N_SITES:.6f}")

    with open(folder + "afqmc.json") as f:
        bp_steps = json.load(f)["execute"]["estimators"]["backprop"]["propagation_steps"]
    for steps in bp_steps:
        prefix = f"BackPropEstimator/Steps={steps}"
        line, row = f"  BP {steps:>3} (tau {steps * TIMESTEP:g}):", []
        for label, (dx, dy) in DISTANCES.items():
            value, error = results.evaluate(
                lambda spincorr, onerdm: czz(spincorr, onerdm, dx, dy),
                [f"{prefix}/SpinCorr", f"{prefix}/OneRDM"],
            )
            sign = (-1) ** (dx + dy)
            line += f"   C_{label} {value.real:+.4f} +- {error.real:.4f}"
            row += [sign * value.real, error.real]
        print(line)
    table.append([doping, E.real / N_SITES, E_err.real / N_SITES] + row)   # longest BP

if table:
    table = np.array(table)
    header = "doping E_per_site E_err " + " ".join(
        f"C{label}_signcorr C{label}_err" for label in DISTANCES)
    np.savetxt("czz_vs_doping.txt", table, fmt="%.6f", header=header)

    for k, label in enumerate(DISTANCES):
        plt.errorbar(100 * table[:, 0], table[:, 3 + 2 * k], yerr=table[:, 4 + 2 * k],
                     fmt="o-", capsize=3, label=rf"$d={label}$".replace("sqrt2", r"\sqrt{2}"))
    plt.axhline(0, color="gray", lw=0.5)
    plt.xlabel(r"doping $\delta$ (%)")
    plt.ylabel(r"$(-1)^{d_x+d_y}\,C^{zz}_d$")
    plt.title(rf"12x12 PBC, U=8, CP-AFQMC ($\tau_{{BP}}$ = {bp_steps[-1] * TIMESTEP:g})")
    plt.legend()
    plt.savefig("czz_vs_doping.png", dpi=150, bbox_inches="tight")
    print("\nsaved czz_vs_doping.txt and czz_vs_doping.png")
