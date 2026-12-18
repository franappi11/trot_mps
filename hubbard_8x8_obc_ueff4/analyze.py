"""Energy and spin correlations C^zz_d of the 8x8 open-boundary SAFIRE run.

C^zz_d = 4 (<Sz_i Sz_j> - <Sz_i><Sz_j>), averaged over all pairs of sites with
displacement j - i = d (and its symmetry-equivalent directions) that fit inside
the open lattice. The sign-corrected value is (-1)^(dx+dy) C^zz_d.

Run it inside the job wrapper:  sbatch ... job.sh python analyze.py [results.h5]
"""
import sys

import numpy as np
from safiretools import Results

L = 8
N_SITES = L * L
TIMESTEP = 0.01
BP_STEPS = [100, 200, 300]
DISTANCES = {"1": (1, 0), "sqrt2": (1, 1), "2": (2, 0)}

results = Results(sys.argv[1] if len(sys.argv) > 1 else "afqmc.results.h5")

E, E_err = results.average("Energy")
print(f"E = {E.real:.5f} +- {E_err.real:.5f}    "
      f"E/site = {E.real / N_SITES:.6f} +- {E_err.real / N_SITES:.6f}")

x, y = np.unravel_index(np.arange(N_SITES), (L, L))   # site index = x*L + y


def pairs(dx, dy):
    """Site pairs (i, j) with j - i = (dx, dy), both inside the open lattice."""
    xj, yj = x + dx, y + dy
    inside = (xj >= 0) & (xj < L) & (yj >= 0) & (yj < L)
    return np.arange(N_SITES)[inside], (xj * L + yj)[inside]


def czz(spincorr, onerdm, dx, dy):
    """C^zz_d from the back-propagated SpinCorr and OneRDM."""
    szsz = np.zeros((N_SITES, N_SITES))
    szsz[np.triu_indices(N_SITES)] = spincorr[1].real     # stored as i <= j, row by row
    szsz = szsz + szsz.T - np.diag(szsz.diagonal())
    sz = 0.5 * (onerdm[0].diagonal() - onerdm[1].diagonal()).real
    connected = szsz - np.outer(sz, sz)
    images = [(dx, dy), (dy, dx), (dx, -dy), (-dy, dx)]   # symmetry-equivalent directions
    return 4 * np.mean(np.concatenate([connected[pairs(*d)] for d in images]))


for steps in BP_STEPS:
    prefix = f"BackPropEstimator/Steps={steps}"
    print(f"\nback-propagation {steps} steps (tau_BP = {steps * TIMESTEP:g})")
    for label, (dx, dy) in DISTANCES.items():
        value, error = results.evaluate(
            lambda spincorr, onerdm: czz(spincorr, onerdm, dx, dy),
            [f"{prefix}/SpinCorr", f"{prefix}/OneRDM"],
        )
        sign = (-1) ** (dx + dy)
        print(f"  C^zz_{label:<6} {value.real:+.4f} +- {error.real:.4f}"
              f"    sign-corrected {sign * value.real:+.4f}")
