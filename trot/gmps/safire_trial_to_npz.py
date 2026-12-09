"""SAFIRE's one-determinant trial (afqmc_wavefunction0.h5 of a safire_runs prepare.py) as an npz of occupied orbitals
Ca, Cb in trot's site order, for det_cpmc_8x8.py --trial safire and prepare_sd_trial.py --orbitals safire.

SAFIRE's square lattice numbers site (x, y) as x * L + y; trot's (ex_6x6_doped_diag.hubbard_h1) as y * L + x. On the
open L x L square both give the same hopping matrix up to that relabelling, so the rows are permuted by the site
coordinates. Runs in the SAFIRE environment (safiretools, h5py), not in trot's:

    cd /mnt/home/fnappi/safire_runs/hubbard_8x8_obc_ueff4 && sbatch -c 1 --mem=4G -t 00:10:00 job.sh \\
        python /mnt/home/fnappi/trot_mps/trot/gmps/safire_trial_to_npz.py afqmc_wavefunction0.h5 --side 8 \\
        --out /mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8/state_00/safire_uhf_ueff4.npz
"""

import argparse
from pathlib import Path

import numpy as np


def trot_rows(side):
    """rows[t] = SAFIRE's index x L + y of trot's site t = y L + x on the L x L square."""
    n = side * side
    x, y = np.arange(n) % side, np.arange(n) // side
    return x * side + y


def trial_orbitals(wavefunction, side, det=0):
    """(Ca, Cb, summary text) of SAFIRE's determinant `det` in trot's site order (needs safiretools)."""
    from safiretools import Wavefunction

    wf = Wavefunction.from_hdf5(wavefunction)
    determinant = wf.determinant(det)
    if not isinstance(determinant, tuple):
        raise SystemExit(f"{wavefunction}: determinant {det} is not collinear (up, down): {type(determinant)}")
    L, n = side, side * side
    up, dn = (np.asarray(C) for C in determinant)
    if up.shape[0] != n or dn.shape[0] != n:
        raise SystemExit(f"orbitals of {up.shape[0]} / {dn.shape[0]} sites, not {n}")
    imag = max(np.abs(up.imag).max(), np.abs(dn.imag).max())
    if imag > 1e-10:
        raise SystemExit(f"complex orbitals (largest imaginary part {imag:.2e})")
    rows = trot_rows(L)
    Ca, Cb = up.real[rows], dn.real[rows]
    x, y = np.arange(n) % L, np.arange(n) // L
    n_up, n_dn = np.sum(Ca ** 2, axis=1), np.sum(Cb ** 2, axis=1)
    stag = (-1.0) ** (x + y)
    summary = (f"{wavefunction}: {wf.ndets} determinant(s), nelec {Ca.shape[1]} + {Cb.shape[1]}, largest imaginary "
               f"part {imag:.1e}; mean density {np.mean(n_up + n_dn):.4f}, staggered m "
               f"{np.mean(stag * 0.5 * (n_up - n_dn)):+.5f}, max |S^z_i| {np.max(np.abs(0.5 * (n_up - n_dn))):.4f}")
    return Ca, Cb, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wavefunction", type=Path, help="SAFIRE's afqmc_wavefunction0.h5")
    parser.add_argument("--side", type=int, required=True, help="L of the open L x L square")
    parser.add_argument("--det", type=int, default=0, help="which determinant of the expansion (default 0)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    Ca, Cb, summary = trial_orbitals(args.wavefunction, args.side, args.det)
    print(summary, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, Ca=Ca, Cb=Cb, nelec=np.array([Ca.shape[1], Cb.shape[1]]), side=args.side,
             source=str(args.wavefunction.resolve()), site_order="y * L + x (trot)")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
