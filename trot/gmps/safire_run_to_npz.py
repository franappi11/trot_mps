"""A SAFIRE CP-AFQMC run of the doped 8x8 (~/safire_runs/hubbard_8x8_obc*, afqmc.results.h5) as a run folder that
error_budget_8x8.py szszdiag and moments read, everything in trot's site order y L + x (SAFIRE numbers site (x, y)
as x L + y, safire_trial_to_npz.trot_rows):

  szsz_blocks.npz  szsz_blocks: per back-propagation bin the rotation-invariant 1/3 <S_i.S_j> = (SpinCorr[0] +
                   SpinCorr[1]) / 3; zz_blocks: <S^z_i S^z_j> (SpinCorr[1]); sz_blocks: <S^z_i> (OneRDM); onerdm_blocks
                   (2026-12-08): the whole back-propagated OneRDM per bin, (b, 2, n, n) up / down, real part (the
                   largest imaginary part goes to the manifest), for holes, double occupancy, natural occupations and
                   the kinetic energy per bond direction (error_budget_8x8.py aniso; those use the diagonal and
                   M + M^T, so whether SAFIRE stores <c+_i c_j> or <c+_j c_i> does not matter); block_weights 1 and
                   sampling True for every bin (after --skip);
  orbitals.npz     the trial's occupied orbitals Ca, Cb (safire_trial_to_npz.trial_orbitals);
  result.npz       the energy and its error (safiretools Results.average, as the runs' analyze.py);
  manifest.json    code SAFIRE, estimator back-propagated, bp_steps, observable "S.S/3", rotation 0, trial safire, nelec,
                   side, u, e_det = the trial's <T|H|T> at U = --u (Wick, from Ca, Cb and the open square's h1), the
                   run's time step, walkers and steps.

SAFIRE's trials are unrestricted determinants with moments, used unrotated, so the walkers keep moments too: <S^z S^z>
alone carries the static <S^z_i><S^z_j>, while the rotation-invariant 1/3 <S.S> is the quantity of DMRG's singlet
reference (szszdiag compares it with the trial's own 1/3 <S.S>). The runs' analyze.py instead subtracts <S^z><S^z>
(the connected C^zz of the paper), which removes the static order. Runs in the SAFIRE environment (safiretools):

    cd /mnt/home/fnappi/safire_runs/hubbard_8x8_obc_ueff4 && sbatch -c 1 --mem=8G -t 00:20:00 job.sh python \\
        /mnt/home/fnappi/trot_mps/trot/gmps/safire_run_to_npz.py . --side 8 --u 8 \\
        --out /mnt/ceph/users/fnappi/trot_walkers/safire_8x8/u4
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from safire_trial_to_npz import trial_orbitals, trot_rows  # noqa: E402


def pair_matrix(values, n):
    """The symmetric n x n matrices of SAFIRE's upper-triangle storage (i <= j row by row, index iM - i(i-1)/2 + j - i,
    which is numpy's triu_indices order), over any leading axes."""
    values = np.asarray(values)
    i, j = np.triu_indices(n)
    if values.shape[-1] != len(i):
        raise ValueError(f"{values.shape[-1]} entries, not n(n+1)/2 = {len(i)} for n = {n}")
    out = np.zeros(values.shape[:-1] + (n, n), dtype=values.dtype)
    out[..., i, j] = values
    out[..., j, i] = values
    return out


def to_trot(M, side):
    """Matrices (..., n, n) indexed by SAFIRE's sites -> by trot's."""
    rows = trot_rows(side)
    return M[..., rows, :][..., :, rows]


def square_h1(side, t=1.0):
    """The open side x side square, site y side + x, amplitude -t on nearest-neighbour bonds (det_cpmc_8x8.square_h1)."""
    n = side * side
    h1 = np.zeros((n, n))
    for y in range(side):
        for x in range(side):
            i = y * side + x
            for j in ([i + 1] if x + 1 < side else []) + ([i + side] if y + 1 < side else []):
                h1[i, j] = h1[j, i] = -t
    return h1


def determinant_energy(Ca, Cb, h1, u):
    """<SD|H|SD> of the unrestricted determinant (any normalisation of the orbitals): sum_s tr(h1 P_s) + u sum_i
    P_up[i, i] P_dn[i, i], P_s = C (C^T C)^-1 C^T (Wick; no up-down exchange in a collinear determinant)."""
    P = [np.asarray(C) @ np.linalg.solve(np.asarray(C).T @ np.asarray(C), np.asarray(C).T) for C in (Ca, Cb)]
    return float(sum(np.sum(h1 * p) for p in P) + u * np.sum(np.diag(P[0]) * np.diag(P[1])))


def correlation_blocks(spincorr, onerdm, side):
    """(1/3 <S.S>, <S^z S^z>, <S^z_i>) per bin in trot's order from SAFIRE's SpinCorr bins (b, 2, n(n+1)/2: XY and
    Z channel) and OneRDM bins (b, 2, n, n: up, down)."""
    n = side * side
    sc = np.real(np.asarray(spincorr))
    xy, zz = pair_matrix(sc[:, 0], n), pair_matrix(sc[:, 1], n)
    rdm = np.real(np.asarray(onerdm))
    sz = 0.5 * (np.diagonal(rdm[:, 0], axis1=-2, axis2=-1) - np.diagonal(rdm[:, 1], axis1=-2, axis2=-1))
    return to_trot((xy + zz) / 3.0, side), to_trot(zz, side), sz[:, trot_rows(side)]


def onerdm_blocks(onerdm, side):
    """(real OneRDM bins (b, 2, n, n) in trot's order, largest |imaginary part|) from SAFIRE's OneRDM bins."""
    rdm = np.asarray(onerdm)
    imag = float(np.abs(np.imag(rdm)).max()) if np.iscomplexobj(rdm) else 0.0
    return to_trot(np.real(rdm), side), imag


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="the SAFIRE run folder (afqmc.results.h5, afqmc_wavefunction0.h5, "
                                               "afqmc.json)")
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--u", type=float, default=8.0, help="U of the AFQMC Hamiltonian, for the trial's <T|H|T>")
    parser.add_argument("--bp-steps", type=int, default=None, help="back-propagation length (default the longest)")
    parser.add_argument("--skip", type=int, default=0, help="leading bins to drop (default 0, as analyze.py)")
    parser.add_argument("--out", type=Path, required=True, help="the run folder to write")
    args = parser.parse_args(argv)

    from safiretools import Results

    results = Results(args.run / "afqmc.results.h5")
    energy, energy_err = results.average("Energy", skip=args.skip)
    names = results.observable_names()
    available = sorted(int(re.search(r"Steps=(\d+)", name).group(1)) for name in names
                       if name.endswith("/SpinCorr") and "Steps=" in name)
    if not available:
        raise SystemExit(f"{args.run}: no back-propagated SpinCorr ({', '.join(names)})")
    steps = args.bp_steps or available[-1]
    prefix = f"BackPropEstimator/Steps={steps}"
    spincorr = results.timeseries(f"{prefix}/SpinCorr")[args.skip:]
    onerdm = results.timeseries(f"{prefix}/OneRDM")[args.skip:]
    ss3, zz, sz = correlation_blocks(spincorr, onerdm, args.side)
    rdm, rdm_imag = onerdm_blocks(onerdm, args.side)
    traces = np.trace(rdm, axis1=-2, axis2=-1)  # (b, 2): N_up, N_dn per bin
    Ca, Cb, summary = trial_orbitals(args.run / "afqmc_wavefunction0.h5", args.side)
    e_det = determinant_energy(Ca, Cb, square_h1(args.side), args.u)
    config = json.loads((args.run / "afqmc.json").read_text())["execute"]

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "szsz_blocks.npz", szsz_blocks=ss3, zz_blocks=zz, sz_blocks=sz, onerdm_blocks=rdm,
             block_weights=np.ones(len(ss3)), sampling=np.ones(len(ss3), dtype=bool), n_eql=0)
    np.savez(args.out / "orbitals.npz", Ca=Ca, Cb=Cb, nelec=np.array([Ca.shape[1], Cb.shape[1]]), side=args.side,
             source=str((args.run / "afqmc_wavefunction0.h5").resolve()), site_order="y * L + x (trot)")
    np.savez(args.out / "result.npz", energy=float(np.real(energy)), energy_err=float(np.real(energy_err)))
    manifest = dict(code="SAFIRE", run=str(args.run.resolve()), estimator="back-propagated", bp_steps=steps,
                    bp_steps_available=available, observable="S.S/3", rotation=0.0, trial="safire",
                    nelec=[int(Ca.shape[1]), int(Cb.shape[1])], side=args.side, u=args.u, e_det=e_det,
                    timestep=config.get("timestep"), walkers=config.get("num_walkers"), steps=config.get("steps"),
                    skip=args.skip, bins=len(ss3), onerdm=True, onerdm_imag_max=rdm_imag,
                    onerdm_traces=[float(x) for x in traces.mean(axis=0)])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    stag = (-1.0) ** (np.arange(args.side ** 2) % args.side + np.arange(args.side ** 2) // args.side)
    print(summary, flush=True)
    print(f"E = {float(np.real(energy)):.5f} +- {float(np.real(energy_err)):.5f}; trial <T|H|T> at U = {args.u:g}: "
          f"{e_det:.6f}; back-propagation {steps} steps (of {available}), {len(ss3)} bins; BP staggered moment "
          f"{float(np.mean(stag * sz.mean(axis=0))):+.4f}, max |<S^z_i>| {float(np.abs(sz.mean(axis=0)).max()):.4f}",
          flush=True)
    print(f"OneRDM bins: traces N_up {traces[:, 0].mean():.6f} / N_dn {traces[:, 1].mean():.6f} (spread "
          f"{np.ptp(traces, axis=0).max():.1e}), largest imaginary part {rdm_imag:.1e}, largest asymmetry "
          f"|M - M^T| {float(np.abs(rdm - np.swapaxes(rdm, -1, -2)).max()):.1e}", flush=True)
    print(f"wrote {args.out}/{{szsz_blocks,orbitals,result}}.npz and manifest.json", flush=True)


if __name__ == "__main__":
    main()
