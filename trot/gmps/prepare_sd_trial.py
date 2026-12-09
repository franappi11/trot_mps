"""A one-determinant trial (free-electron, UHF or SAFIRE's) as an MPS trial file, for MPS-CPMC with the same trial
as det_cpmc_8x8.py: the two runs then differ only in the MPS machinery and this file's compression
(notes/error_budget_8x8.md, phase 2). prepare_uhf_sd_trial_6x6.py for any side and orbitals.

1. The entanglement of each spin channel, exactly (prepare_uhf_sd_trial_6x6.channel_entanglement): per cut the
   active modes and the best discarded weight of the d=4 state at each --caps bond.
2. sd_to_gmps(Ca, Cb, chi=--channel-chi) (d=4 bonds up to its square), then for each --chi compress_mps_qn(...,
   max_bond=chi) (charge-blocked, labels kept); the fidelity with the uncompressed MPS, and about that times
   (1 - channel discarded weight) with the determinant.
3. <T|H|T> of each compressed trial with the Hubbard MPO (dense_engine.mpo_trial_energy, sliced: fine at bond 2048
   on a CPU node) next to the determinant's own energy.
4. Written with trial_files.save_trial_file (A{i}, q{i}, h1, u, nelec, rdm1 = the determinant's projectors, energy,
   meta with spin_square = the determinant's <S^2>: 0 for the closed-shell free-electron state, so
   ex_6x6_doped_diag.py runs it unrotated by default) to --out-dir/sd_<name>_chi<chi>.npz (name: --name, else the
   --orbitals key or the npz's stem; det_cpmc_8x8.py --u-eff saves every scan point as .../orbitals.npz, so those
   need --name, e.g. uhf_ueff3).
5. A bond whose trial keeps less than --min-fidelity (0.9) of the determinant is refused (exit 1). On the doped
   8x8 the free-electron determinant is not representable (best bond-2048 MPS: 38 % lost at the middle cut) and
   SAFIRE's U=4 one not through channel bond 64 (14 % kept); the U=8 UHF seed fits (0.954 kept at channel bond 96).

    sbatch -p genx -C "icelake&rocky9" --cpus-per-task=16 --mem=192G --time=04:00:00 -J sd_uhf \\
        --export=ALL,TARGET=prepare_sd_trial.py run_mps_sweep.sh --orbitals uhf --chi 2048
"""

from trot.config import configure_once

configure_once()

import argparse
import time
from pathlib import Path

import numpy as np

from trot.gmps.det_cpmc_8x8 import (ORBITALS, STATE, U, determinant_energy, free_electron_orbitals, load_orbitals,
                                    spin_square, square_h1)
from trot.gmps.prepare_uhf_sd_trial_6x6 import best_discarded, channel_entanglement, overlap


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--side", type=int, default=8)
    parser.add_argument("--nelec", type=int, nargs=2, default=None, help="n_up n_dn (default 28 28 on the 8x8)")
    parser.add_argument("--u", type=float, default=U)
    parser.add_argument("--orbitals", default="free",
                        help="free, uhf, safire (the files of det_cpmc_8x8.ORBITALS) or an npz with Ca, Cb")
    parser.add_argument("--name", default=None,
                        help="the trial's name in --out-dir/sd_<name>_chi<chi>.npz and its meta (default: the "
                             "--orbitals key, or the npz's stem; det_cpmc_8x8.py's .../orbitals.npz files need one)")
    parser.add_argument("--chi", type=int, nargs="+", default=[1024, 2048], help="bonds of the trials written")
    parser.add_argument("--channel-chi", type=int, default=64,
                        help="channel bond of the conversion (default 64: d=4 bonds up to 4096 before compression)")
    parser.add_argument("--caps", type=int, nargs="*", default=[512, 1024, 2048, 4096])
    parser.add_argument("--min-fidelity", type=float, default=0.9,
                        help="refuse a bond whose trial keeps less of the determinant (nothing saved for it, exit 1 "
                             "so jobs waiting on this one never start); checked first against the best possible MPS "
                             "(1 - the worst cut's best discarded weight), then after the conversion (default 0.9)")
    parser.add_argument("--out-dir", type=Path, default=None, help=f"default {STATE} (8x8)")
    args = parser.parse_args(argv)

    from trot.gmps import dense_engine
    from trot.gmps.trial_files import save_trial_file
    from trot.gmps.utils import sd_to_gmps
    from trot.meas.mps import hubbard_mpo_from_h1
    from trot.trial.mps import compress_mps_qn

    h1 = square_h1(args.side)
    nelec = tuple(args.nelec) if args.nelec else {8: (28, 28), 6: (16, 16), 4: (7, 7)}[args.side]
    if args.out_dir is None and args.side != 8:
        raise SystemExit("--side other than 8 needs --out-dir")
    out_dir = args.out_dir or STATE
    if args.orbitals == "free":
        Ca, Cb = free_electron_orbitals(h1, nelec)
        name = "free"
    else:
        path = ORBITALS.get(args.orbitals, Path(args.orbitals))
        Ca, Cb = load_orbitals(path, nelec)
        name = args.orbitals if args.orbitals in ORBITALS else Path(args.orbitals).stem
    name = args.name or name
    Qa, Qb = np.linalg.qr(Ca)[0], np.linalg.qr(Cb)[0]
    e_det, s2 = determinant_energy(h1, Qa, Qb, args.u), spin_square(Qa, Qb)
    print(f"orbitals {name}: nelec {nelec}, E_det {e_det:.10f}, <S^2> {s2:.6f}", flush=True)

    keep = max(max(args.caps, default=0), max(args.chi))
    spectra = [channel_entanglement(C, keep) for C in (Qa, Qb)]
    print("cut  active modes up/dn  (exact d=4 rank 2^sum)  best discarded weight at bond "
          + ", ".join(map(str, args.caps)), flush=True)
    bonds = sorted(set(args.caps) | set(args.chi))
    worst = {cap: 0.0 for cap in bonds}
    for k, ((pa, na), (pb, nb)) in enumerate(zip(*spectra), start=1):
        lost = {cap: best_discarded(pa, pb, cap) for cap in bonds}
        worst = {cap: max(worst[cap], lost[cap]) for cap in bonds}
        print(f"{k:3d}  {na:2d} / {nb:2d}  (2^{na + nb:2d})  " + ", ".join(f"{lost[c]:.2e}" for c in args.caps),
              flush=True)
    print("largest over the cuts: " + ", ".join(f"bond {c}: {worst[c]:.2e}" for c in args.caps), flush=True)

    # 2026-11-23 (sd_free / sd_safire, 7531778-79): the 8x8 free-electron determinant loses 38 % at the middle cut
    # even in the best bond-2048 MPS, and the channel-bond-64 conversion kept 0.14 % (free) and 14 % (SAFIRE's) of
    # it, yet trials were written and three MPS-CPMC runs queued on them. A bond below --min-fidelity is refused.
    chis = sorted(args.chi)
    hopeless = [chi for chi in chis if 1.0 - worst[chi] < args.min_fidelity]
    if hopeless:
        raise SystemExit("not representable: the best MPS keeps at most "
                         + ", ".join(f"{1.0 - worst[c]:.3f} at bond {c}" for c in hopeless)
                         + f" of the determinant at its worst cut (--min-fidelity {args.min_fidelity}); nothing saved")

    start = time.perf_counter()
    gmps = sd_to_gmps(Qa, Qb, chi=args.channel_chi)
    full = [np.asarray(A) for A in gmps.tensors]
    norm_full = overlap(full, full)
    print(f"channel bond {args.channel_chi}: discarded weight {gmps.discarded:.3e}, d=4 bonds max "
          f"{max(len(q) for q in gmps.charges)}; {time.perf_counter() - start:.0f} s", flush=True)
    if 1.0 - gmps.discarded < args.min_fidelity:
        raise SystemExit(f"the conversion at channel bond {args.channel_chi} keeps {1.0 - gmps.discarded:.3e} of the "
                         f"determinant (--min-fidelity {args.min_fidelity}); nothing saved")
    mpo = dense_engine.mpo_site_tensors(hubbard_mpo_from_h1(h1, args.u))
    rdm1 = np.stack([Qa @ Qa.T, Qb @ Qb.T])
    refused = []
    for chi in chis:
        start = time.perf_counter()
        small, small_charges = compress_mps_qn(full, gmps.charges, max_bond=chi)
        small = [np.asarray(A) for A in small]
        fidelity = overlap(full, small) ** 2 / (norm_full * overlap(small, small))
        kept = fidelity * (1.0 - gmps.discarded)
        e_trial = dense_engine.mpo_trial_energy(mpo, small)
        print(f"bond {chi} (max {max(map(len, small_charges))}): fidelity with the uncompressed {fidelity:.8f}, about "
              f"{kept:.8f} with the determinant; E_T {e_trial:.10f} (E_det - E_T "
              f"{e_det - e_trial:+.3e}); {time.perf_counter() - start:.0f} s", flush=True)
        if kept < args.min_fidelity:
            print(f"bond {chi}: refused (below --min-fidelity {args.min_fidelity}), not saved", flush=True)
            refused.append(chi)
            continue
        out = out_dir / f"sd_{name}_chi{chi}.npz"
        save_trial_file(out, small, small_charges, h1=h1, u=args.u, nelec=nelec, rdm1=rdm1, energy=e_trial,
                        meta=dict(kind="slater_determinant", orbitals=name, orbitals_source=str(args.orbitals),
                                  chi=chi, channel_chi=args.channel_chi, channel_discarded=float(gmps.discarded),
                                  fidelity_uncompressed=float(fidelity), e_det=e_det, spin_square=s2))
        print(f"saved {out}", flush=True)
    if refused:
        raise SystemExit(f"bond(s) {refused} refused (--min-fidelity {args.min_fidelity})")


if __name__ == "__main__":
    main()
