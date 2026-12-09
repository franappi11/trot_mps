"""Continue the SZ DMRG of a saved trial with block2 at a larger bond, then save the result as a new trial file.

Default: the doped 8x8 (U = 8, 28 + 28 electrons) chi 4096 trial of job 7375017, taken to bond 5000. That trial has
variational E -43.9343, discarded weight 3e-4, and its last half-sweeps still lowered E by ~1e-5 each; every bond
step so far (2500 -> 3000 -> 3500 -> 4096) lowered E by ~0.08.

Steps:
  1. read the trial file (trot's dense charge-labelled MPS) and build the Hubbard MPO from the file's own h1, U, nelec;
  2. bring the MPS into block2 (block2_tools) and check that block2 gives the saved energy;
  3. DMRG at --bond: --noisy half-sweeps with noise, then noiseless ones until a full sweep (2 half-sweeps) changes
     E by less than --tol, at most --max-noiseless; the state is saved after every full sweep;
  4. the variational energy, block2's npdm (one-body, <S^z S^z>, <S^+ S^->), the conversion back to trot's tensors,
     the new trial file and its _szsz.npz (the format of the chi 4096 one).

A job that was killed resumes: submit the same command again and it continues from the last saved full sweep.

--measure-only (2026-11-23, the 8x8 error budget): steps 1, 2 and the npdm of 4 on the start trial itself, nothing
else: <start stem>_szsz.npz with C, C_x (the 90-degree rotated trial's <S^z S^z>, what MPS-CPMC's mixed szsz is
extrapolated with), nn, s2, energy, the densities n_up, n_dn and the one-body matrices.

Files (next to --start unless --out says otherwise):
    dmrg_chi5000_from4096_block2.npz         the new trial (trial_files format, with rdm1 and the npdm)
    dmrg_chi5000_from4096_block2_szsz.npz    C = <S^z_i S^z_j>, C_x = <S^x_i S^x_j>, s2 = <S^2>
    dmrg_chi5000_from4096_block2_mps/        block2's checkpoint (delete it by hand once the trial is checked)
    dmrg_chi5000_from4096_block2_mps.json    one entry per saved full sweep: energy, discarded weight, seconds

Cost (job 7375017, 64 Ice Lake threads): a half-sweep took ~2200-2300 s at 4096 and grew like D^2.2-2.3 from 2500
to 4096, so ~3500-4200 s (~1 h) per half-sweep at 5000. Host memory peaked at 91 GB at 4096 (~140 GB at 5000).

    cd /mnt/home/fnappi/trot_mps/trot/gmps
    sbatch -J b2_8x8_chi5000 -o "slurm/%x-%j.out" -p genx -C "icelake&rocky9" --cpus-per-task=64 --mem=320G \
        --time=1-08:00:00 --export=ALL,TARGET=dmrg_continue.py,PYTHON=$HOME/.trot312_block2/bin/python,STACK_GB=64 \
        run_mps_sweep.sh
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root

from pyblock2.driver.core import DMRGDriver, SymmetryTypes  # noqa: E402

from trot.gmps.block2_tools import (  # noqa: E402
    from_block2_mps,
    prune_sectors,
    right_canonicalize,
    site_blocks,
    to_block2_mps,
)
from trot.gmps.hofstadter.hofstadter_cylinder_trial import (  # noqa: E402
    check_conversion,
    expectation_energy,
    hamiltonian_mpo,
    load_saved_mps,
    measure_expectations,
    save_state,
)
from trot.gmps.trial_files import read_trial_file, save_trial_file  # noqa: E402

START = Path("/mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8/state_00/dmrg_chi4096_from2048_block2.npz")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=Path, default=START, help="the trial file to continue (default: 8x8 chi 4096)")
    parser.add_argument("--bond", type=int, default=5000, help="the DMRG bond (default 5000)")
    parser.add_argument("--noisy", type=int, default=4, help="half-sweeps with noise first (default 4)")
    parser.add_argument("--noise", type=float, default=1e-5, help="their noise (default 1e-5, as job 7375017)")
    parser.add_argument("--max-noiseless", type=int, default=8, help="noiseless half-sweeps at most (default 8)")
    parser.add_argument("--tol", type=float, default=2e-5,
                        help="stop when a noiseless full sweep changes E by less than this (default 2e-5)")
    parser.add_argument("--out", type=Path, default=None,
                        help="the new trial file (default: dmrg_chi<bond>_from<old bond>_block2.npz next to --start)")
    parser.add_argument("--measure-only", action="store_true",
                        help="no DMRG and no new trial: the start trial's variational E, <S^2>, densities and spin "
                             "correlations (C = <S^z S^z>, C_x = <S^x S^x> = the 90-degree rotated trial's <S^z S^z>) "
                             "to <start>_szsz.npz (--out: that file instead); --bond and the sweep options are ignored")
    return parser.parse_args()


def measure(driver, mpo, identity, ket, nelec):
    """The state's variational energy, block2's one-body npdm, density-density and S^+S^- correlations:
    (energy, expectations, nn, pm, C = <S^z S^z>, C_x = <S^x S^x>, <S^2>)."""
    energy = expectation_energy(driver, mpo, identity, ket).real
    print(f"variational E = {energy:.10f}", flush=True)
    expectations = measure_expectations(driver, ket, "one_body", nelec)  # <c+_i c_j> per spin, densities
    nn = np.array(driver.get_npdm(ket, npdm_expr=["cdcd", "cdCD", "CDcd", "CDCD"], mask=[0, 0, 1, 1], iprint=1))
    pm = np.array(driver.get_npdm(ket, npdm_expr=["cDCd", "CdcD"], mask=[0, 0, 1, 1], iprint=1))
    C = 0.25 * (nn[0] - nn[1] - nn[2] + nn[3])  # <S^z_i S^z_j>
    C_x = 0.25 * (pm[0] + pm[1])  # <S^x_i S^x_j> = (<S^+_i S^-_j> + <S^-_i S^+_j>) / 4
    s2 = float(C.sum() + 2.0 * C_x.sum())  # <S^y S^y> = <S^x S^x> at fixed S_z
    expectations.update(szsz=C, spsm=pm[0])
    print(f"<S^2> = {s2:.6f}", flush=True)
    return energy, expectations, nn, pm, C, C_x, s2


def run_half_sweeps(driver, mpo, ket, bond, noise, count):
    """`count` half-sweeps of block2's two-site DMRG; returns the last one's energy and discarded weight."""
    driver.dmrg(mpo, ket, n_sweeps=count, bond_dims=[bond] * count, noises=[noise] * count, thrds=[1e-9] * count,
                cutoff=0, tol=0, iprint=2)
    _, discarded, energies = driver.get_dmrg_results()
    return float(np.ravel(energies[-1])[0]), float(np.ravel(discarded)[-1])


def checkpoint(driver, scratch, ket, state_dir, record_file, record, entry):
    """The state to state_dir (block2's files) and the entry to the record (a JSON list, written then renamed)."""
    save_state(driver, scratch, ket, state_dir)
    record.append(entry)
    tmp = record_file.with_name(record_file.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    os.replace(tmp, record_file)
    print(f"saved after {sum(r['half_sweeps'] for r in record)} half-sweeps: E = {entry['energy']:.10f}, discarded "
          f"{entry['discarded']:.2e}, {entry['seconds'] / entry['half_sweeps'] / 3600:.2f} h per half-sweep", flush=True)


def main():
    args = parse_args()
    info = read_trial_file(args.start, tensors=False)  # h1, U, nelec, energy (the tensors are read only if needed)
    h1, u, nelec, saved_energy = info["h1"], info["u"], info["nelec"], info["energy"]
    n = len(h1)
    with np.load(args.start) as z:  # the bond labels: one row per state
        old_bond = max(len(z[f"q{i}"]) for i in range(n + 1))
    out = args.out or args.start.with_name(f"dmrg_chi{args.bond}_from{old_bond}_block2.npz")
    state_dir = out.with_name(out.stem + "_mps")
    record_file = out.with_name(out.stem + "_mps.json")
    print(f"start: {args.start}\n  {n} sites, U = {u:g}, (N_up, N_dn) = {nelec}, bond {old_bond}, saved E = "
          f"{saved_energy:.10f}\ngoal: bond {args.bond}, {args.noisy} noisy half-sweeps (noise {args.noise:g}), then "
          f"at most {args.max_noiseless} noiseless ones (stop at |dE| < {args.tol:g} per full sweep)\nout: {out}",
          flush=True)

    # ---- block2: driver and Hamiltonian -------------------------------------------------------------------------
    threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    scratch = Path(os.environ.get("TMPDIR") or "/tmp") / f"block2_continue_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    scratch.mkdir(parents=True, exist_ok=True)
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ, n_threads=threads,
                        stack_mem=int(os.environ.get("STACK_GB", 64)) << 30)
    driver.initialize_system(n_sites=n, n_elec=sum(nelec), spin=nelec[0] - nelec[1])
    mpo = hamiltonian_mpo(driver, h1, h1, u)
    identity = driver.get_identity_mpo()

    try:
        # ---- the state: the last checkpoint, or the trial file converted to block2 -------------------------------
        record = (json.loads(record_file.read_text())
                  if record_file.exists() and state_dir.exists() and not args.measure_only else [])
        if record:
            if record[-1]["bond"] != args.bond:
                raise SystemExit(f"{record_file} is a run at bond {record[-1]['bond']}, not {args.bond}: pass --out")
            ket = load_saved_mps(driver, scratch, state_dir)
            print(f"resumed from {state_dir} after {sum(r['half_sweeps'] for r in record)} half-sweeps: "
                  f"E = {record[-1]['energy']:.10f}", flush=True)
        else:
            start = time.perf_counter()
            trial = read_trial_file(args.start)
            sites = [site_blocks(A, q_left, q_right)
                     for A, q_left, q_right in zip(trial["tensors"], trial["charges"][:-1], trial["charges"][1:])]
            del trial  # the dense tensors (~31 GB at 4096); the blocks keep the nonzero parts
            prune_sectors(sites)
            right_canonicalize(sites)
            ket = to_block2_mps(sites, *nelec, driver, tag="KET")
            del sites
            energy = expectation_energy(driver, mpo, identity, ket).real
            print(f"in block2: E = {energy:.10f} (saved {saved_energy:.10f}, difference {energy - saved_energy:.1e}; "
                  f"{time.perf_counter() - start:.0f} s)", flush=True)
            if abs(energy - saved_energy) > 1e-8 * abs(saved_energy):
                raise SystemExit("the converted MPS does not have the saved energy: stopped")

        if args.measure_only:  # the start trial's own expectations, nothing else
            start = time.perf_counter()
            energy, expectations, nn, pm, C, C_x, s2 = measure(driver, mpo, identity, ket, nelec)
            szsz = args.out or args.start.with_name(args.start.stem + "_szsz.npz")
            one_body = np.asarray(expectations["one_body"]).real
            np.savez(szsz, C=C, C_x=C_x, nn=nn, s2=s2, energy=energy, h1=h1, u=u, nelec=np.array(nelec),
                     n_up=np.diag(one_body[0]), n_dn=np.diag(one_body[1]), one_body=one_body,
                     trial_file=str(args.start))
            print(f"saved {szsz} ({time.perf_counter() - start:.0f} s)", flush=True)
            driver.finalize()
            return

        # ---- DMRG at the new bond, saved after every full sweep (2 half-sweeps) ---------------------------------
        noisy_done = sum(r["half_sweeps"] for r in record if r["noise"] > 0)
        noiseless_done = sum(r["half_sweeps"] for r in record if r["noise"] == 0)
        converged = bool(record and record[-1].get("converged", False))
        while noisy_done < args.noisy:
            count = min(2, args.noisy - noisy_done)
            start = time.perf_counter()
            energy, discarded = run_half_sweeps(driver, mpo, ket, args.bond, args.noise, count)
            checkpoint(driver, scratch, ket, state_dir, record_file, record,
                       dict(bond=args.bond, half_sweeps=count, noise=args.noise, energy=energy, discarded=discarded,
                            seconds=time.perf_counter() - start))
            noisy_done += count
        previous = record[-1]["energy"] if record else saved_energy
        while noiseless_done < args.max_noiseless and not converged:
            count = min(2, args.max_noiseless - noiseless_done)
            start = time.perf_counter()
            energy, discarded = run_half_sweeps(driver, mpo, ket, args.bond, 0.0, count)
            converged = abs(energy - previous) < args.tol
            checkpoint(driver, scratch, ket, state_dir, record_file, record,
                       dict(bond=args.bond, half_sweeps=count, noise=0.0, energy=energy, discarded=discarded,
                            seconds=time.perf_counter() - start, change=abs(energy - previous), converged=converged))
            noiseless_done += count
            previous = energy
        dmrg_hours = sum(r["seconds"] for r in record) / 3600
        print(f"DMRG {'CONVERGED' if converged else 'NOT CONVERGED'} at bond {args.bond}: {dmrg_hours:.1f} h, "
              f"last sweep E = {record[-1]['energy']:.10f}", flush=True)

        # ---- the new trial: <H>, npdm, trot's tensors -------------------------------------------------------------
        start = time.perf_counter()
        energy, expectations, nn, pm, C, C_x, s2 = measure(driver, mpo, identity, ket, nelec)

        tensors, labels = from_block2_mps(driver, ket)
        check_conversion(tensors, expectations, n)  # the tensors' densities and hops against block2's npdm
        rdm1 = np.stack([expectations["one_body"][0].T, expectations["one_body"][1].T]).real
        meta = dict(code="block2 SZ DMRG (dmrg_continue.py)", start_file=str(args.start), bond=args.bond,
                    noisy=args.noisy, noise=args.noise, noiseless=noiseless_done, converged=converged,
                    last_sweep_energy=record[-1]["energy"], dmrg_hours=dmrg_hours, spin_square=s2,
                    sz_bond_max=int(max(A.shape[2] for A in tensors)))
        save_trial_file(out, tensors, labels, h1=h1, u=u, nelec=nelec, rdm1=rdm1, energy=energy, meta=meta,
                        expectations=expectations)
        szsz = out.with_name(out.stem + "_szsz.npz")
        np.savez(szsz, C=C, C_x=C_x, nn=nn, s2=s2, energy=energy, h1=h1, u=u, nelec=np.array(nelec),
                 trial_file=str(out))
        print(f"saved {out} and {szsz} ({time.perf_counter() - start:.0f} s)", flush=True)
        driver.finalize()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
