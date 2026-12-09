"""A long SU(2) DMRG reference on a YC cylinder of the pi/2-flux triangular Hofstadter-Hubbard model, warm-started from a
saved SU(2) state (cylinder_pumping.py --su2, or hofstadter_cylinder_trial.py --su2-save-mps) and checkpointed after
every block2 call, so that a run longer than one job survives its time limit: a rerun with the same --out continues
from the last checkpoint.

For each bond D of --bond-dims (multiplets, increasing):
- --noisy-sweeps half-sweeps with noise --noise (two-site DMRG: the bond grows to D);
- noiseless half-sweeps until the energy changes by less than --tol between two of them, at most --max-sweeps (one
  value for all bonds, or one per bond);
- then the state is kept as <out>_D<D>_mps/ with its run npz (<H> of the truncated state, the last discarded weight,
  the spin-traced densities, "converged" or "not converged"): hofstadter_cylinder_trial.py --su2-mps loads it (a parent
  for trials; --allow-unconverged if it did not converge). Its last noiseless half-sweep's (E, discarded weight) is a
  point of the extrapolation E(delta) = E_0 + a delta printed after every bond (the start's own point included).
Every --chunk half-sweeps (one block2 dmrg call; default 1: at bond 3000 on YC7 one half-sweep takes most of a day) the
current state is saved to <out>_mps/ (with <out>.npz) and every half-sweep's bond, noise, energy, discarded weight and
seconds to <out>_history.npz. A last bond that ended NOT CONVERGED is continued by a rerun with a larger --max-sweeps.

    python su2_reference_dmrg.py --Ly 7 --Lx 40 --start .../YC7x40/gs_YC7x40_U15_D500_su2_mps \\
        --bond-dims 1000 2000 3000 --noisy-sweeps 2 --max-sweeps 4 4 6 --out .../YC7x40/ref_YC7x40_U15

Environment: OMP_NUM_THREADS (threads), STACK_GB (block2 memory in GB), B2_SCRATCH or TMPDIR (block2 scratch: the
environments of every site, on local disk).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root

from pyblock2.driver.core import DMRGDriver, SymmetryTypes  # noqa: E402

from trot.gmps.hofstadter.hofstadter_cylinder_trial import (  # noqa: E402
    check_run_energy,
    expectation_energy,
    load_saved_mps,
    save_state,
    su2_hamiltonian_mpo,
)
from trot.ham.flux_lattices import triangular_flux_cylinder  # noqa: E402

HISTORY = ("bond", "noise", "energy", "discarded", "seconds")  # one entry per half-sweep
BONDS = ("done_bond", "done_energy", "done_discarded", "done_expectation", "done_converged", "done_half_sweeps")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--Lx", type=int, required=True)
    parser.add_argument("--Ly", type=int, required=True)
    parser.add_argument("--start", type=Path, required=True, help="saved SU(2) state directory (..._mps) with its npz")
    parser.add_argument("--out", type=Path, required=True,
                        help="path stem of the outputs: <out>_mps/, <out>.npz, <out>_history.npz, <out>_D<D>_mps/")
    parser.add_argument("--bond-dims", type=int, nargs="+", required=True, help="multiplets, increasing")
    parser.add_argument("--noisy-sweeps", type=int, default=2, help="half-sweeps with noise at each bond")
    parser.add_argument("--noise", type=float, default=1e-6)
    parser.add_argument("--max-sweeps", type=int, nargs="+", default=[6],
                        help="noiseless half-sweeps at most, one value or one per bond")
    parser.add_argument("--tol", type=float, default=1e-6, help="|DE| between two noiseless half-sweeps: converged")
    parser.add_argument("--chunk", type=int, default=1, help="half-sweeps per block2 call (= per checkpoint)")
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--flux", type=float, default=np.pi / 2, help="flux per triangle")
    args = parser.parse_args(argv)
    if len(args.max_sweeps) not in (1, len(args.bond_dims)):
        parser.error("--max-sweeps takes one value or one per bond")
    if list(args.bond_dims) != sorted(set(args.bond_dims)):
        parser.error("--bond-dims must increase")
    if args.chunk < 1 or args.noisy_sweeps < 0:
        parser.error("--chunk >= 1, --noisy-sweeps >= 0")
    return args


def run_npz(path, gs, energy, discarded, state, densities, multiplets, source, **extra):
    """A run npz in cylinder_pumping.py's format (the keys hofstadter_cylinder_trial.py --su2-mps reads)."""
    np.savez(path, Lx=gs["Lx"], Ly=gs["Ly"], U=gs["U"], energy=np.array([energy]), discarded=np.array([discarded]),
             done=np.array([state]), n_up=densities / 2, n_dn=densities / 2, multiplets=int(multiplets),
             source=str(source), **extra)


def extrapolate(points):
    """Linear fit E = E_0 + a delta over (delta, E) points; returns (E_0, a)."""
    delta, energy = np.asarray(points, float).T
    a, e0 = np.polyfit(delta, energy, 1)
    return float(e0), float(a)


def main(argv=None):
    args = parse_args(argv)
    Lx, Ly = args.Lx, args.Ly
    n = Lx * Ly
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    current, current_npz = out.with_name(out.name + "_mps"), out.with_name(out.name + ".npz")
    history_npz = out.with_name(out.name + "_history.npz")
    max_sweeps = args.max_sweeps * len(args.bond_dims) if len(args.max_sweeps) == 1 else args.max_sweeps

    start_npz = args.start.with_name(args.start.name.removesuffix("_mps") + ".npz")
    gs = dict(np.load(start_npz, allow_pickle=False))
    if int(gs["Lx"]) != Lx or int(gs["Ly"]) != Ly:
        raise SystemExit(f"{start_npz} is a YC{int(gs['Ly'])}x{int(gs['Lx'])} run, not YC{Ly}x{Lx}")
    U = float(gs["U"])
    h = triangular_flux_cylinder(Lx, Ly, t=args.t, flux=args.flux, phi_up=0.0, gauge="divic")
    h = h[0] if h.ndim == 3 else h

    threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch /= f"su2_reference_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    scratch.mkdir(parents=True, exist_ok=True)
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=threads,
                        stack_mem=int(os.environ.get("STACK_GB", 16)) << 30)
    driver.initialize_system(n_sites=n, n_elec=n, spin=0)  # one electron per site, singlet (as cylinder_pumping.py)
    mpo = su2_hamiltonian_mpo(driver, h, U)
    identity = driver.get_identity_mpo()
    print(f"YC{Ly}x{Lx}, U = {U:g}, {threads} threads, STACK_GB {os.environ.get('STACK_GB', 16)}, scratch {scratch}; "
          f"bonds {args.bond_dims}, {args.noisy_sweeps} noisy half-sweeps (noise {args.noise:g}) and at most "
          f"{max_sweeps} noiseless ones (tol {args.tol:g}), checkpoint every {args.chunk}", flush=True)

    # the start, or the last checkpoint (the loaded state's <H> checked against its run npz: h1, gauge, U and state)
    clock = time.perf_counter()
    pending = current.with_name(current.name + ".new")  # save_state writes here, removes the old copy, renames
    if history_npz.exists() and not current.is_dir():
        if not pending.is_dir():
            raise SystemExit(f"{history_npz} exists but {current} does not: refusing to start over from --start")
        pending.rename(current)  # killed between the removal and the rename: the new copy is complete
        print(f"recovered the checkpoint from {pending}", flush=True)
    resume = current.is_dir() and history_npz.exists()
    if resume:
        record = dict(np.load(history_npz, allow_pickle=False))
        history = {k: list(record[k]) for k in HISTORY}
        bonds = {k: list(record[k]) for k in BONDS}
        last = args.bond_dims[-1]
        if last in bonds["done_bond"]:  # the last bond, not converged, and a rerun allows more half-sweeps: reopened
            i = bonds["done_bond"].index(last)
            quiet_done = sum(1 for b, z in zip(history["bond"], history["noise"]) if b == last and z == 0)
            if not bonds["done_converged"][i] and quiet_done < max_sweeps[-1]:
                for key in BONDS:
                    bonds[key].pop(i)
                print(f"bond {last} ended NOT CONVERGED after {quiet_done} noiseless half-sweeps; --max-sweeps now "
                      f"allows {max_sweeps[-1]}: continuing it", flush=True)
        if set(args.bond_dims) <= {int(b) for b in bonds["done_bond"]}:  # a continuation job after the end: no load
            print(f"{history_npz}: bonds {args.bond_dims} all finished; nothing to do", flush=True)
            return
        run = dict(np.load(current_npz, allow_pickle=False))
        densities = np.asarray(run["n_up"]) * 2
        ket = load_saved_mps(driver, scratch, current)
        source = current
    else:
        history = {k: [] for k in HISTORY}
        bonds = {k: [] for k in BONDS}
        run = gs
        densities = np.asarray(gs["n_up"]) + np.asarray(gs["n_dn"])
        ket = load_saved_mps(driver, scratch, args.start)
        source = args.start
    energy = expectation_energy(driver, mpo, identity, ket)
    print(f"{'resumed from the checkpoint' if resume else 'start'} {source}: {ket.info.get_max_bond_dimension()} "
          f"multiplets, <H> = {energy.real:.10f} ({time.perf_counter() - clock:.0f} s to load and measure); "
          f"{len(history['energy'])} half-sweeps done, bonds finished {[int(b) for b in bonds['done_bond']]}",
          flush=True)
    check_run_energy(energy, run)
    start_point = None
    if "discarded" in gs and np.ravel(gs["discarded"]).size:  # the start's own (discarded weight, energy)
        start_point = (float(np.ravel(gs["discarded"])[-1]), float(np.ravel(gs["energy"])[-1]))

    def save_history(**extra):
        np.savez(history_npz, **{k: np.asarray(v) for k, v in history.items()},
                 **{k: np.asarray(v) for k, v in bonds.items()}, start=str(args.start), Lx=Lx, Ly=Ly, U=U, **extra)

    def sweeps(D, k, noise):
        """k half-sweeps at bond D (one block2 call), recorded and checkpointed."""
        clock = time.perf_counter()
        driver.dmrg(mpo, ket, n_sweeps=k, bond_dims=[D] * k, noises=[noise] * k, thrds=[1e-8 if noise else 1e-10] * k,
                    tol=0.0, iprint=2)
        seconds = (time.perf_counter() - clock) / k
        _, dws, energies = driver.get_dmrg_results()
        for e, dw in zip(list(energies)[-k:], list(np.ravel(dws))[-k:]):
            for key, value in zip(HISTORY, (D, noise, complex(np.ravel(e)[0]).real, float(dw), seconds)):
                history[key].append(value)
        save_state(driver, scratch, ket, current)
        run_npz(current_npz, gs, history["energy"][-1], history["discarded"][-1], "not converged", densities,
                ket.info.get_max_bond_dimension(), args.start, bond=D)
        save_history()
        print(f"bond {D}, noise {noise:g}: {k} half-sweep(s), {seconds:.0f} s each, E = {history['energy'][-1]:.10f}, "
              f"discarded {history['discarded'][-1]:.2e}; checkpoint saved ({len(history['energy'])} half-sweeps in "
              f"all)", flush=True)

    for D, quiet_max in zip(args.bond_dims, max_sweeps):
        if D in bonds["done_bond"]:
            continue
        at_d = [i for i, b in enumerate(history["bond"]) if b == D]
        noisy_done = sum(1 for i in at_d if history["noise"][i] > 0)
        while noisy_done < args.noisy_sweeps:
            k = min(args.chunk, args.noisy_sweeps - noisy_done)
            sweeps(D, k, args.noise)
            noisy_done += k
        while True:
            quiet = [history["energy"][i] for i, b in enumerate(history["bond"]) if b == D and history["noise"][i] == 0]
            converged = len(quiet) >= 2 and abs(quiet[-1] - quiet[-2]) < args.tol
            if converged or len(quiet) >= quiet_max:
                break
            sweeps(D, min(args.chunk, quiet_max - len(quiet)), 0.0)

        # the end of bond D: <H> of the truncated state, the spin-traced densities, the state kept as a parent
        clock = time.perf_counter()
        expectation = expectation_energy(driver, mpo, identity, ket).real
        norm = complex(driver.expectation(ket, identity, ket)).real
        densities = np.real(np.asarray(driver.get_npdm(ket, pdm_type=1, mask=[0, 0]))).reshape(-1) / norm
        last = [i for i, b in enumerate(history["bond"]) if b == D][-1]
        e_sweep, dw = history["energy"][last], history["discarded"][last]
        kept = out.with_name(f"{out.name}_D{D}_mps")
        save_state(driver, scratch, ket, kept)
        run_npz(kept.with_name(kept.name.removesuffix("_mps") + ".npz"), gs, expectation, dw,
                "converged" if converged else "not converged", densities, ket.info.get_max_bond_dimension(),
                args.start, sweep_energy=e_sweep, bond=D)
        for key, value in zip(BONDS, (D, e_sweep, dw, expectation, converged, len([b for b in history["bond"]
                                                                                    if b == D]))):
            bonds[key].append(value)
        points = ([start_point] if start_point else []) + list(zip(bonds["done_discarded"], bonds["done_energy"]))
        fit = extrapolate(points) if len(points) >= 2 else (np.nan, np.nan)
        fit2 = extrapolate(points[-2:]) if len(points) >= 2 else (np.nan, np.nan)
        save_history(extrapolated=fit[0], slope=fit[1], extrapolated_last2=fit2[0])
        print(f"BOND {D} {'CONVERGED' if converged else 'NOT CONVERGED'}: last noiseless half-sweep E = {e_sweep:.10f}, "
              f"discarded {dw:.2e}; <H> of the state = {expectation:.10f}; N = {densities.sum():.8f}; kept in {kept} "
              f"({time.perf_counter() - clock:.0f} s to measure and save)", flush=True)
        print("  extrapolation E = E_0 + a delta over (delta, E) = "
              + ", ".join(f"({d:.2e}, {e:.8f})" for d, e in points)
              + f": all points E_0 = {fit[0]:.8f} (a = {fit[1]:.2f}), last two E_0 = {fit2[0]:.8f}", flush=True)
    print(f"done: bonds {[int(b) for b in bonds['done_bond']]}", flush=True)


if __name__ == "__main__":
    main()
