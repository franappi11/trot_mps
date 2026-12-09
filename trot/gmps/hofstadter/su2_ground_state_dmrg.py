"""SU(2) DMRG ground state of the pi/2-flux triangular Hofstadter-Hubbard model on a YC cylinder, from scratch, at one
electron per site or with --holes fewer electrons (an even number of electrons, total spin 0), checkpointed: a rerun
with the same --out resumes from the last checkpoint.

cylinder_pumping.py --stage gs --su2 runs only at one electron per site (and is not changed); this is its schedule at
any even electron number N_e = Lx Ly - holes:
1. seed: U = 0 DMRG from a random MPS at the first bond (--seed-sweeps half-sweeps with noise 1e-4, 1e-5, then none),
   checked against the free fermions with the same electron number (the N_e / 2 lowest orbitals of each spin);
2. U ramp: U k / u_steps for k = 1 .. u_steps - 1, --ramp-sweeps half-sweeps each at the first bond, noise 1e-5;
3. bond ramp at U: --bond-sweeps half-sweeps at each bond with noise (1e-5; 1e-6 at the last bond). At every bond but
   the last, --point-sweeps more without noise: their last (discarded weight, energy) is a point of the extrapolation;
4. noiseless half-sweeps at the last bond, in calls of --chunk half-sweeps (a checkpoint after each), until two
   consecutive ones differ by less than --tol (at most --max-sweeps).
At the end: <H> of the state, its spin-traced densities, the holes per ring (Ly minus the ring's electrons; one electron
per site is neutral) and E(discarded) = E_0 + a delta fitted over the points (every bond's, the last one's from step 4):
a rough reference for the CPMC bias.

Outputs (path stem --out):
- <out>_mps/: the state (block2 tag SAVED, cylinder_pumping.py's format), rewritten at every checkpoint;
- <out>.npz: the run npz in cylinder_pumping.py's format (Lx, Ly, U, energy, discarded, done, n_up, n_dn), which
  hofstadter_cylinder_trial.py --su2-mps reads (with --n-up / --n-down N_e / 2), plus holes, n_elec, the per-half-sweep
  history (h_stage, h_bond, h_noise, h_u, h_energy, h_discarded, h_seconds), the extrapolation points and fit,
  expectation (<H> at the end) and holes_per_ring. done ends with "converged" (|DE| < tol) or "not converged"
  (--max-sweeps reached: hofstadter_cylinder_trial.py then needs --allow-unconverged; a rerun with a larger
  --max-sweeps continues the noiseless half-sweeps).

    python su2_ground_state_dmrg.py --Ly 5 --Lx 40 --U 15 --holes 2 --bond-dims 250 500 1000 \\
        --out .../YC5x40/h2/gs_YC5x40_U15_h2_su2

Environment: OMP_NUM_THREADS (threads), STACK_GB (block2 memory in GB), B2_SCRATCH or TMPDIR (block2 scratch: the
environments of every site, on local disk).
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root

from pyblock2.driver.core import DMRGDriver, SymmetryTypes  # noqa: E402

from trot.gmps.hofstadter.gaussian_seed import densities as orbital_densities  # noqa: E402
from trot.gmps.hofstadter.gaussian_seed import fill_orbitals  # noqa: E402
from trot.gmps.hofstadter.hofstadter_cylinder_trial import (  # noqa: E402
    expectation_energy,
    load_saved_mps,
    save_state,
    su2_hamiltonian_mpo,
)
from trot.ham.flux_lattices import triangular_flux_cylinder  # noqa: E402

HISTORY = ("stage", "bond", "noise", "u", "energy", "discarded", "seconds")  # one entry per half-sweep
EDGE_RINGS = 4  # rings counted as an edge in the hole summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--Lx", type=int, required=True, help="rings")
    parser.add_argument("--Ly", type=int, required=True, help="circumference (sites per ring), >= 3")
    parser.add_argument("--U", type=float, required=True)
    parser.add_argument("--holes", type=int, default=0, help="electrons below one per site (N_e = Lx Ly - holes)")
    parser.add_argument("--out", type=Path, required=True, help="path stem of the outputs: <out>_mps/, <out>.npz")
    parser.add_argument("--bond-dims", type=int, nargs="+", default=[250, 500, 1000],
                        help="multiplets, increasing: the bond ramp at U (the first is also the seed's and the U ramp's)")
    parser.add_argument("--seed-sweeps", type=int, default=10, help="U = 0 half-sweeps from the random MPS")
    parser.add_argument("--u-steps", type=int, default=4, help="U is raised as U k / u_steps, k = 1 .. u_steps")
    parser.add_argument("--ramp-sweeps", type=int, default=4, help="half-sweeps at each intermediate U")
    parser.add_argument("--bond-sweeps", type=int, default=4, help="half-sweeps with noise at each bond of the ramp")
    parser.add_argument("--point-sweeps", type=int, default=2,
                        help="noiseless half-sweeps after the noisy ones at every bond but the last (0: none): the "
                             "extrapolation's points")
    parser.add_argument("--max-sweeps", type=int, default=24, help="noiseless half-sweeps at the last bond at most")
    parser.add_argument("--tol", type=float, default=1e-6, help="|DE| between two noiseless half-sweeps: converged")
    parser.add_argument("--chunk", type=int, default=2, help="noiseless half-sweeps per block2 call (= per checkpoint)")
    parser.add_argument("--seed-tol", type=float, default=3e-3,
                        help="warn if the U = 0 seed is more than this x |E_free| above the free fermions (stop above "
                             "0.05)")
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--flux", type=float, default=np.pi / 2, help="flux per triangle")
    args = parser.parse_args(argv)
    n = args.Lx * args.Ly
    if args.Ly < 3 or args.Lx < 2:
        parser.error("Ly >= 3 (smaller rings double the bonds), Lx >= 2")
    if not 0 <= args.holes < n or (n - args.holes) % 2:
        parser.error(f"--holes {args.holes}: an even number of electrons (total spin 0) between 2 and {n}")
    if list(args.bond_dims) != sorted(set(args.bond_dims)):
        parser.error("--bond-dims must increase")
    if min(args.u_steps, args.chunk, args.max_sweeps, args.seed_sweeps) < 1 or args.point_sweeps < 0:
        parser.error("--u-steps, --chunk, --max-sweeps, --seed-sweeps >= 1; --point-sweeps >= 0")
    return args


def extrapolate(points):
    """Linear fit E = E_0 + a delta over (delta, E) points; (E_0, a), or NaNs with fewer than two points."""
    if len(points) < 2:
        return float("nan"), float("nan")
    delta, energy = np.asarray(points, float).T
    a, e0 = np.polyfit(delta, energy, 1)
    return float(e0), float(a)


def main(argv=None):
    args = parse_args(argv)
    Lx, Ly, U = args.Lx, args.Ly, args.U
    n = Lx * Ly
    n_elec = n - args.holes
    M = list(args.bond_dims)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    state_dir, run_path = out.with_name(out.name + "_mps"), out.with_name(out.name + ".npz")
    pending = state_dir.with_name(state_dir.name + ".new")  # save_state writes here, removes the old copy, renames

    # the record of an earlier run with the same --out: the same system, else stop
    record = dict(np.load(run_path, allow_pickle=False)) if run_path.exists() else {}
    if record:
        same = (int(record["Lx"]), int(record["Ly"]), float(record["U"]), int(record["holes"]))
        if same != (Lx, Ly, U, args.holes):
            raise SystemExit(f"{run_path} is (Lx, Ly, U, holes) = {same}, not {(Lx, Ly, U, args.holes)}")
        if [int(b) for b in record["bond_dims"]] != M:
            raise SystemExit(f"{run_path} ran bonds {[int(b) for b in record['bond_dims']]}, not {M}")
    done = [str(x) for x in record.get("done", [])]
    history = {k: list(record.get(f"h_{k}", [])) for k in HISTORY}
    history["stage"] = [str(s) for s in history["stage"]]
    points = [tuple(float(x) for x in p) for p in np.asarray(record.get("points", np.zeros((0, 2)))).reshape(-1, 2)]

    def quiet_energies():
        return [e for s, e in zip(history["stage"], history["energy"]) if s == "final"]

    if done and done[-1] in ("converged", "not converged"):
        if done[-1] == "converged" or len(quiet_energies()) >= args.max_sweeps:
            print(f"{run_path} is complete ({done[-1]}, {len(quiet_energies())} noiseless half-sweeps at bond {M[-1]}, "
                  f"<H> = {float(record['expectation']):.10f}); nothing to do", flush=True)
            return
        print(f"{run_path} ended NOT CONVERGED after {len(quiet_energies())} noiseless half-sweeps; --max-sweeps now "
              f"allows {args.max_sweeps}: continuing them", flush=True)
        done.pop()
    if done and not state_dir.is_dir():
        if not pending.is_dir():
            raise SystemExit(f"{run_path} says {done} but {state_dir} does not exist: refusing to start over")
        pending.rename(state_dir)  # killed between the removal and the rename: the new copy is complete
        print(f"recovered the checkpoint from {pending}", flush=True)

    h = triangular_flux_cylinder(Lx, Ly, t=args.t, flux=args.flux, phi_up=0.0, gauge="divic")
    h = h[0] if h.ndim == 3 else h
    ring = np.repeat(np.arange(Lx), Ly)  # ring x of site x Ly + y

    threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch /= f"su2_gs_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    scratch.mkdir(parents=True, exist_ok=True)
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=threads,
                        stack_mem=int(os.environ.get("STACK_GB", 16)) << 30)
    driver.initialize_system(n_sites=n, n_elec=n_elec, spin=0)  # a singlet with N_e electrons
    identity = driver.get_identity_mpo()
    mpo = su2_hamiltonian_mpo(driver, h, U)
    print(f"YC{Ly}x{Lx}, U = {U:g}, {args.holes} holes (N_e = {n_elec}, singlet), {threads} threads, STACK_GB "
          f"{os.environ.get('STACK_GB', 16)}, scratch {scratch}; bonds {M}: seed {args.seed_sweeps} half-sweeps, U ramp "
          f"{args.u_steps} steps x {args.ramp_sweeps}, {args.bond_sweeps} noisy (+ {args.point_sweeps} noiseless) per "
          f"bond, at most {args.max_sweeps} noiseless at {M[-1]} (tol {args.tol:g}, chunks of {args.chunk})",
          flush=True)

    def write_run(**extra):
        record.update(extra, Lx=Lx, Ly=Ly, U=U, holes=args.holes, n_elec=n_elec, bond_dims=np.array(M),
                      done=np.array(done), points=np.array(points, float).reshape(-1, 2),
                      energy=np.array(history["energy"], float), discarded=np.array(history["discarded"], float),
                      **{f"h_{k}": np.asarray(v) for k, v in history.items()})
        tmp = run_path.with_name(run_path.stem + ".tmp.npz")  # written whole, then renamed: never half a record
        np.savez(tmp, **record)
        os.replace(tmp, run_path)

    def checkpoint(ket, step=None, **extra):
        if step is not None:
            done.append(step)
        save_state(driver, scratch, ket, state_dir)
        write_run(**extra)
        print(f"checkpoint{f' after {step}' if step else ''} ({len(history['energy'])} half-sweeps in all)", flush=True)

    def sweeps(stage, ket, sweep_mpo, u, bonds, noises, thrd):
        """One block2 dmrg call (tol 0: every half-sweep runs), each half-sweep recorded."""
        start = time.perf_counter()
        k = len(bonds)
        driver.dmrg(sweep_mpo, ket, n_sweeps=k, bond_dims=bonds, noises=noises, thrds=[thrd] * k, tol=0.0, iprint=2)
        seconds = (time.perf_counter() - start) / k
        _, dws, energies = driver.get_dmrg_results()
        for e, dw, bond, noise in zip(list(energies)[-k:], list(np.ravel(dws))[-k:], bonds, noises):
            for key, value in zip(HISTORY, (stage, bond, noise, u, complex(np.ravel(e)[0]).real, float(dw), seconds)):
                history[key].append(value)
        print(f"{stage} (U = {u:g}, bond {bonds[-1]}, noise {noises[-1]:g}): {k} half-sweeps, {seconds:.0f} s each, "
              f"E = {history['energy'][-1]:.10f}, discarded {history['discarded'][-1]:.2e}", flush=True)

    def measure(ket):
        """Spin-traced site densities n_i (n_up = n_dn = n_i / 2 in the singlet), normalised by <ket|ket>."""
        norm = complex(driver.expectation(ket, identity, ket)).real
        density = np.real(np.asarray(driver.get_npdm(ket, pdm_type=1, mask=[0, 0]))).reshape(-1) / norm
        if density.shape != (n,) or abs(density.sum() - n_elec) > 1e-6:
            raise SystemExit(f"densities of shape {density.shape} summing to {density.sum():.8f}, not {n_elec}")
        return density

    start = time.perf_counter()
    if "seed" not in done:
        C0, free = fill_orbitals(h, n_elec // 2, ring, "lowest")
        e_free = 2 * free["energy"]
        ket = driver.get_random_mps(tag="KET", bond_dim=M[0], nroots=1)
        k = args.seed_sweeps
        noises = [1e-4] * (k // 3) + [1e-5] * (k // 3) + [0.0] * (k - 2 * (k // 3))
        sweeps("seed", ket, su2_hamiltonian_mpo(driver, h, 0.0), 0.0, [M[0]] * k, noises, 1e-8)
        e_seed = history["energy"][-1]
        scale = max(1.0, abs(e_free))
        rel = (e_seed - e_free) / scale
        print(f"U = 0 seed: E = {e_seed:.10f}, free fermions {e_free:.10f}, difference {e_seed - e_free:.2e} "
              f"({rel:.1e} x |E|; gap at the Fermi level {free['gap']:.3e}, degenerate levels {free['degenerate']})",
              flush=True)
        if e_seed < e_free - 1e-8 * scale:
            raise SystemExit("the seed is below the free-fermion ground state: a convention is wrong")
        if rel > 0.05:
            raise SystemExit("the U = 0 DMRG is far above the free fermions: not converged")
        if rel > args.seed_tol:
            print(f"WARNING: the U = 0 seed is {rel:.1e} x |E| above the free fermions (> --seed-tol {args.seed_tol:g}):"
                  " truncated or not converged; the ramps continue from it", flush=True)
        density = measure(ket)
        print(f"seed densities against the free fermions': max |dn| = "
              f"{np.abs(density - 2 * orbital_densities(C0)).max():.1e}", flush=True)
        checkpoint(ket, "seed", e_free=e_free, seed_relative=rel, free_gap=free["gap"],
                   free_degenerate=free["degenerate"], n_up=density / 2, n_dn=density / 2)
    else:
        ket = load_saved_mps(driver, scratch, state_dir)
        print(f"resumed {state_dir} after {done[-1]} ({ket.info.get_max_bond_dimension()} multiplets, "
              f"{len(history['energy'])} half-sweeps done; {time.perf_counter() - start:.0f} s to load)", flush=True)

    for k in range(1, args.u_steps):  # U raised at the first bond, from the U = 0 seed
        step = f"U{k}"
        if step in done:
            continue
        u_k = U * k / args.u_steps
        r = args.ramp_sweeps
        sweeps(step, ket, su2_hamiltonian_mpo(driver, h, u_k), u_k, [M[0]] * r, [1e-5] * r, 1e-8)
        checkpoint(ket, step)

    for i, bond in enumerate(M):  # the bond ramp at U
        last = i == len(M) - 1
        if f"M{bond}" not in done:
            k = args.bond_sweeps
            sweeps(f"M{bond}", ket, mpo, U, [bond] * k, [1e-6 if last else 1e-5] * k, 1e-8)
            checkpoint(ket, f"M{bond}")
        if not last and args.point_sweeps and f"P{bond}" not in done:
            k = args.point_sweeps
            sweeps(f"P{bond}", ket, mpo, U, [bond] * k, [0.0] * k, 1e-10)
            points.append((history["discarded"][-1], history["energy"][-1]))
            checkpoint(ket, f"P{bond}")

    quiet = quiet_energies()  # noiseless half-sweeps at the last bond until |DE| < tol
    while True:
        converged = len(quiet) >= 2 and abs(quiet[-1] - quiet[-2]) < args.tol
        if converged or len(quiet) >= args.max_sweeps:
            break
        k = min(args.chunk, args.max_sweeps - len(quiet))
        sweeps("final", ket, mpo, U, [M[-1]] * k, [0.0] * k, 1e-10)
        quiet = quiet_energies()
        checkpoint(ket)

    clock = time.perf_counter()
    expectation = expectation_energy(driver, mpo, identity, ket).real
    density = measure(ket)
    holes_ring = Ly - density.reshape(Lx, Ly).sum(axis=1)
    e = min(EDGE_RINGS, Lx // 2)
    fit_points = points + [(history["discarded"][-1], quiet[-1])]
    fit, fit2 = extrapolate(fit_points), extrapolate(fit_points[-2:])
    state = "converged" if converged else "not converged"
    checkpoint(ket, state, expectation=expectation, n_up=density / 2, n_dn=density / 2, holes_per_ring=holes_ring,
               fit_points=np.array(fit_points, float), extrapolated=fit[0], slope=fit[1], extrapolated_last2=fit2[0],
               converged=converged, final_half_sweeps=len(quiet))
    print(f"GROUND STATE {state.upper()} after {len(quiet)} noiseless half-sweeps at bond {M[-1]} (last |DE| "
          f"{abs(quiet[-1] - quiet[-2]) if len(quiet) > 1 else float('nan'):.1e}, tol {args.tol:g}): last half-sweep "
          f"E = {quiet[-1]:.10f}, discarded {history['discarded'][-1]:.2e}; <H> of the state = {expectation:.10f}; "
          f"N = {density.sum():.8f} ({time.perf_counter() - clock:.0f} s to measure)", flush=True)
    print(f"holes per ring (Ly - electrons of the ring), rings 0 .. {Lx - 1}: "
          + " ".join(f"{x:+.3f}" for x in holes_ring), flush=True)
    print(f"holes in the outer {e} rings: left {holes_ring[:e].sum():+.4f}, right {holes_ring[-e:].sum():+.4f}; bulk "
          f"{holes_ring[e:Lx - e].sum():+.4f} (total {holes_ring.sum():+.4f}); site densities in "
          f"[{density.min():.4f}, {density.max():.4f}]", flush=True)
    print("extrapolation E = E_0 + a delta over (delta, E) = " + ", ".join(f"({d:.2e}, {x:.8f})" for d, x in fit_points)
          + f": all points E_0 = {fit[0]:.8f} (a = {fit[1]:.2f}), last two E_0 = {fit2[0]:.8f}", flush=True)
    shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
