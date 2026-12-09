"""MPS-CPMC for the Hubbard model on any lattice, CPU or GPU: one run per invocation, through trot's driver.

The lattice is given by its one-body matrix h1, built from --L (open chain), --Lx/--Ly with --bx/--by (square
lattice: open, periodic or antiperiodic sides; site x * Ly + y) or read from --h1 FILE.npy. Everything else follows
from h1 (trot.gmps.trials.describe_h1 names the run and its cache files and picks the DMRG defaults), so a chain and
a lattice run the same code: DMRG trial (cached), optional spin rotation, trot.gmps.driver.prepare_mps_cpmc and
run_prepared, on the batched engine of trot/gmps/engine.py.

Outputs in --out: <tag>.log (this run's output), blocks.jsonl (every block as it finishes), results.jsonl (one record
per finished run), and with --save-walkers <tag>_walkers.npz (every block's walkers) and dmrg_trial_<lattice>_U<U>_
chi<chi>[_rot..].npz (the trial in the notebooks' format). The run tag and the file names are those of the earlier
run_mps_sweep_gpu.py (chain) and run_sq_sweep_gpu.py (square lattice).

    python run_mps_cpmc.py --L 100 --U 8 --trial-chi 16 --chi-w 32 --walkers 400 --eql 200 --blocks 400 \\
        --dt 0.005 --dmrg-sweeps 30 --dmrg-init warm --trial-cache trial_cache_warm --out /mnt/ceph/.../L100_U8_warm
    python run_mps_cpmc.py --Lx 4 --Ly 4 --U 8 --trial-chi 256 --chi-w 32 --orbital-plan adaptive ...
    python run_mps_cpmc.py --Lx 8 --Ly 8 --U 8 --trial-chi 512 --dmrg-mpo terms --cache-htrial --prepare-only

The DMRG trial starts from the Neel product state wherever h1 and the electron counts define one (--dmrg-init auto,
the default; any bipartite lattice, with holes or doublons away from half filling), else from a random MPS; its
cache name ends in _neel.
--dmrg-init random reproduces the earlier random-start trials and their cache names, and --dmrg-init warm loads a
build_warm_trials.py trial (_warm) and never runs DMRG.

--prepare-only builds (or loads) the DMRG trial and, with --cache-htrial, the block-form H|trial>, then stops: the
CPU part of a large-lattice run, done once for every GPU run of that trial. --dmrg-reference runs a DMRG reference
energy instead (the former mps_cpmc_2d.py dmrg mode), for any lattice:

    python run_mps_cpmc.py --Lx 4 --Ly 4 --U 8 --trial-chi 2000 --dmrg-bdims 500 1000 2000 --dmrg-reference --out ...

--trial-file FILE.npz runs a trial made elsewhere (trot.gmps.trials.save_trial_file: e.g. a block2 SZ|CPX DMRG of
the pi/2-flux triangular Hofstadter-Hubbard cylinder, hofstadter/hofstadter_cylinder_trial.py) with the h1, U
and electron counts stored in the file; no DMRG runs, and --trial-chi is only a label. A complex trial or h1 runs with
complex walkers and the phaseless constraint (trot.gmps.engine.constrain_ratio); a per-spin (2, L, L) h1 and a
per-site U are allowed. --observables adds measured observables (szsz, spin_density, one_body, spsm; the last two
with --two-point-range), saved per block to <tag>_observables.npz:

    python run_mps_cpmc.py --trial-file yc3x12_U8.npz --trial-chi 512 --chi-w 32 --observables spin_density one_body \\
        --two-point-range 4 --out ...

--observables entanglement measures the mixed reduced density matrices at --entanglement-cuts (default: the cuts of
arXiv:2510.19907, from the trial file's Lx and Ly); the file then also holds the trial's Gram matrices at the cuts, and
hofstadter/hofstadter_observables.py gives the trial, mixed and extrapolated entanglement entropies and spectra
(trot.gmps.entanglement). The log prints the trial's entropies at start and a summary at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent


def add_lattice_arguments(parser):
    lattice = parser.add_argument_group("lattice (one of --L, --Lx/--Ly, --h1)")
    lattice.add_argument("--L", type=int, default=None, help="open chain of L sites")
    lattice.add_argument("--Lx", type=int, default=None)
    lattice.add_argument("--Ly", type=int, default=None)
    lattice.add_argument("--bx", default="open", choices=["open", "periodic", "antiperiodic"], help="boundary along x")
    lattice.add_argument("--by", default="open", choices=["open", "periodic", "antiperiodic"], help="boundary along y")
    lattice.add_argument("--h1", default=None,
                         help="one-body matrix from an .npy file: (L, L) or (2, L, L) per spin, real symmetric or "
                              "complex Hermitian (complex: only with a trial file, pyblock3's DMRG is real)")
    lattice.add_argument("--trial-file", default=None,
                         help="trial and Hamiltonian (h1, U, electrons) from a trot.gmps.trials.save_trial_file npz; "
                              "no DMRG")
    lattice.add_argument("--hopping", type=float, default=1.0)
    lattice.add_argument("--U", type=float, default=4.0)
    lattice.add_argument("--n-up", type=int, default=None, help="default: half filling")
    lattice.add_argument("--n-down", type=int, default=None, help="default: half filling")


def check_lattice_arguments(parser, args):
    given = sum(x is not None for x in (args.L, args.Lx or args.Ly, args.h1, getattr(args, "trial_file", None)))
    if given != 1 or (args.Lx is None) != (args.Ly is None):
        parser.error("give exactly one lattice: --L, --Lx with --Ly, --h1, or --trial-file")


def add_trial_arguments(group):
    """The trial's options except --trial-chi (one value here, several in the benchmark)."""
    group.add_argument("--dmrg-sweeps", type=int, default=None, help="default: 20 on a chain, 14 otherwise")
    group.add_argument("--dmrg-seed", type=int, default=0)
    group.add_argument("--dmrg-init", default="auto", choices=["auto", "neel", "random", "warm"],
                       help="DMRG initial state: auto = the Neel product state where defined, else random; warm = "
                            "load a build_warm_trials.py trial (_warm) from --trial-cache, never run DMRG")
    group.add_argument("--dmrg-mpo", default=None, choices=["terms", "qc"], help="default: terms on a chain, qc else")
    group.add_argument("--dmrg-bdims", type=int, nargs="*", default=[], help="bond-dimension ramp (plain schedule)")
    group.add_argument("--dmrg-tol", type=float, default=None, help="default: none on a chain, 1e-6 otherwise")
    group.add_argument("--trial-cache", default=str(HERE / "trial_cache"))
    group.add_argument("--cache-htrial", action="store_true",
                       help="block-form H|trial>, made once and cached next to the trial (6x6 and larger); with "
                            "--trial-rotation only for --rotated-trial as_is (the cache is rotated on loading)")
    group.add_argument("--trial-rotation", type=float, default=0.0,
                       help="rotate the trial by exp(-i beta S^y), degrees (90: one-node spin projection)")
    group.add_argument("--rotated-trial", default="projected", choices=["projected", "as_is"])
    group.add_argument("--natural-rdm1", default="after", choices=["after", "before"],
                       help="natural orbitals of the trial's rdm1 after or before the rotation")


def add_walker_plan_arguments(group):
    group.add_argument("--hs-channel", default="spin", choices=["spin", "charge"],
                       help="Hubbard-Stratonovich decomposition: spin (real fields on n_up - n_dn) or charge "
                            "(spin-symmetric complex fields on n - 1 for a complex run)")
    group.add_argument("--orbital-plan", default="adaptive", choices=["adaptive", "rank_exact", "maximal"])
    group.add_argument("--plan-reference", default="natural", choices=["natural", "rhf"])
    group.add_argument("--occupation-tolerance", type=float, default=1.0e-10,
                       help="purity threshold of the adaptive walker plan (QmcParams.occupation_tolerance, "
                            "utils.make_orbital_plan): each Givens window grows until the plan's reference has a mode "
                            "this close to empty or full. Larger: smaller windows, fewer gates and a cheaper "
                            "conversion, but more plan loss for walkers away from the reference (a physics setting: "
                            "check the energies against the default 1e-10; bench_mps_cpmc.py --tolerance-scan sizes it)")
    group.add_argument("--walker-start", default="natural", choices=["natural", "rhf", "neel", "uhf"],
                       help="the determinant every walker starts from: the trial rdm1's natural orbitals, the "
                            "free-fermion one, or a Neel-like product state (dmrg.neel_like_states: the Neel state on "
                            "a bipartite h1, the sites alternating along the MPS order on a frustrated one) dressed "
                            "by exp(-tau h1), --neel-tau, or pyscf's UHF of the Hubbard model from that pattern "
                            "(uhf_start)")
    group.add_argument("--neel-tau", type=float, default=None,
                       help="--walker-start neel: tau of the dressing exp(-tau h1) (default 1 / U: the hops to first "
                            "order in t / U; 0: the bare product state, not a usable start in the production plans)")
    group.add_argument("--e-estimate-start", default="trial", choices=["trial", "walkers"],
                       help="where the energy estimate (population-control and outlier reference) starts: the trial's "
                            "<T|H|T> (default) or the start determinant's local energy (trot's default; far off when "
                            "its overlap is tiny: YC5x40 U15). driver.prepare_mps_cpmc e_estimate_start")


def add_engine_arguments(group):
    group.add_argument("--linalg", default=None, help=argparse.SUPPRESS)  # accepted, unused: always batched
    group.add_argument("--walker-qr", default="auto", choices=["auto", "cholesky", "native"])
    group.add_argument("--energy", default="blocked", choices=["blocked", "dense", "two_point"],
                       help="blocked: the charge-labelled H|trial> (with --cache-htrial on large lattices); two_point: no "
                            "H|trial> at all, the local energy from the mixed one-body G within the hopping range and "
                            "the double occupancy (complex runs, large trials); dense: validation only")
    group.add_argument("--sector-buckets", type=int, nargs="*", default=[8, 16],
                       help="sector-class size bounds (engine.compile_circuit); none given: one class per kind")
    group.add_argument("--compile-cache", default=os.path.expanduser("~/.cache/trot_jax_compile"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_lattice_arguments(parser)
    trial = parser.add_argument_group("trial")
    trial.add_argument("--trial-chi", type=int, required=True)
    add_trial_arguments(trial)

    walkers = parser.add_argument_group("walkers and CPMC")
    walkers.add_argument("--chi-w", type=int, default=32, help="walker bond per spin channel (0: exact)")
    walkers.add_argument("--measure-chi", type=int, default=None,
                         help="walker bond of the energy and observables (default: --chi-w): the walkers propagate at "
                              "--chi-w and are converted at this bond (a sector plan) to be measured")
    walkers.add_argument("--dense", action="store_true",
                         help="dense walker legs (trot.gmps.dense_engine): bond --chi-w, each walker keeping its own "
                              "states, no frozen sector counts; needs --measure-chi")
    walkers.add_argument("--dense-move", default="gram", choices=["gram", "cans"],
                         help="how the dense conversion moves its orthogonality centre")
    walkers.add_argument("--dense-gap", type=float, default=None,
                         help="the dense gate eigh's per-charge shift in units of trace(G) (default 1e-7; dense walkers "
                              "are validated at --chi-w <= 16 only)")
    add_walker_plan_arguments(walkers)
    walkers.add_argument("--walkers", type=int, default=400)
    walkers.add_argument("--eql", type=int, default=60)
    walkers.add_argument("--blocks", type=int, default=200)
    walkers.add_argument("--steps", type=int, default=20)
    walkers.add_argument("--dt", type=float, default=0.01)
    walkers.add_argument("--weight-floor", type=float, default=1.0e-8)
    walkers.add_argument("--seed", type=int, default=1234)

    group = parser.add_argument_group("engine")
    add_engine_arguments(group)
    group.add_argument("--n-chunks", type=int, default=0, help="walker chunks; 0: trot's automatic choice")
    group.add_argument("--no-self-check", action="store_true", help="skip the start-up conversion check")
    group.add_argument("--mem-fraction", type=float, default=None, help=argparse.SUPPRESS)  # accepted, unused

    output = parser.add_argument_group("output")
    output.add_argument("--observables", nargs="*", default=[],
                        choices=["szsz", "spin_density", "one_body", "spsm", "entanglement"],
                        help="mixed estimators measured every block (real parts; one_body and spsm also Im), saved "
                             "to <out>/<tag>_observables.npz; entanglement: the mixed reduced density matrices at "
                             "--entanglement-cuts (trot.gmps.entanglement: spectra and entropies, mixed and "
                             "extrapolated)")
    output.add_argument("--two-point-range", type=int, default=0,
                        help="one_body / spsm: only |i - j| <= this (0: all pairs); 2 Ly - 1 covers the nearest-"
                             "neighbour bonds of a triangular YC cylinder of circumference Ly (the bond (x, 0) -> "
                             "(x+1, Ly-1)); with --energy two_point a shorter range is widened to the hopping's")
    output.add_argument("--observables-every", type=int, default=10,
                        help="also write <tag>_observables.npz with the blocks so far after every N-th block (the end "
                             "replaces it with the complete file), so a run stopped by its time limit keeps them; "
                             "0: only at the end")
    output.add_argument("--entanglement-cuts", type=int, nargs="+", default=None,
                        help="entanglement: sites left of each cut (after r rings of a YC cylinder: r Ly). Default: "
                             "after Lx/4, Lx/4+1, Lx/2 and Lx/2+1 rings (arXiv:2510.19907 Figs. 4-6), Lx and Ly from "
                             "the trial file's meta or the square lattice; a chain: L/4, L/2")
    output.add_argument("--out", default="mps_cpmc_runs")
    output.add_argument("--tag-suffix", default="", help="appended to the run tag")
    output.add_argument("--save-walkers", action="store_true",
                        help="every block's walkers to <out>/<tag>_walkers.npz and the trial to <out>/dmrg_trial_*.npz")
    output.add_argument("--prepare-only", action="store_true", help="build/cache the trial (and H|trial>), then stop")
    output.add_argument("--dmrg-reference", action="store_true",
                        help="only a DMRG reference energy (no cache, no CPMC): --trial-chi or the --dmrg-bdims ramp, "
                             "--dmrg-sweeps; a kind='dmrg' record goes to results.jsonl, the log to dmrg_<...>.log")
    args = parser.parse_args(argv)
    check_lattice_arguments(parser, args)
    return args


def make_h1(args) -> np.ndarray:
    from trot.ham.hubbard import hopping_matrix, square_hopping_matrix

    from trot.ham.hubbard import check_h1

    if args.L is not None:
        return hopping_matrix(args.L, args.hopping)
    if args.Lx is not None:
        return square_hopping_matrix(args.Lx, args.Ly, args.hopping, args.bx, args.by)
    if getattr(args, "trial_file", None) is not None:
        with np.load(args.trial_file, allow_pickle=False) as data:
            return check_h1(data["h1"])
    try:
        return check_h1(np.load(args.h1))  # (L, L) or (2, L, L), real symmetric or complex Hermitian
    except ValueError as error:
        raise SystemExit(f"{args.h1}: {error}") from error


def n_sites_of(h1) -> int:
    return int(np.shape(h1)[-1])


def apply_trial_file(args) -> None:
    """--trial-file: the electron counts and U of the run are the file's (its h1 is read by make_h1). --n-up/--n-down,
    if given, must agree; --U is replaced (a scalar, or the file's per-site array)."""
    with np.load(args.trial_file, allow_pickle=False) as data:
        nelec = tuple(int(x) for x in data["nelec"])
        u = np.asarray(data["u"], dtype=float)
    for name, value in (("n_up", nelec[0]), ("n_down", nelec[1])):
        given = getattr(args, name)
        if given is not None and given != value:
            raise SystemExit(f"--{name.replace('_', '-')} {given} but the trial file has {value}")
        setattr(args, name, value)
    args.U = float(u) if u.ndim == 0 else u


def u_text(u) -> str:
    """U for tags and logs: '8' for a scalar, '6-12' (min-max) for a per-site U."""
    return f"{float(u):g}" if np.ndim(u) == 0 else f"{float(np.min(u)):g}-{float(np.max(u)):g}"


def u_record(u):
    """U for the JSON records: a float, or the per-site list."""
    return float(u) if np.ndim(u) == 0 else [float(x) for x in np.asarray(u)]


def electrons(args, lattice) -> tuple[int, int]:
    n = lattice.n_sites
    return (args.n_up if args.n_up is not None else n // 2, args.n_down if args.n_down is not None else n // 2)


def dmrg_sweeps(args, lattice) -> int:
    return args.dmrg_sweeps or (20 if lattice.kind == "chain" else 14)


class RunTrial(NamedTuple):
    dmrg: Any  # trials.DmrgTrialData
    trial: Any  # MpsTrial
    info: dict  # trials.make_trial's
    htrial: tuple | None  # block-form (tensors, labels, trial_energy) with --cache-htrial
    htrial_file: Path | None
    seconds: dict  # setup time per stage


def build_trial(args, h1, lattice, nelec, chi, *, rotate=True, say=print) -> RunTrial:
    """The trial of a run: the DMRG trial (cached), with --cache-htrial the block-form H|trial> (cached, made for the
    unrotated trial and rotated here for --rotated-trial as_is), and the spin rotation; rotate=False stops before
    trials.make_trial (--prepare-only)."""
    from trot.gmps import trials

    if args.cache_htrial:  # refuse before the DMRG, not after it
        if args.energy != "blocked":
            raise SystemExit("--cache-htrial needs --energy blocked")
        if args.trial_rotation and args.rotated_trial != "as_is":
            raise SystemExit("--cache-htrial with --trial-rotation needs --rotated-trial as_is: the cached H|trial> is "
                             "relabelled and rotated for the as-is rotated trial only")
        if args.trial_rotation and getattr(args, "save_walkers", False):
            raise SystemExit("--save-walkers exports the trial with its H|trial> file, which holds the unrotated "
                             "H|trial>: not together with --cache-htrial and --trial-rotation")
    clock, seconds = time.perf_counter, {}
    if getattr(args, "trial_file", None) is not None:
        return _file_trial(args, rotate=rotate, say=say)
    start = clock()
    dmrg = trials.load_or_make_dmrg_trial(h1, args.U, nelec, chi=chi, sweeps=dmrg_sweeps(args, lattice),
                                          seed=args.dmrg_seed, init=args.dmrg_init, cache_dir=args.trial_cache,
                                          mpo=args.dmrg_mpo, bdims=tuple(args.dmrg_bdims),
                                          tol="default" if args.dmrg_tol is None else args.dmrg_tol, say=say)
    seconds["trial"] = clock() - start
    htrial, gamma, htrial_file = None, None, None
    if args.cache_htrial:
        start = clock()
        (blocks, labels), hinfo = trials.load_or_make_htrial(dmrg.path, h1, args.U, dmrg.tensors, dmrg.charges,
                                                             dmrg.variational_energy, say=say)
        htrial, gamma = (blocks, labels, hinfo["trial_energy"]), hinfo["gamma"]
        htrial_file = trials.htrial_cache_file(dmrg.path) if dmrg.path is not None else None
        seconds["htrial"] = clock() - start
    if not rotate:
        return RunTrial(dmrg, None, {}, htrial, htrial_file, seconds)
    start = clock()
    trial, info = trials.make_trial(dmrg.tensors, dmrg.charges, nelec, rotation=args.trial_rotation,
                                    rotated_trial=args.rotated_trial, natural_rdm1=args.natural_rdm1, rdm1=gamma)
    if args.trial_rotation:
        say(f"trial rotated by {args.trial_rotation:g} deg about y "
            + ("and projected onto the walkers' sector" if args.rotated_trial == "projected"
               else "and used as it is (particle-number labels)")
            + f"; natural orbitals from the trial's rdm1 {args.natural_rdm1} the rotation", flush=True)
    seconds["make_trial"] = clock() - start
    if htrial is not None and args.trial_rotation:
        # H commutes with the rotation: the rotated trial's H|trial> is the cached one, relabelled and rotated
        start = clock()
        blocks, labels = trials.rotate_htrial_blocks(htrial[0], htrial[1], args.trial_rotation)
        htrial = (blocks, labels, htrial[2])
        seconds["rotate_htrial"] = clock() - start
        say(f"cached H|trial> rotated by {args.trial_rotation:g} deg: "
            f"{sum(X.nbytes for site in blocks for X in site.values()) / 1e9:.2f} GB in blocks", flush=True)
    return RunTrial(dmrg, trial, info, htrial, htrial_file, seconds)


def _file_trial(args, *, rotate=True, say=print) -> RunTrial:
    """build_trial for --trial-file: the file's MpsTrial (trot.gmps.trials.load_trial_file), with --cache-htrial its
    block-form H|trial> cached next to the file (<file>_htrial.npz). The DmrgTrialData stands in for the DMRG trial:
    energies are the file's <T|H|T> (nan if it has none), init "file", tensors those of the file (unrotated).
    --trial-rotation BETA rotates the file's trial by exp(-i beta S^y) and uses it as it is (--rotated-trial as_is,
    particle-number labels: the walkers' (N_up, N_dn) sector projects it, so 90 deg removes every odd total spin), as
    the 2D Hubbard runs do; real or complex (Peierls-phase) trials alike. The projected form (rotation MPO) is
    real-only and builds dense tensors of bond (L + 1) x chi_T: not for these trials."""
    from trot.gmps import trials

    if args.trial_rotation and args.rotated_trial != "as_is":
        raise SystemExit("--trial-file with --trial-rotation needs --rotated-trial as_is (the projected form's rotation "
                         "MPO is real-only and dense, bond (L + 1) x chi_T)")
    clock, seconds = time.perf_counter, {}
    start = clock()
    loaded = trials.load_trial_file(args.trial_file)
    seconds["trial"] = clock() - start
    path = Path(args.trial_file).resolve()
    energy = float("nan") if loaded.energy is None else loaded.energy
    dmrg = trials.DmrgTrialData(list(loaded.trial.tensors), loaded.trial.charge_arrays(), energy, loaded.energy, path,
                                "file")
    say(f"trial from {path}: bonds max {max(loaded.trial.bond_dims)}, "
        f"{'complex' if loaded.trial.is_complex else 'real'}, nelec {loaded.nelec}, U {u_text(loaded.u)}"
        + (f", meta {loaded.meta}" if loaded.meta else ""), flush=True)
    htrial, htrial_file = None, None
    if args.cache_htrial:
        start = clock()
        gamma = np.swapaxes(np.asarray(loaded.trial.rdm1), -1, -2)  # the file's rdm1 P = gamma^T: no one_rdm sweep
        (blocks, labels), hinfo = trials.load_or_make_htrial(path, loaded.h1, loaded.u, dmrg.tensors, dmrg.charges,
                                                             None, say=say, gamma=gamma)
        htrial, htrial_file = (blocks, labels, hinfo["trial_energy"]), trials.htrial_cache_file(path)
        seconds["htrial"] = clock() - start
    if not rotate:
        return RunTrial(dmrg, None, {}, htrial, htrial_file, seconds)
    info = dict(trial_rotation=0.0, rotated_trial=None, natural_rdm1=None, sector_weight=loaded.trial.sector_weight,
                trial_file=str(path), trial_meta=loaded.meta, trial_expectations=sorted(loaded.expectations))
    trial = loaded.trial
    if args.trial_rotation:
        start = clock()
        trial, rotation = trials.make_trial(dmrg.tensors, dmrg.charges, loaded.nelec, rotation=args.trial_rotation,
                                            rotated_trial="as_is", natural_rdm1=args.natural_rdm1,
                                            rdm1=np.asarray(loaded.trial.rdm1))
        info.update(rotation)
        seconds["make_trial"] = clock() - start
        say(f"trial rotated by {args.trial_rotation:g} deg about y and used as it is (particle-number labels, bonds "
            f"max {max(trial.bond_dims)}); natural orbitals from the trial's rdm1 {args.natural_rdm1} the rotation; "
            "the file's expectations are the unrotated trial's (no extrapolated estimators)", flush=True)
        if htrial is not None:  # H commutes with the rotation: the cached H|trial>, relabelled and rotated
            start = clock()
            blocks, labels = trials.rotate_htrial_blocks(htrial[0], htrial[1], args.trial_rotation)
            htrial = (blocks, labels, htrial[2])
            seconds["rotate_htrial"] = clock() - start
    return RunTrial(dmrg, trial, info, htrial, htrial_file, seconds)


def run_tag(args, lattice) -> tuple[str, str]:
    """(run tag, rotation suffix): run_mps_sweep_gpu.py's tag on a chain, run_sq_sweep_gpu.py's on a lattice."""
    chi_w = args.chi_w if args.chi_w > 0 else "exact"
    u_part = "" if lattice.kind == "chain" and np.ndim(args.U) == 0 and args.U == 4.0 else f"_U{u_text(args.U)}"
    tag = f"{lattice.name}{u_part}_T{args.trial_chi}_w{chi_w}"
    tag += "_NOplan" if args.plan_reference == "natural" else ""
    tag += {"natural": "_NOstart", "neel": "_neel", "uhf": "_uhf"}.get(args.walker_start, "")
    tag += "" if args.orbital_plan == "adaptive" else f"_{args.orbital_plan}"
    eps = getattr(args, "occupation_tolerance", 1.0e-10)
    tag += "" if eps == 1.0e-10 else f"_eps{eps:g}"
    tag += f"_dense{'' if args.dense_move == 'gram' else args.dense_move}" if args.dense else ""
    tag += f"_m{args.measure_chi}" if args.measure_chi else ""
    tag += "_hsC" if getattr(args, "hs_channel", "spin") == "charge" else ""
    rot = ""
    if args.trial_rotation:
        rot = f"_rot{args.trial_rotation:g}" + ("_asis" if args.rotated_trial == "as_is" else "")
    tag += rot + ("_NObefore" if args.trial_rotation and args.natural_rdm1 == "before" else "")
    return tag + f"_s{args.seed}" + args.tag_suffix, rot


class Tee:
    """Write to the job's stream and to this run's log file."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def fileno(self):
        """The job stream's descriptor, for code that writes to it directly (faulthandler in the block profiler)."""
        return self.stream.fileno()

    def isatty(self):
        return self.stream.isatty()


def main(argv=None):
    args = parse_args(argv)
    from trot import config

    config.configure_once()

    from trot.gmps import trials

    if args.trial_file is not None:
        if args.dmrg_reference:
            raise SystemExit("--dmrg-reference runs pyblock3's DMRG: not with --trial-file")
        apply_trial_file(args)
    h1 = make_h1(args)
    lattice = trials.describe_h1(h1)
    tag, rot = run_tag(args, lattice)
    if args.dmrg_reference:
        if np.iscomplexobj(h1) or np.ndim(h1) == 3:
            raise SystemExit("--dmrg-reference runs pyblock3's real DMRG: a real (L, L) h1 only")
        if args.dmrg_init == "warm":
            raise SystemExit("--dmrg-reference runs DMRG: --dmrg-init auto, neel or random")
        ramp = "-".join(map(str, args.dmrg_bdims)) if args.dmrg_bdims else str(args.trial_chi)
        init = trials.resolve_trial_init(args.dmrg_init, h1, electrons(args, lattice))
        tag = (f"dmrg_{lattice.name}_U{args.U:g}_chi{ramp}_sw{dmrg_sweeps(args, lattice)}_seed{args.dmrg_seed}"
               f"{trials.INIT_TAGS[init]}")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = (out / f"{tag}.log").open("w")
    streams = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(streams[0], log), Tee(streams[1], log)
    try:
        if args.dmrg_reference:
            return _dmrg_reference(args, h1, lattice, tag, out)
        return _run(args, h1, lattice, tag, rot, out)
    finally:
        sys.stdout.flush()
        sys.stdout, sys.stderr = streams
        log.close()


def _dmrg_reference(args, h1, lattice, tag, out):
    """A DMRG reference energy for the lattice, as mps_cpmc_2d.py's dmrg mode wrote it: e_mps is <H> of the final
    MPS (variational), e_davidson the two-site energy before the last truncation."""
    from trot.gmps import driver, trials
    from trot.gmps.dmrg import dmrg_h1, dmrg_schedule, lattice_dmrg_schedule, neel_schedule

    nelec, sweeps = electrons(args, lattice), dmrg_sweeps(args, lattice)
    defaults = trials.dmrg_defaults(lattice)
    mpo = args.dmrg_mpo or defaults["mpo"]
    schedule = "plain" if args.dmrg_bdims else defaults["schedule"]
    tol = defaults["tol"] if args.dmrg_tol is None else args.dmrg_tol
    init = trials.resolve_trial_init(args.dmrg_init, h1, nelec)
    if lattice.kind == "square":  # the line plot_cpmc_2d_runs.py reads the model from
        print(f"{lattice.Lx}x{lattice.Ly} lattice, boundaries x={lattice.boundary_x} y={lattice.boundary_y}, "
              f"({nelec[0]},{nelec[1]}), U={args.U}")
    else:
        print(f"{lattice.name} ({lattice.kind}, {lattice.n_sites} sites), ({nelec[0]},{nelec[1]}), U={args.U}")
    if schedule == "plain":
        bdims = lattice_dmrg_schedule(args.trial_chi, sweeps, tuple(args.dmrg_bdims))[0]
    else:
        bdims = (neel_schedule if init == "neel" else dmrg_schedule)(args.trial_chi, sweeps)[0]
    print(f"DMRG reference {tag}: {mpo} MPO, {schedule} schedule, bond dimensions {bdims}, tol {tol}, start "
          f"{init}", flush=True)
    start = time.perf_counter()
    tensors, _, davidson, sweep_energies, variational = dmrg_h1(
        h1, args.U, nelec, chi=args.trial_chi, n_sweeps=sweeps, seed=args.dmrg_seed, init=init, mpo=mpo,
        schedule=schedule, bdims=tuple(args.dmrg_bdims), tol=tol, iprint=0)
    record = dict(kind="dmrg", tag=tag, **lattice.record(), n_up=nelec[0], n_down=nelec[1], interaction=args.U,
                  trial_chi=args.trial_chi, dmrg_sweeps=sweeps, dmrg_seed=args.dmrg_seed, dmrg_init=init, dmrg_mpo=mpo,
                  dmrg_schedule=schedule, dmrg_tol=tol, bdims=list(bdims), e_davidson=davidson, e_mps=variational,
                  sweep_energies=sweep_energies,
                  bond_dims=[int(A.shape[0]) for A in tensors] + [int(tensors[-1].shape[-1])],
                  seconds=time.perf_counter() - start)
    print({k: record[k] for k in ("e_davidson", "e_mps", "bond_dims", "seconds")}, flush=True)
    driver.save_result(out / "results.jsonl", record)
    return record


def _run(args, h1, lattice, tag, rot, out):
    import jax
    import jax.numpy as jnp

    from trot.core.system import System
    from trot.gmps import driver, engine, trials
    from trot.ham.hubbard import HamHubbard
    from trot.prop.types import QmcParamsMps

    n, nelec, sweeps = lattice.n_sites, electrons(args, lattice), dmrg_sweeps(args, lattice)
    if args.compile_cache:
        jax.config.update("jax_compilation_cache_dir", args.compile_cache)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    device = jax.devices()[0]
    complex_h1 = bool(np.iscomplexobj(h1))
    print(f"run {tag}: {lattice.name} ({lattice.kind}, {n} sites), nelec {nelec}, U={u_text(args.U)}, "
          f"t={lattice.hopping:g}" + (", complex h1" if complex_h1 else "") + (", per-spin h1" if h1.ndim == 3 else ""))
    print(f"jax {jax.__version__}, backend {jax.default_backend()}, device {device.device_kind}; host CPUs "
          f"{len(os.sched_getaffinity(0))} (OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')})", flush=True)
    spin_blocks = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    gap = []
    for block, k in zip(spin_blocks, nelec):
        eps = np.linalg.eigvalsh(block)
        gap.append(eps[k] - eps[k - 1] if 0 < k < n else float("inf"))
    print(f"free-fermion gap at the Fermi level: {gap[0]:.3e}, {gap[1]:.3e}", flush=True)

    built = build_trial(args, h1, lattice, nelec, args.trial_chi, rotate=not args.prepare_only)
    dmrg, trial, trial_info, htrial, htrial_file, setup = built
    print(f"{'DMRG' if dmrg.init != 'file' else 'file'} trial ({dmrg.init} start): Davidson energy "
          f"{dmrg.davidson_energy:.12f}"
          + ("" if dmrg.variational_energy is None else f", variational {dmrg.variational_energy:.12f}"), flush=True)
    complex_run = complex_h1 or (trial is not None and trial.is_complex)
    if complex_run and (args.save_walkers or args.dense or args.energy == "mpo"):
        raise SystemExit("complex runs (complex h1 or trial): no --save-walkers (real walker files) and no --dense")
    if args.prepare_only:
        print(f"prepared {tag}: trial {'and H|trial> ' if args.cache_htrial else ''}ready "
              f"({', '.join(f'{k} {v:.1f} s' for k, v in setup.items())})", flush=True)
        return
    clock = time.perf_counter
    params = QmcParamsMps(
        dt=args.dt, n_walkers=args.walkers, n_prop_steps=args.steps, n_eql_blocks=args.eql, n_blocks=args.blocks,
        weight_floor=args.weight_floor, seed=args.seed, n_chunks=max(args.n_chunks, 1),
        auto_n_chunks=args.n_chunks <= 0, trial_chi=args.trial_chi, dmrg_sweeps=sweeps, dmrg_seed=args.dmrg_seed,
        orbital_plan=args.orbital_plan, walker_channel_chi=args.chi_w if args.chi_w > 0 else None,
        occupation_tolerance=args.occupation_tolerance,
        plan_reference=args.plan_reference, energy_kernel=args.energy,
        walker_start="natural" if args.walker_start in ("neel", "uhf") else args.walker_start,  # start_rdm1 below
        walker_qr=args.walker_qr, sector_buckets=tuple(args.sector_buckets), measure_channel_chi=args.measure_chi,
        walker_conversion="dense" if args.dense else "sector", dense_move=args.dense_move,
        dense_charge_gap=args.dense_gap, hs_channel=args.hs_channel)
    if args.hs_channel == "charge":
        if not complex_run:
            raise SystemExit("--hs-channel charge samples complex fields: it needs a complex run (complex h1 or trial)")
        print("HS decomposition: charge (complex fields on n_i - 1, SU(2)-symmetric walkers; phaseless rule)",
              flush=True)
    ham = HamHubbard(h1=jnp.asarray(h1), u=args.U if np.ndim(args.U) == 0 else jnp.asarray(args.U))
    system = System(norb=n, nelec=nelec, walker_kind="unrestricted")
    observable_names = tuple(dict.fromkeys(args.observables))
    two_kinds = tuple(k for k in observable_names if k in ("one_body", "spsm"))
    two_point = None
    if two_kinds:
        from trot.meas.mps import TwoPointSpec

        two_point = TwoPointSpec(two_kinds, args.two_point_range)
    entanglement, ent_trial = None, None
    if "entanglement" in observable_names:
        from trot.gmps import entanglement as ent
        from trot.meas.mps import EntanglementSpec

        cuts = entanglement_cuts(args, lattice, trial_info.get("trial_meta") or {}, n)
        entanglement = EntanglementSpec(cuts)
        start = clock()
        grams, norm = ent.cut_grams([np.asarray(A) for A in trial.tensors], trial.charge_arrays(), cuts)
        ent_trial = (grams, norm)
        setup["entanglement_grams"] = clock() - start
        for c in cuts:
            s_vn, s_2, _, _ = ent.entropies(ent.cut_spectra(grams[c], norm)["trial"][1])
            print(f"entanglement cut after {c} sites: trial S_vN = {s_vn:.6f}, S_2 = {s_2:.6f}", flush=True)
    start_rdm1, start_info = start_rdm1_of(args, h1, nelec)
    start = clock()
    run = driver.prepare_mps_cpmc(sys=system, params=params, ham_data=ham, trial=trial, htrial=htrial,
                                  two_point=two_point, entanglement=entanglement, start_rdm1=start_rdm1,
                                  e_estimate_start=args.e_estimate_start)
    setup["prepare"] = clock() - start
    setup.update(run.info.get("setup_seconds", {}))  # its stages: walker_plan, meas_ctx, walker_start
    check_start(run.info, lambda: run.meas_ctx.kernels.jit_probe(run.state.walkers[0][0], run.state.walkers[1][0],
                                                                 run.meas_ctx.data()))
    kernels = run.meas_ctx.kernels
    if not args.no_self_check and not args.dense:  # the dense conversion is checked by tests/test_dense_conversion.py
        probe = kernels.jit_probe(run.state.walkers[0][0], run.state.walkers[1][0], run.meas_ctx.data())
        errors = engine.conversion_self_check(kernels, run.ops.plan.orbital_plans, run.ops.plan.bond_plans, probe)
        print(f"self-check vs NumPy channel_mps: relative error alpha {errors[0]:.1e}, beta {errors[1]:.1e}",
              flush=True)
        if max(errors) > 1e-6:
            raise AssertionError(f"device conversion disagrees with the NumPy reference: {errors}")

    rotation = dict(trial_rotation=args.trial_rotation,
                    rotated_trial=args.rotated_trial if args.trial_rotation else None,
                    natural_rdm1=args.natural_rdm1 if args.trial_rotation else None)
    start_det = tuple(np.asarray(w[0]) for w in run.state.walkers)
    trial_export = ""
    if args.save_walkers:
        trial_export = str(out / f"dmrg_trial_{lattice.name}_U{u_text(args.U)}_chi{args.trial_chi}{rot}.npz")
        tensors, labels = [np.asarray(A) for A in trial.tensors], trial.charge_arrays()  # (N_up, N_dn) or N labels
        # gamma: one_rdm of the exported tensors, from the H|trial> cache when there is one (unrotated trial)
        trials.export_trial(trial_export, tensors, labels, h1, args.U, dmrg.davidson_energy, run.ops.plan.reference,
                            start_det, gamma=None if htrial is None else np.asarray(trial.rdm1),
                            htrial_file=htrial_file)
    observables_file = str(out / f"{tag}_observables.npz") if observable_names else ""
    ent_arrays, layouts = {}, None
    if entanglement is not None:
        from trot.gmps import entanglement as ent
        from trot.meas.mps import entanglement_layout

        layouts = [(keys, sizes) for keys, sizes, _ in entanglement_layout(run.meas_ctx.measurement)]
        ent_arrays = ent.pack(entanglement.cuts, layouts, *ent_trial)
        print(f"entanglement observable: {sum(int(np.sum(s ** 2)) for _, s in layouts)} entries per walker over the "
              f"cuts {list(entanglement.cuts)}", flush=True)
    measure_ctx = run.meas_ctx.measurement
    spec = measure_ctx.two_point_spec  # the energy "two_point" widens a shorter range to the hopping's
    if spec is not None and spec.max_range != args.two_point_range:
        print(f"two-point observables measured within |i - j| <= {spec.max_range} (the two_point energy's range; "
              f"--two-point-range {args.two_point_range})", flush=True)
        args.two_point_range = spec.max_range
    extra_arrays = dict(ent_arrays)
    if spec is not None and "one_body" in spec.kinds:
        from trot.meas.mps import two_point_kernel_for

        kernel = two_point_kernel_for(measure_ctx.plan, measure_ctx.trial_charges, spec, "one_body",
                                      pair_support=measure_ctx.pair_support)
        extra_arrays["one_body_measured"] = kernel.measured_mask()
    save_kwargs = dict(h1=h1, u=args.U, nelec=nelec, two_point_range=args.two_point_range,
                       trial_file=getattr(args, "trial_file", None), trial_rotation=args.trial_rotation,
                       extra=extra_arrays)
    record_observables = None
    if observable_names and args.observables_every > 0:
        record_observables = observables_writer(observables_file, observable_names, args.eql, args.observables_every,
                                                args.eql + args.blocks, save_kwargs)
    block_fn = driver.make_mps_block(record_observables=record_observables)
    snapshots = None
    if args.save_walkers:
        snap_config = dict(L=n, N_UP=nelec[0], N_DN=nelec[1], T=lattice.hopping, U=u_record(args.U), N_WALKERS=args.walkers,
                           N_EQL=args.eql, N_BLOCKS=args.blocks, N_PROP=args.steps, DT=args.dt, SEED=args.seed,
                           DMRG_CHI_T=args.trial_chi, DMRG_SWEEPS=sweeps, DMRG_INIT=dmrg.init,
                           CHI_PROP=params.walker_channel_chi,
                           E_DMRG=dmrg.davidson_energy, E_TRIAL=run.info["trial_energy"],
                           plan_reference=args.plan_reference, walker_start=args.walker_start,
                           orbital_plan=args.orbital_plan, EPS=params.occupation_tolerance, trial_file=trial_export,
                           tag=tag, module="run_mps_cpmc", device=device.device_kind, **rotation)
        if lattice.kind == "square":
            snap_config.update(LX=lattice.Lx, LY=lattice.Ly, BOUNDARY_X=lattice.boundary_x,
                               BOUNDARY_Y=lattice.boundary_y)
        snapshots = driver.WalkerSnapshots(out / f"{tag}_walkers.npz", args.eql + args.blocks + 1, args.walkers, n,
                                           nelec[0], nelec[1], snap_config)
        snapshots.add_snapshot(run.state)
        block_fn = driver.make_mps_block(record=snapshots.add_block, record_observables=record_observables)
    block_fn = driver.make_block_logger(out / "blocks.jsonl", args.eql, tag, base_block_fn=block_fn)

    print("setup times: " + ", ".join(f"{k} {v:.1f} s" for k, v in setup.items()), flush=True)
    start = clock()
    result = driver.run_prepared(run, block_fn=block_fn, observable_names=observable_names)
    seconds = clock() - start
    weights = np.asarray(result.block_weights)
    collapsed = int(np.flatnonzero(weights == 0.0)[0]) if np.any(weights == 0.0) else None
    mean, error = float(result.mean_energy), float(result.stderr_energy)
    # the reweighted estimator (trot.prop.mps_cpmc, TROT_MEASURE_REWEIGHT; run_qmc printed it), into the record
    from trot.driver import reweighted_energy_analysis

    reweighted = reweighted_energy_analysis(result.block_diagnostics, error_method=result.error_method)
    walker_steps = args.walkers * args.steps * (args.eql + args.blocks)
    print(f"CPMC energy = {mean} +/- {error} ({result.error_method}; blocking {result.stderr_blocking}); "
          f"elapsed={seconds:.1f} s, {walker_steps / seconds:.1f} walker-steps/s incl. compile", flush=True)
    if observable_names:
        save_observables(observables_file, result, observable_names, args.eql, **save_kwargs)
        print(f"saved the observables {list(observable_names)} to {observables_file}", flush=True)
    if entanglement is not None:
        try:  # a summary only: the file above has everything
            summarize_entanglement(result, args.eql, entanglement.cuts, layouts, *ent_trial)
        except Exception as error:  # noqa: BLE001
            print(f"entanglement summary failed ({error!r}); analyse {observables_file} with "
                  "hofstadter/hofstadter_observables.py", flush=True)
    if snapshots is not None:
        snapshots.finish(dict(E_CPMC=mean, E_CPMC_ERR=error, collapsed_after_block=collapsed),
                         dict(reference_up=np.asarray(run.ops.plan.reference[0]),
                              reference_dn=np.asarray(run.ops.plan.reference[1]),
                              start_up=start_det[0], start_dn=start_det[1], h1=h1))
    record = dict(
        kind="mps_cpmc", tag=tag, **lattice.record(), n_up=nelec[0], n_down=nelec[1], interaction=u_record(args.U),
        trial_chi=args.trial_chi, dmrg_sweeps=sweeps, dmrg_seed=args.dmrg_seed, dmrg_init=dmrg.init,
        dmrg_mpo=args.dmrg_mpo, dmrg_bdims=list(args.dmrg_bdims), walker_channel_chi=params.walker_channel_chi,
        orbital_plan=args.orbital_plan, occupation_tolerance=params.occupation_tolerance,
        plan_reference=args.plan_reference, walker_start=args.walker_start, n_walkers=args.walkers,
        neel_tau=neel_tau(args) if args.walker_start == "neel" else None, uhf_start=start_info,
        e_estimate_start=args.e_estimate_start, hs_channel=args.hs_channel,
        n_equilibration=args.eql, n_blocks=args.blocks, n_steps=args.steps, dt=args.dt,
        weight_floor=args.weight_floor, seed=args.seed, energy=args.energy, walker_qr=run.info["walker_qr"],
        sector_buckets=list(params.sector_buckets), n_chunks=params.n_chunks, **rotation,
        trial_cache=args.trial_cache, cache_htrial=args.cache_htrial, compile_cache=args.compile_cache,
        result_json=str(out / "results.jsonl"), block_log=str(out / "blocks.jsonl"),
        walker_snapshots=str(out / f"{tag}_walkers.npz") if snapshots is not None else "", trial_export=trial_export,
        dmrg_energy=dmrg.davidson_energy, mps_energy=dmrg.variational_energy, trial_energy=run.info["trial_energy"],
        cpmc_energy=mean, cpmc_error=error, cpmc_error_blocking=result.stderr_blocking, cpmc_reweighted=reweighted,
        error_method=result.error_method, collapsed_after_block=collapsed, seconds=seconds,
        walker_steps_per_s=walker_steps / seconds, setup_seconds={k: round(v, 1) for k, v in setup.items()},
        device=device.device_kind, backend=jax.default_backend(),
        trial_sector_weight=trial_info["sector_weight"], info=run.info,
        complex_run=bool(complex_run), trial_file=trial_info.get("trial_file", ""),
        trial_meta=trial_info.get("trial_meta", {}), observables=list(observable_names),
        two_point_range=args.two_point_range, observables_file=observables_file,
        entanglement_cuts=list(entanglement.cuts) if entanglement is not None else [])
    driver.save_result(out / "results.jsonl", record)
    print(f"saved the record to {out / 'results.jsonl'}", flush=True)
    return record


def neel_tau(args) -> float:
    """--neel-tau, or 1 / U by default (the mean U of a per-site U): the Neel start's hops to first order in t / U."""
    if args.neel_tau is not None:
        return float(args.neel_tau)
    u = float(np.mean(args.U))
    return 1.0 / u if u > 0 else 0.0


def neel_start(h1, nelec, tau=0.0, say=print) -> np.ndarray:
    """--walker-start neel: the rdm1 (2, n, n) of the determinant every walker starts from (prepare_mps_cpmc's
    start_rdm1; its natural orbitals span the determinant). The Neel-like product state (dmrg.neel_like_states: the
    Neel state on a bipartite h1, the sites alternating along the MPS order on a frustrated one), dressed for tau > 0
    by exp(-tau h1) on each spin's orbitals: every orbital gains -tau h_ij on the neighbouring sites, the doublon-holon
    admixture of second-order perturbation theory, t / U, for tau = 1 / U. The bare product state (tau = 0) is not a
    usable start in the production walker plan: overlap NaN on YC5 (7492256; cause not located, likely its exactly
    rank-deficient conversion blocks: check_start reports where a start stops being finite).
    Prints the pattern, its parallel bonds and the dressed state's moment and double occupancy."""
    from trot.gmps.dmrg import neel_like_states

    found = neel_like_states(h1, nelec)
    if found is None:
        raise SystemExit("--walker-start neel: nelec does not fit a Neel-like pattern (holes in one spin and "
                         "doublons in the other)")
    name, states = found
    up, dn = (np.isin(states, pair).astype(float) for pair in ((1, 3), (2, 3)))
    bonds = np.abs(np.asarray(h1)).sum(axis=0) if np.ndim(h1) == 3 else np.abs(np.asarray(h1))
    i, j = np.nonzero(np.triu(bonds > 0, k=1))
    single_up, single_dn = (states == 1), (states == 2)
    parallel = int(np.sum((single_up[i] & single_up[j]) | (single_dn[i] & single_dn[j])))
    say(f"walker start: {name}: {int(up.sum())} up, {int(dn.sum())} down, {int(np.sum(states == 0))} holes, "
        f"{int(np.sum(states == 3))} doublons; {parallel} of {len(i)} bonds parallel; sites up "
        f"{np.flatnonzero(states == 1)[:12].tolist()}{' ...' if np.sum(states == 1) > 12 else ''}", flush=True)
    if not tau > 0:
        return np.stack([np.diag(up), np.diag(dn)])
    from scipy.linalg import expm

    h1 = np.asarray(h1)
    rdm1 = []
    for s, occupied in enumerate((up, dn)):
        h = h1[s] if h1.ndim == 3 else h1
        Q, _ = np.linalg.qr(expm(-tau * h) @ np.eye(len(occupied))[:, occupied > 0])
        rdm1.append(Q @ Q.conj().T)
    rdm1 = np.stack(rdm1)
    n_up, n_dn = (np.real(np.diagonal(P)) for P in rdm1)
    say(f"walker start dressed by exp(-tau h1), tau = {tau:g}: mean |m_z| {np.mean(np.abs(n_up - n_dn)) / 2:.4f} "
        f"(product state {np.mean(np.abs(up - dn)) / 2:.4f}), double occupancy {np.sum(n_up * n_dn):.4f}", flush=True)
    return rdm1


def hubbard_eri_s8(u) -> np.ndarray:
    """The Hubbard model's two-electron integrals (ii|ii) = U_i in pyscf's 8-fold packed layout (what
    ao2mo.restore(8, eri, n) makes of the dense (n, n, n, n) array, without the n^4 array: 12.8 GB at 200 sites, the
    packed one 1.6 GB). u: (n,) on-site interactions."""
    u = np.asarray(u, dtype=float)
    n = len(u)
    npair = n * (n + 1) // 2
    eri = np.zeros(npair * (npair + 1) // 2)
    pair = np.arange(n, dtype=np.int64) * (np.arange(n, dtype=np.int64) + 1) // 2 + np.arange(n, dtype=np.int64)
    eri[pair * (pair + 1) // 2 + pair] = u
    return eri


def uhf_start(h1, nelec, u, say=print, max_cycle=500, conv_tol=1e-10, max_reruns=5):
    """--walker-start uhf: (rdm1 (2, n, n), record) of pyscf's UHF of the Hubbard model (scf.UHF with the hcore h1,
    the identity overlap and the on-site U as _eri, hubbard_eri_s8; a complex or per-spin h1 runs complex), started
    from the Neel-like pattern's occupations (dmrg.neel_like_states: Neel on a bipartite h1, the sites alternating
    along the site order on a frustrated one), then checked for internal stability and rerun from the unstable
    direction until stable, at most max_reruns times (uhf_dmrg_scan.run_uhf's loop). pyscf's UHF internal check takes
    the real part of the orbital Hessian (stability.uhf_internal: hop(x).real): with complex orbitals it tests the real
    rotations only, not the imaginary ones. The rdm1's natural orbitals span the UHF determinant every walker starts
    from (prepare_mps_cpmc's start_rdm1). Prints the energy, convergence, stability, <S^2>, the moment and double
    occupancy."""
    from pyscf import gto, scf

    from trot.gmps.dmrg import neel_like_states

    h1 = np.asarray(h1)
    n = h1.shape[-1]
    found = neel_like_states(h1, nelec)
    if found is None:
        raise SystemExit("--walker-start uhf: nelec does not fit a Neel-like guess (holes in one spin and doublons in "
                         "the other)")
    name, states = found
    dm0 = np.stack([np.diag(np.isin(states, pair).astype(float)) for pair in ((1, 3), (2, 3))])
    mol = gto.M(verbose=0)
    mol.incore_anyway = True
    mol.nelec = tuple(int(x) for x in nelec)
    mf = scf.UHF(mol)
    mf.get_hcore = lambda *args: h1
    mf.get_ovlp = lambda *args: np.eye(n)
    mf._eri = hubbard_eri_s8(np.broadcast_to(np.asarray(u, dtype=float), (n,)))
    mf.max_cycle = max_cycle
    mf.conv_tol = conv_tol
    mf.kernel(dm0)
    stable, reruns, energies, failure = None, 0, [float(mf.e_tot)], ""
    try:
        for _ in range(max_reruns + 1):
            mo, _, stable, _ = mf.stability(return_status=True)
            stable = bool(stable)
            if stable or reruns == max_reruns:
                break
            mf.kernel(mf.make_rdm1(mo, mf.mo_occ))
            reruns += 1
            energies.append(float(mf.e_tot))
    except Exception as error:  # the analysis failing leaves the converged state as the start
        stable, failure = None, f" (stability analysis failed: {error!r})"
    rdm1 = np.asarray(mf.make_rdm1())
    n_up, n_dn = (np.real(np.diagonal(P)) for P in rdm1)
    try:
        s2 = float(mf.spin_square()[0])
    except Exception:  # a report only
        s2 = float("nan")
    record = dict(energy=float(mf.e_tot), converged=bool(mf.converged), stable=stable, stability_reruns=reruns,
                  energies=energies, guess=name, spin_square=s2, mean_abs_mz=float(np.mean(np.abs(n_up - n_dn)) / 2),
                  double_occupancy=float(np.sum(n_up * n_dn)))
    stability = {True: "internally stable (real rotations)", False: "NOT internally stable",
                 None: "stability unknown"}[stable]
    say(f"walker start: pyscf UHF from {name}: E_UHF {record['energy']:.8f} "
        f"({'converged' if record['converged'] else 'NOT converged'} in at most {max_cycle} cycles, tol {conv_tol:g}; "
        f"{stability} after {reruns} reruns, energies {', '.join(f'{e:.8f}' for e in energies)}){failure}, "
        f"<S^2> {s2:.4f}, mean |m_z| {record['mean_abs_mz']:.4f}, double occupancy {record['double_occupancy']:.4f}",
        flush=True)
    return rdm1, record


def start_rdm1_of(args, h1, nelec):
    """(start_rdm1, record) for prepare_mps_cpmc: the dressed Neel-like state (--walker-start neel), pyscf's UHF
    (uhf), else (None, None): the natural or rhf determinant of params.walker_start."""
    if args.walker_start == "neel":
        return neel_start(h1, nelec, neel_tau(args)), None
    if args.walker_start == "uhf":
        return uhf_start(h1, nelec, args.U)
    return None, None


def _probe_report(values) -> str:
    """Where a start's probe (Kernels.probe: the walker QR, the converted channels, the gauges, the overlap and the
    local energy) stops being finite."""
    finite = lambda x: bool(np.all(np.isfinite(np.asarray(x))))
    parts = []
    for name in ("qa", "qb"):
        if values.get(name) is not None:
            parts.append(f"{name} {'finite' if finite(values[name]) else 'NOT finite'}")
    for name in ("alpha", "beta"):
        tensors = list(values.get(name) or [])
        bad = [k for k, A in enumerate(tensors) if not finite(A)]
        parts.append(f"{name} tensors " + (f"finite ({len(tensors)} sites)" if not bad else
                                           f"NOT finite from site {bad[0]} ({len(bad)} of {len(tensors)} sites)"))
    if values.get("gauges") is not None:
        parts.append(f"gauges {'finite' if all(finite(g) for g in values['gauges']) else 'NOT finite'}")
    for name in ("overlap", "energy"):
        if values.get(name) is not None:
            parts.append(f"{name} {complex(np.asarray(values[name]))}")
    return "; ".join(parts)


def check_start(info, probe=None) -> None:
    """Stops the run before any block when the walkers' start has no overlap with the trial or no finite local
    energy (prepare_mps_cpmc's info: walker 0, all walkers alike for the natural, rhf and neel starts): every block
    would be NaN (the YC5 ring-stripe start, 7492119; the bare alternation, 7492256). probe: a function returning
    the start's Kernels.probe values, reported to locate the NaN."""
    overlap = info.get("initial_overlap")
    energy = info.get("initial_local_energy", info.get("initial_e_estimate"))
    if overlap is None or energy is None:
        return
    if not abs(overlap) > 0 or not np.isfinite(energy):
        where = ""
        if probe is not None:
            try:
                where = f"\nthe start's probe: {_probe_report(probe())}"
            except Exception as error:  # the report is a diagnosis only
                where = f"\nthe start's probe failed: {error!r}"
        raise SystemExit(f"the walkers' start has overlap {overlap:.3e} with the trial and local energy {energy}: "
                         f"nothing to propagate (take another --walker-start){where}")


def entanglement_cuts(args, lattice, meta, n_sites) -> tuple:
    """--entanglement-cuts, or the default of trot.gmps.entanglement.default_cuts: Lx and Ly from the trial file's
    meta (YC cylinders) or the square lattice (site x Ly + y: the same ring cuts), L/4 and L/2 on a chain."""
    if args.entanglement_cuts:
        cuts = tuple(sorted({int(c) for c in args.entanglement_cuts}))
    elif "Lx" in meta and "Ly" in meta:
        cuts = ent_default_cuts(int(meta["Lx"]), int(meta["Ly"]))
    elif getattr(lattice, "Lx", None) and getattr(lattice, "Ly", None):
        cuts = ent_default_cuts(int(lattice.Lx), int(lattice.Ly))
    elif lattice.kind == "chain":
        cuts = tuple(sorted({max(1, n_sites // 4), n_sites // 2}))
    else:
        raise SystemExit("entanglement: give --entanglement-cuts (no Lx, Ly in the trial meta or the lattice)")
    if not cuts or cuts[0] <= 0 or cuts[-1] >= n_sites:
        raise SystemExit(f"--entanglement-cuts must lie in 1 .. {n_sites - 1}, got {cuts}")
    return cuts


def ent_default_cuts(Lx, Ly):
    from trot.gmps.entanglement import default_cuts

    return default_cuts(Lx, Ly)


def summarize_entanglement(result, n_equilibration, cuts, layouts, grams, norm):
    """The entropies at every cut: trial, and over the sampling blocks the mixed and extrapolated ones (no errors here:
    hofstadter/hofstadter_observables.py bins them), and those of the final walker population (the last block)."""
    from trot.gmps import entanglement as ent

    blocks = np.asarray(result.block_observables["entanglement"])[n_equilibration:]
    weights = np.asarray(result.block_weights)[n_equilibration + 1:]
    if len(blocks) != len(weights) or not len(blocks):
        print("entanglement: no sampling blocks to summarize", flush=True)
        return
    found = ent.analyse(blocks, weights, list(cuts), layouts, grams, norm, bin_size=max(1, len(weights)))
    for c in cuts:
        r = found[c]
        text = ", ".join(f"{kind} {r['entropy'][kind][0]:.6f}" for kind in ent.KINDS)
        final = ", ".join(f"{kind} {r['final_entropy'][kind][0]:.6f}" for kind in ent.KINDS[1:])
        print(f"entanglement cut after {c} sites: S_vN {text}; final population {final}; trial weight outside the "
              f"walkers' sectors {r['uncovered']:.1e}, negative extrapolated weight {r['negative']['extrapolated']:.1e}",
              flush=True)


def observables_writer(path, names, n_equilibration, every, total, save_kwargs):
    """trot.prop.mps_cpmc.make_block's record_observables: keeps every block's energy, weight and observable means and
    writes them to path (save_observables' format, with partial_blocks = the blocks so far) after every `every`-th
    block before the last; the run's end writes the complete file. The leading entry run_qmc puts before the block
    energies and weights (its initial estimate) is nan here. A failed write is reported, not raised."""
    saved = dict(energy=[], weight=[], **{name: [] for name in names})

    def record(energy, weight, *values):
        saved["energy"].append(float(energy))
        saved["weight"].append(float(weight))
        for name, value in zip(names, values):
            saved[name].append(np.asarray(value))
        done = len(saved["energy"])
        if done % every == 0 and done < total:
            partial = SimpleNamespace(
                block_energies=np.concatenate([[np.nan], saved["energy"]]),
                block_weights=np.concatenate([[np.nan], saved["weight"]]),
                block_observables={name: np.stack(saved[name]) for name in names},
                observable_means={}, observable_stderrs={})
            kwargs = dict(save_kwargs, extra=dict(save_kwargs.get("extra") or {}, partial_blocks=done))
            try:
                save_observables(path, partial, names, n_equilibration, **kwargs)
                print(f"observables of blocks 1-{done} saved to {path}", flush=True)
            except Exception as error:  # noqa: BLE001
                print(f"saving the observables after block {done} failed ({type(error).__name__}: {error})",
                      flush=True)
        return np.int32(0)

    return record


def save_observables(path, result, names, n_equilibration, *, h1, u, nelec, two_point_range=0, trial_file=None,
                     trial_rotation=0.0, extra=None):
    """Every block's observables (equilibration first, then sampling: block_<name> with a leading block axis), the
    block energies and weights (with run_qmc's initial energy estimate first: one entry more than the observables),
    trot's sampling means and errors (mean_<name>, stderr_<name>), and with a trial file
    its own expectations (trial_<name>, trot.gmps.trials.TRIAL_FILE_EXPECTATIONS) for the extrapolated estimators of
    hofstadter/hofstadter_observables.py; with trial_rotation (degrees, nonzero) the run's trial is the rotated one and
    the file's expectations, the unrotated trial's, are kept as unrotated_trial_<name> instead (no extrapolation from
    them); extra: more arrays (the entanglement observable's layout and the trial's Gram matrices,
    trot.gmps.entanglement.pack). Written atomically."""
    arrays = dict(names=np.asarray(names), n_equilibration=n_equilibration, h1=np.asarray(h1),
                  u=np.asarray(u, dtype=float), nelec=np.asarray(nelec), two_point_range=two_point_range,
                  block_energies=np.asarray(result.block_energies), block_weights=np.asarray(result.block_weights))
    arrays.update(extra or {})
    for name in names:
        arrays[f"block_{name}"] = np.asarray(result.block_observables[name])
        if name in result.observable_means:
            arrays[f"mean_{name}"] = np.asarray(result.observable_means[name])
            arrays[f"stderr_{name}"] = np.asarray(result.observable_stderrs[name])
    if trial_file is not None:
        from trot.gmps import trials

        arrays["trial_file"] = str(trial_file)
        arrays["spin_rotation_deg"] = float(trial_rotation)  # not trial_*: those keys are expectations
        prefix = "unrotated_trial_" if trial_rotation else "trial_"
        with np.load(trial_file, allow_pickle=False) as data:
            for name in trials.TRIAL_FILE_EXPECTATIONS:
                if f"expect_{name}" in data.files:
                    arrays[f"{prefix}{name}"] = np.asarray(data[f"expect_{name}"])
    path = Path(path)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
