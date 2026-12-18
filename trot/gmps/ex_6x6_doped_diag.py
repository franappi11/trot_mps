"""ex_6x6_doped.py with the szsz saved every block, optional walker snapshots and flags for the MPS controls.

The doped 6x6 Hubbard model (U = 8, 16 up + 16 down, open boundaries) with a saved trial (prepare_trial_6x6.py format,
its block-form H|trial> made by prepare_htrial_saved.py --cutoff 1e-9), spin-rotated about y and used as it is, as
ex_6x6_doped.py runs it. On top of that:

* walkers, only with --save-every N (or SAVE_EVERY=N; default 0: no walkers saved, since 2026-11-04):
  <out>/walkers_block0000.npz (the start, with the plan's reference determinant reference_up/dn) and
  walkers_block<b>.npz after every N-th block b and after the last one (equilibration blocks count): up, dn
  of shape (n_walkers, 36, 16), orthonormal, taken after the block's comb, so every walker has the same weight, with
  the comb's input (pre_comb_weights, comb_index: walker i is pre-comb walker comb_index[i]) and the block's energy,
  weight, e_estimate and node count. walker_truncation_check.py re-measures them.
* szsz: <out>/szsz_blocks.npz after every --szsz-every-th block (default every block) and after the last one, with
  every block's szsz so far and the sampling blocks' mean and error (save_szsz_blocks), so a run killed before its end
  keeps them (job 7343266, cancelled after 90 of its 100 blocks, lost all of its szsz: result.npz is written at the end).
* densities (since 2026-12-10, on by default; --no-density: off): the mixed <n_i,up>, <n_i,dn> (trot.meas.mps's
  spin_density, (2, L), site y * side + x) measured with the energy (on the dense legs with --mpo:
  dense_engine.site_weights_gemm, two sweeps per walker), saved as szsz is: <out>/spin_density_blocks.npz on the same
  cadence (--szsz-every) and spin_density, spin_density_err, spin_density_blocks in result.npz. Charge density
  n_i = up + dn, spin density <S^z_i> = (up - dn) / 2 (mixed estimates with the rotated trial: <S^z_i> is ~0 by the
  trial's symmetry, the charge density is the one to compare).
* flags for the controls, production values by default: --chi-w, --orbital-plan, --plan-reference, --weight-floor,
  --rotation (0: the unrotated trial) and --trial-file (any trial in the prepare_trial_6x6.py format, e.g. the UHF
  determinant of prepare_uhf_sd_trial_6x6.py); --measure-chi converts the walkers at another bond for the energy and
  szsz only (QmcParamsMps.measure_channel_chi), e.g. --chi-w 16 --measure-chi 64; --n-chunks fixes the steps' walker
  chunks (no automatic search) and --measure-chunk the energy's (default TROT_MEASURE_CHUNK, else 20).
* --boundary open|periodic|antiperiodic (default open): the side x side lattice with open boundaries or a torus
  (wrap bonds (y, side-1)-(y, 0) and (side-1, x)-(0, x), sign -1 for antiperiodic; hubbard_h1). A torus needs a
  --trial-file made for it (e.g. slurm/dmrg_trial_6x6_block2_pbc.py's; load_trial checks the file's h1 and names
  both lattices when they differ) and writes by default to sq<side>x<side>pp_doped/ (aa: antiperiodic); the tag is
  the trial file's as for open runs. The engine takes any h1 (the MPO of trot.meas.mps.hubbard_mpo_from_h1, the
  propagator exp(-dt K/2)); tests/test_torus_mps_cpmc.py checks it on the 3x3 torus.
* --walker-start natural|rhf|uhf|walkers (tag _start<kind>; walkers: _start<--start-name>) and --seed (tag _s<seed>):
  the start-dependence test. natural is the production start; walkers restarts from --start-walkers, e.g. the
  equilibrated walkers_block<b>.npz of another run (any trial: overlaps and energies are recomputed for this one).
* --retrain-every N (and/or --retrain-at B ...): within the one run_qmc call, every N blocks (equilibration and
  sampling) a drift check trains kept counts per charge sector on the current walkers (trot.gmps.allocation,
  --retrain-rule) and, if they lower the mean discarded weight of a 128-walker sample by more than --retrain-gain
  (relative), the run continues on that walker plan: overlaps recomputed, blocks recompiled on the next chunk
  (trot.gmps.driver.make_retrain_hook through run_qmc's chunk hook). Needs --measure-chi, so the energy does not
  depend on the walker plan. Align N with run_qmc's chunks (N_EQL // 5, N_BLOCKS // 10). Every check goes to
  <out>/retrain_log.json, every plan taken to <out>/walker_plan_retrain<k>.pkl.
* --profile (tag _profile): block --profile-block (default 2, counted over equilibration and sampling) is traced with
  jax.profiler in windows of --profile-window s every --profile-every s into <out>/profile, the compiled block's
  optimized HLO is written there, and at the end the block's time is reported by loop nest, source function and line,
  and HLO instruction (trot.gmps.block_profile). Needs TROT_BLOCKS_PER_CALL=1: with a production run's flags the
  block is then that run's compiled program from the persistent cache, and N_EQL=1 N_BLOCKS=1 costs two blocks.
* <out>/manifest.json (trial, rotation, cutoff, params), <out>/walker_plan.pkl (the run's frozen orbital and bond
  plans, with the reference) and <out>/result.npz (the keys of ex_6x6_doped.py).

N_EQL / N_BLOCKS (environment) default to 100 / 200: run_qmc runs N_EQL // 5 and N_BLOCKS // 10 blocks per call, so
with N_BLOCKS = 2 N_EQL the block compiles once. <out> defaults to
/mnt/ceph/users/fnappi/trot_walkers/sq6x6_doped_diag/<trial>_w<chi_w>[_<non-default flags>]. From this folder:

    TIME=08:00:00 ./submit_ex_2d.sh h100 ex_6x6_doped_diag.py --chi 256                    # production, szsz per block
    TIME=08:00:00 ./submit_ex_2d.sh h100 ex_6x6_doped_diag.py --chi 256 --save-every 20    # and walkers every 20 blocks
    N_EQL=30 N_BLOCKS=60 TIME=03:00:00 ./submit_ex_2d.sh h100 ex_6x6_doped_diag.py --chi 256 --chi-w 32
"""
from trot.config import configure_once

configure_once()
import argparse
import contextlib
import dataclasses
import json
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from trot import driver as trot_driver
from trot.core.system import System
from trot.gmps import allocation, block_profile, dense_engine, driver, engine, trials
from trot.ham.hubbard import HamHubbard
from trot.prop import mps_cpmc
from trot.prop.types import QmcParamsMps
from trot.stat_utils import jackknife_ratios
from trot.trial.mps import make_mps_trial, rotate_spin, spin_rotation_y

TRIALS = Path("/mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_6x6_U8/state_00")
WALKERS = Path("/mnt/ceph/users/fnappi/trot_walkers/sq6x6_doped_diag")
U, T_HOP, SIDE = 8.0, 1.0, 6
CUTOFF = 1e-9  # compression cutoff of the H|trial> caches (prepare_htrial_saved.py --cutoff 1e-9)


BOUNDARIES = ("open", "periodic", "antiperiodic")


def hubbard_h1(side=SIDE, t=T_HOP, boundary="open"):
    """The side x side square lattice, site y * side + x (as ex_6x6_doped.py and prepare_trial_6x6.py): open boundaries
    (the default), or periodic / antiperiodic along both sides, a torus with the wrap bonds (y, side-1)-(y, 0) and
    (side-1, x)-(0, x) of amplitude -t (periodic) or +t (antiperiodic). The same matrix as
    trot.ham.hubbard.square_hopping_matrix(side, side, t, boundary, boundary) and as the block2 torus scripts
    (slurm/dmrg_trial_<L>x<L>_block2_pbc.py). A wrapped side needs side >= 3 (side 2 would double its bonds)."""
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}, not {boundary!r}")
    if boundary != "open" and side < 3:
        raise ValueError(f"a {boundary} side of length {side} would double its bonds: side must be at least 3")
    wrap = {"open": 0.0, "periodic": -t, "antiperiodic": t}[boundary]
    n = side * side
    h1 = np.zeros((n, n))
    for y in range(side):
        for x in range(side):
            site = y * side + x
            if x + 1 < side:
                h1[site, site + 1] = h1[site + 1, site] = -t
            elif wrap:
                h1[site, y * side] = h1[y * side, site] = wrap
            if y + 1 < side:
                h1[site, site + side] = h1[site + side, site] = -t
            elif wrap:
                h1[site, x] = h1[x, site] = wrap
    return h1


def lattice_name(side, boundary="open") -> str:
    """trot.gmps.trials.describe_h1's name of hubbard_h1(side, boundary=boundary): sq6x6oo, sq6x6pp, sq6x6aa."""
    code = trials.BOUNDARY_CODE[boundary]
    return f"sq{side}x{side}{code}{code}"


def default_rotation(path) -> float:
    """--rotation's default for a trial file: 0 for a spin singlet (meta spin_square below 1e-6, e.g. the SU(2) trials
    of dmrg_trial_su2_block2.py), which no spin rotation changes while the rotation would merge its (N_up, N_dn)
    sectors into N ones (dense_engine.sector_layout: the unrotated trial is blocked on both labels), else 90 (an SZ
    trial: the spin rotation of the production runs)."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    spin_square = meta.get("spin_square")
    return 0.0 if spin_square is not None and abs(float(spin_square)) < 1e-6 else 90.0


def load_trial(path, rotation, cutoff=CUTOFF, h1=None, u=U, with_htrial=True):
    """(trial, htrial, nelec) of a saved trial, built as ex_6x6_doped.py builds them: the MpsTrial spin-rotated by
    `rotation` degrees about y and used as it is (particle-number labels; for 0 the unrotated trial), with the
    unrotated trial's rdm1 (walker plan and start), and its cached block-form H|trial> rotated the same way.
    with_htrial=False (the MPO energy kernel): no H|trial> cache is needed or read, htrial is None."""
    path = Path(path)
    h1 = hubbard_h1() if h1 is None else h1
    if with_htrial and not trials.htrial_cache_file(path, cutoff).exists():
        raise SystemExit(f"no H|trial> cache for {path} at cutoff {cutoff:g}: run prepare_htrial_saved.py first")
    n = len(h1)
    with np.load(path) as z:
        nelec = tuple(int(x) for x in z["nelec"])
        h1_file = np.asarray(z["h1"])
        if not (h1_file.shape == h1.shape and np.allclose(h1_file, h1) and float(z["u"]) == u):
            raise SystemExit(f"{path} was made for another Hamiltonian: its lattice is "
                             f"{trials.describe_h1(h1_file).name} with U = {float(z['u']):g}, this run's "
                             f"{trials.describe_h1(h1).name} with U = {u:g} (--side, --boundary)")
        tensors = [z[f"A{i}"] for i in range(n)]
        charges = [z[f"q{i}"] for i in range(n + 1)]
        rdm1, energy = np.asarray(z["rdm1"]), float(z["energy"])
    blocks = labels = info = None
    if with_htrial:
        (blocks, labels), info = trials.load_or_make_htrial(path, h1, u, tensors, charges, energy,
                                                            relative_tolerance=cutoff)
    if rotation:
        trial = make_mps_trial(tensors=rotate_spin(tensors=tensors, R=spin_rotation_y(beta_deg=rotation)),
                               nelec=nelec, rdm1=rdm1)  # particle-number labels
        if with_htrial:
            blocks, labels = trials.rotate_htrial_blocks(blocks, labels, rotation)
    else:
        trial = make_mps_trial(tensors, charges, nelec=nelec, rdm1=rdm1)
    return trial, ((blocks, labels, info["trial_energy"]) if with_htrial else None), nelec


@contextlib.contextmanager
def training_pool():
    """Worker processes for the host-side training (one core each, at most 8), or None on one core. They are spawned
    with JAX on the CPU: a worker that initialised the GPU backend would try to preallocate the card. trot's
    configure_once picks the GPU from CUDA_VISIBLE_DEVICES and JAX_PLATFORM_NAME, not from JAX_PLATFORMS (with only
    JAX_PLATFORMS=cpu the workers asked for the GPU and failed: job 7279386), so all three are set."""
    workers = min(len(os.sched_getaffinity(0)), 8)
    if workers < 2:
        yield None
        return
    cpu = dict(JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    saved = {name: os.environ.get(name) for name in cpu}
    os.environ.update(cpu)
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            yield pool
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def walker_start(args, n_sites, nelec, n_walkers):
    """(prepare_mps_cpmc's start arguments, the manifest's record of the start) for --walker-start: natural and rhf
    are params.walker_start's determinants (no arguments), uhf the natural determinant of the UHF rdm1 [Ca Ca^T,
    Cb Cb^T] of --uhf-file (one determinant, broadcast like the others), walkers the up/dn of --start-walkers (another
    run's walkers_block<b>.npz; n_walkers of them, evenly spaced, if the file holds another number)."""
    record = dict(kind=args.walker_start)
    shapes = [(n_sites, n) for n in nelec]
    if args.walker_start == "uhf":
        with np.load(args.uhf_file) as z:
            C = [np.asarray(z["Ca"]), np.asarray(z["Cb"])]
            record.update(file=str(args.uhf_file), uhf_energy=float(z["energy"]) if "energy" in z.files else None)
        if [c.shape for c in C] != shapes:
            raise SystemExit(f"{args.uhf_file}: Ca, Cb of shapes {[c.shape for c in C]}, need {shapes}")
        C = [np.linalg.qr(c)[0] for c in C]
        return dict(start_rdm1=np.stack([c @ c.T for c in C])), record
    if args.walker_start == "walkers":
        with np.load(args.start_walkers) as z:
            up, dn = np.asarray(z["up"]), np.asarray(z["dn"])
            record.update(name=args.start_name, file=str(args.start_walkers),
                          block=int(z["block"]) if "block" in z.files else None, walkers_in_file=len(up))
        if [up.shape[1:], dn.shape[1:]] != shapes:
            raise SystemExit(f"{args.start_walkers}: walkers of shapes {up.shape[1:]}, {dn.shape[1:]}, need {shapes}")
        if len(up) != n_walkers:
            index = np.linspace(0, len(up) - 1, n_walkers).round().astype(int)
            up, dn = up[index], dn[index]
        return dict(initial_walkers=(up, dn)), record
    return {}, record


def save_szsz_blocks(path, szsz, energies, weights, n_eql, name="szsz"):
    """The run's szsz (or another observable, `name`: spin_density) so far (--szsz-every) to `path`, written as
    <stem>.tmp.npz and renamed, so a job killed while writing keeps the previous file. Keys as result.npz's:
      <name>_blocks    (b, ...) the observable of every block so far, equilibration included: each the weighted mean
                       over the block's walkers (run_qmc's block_observables); szsz (b, L, L), spin_density (b, 2, L);
      block_energies, block_weights (b,), sampling (b,) True for the sampling blocks (after the first n_eql), n_eql;
      <name>, <name>_err  from two sampling blocks on: their weighted mean, and its jackknife error with every
                       block taken as independent. result.npz first drops the outlier blocks and rebins at the energy's
                       blocking length B*, so its error is the one to quote."""
    szsz, weights = np.asarray(szsz), np.asarray(weights, float)
    sampling = np.arange(1, len(szsz) + 1) > n_eql
    values = {f"{name}_blocks": szsz, "block_energies": np.asarray(energies, float), "block_weights": weights,
              "sampling": sampling, "n_eql": n_eql}
    s, w = szsz[sampling], weights[sampling]
    if len(s) >= 2 and w.sum() > 0:
        values[name] = np.tensordot(w, s, 1) / w.sum()
        values[f"{name}_err"] = jackknife_ratios(w.reshape((-1,) + (1,) * (s.ndim - 1)) * s, w)[1]
    tmp = path.with_name(f"{path.stem}.tmp.npz")
    np.savez(tmp, **values)
    os.replace(tmp, path)


def memory_snapshot(what) -> dict:
    """The device allocator's bytes in use, its peak since the process started and its limit (jax memory_stats: the
    real use inside the preallocated pool, which nvidia-smi's memory.used hides), and the host's peak RSS; printed as
    one "[memory]" line and returned in GiB."""
    import resource

    stats = jax.devices()[0].memory_stats() or {}
    gib = lambda key: stats.get(key, 0) / 2 ** 30  # noqa: E731
    snap = dict(what=what, device_in_use=gib("bytes_in_use"), device_peak=gib("peak_bytes_in_use"),
                device_limit=gib("bytes_limit"),
                host_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)  # KiB on Linux
    print(f"[memory] {what}: device in use {snap['device_in_use']:.2f} GiB, peak {snap['device_peak']:.2f} GiB of "
          f"{snap['device_limit']:.2f} GiB; host peak RSS {snap['host_peak_rss']:.2f} GiB", flush=True)
    return snap


def memory_record(path, run, trial, args, params, snapshots, compiled=None):
    """<out>/memory.json: what sets the memory (lattice, trial bonds and blocks, walker and measurement bonds, walkers,
    chunks, the kernels' flags) next to what was measured (memory_snapshot's lines, the compiler's estimate of the block
    program in bytes when there is one), for the scaling to larger lattices."""
    plans = {key: run.info.get(key) for key in ("overlap_plan", "measure_overlap_plan", "walker_bonds_max",
                                                "measure_bonds_max")}
    bonds = [len(q) for q in trial.charge_arrays()]
    tensor_bytes = int(sum(bonds[i] * 4 * bonds[i + 1] * 8 for i in range(len(bonds) - 1)))
    record = dict(side=args.side, boundary=getattr(args, "boundary", "open"), sites=args.side ** 2,
                  trial_file=str(args.trial_file), rotation=args.rotation,
                  trial_bonds=bonds, trial_bond_sum=int(sum(bonds)), trial_dense_bytes=tensor_bytes,
                  chi_w=args.chi_w, measure_chi=args.measure_chi, n_walkers=params.n_walkers, n_chunks=params.n_chunks,
                  measure_chunk=engine.MEASURE_CHUNK, measure_convert_chunk=engine.MEASURE_CONVERT_CHUNK,
                  szsz=not args.no_szsz, density=not args.no_density, szsz_group=dense_engine.SZSZ_GROUP,
                  dense_labels=dense_engine.DENSE_LABELS,
                  convert_once=engine.CONVERT_ONCE, trial_gemm=dense_engine.TRIAL_GEMM,
                  prop_gemm=dense_engine.PROP_GEMM, cublas_grouped=dense_engine.grouped_gemm.CUBLAS_GROUPED,
                  field_compact=dense_engine.FIELD_COMPACT, szsz_fill=dense_engine.SZSZ_FILL,
                  split_block=trot_driver.SPLIT_BLOCK, compiled=compiled, snapshots=snapshots,
                  job=os.environ.get("SLURM_JOB_ID"), device=str(jax.devices()[0]), **plans)
    path.write_text(json.dumps(record, indent=1, default=str) + "\n")
    print(f"memory record written to {path}", flush=True)


def drift(plan, walkers, *, args, chi):
    """The retrain hook's check (trot.gmps.driver.make_retrain_hook): counts trained on the current walkers
    (--retrain-walkers of them, evenly spaced; all by default) by --retrain-rule, taken if they lower the mean
    discarded weight of a 128-walker sample by more than --retrain-gain (trot.gmps.allocation.drift_check). Host
    work in CPU worker processes, or in this process if those fail (the run's GPU time is not lost over them)."""
    if args.retrain_walkers and args.retrain_walkers < len(walkers[0]):
        index = np.linspace(0, len(walkers[0]) - 1, args.retrain_walkers).round().astype(int)
        walkers = tuple(w[index] for w in walkers)
    check = lambda pool: allocation.drift_check(plan, walkers, chi, args.retrain_rule, gain=args.retrain_gain,
                                                pool=pool)
    try:
        with training_pool() as pool:
            return check(pool)
    except Exception as error:
        print(f"training in worker processes failed ({type(error).__name__}: {error}); training in this process",
              flush=True)
        return check(None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chi", type=int, default=256, help="bond dimension of the saved DMRG trial (default 256)")
    parser.add_argument("--trial-file", type=Path, default=None,
                        help="another saved trial (default: the DMRG trial dmrg_chi<chi>.npz)")
    parser.add_argument("--side", type=int, default=SIDE,
                        help="the side x side lattice (default 6; boundaries: --boundary); another side needs "
                             "--trial-file (its h1 must be "
                             "this lattice's; its nelec is used) and writes by default to sq<side>x<side>_doped/ (the 8x8 "
                             "runs go through ex_8x8_doped.py)")
    parser.add_argument("--boundary", default="open", choices=BOUNDARIES,
                        help="boundaries of both sides (hubbard_h1): open (default), or periodic / antiperiodic, a "
                             "torus; a torus needs --trial-file (its h1 must be this torus) and writes by default to "
                             "sq<side>x<side>pp_doped/ (aa for antiperiodic)")
    parser.add_argument("--chi-w", type=int, default=16, help="walker bond per spin channel (default 16)")
    parser.add_argument("--measure-chi", type=int, default=None,
                        help="walker bond of the energy and szsz measurement (default: --chi-w), e.g. 64: the walkers "
                             "propagate at --chi-w and are converted at this bond to be measured")
    parser.add_argument("--mpo", action="store_true",
                        help="energy through the MPO with dense walker legs (trot.gmps.dense_engine.mpo_numerator): no "
                             "H|trial> cache is read or built (the 18.9 GB of blocks at chi_T 512, ~76 GB at 1024 do not "
                             "exist), the walkers are measured at --measure-chi (default --chi-w); szsz is measured on "
                             "the same dense legs (dense_engine.szsz_contract) unless --no-szsz")
    parser.add_argument("--no-szsz", action="store_true",
                        help="measure the energy only: no szsz kernel is compiled or run (with the sector measurement "
                             "plan at chi_T 512 and bond 64 its environment stack needs ~24 GB per walker); the walkers "
                             "saved every --save-every blocks allow measuring it afterwards")
    parser.add_argument("--no-density", action="store_true",
                        help="no densities: without it the mixed <n_i,up>, <n_i,dn> (spin_density, (2, L)) are measured "
                             "with the energy (two sweeps per walker, little next to szsz) and saved as szsz is "
                             "(spin_density_blocks.npz, result.npz)")
    parser.add_argument("--per-walker", action="store_true",
                        help="after every block (equilibration included) save every walker's own measurements before the "
                             "comb to <out>/measurements_block<b>.npz: local_energy (as measured, before the outlier "
                             "rule), e_ref, weights (as the averages use them), comb_index and, unless --no-szsz, the "
                             "(n_walkers, L, L) szsz, unless --no-density the (n_walkers, 2, L) spin_density "
                             "(trot.prop.mps_cpmc.make_block's record_samples)")
    parser.add_argument("--dense", action="store_true",
                        help="dense walker legs (trot.gmps.dense_engine): bond --chi-w, each walker keeping its own "
                             "states, no frozen sector counts; needs --measure-chi (the sector plan that measures)")
    parser.add_argument("--dense-move", default="gram", choices=["gram", "cans"],
                        help="how the dense conversion moves its orthogonality centre")
    parser.add_argument("--dense-gap", type=float, default=None,
                        help="the dense gate eigh's per-charge shift in units of trace(G) (default 1e-7; dense walkers "
                             "are validated at --chi-w <= 16 only)")
    parser.add_argument("--dense-eigh", default="default", choices=["default", "jacobi"],
                        help="the dense conversion's eigh: default (XLA's choice: Jacobi up to 32 x 32, syevd above) "
                             "or jacobi (at every size)")
    parser.add_argument("--orbital-plan", default="rank_exact", choices=["adaptive", "rank_exact", "maximal"],
                        help="gate plan of the walker conversion; rank_exact (default) is exact for every walker, "
                             "adaptive was the production plan until 2026-10-20 (its runs carry no suffix in the tag, "
                             "rank_exact runs end in _rank_exact)")
    parser.add_argument("--plan-reference", default="natural", choices=["natural", "rhf"])
    parser.add_argument("--weight-floor", type=float, default=1e-8)
    parser.add_argument("--rotation", type=float, default=None,
                        help="trial spin rotation about y, degrees (0: none). Default 90, or 0 for a spin-singlet trial "
                             "file (meta spin_square < 1e-6: dmrg_trial_su2_block2.py's), which the rotation leaves "
                             "unchanged while merging its (N_up, N_dn) labels into N (default_rotation)")
    parser.add_argument("--walker-start", default="natural", choices=["natural", "rhf", "uhf", "walkers"],
                        help="where the walkers start: natural (the production start: every walker on the natural "
                             "determinant of the unrotated trial's rdm1), rhf (the free-electron determinant), uhf (the "
                             "UHF determinant of --uhf-file) or walkers (the walkers of --start-walkers, e.g. another "
                             "run's walkers_block<b>.npz, with overlaps and energies recomputed for this trial)")
    parser.add_argument("--start-walkers", type=Path, default=None,
                        help="walkers_block<b>.npz of --walker-start walkers")
    parser.add_argument("--e-estimate-start", default="walkers",
                        help="where the energy estimate starts (driver.prepare_mps_cpmc e_estimate_start): walkers (the "
                             "start determinant's local energy, the default), trial (<T|H|T>) or a number, e.g. the "
                             "reference E_0. It must lie within sqrt(2/dt) (20 at dt 0.005) of the answer: farther, the "
                             "outlier rule pins the estimate (the U_eff = 2 singlet trial's start -9.25 stayed there)")
    parser.add_argument("--start-name", default="walkers",
                        help="name of a --walker-start walkers start in the tag (_start<name>, default walkers)")
    parser.add_argument("--uhf-file", type=Path, default=TRIALS / "uhf.npz",
                        help="Ca, Cb of --walker-start uhf (default: the pyscf UHF that seeded the DMRG trials)")
    parser.add_argument("--seed", type=int, default=1234, help="random seed (default 1234; another adds _s<seed>)")
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("SAVE_EVERY", 0)),
                        help="save the walkers (walkers_block<b>.npz) at the start, after every N-th block and after the "
                             "last one (default SAVE_EVERY, else 0: no walkers saved)")
    parser.add_argument("--szsz-every", type=int, default=1,
                        help="write <out>/szsz_blocks.npz (every block's szsz so far, with the sampling blocks' mean and "
                             "error: save_szsz_blocks) and spin_density_blocks.npz (the densities, the same keys) after "
                             "every N-th block and after the last one (default 1; 0: none, "
                             "only result.npz at the end); with --n-chunks (no search: the search's settling blocks "
                             "would shift the sampling blocks)")
    parser.add_argument("--n-chunks", type=int, default=None,
                        help="walker chunks of the steps, fixed: no automatic search (default: the search from 1, which "
                             "compiles every candidate, ~20 min each at chi_T 2048, and leaves the energy's chunks at "
                             "--measure-chunk walkers until n_chunks exceeds 400 / --measure-chunk)")
    parser.add_argument("--measure-chunk", type=int, default=None,
                        help="walkers per chunk of the energy and szsz (default: TROT_MEASURE_CHUNK, else 20); the MPO "
                             "energy at bond 64 peaked at 41 GB in chunks of 4 at chi_T 1024 (its buffers grow with "
                             "chi_T)")
    parser.add_argument("--retrain-every", type=int, default=0,
                        help="a drift check of the walker plan's kept counts every N blocks, equilibration and "
                             "sampling (0: none); needs --measure-chi")
    parser.add_argument("--retrain-at", type=int, nargs="*", default=[],
                        help="further blocks to check at (counted over equilibration and sampling)")
    parser.add_argument("--retrain-gain", type=float, default=0.10,
                        help="relative drop of the mean discarded weight that makes a check retrain (default 0.10)")
    parser.add_argument("--retrain-rule", default="consensus", choices=list(allocation.RULES),
                        help="training rule (trot.gmps.allocation)")
    parser.add_argument("--retrain-walkers", type=int, default=0,
                        help="walkers to train on, evenly spaced (0: all of them, copies included)")
    parser.add_argument("--profile", action="store_true",
                        help="trace block --profile-block with jax.profiler in windows into <out>/profile and report "
                             "where its time goes (trot.gmps.block_profile); needs TROT_BLOCKS_PER_CALL=1")
    parser.add_argument("--profile-block", type=int, default=2,
                        help="the block --profile traces, counted over equilibration and sampling (default 2: block 1 "
                             "loads the compiled program)")
    parser.add_argument("--profile-every", type=float, default=150.0,
                        help="seconds between the starts of --profile's trace windows (default 150)")
    parser.add_argument("--profile-at", type=float, nargs="+", default=None,
                        help="instead of --profile-every: the windows' starts in seconds into the block (each window is "
                             "a profiler session; job 7358122 segfaulted stopping its 4th)")
    parser.add_argument("--profile-window", type=float, default=12.0,
                        help="seconds of every --profile trace window (default 12: ~2 half steps or ~1 measurement "
                             "chunk of the 8x8 at chi_T 2048, ~3e5 events)")
    parser.add_argument("--memory-only", action="store_true",
                        help="prepare the run, compile its block program and stop: XLA's memory estimate of the block "
                             "(temp, arguments, outputs), the allocator's peak after the setup and the host's peak RSS, "
                             "in the log and in <out>/memory.json; no blocks. The compile lands in the persistent cache, "
                             "so a run with the same flags then starts from it")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.n_chunks is not None and args.n_chunks < 1 or args.measure_chunk is not None and args.measure_chunk < 1:
        raise SystemExit("--n-chunks and --measure-chunk must be positive")
    if args.measure_chunk is not None:
        engine.MEASURE_CHUNK = args.measure_chunk  # engine.measure_chunks reads it when the block is traced

    if (args.side != SIDE or args.boundary != "open") and args.trial_file is None:
        raise SystemExit(f"--side {args.side} --boundary {args.boundary} needs --trial-file (the saved trials of "
                         f"{TRIALS} are the open {SIDE}x{SIDE})")
    trial_path = args.trial_file or TRIALS / f"dmrg_chi{args.chi}.npz"
    if args.rotation is None:
        args.rotation = default_rotation(trial_path)
        if args.rotation == 0.0:
            print(f"{trial_path.name} is a spin singlet: used unrotated, with its (N_up, N_dn) labels (--rotation 0)",
                  flush=True)
    tag = f"{trial_path.stem}_w{args.chi_w}"
    if args.mpo:
        if args.retrain_every or args.retrain_at:
            raise SystemExit("--mpo is not combined with retraining (it measures with its own dense plan)")
        tag += "_mpo"
    if args.dense:
        if args.measure_chi is None and not args.mpo:
            raise SystemExit("--dense needs --measure-chi (the energy and szsz are measured with a sector plan)")
        if args.retrain_every or args.retrain_at:
            raise SystemExit("--dense has no frozen counts to retrain")
        tag += f"_dense{args.dense_move if args.dense_move != 'gram' else ''}"
    if args.measure_chi is not None and (args.measure_chi != args.chi_w or args.dense):
        tag += f"_m{args.measure_chi}"
    if args.orbital_plan != "adaptive":
        tag += f"_{args.orbital_plan}"
    if args.plan_reference != "natural":
        tag += f"_ref{args.plan_reference}"
    if args.weight_floor != 1e-8:
        tag += f"_floor{args.weight_floor:g}"
    if args.rotation != 90.0:
        tag += f"_rot{args.rotation:g}"
    if (args.walker_start == "walkers") != (args.start_walkers is not None):
        raise SystemExit("--walker-start walkers and --start-walkers go together")
    start_file = {"walkers": args.start_walkers, "uhf": args.uhf_file}.get(args.walker_start)
    if start_file is not None and not start_file.exists():
        raise SystemExit(f"{start_file} not found")
    if args.walker_start != "natural":
        tag += f"_start{args.start_name if args.walker_start == 'walkers' else args.walker_start}"
    if args.seed != 1234:
        tag += f"_s{args.seed}"
    retraining = bool(args.retrain_every or args.retrain_at)
    if retraining:
        if args.measure_chi is None or args.measure_chi == args.chi_w:
            raise SystemExit("--retrain-every / --retrain-at need --measure-chi (a separate measurement plan): the "
                             "energy must not depend on the walker plan that changes during the run")
        tag += f"_rt{args.retrain_every or 'at'}{args.retrain_rule}"
    if args.profile:
        if retraining:
            raise SystemExit("--profile is not combined with retraining (both are run_qmc's chunk hook)")
        tag += "_profile"
    if args.boundary != "open":
        walkers = WALKERS.with_name(f"{lattice_name(args.side, args.boundary)}_doped")
    else:
        walkers = WALKERS if args.side == SIDE else WALKERS.with_name(f"sq{args.side}x{args.side}_doped")
    out = args.out or walkers / tag
    existing = [p.name for pattern in ("walkers_block*.npz", "szsz_blocks.npz", "spin_density_blocks.npz",
                                       "measurements_block*.npz", "result.npz")
                for p in out.glob(pattern)]
    if existing:
        raise SystemExit(f"{out} already holds another run's output ({existing[0]}); pass another --out")
    out.mkdir(parents=True, exist_ok=True)
    print(f"run {tag} to {out}: " + (f"walkers every {args.save_every} blocks" if args.save_every > 0 else
                                     "no walkers saved"), flush=True)

    # persistent compile cache (as run_mps_cpmc.py --compile-cache): a rerun with the same shapes loads the block
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/trot_jax_compile"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

    h1 = hubbard_h1(args.side, boundary=args.boundary)
    print(f"lattice {lattice_name(args.side, args.boundary)}: {args.side}x{args.side}, {args.boundary} boundaries, "
          f"{int(np.count_nonzero(np.triu(h1)))} bonds", flush=True)
    if args.walker_start == "uhf":  # the default --uhf-file is the open 6x6's
        with np.load(args.uhf_file) as z:
            uhf_h1 = np.asarray(z["h1"]) if "h1" in z.files else None
        if uhf_h1 is None and args.boundary != "open" or uhf_h1 is not None and not (
                uhf_h1.shape == h1.shape and np.allclose(uhf_h1, h1)):
            raise SystemExit(f"{args.uhf_file} is not a UHF of this lattice (no h1 to check, or another h1): pass the "
                             f"--uhf-file of {lattice_name(args.side, args.boundary)}")
    trial, htrial, nelec = load_trial(trial_path, args.rotation, h1=h1, with_htrial=not args.mpo)
    sys = System(len(h1), nelec, "unrestricted")
    ham = HamHubbard(jnp.asarray(h1), U)
    start_args, start = walker_start(args, len(h1), nelec, n_walkers=400)
    if args.e_estimate_start not in ("walkers", "trial"):
        try:
            args.e_estimate_start = float(args.e_estimate_start)
        except ValueError:
            raise SystemExit(f"--e-estimate-start: walkers, trial or a number, not {args.e_estimate_start!r}")
    start_args["e_estimate_start"] = args.e_estimate_start
    start["e_estimate_start"] = args.e_estimate_start
    params = QmcParamsMps(
        n_walkers=400,
        n_chunks=args.n_chunks or 1,  # the steps in one batch of 400 walkers unless --n-chunks
        auto_n_chunks=args.n_chunks is None,
        n_eql_blocks=int(os.environ.get("N_EQL", 100)),
        n_blocks=int(os.environ.get("N_BLOCKS", 200)),
        dt=0.005,
        n_prop_steps=50,
        weight_floor=args.weight_floor,
        seed=args.seed,
        occupation_tolerance=1e-10,
        orbital_plan=args.orbital_plan,
        walker_channel_chi=args.chi_w,
        measure_channel_chi=args.measure_chi,
        energy_kernel="mpo" if args.mpo else "blocked",
        plan_reference=args.plan_reference,
        walker_start="rhf" if args.walker_start == "rhf" else "natural",  # uhf / walkers: prepare_mps_cpmc's start
        walker_conversion="dense" if args.dense else "sector",
        dense_move=args.dense_move,
        dense_charge_gap=args.dense_gap,
        dense_eigh=args.dense_eigh,
    )
    if args.profile:
        block_profile.check(args.profile_block, params.n_eql_blocks + params.n_blocks)
    n_measure = engine.measure_chunks(params.n_walkers, params.n_chunks)
    print(f"steps in {params.n_chunks} chunk(s){' (automatic search)' if params.auto_n_chunks else ', no search'}; "
          f"energy{'' if args.no_szsz else ', szsz'}{'' if args.no_density else ', densities'} in {n_measure} chunks of "
          f"{params.n_walkers // n_measure} walkers",
          flush=True)
    kernel_flags = dict(right_envs=dense_engine.RIGHT_ENVS, mpo_kernel=dense_engine.MPO_KERNEL,
                        measure_convert_chunk=engine.MEASURE_CONVERT_CHUNK, measure_barrier=engine.MEASURE_BARRIER,
                        szsz_group=dense_engine.SZSZ_GROUP, trial_gemm=dense_engine.TRIAL_GEMM,
                        prop_gemm=dense_engine.PROP_GEMM, contract=dense_engine.grouped_gemm.CONTRACT,
                        dense_labels=dense_engine.DENSE_LABELS, convert_once=engine.CONVERT_ONCE,
                        cublas_grouped=dense_engine.grouped_gemm.CUBLAS_GROUPED,
                        field_compact=dense_engine.FIELD_COMPACT, szsz_fill=dense_engine.SZSZ_FILL,
                        szsz_barrier=dense_engine.SZSZ_BARRIER,
                        measure_precision=os.environ.get("TROT_MEASURE_PRECISION", "f64"),
                        precision_check=os.environ.get("TROT_MEASURE_PRECISION_CHECK", ""),
                        split_block=trot_driver.SPLIT_BLOCK, measure_reweight=mps_cpmc.MEASURE_REWEIGHT)
    print("kernels (TROT_RIGHT_ENVS, TROT_MPO_KERNEL, TROT_MEASURE_CONVERT_CHUNK, TROT_MEASURE_BARRIER, TROT_SZSZ_GROUP, "
          "TROT_TRIAL_GEMM, TROT_PROP_GEMM, TROT_CONTRACT, TROT_DENSE_LABELS, TROT_CONVERT_ONCE, TROT_CUBLAS_GROUPED, "
          "TROT_FIELD_COMPACT, TROT_SZSZ_FILL, TROT_SZSZ_BARRIER, TROT_MEASURE_PRECISION, TROT_MEASURE_PRECISION_CHECK, "
          "TROT_SPLIT_BLOCK, TROT_MEASURE_REWEIGHT): "
          + ", ".join(f"{k}={v}" for k, v in kernel_flags.items()), flush=True)
    print(f"trial labels: {'(N_up, N_dn)' if args.rotation == 0 else 'N (spin-rotated)'}; dense trial blocks keyed by "
          f"{'(N_up, N_dn)' if args.rotation == 0 and dense_engine.DENSE_LABELS == 'pair' else 'N'}", flush=True)
    manifest = dict(trial_file=str(trial_path), lattice=lattice_name(args.side, args.boundary), side=args.side,
                    boundary=args.boundary, htrial_cutoff=CUTOFF, rotation_degrees=args.rotation,
                    measure_chunk=engine.MEASURE_CHUNK, kernels=kernel_flags,
                    rotated_trial="as_is", natural_rdm1="before", save_every=args.save_every,
                    szsz_every=args.szsz_every, szsz=not args.no_szsz, density=not args.no_density, tag=tag,
                    start=start,
                    retrain=dict(every=args.retrain_every, at=args.retrain_at, gain=args.retrain_gain,
                                 rule=args.retrain_rule, walkers=args.retrain_walkers),
                    params=dataclasses.asdict(params), job=os.environ.get("SLURM_JOB_ID"),
                    device=str(jax.devices()[0]))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    run = driver.prepare_mps_cpmc(sys=sys, params=params, ham_data=ham, trial=trial, htrial=htrial, **start_args)
    snapshots = [memory_snapshot("after the setup (trial, contexts, walker start)")]
    meta = dict(h1=h1, u=U, nelec=np.asarray(nelec))
    Ra, Rb = run.ops.plan.reference
    # the run's own frozen plan: rebuilt elsewhere it can differ (near-degenerate gate choices: the up channel's reference
    # loss came out 0.166 on genx against 0.156 in the run), so walker_truncation_check.py reads this one
    with open(out / "walker_plan.pkl", "wb") as handle:
        pickle.dump(dict(reference=(np.asarray(Ra), np.asarray(Rb)), orbital_plans=run.ops.plan.orbital_plans,
                         bond_plans=run.ops.plan.bond_plans), handle)
    if args.save_every > 0:
        np.savez(out / "walkers_block0000.npz", up=np.asarray(run.state.walkers[0]),
                 dn=np.asarray(run.state.walkers[1]), weights=np.asarray(run.state.weights),
                 overlaps=np.asarray(run.state.overlaps), block=0, tau=0.0, reference_up=np.asarray(Ra),
                 reference_dn=np.asarray(Rb), **meta)
    total, count = params.n_eql_blocks + params.n_blocks, [0]

    def record(up, dn, pre_comb_weights, comb_index, energy, weight, e_estimate, nodes):
        """Called after every block (trot.prop.mps_cpmc.make_block) with the walkers after its comb. Kept without
        --save-every, saving nothing: the compiled block stays that of the runs that save (the persistent compile
        cache), and handing over 400 walkers costs nothing next to a block."""
        count[0] += 1
        b = count[0]
        if args.save_every > 0 and (b % args.save_every == 0 or b == total):
            path = out / f"walkers_block{b:04d}.npz"
            np.savez(path, up=np.asarray(up), dn=np.asarray(dn), pre_comb_weights=np.asarray(pre_comb_weights),
                     comb_index=np.asarray(comb_index), block=b, tau=b * params.n_prop_steps * params.dt,
                     energy=float(energy), weight=float(weight), e_estimate=float(e_estimate),
                     node_encounters=int(nodes), **meta)
            print(f"walkers of block {b} saved to {path}", flush=True)
        return np.int32(0)

    # szsz is the memory and time hog of the large measurements; spin_density costs two sweeps per walker
    observables = (() if args.no_szsz else ("szsz",)) + (() if args.no_density else ("spin_density",))
    measured = [0]

    def record_samples(local_energy, e_ref, weights, comb_index, *observed):
        """Called after every block, before `record`, with the walkers' own measurements (before the comb)."""
        measured[0] += 1
        b = measured[0]
        values = {name: np.asarray(x) for name, x in zip(observables, observed)}
        np.savez(out / f"measurements_block{b:04d}.npz", local_energy=np.asarray(local_energy), e_ref=float(e_ref),
                 weights=np.asarray(weights), comb_index=np.asarray(comb_index), block=b,
                 sampling=bool(b > params.n_eql_blocks), **values)
        return np.int32(0)

    saved = dict(energy=[], weight=[], **{name: [] for name in observables})

    def record_observables(energy, weight, *values):
        """Called after every block with its energy, weight and observables (szsz, spin_density: the values run_qmc
        collects): <name>_blocks.npz after every --szsz-every-th block and after the last one. A failed save is
        reported, not raised: the run goes on, and result.npz still gets every block at the end."""
        for key, x in zip(("energy", "weight") + observables, (energy, weight) + values):
            saved[key].append(np.asarray(x))
        b = len(saved["energy"])
        if b % args.szsz_every == 0 or b == total:
            for name in observables:
                path = out / f"{name}_blocks.npz"
                try:
                    save_szsz_blocks(path, np.stack(saved[name]), saved["energy"], saved["weight"],
                                     params.n_eql_blocks, name=name)
                    if b == args.szsz_every or b % 20 == 0 or b == total:  # a line now and then, not every block
                        print(f"{name} of blocks 1-{b} saved to {path}", flush=True)
                except Exception as error:
                    print(f"saving the {name} of block {b} failed ({type(error).__name__}: {error})", flush=True)
        return np.int32(0)

    block_fn = driver.make_mps_block(record=record, record_samples=record_samples if args.per_walker else None,
                                     record_observables=record_observables if observables and args.szsz_every > 0
                                     else None)
    if args.memory_only:  # the block program's memory, compiled (and cached) but not run
        compiled = driver.memory_probe(run, block_fn=block_fn, observable_names=observables)
        snapshots.append(memory_snapshot("after compiling the block program"))
        memory_record(out / "memory.json", run, trial, args, params, snapshots, compiled)
        return
    hook = None
    if retraining:
        hook = driver.make_retrain_hook(run, partial(drift, args=args, chi=params.walker_channel_chi),
                                        every=args.retrain_every, at=args.retrain_at)
        print(f"retrain checks at blocks {hook.points} ({args.retrain_rule}, gain {args.retrain_gain:g})", flush=True)
    profiler = None
    if args.profile:
        profiler = hook = block_profile.BlockProfiler(run, out / "profile", block=args.profile_block,
                                                      every=args.profile_every, window=args.profile_window,
                                                      at=args.profile_at)
    with profiler.capture() if profiler is not None else contextlib.nullcontext():
        result = driver.run_prepared(run, block_fn=block_fn, observable_names=observables, chunk_hook=hook)
    if retraining:
        (out / "retrain_log.json").write_text(json.dumps(hook.log, indent=2, default=float) + "\n")
        for k, plan in enumerate(hook.plans[1:], start=1):
            with open(out / f"walker_plan_retrain{k}.pkl", "wb") as handle:
                pickle.dump(dict(reference=plan.reference, orbital_plans=plan.orbital_plans,
                                 bond_plans=plan.bond_plans), handle)
        taken = sum(entry["retrained"] for entry in hook.log)
        print(f"{len(hook.log)} retrain checks, {taken} new walker plans; log in {out / 'retrain_log.json'}",
              flush=True)
    szsz = {}  # result.npz's <name>, <name>_err, <name>_blocks of every observable (szsz, spin_density)
    for name in observables:
        szsz.update({name: np.asarray(result.observable_means[name]),
                     f"{name}_err": np.asarray(result.observable_stderrs[name]),
                     f"{name}_blocks": np.asarray(result.block_observables[name])})
    # the reweighted estimator (trot.prop.mps_cpmc, TROT_MEASURE_REWEIGHT): per sampling block and its analysis
    reweighted = trot_driver.reweighted_energy_analysis(result.block_diagnostics, error_method=result.error_method)
    rw = {}
    if reweighted is not None:
        rw = {f"block_{key}": np.asarray(result.block_diagnostics[key]) for key in mps_cpmc.REWEIGHT_KEYS}
        rw.update(energy_rw=reweighted["mean"], energy_rw_err=reweighted["stderr"],
                  energy_rw_shift=reweighted["shift"], energy_rw_shift_err=reweighted["shift_stderr"])
    np.savez(out / "result.npz",
             energy=float(result.mean_energy), energy_err=float(result.stderr_energy),
             block_energies=np.asarray(result.block_energies), block_weights=np.asarray(result.block_weights),
             trial_file=str(trial_path), tag=tag, **szsz, **rw)
    rw_text = "" if reweighted is None else (
        f"; reweighted {reweighted['mean']:.6f} +/- {reweighted['stderr']:.6f} (shift {reweighted['shift']:+.6f} "
        f"+/- {reweighted['shift_stderr']:.6f})")
    print(f"{tag}: E = {float(result.mean_energy):.6f} +/- {float(result.stderr_energy):.6f}{rw_text}; "
          f"saved to {out / 'result.npz'}", flush=True)
    snapshots.append(memory_snapshot("at the end (the peak covers the setup and every block)"))
    memory_record(out / "memory.json", run, trial, args, params, snapshots)
    if profiler is not None:
        profiler.report()


if __name__ == "__main__":
    main()
