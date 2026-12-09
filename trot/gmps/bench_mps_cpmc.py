"""Benchmark of MPS-CPMC through trot's driver (trot.gmps.driver), CPU or GPU, chain or any lattice.

The lattice, trial and engine flags are those of run_mps_cpmc.py (--trial-chi, --chi-w and --walkers take several
values). For every (trial chi, walker chi) the trial is built once (cached on disk) and the run prepared once at the
largest walker count (driver.prepare_mps_cpmc); every smaller count uses the first walkers of that start. For every
walker count the script compiles and times

  * step: --steps CPMC steps, the scan over 2 x steps half steps of the batched engine (engine.make_half_step),
  * energy: one local-energy measurement of every walker,
  * block: one production block as a run executes it, trot.driver.make_run_blocks with driver.make_mps_block
    (the steps, the walker QR, the energy and the comb),

and reports walker-steps/s, ms per step, compile times, XLA's memory and FLOP analysis of the step, the achieved FP64
GFLOP/s (XLA counts GEMMs and elementwise ops, not the eigh/Cholesky custom calls) and the custom calls in the step.
Timed calls run under jax.transfer_guard("disallow"): every input is on the device, so a host round trip raises.
Throughput must grow by --min-scaling from the smallest to the largest walker count, or batching is not paying off.

--profile DIR records a jax.profiler trace of one step call and summarises it (top kernels, kernel classes, busy
fraction). --circuit-only prints each conversion circuit's statistics, padding waste included, for every --bucket-sets
setting: host work only, any backend.

--stages times every piece of a CPMC block as its own compiled call on the same walkers (one chunk): the one-body
propagator, the walker QR, the conversion (and the Givens angles inside it), the walker blocks of the overlap plan,
the right environments, the HS field sweep, and the energy's numerator (H|trial>) and denominator (trial); with
their share of a --block-steps block. Separate calls cannot fuse across stages, so their sum is somewhat above the
fused step. With --observables (and --two-point-range, --entanglement-cuts, as run_mps_cpmc.py) the block's fused
measurement (energy and observables from one conversion per walker) is a stage too, and with --measure-subsets the
energy alone and the energy with each observable alone (the observables' costs). With --profile each stage of the
largest walker count is traced and summarised too. --ncu-stage NAME ...
runs one more call of those stages inside cudaProfilerStart/Stop, for Nsight Compute on the production-shaped launches
(run_mps_gpu.sh's PROFILER="ncu --profile-from-start off ..."; without it ncu also profiles the preparation's
one-walker launches, as jobs 7463816/7 did).

    python bench_mps_cpmc.py --L 100 --U 8 --trial-chi 8 16 --chi-w 32 --walkers 400 --dmrg-sweeps 30 \\
        --dmrg-init warm --trial-cache trial_cache_warm --steps 5 --out bench_mps_cpmc.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import itertools
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from trot.gmps import run_mps_cpmc as cli

# Dense FP64 peak (tensor cores where available), TFLOP/s, for the "% of peak" column.
FP64_PEAK = {"H100": 67.0, "H200": 67.0, "A100": 19.5, "V100": 7.8, "L40": 1.4, "A40": 0.6}

# --stages' stages, in the order stage_report runs them (--only-stages picks from these)
STAGES = ("one_body", "walker_qr", "angles", "conversion", "measure_conversion", "measurement", "overlap_blocks",
          "right_envs", "trial_leg", "field_sweep", "energy_numerator", "energy_denominator")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_lattice_arguments(parser)
    trial = parser.add_argument_group("trial")
    trial.add_argument("--trial-chi", type=int, nargs="+", required=True,
                       help="trial bonds; with --trial-file the file's bond, or 0 for whatever bond the file has (a "
                            "job submitted before its trial file exists)")
    cli.add_trial_arguments(trial)
    walkers = parser.add_argument_group("walkers")
    walkers.add_argument("--chi-w", type=int, nargs="+", default=[32], help="walker bond per spin channel (0: exact)")
    walkers.add_argument("--measure-chi", type=int, default=None,
                         help="a separate measurement plan at this channel bond (run_mps_cpmc.py's --measure-chi); "
                              "--stages then also times its conversion of every walker")
    cli.add_walker_plan_arguments(walkers)
    walkers.add_argument("--walkers", type=int, nargs="+", default=[400])
    walkers.add_argument("--steps", type=int, default=5, help="CPMC steps per timed call and per timed block")
    walkers.add_argument("--dt", type=float, default=0.005)
    walkers.add_argument("--weight-floor", type=float, default=1.0e-8)
    walkers.add_argument("--seed", type=int, default=1234)
    group = parser.add_argument_group("engine")
    cli.add_engine_arguments(group)
    group.add_argument("--n-chunks", type=int, default=1, help="walker chunks of every timed call")
    bench = parser.add_argument_group("benchmark")
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--no-energy", action="store_true", help="skip timing the energy measurement")
    bench.add_argument("--no-block", action="store_true", help="skip timing the production block")
    bench.add_argument("--min-scaling", type=float, default=4.0)
    bench.add_argument("--profile", default="", help="directory for a jax.profiler trace of one step call "
                       "(needs cuPTI, which the python/3.12.13 module's CUDA plugin cannot find)")
    bench.add_argument("--stages", action="store_true",
                       help="time every piece of a block (conversion, fields, energy, ...) on its own")
    bench.add_argument("--only-stages", nargs="+", default=None, choices=STAGES,
                       help="with --stages: time only these stages; the stages whose outputs they take still run, "
                            "untimed (e.g. measure_conversion measurement after a run that timed the others)")
    bench.add_argument("--no-step", action="store_true",
                       help="skip compiling and timing the fused CPMC step (its row prints NaN); for --stages runs "
                            "that only need the stages")
    bench.add_argument("--ncu-stage", nargs="*", default=[],
                       help="with --stages: run one more call of these stages between cudaProfilerStart and "
                            "cudaProfilerStop, for Nsight Compute with --profile-from-start off (only those calls' "
                            "kernels are profiled; e.g. right_envs field_sweep conversion)")
    bench.add_argument("--observables", nargs="*", default=[],
                       help="include these observables in the timed block and its fused measurement stage")
    bench.add_argument("--two-point-range", type=int, default=0, help="run_mps_cpmc.py's, for --observables")
    bench.add_argument("--entanglement-cuts", type=int, nargs="+", default=None,
                       help="run_mps_cpmc.py's, for --observables entanglement")
    bench.add_argument("--measure-subsets", action="store_true",
                       help="with --stages and --observables: also time the measurement of the energy alone and of the "
                            "energy with each observable alone (rows 'alone ...', not part of the block's sum)")
    bench.add_argument("--block-steps", type=int, default=50,
                       help="with --stages: CPMC steps per block for the stages' share of a block")
    bench.add_argument("--plans-only", action="store_true",
                       help="only print the propagation and measurement plans' layouts (paddings, environment memory per "
                            "walker, which site kernel takes each step, conversion sector sizes): host work only")
    bench.add_argument("--circuit-only", action="store_true",
                       help="only print each conversion circuit's statistics for every --bucket-sets setting")
    bench.add_argument("--bucket-sets", nargs="*", default=[],
                       help="with --circuit-only: bucket settings to compare, e.g. none 16 8,16 4,8,16")
    bench.add_argument("--tolerance-scan", type=float, nargs="+", default=None, metavar="EPS",
                       help="only print the walker plan and conversion at each adaptive-plan tolerance (run_mps_cpmc.py "
                            "--occupation-tolerance): Givens windows, gates, circuit, the reference's norm lost at the "
                            "walker bond and the plan loss of determinants away from the reference; host work only, "
                            "one JSON line per tolerance to --out")
    bench.add_argument("--check-occupation-tolerance", type=float, metavar="EPS",
                       help="screen EPS on the reference determinants at the start and end (absolute complex local "
                            "energy error <= 1e-8) and on matched random walks through every half step (same survivors, "
                            "relative weight, orbital and overlap-ratio errors <= 1e-8). Check the block observables.")
    bench.add_argument("--out", default="bench_mps_cpmc.jsonl")
    if not any("--trial-file" in action.option_strings for action in parser._actions):  # run_mps_cpmc's lattice has it
        trial.add_argument("--trial-file", default=None,
                           help="a saved trial (prepare_trial_6x6.py's dmrg_chi*.npz) instead of a DMRG one; its "
                                "H|trial> cache (prepare_htrial_saved.py) must exist (not for --energy two_point); "
                                "nelec comes from the file")
    trial.add_argument("--htrial-cutoff", type=float, default=1.0e-13,
                       help="with --trial-file: the compression cutoff its H|trial> cache was made with")
    args = parser.parse_args(argv)
    cli.check_lattice_arguments(parser, args)
    if args.trial_file and len(args.trial_chi) != 1:
        parser.error("--trial-file takes one --trial-chi (the file's bond)")
    if args.only_stages and not args.stages:
        parser.error("--only-stages needs --stages")
    if args.check_occupation_tolerance is not None:
        import math

        if (args.orbital_plan != "adaptive" or not math.isfinite(args.check_occupation_tolerance)
                or args.check_occupation_tolerance <= 0 or args.check_occupation_tolerance == args.occupation_tolerance):
            parser.error("--check-occupation-tolerance needs an adaptive plan and a positive, different tolerance")
        if args.plans_only or args.circuit_only or args.tolerance_scan or args.stages:
            parser.error("--check-occupation-tolerance is a separate benchmark mode")
        if (len(args.walkers) != 1 or len(args.chi_w) != 1 or len(args.trial_chi) != 1 or args.walkers[0] < 2
                or args.steps < 1 or args.n_chunks < 1):
            parser.error("use one walker count (at least two), one trial and walker bond, and positive steps and chunks")
    return args


# ---------------------------------------------------------------------------------------------
# Compiled-call analysis and timing
# ---------------------------------------------------------------------------------------------


def fp64_peak(kind):
    """Peak of the card, scaled to the slice's share for a MIG device ("MIG 2g.20gb": 2/7)."""
    share = 1.0
    mig = re.search(r"MIG (\d)g\.", kind)
    if mig:
        share = int(mig.group(1)) / 7
    for key, value in FP64_PEAK.items():
        if key in kind.upper():
            return value * share
    return None


def flops_of(compiled):
    try:
        cost = compiled.cost_analysis()
    except Exception:
        return None
    if isinstance(cost, (list, tuple)):
        cost = cost[0] if cost else {}
    return float(cost.get("flops", 0.0)) if cost else None


def compiled_memory(compiled):
    try:
        m = compiled.memory_analysis()
        return dict(temp_bytes=int(m.temp_size_in_bytes), argument_bytes=int(m.argument_size_in_bytes),
                    output_bytes=int(m.output_size_in_bytes))
    except Exception:  # not every backend reports it
        return {}


def hlo_census(compiled):
    try:
        text = compiled.as_text()
    except Exception:
        return {}
    calls = re.findall(r'custom_call_target="([^"]+)"', text)
    census = {name: calls.count(name) for name in sorted(set(calls))}
    return dict(custom_calls=census, while_loops=len(re.findall(r"\bwhile\(", text)),
                conditionals=len(re.findall(r"\bconditional\(", text)),
                fusions=len(re.findall(r"\bfusion\(", text)))


def compile_timed(fn, args):
    """(compiled, compile seconds) of jax.jit(fn) for args."""
    import jax

    start = time.perf_counter()
    compiled = jax.jit(fn).lower(*args).compile()
    return compiled, time.perf_counter() - start


def timed(compiled, args, repeats):
    """Best-of time of an AOT-compiled call, under a transfer guard: all inputs are
    already on the device, so any implicit host<->device copy raises."""
    import jax

    jax.block_until_ready(compiled(*args))  # warm-up (not guarded: first-call setup)
    best = float("inf")
    with jax.transfer_guard("disallow"):
        for _ in range(repeats):
            start = time.perf_counter()
            jax.block_until_ready(compiled(*args))
            best = min(best, time.perf_counter() - start)
    return best


def is_oom(error):
    text = str(error)
    return "RESOURCE_EXHAUSTED" in text or "out of memory" in text.lower()


def summarize_trace(trace_dir, wall_seconds, n_calls=1, top=25):
    """Top GPU kernels, kernel classes and busy fraction from the Perfetto/Chrome trace of jax.profiler."""
    files = sorted(Path(trace_dir).rglob("*perfetto_trace.json.gz")) or sorted(Path(trace_dir).rglob("*.trace.json.gz"))
    if not files:
        return dict(error=f"no trace json under {trace_dir}")
    with gzip.open(files[-1], "rt") as stream:
        data = json.load(stream)
    events = data["traceEvents"] if isinstance(data, dict) else data
    process = {e["pid"]: e.get("args", {}).get("name", "") for e in events
               if e.get("ph") == "M" and e.get("name") == "process_name"}
    thread = {(e["pid"], e.get("tid")): e.get("args", {}).get("name", "") for e in events
              if e.get("ph") == "M" and e.get("name") == "thread_name"}
    gpu_pids = {pid for pid, name in process.items() if "GPU" in name.upper() and "HOST" not in name.upper()}
    device = [e for e in events if e.get("ph") == "X" and e.get("pid") in gpu_pids and "dur" in e]
    kernels = [e for e in device if "stream" in str(thread.get((e["pid"], e.get("tid")), "")).lower()] or device
    by_name = defaultdict(lambda: [0.0, 0])
    for e in kernels:
        by_name[e.get("name", "?")][0] += e["dur"]
        by_name[e.get("name", "?")][1] += 1
    total = sum(v[0] for v in by_name.values()) or 1e-12
    patterns = [("solver", r"cusolver|syevd|syevj|geqrf|orgqr|potrf|getrf|gesvd|trsm|jacobi|cholesky|larf"),
                ("gemm", r"gemm|cutlass|cublas|xmma|matmul|dot"), ("copy", r"memcpy|memset|copy"),
                ("fusion", r"fusion|loop|reduce|select|broadcast|slice|scatter|gather|concat|transpose|iota")]
    classes = defaultdict(float)
    for name, (dur, _) in by_name.items():
        label = next((lab for lab, pat in patterns if re.search(pat, name, re.IGNORECASE)), "other")
        classes[label] += dur / 1e6
    busy, end = 0.0, -float("inf")
    for a, b in sorted((e["ts"], e["ts"] + e["dur"]) for e in kernels):
        busy += max(0.0, b - max(a, end))
        end = max(end, b)
    ranked = sorted(by_name.items(), key=lambda kv: -kv[1][0])[:top]
    return dict(file=str(files[-1]), kernels_per_call=len(kernels) / max(n_calls, 1),
                mean_kernel_us=total / max(len(kernels), 1), kernel_seconds=total / 1e6,
                busy_fraction=busy / 1e6 / wall_seconds if wall_seconds else None, classes=dict(classes),
                top=[dict(name=n[:140], count=c, share=d / total, mean_us=d / c) for n, (d, c) in ranked])


def cuda_profiler_call(compiled, args):
    """One call of compiled(*args) between cudaProfilerStart and cudaProfilerStop (the CUDA runtime's, on the device's
    primary context, which JAX uses): under `ncu --profile-from-start off` only this call's kernels are profiled
    (--ncu-stage). Without a profiler attached the two calls do nothing."""
    import ctypes

    import jax

    for name in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            cudart = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("--ncu-stage needs the CUDA runtime library (libcudart, from the cuda module)")
    jax.block_until_ready(compiled(*args))  # nothing of an earlier call is still running
    status = cudart.cudaProfilerStart()
    try:
        jax.block_until_ready(compiled(*args))
    finally:
        cudart.cudaProfilerStop()
    print(f"         profiler range: one call (cudaProfilerStart returned {status})", flush=True)


def profile_call(compiled, args, path):
    """One traced call of compiled(*args) into path, summarised."""
    import jax

    try:
        context = jax.profiler.trace(path, create_perfetto_trace=True)
    except TypeError:
        context = jax.profiler.trace(path)
    with context:
        start = time.perf_counter()
        jax.block_until_ready(compiled(*args))
        call_seconds = time.perf_counter() - start
    # Closing the profiler serializes the trace, which can take longer than the GPU call itself.
    summary = summarize_trace(path, call_seconds)
    summary["profiled_call_seconds"] = call_seconds
    if "error" not in summary:
        print(f"         trace: {summary['kernels_per_call']:.0f} kernels per call, "
              f"mean {summary['mean_kernel_us']:.1f} us,"
              f" GPU busy {100 * (summary['busy_fraction'] or 0):.0f}% of the wall time; classes (s) "
              + ", ".join(f"{k} {v:.3f}" for k, v in sorted(summary["classes"].items(), key=lambda kv: -kv[1])))
        for row in summary["top"][:10]:
            print(f"           {100 * row['share']:5.1f}%  {row['count']:7d} x {row['mean_us']:8.1f} us  "
                  f"{row['name'][:90]}")
    return summary


def stage_report(kernels, plan, state, data, args, weight_floor, step_ms, profile_dir="", measure_kernels=None,
                 measurement=None):
    """--stages: the pieces of a CPMC block, each compiled and timed on its own on these walkers (one chunk), in
    the order a half step runs them; each stage's inputs are the previous stages' outputs. measure_kernels: the
    kernels of a separate measurement plan (--measure-chi), whose conversion of every walker is timed too (once per
    block). measurement: (measurement context, its device data) for --observables: the block's fused measurement (the
    energy and the observables from one conversion per walker, in the measurement chunks) is timed too, once per block,
    with measure_conversion inside it. Returns the rows."""
    from functools import partial

    import jax
    import jax.numpy as jnp
    import numpy as np

    from trot.gmps import engine
    from trot.prop.mps_cpmc import MEASURE_REWEIGHT

    op, ep = kernels.overlap_plan, kernels.energy_plan
    plans = tuple(plan.orbital_plans)
    groups = [((0, 1), plans)] if kernels.converter.spin_batched else [((0,), plans[:1]), ((1,), plans[1:])]
    S = args.block_steps

    def one_body(wu, wd, data):
        up, down = engine.spin_propagators(data.exp_h1_half)
        return up @ wu, down @ wd

    def walker_qr(ca, cb):
        qa, da = kernels.batch_qr(ca)
        qb, db = kernels.batch_qr(cb)
        return qa, qb, da * db

    def angles(qa, qb):
        def one(qa1, qb1):
            C = (qa1, qb1)
            return [engine.device_channel_angles(jnp.stack([C[s] for s in channels]), list(group))
                    for channels, group in groups]
        return jax.vmap(one)(qa, qb)

    def conversion(qa, qb):
        return jax.vmap(kernels.converter.convert)(qa, qb)

    def measure_conversion(qa, qb):
        convert = jax.vmap(measure_kernels.converter.convert)
        n = n_measure
        if fused is not None:
            if engine.MEASURE_CONVERT_CHUNK > 0:
                n = engine.convert_chunks(qa.shape[0])
            elif engine.MEASURE_CONVERT_GROUP > 0:
                n = engine.convert_groups(qa.shape[0], n_measure)
        return engine.chunked(convert, n, qa, qb)

    def overlap_blocks(alpha, beta):
        return jax.vmap(lambda a, b: engine.walker_blocks(a, b, op))(alpha, beta)

    def right_envs(wb, data):
        return jax.vmap(lambda w: engine.right_environments(w, data.trial, op))(wb)

    def field_sweep(ca, cb, randoms, wb, prefactor, right, now, data):
        sweep = partial(engine.field_sweep, hs=data.hs, weight_floor=weight_floor, fixed_blocks=data.trial, plan=op)
        return jax.vmap(sweep)(ca, cb, randoms, wb, prefactor, right, now)

    def trial_leg(right, data):
        """A speed probe, not an environment: the trial leg alone of a right-environment sweep, every transition's
        padded fixed block F_t (Pt x Pt') against the walker batch's environment block of its outgoing label,
        Y[w, t] = E[w, dst_t] F_t^T, as one walker-batched GEMM per site (XLA's dot: cuBLAS ZGEMM, the FP64 tensor
        cores), the walkers and the (A, B) legs folded into its rows. Against right_envs (the site kernel doing all
        three legs on the exact blocks) it tells whether the site kernel's trial leg is worth moving to tensor cores."""
        sums = []
        for site, sp in enumerate(op.sites):
            F = data.trial[site]  # (T, k, K): padded to the site's largest blocks
            X = right[site + 1][:, np.asarray(sp.dst), :, :, :F.shape[2]]  # (W, T, Pa', Pb', K)
            sums.append(jnp.sum(jnp.einsum("wtabK,tkK->wtabk", X, F)))
        return jnp.stack(sums)

    def trial_leg_work():
        """The probe's FMAs per walker, padded (as trial_leg does them: the fixed blocks are padded to the bonds'
        pads, fixed_rows / fixed_cols) and exact (each transition's own blocks)."""
        padded = exact = 0
        for site, sp in enumerate(op.sites):
            pa, pb, pt = (int(x) for x in op.pads[site + 1])
            padded += len(sp.dst) * pa * pb * pt * int(op.pads[site][2])
            shapes = np.asarray(sp.walker_shapes)  # (alpha rows, alpha cols, beta rows, beta cols)
            exact += int(sum(int(A) * int(B) * int(k) * int(K) for (_, A, _, B), (k, K)
                             in zip(shapes, sp.fixed_shapes)))
        return padded, exact

    def in_chunks(fn, n, *trees):
        """fn over the walker axis of pytrees (the per-site tensors of the converted walkers) in n chunks."""
        split = lambda x: x.reshape((n, x.shape[0] // n) + x.shape[1:])
        out = jax.lax.map(lambda xs: fn(*xs), tuple(jax.tree_util.tree_map(split, t) for t in trees))
        return jax.tree_util.tree_map(lambda y: y.reshape((-1,) + y.shape[2:]), out)

    def energy_numerator(alpha, beta, data):  # in the chunks the block measures the energy in (engine.measure_chunks)
        one = lambda a, b: engine.energy_numerator(a, b, data.htrial, ep)
        return in_chunks(jax.vmap(one), n_measure, alpha, beta)

    def energy_denominator(alpha, beta, data):
        one = lambda a, b: engine.left_contract(engine.walker_blocks(a, b, op), data.trial, op)
        return in_chunks(jax.vmap(one), n_measure, alpha, beta)

    rows = []

    def stage(name, fn, inputs, per_block, part_of=None):
        try:
            compiled, compile_seconds = compile_timed(fn, inputs)
            memory = compiled_memory(compiled)
            if memory:  # before the call: a stage that runs out of device memory still shows what XLA asked for
                print(f"         stage {name}: compiled in {compile_seconds:.1f} s; XLA memory: arguments "
                      f"{memory['argument_bytes'] / 2**30:.2f} GiB, outputs {memory['output_bytes'] / 2**30:.2f} GiB, "
                      f"temp {memory['temp_bytes'] / 2**30:.2f} GiB", flush=True)
            out = jax.block_until_ready(compiled(*inputs))
            seconds = timed(compiled, inputs, args.repeats)
        except Exception as error:  # a stage that does not fit leaves a row of NaN; the table still prints
            if not is_oom(error):
                raise
            print(f"         stage {name}: out of device memory", flush=True)
            rows.append(dict(stage=name, ms=float("nan"), per_block=per_block, part_of=part_of,
                             compile_seconds=float("nan"), xla_flops=None, gflops_per_s=None))
            return None
        flops = flops_of(compiled)
        rows.append(dict(stage=name, ms=1e3 * seconds, per_block=per_block, part_of=part_of,
                         compile_seconds=compile_seconds, xla_flops=flops,
                         gflops_per_s=None if flops is None else flops / seconds / 1e9))
        # each stage as it finishes: a job that runs out of time still leaves the stages it timed
        print(f"         stage {name}: {1e3 * seconds:.2f} ms/call, x{per_block} per block = "
              f"{seconds * per_block:.2f} s/block (compile {compile_seconds:.1f} s)", flush=True)
        if profile_dir:
            print(f"         stage {name}:", flush=True)
            rows[-1]["trace"] = profile_call(compiled, inputs, os.path.join(profile_dir, name))
        if name in args.ncu_stage:
            print(f"         stage {name}: Nsight Compute range", flush=True)
            cuda_profiler_call(compiled, inputs)
        return out

    only = set(args.only_stages or STAGES)  # --only-stages: the stages timed

    def need(*names):
        return bool(only.intersection(names))

    def run(name, fn, inputs, per_block, part_of=None):
        """A stage whose outputs later stages take: timed if --only-stages names it, else only run (untimed)."""
        if name in only:
            return stage(name, fn, inputs, per_block, part_of)
        return jax.block_until_ready(jax.jit(fn)(*inputs))

    sweep_stages = ("overlap_blocks", "right_envs", "trial_leg", "field_sweep")
    nw, L = state.walkers[0].shape[:2]
    n_measure = engine.measure_chunks(nw, 1)
    fused, names = None, tuple(dict.fromkeys(args.observables))
    if measurement is not None and names:
        from trot.meas.mps import fused_measurement

        m_ctx, m_data = measurement
        fused = fused_measurement(m_ctx, names, m_data, overlaps=MEASURE_REWEIGHT)
        if fused is None:
            print(f"         stage measurement: no fused measurement of {names} here; not timed", flush=True)
    # Each propagation half-step converts at chi_w. The block's final conversion belongs to the separate
    # measurement bond or to the fused measurement stage when present.
    same_plan = measure_kernels is None or measure_kernels is kernels
    prop_conversions = 2 * S + int(same_plan and fused is None)
    wu, wd = run("one_body", one_body, (*state.walkers, data), 2 * S)
    qa, qb, dets = run("walker_qr", walker_qr, (wu, wd), 2 * S + 1)  # + the energy's
    if need("angles"):
        stage("angles", angles, (qa, qb), prop_conversions, part_of="conversion")
    alpha = beta = ga = gb = None
    if need("conversion", "energy_numerator", "energy_denominator", *sweep_stages):
        alpha, beta, (ga, gb) = run("conversion", conversion, (qa, qb), prop_conversions)
    if measure_kernels is not None and measure_kernels is not kernels and need("measure_conversion"):
        stage("measure_conversion", measure_conversion, (qa, qb), 1, part_of="measurement" if fused else None)
    if fused is not None and need("measurement"):  # as the block measures: energies and observables of every walker
        def measurement(a, b, d):  # named: its XLA module is jit_measurement (XLA_FLAGS --xla_dump_hlo_module_re)
            return fused.chunked(a, b, d, n_measure)

        stage("measurement", measurement, (qa, qb, m_data), 1)
        if args.measure_subsets:  # the energy alone (as the block measures it without observables), then with each one
            m_kernels = m_ctx.kernels
            energy = m_kernels.energies_overlaps if MEASURE_REWEIGHT else m_kernels.energies
            stage("energy", lambda a, b, d: engine.chunked(lambda x, y: energy(x, y, d), n_measure, a, b),
                  (qa, qb, m_data), 1, part_of="measurement")
            rows[-1]["alone"] = True
            for name in names:
                single = fused_measurement(m_ctx, (name,), m_data, overlaps=MEASURE_REWEIGHT)
                if single is None:
                    continue
                stage(f"energy+{name}", lambda a, b, d, single=single: single.chunked(a, b, d, n_measure),
                      (qa, qb, m_data), 1, part_of="measurement")
                rows[-1]["alone"] = True
    if need(*sweep_stages):
        wb = run("overlap_blocks", overlap_blocks, (alpha, beta), 2 * S)
        if need("right_envs", "trial_leg", "field_sweep"):
            right = run("right_envs", right_envs, (wb, data), 2 * S)
            if need("trial_leg") and isinstance(op, engine.ContractionPlan):
                padded, exact = trial_leg_work()
                print(f"         stage trial_leg: {nw * padded / 1e9:.1f} G complex FMA per sweep padded, "
                      f"{nw * exact / 1e9:.1f} G exact ({padded / max(exact, 1):.1f}x)", flush=True)
                stage("trial_leg", trial_leg, (right, data), 2 * S, part_of="right_envs")
            if need("field_sweep"):
                prefactor = dets * ga * gb
                now = prefactor * right[0][:, 0, 0, 0, 0]
                randoms = jax.random.uniform(jax.random.PRNGKey(args.seed), (nw, L))
                stage("field_sweep", field_sweep, (wu, wd, randoms, wb, prefactor, right, now, data), S)
    # the energy stages need only the converted walkers: free the rest
    wu = wd = qa = qb = wb = right = prefactor = now = randoms = None
    if ep is not None:
        if need("energy_numerator"):
            stage("energy_numerator", energy_numerator, (alpha, beta, data), 1)
        if need("energy_denominator"):
            stage("energy_denominator", energy_denominator, (alpha, beta, data), 1)

    if args.only_stages:
        print(f"         --only-stages {' '.join(args.only_stages)}: the block and step below sum only these")
    done = [r for r in rows if r["ms"] == r["ms"]]
    block = sum(r["ms"] * r["per_block"] for r in done if r["part_of"] is None)
    step = sum(r["ms"] * r["per_block"] for r in done if r["part_of"] is None and r["per_block"] >= S) / S
    print(f"         stages at {nw} walkers, one chunk ({S}-step block; 'of which' rows are inside the row they name):")
    print(f"           {'stage':<20} {'ms/call':>9} {'calls':>6} {'s/block':>8} {'share':>6} {'GFLOP/s':>8} "
          f"{'compile s':>9}")
    for r in rows:
        share = "" if r["part_of"] or r["ms"] != r["ms"] else f"{100 * r['ms'] * r['per_block'] / block:5.1f}%"
        name = (f"  alone {r['stage']}" if r.get("alone") else r["stage"] if not r["part_of"]
                else f"  of which {r['stage']}")
        gf = r["gflops_per_s"]
        print(f"           {name:<20} {r['ms']:9.2f} {r['per_block']:6d} {r['ms'] * r['per_block'] / 1e3:8.2f} "
              f"{share:>6} {gf if gf is not None else float('nan'):8.1f} {r['compile_seconds']:9.1f}")
    print(f"           projected block {block / 1e3:.2f} s; the stages' step {step:.1f} ms against the fused step "
          f"{step_ms:.1f} ms (x{step / step_ms:.2f})", flush=True)
    return rows


# ---------------------------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------------------------


def saved_trial(args, h1):
    """--trial-file: (nelec, cli.RunTrial) of a saved trial and its cached H|trial>, rotated as the command line says
    (the as-is rotation only, as run_mps_cpmc.py does with --cache-htrial). H|trial> is never made here."""
    import numpy as np

    from trot.gmps import trials
    from trot.gmps.prepare_htrial_saved import read_saved_trial

    path = Path(args.trial_file)
    with np.load(path, allow_pickle=False) as data:
        trial_file_format = {"h1", "u", "nelec", "A0"} <= set(data.files)
        file_nelec = tuple(int(x) for x in data["nelec"]) if trial_file_format else None
    if trial_file_format:  # trot.gmps.trial_files (real or complex, e.g. the block2 cylinder trials): as run_mps_cpmc
        cli.apply_trial_file(args)
        return file_nelec, cli._file_trial(args)
    h1_file, u, nelec, tensors, charges, energy, rdm1 = read_saved_trial(path)
    if h1_file.shape != h1.shape or not np.allclose(h1_file, h1) or u != args.U:
        raise SystemExit(f"{path} was made for another lattice or U (U = {u:g})")
    if args.trial_rotation and args.rotated_trial != "as_is":
        raise SystemExit("--trial-file with --trial-rotation needs --rotated-trial as_is")
    cache = trials.htrial_cache_file(path, args.htrial_cutoff)
    htrial = None
    if not (args.circuit_only or args.tolerance_scan) and args.energy != "two_point":  # host reports need none
        if not cache.exists():
            raise SystemExit(f"{cache} not found: make it on the CPU with prepare_htrial_saved.py "
                             f"--cutoff {args.htrial_cutoff:g}")
        (blocks, labels), hinfo = trials.load_or_make_htrial(path, h1, u, tensors, charges, energy,
                                                             relative_tolerance=args.htrial_cutoff)
        if args.trial_rotation:
            blocks, labels = trials.rotate_htrial_blocks(blocks, labels, args.trial_rotation)
        htrial = (blocks, labels, hinfo["trial_energy"])
    trial, info = trials.make_trial(tensors, charges, nelec, rotation=args.trial_rotation,
                                    rotated_trial=args.rotated_trial, natural_rdm1=args.natural_rdm1, rdm1=rdm1)
    print(f"trial loaded from {path}: nelec {nelec}, bonds max {max(len(q) for q in charges)}, E {energy:.10f}"
          + ("" if htrial is None else f"; H|trial> from {cache}")
          + (f", rotated by {args.trial_rotation:g} deg (as is)" if args.trial_rotation else ""), flush=True)
    dmrg = trials.DmrgTrialData(tensors, tuple(charges), energy, energy, path, "saved")
    return nelec, cli.RunTrial(dmrg, trial, info, htrial, cache, {})


def observable_specs(args, lattice, built):
    """(TwoPointSpec or None, EntanglementSpec or None) of --observables, as run_mps_cpmc.py builds them."""
    names = tuple(dict.fromkeys(args.observables))
    two_point = entanglement = None
    two_kinds = tuple(k for k in names if k in ("one_body", "spsm"))
    if two_kinds:
        from trot.meas.mps import TwoPointSpec

        two_point = TwoPointSpec(two_kinds, args.two_point_range)
    if "entanglement" in names:
        from trot.meas.mps import EntanglementSpec

        meta = (built.info or {}).get("trial_meta") or {}
        entanglement = EntanglementSpec(cli.entanglement_cuts(args, lattice, meta, lattice.n_sites))
    return two_point, entanglement


def make_params(args, chi, chi_w, n_walkers, sweeps):
    from trot.prop.types import QmcParamsMps

    if args.walker_start in ("neel", "uhf"):
        raise SystemExit(f"--walker-start {args.walker_start} is run_mps_cpmc.py's (a start_rdm1): the bench "
                         "takes natural or rhf")
    return QmcParamsMps(
        dt=args.dt, n_walkers=n_walkers, n_prop_steps=args.steps, n_eql_blocks=1, n_blocks=1,
        weight_floor=args.weight_floor, seed=args.seed, n_chunks=args.n_chunks, auto_n_chunks=False, trial_chi=chi,
        dmrg_sweeps=sweeps, dmrg_seed=args.dmrg_seed, orbital_plan=args.orbital_plan,
        walker_channel_chi=chi_w if chi_w > 0 else None, plan_reference=args.plan_reference,
        occupation_tolerance=getattr(args, "occupation_tolerance", 1.0e-10), hs_channel=args.hs_channel,
        walker_start=args.walker_start, energy_kernel=args.energy, walker_qr=args.walker_qr,
        sector_buckets=tuple(args.sector_buckets), measure_channel_chi=getattr(args, "measure_chi", None))


def first_walkers(state, n):
    """The state of the first n walkers (the e_estimate, RNG key and counters unchanged)."""
    return state._replace(walkers=tuple(w[:n] for w in state.walkers), weights=state.weights[:n],
                          overlaps=state.overlaps[:n])


def propagation_errors(ref, other, prev_ref_ov, prev_other_ov):
    """Compare live walkers after one common-noise half step. Each plan uses its own previous overlap."""
    import jax.numpy as jnp

    live = ref.weights > 0

    def relative_error(delta, scale):
        # A zero reference component has a well-defined error only when the candidate is also zero.
        ratio = delta / jnp.where(scale == 0, 1, scale)
        return jnp.where((scale == 0) & (delta != 0), jnp.inf, ratio)

    def max_live(error):
        return jnp.max(jnp.where(live, error, 0))

    weight_error = max_live(relative_error(jnp.abs(other.weights - ref.weights), jnp.abs(ref.weights)))
    ref_ratio = ref.overlaps / jnp.where(live, prev_ref_ov, 1)
    new_ratio = other.overlaps / jnp.where(live, prev_other_ov, 1)
    ratio_error = max_live(relative_error(jnp.abs(new_ratio - ref_ratio), jnp.abs(ref_ratio)))
    orbital_error = jnp.zeros(())
    for a, b in zip(ref.walkers, other.walkers):
        # Each field acts on a site row. A change on a weakly occupied site still counts.
        scale = jnp.max(jnp.abs(a), axis=2, initial=0)
        delta = jnp.max(jnp.abs(b - a), axis=2, initial=0)
        orbital_error = jnp.maximum(orbital_error, max_live(jnp.max(relative_error(delta, scale), axis=1)))
    return dict(live=jnp.sum(live), survival_mismatches=jnp.sum(live != (other.weights > 0)),
                invalid_reference=jnp.any(~jnp.isfinite(ref.weights) | (ref.weights < 0)
                                          | (live & ((ref.overlaps == 0) | ~jnp.isfinite(ref.overlaps)))),
                invalid_candidate=jnp.any(~jnp.isfinite(other.weights) | (other.weights < 0)),
                weight=weight_error, overlap_ratio=ratio_error, orbitals=orbital_error)


def check_occupation_tolerance(args, run, built, two_point, entanglement):
    """Screen the local energies, importance sampling and requested measurement on a paired trajectory."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from trot.gmps import driver, engine
    from trot.prop.mps_cpmc import _start_values, block

    params = run.params
    candidate = dataclasses.replace(params, occupation_tolerance=args.check_occupation_tolerance)
    ops = driver.make_mps_cpmc_ops(run.ham_data, run.trial, run.sys, candidate, htrial=built.htrial,
                                   two_point=two_point, entanglement=entanglement)
    ctx = ops.meas_ops.build_meas_ctx(run.ham_data, run.trial)
    n_chunks = engine.divisor_at_least(params.n_walkers, params.n_chunks)
    atol = 1e-8

    def compare_energies(state, steps):
        # Use the batched propagation overlap at chi_w and the raw local energy at measure_chi.
        # Keeping the same batch shape lets the propagated check reuse the two compiled evaluations.
        values = [jax.device_get(_start_values(c)(*state.walkers, c, n_chunks))
                  for c in (run.meas_ctx, ctx)]
        (ref_ov, ref_e), (new_ov, new_e) = values
        live = np.asarray(state.weights) > 0
        if not live.any() or not all(np.isfinite(v[live]).all() for v in (ref_e, ref_ov)):
            raise RuntimeError(f"No usable reference comparison after {steps} steps. Check the reference population.")
        if np.any(ref_ov[live] == 0):
            raise RuntimeError(f"Zero reference overlap on a live determinant after {steps} steps")
        with np.errstate(over="ignore", invalid="ignore"):
            error = np.abs(new_e[live] - ref_e[live])
            rel = np.abs((new_ov[live] - ref_ov[live]) / ref_ov[live])
        energy_pass = bool(np.all(error <= atol))
        passed = energy_pass and bool((np.isfinite(new_ov[live]) & (new_ov[live] != 0)).all())
        worst = int(np.flatnonzero(live)[np.argmax(error)]) if np.isfinite(error).all() else None
        record = dict(check="occupation_tolerance", trial_file=args.trial_file, trial_chi=params.trial_chi,
                      chi_w=params.walker_channel_chi, measure_chi=params.measure_channel_chi,
                      reference_tolerance=params.occupation_tolerance, candidate_tolerance=candidate.occupation_tolerance,
                      dt=params.dt, hs_channel=params.hs_channel, seed=params.seed, steps=steps,
                      walkers=params.n_walkers, live=int(live.sum()),
                      energy_atol=atol, max_abs_energy_error=float(error.max()) if worst is not None else None,
                      worst_walker=worst, energy_pass=energy_pass, passed=passed,
                      max_relative_overlap_error=float(rel.max()) if rel.size and np.isfinite(rel).all() else None,
                      zero_candidate_overlaps=int(np.count_nonzero(new_ov[live] == 0)))
        if worst is not None:
            record["reference_energy_re_im"] = [float(ref_e[worst].real), float(ref_e[worst].imag)]
            record["candidate_energy_re_im"] = [float(new_e[worst].real), float(new_e[worst].imag)]
        driver.save_result(args.out, record)
        print(f"same walkers after {steps} steps: {record}", flush=True)
        return passed, ref_ov, new_ov

    ok, ref_ov, new_ov = compare_energies(run.state, 0)
    if not ok:
        return False
    ref = run.state._replace(overlaps=jnp.asarray(ref_ov))
    other = run.state._replace(overlaps=jnp.asarray(new_ov))
    ref_step = jax.jit(engine.make_half_step(run.meas_ctx.kernels, params, n_chunks))
    new_step = jax.jit(engine.make_half_step(ctx.kernels, candidate, n_chunks))
    ref_data, new_data = run.meas_ctx.data(run.prop_ctx), ctx.data(run.prop_ctx)
    compare_step = jax.jit(propagation_errors)
    maxima = dict(weight=0.0, overlap_ratio=0.0, orbitals=0.0)
    for i in range(2 * args.steps):
        prev_ref, prev_other = ref.overlaps, other.overlaps
        ref = ref_step(ref, i, ref_data)
        other = new_step(other, i, new_data)
        errors = jax.device_get(compare_step(ref, other, prev_ref, prev_other))
        if not errors["live"] or errors["invalid_reference"]:
            raise RuntimeError(f"Reference population unusable at half step {i + 1}")
        for name in maxima:
            value = float(errors[name])
            maxima[name] = max(maxima[name], value) if np.isfinite(value) else float("inf")
        passed = bool(not errors["invalid_candidate"] and not errors["survival_mismatches"]
                      and max(maxima.values()) <= atol)
        if not passed or i + 1 == 2 * args.steps:
            record = dict(check="propagation", half_steps=i + 1, live=int(errors["live"]),
                          survival_mismatches=int(errors["survival_mismatches"]),
                          invalid_candidate=bool(errors["invalid_candidate"]), relative_tolerance=atol,
                          max_relative_error={k: v if np.isfinite(v) else None for k, v in maxima.items()}, passed=passed)
            driver.save_result(args.out, record)
            print(f"paired propagation: {record}", flush=True)
        if not passed:
            return False
    if not compare_energies(ref, args.steps)[0]:
        return False

    names = tuple(dict.fromkeys(args.observables))

    def measurement(state, context, p, run_ops):

        @jax.jit
        def measure(s, c, prop_ctx):
            _, obs = block.measure(s, sys=run.sys, params=p, ham_data=run.ham_data, trial_data=run.trial,
                                   trial_ops=run_ops.trial_ops, meas_ops=run_ops.meas_ops, prop_ops=run_ops.prop_ops,
                                   meas_ctx=c, prop_ctx=prop_ctx, observable_names=names)
            values = {"energy": obs.scalars["energy"], **obs.observables}
            if "energy_rw" in obs.scalars:
                valid = (obs.scalars["weight_rw"] != 0) & (obs.scalars["rw_invalid"] == 0)
                values["energy_rw"] = jnp.where(valid, obs.scalars["energy_rw"], jnp.nan)
            return values

        return jax.device_get(measure(state, context, run.prop_ctx))

    ref_values = measurement(ref, run.meas_ctx, params, run.ops)
    new_values = measurement(other, ctx, candidate, ops)
    if not all(np.isfinite(v).all() for v in ref_values.values()):
        raise RuntimeError("Reference block has an undefined energy or observable")
    errors = {k: float(np.max(np.abs(new_values[k] - v), initial=0)) for k, v in ref_values.items()}
    passed = all(np.isfinite(v) and v <= atol for v in errors.values())
    record = dict(check="block_measurement", steps=args.steps, absolute_tolerance=atol,
                  max_abs_error={k: v if np.isfinite(v) else None for k, v in errors.items()}, passed=passed)
    driver.save_result(args.out, record)
    print(f"paired block measurement: {record}", flush=True)
    return passed


def circuit_report(args, h1, lattice, nelec, system, ham, saved=None):
    """--circuit-only: the conversion circuits of each (trial chi, walker chi) for every bucket setting, with
    their padding statistics (engine.padding_stats); host work only (plans, circuit compilation). Also the two spin
    channels' block sizes: both channels share one batched circuit only when these are equal (engine._can_group),
    and the gates of the finest block sequence they could share (the boundaries both have) say what aligning them
    would cost."""
    import numpy as np

    from trot.gmps import engine
    from trot.trial.mps import make_walker_plan

    settings = [() if b in ("none", "") else tuple(int(x) for x in b.split(","))
                for b in (args.bucket_sets or ["none"])]
    keys = ("ops", "qr_calls", "eigh_calls", "eigh_le16", "max_eigh", "eigh_n_median", "eigh_n_p90", "eigh_waste",
            "qr_waste")
    for chi, chi_w in itertools.product(args.trial_chi, args.chi_w):
        trial = (saved or cli.build_trial(args, h1, lattice, nelec, chi)).trial
        params = make_params(args, chi, chi_w, 1, cli.dmrg_sweeps(args, lattice))
        plan = make_walker_plan(ham, trial, system, params)
        (plan_a, plan_b), (bond_a, bond_b) = plan.orbital_plans, plan.bond_plans
        gates = int(plan_a.block_sizes.sum() - len(plan_a.block_sizes))
        print(f"\n=== {lattice.name} U={cli.u_text(args.U)} trial chi={chi} walker chi={chi_w}: "
              f"gates {gates} ===", flush=True)
        blocks_a, blocks_b = (np.asarray(p.block_sizes, int) for p in (plan_a, plan_b))
        edges = lambda blocks: set(np.cumsum(blocks)[:-1].tolist())  # block boundaries between orbitals
        both = edges(blocks_a) & edges(blocks_b)
        print(f"  block sizes alpha {blocks_a.tolist()}\n  block sizes beta  {blocks_b.tolist()}")
        print(f"  gates alpha {int(blocks_a.sum() - len(blocks_a))}, beta {int(blocks_b.sum() - len(blocks_b))}; "
              f"same block sizes (one batched circuit): {np.array_equal(blocks_a, blocks_b)}; boundaries alpha "
              f"{len(edges(blocks_a))}, beta {len(edges(blocks_b))}, in both {len(both)}; gates of the finest "
              f"sequence both could share {int(blocks_a.sum()) - len(both) - 1}", flush=True)
        for buckets in settings:
            converter = engine.make_converter(plan_a, plan_b, bond_a, bond_b, spin_batch=True,
                                           buckets=buckets or None)
            label = ",".join(map(str, buckets)) or "none"
            for j, circuit in enumerate(converter.circuits):
                stats = engine.circuit_stats(circuit)
                print(f"  buckets {label:>12}  circuit {j}: " + ", ".join(f"{k} {stats[k]}" for k in keys), flush=True)


TOLERANCE_TAUS = (0.05, 0.2, 1.0)  # --tolerance-scan's probes exp(-tau h1) R: determinants a step away from R


def window_stats(block_sizes) -> dict:
    """The Givens windows of an orbital plan (the angles' eigh sizes, engine.device_channel_angles): blocks with B > 1,
    gates, the largest and mean B, sum B^3 (the angles' eigh work) and how many fit cuSOLVER's 16 / 32 Jacobi kernels."""
    import numpy as np

    sizes = np.asarray(block_sizes, int)
    eff = sizes[sizes > 1]
    return dict(windows=int(len(eff)), gates=int(np.sum(sizes - 1)), max_b=int(eff.max(initial=1)),
                mean_b=round(float(eff.mean()) if len(eff) else 1.0, 2), sum_b3=int(np.sum(eff ** 3)),
                b_le16=int(np.sum(eff <= 16)), b_17_32=int(np.sum((eff > 16) & (eff <= 32))), b_over32=int(np.sum(eff > 32)))


def tolerance_report(args, h1, lattice, nelec, system, ham, saved=None):
    """--tolerance-scan EPS ...: the walker plan and its conversion at each tolerance of the adaptive plan (QmcParams.
    occupation_tolerance; run_mps_cpmc.py --occupation-tolerance), host work only. Per tolerance and spin channel: the
    Givens windows (window_stats: the angles' cost), the conversion circuit (engine.circuit_stats: the factorisations'
    cost), the norm the reference determinant loses at the walker bond (and at --measure-chi), and the plan loss
    1 - |gauge|^2 (driver._plan_fidelity: the share of a determinant the untruncated circuit misses) of the reference
    itself, of the free-fermion determinant and of exp(-tau h1) R for TOLERANCE_TAUS (determinants a step away from the
    reference, as the walkers are). The default 1e-10 is the production plan; a larger tolerance trades plan loss for
    fewer and smaller windows. Each tolerance is one JSON line appended to --out."""
    import numpy as np
    import scipy.linalg

    from trot.gmps import engine
    from trot.gmps.driver import _plan_fidelity
    from trot.trial.mps import make_walker_plan, measurement_plan, rhf_orbitals

    if args.orbital_plan != "adaptive":
        raise SystemExit("--tolerance-scan: the tolerance shapes the adaptive plan only (--orbital-plan adaptive)")
    chi, chi_w = args.trial_chi[0], args.chi_w[0]
    built = saved or cli.build_trial(args, h1, lattice, nelec, chi)
    trial = built.trial
    h = np.asarray(ham.h1)
    hs = (h[0], h[1]) if h.ndim == 3 else (h, h)
    free = rhf_orbitals(ham, nelec)
    print(f"\n=== tolerance scan: {lattice.name} ({lattice.n_sites} sites) U={cli.u_text(args.U)} nelec {nelec} "
          f"trial chi={chi} walker chi={chi_w} measure chi={args.measure_chi}, "
          f"plan reference {args.plan_reference} ===", flush=True)
    base, records = None, []
    for eps in args.tolerance_scan:
        params = dataclasses.replace(make_params(args, chi, chi_w, 1, cli.dmrg_sweeps(args, lattice)),
                                     occupation_tolerance=float(eps))
        start = time.perf_counter()
        plan = make_walker_plan(ham, trial, system, params)
        plan_seconds = time.perf_counter() - start
        channels = []
        for s, (p, R) in enumerate(zip(plan.orbital_plans, plan.reference)):
            R = np.asarray(R)
            probes = {"reference": R, "free": np.asarray(free[s])}
            for tau in TOLERANCE_TAUS:
                probes[f"tau{tau:g}"] = np.linalg.qr(scipy.linalg.expm(-tau * hs[s]) @ R)[0]
            loss = {name: float(1.0 - _plan_fidelity(S.astype(np.result_type(S, R)), p)) for name, S in probes.items()}
            channels.append(dict(window_stats(p.block_sizes), plan_loss=loss))
        lost = [None if b is None else float(b.reference_discarded_weight) for b in plan.bond_plans]
        circuits = [engine.circuit_stats(c) for c in engine.converter_for(plan).circuits]
        record = dict(kind="tolerance_scan", lattice=lattice.name, n_sites=lattice.n_sites,
                      U=cli.u_record(args.U), nelec=list(nelec),
                      trial_file=args.trial_file, trial_chi=chi, chi_w=chi_w, plan_reference=args.plan_reference,
                      occupation_tolerance=float(eps), plan_seconds=round(plan_seconds, 1), channels=channels,
                      reference_lost=lost, circuits=circuits)
        if args.measure_chi:
            measure = measurement_plan(plan, args.measure_chi)
            record["measure_chi"] = args.measure_chi
            record["measure_reference_lost"] = [None if b is None else float(b.reference_discarded_weight)
                                                for b in measure.bond_plans]
            record["measure_circuits"] = [engine.circuit_stats(c) for c in engine.converter_for(measure).circuits]
        base = base or record
        work = lambda r, key: sum(c[key] for c in r["channels"])
        record["relative"] = dict(gates=round(work(record, "gates") / max(work(base, "gates"), 1), 3),
                                  sum_b3=round(work(record, "sum_b3") / max(work(base, "sum_b3"), 1), 3),
                                  ops=round(sum(c["ops"] for c in record["circuits"])
                                            / max(sum(c["ops"] for c in base["circuits"]), 1), 3),
                                  eigh_calls=round(sum(c["eigh_calls"] for c in record["circuits"])
                                                   / max(sum(c["eigh_calls"] for c in base["circuits"]), 1), 3))
        records.append(record)
        print(f"\noccupation tolerance {eps:g} (plan {plan_seconds:.1f} s): relative to {base['occupation_tolerance']:g}: "
              f"gates x{record['relative']['gates']}, angles' eigh work (sum B^3) x{record['relative']['sum_b3']}, "
              f"circuit ops x{record['relative']['ops']}, factorisation eighs x{record['relative']['eigh_calls']}",
              flush=True)
        for s, c in enumerate(channels):
            print(f"  spin {s}: windows {c['windows']}, gates {c['gates']}, B max {c['max_b']} mean {c['mean_b']}, "
                  f"sum B^3 {c['sum_b3']}, B <=16 / 17-32 / >32: {c['b_le16']} / {c['b_17_32']} / {c['b_over32']}; plan "
                  f"loss " + ", ".join(f"{k} {v:.2e}" for k, v in c["plan_loss"].items()), flush=True)
        for j, c in enumerate(circuits):
            print(f"  circuit {j} ({c['spins']} spins): ops {c['ops']} (moves {c['moves']}), gates {c['gates']}, qr "
                  f"{c['qr_calls']}, eigh {c['eigh_calls']} (max {c['max_eigh']}, median {c['eigh_n_median']}, p90 "
                  f"{c['eigh_n_p90']}), max bond {c['max_bond']}", flush=True)
        print(f"  reference norm lost at walker bond {chi_w}: "
              + ", ".join("exact" if x is None else f"{x:.4e}" for x in lost)
              + ("" if not args.measure_chi else f"; at the measurement's bond {args.measure_chi}: "
                 + ", ".join("exact" if x is None else f"{x:.4e}" for x in record["measure_reference_lost"])
                 + f", its circuits' ops {[c['ops'] for c in record['measure_circuits']]}"), flush=True)
    with open(args.out, "a") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(f"\nwrote {len(records)} tolerance rows to {args.out}", flush=True)


def plans_report(args, h1, lattice, nelec, system, ham, saved=None):
    """--plans-only: for each walker chi (and --measure-chi), the propagation and measurement plans' layouts on the
    host: block paddings, one walker's environments at every bond (the right environments a step keeps per walker),
    contraction work, which site kernel takes each site step (sector_kernel variant 2 / 1 / none: the XLA path), and
    the conversion ops' largest sectors (factor_kernel: teams up to 4 / 8, a warp up to 32, a thread block above).
    Host work only (no GPU): the numbers that size a new lattice's runs before any GPU job."""
    import numpy as np

    from trot.gmps import engine, factor_kernel, sector_kernel
    from trot.trial.mps import make_walker_plan, measurement_plan

    trial = (saved or cli.build_trial(args, h1, lattice, nelec, args.trial_chi[0])).trial
    range_ = max(int(args.two_point_range), 1)
    for chi_w in args.chi_w:
        params = make_params(args, args.trial_chi[0], chi_w, 1, cli.dmrg_sweeps(args, lattice))
        plan = make_walker_plan(ham, trial, system, params)
        plans = [("propagation", chi_w, plan)]
        if args.measure_chi:
            plans.append(("measurement", args.measure_chi, measurement_plan(plan, args.measure_chi)))
        print(f"\n=== {lattice.name} ({lattice.n_sites} sites) U={cli.u_text(args.U)} trial chi={args.trial_chi[0]} "
              f"walker chi={chi_w} measure chi={args.measure_chi} ===", flush=True)
        for name, bond, p in plans:
            layout = engine.layout_for(p, trial.charges)
            stats = layout.stats
            env_gb = 16 * stats["padded_entries"] / 1e9  # complex128, every bond, one walker
            takes = {2: 0, 1: 0, 0: 0}
            for site in range(len(layout.pads) - 1):
                for in_pads, out_pads in ((layout.pads[site], layout.pads[site + 1]),
                                          (layout.pads[site + 1], layout.pads[site])):
                    if sector_kernel.k_tile2(in_pads, out_pads, 16) is not None:
                        takes[2] += 1
                    elif sector_kernel.k_tile(in_pads, out_pads, 16) is not None:
                        takes[1] += 1
                    else:
                        takes[0] += 1
            dims = [factor_kernel.op_meta(op).max_dim for circuit in engine.converter_for(p).circuits
                    for op in circuit.ops if factor_kernel.op_meta(op) is not None]
            dims = np.asarray(dims or [0])
            print(f"  {name} (bond {bond}): max pads {stats['max_pads']}, transitions {stats['transitions']}, "
                  f"padded/exact entries {stats['padded_entries'] / max(stats['exact_entries'], 1):.1f}, "
                  f"contraction {stats['contraction_fma'] / 1e9:.2f} G complex FMA per walker sweep (padded)", flush=True)
            lost = [None if b is None else float(b.reference_discarded_weight) for b in getattr(p, "bond_plans", ())]
            print(f"    the plan's reference determinant (the walkers' natural start) at bond {bond}: norm lost per spin "
                  f"channel {', '.join('exact' if x is None else f'{x:.4e}' for x in lost)} (1 - <MPS|MPS>)",
                  flush=True)
            bond_gb = 16 * max(len(shared) * int(np.prod(pads)) for shared, pads in zip(layout.shared, layout.pads)) / 1e9
            print(f"    one walker's environments at every bond (the right environments kept per walker): {env_gb:.3f} "
                  f"GB (400 walkers: {400 * env_gb:.0f} GB); the largest bond's {bond_gb:.4f} GB, a two-point stack of "
                  f"{range_} members there {range_ * bond_gb:.3f} GB", flush=True)
            print(f"    site steps (both directions) taken by the site kernel: variant 2 {takes[2]}, variant 1 only "
                  f"{takes[1]}, neither (XLA path) {takes[0]}", flush=True)
            print(f"    conversion: {len(dims)} factorisations, largest sector per op: <=4 {int(np.sum(dims <= 4))}, "
                  f"5-8 {int(np.sum((dims > 4) & (dims <= 8)))}, 9-32 {int(np.sum((dims > 8) & (dims <= 32)))}, "
                  f">32 {int(np.sum(dims > 32))} (max {int(dims.max())})", flush=True)
            for direction, legs in exact_leg_work(layout).items():
                total = legs.sum()
                print(f"    exact site-step work, {direction} sweep: {total / 1e9:.2f} G complex FMA per walker "
                      f"(alpha {100 * legs[0] / total:.0f}%, beta {100 * legs[1] / total:.0f}%, trial "
                      f"{100 * legs[2] / total:.0f}%; the plan's leg orders, each transition's own blocks)", flush=True)


def exact_leg_work(layout) -> dict:
    """Per walker sweep, the complex FMAs of the site steps' three legs (alpha, beta, trial) on each transition's own
    blocks (SitePlan.walker_shapes, fixed_shapes), in the plan's leg orders (right_order backward, left_order
    forward): {"right": (alpha, beta, trial), "left": ...}. The site kernel does about this work (it skips the
    padding), so the trial share is what a tensor-core trial leg alone could speed up."""
    import numpy as np

    out = {}
    for direction in ("right", "left"):
        legs = np.zeros(3)
        for sp in layout.sites:
            if sp is None:
                continue
            order = sp.right_order if direction == "right" else sp.left_order
            for (a, A, b, B), (k, K) in zip(np.asarray(sp.walker_shapes).tolist(), sp.fixed_shapes):
                lower, upper = (a, b, int(k)), (A, B, int(K))
                cur, new = (list(upper), lower) if direction == "right" else (list(lower), upper)
                for leg in order:  # replacing one leg costs its old x new size times the other two legs
                    others = cur[(leg + 1) % 3] * cur[(leg + 2) % 3]
                    legs[leg] += cur[leg] * new[leg] * others
                    cur[leg] = new[leg]
        out[direction] = legs
    return out


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------


def main(argv=None):
    args = parse_args(argv)
    from trot import config

    config.configure_once()

    import jax
    import jax.numpy as jnp
    from jax import lax

    from trot.core.system import System
    from trot.driver import make_run_blocks
    from trot.gmps import driver, engine, trials
    from trot.ham.hubbard import HamHubbard

    if args.compile_cache:
        jax.config.update("jax_compilation_cache_dir", args.compile_cache)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    h1 = cli.make_h1(args)
    lattice = trials.describe_h1(h1)
    nelec, sweeps = cli.electrons(args, lattice), cli.dmrg_sweeps(args, lattice)
    saved = None
    if args.trial_file:
        nelec, saved = saved_trial(args, h1)
        chi_file = max(len(q) for q in saved.dmrg.charges)
        if args.trial_chi[0] == 0:  # --trial-chi 0: the file's bond
            args.trial_chi = [chi_file]
        if args.trial_chi[0] != chi_file:
            raise SystemExit(f"--trial-chi {args.trial_chi[0]}, but {args.trial_file} has bond {chi_file}")
    system = System(norb=lattice.n_sites, nelec=nelec, walker_kind="unrestricted")
    ham = HamHubbard(h1=jnp.asarray(h1), u=jnp.asarray(args.U))
    device, backend = jax.devices()[0], jax.default_backend()
    peak, dtype = fp64_peak(device.device_kind), jnp.asarray(1.0).dtype
    print(f"jax {jax.__version__}, backend {backend}, device {device.device_kind}, default float {dtype}, "
          f"FP64 peak {peak} TFLOP/s; {lattice.name} ({lattice.kind}, {lattice.n_sites} sites), nelec {nelec}, "
          f"U={cli.u_text(args.U)}")
    if args.tolerance_scan:
        tolerance_report(args, h1, lattice, nelec, system, ham, saved)
        return
    if args.plans_only:
        plans_report(args, h1, lattice, nelec, system, ham, saved)
        return
    if args.circuit_only:
        circuit_report(args, h1, lattice, nelec, system, ham, saved)
        return
    failures = []
    if dtype != jnp.float64:
        if args.check_occupation_tolerance is not None:
            raise SystemExit("The tolerance check requires float64")
        failures.append(f"default float is {dtype}, not float64")
    if backend != "gpu":
        print(f"note: backend {backend}; the GFLOP/s and scaling checks are meant for a GPU")
    walkers = sorted(set(args.walkers))

    for chi, chi_w in itertools.product(args.trial_chi, args.chi_w):
        print(f"\n=== {lattice.name} U={cli.u_text(args.U)} trial chi={chi} walker chi={chi_w} ===", flush=True)
        built = saved if saved is not None else cli.build_trial(args, h1, lattice, nelec, chi)
        params = make_params(args, chi, chi_w, walkers[-1], sweeps)
        two_point, entanglement = observable_specs(args, lattice, built)
        start = time.perf_counter()
        run = driver.prepare_mps_cpmc(sys=system, params=params, ham_data=ham, trial=built.trial, htrial=built.htrial,
                                      two_point=two_point, entanglement=entanglement,
                                      e_estimate_start=args.e_estimate_start)
        if args.check_occupation_tolerance is not None:
            if not check_occupation_tolerance(args, run, built, two_point, entanglement):
                print(f"The candidate did not pass the common-walker check. Results in {args.out}", flush=True)
                raise SystemExit(3)  # numerical rejection, distinguishable from a launch or compilation failure
            return
        prepare_seconds = time.perf_counter() - start
        kernels = run.meas_ctx.kernels
        info = {k: run.info.get(k) for k in ("walker_qr", "spin_batched", "circuits", "overlap_plan",
                                             "energy_plan", "trial_bonds_max", "htrial_bonds_max", "gates")}
        rates = {}
        print(f"prepared in {prepare_seconds:.1f} s (walker start at {walkers[-1]} walkers included)")
        print(f"{'walkers':>8} {'chunks':>6} {'compile s':>9} {'ms/step':>9} {'walker-steps/s':>15} {'GFLOP/s':>9} "
              f"{'%peak':>6} {'temp GB':>8} {'energy ms':>9} {'block s':>8} {'blk ms/step':>11}")
        for nw in walkers:
            p = dataclasses.replace(params, n_walkers=nw)
            n_chunks = engine.divisor_at_least(nw, p.n_chunks)
            state = jax.device_put(first_walkers(run.state, nw))
            data = run.meas_ctx.data(run.prop_ctx)
            record = dict(lattice=lattice.name, kind=lattice.kind, n_sites=lattice.n_sites, U=cli.u_record(args.U),
                          trial_chi=chi, hs_channel=p.hs_channel,
                          dmrg_init=built.dmrg.init, chi_w=chi_w, n_walkers=nw, steps=args.steps, n_chunks=n_chunks,
                          measure_chi=args.measure_chi, observables=list(dict.fromkeys(args.observables)),
                          two_point_range=args.two_point_range, occupation_tolerance=p.occupation_tolerance,
                          trial_rotation=args.trial_rotation, rotated_trial=args.rotated_trial,
                          natural_rdm1=args.natural_rdm1, sector_buckets=list(args.sector_buckets),
                          cache_htrial=args.cache_htrial, trial_file=args.trial_file,
                          htrial_cutoff=args.htrial_cutoff if args.trial_file else None,
                          device=device.device_kind, jax=jax.__version__,
                          prepare_seconds=prepare_seconds, **info)
            try:
                if args.no_step:  # --no-step: the step's row is NaN
                    nan = float("nan")
                    record.update(compile_seconds=nan, seconds=nan, ms_per_step=nan, walker_steps_per_s=nan,
                                  xla_flops=None, gflops_per_s=None)
                else:
                    half_step = engine.make_half_step(kernels, p, n_chunks)

                    def propagate(state, data, n_half=2 * args.steps, half_step=half_step):
                        return lax.scan(lambda s, i: (half_step(s, i, data), None), state, jnp.arange(n_half))[0]

                    compiled, record["compile_seconds"] = compile_timed(propagate, (state, data))
                    seconds = timed(compiled, (state, data), args.repeats)
                    if args.profile and nw == walkers[-1]:
                        path = os.path.join(args.profile, f"{lattice.name}_T{chi}_w{chi_w}_n{nw}")
                        record.update(profile=path, trace=profile_call(compiled, (state, data), path))
                    flops = flops_of(compiled)
                    record.update(seconds=seconds, ms_per_step=1e3 * seconds / args.steps,
                                  walker_steps_per_s=nw * args.steps / seconds, xla_flops=flops,
                                  gflops_per_s=None if flops is None else flops / seconds / 1e9,
                                  **compiled_memory(compiled), **hlo_census(compiled))
                if not args.no_energy:
                    measure_ctx = run.meas_ctx.measurement
                    energy_data = data if measure_ctx is run.meas_ctx else measure_ctx.data()

                    def measure(ca, cb, data, n_chunks=engine.measure_chunks(nw, n_chunks)):  # as the block does
                        return engine.chunked(lambda a, b: measure_ctx.kernels.energies(a, b, data), n_chunks, ca, cb)

                    energy_args = (*state.walkers, energy_data)
                    measured, record["energy_compile_seconds"] = compile_timed(measure, energy_args)
                    record["energy_ms"] = 1e3 * timed(measured, energy_args, args.repeats)
                if not args.no_block:
                    run_blocks = make_run_blocks(block_fn=driver.make_mps_block(), sys=system, params=p,
                                                 trial_ops=run.ops.trial_ops, meas_ops=run.ops.meas_ops,
                                                 prop_ops=run.ops.prop_ops, observable_names=tuple(record["observables"]))

                    def one_block(state, ham_data, trial_data, meas_ctx, prop_ctx, run_blocks=run_blocks):
                        return run_blocks(state, ham_data=ham_data, trial_data=trial_data, meas_ctx=meas_ctx,
                                          prop_ctx=prop_ctx, n_blocks=1)

                    block_args = (state, *jax.device_put((run.ham_data, run.trial, run.meas_ctx, run.prop_ctx)))
                    blocked, record["block_compile_seconds"] = compile_timed(one_block, block_args)
                    block_seconds = timed(blocked, block_args, args.repeats)
                    record.update(block_seconds=block_seconds, block_ms_per_step=1e3 * block_seconds / args.steps,
                                  block_memory=compiled_memory(blocked))
            except Exception as error:
                if not is_oom(error):
                    raise
                record["oom"] = True
                print(f"{nw:>8} {n_chunks:>6}  out of device memory; larger walker counts skipped")
                with open(args.out, "a") as stream:
                    stream.write(json.dumps(record, default=str) + "\n")
                break

            if not args.no_step:  # the scaling check needs the step
                rates[nw] = record["walker_steps_per_s"]
            gf = record["gflops_per_s"]
            pct = None if (gf is None or peak is None) else 100 * gf / (1e3 * peak)
            nan = float("nan")
            print(f"{nw:>8} {n_chunks:>6} {record['compile_seconds']:9.1f} {record['ms_per_step']:9.2f} "
                  f"{record['walker_steps_per_s']:15.1f} {gf or nan:9.1f} {pct or nan:6.2f} "
                  f"{record.get('temp_bytes', 0) / 1e9:8.2f} {record.get('energy_ms', nan):9.2f} "
                  f"{record.get('block_seconds', nan):8.3f} {record.get('block_ms_per_step', nan):11.2f}", flush=True)
            if nw == walkers[0] and not args.no_step:
                print(f"         custom calls in the step: {record.get('custom_calls')}; while loops "
                      f"{record.get('while_loops')}, conditionals {record.get('conditionals')}")
            if args.stages:
                stages_dir = (os.path.join(args.profile, f"{lattice.name}_T{chi}_w{chi_w}_n{nw}_stages")
                              if args.profile and nw == walkers[-1] else "")
                # the measurement's data as the block takes it (prop/mps_cpmc.py): its own plan's, or the step's
                measure_data = data if run.meas_ctx.measurement is run.meas_ctx else run.meas_ctx.measurement.data()
                try:
                    record["stages"] = stage_report(kernels, run.ops.plan, state, data, args, p.weight_floor,
                                                    record["ms_per_step"], stages_dir,
                                                    measure_kernels=run.meas_ctx.measurement.kernels,
                                                    measurement=(run.meas_ctx.measurement, measure_data))
                except Exception as error:
                    if not is_oom(error):
                        raise
                    print(f"         stages at {nw} walkers: out of device memory")
            with open(args.out, "a") as stream:
                stream.write(json.dumps(record, default=str) + "\n")

        if len(rates) > 1:
            lo, hi = min(rates), max(rates)
            scaling = rates[hi] / rates[lo]
            ok = scaling >= min(args.min_scaling, hi / lo)
            print(f"throughput scaling {lo} -> {hi} walkers: {scaling:.1f}x "
                  f"({'OK' if ok else 'POOR: the step is not batching walkers efficiently'})")
            if not ok:
                failures.append(f"T={chi} w={chi_w}: throughput only {scaling:.1f}x from {lo} to {hi} walkers")

    print("\nsummary:", "all checks passed" if not failures else "; ".join(failures))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
