"""Profile one block of a run_mps_cpmc.py run, without changing run_mps_cpmc.py (trot.gmps.block_profile).

The profile options come first, then `--` and run_mps_cpmc.py's own arguments, unchanged. run_mps_cpmc.main runs as
it is; only its call to trot.gmps.driver.run_prepared is wrapped: a BlockProfiler is the run's chunk hook, block
--profile-block (counted over equilibration and sampling; block 1 compiles and warms up) is traced with jax.profiler
in windows of --profile-window seconds every --profile-every seconds into <out>/profile, the compiled block's HLO is
written next to them, and at the end block_profile.analyze writes <out>/profile/report.txt and summary.json: where the
block's time goes per loop (half steps, the measurement chunks), per source function and per kernel class.

Needs TROT_BLOCKS_PER_CALL=1 (one block per compiled call, the hook between them):

    TROT_BLOCKS_PER_CALL=1 python profile_run_mps_cpmc.py --profile-block 2 -- --trial-file ... --eql 1 --blocks 1 ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile-block", type=int, default=2,
                        help="the block to trace, counted over equilibration and sampling (default 2: block 1 compiles)")
    parser.add_argument("--profile-every", type=float, default=150.0, help="seconds between the trace windows' starts")
    parser.add_argument("--profile-at", type=float, nargs="+", default=None,
                        help="instead of --profile-every: the windows' starts in seconds into the block")
    parser.add_argument("--profile-window", type=float, default=12.0, help="seconds of every trace window")
    if "--" not in argv:
        parser.error("give the run_mps_cpmc.py arguments after --")
    split = argv.index("--")
    return parser.parse_args(argv[:split]), argv[split + 1:]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args, run_argv = parse_args(argv)
    from trot import config

    config.configure_once()
    from trot.gmps import block_profile, driver, run_mps_cpmc

    run_args = run_mps_cpmc.parse_args(run_argv)
    block_profile.check(args.profile_block, run_args.eql + run_args.blocks)
    path = Path(run_args.out).resolve() / "profile"
    original = driver.run_prepared

    def profiled(run, **kwargs):
        if kwargs.get("chunk_hook") is not None:
            raise SystemExit("the run already has a chunk hook: it cannot also be profiled")
        profiler = block_profile.BlockProfiler(run, path, block=args.profile_block, every=args.profile_every,
                                               window=args.profile_window, at=args.profile_at)
        with profiler.capture():
            result = original(run, chunk_hook=profiler, **kwargs)
        profiler.report()
        return result

    driver.run_prepared = profiled
    try:
        return run_mps_cpmc.main(run_argv)
    finally:
        driver.run_prepared = original


if __name__ == "__main__":
    main()
