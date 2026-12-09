"""Python TARGET for run_mps_sweep.sh/run_mps_gpu.sh; see submit_csl_checks.sh.

Modes: all (pytest then the six-check benchmark), tests, benchmark, sample, audit.
Arguments after the mode go to the selected tool; in all mode they configure
the benchmark. Tests run in a separate process so JAX state cannot leak into
the subsequent experiment. This entry point never submits jobs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("all", "tests", "benchmark", "sample", "audit"))
    args, remaining = parser.parse_known_args(argv)
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    if args.mode in ("all", "tests"):
        command = [sys.executable, "-m", "pytest", "-q", "-rfEs", "--durations=10",
                   str(root / "tests" / "test_hofstadter_csl_checks.py")]
        if args.mode == "tests":
            command.extend(remaining)
        result = subprocess.run(command, cwd=root, check=False)
        if result.returncode or args.mode == "tests":
            return result.returncode
    if args.mode in ("all", "benchmark"):
        from trot.gmps.hofstadter.csl_benchmark import main as run
    elif args.mode == "sample":
        from trot.gmps.hofstadter.csl_sample import main as run
    else:
        from trot.gmps.hofstadter.csl_audit import main as run
    return run(remaining)


if __name__ == "__main__":
    raise SystemExit(main())
