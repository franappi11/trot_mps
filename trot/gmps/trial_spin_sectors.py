"""Spin content of a trial's bonds, read from its (N_up, N_dn) bond labels alone (trial_files' q<i>; the tensors are not
read, so a 30 GB trial takes seconds).

Per bond: the states, their S_z spread (2 S_z = N_up - N_dn) and, for a spin singlet (an SU(2) trial converted to SZ by
dmrg_trial_su2_block2.py, meta spin_square ~0), the multiplets of every spin S: within each N the states at S_z = S
minus those at S_z = S + 1 (a multiplet of spin S holds one state at every S_z = -S .. S). The SZ states per multiplet,
sum (2S + 1) n_S / sum n_S, is what turns an SU(2) bond of D multiplets into the SZ bond MPS-CPMC pays for (2.3-2.7 on
the YC3/YC5 Hofstadter cylinders, 8.3 for job 7502828's 8x8 trial at 400 multiplets, ~32 for the 10x10 probe trial of
job 7504337). A spin-contaminated SZ trial (the UHF-seeded DMRG ones) has no multiplets: its S_z spread alone is printed,
the yardstick for the singlets' (a bond whose states reach |S_z| = 7 holds multiplets up to S >= 7).

Counts, not weights: the labels say which (N, S) sectors a bond keeps and how many states each, not their Schmidt
weights. A bond whose multiplets sit at large S (half the lattice with spin S, the other half the same S coupled to the
singlet) in a state whose energy is far above the SZ trials' points at a DMRG caught with spin domains.

    python trial_spin_sectors.py <trial>.npz [<trial>.npz ...] [--bonds 32 50] [--every 8]

Through Slurm (NumPy only, one CPU; the log lists every file, each block on its own):
    sbatch -p genx -c 1 --mem=8G --time=00:20:00 -J spin_sectors -o slurm/%x-%j.out \\
        --export=ALL,TARGET=trial_spin_sectors.py run_mps_sweep.sh <trial>.npz ...
"""

import argparse
import json
from pathlib import Path

import numpy as np


def bond_counts(q):
    """{(N, 2 S_z): states} of one bond's (D, 2) labels (N_up, N_dn)."""
    q = np.asarray(q, int).reshape(-1, 2)
    keys, counts = np.unique(np.stack([q[:, 0] + q[:, 1], q[:, 0] - q[:, 1]], axis=1), axis=0, return_counts=True)
    return {(int(n), int(t)): int(c) for (n, t), c in zip(keys, counts)}


def multiplets(counts):
    """{2S: multiplets} of a singlet's bond, or None where the counts are not those of complete multiplets (S_z and
    -S_z differ, or fewer states at S_z = S than at S + 1: not an SU(2) state)."""
    out = {}
    for (n, t), k in counts.items():
        if counts.get((n, -t), 0) != k:
            return None
        if t >= 0:
            m = k - counts.get((n, t + 2), 0)
            if m < 0:
                return None
            if m:
                out[t] = out.get(t, 0) + m
    return dict(sorted(out.items()))


def sz_histogram(counts):
    """{2 S_z >= 0: states} summed over N (S_z and -S_z together for 2 S_z > 0)."""
    out = {}
    for (_, t), k in counts.items():
        out[abs(t)] = out.get(abs(t), 0) + k
    return dict(sorted(out.items()))


def text(histogram, total=None):
    """'2S:count' pairs; with total, each count's percentage of it."""
    if total:
        return " ".join(f"{t}:{c}({100 * c / total:.0f}%)" for t, c in histogram.items())
    return " ".join(f"{t}:{c}" for t, c in histogram.items())


def read(path):
    """The bond labels, the saved energy and meta of a trial file, without its tensors."""
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        n = len([k for k in files if k.startswith("q") and k[1:].isdigit()]) - 1
        labels = [np.asarray(z[f"q{i}"]) for i in range(n + 1)]
        energy = float(z["energy"]) if "energy" in files else None
        meta = json.loads(str(z["meta"])) if "meta" in files else {}
    return labels, energy, meta


def report(path, bonds, every):
    labels, energy, meta = read(path)
    n = len(labels) - 1
    sizes = [len(q) for q in labels]
    largest = int(np.argmax(sizes))
    singlet = abs(float(meta.get("spin_square", np.inf))) < 1e-6
    print(f"=== {path}")
    keys = ("code", "bond_dims", "multiplets", "dmrg_bond", "sz_states", "sz_target", "converged", "su2_state_energy",
            "state_energy", "su2_fidelity", "fidelity", "uhf_energy", "spin_square")
    print(f"{n} sites, bond max {sizes[largest]} (bond {largest}), saved energy "
          f"{'-' if energy is None else f'{energy:.6f}'}; " + ", ".join(f"{k} {meta[k]}" for k in keys if k in meta))
    if not singlet:
        print("not a singlet (meta spin_square missing or > 1e-6): S_z spread only")
    print(f"{'bond':>5} {'states':>6} {'N':>3} {'max2Sz':>6} {'<|Sz|>':>6}"
          + (f" {'mult':>5} {'SZ/mult':>7} {'<S>':>5} {'max2S':>5} {'S>=3':>5}" if singlet else ""))
    shown = sorted(set(range(0, n + 1, every)) | {n // 2, largest} | set(bonds))
    histograms = {}
    for i in shown:
        if not 0 <= i <= n:
            continue
        counts = bond_counts(labels[i])
        sz = sz_histogram(counts)
        states = sizes[i]
        line = (f"{i:>5} {states:>6} {len({k[0] for k in counts}):>3} {max(sz):>6} "
                f"{sum(t * c for t, c in sz.items()) / 2 / states:>6.2f}")
        mult = multiplets(counts) if singlet else None
        if singlet and mult is None:
            line += "  (labels are not complete multiplets)"
        elif mult:
            total = sum(mult.values())
            mean_s = sum(t * m for t, m in mult.items()) / 2 / total
            high = sum((t + 1) * m for t, m in mult.items() if t >= 6) / states
            line += f" {total:>5} {states / total:>7.2f} {mean_s:>5.2f} {max(mult):>5} {100 * high:>4.0f}%"
        print(line)
        if i in (n // 2, largest) or i in bonds:
            histograms[i] = (sz, mult, states)
    for i, (sz, mult, states) in histograms.items():
        print(f"bond {i}: states per 2|S_z|  {text(sz, states)}")
        if mult:
            print(f"bond {i}: multiplets per 2S  {text(mult)}")
            print(f"bond {i}: SZ states per 2S  {text({t: (t + 1) * m for t, m in mult.items()}, states)}")
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trials", type=Path, nargs="+", help="trial files (trial_files.save_trial_file's format)")
    parser.add_argument("--bonds", type=int, nargs="*", default=[],
                        help="bonds whose histograms are printed too (always: the middle one and the largest)")
    parser.add_argument("--every", type=int, default=4, help="a summary line every this many bonds (default 4)")
    args = parser.parse_args(argv)
    print("columns: N = particle numbers on the bond; <|Sz|> per state; for singlets mult = multiplets, SZ/mult = "
          "states per multiplet, <S> per multiplet, S>=3 = share of the bond's states in multiplets of S >= 3\n")
    for path in args.trials:
        if not path.exists():
            print(f"=== {path}: not found (not written yet?)\n")
            continue
        report(path, args.bonds, max(1, args.every))


if __name__ == "__main__":
    main()
