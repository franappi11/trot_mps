"""How much of the Fermi-sea entanglement a change of single-particle basis would remove, for the trial determinants
and for the walkers of an MPS-CPMC run (notes/error_budget_8x8.md, "the Fermi level").

On the doped 8x8 the free-electron determinant, the best constrained-path trial known there (+0.07 from E_0), is not an
MPS at any affordable bond: the best bond-2048 MPS loses 38 % of it at the middle cut (sd_free, 7531778). MPS-CPMC also
converts every walker to an MPS of bond 16 per spin channel for the overlaps that steer the walk, and 64 for the
measurement (which is still ~0.13 off at 64, r8_m*). Both limits are set by the entanglement of determinants across
the cuts of the MPS order, and that depends on the single-particle basis: in the eigenbasis of the hopping the
free-electron determinant is a product state. This script measures, exactly and in seconds, what each basis does to
the determinants that matter, before any engine work.

A determinant's Schmidt spectrum at every cut follows from the occupations of its correlation matrix restricted to the
left block (prepare_uhf_sd_trial_6x6.channel_entanglement); in a basis U (sites x modes, orthogonal) the same state has
orbitals U^T C. Per spin channel, so the numbers are those of the walker conversion (bond per channel).

Bases (orderings of the L*L modes):
  site     the MPS-CPMC order, site y * L + x: the reference. The Hubbard MPO has bond 6 (34 with the 2D hopping).
  rows     the sine modes of each open row (k_x = 1 .. L), row after row: the cuts between rows are the site basis'
           ones; U couples the L modes of a row (a local block of the MPO).
  kx       the same modes, k_x first (all rows of k_x = 1, then k_x = 2, ...): the free-electron determinant is a
           product over k_x of open L-site chains along y, so between k_x blocks it has no entanglement; U couples
           modes of one row, now L apart (a long-range MPO).
  band     the eigenvectors of the hopping by energy: the free-electron determinant is a product state; U is all-to-all.
  natural  the eigenvectors of a trial's spin-summed one-body density matrix by occupation, largest first (--natural,
           a trial file with rdm1, e.g. the chi 2048 DMRG trial); U is all-to-all.

Printed per state and basis: the largest number of active modes over the cuts and, at each channel bond of --bonds,
the discarded weight at the worst cut and summed over the cuts (about 1 - the fidelity of the sequential truncation,
while small). For the walkers (--walkers, the up / dn of a walkers_block file): median and 90th percentile over the
first --n-walkers.

    sbatch -p genx -c 4 --mem=32G -t 00:30:00 -J basis_ent -o "slurm/%x-%j.out" \\
        --export=ALL,TARGET=basis_entanglement_8x8.py run_mps_sweep.sh \\
        --walkers .../dmrg_chi2048_block2_w16_mpo_dense_m64_rank_exact_szsz_cublas/walkers_block0100.npz \\
        --natural .../uhf_dmrg_8x8_U8/state_00/dmrg_chi2048_block2.npz
"""

import argparse
from pathlib import Path

import numpy as np

from trot.gmps.det_cpmc_8x8 import ORBITALS, free_electron_orbitals, load_orbitals, square_h1
from trot.gmps.prepare_uhf_sd_trial_6x6 import channel_entanglement

BASES = ("site", "rows", "kx", "band", "natural")


def sine_modes(side):
    """(side, side) orthogonal: column k is the open chain's mode sin(pi (k + 1) (x + 1) / (side + 1)), normalized."""
    x = np.arange(1, side + 1)
    return np.sqrt(2.0 / (side + 1)) * np.sin(np.pi * np.outer(x, x) / (side + 1))


def basis(name, side, natural=None):
    """(L*L, L*L) orthogonal matrix, rows = sites y * side + x, columns = modes in the MPS order of the basis."""
    n = side * side
    if name == "site":
        return np.eye(n)
    if name in ("rows", "kx"):
        S = sine_modes(side)
        U = np.zeros((n, n))
        for y in range(side):
            for k in range(side):
                mode = y * side + k if name == "rows" else k * side + y
                U[y * side:(y + 1) * side, mode] = S[:, k]
        return U
    if name == "band":
        return np.linalg.eigh(square_h1(side))[1]
    if name == "natural":
        if natural is None:
            raise SystemExit("basis natural needs --natural")
        occupations, vectors = np.linalg.eigh(natural)
        return vectors[:, np.argsort(occupations)[::-1]]
    raise SystemExit(f"unknown basis {name}")


def channel_numbers(C, U, bonds):
    """(active modes max, discarded at each bond: worst cut, discarded at each bond: summed over cuts) of one channel
    with site orbitals C in the basis U."""
    spectra = channel_entanglement(U.T @ C, max(bonds))
    active = max(n for _, n in spectra)
    lost = np.array([[max(0.0, 1.0 - float(p[:b].sum())) for b in bonds] for p, _ in spectra])  # (cuts, bonds)
    return active, lost.max(axis=0), lost.sum(axis=0)


def state_numbers(Ca, Cb, U, bonds):
    """Both channels: active modes max, worst-cut and summed discarded weights (the larger of the two channels)."""
    a = channel_numbers(Ca, U, bonds)
    b = channel_numbers(Cb, U, bonds)
    return max(a[0], b[0]), np.maximum(a[1], b[1]), np.maximum(a[2], b[2])


def fmt(values):
    return " ".join(f"{v:9.2e}" for v in values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--side", type=int, default=8)
    parser.add_argument("--nelec", type=int, nargs=2, default=None, help="n_up n_dn (default 28 28 on the 8x8)")
    parser.add_argument("--dets", nargs="*", default=["free", "uhf", "safire"],
                        help="trial determinants: free, uhf, safire (det_cpmc_8x8.ORBITALS) or npz files with Ca, Cb")
    parser.add_argument("--walkers", type=Path, default=None, help="walkers_block file (up, dn)")
    parser.add_argument("--n-walkers", type=int, default=100)
    parser.add_argument("--natural", type=Path, default=None, help="trial file whose rdm1 gives the natural basis")
    parser.add_argument("--bases", nargs="+", default=None, help=f"default {' '.join(BASES)} (natural with --natural)")
    parser.add_argument("--bonds", type=int, nargs="+", default=[16, 64, 256, 1024], help="channel bonds")
    parser.add_argument("--out", type=Path, default=None, help="npz with every number")
    args = parser.parse_args(argv)

    side = args.side
    h1 = square_h1(side)
    nelec = tuple(args.nelec) if args.nelec else {8: (28, 28), 6: (16, 16), 4: (7, 7)}[side]
    natural = None
    if args.natural is not None:
        with np.load(args.natural) as z:
            if "rdm1" not in z.files:
                raise SystemExit(f"{args.natural}: no rdm1")
            rdm1 = np.asarray(z["rdm1"])
        natural = rdm1.sum(axis=0) if rdm1.ndim == 3 else rdm1
        natural = 0.5 * (natural + natural.T)
    names = args.bases or [b for b in BASES if b != "natural" or natural is not None]
    U = {name: basis(name, side, natural) for name in names}
    for name, M in U.items():
        if not np.allclose(M.T @ M, np.eye(len(M)), atol=1e-10):
            raise SystemExit(f"basis {name} is not orthogonal")

    states = {}
    for det in args.dets:
        if det == "free":
            states[det] = free_electron_orbitals(h1, nelec)
        else:
            path = ORBITALS.get(det, Path(det))
            states[det if det in ORBITALS else Path(det).stem] = load_orbitals(path, nelec)

    results = {}
    header = (f"{'state':>12} {'basis':>8} {'active':>6}  worst-cut discarded at channel bond {args.bonds}"
              f"   |   summed over the cuts")
    print(f"{side}x{side}, nelec {nelec}; per spin channel (the larger of the two)\n{header}", flush=True)
    for state, (Ca, Cb) in states.items():
        for name in names:
            active, worst, summed = state_numbers(Ca, Cb, U[name], args.bonds)
            results[f"{state}/{name}"] = np.concatenate([[active], worst, summed])
            print(f"{state:>12} {name:>8} {active:6d}  {fmt(worst)}   |   {fmt(summed)}", flush=True)

    if args.walkers is not None:
        with np.load(args.walkers) as z:
            up, dn = np.real(np.asarray(z["up"]))[:args.n_walkers], np.real(np.asarray(z["dn"]))[:args.n_walkers]
        print(f"\nwalkers {args.walkers} (first {len(up)}): median [90th percentile] over the walkers", flush=True)
        for name in names:
            rows = np.array([np.concatenate([[a], w, s]) for a, w, s in
                             (state_numbers(qa, qb, U[name], args.bonds) for qa, qb in zip(up, dn))])
            results[f"walkers/{name}"] = rows
            med, p90 = np.median(rows, axis=0), np.percentile(rows, 90, axis=0)
            k = len(args.bonds)
            print(f"{'walkers':>12} {name:>8} {med[0]:6.0f}  {fmt(med[1:1 + k])}   |   {fmt(med[1 + k:])}", flush=True)
            print(f"{'(90th pct)':>12} {'':>8} {p90[0]:6.0f}  {fmt(p90[1:1 + k])}   |   {fmt(p90[1 + k:])}",
                  flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, bonds=np.asarray(args.bonds), **{k.replace("/", "__"): v for k, v in results.items()})
        print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
