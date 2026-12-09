"""Is the doped 8x8 ground state a cheaper MPS in another single-particle basis? SU(2) DMRG of the same Hubbard model
with its orbitals in another basis: energy against bond, against the site basis (notes/error_budget_8x8.md, 3.5).

Why: the best constrained-path trial on the 8x8, the free-electron determinant (det CPMC +0.07 from E_0), is not an MPS
at any affordable bond in the site basis (the best bond-2048 MPS loses 38 % of it at the middle cut, prepare_sd_trial.py
on 7531778), and at fixed bond DMRG makes its trials representable by ordering spins, the structure with the large CP
bias. In the hopping's eigenbasis ('band') that determinant is a product state, and an MPS there adds correlations on
top of it; but U, on site in the site basis, becomes a two-body operator on all orbitals. Which effect wins at U = 8
decides whether MPS trials (and walkers) in another basis are worth building into the engine. basis_entanglement_8x8.py
answers the cheaper half (the determinants' and the walkers' own entanglement per basis, exact, in minutes); this script
the trial's half.

The Hamiltonian in the basis Q (sites x orbitals: basis_entanglement_8x8.basis, the orbitals in MPS order): h' = Q^T h
Q and (pq|rs) = U sum_i Q_ip Q_iq Q_ir Q_is in chemists' notation (block2: H = sum h_ij a+_is a_js + 1/2 sum
g_ijkl a+_is a+_ks' a_ls' a_js, so g_iiii = U is U n_i,up n_i,dn in the site basis), as block2's get_qc_mpo in SU(2)
mode. Checked before any DMRG: the RHF energy from the rotated integrals is pyscf's (the transformation), and in the
site basis the QC MPO's <H> of the seed is the Hubbard MPO's (block2's convention).

Start: the RHF determinant (pyscf at U, from the free-electron density), as dmrg_trial_su2_block2.rhf_seed: the ground
state of its Fock operator Q^T F Q found by DMRG at the first bond (--seed-sweeps noisy at 1e-5, then noiseless). Then
every bond of --bond-dims (multiplets) gets --sweeps noisy half-sweeps (--noise: one per bond or the first and the
rest), and the last bond up to --max-sweeps noiseless until |dE| < --tol. Each bond's last half-sweep energy, discarded
weight and seconds per half-sweep are printed and written to --out (JSON, rewritten after every bond). The MPO's bond
dimensions are in block2's build log (iprint 1). No trial file: a feasibility test.

Bases: site, rows, kx, band, natural (--natural: a trial file with rdm1, its spin-summed natural orbitals, largest
occupation first). 'rows' keeps the site basis' cuts between rows (the middle cut included), so the DMRG jobs skip it.

    cd /mnt/home/fnappi/trot_mps/trot/gmps
    sbatch -p genx -C "icelake&rocky9" --cpus-per-task=32 --mem=192G --time=12:00:00 -J bd_band -o "slurm/%x-%j.out" \\
        --export=ALL,TARGET=dmrg_basis_8x8.py,PYTHON=$HOME/.trot312_block2/bin/python,STACK_GB=96 run_mps_sweep.sh \\
        --basis band --bond-dims 100 200 300 --out /mnt/ceph/users/fnappi/.../basis_dmrg/band.json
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

from trot.gmps.basis_entanglement_8x8 import BASES, basis  # noqa: E402
from trot.gmps.dmrg_trial_su2_block2 import DOPED, square_h1, sweep  # noqa: E402
from trot.gmps.hofstadter.hofstadter_cylinder_trial import expectation_energy, su2_hamiltonian_mpo  # noqa: E402


def rotated_integrals(h1, u, Q):
    """(h', g') of the Hubbard model with on-site u in the orthogonal basis Q (sites x orbitals), chemists' notation;
    entries below 1e-12 (rounding of the exact zeros, e.g. the sine modes' selection rules) set to 0 so that the MPO
    does not carry them."""
    h = Q.T @ h1 @ Q
    h = 0.5 * (h + h.T)
    g = u * np.einsum("ip,iq,ir,is->pqrs", Q, Q, Q, Q, optimize=True)
    h[np.abs(h) < 1e-12] = 0.0
    g[np.abs(g) < 1e-12] = 0.0
    return h, g


def rhf(h1, u, n_up):
    """pyscf RHF of the site-basis Hubbard model from the free-electron density: (E_RHF, Fock matrix, total density P,
    Fock gap at n_up). Refused if not converged or an open shell."""
    from pyscf import ao2mo, gto, scf

    n = len(h1)
    eri = np.zeros((n,) * 4)
    eri[np.arange(n), np.arange(n), np.arange(n), np.arange(n)] = u
    mol = gto.M(verbose=0)
    mol.incore_anyway = True
    mol.nelec = (n_up, n_up)
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a: h1
    mf.get_ovlp = lambda *a: np.eye(n)
    mf._eri = ao2mo.restore(8, eri, n)
    mf.max_cycle = 500
    free = np.linalg.eigh(h1)[1][:, :n_up]
    mf.kernel(2.0 * free @ free.T)
    if not mf.converged:
        raise SystemExit("pyscf's RHF did not converge")
    fock = np.asarray(mf.get_fock())
    fock = 0.5 * (fock + fock.T)
    levels = np.linalg.eigvalsh(fock)
    gap = float(levels[n_up] - levels[n_up - 1]) if n_up < n else float("inf")
    if gap < 1e-6:
        raise SystemExit(f"an open shell (Fock gap at {n_up}: {gap:.1e}): no unique RHF determinant")
    return float(mf.e_tot), fock, np.asarray(mf.make_rdm1()), gap


def rhf_energy_from_integrals(h, g, P):
    """The closed-shell determinant energy with total density P from integrals (h, g): sum h P + 1/2 sum (J - K/2) P."""
    J = np.einsum("pqrs,rs->pq", g, P, optimize=True)
    K = np.einsum("psrq,rs->pq", g, P, optimize=True)
    return float(np.sum(h * P) + 0.5 * np.sum((J - 0.5 * K) * P))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basis", required=True, choices=BASES)
    parser.add_argument("--natural", type=Path, default=None, help="--basis natural: a trial file with rdm1")
    parser.add_argument("--side", type=int, default=8)
    parser.add_argument("--n-up", type=int, default=None, help="electrons per spin (default the doped runs': 8x8 28)")
    parser.add_argument("--U", type=float, default=8.0)
    parser.add_argument("--bond-dims", type=int, nargs="+", default=[100, 200, 300], help="multiplets")
    parser.add_argument("--sweeps", type=int, default=20, help="noisy half-sweeps per bond")
    parser.add_argument("--noise", type=float, nargs="+", default=[1e-5, 1e-6])
    parser.add_argument("--max-sweeps", type=int, default=20, help="noiseless half-sweeps at the last bond at most")
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--seed-sweeps", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True, help="JSON with the energies per bond")
    args = parser.parse_args(argv)
    if args.n_up is None:
        if args.side not in DOPED:
            parser.error(f"--n-up: no default for side {args.side}")
        args.n_up = DOPED[args.side][0]
    if len(args.noise) == len(args.bond_dims):
        args.noises = list(args.noise)
    elif len(args.noise) == 2:
        args.noises = [args.noise[0]] + [args.noise[1]] * (len(args.bond_dims) - 1)
    else:
        parser.error("--noise: one per bond or two (the first bond's, the later ones')")
    if args.basis == "natural" and args.natural is None:
        parser.error("--basis natural needs --natural")
    return args


def main(argv=None):
    args = parse_args(argv)
    side, n_up = args.side, args.n_up
    n = side * side
    h1 = square_h1(side)
    natural = None
    if args.natural is not None:
        with np.load(args.natural) as z:
            if "rdm1" not in z.files:
                raise SystemExit(f"{args.natural}: no rdm1")
            rdm1 = np.asarray(z["rdm1"])
        natural = rdm1.sum(axis=0) if rdm1.ndim == 3 else rdm1
        natural = 0.5 * (natural + natural.T)
    Q = basis(args.basis, side, natural)
    if not np.allclose(Q.T @ Q, np.eye(n), atol=1e-10):
        raise SystemExit(f"basis {args.basis} is not orthogonal")
    h, g = rotated_integrals(h1, args.U, Q)
    e_rhf, fock, P, gap = rhf(h1, args.U, n_up)
    e_check = rhf_energy_from_integrals(h, g, Q.T @ P @ Q)
    print(f"{side}x{side} open Hubbard, U = {args.U:g}, ({n_up}, {n_up}), basis {args.basis}: E_RHF {e_rhf:.10f} "
          f"(pyscf), {e_check:.10f} from the rotated integrals ({e_check - e_rhf:+.1e}); Fock gap {gap:.4f}; "
          f"two-body integrals above 1e-12: {int(np.count_nonzero(np.abs(g) > 1e-12))}", flush=True)
    if abs(e_check - e_rhf) > 1e-8:
        raise SystemExit("the rotated integrals do not give the RHF energy: stopped")
    f = Q.T @ fock @ Q
    f = 0.5 * (f + f.T)
    f[np.abs(f) < 1e-12] = 0.0

    scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch /= f"block2_basis_{args.basis}_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    scratch.mkdir(parents=True, exist_ok=True)
    threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    rows = []
    out = dict(basis=args.basis, side=side, n_up=n_up, U=args.U, e_rhf=e_rhf, bond_dims=list(args.bond_dims),
               noises=list(args.noises), sweeps=args.sweeps, natural=str(args.natural) if args.natural else None,
               job=os.environ.get("SLURM_JOB_ID"), rows=rows)

    def write():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(args.out.name + ".tmp")
        tmp.write_text(json.dumps(out, indent=1))
        os.replace(tmp, args.out)

    try:
        driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2, n_threads=threads,
                            stack_mem=int(os.environ.get("STACK_GB", 32)) << 30)
        driver.initialize_system(n_sites=n, n_elec=2 * n_up, spin=0)
        start = time.perf_counter()
        mpo = driver.get_qc_mpo(h1e=h, g2e=g, ecore=0.0, iprint=1)
        fock_mpo = driver.get_qc_mpo(h1e=f, g2e=np.zeros_like(g), ecore=0.0, iprint=0)
        identity = driver.get_identity_mpo()
        print(f"MPOs built in {time.perf_counter() - start:.0f} s", flush=True)

        D, k = args.bond_dims[0], args.seed_sweeps
        ket = driver.get_random_mps(tag="KET", bond_dim=D, nroots=1)
        sweep(driver, fock_mpo, ket, [D] * k, [1e-5] * k, 0.0, f"RHF seed: Fock operator at {D}, noise 1e-5")
        e_fock = sweep(driver, fock_mpo, ket, [D] * k, [0.0] * k, 1e-8, f"RHF seed: Fock operator at {D}, noiseless")[0]
        levels = np.linalg.eigvalsh(f)
        exact = 2.0 * float(levels[:n_up].sum())
        e_seed = expectation_energy(driver, mpo, identity, ket).real
        print(f"seed: Fock energy {e_fock:.10f} ({e_fock - exact:+.3e} above the determinant's), <H> {e_seed:.10f} "
              f"(E_RHF {e_rhf:.10f})", flush=True)
        out.update(seed_fock_error=e_fock - exact, seed_energy=e_seed)
        if args.basis == "site":
            e_hub = expectation_energy(driver, su2_hamiltonian_mpo(driver, h1, args.U), identity, ket).real
            print(f"site basis: <H> of the seed with the Hubbard MPO {e_hub:.10f}, the QC MPO {e_seed:.10f} "
                  f"({e_seed - e_hub:+.1e})", flush=True)
            if abs(e_seed - e_hub) > 1e-8:
                raise SystemExit("the QC MPO is not the Hubbard model: stopped")
        write()

        for bond, noise in zip(args.bond_dims, args.noises):
            e, dw, seconds, half, change = sweep(driver, mpo, ket, [bond] * args.sweeps, [noise] * args.sweeps, 0.0,
                                                 f"{args.basis}: {bond} multiplets, noise {noise:g}")
            rows.append(dict(bond=bond, noise=noise, energy=e, discarded=dw, seconds_per_half_sweep=seconds / half,
                             half_sweeps=half, last_change=change))
            write()
        D = args.bond_dims[-1]
        e, dw, seconds, half, change = sweep(driver, mpo, ket, [D] * args.max_sweeps, [0.0] * args.max_sweeps,
                                             args.tol, f"{args.basis}: {D} multiplets, noiseless")
        e_var = expectation_energy(driver, mpo, identity, ket).real
        rows.append(dict(bond=D, noise=0.0, energy=e, discarded=dw, seconds_per_half_sweep=seconds / half,
                         half_sweeps=half, last_change=change, variational=e_var))
        out.update(converged=bool(half >= 2 and change < args.tol))
        write()
        print(f"\nbasis {args.basis}: bond, last half-sweep E, discarded, s per half-sweep", flush=True)
        for row in rows:
            tail = f"  (noiseless; variational {row['variational']:.8f})" if "variational" in row else ""
            print(f"  {row['bond']:5d}  {row['energy']:.8f}  {row['discarded']:.1e}  "
                  f"{row['seconds_per_half_sweep']:.0f}{tail}", flush=True)
        print(f"written {args.out}", flush=True)
        driver.finalize()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
