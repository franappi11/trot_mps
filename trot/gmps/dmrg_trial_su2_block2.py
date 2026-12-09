"""An SU(2) DMRG trial for MPS-CPMC of the doped square Hubbard model: a spin singlet with the walkers' (N_up, N_dn)
labels, as the Hofstadter-Hubbard trials of hofstadter/hofstadter_cylinder_trial.py --su2-mps.

The SZ trials of the doped 6x6 / 8x8 (slurm/dmrg_trial_8x8_block2.py, from a UHF seed) are spin contaminated (8x8
chi 4096: <S^2> = 5.2), so ex_6x6_doped_diag.py rotates them by 90 degrees about y and uses them as they are. The
rotation mixes S_z, so the rotated trial has particle-number labels N alone: its contractions are blocked on N and every
(N_up, N_dn) of one N shares a block. An SU(2) DMRG state is an exact singlet, <S^2> = 0, which no spin rotation
changes: converted exactly to SZ (block2's mps_change_to_sz) it is the trial unrotated, with (N_up, N_dn) labels
(dense_engine.sector_layout's pair keys, ~1 / (number of S_z sectors per N) of the trial GEMMs' work of the rotated
one), and fully spin projected. A multiplet of spin S holds 2S + 1 SZ states: 2.3-2.7 per multiplet on the YC3/YC5
cylinders, but ~8 at the middle bonds of the doped 8x8 (job 7502828: 400 multiplets -> SZ bond 3319, 800 -> ~6500).
MPS-CPMC pays for the SZ bond, so --trial-states asks for SZ bonds directly (chi_T 2048 at 8x8: ~250 multiplets).

Stages, in one process and resumable (the SU(2) state is saved after each bond, --state):
  dmrg   block2 SU2 DMRG on the open side x side square lattice (sites y side + x, as ex_6x6_doped_diag.hubbard_h1)
         from a random MPS (block2 has no SZ -> SU(2) conversion, so the SZ trials cannot seed it), or with --seed rhf
         from the RHF determinant: the ground state of its one-body Fock operator, found by DMRG at the first bond
         (rhf_seed; 2026-11-23, after the random starts ended 2-4 above the SZ trials). After every bond the middle
         bond's multiplets by spin are printed (spin_profile). A longer --bond-dims whose start is the record's
         continues a finished run (its noiseless stage then runs again at the new last bond). Optionally U grows
         from 0 in --u-steps steps at the first bond; then every bond of --bond-dims (multiplets) gets --sweeps
         half-sweeps with noise (--noise: one per bond, or the first bond's and the later bonds'), and the last bond
         noiseless half-sweeps until two consecutive ones differ by less than --tol (at most --max-sweeps): CONVERGED or
         NOT CONVERGED. From a random MPS the 2D lattice needs many half-sweeps per bond: job 7502828 (250 / 500 / 800
         multiplets, 8 each, then 30 noiseless) still moved by 0.2-0.6 per half-sweep at the end of every noisy bond and
         stopped at -41.16 (discarded weight 1e-3), above the SZ chi 1024 trial's -42.60. Small bonds cost little
         (8x8, 32 Ice Lake threads, per half-sweep: 4 s at 250 multiplets, 24 s at 500, 75 s at 800).
  trial  for every bond of --trial-bonds (multiplets, each at most the state's; <out stem>_D<D>.npz) and every SZ bond of
         --trial-states (<out stem>_S<S>.npz: the most multiplets whose state has at most S SZ states on every bond, by
         bisection over compressed copies); default the last bond. The state compressed to that many multiplets
         (block2's compress_mps, one SVD sweep: the largest overlap with the state at that bond, the fidelity printed;
         the state itself at its own bond), its SZ states counted per bond from the SU(2) tensors' blocks (sum of
         multiplets x (2S + 1); the MPS info's dims are stale after compress_mps: job 7502828 printed SZ bond 6494 for
         400 multiplets whose tensors had 3319), and converted to SZ. A trial above --max-sz-bond SZ states is skipped:
         trot's dense tensors take 32 D^2 bytes per site (the 10x10 probe at 31644 SZ states, 32 GB per site, ran out of
         192G: jobs 7503281, 7503520). In an SZ driver its <H> must be the SU(2) one's to 1e-6 and <S^2> ~0; then its
         npdm (--expectations), the conversion to trot's dense charge-labelled tensors (block2_tools.from_block2_mps,
         whose bond must be the counted one) checked against the npdm's densities and hops, and a trial file
         (trial_files.save_trial_file; the keys of slurm/dmrg_trial_8x8_block2.py's trials plus meta and expect_*). Its
         meta holds spin_square, from which ex_6x6_doped_diag.py / ex_8x8_doped.py take rotation 0 by default.

    # the doped 8x8 (28 up + 28 down, U 8): a slow ramp to 800 multiplets, trials of SZ bond <= 2048 and <= 4096
    OMP_NUM_THREADS=32 STACK_GB=64 python dmrg_trial_su2_block2.py --side 8 --bond-dims 100 200 300 400 600 800 \\
        --sweeps 30 --noise 1e-4 1e-4 1e-4 5e-5 1e-5 1e-5 --max-sweeps 40 --trial-states 2048 4096 \\
        --out /mnt/ceph/users/fnappi/trot_trials/su2_8x8_U8/ramp.npz
    # another trial of a finished state later (no sweeps: the state's record says final)
    python dmrg_trial_su2_block2.py --side 8 --bond-dims 100 200 300 400 600 800 --trial-states 3000 --out .../ramp.npz

--symmetry sz: the same lattice, stages and files in block2 SZ DMRG, seeded (--seed uhf, the default) with the UHF
determinant as the SZ trials of the 6x6 / 8x8 were (run_mps_cpmc.uhf_start: pyscf's UHF from the Neel-like occupations,
stability checked; its occupied natural orbitals as an MPS by utils.sd_to_gmps at --chi-channel per spin and
block2_tools.to_block2_mps, as dmrg_trial_6x6_block2_colmajor.py), or a random MPS (--seed random). --bond-dims and
--trial-bonds are then SZ states, the trials <out stem>_chi<D>.npz, and <S^2> need not vanish (the meta's spin_square:
ex_6x6_doped_diag.py rotates such a trial by 90 degrees unless --rotation 0). Why (2026-11-19): the SU(2) runs from
random states (jobs 7502828, 7504336, 7504337) ended in spin domains. trial_spin_sectors.py (job 7504903): at the
middle bond of the 8x8 400-multiplet trial 87% of the SZ states sit in multiplets of S >= 3 (most at S = 3.5-4), the
10x10 probe trial holds S = 10-15.5 only, while the UHF-seeded SZ chi 2048 trial keeps |S_z| <= 3 (77% at |S_z| <= 1);
their energies stayed 2-4 above the SZ trials'.

--trial-u (2026-11-23): DMRG at a smaller --U = U_eff and the trials saved for the U = --trial-u problem (the file's
u and energy at trial_u; meta dmrg_u, trial_u, energy_at_dmrg_u), as SAFIRE's UHF trial solved at U_eff = 4 beat the
U = 8 one on the 8x8: a singlet with the weaker-coupling, Fermi-sea-like structure of a low-U state.

Needs numpy and block2 (~/.trot312_block2); --symmetry sz with --seed uhf also pyscf and JAX (sd_to_gmps), both in that
environment. Environment: OMP_NUM_THREADS (block2 threads; on Ice Lake 32 beat 64 for the 8x8 SZ runs), STACK_GB
(block2's memory pool, default 32), B2_SCRATCH or TMPDIR (the scratch, deleted at the end).
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root: trot's NumPy-only modules

from pyblock2.driver.core import DMRGDriver, SymmetryTypes  # noqa: E402

from trot.gmps.block2_tools import from_block2_mps  # noqa: E402
from trot.gmps.hofstadter.hofstadter_cylinder_trial import (  # noqa: E402
    check_conversion,
    expectation_energy,
    hamiltonian_mpo,
    load_saved_mps,
    measure_expectations,
    save_state,
    spin_square,
    su2_hamiltonian_mpo,
)
from trot.gmps.trial_files import save_trial_file  # noqa: E402

# (N_up, N_dn) of the doped runs of this folder: ex_6x6_doped_diag.py (16 + 16), ex_8x8_doped.py (28 + 28, 1/8 doping);
# 10x10: 44 + 44 (doping 0.12, the closest singlet to 1/8), not yet run
DOPED = {6: (16, 16), 8: (28, 28), 10: (44, 44)}


def square_h1(side, t=1.0):
    """Open side x side square lattice, site y side + x: ex_6x6_doped_diag.hubbard_h1 (NumPy only, no JAX here)."""
    n = side * side
    h1 = np.zeros((n, n))
    for y in range(side):
        for x in range(side):
            site = y * side + x
            if x + 1 < side:
                h1[site, site + 1] = h1[site + 1, site] = -t
            if y + 1 < side:
                h1[site, site + side] = h1[site + side, site] = -t
    return h1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--side", type=int, default=8, help="the open side x side square lattice (default 8)")
    parser.add_argument("--U", type=float, default=8.0)
    parser.add_argument("--trial-u", type=float, default=None,
                        help="the U of the trial files' Hamiltonian (default --U): DMRG at --U = U_eff, the state saved "
                             "as the trial of the U = --trial-u problem (its <H> there as the file's energy; meta dmrg_u,"
                             " trial_u, energy_at_dmrg_u), the MPS analog of a UHF trial solved at a smaller U_eff")
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--n-up", type=int, default=None,
                        help="electrons per spin (a singlet: N_up = N_dn); default the doped runs' (6x6: 16, 8x8: 28, "
                             "10x10: 44)")
    parser.add_argument("--symmetry", default="su2", choices=["su2", "sz"],
                        help="su2: SU(2) DMRG converted to SZ (a singlet); sz: SZ DMRG (spin contaminated)")
    parser.add_argument("--seed", default=None, choices=["uhf", "random", "rhf"],
                        help="the start: uhf (--symmetry sz only, its default), random (SU(2)'s default), rhf (the RHF "
                             "determinant as the one-body Fock operator's ground state at the first bond, rhf_seed)")
    parser.add_argument("--seed-sweeps", type=int, default=20,
                        help="--seed rhf: noisy (1e-5) half-sweeps on the Fock operator, then at most as many "
                             "noiseless")
    parser.add_argument("--chi-channel", type=int, default=16,
                        help="--seed uhf: the determinant's MPS bond per spin (sd_to_gmps; at most its square in all)")
    parser.add_argument("--bond-dims", type=int, nargs="+", default=[100, 200, 300, 400, 600, 800],
                        help="the DMRG's bonds in multiplets (SU(2); 8x8: ~8 SZ states each at the middle) or SZ states "
                             "(--symmetry sz), each with --sweeps noisy half-sweeps")
    parser.add_argument("--sweeps", type=int, default=30, help="noisy half-sweeps per bond of --bond-dims")
    parser.add_argument("--noise", type=float, nargs="+", default=[1e-4, 1e-5],
                        help="the noise of every bond of --bond-dims, or two: the first bond's and the later bonds'")
    parser.add_argument("--u-steps", type=int, default=1,
                        help="grow U from 0 in this many steps at the first bond before the bond ramp (1: start at U)")
    parser.add_argument("--max-sweeps", type=int, default=30,
                        help="noiseless half-sweeps at the last bond at most, until they change E by less than --tol")
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--trial-bonds", type=int, nargs="*", default=None,
                        help="trials at these bonds (the state compressed): multiplets, <out stem>_D<D>.npz, or with "
                             "--symmetry sz SZ states, <out stem>_chi<D>.npz; default (without --trial-states): the "
                             "last bond")
    parser.add_argument("--trial-states", type=int, nargs="*", default=None,
                        help="trials of at most these SZ bonds (the most multiplets that fit), <out stem>_S<S>.npz")
    parser.add_argument("--max-sz-bond", type=int, default=8192,
                        help="skip a trial with more SZ states on a bond (trot's dense tensors: 32 D^2 bytes per site)")
    parser.add_argument("--expectations", default="all", choices=["one_body", "all"],
                        help="the trial's own npdm in its file: one_body (gamma, densities), all (also szsz, spsm: the "
                             "trial terms of the extrapolated estimators)")
    parser.add_argument("--state", type=Path, default=None,
                        help="the DMRG state's checkpoint directory (block2 files, tag SAVED; the record next to it, "
                             "<state>.npz); default <out stem>_<symmetry>_mps next to --out")
    parser.add_argument("--out", type=Path, required=True,
                        help="the trials' stem: <out stem>_<name>.npz per trial (D<D>, S<S> or chi<D>)")
    args = parser.parse_args(argv)
    if args.n_up is None:
        if args.side not in DOPED:
            parser.error(f"--n-up: no default for side {args.side} (the doped runs: {DOPED})")
        args.n_up = DOPED[args.side][0]
    if not 0 < args.n_up <= args.side ** 2:
        parser.error("--n-up must be between 1 and the number of sites")
    if args.u_steps < 1 or args.sweeps < 1 or args.max_sweeps < 2 or args.seed_sweeps < 2:
        parser.error("--u-steps and --sweeps at least 1, --max-sweeps and --seed-sweeps at least 2")
    if args.seed is None:
        args.seed = "random" if args.symmetry == "su2" else "uhf"
    if args.symmetry == "su2" and args.seed == "uhf":
        parser.error("--seed uhf is for --symmetry sz (block2 has no SZ -> SU(2) conversion): random or rhf")
    if len(args.noise) == len(args.bond_dims):
        args.noises = list(args.noise)
    elif len(args.noise) == 2:
        args.noises = [args.noise[0]] + [args.noise[1]] * (len(args.bond_dims) - 1)
    else:
        parser.error(f"--noise: one per bond of --bond-dims ({len(args.bond_dims)}) or two (the first, the later)")
    args.trial_states = sorted(set(args.trial_states or []))
    args.trial_bonds = sorted(set(args.trial_bonds or ([] if args.trial_states else [args.bond_dims[-1]])))
    if any(D < 1 or D > args.bond_dims[-1] for D in args.trial_bonds):
        parser.error(f"--trial-bonds must be between 1 and the last bond {args.bond_dims[-1]}")
    if any(S < 1 for S in args.trial_states):
        parser.error("--trial-states must be positive")
    if args.symmetry == "sz" and args.trial_states:
        parser.error("--trial-states is for --symmetry su2 (an SZ trial's bond is --trial-bonds)")
    args.state = args.state or args.out.with_name(f"{args.out.stem}_{args.symmetry}_mps")
    return args


def record_path(state: Path) -> Path:
    return state.with_name(state.name + ".npz")


def load_record(args):
    """The checkpoint's record (dict), or an empty one; a record of another system or schedule stops the run."""
    path = record_path(args.state)
    if not path.exists() or not args.state.exists():
        return dict(done=[], energy=[], discarded=[], seconds=[], half_sweeps=[])
    with np.load(path, allow_pickle=False) as z:
        record = {k: z[k].tolist() if z[k].ndim else z[k].item() for k in z.files}
    mine = dict(side=args.side, U=args.U, t=args.t, n_up=args.n_up, bond_dims=list(args.bond_dims),
                symmetry=args.symmetry)
    theirs = {k: record.get(k, "su2" if k == "symmetry" else None) for k in mine}  # records before sz: SU(2)
    if theirs != mine:
        old = list(theirs["bond_dims"] or [])
        same = all(theirs[k] == mine[k] for k in mine if k != "bond_dims")
        if not (same and 0 < len(old) < len(mine["bond_dims"]) and mine["bond_dims"][:len(old)] == old):
            raise SystemExit(f"{path} is a checkpoint of {theirs}, not of {mine}: pass another --state")
        # a longer bond ladder continues a run: the new bonds run, then the noiseless stage at the new last bond (the
        # old one's entry is kept under another name)
        record["done"] = [f"final_M{old[-1]}" if step == "final" else step for step in record["done"]]
        print(f"{path}: the ladder {old} extended to {mine['bond_dims']}", flush=True)
    return record


def checkpoint(driver, scratch, ket, args, record, step, energy, discarded, seconds, half_sweeps, **extra):
    """The state to --state (save_state: written next to it and renamed) and the record of the stages done."""
    save_state(driver, scratch, ket, args.state)
    for key, value in (("done", step), ("energy", energy), ("discarded", discarded), ("seconds", seconds),
                       ("half_sweeps", half_sweeps)):
        record[key] = list(record.get(key, [])) + [value]
    record.update(extra, side=args.side, U=args.U, t=args.t, n_up=args.n_up, bond_dims=list(args.bond_dims),
                  symmetry=args.symmetry)
    tmp = record_path(args.state).with_name(f"{args.state.name}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **{k: np.asarray(v) for k, v in record.items()})
    os.replace(tmp, record_path(args.state))
    print(f"checkpoint after {step}: E = {energy:.10f} ({args.state})", flush=True)


def sweep(driver, mpo, ket, bond_dims, noises, tol, what):
    """driver.dmrg (iprint 2) and a summary line: (energy, discarded weight, seconds, half-sweeps, last change)."""
    start = time.perf_counter()
    n = len(bond_dims)
    driver.dmrg(mpo, ket, n_sweeps=n, bond_dims=bond_dims, noises=noises, thrds=[1e-10] * n, tol=tol, iprint=2)
    seconds = time.perf_counter() - start
    _, dws, energies = driver.get_dmrg_results()
    energies = [float(np.real(np.ravel(e)[0])) for e in energies]
    change = abs(energies[-1] - energies[-2]) if len(energies) >= 2 else float("inf")
    print(f"{what}: E = {energies[-1]:.10f} after {len(energies)} half-sweeps ({seconds / len(energies):.0f} s each), "
          f"discarded weight {float(np.ravel(dws)[-1]):.1e}, last change {change:.1e}", flush=True)
    return energies[-1], float(np.ravel(dws)[-1]), seconds, len(energies), change


def hamiltonian(driver, args, h1, u):
    """The Hubbard MPO at U = u in the driver's symmetry (--symmetry)."""
    return su2_hamiltonian_mpo(driver, h1, u) if args.symmetry == "su2" else hamiltonian_mpo(driver, h1, h1, u)


def uhf_seed(driver, h1, nelec, u, chi_channel):
    """--symmetry sz --seed uhf: the UHF determinant as a block2 SZ MPS (tag KET) and a record for the checkpoint.
    run_mps_cpmc.uhf_start (pyscf's UHF from the Neel-like occupations, internal stability checked) gives its rdm1,
    whose eigenvalue-1 eigenvectors are the occupied orbitals; utils.sd_to_gmps makes them an MPS (chi_channel per
    spin) and block2_tools' site_blocks, prune_sectors, right_canonicalize and to_block2_mps bring it into block2, as
    dmrg_trial_6x6_block2_colmajor.py seeds the SZ trials."""
    from trot.config import configure_once

    configure_once()  # float64 for sd_to_gmps (JAX), before it is imported
    from trot.gmps.block2_tools import prune_sectors, right_canonicalize, site_blocks, to_block2_mps
    from trot.gmps.run_mps_cpmc import uhf_start
    from trot.gmps.utils import sd_to_gmps

    rdm1, uhf = uhf_start(h1, nelec, u)
    orbitals, idempotency = [], 0.0
    for P, k in zip(rdm1, nelec):
        w, v = np.linalg.eigh(np.real(P))
        idempotency = max(idempotency, np.abs(w[-k:] - 1).max(), np.abs(w[:-k]).max() if k < len(w) else 0.0)
        orbitals.append(v[:, -k:])
    gmps = sd_to_gmps(orbitals[0], orbitals[1], chi=chi_channel)
    sites = [site_blocks(A, ql, qr) for A, ql, qr in zip(gmps.tensors, gmps.charges[:-1], gmps.charges[1:])]
    prune_sectors(sites)
    right_canonicalize(sites)
    ket = to_block2_mps(sites, *nelec, driver, tag="KET")
    print(f"UHF seed: occupations off 0/1 by {idempotency:.1e}; MPS at {chi_channel} per spin (discarded "
          f"{float(gmps.discarded):.1e})", flush=True)
    return ket, dict(uhf_energy=float(uhf["energy"]), uhf_spin_square=float(uhf["spin_square"]),
                     uhf_stable=str(uhf["stable"]), uhf_mean_abs_mz=float(uhf["mean_abs_mz"]),
                     seed_discarded=float(gmps.discarded))


def rhf_seed(driver, args, h1, nelec, mpo, identity):
    """--seed rhf: the restricted Hartree-Fock determinant at U as the start, in the driver's symmetry (tag KET), and a
    record for the checkpoint.

    pyscf's RHF from the free-electron density (U on site, so the Fock operator is h1 + U diag(n_i / 2)); with a gap
    at N_up the ground state of that one-body operator is the RHF determinant, a spin singlet without moments. block2
    cannot read a determinant into an SU(2) MPS (it has no SZ -> SU(2) conversion), so the seed is that ground state
    found by DMRG at the first bond: --seed-sweeps half-sweeps with noise 1e-5 from a random MPS, then noiseless ones
    until they change E by less than 1e-8. Its one-body energy above the exact 2 sum of the occupied Fock levels is
    what the first bond misses of the determinant (2D Fermi seas need large bonds: the 8x8 free-electron determinant
    loses 38 % at the middle cut even at SZ bond 2048, prepare_sd_trial.py)."""
    from pyscf import ao2mo, gto, scf

    n = len(h1)
    if nelec[0] != nelec[1]:
        raise SystemExit("--seed rhf needs N_up = N_dn")
    eri = np.zeros((n,) * 4)
    eri[np.arange(n), np.arange(n), np.arange(n), np.arange(n)] = args.U
    mol = gto.M(verbose=0)
    mol.incore_anyway = True
    mol.nelec = tuple(nelec)
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a: h1
    mf.get_ovlp = lambda *a: np.eye(n)
    mf._eri = ao2mo.restore(8, eri, n)
    mf.max_cycle = 500
    free = np.linalg.eigh(h1)[1][:, :nelec[0]]
    mf.kernel(2.0 * free @ free.T)
    if not mf.converged:
        raise SystemExit("--seed rhf: pyscf's RHF did not converge")
    fock = np.asarray(mf.get_fock())
    fock = 0.5 * (fock + fock.T)
    levels = np.linalg.eigvalsh(fock)
    gap = float(levels[nelec[0]] - levels[nelec[0] - 1]) if nelec[0] < n else float("inf")
    if gap < 1e-6:
        raise SystemExit(f"--seed rhf: an open shell (Fock gap at {nelec[0]}: {gap:.1e}), no unique determinant")
    exact = 2.0 * float(levels[:nelec[0]].sum())
    density = np.diag(mf.make_rdm1())
    print(f"RHF at U = {args.U:g}: E_RHF {mf.e_tot:.10f}, Fock gap at N_up {gap:.4f}, densities {density.min():.4f} .. "
          f"{density.max():.4f}; one-body ground energy (2 sum of occupied levels) {exact:.10f}", flush=True)
    fock_mpo = hamiltonian(driver, args, fock, 0.0)
    D, k = args.bond_dims[0], args.seed_sweeps
    ket = driver.get_random_mps(tag="KET", bond_dim=D, nroots=1)
    sweep(driver, fock_mpo, ket, [D] * k, [1e-5] * k, 0.0, f"RHF seed: the Fock operator at {D}, noise 1e-5")
    e_fock = sweep(driver, fock_mpo, ket, [D] * k, [0.0] * k, 1e-8, f"RHF seed: the Fock operator at {D}, noiseless")[0]
    e_seed = expectation_energy(driver, mpo, identity, ket).real
    print(f"RHF seed: Fock energy {e_fock:.10f} ({e_fock - exact:+.3e} above the determinant's), <H> at U = {args.U:g} "
          f"{e_seed:.10f} (E_RHF {mf.e_tot:.10f})", flush=True)
    return ket, dict(rhf_energy=float(mf.e_tot), rhf_gap=gap, seed_fock_error=float(e_fock - exact),
                     seed_energy=float(e_seed))


SEED_KEYS = ("uhf_energy", "uhf_spin_square", "uhf_stable", "uhf_mean_abs_mz", "seed_discarded", "rhf_energy",
             "rhf_gap", "seed_fock_error", "seed_energy")


def dmrg_stage(args, scratch, threads, h1, n, nelec):
    """The DMRG (SU(2) or SZ, resumed from --state where it stopped) and every trial's state in SZ in the scratch (tags
    Z<name>; name D<multiplets> or S<SZ states> for SU(2), chi<SZ states> for SZ). Returns per trial name the energy
    the SZ stage must reproduce, its SZ bond and its meta, and the record."""
    su2 = args.symmetry == "su2"
    unit = "multiplets" if su2 else "states"
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 if su2 else SymmetryTypes.SZ,
                        n_threads=threads, stack_mem=int(os.environ.get("STACK_GB", 32)) << 30)
    driver.initialize_system(n_sites=n, n_elec=sum(nelec), spin=0)  # S = 0 (the singlet) or S_z = 0
    mpo = hamiltonian(driver, args, h1, args.U)
    identity = driver.get_identity_mpo()
    record = load_record(args)
    done = list(record["done"])
    seed = {}
    if done:
        ket = load_saved_mps(driver, scratch, args.state)
        print(f"resumed {args.state} after {done[-1]}: <H> = {expectation_energy(driver, mpo, identity, ket).real:.10f}"
              f", {unit} max {ket.info.get_max_bond_dimension()}", flush=True)
    elif args.seed == "rhf":
        ket, seed = rhf_seed(driver, args, h1, nelec, mpo, identity)
    elif args.seed == "random":
        ket = driver.get_random_mps(tag="KET", bond_dim=args.bond_dims[0], nroots=1)
        print(f"random {'SU(2)' if su2 else 'SZ'} MPS at {args.bond_dims[0]} {unit}", flush=True)
    else:
        ket, seed = uhf_seed(driver, h1, nelec, args.U, args.chi_channel)
        print(f"UHF seed in block2: <H> = {expectation_energy(driver, mpo, identity, ket).real:.10f} (E_UHF "
              f"{seed['uhf_energy']:.10f}, equal when nothing was discarded), bond "
              f"{ket.info.get_max_bond_dimension()}", flush=True)
    for k in range(1, args.u_steps):  # U = U/k_max .. (k_max - 1) U/k_max at the first bond, then the ramp at U
        step = f"U{k}"
        if step in done:
            continue
        u_k = args.U * k / args.u_steps
        result = sweep(driver, hamiltonian(driver, args, h1, u_k), ket, [args.bond_dims[0]] * args.sweeps,
                       [args.noises[0]] * args.sweeps, 0.0, f"U ramp {k}/{args.u_steps}: U = {u_k:g}")
        checkpoint(driver, scratch, ket, args, record, step, *result[:4], **seed)
    for bond, noise in zip(args.bond_dims, args.noises):
        step = f"M{bond}"
        if step in done:
            continue
        result = sweep(driver, mpo, ket, [bond] * args.sweeps, [noise] * args.sweeps, 0.0,
                       f"U = {args.U:g}, {bond} {unit}, noise {noise:g}")
        checkpoint(driver, scratch, ket, args, record, step, *result[:4], **seed)
        if su2:
            print(f"after {step}: {spin_profile(driver, ket, f'P{step}')}", flush=True)
    if "final" not in done:
        D = args.bond_dims[-1]
        # a call of its own: block2 compares a half-sweep with the one before it in the same call (a noisy one would
        # stop the noiseless ones after one: job 7488384)
        energy, discarded, seconds, half_sweeps, change = sweep(
            driver, mpo, ket, [D] * args.max_sweeps, [0.0] * args.max_sweeps, args.tol,
            f"U = {args.U:g}, {D} {unit}, noiseless until |dE| < {args.tol:g}")
        converged = half_sweeps >= 2 and change < args.tol
        print(f"{'SU(2)' if su2 else 'SZ'} DMRG {'CONVERGED' if converged else 'NOT CONVERGED'} (last change "
              f"{change:.1e}, tol {args.tol:g})", flush=True)
        checkpoint(driver, scratch, ket, args, record, "final", energy, discarded, seconds, half_sweeps,
                   converged=bool(converged), last_change=change, **seed)
        if su2:
            print(f"after final: {spin_profile(driver, ket, 'Pfinal')}", flush=True)
    energy = expectation_energy(driver, mpo, identity, ket).real
    s2 = spin_square(driver, driver.get_spin_square_mpo(iprint=0), identity, ket)
    state_bond = int(ket.info.get_max_bond_dimension())
    counts = {state_bond: sz_bond(driver, ket, "NSTATE", su2)}  # bond -> SZ states (the largest bond)
    print(f"{'SU(2)' if su2 else 'SZ'} state: <H> = {energy:.10f}, <S^2> = {s2:.2e}, {unit} max {state_bond} "
          f"({counts[state_bond]} SZ states)", flush=True)
    prefix = "D" if su2 else "chi"
    trials = [(f"{prefix}{D}", min(D, state_bond), None) for D in args.trial_bonds]  # (name, bond, SZ target)
    for S in args.trial_states:
        trials.append((f"S{S}", multiplets_for(driver, ket, state_bond, S, counts), S))
    sides = {}
    for name, D, target in trials:
        start = time.perf_counter()
        state, fidelity = ket, 1.0
        if D < state_bond:
            state = compressed(driver, ket, D, f"C{name}")
            norms = abs(driver.expectation(ket, identity, ket) * driver.expectation(state, identity, state))
            fidelity = float(abs(driver.expectation(ket, identity, state)) / np.sqrt(norms))
        if D not in counts:
            counts[D] = sz_bond(driver, state, f"N{name}", su2)
        what = f"trial {name}: {D} {unit}, {counts[D]} SZ states"
        if counts[D] > args.max_sz_bond:
            print(f"{what} > --max-sz-bond {args.max_sz_bond}: SKIPPED (trot's dense tensors would take "
                  f"~{32 * counts[D] ** 2 / 2 ** 30:.0f} GiB per middle site)", flush=True)
            continue
        e_D = expectation_energy(driver, mpo, identity, state).real
        if su2:
            driver.mps_change_to_sz(state, f"Z{name}")  # written to the scratch; the SZ driver loads it
        else:
            driver.copy_mps(state, tag=f"Z{name}")  # the same, for the SZ stage's own driver
        print(f"{what}: <H> = {e_D:.10f} ({e_D - energy:+.2e} against the state), |<state|trial>| / norms = "
              f"{fidelity:.10f}; {'converted to SZ' if su2 else 'stored'} ({time.perf_counter() - start:.0f} s)",
              flush=True)
        if su2:
            meta = dict(su2_energy=e_D, su2_state_energy=energy, su2_state_multiplets=state_bond, multiplets=D,
                        sz_target=target, su2_fidelity=fidelity, su2_spin_square=s2, seed=args.seed,
                        **{k: record[k] for k in SEED_KEYS if k in record})
        else:
            meta = dict(dmrg_bond=D, state_energy=energy, state_bond=state_bond, fidelity=fidelity,
                        state_spin_square=s2, seed=args.seed, **{k: record[k] for k in SEED_KEYS if k in record})
        sides[name] = dict(energy=e_D, sz_states=counts[D], meta=dict(meta, sz_states=counts[D]))
    return sides, record


def compressed(driver, ket, D, tag):
    """A copy of the SU(2) ket compressed to D multiplets (block2's compress_mps: one SVD sweep)."""
    state = driver.copy_mps(ket, tag=tag)
    driver.compress_mps(state, max_bond_dim=D)
    return state


def sz_bond(driver, ket, tag, su2=True):
    """The most SZ states on a bond of an SU(2) MPS: per bond the sum over its multiplet sectors of the multiplets times
    2S + 1, the sectors' sizes read from the blocks of its one-site UnfusedMPS (as block2_tools.from_block2_mps reads an
    SZ MPS; ket.info's dims are stale after compress_mps). mps_change_to_sz turns each multiplet into its 2S + 1 S_z
    states, so this is the converted trial's bond (main checks it against from_block2_mps). su2=False: an SZ MPS, whose
    sectors' sizes are states already."""
    return max(sum(size * (twos + 1 if su2 else 1) for (_, twos), size in sectors.items())
               for sectors in bond_sectors(driver, ket, tag))


def spin_profile(driver, ket, tag):
    """The middle bond of an SU(2) MPS by spin: multiplets, SZ states, the share of the SZ states in multiplets of
    S >= 3 and the S holding the most (the SU(2) runs from random states, 7502828 / 7504336, had 87 % at S >= 3 and
    ended 2-4 above the SZ trials: trial_spin_sectors.py)."""
    dims = bond_sectors(driver, ket, tag)
    middle = dims[len(dims) // 2]
    multiplets = {}
    for (_, twos), size in middle.items():
        multiplets[twos] = multiplets.get(twos, 0) + size
    states = {twos: m * (twos + 1) for twos, m in multiplets.items()}
    total = sum(states.values())
    high = sum(v for twos, v in states.items() if twos >= 6)
    top = max(states, key=states.get)
    return (f"middle bond {sum(multiplets.values())} multiplets, {total} SZ states; S >= 3 holds {high / total:.0%} "
            f"of them, the most at S = {top / 2:g}; multiplets per S: "
            + ", ".join(f"{twos / 2:g}: {multiplets[twos]}" for twos in sorted(multiplets)))


def bond_sectors(driver, ket, tag):
    """Per bond 0 .. n_sites: {(N, 2S or 2S_z): multiplets or states} of the MPS, read from the blocks of its one-site
    UnfusedMPS (a copy under tag)."""
    one_site, _ = driver.adjust_mps(driver.copy_mps(ket, tag=tag), dot=1)
    one_site.load_data()
    umps = driver.bw.bs.UnfusedMPS(one_site)

    def key(q):  # the quanta are pybind objects: compare their numbers (N, 2S)
        return q.n, q.twos

    dims = [{} for _ in range(umps.n_sites + 1)]
    for j in range(umps.n_sites):
        for k in range(umps.info.basis[j].n):
            for (q_left, q_right), block in umps.tensors[j].data[k]:
                shape = np.shape(block)
                for bond, q, size in ((j, q_left, shape[0]), (j + 1, q_right, shape[-1])):
                    if dims[bond].setdefault(key(q), size) != size:
                        raise AssertionError(f"bond {bond}, sector {key(q)}: {dims[bond][key(q)]} and {size} multiplets")
    return dims


def multiplets_for(driver, ket, state_bond, states, counts):
    """The most multiplets (at most the state's) whose compressed copy has at most `states` SZ states on every bond, by
    bisection (the SZ bond grows with the multiplets); counts caches multiplets -> SZ states."""
    def count(D):
        if D not in counts:
            counts[D] = sz_bond(driver, compressed(driver, ket, D, f"B{D}"), f"B{D}N")
            print(f"  {D} multiplets: {counts[D]} SZ states", flush=True)
        return counts[D]

    start = time.perf_counter()
    if count(state_bond) <= states:
        found = state_bond
    else:
        low, high = 0, state_bond  # count(high) > states; count(low) <= states (0: none found yet)
        while high - low > 1:
            middle = (low + high) // 2
            if count(middle) <= states:
                low = middle
            else:
                high = middle
        if low == 0:
            raise SystemExit(f"--trial-states {states}: even 1 multiplet has {count(1)} SZ states")
        found = low
    print(f"at most {states} SZ states: {found} multiplets ({counts[found]} SZ states; "
          f"{time.perf_counter() - start:.0f} s)", flush=True)
    return found


def main(argv=None):
    args = parse_args(argv)
    side, n_up = args.side, args.n_up
    n, nelec = side * side, (n_up, n_up)
    h1 = square_h1(side, args.t)
    su2 = args.symmetry == "su2"
    unit = "multiplets" if su2 else "SZ states"
    print(f"{side}x{side} open square Hubbard, U = {args.U:g}, t = {args.t:g}, (N_up, N_dn) = {nelec}: "
          f"{'SU(2)' if su2 else 'SZ'} DMRG at {args.bond_dims} {unit} ({args.sweeps} half-sweeps each, noise "
          f"{args.noises}, {args.seed} seed), trials at {args.trial_bonds} {unit}"
          + (f" and at most {args.trial_states} SZ states" if su2 else ""), flush=True)
    scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch /= f"block2_{args.symmetry}_sq_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    scratch.mkdir(parents=True, exist_ok=True)
    threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    try:
        sides, record = dmrg_stage(args, scratch, threads, h1, n, nelec)
        # SZ: a new driver on the same scratch (its memory frame replaces the DMRG one's), as
        # hofstadter_cylinder_trial.py after su2_state
        driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ, n_threads=threads,
                            stack_mem=int(os.environ.get("STACK_GB", 32)) << 30)
        driver.initialize_system(n_sites=n, n_elec=2 * n_up, spin=0)
        mpo = hamiltonian_mpo(driver, h1, h1, args.U)
        identity = driver.get_identity_mpo()
        s2_mpo = driver.get_spin_square_mpo(iprint=0)
        trial_u = args.U if args.trial_u is None else args.trial_u
        mpo_trial = mpo if trial_u == args.U else hamiltonian_mpo(driver, h1, h1, trial_u)
        for name, trial in sides.items():
            start = time.perf_counter()
            ket = driver.copy_mps(driver.load_mps(f"Z{name}"), tag=f"K{name}")
            energy = expectation_energy(driver, mpo, identity, ket)
            s2 = spin_square(driver, s2_mpo, identity, ket)
            what = f"trial {name} ({trial['sz_states']} SZ states)"
            print(f"{what}: <H> = {energy.real:.10f} ({energy.real - trial['energy']:+.2e} against the "
                  f"{'SU(2)' if su2 else 'DMRG'} driver's), <S^2> = {s2:.2e}", flush=True)
            if abs(energy.real - trial["energy"]) > 1e-6 or (su2 and abs(s2) > 1e-6):
                raise SystemExit("the trial in the SZ driver changed <H>" + (" or <S^2>" if su2 else "")
                                 + ": not saved")
            expectations = measure_expectations(driver, ket, args.expectations, nelec)
            tensors, labels = from_block2_mps(driver, ket, cpx=False, tag=f"E{name}")
            bonds = [A.shape[2] for A in tensors]
            if max(bonds) != trial["sz_states"]:
                raise SystemExit(f"{what}: the converted tensors' bond is {max(bonds)}, not the counted "
                                 f"{trial['sz_states']} (sz_bond): not saved")
            check_conversion(tensors, expectations, n)
            rdm1 = np.stack([expectations["one_body"][0].T, expectations["one_body"][1].T]).real
            code = (f"block2 SU2 ({args.seed} seed) -> SZ (mps_change_to_sz)" if su2
                    else f"block2 SZ DMRG ({args.seed} seed)")
            meta = dict(model=f"doped square Hubbard, open {side}x{side}, sites y side + x", side=side, U=args.U,
                        t=args.t, n_up=n_up, n_down=n_up, code=code, symmetry=args.symmetry,
                        spin_square=float(s2), sz_bond_max=int(max(bonds)), bond_dims=list(args.bond_dims),
                        noise=list(args.noises), sweeps=args.sweeps, u_steps=args.u_steps,
                        converged=bool(record.get("converged", False)), dmrg_seconds=float(np.sum(record["seconds"])),
                        expectations=args.expectations, **trial["meta"])
            e_file = energy.real
            if trial_u != args.U:  # a low-U_eff state as the trial of the U = trial_u problem
                e_file = expectation_energy(driver, mpo_trial, identity, ket).real
                meta.update(dmrg_u=args.U, trial_u=trial_u, energy_at_dmrg_u=energy.real)
                print(f"{what}: <H> at the trial's U = {trial_u:g} {e_file:.10f} (DMRG at U = {args.U:g})", flush=True)
            path = args.out.with_name(f"{args.out.stem}_{name}{args.out.suffix or '.npz'}")
            saved = save_trial_file(path, tensors, labels, h1=h1, u=trial_u, nelec=nelec, rdm1=rdm1,
                                    energy=e_file, meta=meta, expectations=expectations)
            print(f"{what}: saved to {saved} ({time.perf_counter() - start:.0f} s; SZ bonds max {max(bonds)}, "
                  f"label pairs at the middle bond {len({tuple(q) for q in labels[n // 2]})})", flush=True)
            del tensors
        driver.finalize()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
