"""The torus (PBC) twin of dmrg_trial_8x8_block2.py: block2 SZ DMRG of the doped 8x8 Hubbard model (t = 1, U = 8,
28 up + 28 down) with periodic boundaries in x and y. It runs the OBC chain's schedules, thread count and node type,
so the cost and the energies compare with the OBC jobs one half-sweep at a time.

Sites are row-major (y * L + x), as in the OBC runs. The torus adds 16 bonds to the OBC's 112:
  - the x-wrap bonds (y, 7)-(y, 0), 7 sites apart on the chain;
  - the y-wrap bonds (7, x)-(0, x), 56 sites apart.
A cut through the middle rows then crosses 16 vertical bonds instead of 8. Two things follow:
  - the MPO bond about doubles (get_mpo prints it per site: 34 on OBC, ~66 expected here), so a half-sweep at the
    same bond should cost ~2x;
  - by the area law, the same accuracy needs a much larger bond (up to the square of the OBC one).

The two stages of the OBC chain:
  1. Without START (the default), from the lowest converged, internally stable pyscf UHF of the torus. The candidates
     are the Neel-like guess (dmrg.neel_like_states, as run_mps_cpmc.uhf_start) and UHF_GUESSES random ones
     (uhf_dmrg_scan.py's run_uhf and guesses; the OBC seed was the best of its 1000). The chosen UHF is saved as
     uhf.npz, and a later run reuses that file (or the file UHF_STATE names). The determinant becomes a GMPS at
     chi_channel 36, then DMRG runs job 7317956's schedule: 500/600/700/800 x 10, 1024 x 20, 1500 x 20, 2048 x 40
     half-sweeps, noise 1e-5 except on the last 10. Output: dmrg_chi2048_block2.npz.
  2. With START=<the stage-1 file>: the warm start of dmrg_trial_8x8_block2.py (job 7375017), 2500/3000/3500/4096 x 20,
     noise except on the last 10. Output: dmrg_chi4096_from2048_block2.npz.
After the DMRG, the block2 state is copied to <OUT>_mps/ (dmrg_continue.py's checkpoint format: kept if the
post-processing fails). Then the npdm (<c+ c>, <S^z S^z>, <S^+ S^->), the conversion to trot's tensors
(block2_tools.from_block2_mps, checked against the npdm), the trial file and <OUT>_szsz.npz (the OBC files' keys).
Files go to /mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8_pbc/state_00/ (stage 2: next to START). An existing
OUT is never overwritten.

OBC references, 64 Ice Lake threads (seconds per half-sweep, then the last half-sweep's E and discarded weight):
    job 7317956 (UHF -> 2048, 120 half-sweeps; DMRG 29934 s = 8.3 h, wall 9.5 h, MaxRSS 28.4 GB; MPO bond 34)
       500   49 s  -41.5292  1.2e-3       1024  123 s  -42.5953  7.9e-4
       600   53 s  -41.8979  8.5e-4       1500  278 s  -43.3286  4.6e-4
       700   63 s  -42.1030  8.3e-4       2048  494 s  -43.5489  3.9e-4  (variational -43.5434)
       800   77 s  -42.2588  8.1e-4
    job 7375017 (2048 -> 4096, 80 half-sweeps; DMRG 113962 s = 31.7 h, wall 36.2 h, peak 91 GB)
      2500  768 s  -43.6726  3.6e-4       3500 1590 s  -43.8601  3.2e-4
      3000 1106 s  -43.7773  3.4e-4       4096 2274 s  -43.9387  3.0e-4  (variational -43.9343)

CHI_MAX=<bond> (stage 1 only; 2026-12-08, the chi 512 trial of the symmetry study) stops the ramp there: the ramp's
bonds below CHI_MAX with their half-sweeps, then 20 half-sweeps at CHI_MAX (the last 10 without noise). CHI_MAX=1024
gives the 60 half-sweeps of job 7315173 (dmrg_chi1024_block2_7315173.npz); CHI_MAX=512 gives 500 x 10 + 512 x 20.
The output is then dmrg_chi<CHI_MAX>_block2.npz (or OUT).

SMOKE=1 runs the whole path in a few minutes, at small bonds, into .../uhf_dmrg_8x8_U8_pbc/smoke/: stage 1 at
100 x 2 + 200 x 2 with 4 random UHF guesses, and stage 2 (START=<the smoke file>) at 250 x 2 + 300 x 2.
Runs in ~/.trot312_block2 (block2, pyblock3, pyscf). Environment variables: START, UHF_STATE, UHF_GUESSES (200), OUT,
SMOKE, STACK_GB, B2_SCRATCH/TMPDIR, OMP_NUM_THREADS, BOUNDARY, UHF_TRANSPOSE, FOLDER, CHI_MAX.

BOUNDARY=open (2026-12-08, the anisotropy study): the OBC square of job 7317956 itself (its 112 bonds, no wraps), the
same pipeline. Stage 1 then needs a saved UHF (no OBC UHF search here): UHF_STATE, default the seed of 7317956,
/mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8/state_00/uhf.npz. UHF_TRANSPOSE=1 grows the trial from that
determinant transposed (x <-> y, orbital rows C[x L + y] at site y L + x): the same state turned by the diagonal
mirror, whose stripes then run along the MPS path (the original's run across it), on the same row-major path. Files
go to FOLDER, default /mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8/state_00_transposed (state_00_rerun without
UHF_TRANSPOSE: the control, 7317956 again through this pipeline; smoke_open with SMOKE=1).

    sbatch -J b2_8x8_T_chi2048 -o "slurm/%x-%j.out" -p genx -C "icelake&rocky9" --cpus-per-task=64 --mem=96G \\
        --time=20:00:00 --export=ALL,TARGET=slurm/dmrg_trial_8x8_block2_pbc.py,PYTHON=$HOME/.trot312_block2/bin/python,STACK_GB=64,BOUNDARY=open,UHF_TRANSPOSE=1 \\
        run_mps_sweep.sh

    cd /mnt/home/fnappi/trot_mps/trot/gmps
    sbatch -J b2_8x8_pbc_chi2048 -o "slurm/%x-%j.out" -p genx -C "icelake&rocky9" --cpus-per-task=64 --mem=160G \
        --time=2-00:00:00 \
        --export=ALL,TARGET=slurm/dmrg_trial_8x8_block2_pbc.py,PYTHON=$HOME/.trot312_block2/bin/python,STACK_GB=64 \
        run_mps_sweep.sh
"""

from trot.config import configure_once

configure_once()  # float64, before jax/pyblock3

import os
import shutil
import time
from pathlib import Path

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

from trot.gmps.block2_tools import from_block2_mps, prune_sectors, right_canonicalize, site_blocks, to_block2_mps
from trot.gmps.dmrg import neel_like_states
from trot.gmps.hofstadter.hofstadter_cylinder_trial import check_conversion, measure_expectations, save_state
from trot.gmps.trial_files import read_trial_file, save_trial_file
from trot.gmps.uhf_dmrg_scan import run_uhf
from trot.gmps.utils import sd_to_gmps

L = 8
N = L * L
t = 1.0
U = 8.0
n_up = n_dn = 28
CHI_CHANNEL = 36  # GMPS bond per spin of the determinant, as the OBC seed of job 7317956
SMOKE = os.environ.get("SMOKE") == "1"
START = Path(os.environ["START"]) if os.environ.get("START") else None
N_THREADS = int(os.environ.get("OMP_NUM_THREADS", 4))
STACK_GB = int(os.environ.get("STACK_GB", 32))
SCRATCH = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp") / f"block2_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
BOUNDARY = os.environ.get("BOUNDARY", "periodic")
if BOUNDARY not in ("periodic", "open"):
    raise SystemExit(f"BOUNDARY={BOUNDARY}: periodic or open")
PERIODIC = BOUNDARY == "periodic"
TRANSPOSE = os.environ.get("UHF_TRANSPOSE") == "1"
if PERIODIC:
    if TRANSPOSE:
        raise SystemExit("UHF_TRANSPOSE=1 goes with BOUNDARY=open")
    default_folder = Path("/mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8_pbc") / ("smoke" if SMOKE else "state_00")
else:
    default_folder = Path("/mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8") / (
        "smoke_open" if SMOKE else "state_00_transposed" if TRANSPOSE else "state_00_rerun")
FOLDER = Path(os.environ.get("FOLDER", default_folder))
OBC_SEED = Path("/mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8/state_00/uhf.npz")  # job 7317956's
UHF_STATE = Path(os.environ.get("UHF_STATE", FOLDER / "uhf.npz" if PERIODIC else OBC_SEED))
UHF_GUESSES = 4 if SMOKE else int(os.environ.get("UHF_GUESSES", 200))

# row-major sites y * L + x: the OBC bonds of dmrg_trial_8x8_block2.py, then (torus) the x-wrap and y-wrap bonds
bonds = [(y * L + x, y * L + x + 1) for y in range(L) for x in range(L - 1)]
bonds += [(y * L + x, (y + 1) * L + x) for y in range(L - 1) for x in range(L)]
if PERIODIC:
    bonds += [(y * L + L - 1, y * L) for y in range(L)]
    bonds += [((L - 1) * L + x, x) for x in range(L)]
h1 = np.zeros((N, N))
for i, j in bonds:
    h1[i, j] = h1[j, i] = -t
if PERIODIC:
    assert len(set(map(frozenset, bonds))) == len(bonds) == 2 * N and np.all((h1 != 0).sum(axis=1) == 4)
else:
    assert len(set(map(frozenset, bonds))) == len(bonds) == 2 * L * (L - 1)
SYSTEM = "8x8 torus" if PERIODIC else "8x8 open square"

RAMP = ((500, 10), (600, 10), (700, 10), (800, 10), (1024, 20), (1500, 20), (2048, 40))  # job 7317956's
CHI_MAX = int(os.environ["CHI_MAX"]) if os.environ.get("CHI_MAX") else None
if CHI_MAX is not None and (START is not None or SMOKE or CHI_MAX < 100):
    raise SystemExit("CHI_MAX goes with stage 1 (no START), without SMOKE, and is a bond of at least 100")
if START is None:  # stage 1: job 7317956's ramp from the determinant
    if SMOKE:
        bond_dims = [100] * 2 + [200] * 2
    elif CHI_MAX is None:
        bond_dims = [b for b, count in RAMP for _ in range(count)]
    else:  # the ramp cut below CHI_MAX, then 20 half-sweeps at CHI_MAX (CHI_MAX=1024: job 7315173's 60 half-sweeps)
        bond_dims = [b for b, count in RAMP if b < CHI_MAX for _ in range(count)] + [CHI_MAX] * 20
else:  # stage 2: dmrg_trial_8x8_block2.py's warm-start schedule (job 7375017)
    bond_dims = [250] * 2 + [300] * 2 if SMOKE else [2500] * 20 + [3000] * 20 + [3500] * 20 + [4096] * 20
n_sweeps = len(bond_dims)
n_clean = 2 if SMOKE else 10
noises = [1e-5] * (n_sweeps - n_clean) + [0.0] * n_clean
thrds = [1e-9] * n_sweeps

if START is None:
    OUT = Path(os.environ.get("OUT", FOLDER / f"dmrg_chi{bond_dims[-1]}_block2.npz"))
else:
    with np.load(START) as z:  # the bond labels only: one row per state
        start_bond = max(len(z[f"q{i}"]) for i in range(N + 1))
    OUT = Path(os.environ.get("OUT", START.parent / f"dmrg_chi{bond_dims[-1]}_from{start_bond}_block2.npz"))
if OUT.exists() and not SMOKE:
    raise SystemExit(f"{OUT} exists: pass another OUT (this script never overwrites a trial)")
print(f"{SYSTEM}: {len(bonds)} bonds (OBC 112), U = {U:g}, {n_up} up + {n_dn} down; stage {1 if START is None else 2}"
      f"{' from the transposed UHF seed' if TRANSPOSE else ''}"
      f"{' (SMOKE)' if SMOKE else ''}, {n_sweeps} half-sweeps at bonds {sorted(set(bond_dims))}, {N_THREADS} threads; "
      f"out {OUT}", flush=True)


def torus_uhf(n_guesses):
    """The lowest converged, internally stable pyscf UHF of the torus, from the Neel-like guess (seed -1) and n_guesses
    random density matrices (uhf_dmrg_scan.py's np.random.seed(seed); np.random.rand(2, N, N)). Returns the record
    saved as uhf.npz (uhf_dmrg_scan.py's keys, plus every guess's energy, NaN when not converged or not stable)."""
    guesses = []
    found = neel_like_states(h1, (n_up, n_dn))
    if found is not None:
        states = found[1]
        guesses.append((-1, np.stack([np.diag(np.isin(states, pair).astype(float)) for pair in ((1, 3), (2, 3))])))
    for seed in range(n_guesses):
        np.random.seed(seed)
        guesses.append((seed, np.random.rand(2, N, N)))
    start, energies, best = time.perf_counter(), [], None
    for seed, guess in guesses:
        mf, stable = run_uhf(h1, U, (n_up, n_dn), guess)
        ok = bool(mf.converged and stable)
        energies.append(float(mf.e_tot) if ok else np.nan)
        if ok and (best is None or mf.e_tot < best[1].e_tot):
            best = (seed, mf)
    if best is None:
        raise SystemExit("no UHF run converged to a stable solution")
    seed, mf = best
    energies = np.array(energies)
    lowest = []
    for k in np.argsort(np.where(np.isnan(energies), np.inf, energies)):
        if np.isfinite(energies[k]) and all(abs(energies[k] - energies[j]) > 1e-6 for j in lowest):
            lowest.append(int(k))
        if len(lowest) == 5:
            break
    rdm1 = np.asarray(mf.make_rdm1())
    mz = 0.5 * (np.diag(rdm1[0]) - np.diag(rdm1[1]))
    print(f"UHF: {len(guesses)} guesses in {time.perf_counter() - start:.0f} s, {np.isfinite(energies).sum()} converged "
          f"and stable; lowest distinct " + ", ".join(f"{energies[k]:.8f} (seed {guesses[k][0]})" for k in lowest)
          + (f"; Neel guess {energies[0]:.8f}" if found is not None else "")
          + f"; chosen seed {seed}: E_UHF = {mf.e_tot:.8f}, mean |<S^z_i>| = {np.abs(mz).mean():.4f}", flush=True)
    Ca, Cb = (mf.mo_coeff[s][:, mf.mo_occ[s] > 0] for s in (0, 1))
    return dict(seed=int(seed), energy=float(mf.e_tot), Ca=Ca, Cb=Cb, rdm1=rdm1, h1=h1, u=U,
                seeds=np.array([s for s, _ in guesses]), energies=energies)


# ---- the start: the torus UHF determinant (stage 1) or a saved torus trial (stage 2), as sector blocks -------------
uhf_seed, e_uhf, gmps_discarded, e_saved = None, None, None, None
if START is None:
    if UHF_STATE.exists():
        with np.load(UHF_STATE) as z:
            uhf = {k: z[k] for k in z.files}
        print(f"UHF reused from {UHF_STATE}", flush=True)
        if "h1" in uhf and not np.allclose(uhf["h1"], h1):
            print(f"WARNING: that UHF was made for another h1 (not this {SYSTEM})", flush=True)
    elif not PERIODIC:
        raise SystemExit(f"BOUNDARY=open needs a saved UHF: {UHF_STATE} does not exist")
    else:
        uhf = torus_uhf(UHF_GUESSES)
        UHF_STATE.parent.mkdir(parents=True, exist_ok=True)
        tmp = UHF_STATE.with_name(f"{UHF_STATE.stem}.tmp.npz")
        np.savez(tmp, **uhf)
        os.replace(tmp, UHF_STATE)
        print(f"saved {UHF_STATE}", flush=True)
    Ca, Cb = np.asarray(uhf["Ca"]), np.asarray(uhf["Cb"])
    if Ca.shape != (N, n_up) or Cb.shape != (N, n_dn):
        raise SystemExit(f"{UHF_STATE} has orbitals {Ca.shape}, {Cb.shape}: not 8x8 with {n_up} + {n_dn}")
    uhf_seed, e_uhf = int(uhf["seed"]), float(uhf["energy"])
    if TRANSPOSE:  # the determinant turned by the diagonal mirror: site (x, y) gets the amplitudes of site (y, x)
        mirror = np.array([(i % L) * L + i // L for i in range(N)])
        Ca, Cb = Ca[mirror], Cb[mirror]
        print(f"UHF orbitals transposed (x <-> y); E_UHF unchanged ({e_uhf:.8f}: the open square has that symmetry)",
              flush=True)
    gmps = sd_to_gmps(Ca, Cb, chi=CHI_CHANNEL)
    gmps_discarded = float(gmps.discarded)
    sites = [site_blocks(A, ql, qr) for A, ql, qr in zip(gmps.tensors, gmps.charges[:-1], gmps.charges[1:])]
    del gmps
    print(f"UHF seed {uhf_seed} (E_UHF {e_uhf:.8f}) as a GMPS: chi_channel {CHI_CHANNEL}, discarded "
          f"{gmps_discarded:.2e}", flush=True)
else:
    trial = read_trial_file(START)
    if not (np.allclose(trial["h1"], h1) and trial["u"] == U and trial["nelec"] == (n_up, n_dn)):
        raise SystemExit(f"{START} was made for another system (not the {SYSTEM}, U = {U:g}, {n_up} + {n_dn})")
    e_saved = trial["energy"]
    sites = [site_blocks(A, ql, qr) for A, ql, qr in zip(trial["tensors"], trial["charges"][:-1], trial["charges"][1:])]
    del trial  # the dense tensors; the blocks keep the nonzero parts
    print(f"warm start from {START}: bond {start_bond}, saved E = {e_saved:.10f}", flush=True)
prune_sectors(sites)
right_canonicalize(sites)

# ---- block2: the torus Hamiltonian (the OBC script's expression, more bonds) and the state --------------------------
SCRATCH.mkdir(parents=True, exist_ok=True)
driver = DMRGDriver(stack_mem=STACK_GB << 30, scratch=str(SCRATCH), symm_type=SymmetryTypes.SZ, n_threads=N_THREADS)
driver.initialize_system(n_sites=N, n_elec=n_up + n_dn, spin=n_up - n_dn)
hop = np.array([[i, j, j, i] for i, j in bonds]).flatten()  # c+_i c_j and c+_j c_i of every bond
b = driver.expr_builder()
b.add_term("cd", hop, -t)
b.add_term("CD", hop, -t)
b.add_term("cdCD", np.repeat(np.arange(N), 4), U)
mpo = driver.get_mpo(b.finalize(), iprint=2)  # prints the MPO bond (Mmpo) per site: 34 in the middle on OBC
identity = driver.get_identity_mpo()
b2_energy = lambda ket: float(driver.expectation(ket, mpo, ket) / driver.expectation(ket, identity, ket))
ket = to_block2_mps(sites, n_up, n_dn, driver, tag="KET")
del sites
e_b2 = b2_energy(ket)
if START is None:
    print(f"determinant in block2: E = {e_b2:.10f} (E_UHF {e_uhf:.10f}; equal when nothing was discarded)", flush=True)
else:
    print(f"converted to block2: E = {e_b2:.10f} (saved {e_saved:.10f}, difference {e_b2 - e_saved:.1e})", flush=True)
    if abs(e_b2 - e_saved) > 1.0e-8 * abs(e_saved):  # a conversion that changed the state would waste the whole run
        raise SystemExit("the converted MPS does not have the saved energy")

# ---- DMRG: tol=0 runs every half-sweep of the schedule (the OBC runs never reached block2's tolerance either) -------
start = time.perf_counter()
e_dmrg = float(driver.dmrg(mpo, ket, n_sweeps=n_sweeps, bond_dims=bond_dims, noises=noises, thrds=thrds, cutoff=0,
                           tol=0, iprint=2))
dmrg_seconds = time.perf_counter() - start
sweep_bond_dims, sweep_discarded, sweep_energies = driver.get_dmrg_results()
sweep_bond_dims = [int(x) for x in np.ravel(sweep_bond_dims)]
sweep_discarded = [float(x) for x in np.ravel(sweep_discarded)]
sweep_energies = [float(np.ravel(e)[0]) for e in sweep_energies]
e_var = b2_energy(ket)
print(f"block2 DMRG: {dmrg_seconds:.0f} s ({dmrg_seconds / 3600:.2f} h), last half-sweep E = {e_dmrg:.10f}, "
      f"variational E = {e_var:.10f}", flush=True)
if len(sweep_energies) == n_sweeps and len(sweep_discarded) == n_sweeps:
    for bond in dict.fromkeys(bond_dims):  # each bond's last half-sweep, the OBC table's columns
        k = max(k for k, m in enumerate(bond_dims) if m == bond)
        print(f"  bond {bond:5d}: E = {sweep_energies[k]:.10f}, discarded {sweep_discarded[k]:.2e}", flush=True)
state_dir = OUT.with_name(OUT.stem + "_mps")
save_state(driver, SCRATCH, ket, state_dir)  # block2's files (dmrg_continue.py's format): survives a failure below

# ---- npdm, conversion to trot's tensors, the trial file and the _szsz.npz (the OBC files' keys) ---------------------
nelec = (n_up, n_dn)
start = time.perf_counter()
expectations = measure_expectations(driver, ket, "one_body", nelec)  # <c+_i c_j> per spin (normalised), densities
# <S^z_i S^z_j> from <n_i,s n_j,s'> (mask [0, 0, 1, 1]: the (N, N) array with the diagonal), <S^x_i S^x_j> =
# (<S^+_i S^-_j> + <S^-_i S^+_j>) / 4, as dmrg_trial_8x8_block2.py
nn = np.array(driver.get_npdm(ket, npdm_expr=["cdcd", "cdCD", "CDcd", "CDCD"], mask=[0, 0, 1, 1], iprint=1))
pm = np.array(driver.get_npdm(ket, npdm_expr=["cDCd", "CdcD"], mask=[0, 0, 1, 1], iprint=1))
C = 0.25 * (nn[0] - nn[1] - nn[2] + nn[3])
C_x = 0.25 * (pm[0] + pm[1])
npdm_seconds = time.perf_counter() - start
n_a, n_b = np.diag(nn[0]), np.diag(nn[3])
sum_rule_nn = max(np.abs(nn[0].sum(1) - n_up * n_a).max(), np.abs(nn[1].sum(1) - n_dn * n_a).max(),
                  np.abs(nn[2].sum(1) - n_up * n_b).max(), np.abs(nn[3].sum(1) - n_dn * n_b).max())
s2 = float(C.sum() + 2.0 * C_x.sum())  # sum_ij <S_i . S_j>, with <S^y_i S^y_j> = <S^x_i S^x_j> at fixed S_z
print(f"get_npdm in {npdm_seconds:.0f} s; sum rule sum_ij C_ij = {C.sum():.2e} (0 for S_z = 0), "
      f"sum_j <n_i n_j> = N <n_i> to {sum_rule_nn:.1e}, N_up {n_a.sum():.10f}, N_dn {n_b.sum():.10f}; <S^2> = {s2:.6f}",
      flush=True)
expectations.update(szsz=C, spsm=pm[0])

tensors, labels = from_block2_mps(driver, ket)
try:
    check_conversion(tensors, expectations, N)  # densities and hops of the tensors against block2's npdm
    checked = True
except SystemExit as failure:  # keep the expensive state, under a name nobody loads by accident
    print(f"WARNING: {failure}; saving as _UNCHECKED", flush=True)
    checked = False
    OUT = OUT.with_name(OUT.stem + "_UNCHECKED.npz")
rdm1 = np.stack([expectations["one_body"][0].T, expectations["one_body"][1].T]).real
meta = dict(code="block2 SZ DMRG (slurm/dmrg_trial_8x8_block2_pbc.py)",
            boundary=("periodic in x and y (8x8 torus)" if PERIODIC else "open (8x8 square)")
            + ", row-major sites y * L + x", uhf_transposed=TRANSPOSE, stage=1 if START is None else 2,
            bond_dims=bond_dims, noises=noises, sweep_bond_dims=sweep_bond_dims, sweep_discarded=sweep_discarded,
            sweep_energies=sweep_energies, energy_last_sweep=e_dmrg, dmrg_seconds=dmrg_seconds, threads=N_THREADS,
            start_energy_block2=e_b2, start_file=None if START is None else str(START), start_energy=e_saved,
            uhf_state=None if START is not None else str(UHF_STATE), uhf_seed=uhf_seed, uhf_energy=e_uhf,
            chi_channel=CHI_CHANNEL, gmps_discarded=gmps_discarded, spin_square=s2, conversion_checked=checked,
            block2_state=str(state_dir), sz_bond_max=int(max(A.shape[2] for A in tensors)))
save_trial_file(OUT, tensors, labels, h1=h1, u=U, nelec=nelec, rdm1=rdm1, energy=e_var, meta=meta,
                expectations=expectations)
print(f"saved {OUT}", flush=True)
del tensors
driver.finalize()
shutil.rmtree(SCRATCH, ignore_errors=True)

out = OUT.with_name(f"{OUT.stem}_szsz.npz")  # the format of the OBC _szsz.npz files
np.savez(out, C=C, C_x=C_x, nn=nn, s2=s2, energy=e_var, h1=h1, u=U, nelec=np.array(nelec), sum_rule=C.sum(),
         trial_file=str(OUT), npdm_seconds=npdm_seconds)
print(f"saved {out}", flush=True)
print(f"SUMMARY {SYSTEM} stage {1 if START is None else 2}{' (transposed seed)' if TRANSPOSE else ''}: "
      f"{n_sweeps} half-sweeps in {dmrg_seconds:.0f} s "
      f"({dmrg_seconds / 3600:.2f} h, {N_THREADS} threads); last half-sweep E = {e_dmrg:.10f} (discarded "
      f"{sweep_discarded[-1] if sweep_discarded else float('nan'):.2e}); variational E = {e_var:.10f} "
      f"({e_var / N:.8f} per site)", flush=True)
