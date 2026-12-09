"""A well-converged bond-1024 trial of the doped 6x6 Hubbard model on the torus: block2 SZ DMRG with periodic boundaries
in x and y, t = 1, U = 8, 16 up + 16 down (the doped 6x6 of ex_6x6_doped_diag.py, which runs MPS-CPMC with it:
--boundary periodic --trial-file <this file>). The scaled-down twin of dmrg_trial_8x8_block2_pbc.py.

Sites are row-major (y * L + x), as in the OBC 6x6 trials. The torus adds 12 wrap bonds to the OBC's 60: (y, 5)-(y, 0),
5 sites apart on the chain, and (5, x)-(0, x), 30 apart. The MPO bond about doubles (get_mpo prints Mmpo per site).

Phases (block2 logs every half-sweep's E, discarded weight and time, iprint=2):
  0. The start: the lowest converged, internally stable pyscf UHF of the torus, from the Neel-like guess and
     UHF_GUESSES random ones (as dmrg_trial_8x8_block2_pbc.py), saved as uhf.npz (reused if it is there, or the file
     UHF_STATE names); the determinant as a GMPS at chi_channel 16.
  1. The ramp of the OBC 6x6 job 7359654 (dmrg_trial_6x6_block2_colmajor.py: 64 Ice Lake threads, from the OBC UHF
     seed at chi_channel 16, noise 1e-5, Davidson 1e-9): 512 x 6 + 1024 x 6 half-sweeps, so these 12 compare one to
     one with it (the log prints both side by side; the times are in the "Time elapsed" lines). OBC 7359654:
         512:  17-18 s per half-sweep, E -22.5171 after 6 (DW 7.8e-4)
        1024:  77-91 s per half-sweep, E -22.8826 after 6 (DW 5.4e-4), still falling by 3e-3 per half-sweep
  2. NOISY (default 30) more half-sweeps at 1024 with noise NOISE (1e-5), in calls of 10.
  3. Noiseless full sweeps (2 half-sweeps per call) until one changes E by less than TOL (default 1e-5), at most
     MAX_NOISELESS (default 40) half-sweeps. Full sweeps, not block2's tol on consecutive half-sweeps: at a fixed bond
     the 2D energy alternates between the two directions (the OBC pyblock3 run 7304612 at 1024: dE 1e-4, 6e-4, 4e-5,
     3e-4, 3e-5, ...), so one quiet half-sweep says little.
The state is saved after every call: block2's files in <OUT>_mps/ (dmrg_continue.py's checkpoint format) and the record
in <OUT>_mps.json (each call's phase, bonds, noises, energies, discarded weights and seconds). A resubmitted job resumes
after the last saved call. After the DMRG: the npdm (<c+ c>, <S^z S^z>, <S^+ S^->), the conversion to trot's tensors
(checked against the npdm; on failure the file is saved as _UNCHECKED), the trial file (trial_files format, the record in
its meta) and <OUT>_szsz.npz (the OBC files' keys). The log ends with a SUMMARY line, CONVERGED or NOT CONVERGED.

Output: /mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_6x6_U8_pbc/state_00/dmrg_chi1024_block2.npz. With START=<a trial file
of this torus>: phases 2 and 3 only, from that file (checked against this torus and its saved energy), into
dmrg_chi1024_from<bond>_block2.npz next to it (more sweeps after a run that ended NOT CONVERGED). An existing OUT is
never overwritten.
SMOKE=1 runs the whole path in a few minutes at bonds 100 and 200 (4 random UHF guesses, NOISY 2, at most 4 noiseless
half-sweeps, TOL 1e-2) into .../uhf_dmrg_6x6_U8_pbc/smoke/, from scratch every time.

Cost (estimate): a torus half-sweep ~1.2-1.9x the OBC one (the 8x8 torus job 7531963 at bond 500: 1.2x the wall time,
1.93x the flops), so ~95-150 s at 1024 on 64 threads; at most 6 + 6 + 30 + 40 half-sweeps, the environments rebuilt at
every call, the UHF scan and the npdm: ~2-3.5 h -> 8 h limit. Memory: a few GB of state at 1024 plus block2's stack
(STACK_GB 32) -> 96G.

Environment: START, UHF_STATE, UHF_GUESSES (200), BOND (1024), NOISY (30), NOISE (1e-5), TOL (1e-5), MAX_NOISELESS (40),
OUT, SMOKE, STACK_GB, B2_SCRATCH/TMPDIR, OMP_NUM_THREADS. Runs in ~/.trot312_block2 (block2, pyblock3, pyscf):

    cd /mnt/home/fnappi/trot_mps/trot/gmps
    sbatch -J b2_6x6_pbc_chi1024 -o "slurm/%x-%j.out" -p genx -C "icelake&rocky9" --cpus-per-task=64 --mem=96G \\
        --time=08:00:00 \\
        --export=ALL,TARGET=slurm/dmrg_trial_6x6_block2_pbc.py,PYTHON=$HOME/.trot312_block2/bin/python,STACK_GB=32 \\
        run_mps_sweep.sh
"""

from trot.config import configure_once

configure_once()  # float64, before jax/pyblock3

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

from trot.gmps.block2_tools import from_block2_mps, prune_sectors, right_canonicalize, site_blocks, to_block2_mps
from trot.gmps.dmrg import neel_like_states
from trot.gmps.hofstadter.hofstadter_cylinder_trial import (
    check_conversion,
    load_saved_mps,
    measure_expectations,
    save_state,
)
from trot.gmps.trial_files import read_trial_file, save_trial_file
from trot.gmps.uhf_dmrg_scan import run_uhf
from trot.gmps.utils import sd_to_gmps

L = 6
N = L * L
t = 1.0
U = 8.0
n_up = n_dn = 16
CHI_CHANNEL = 16  # GMPS bond per spin of the determinant, as the OBC seed of job 7359654
SMOKE = os.environ.get("SMOKE") == "1"
START = Path(os.environ["START"]) if os.environ.get("START") else None
BOND = 200 if SMOKE else int(os.environ.get("BOND", 1024))
NOISY = 2 if SMOKE else int(os.environ.get("NOISY", 30))
NOISE = float(os.environ.get("NOISE", 1e-5))
TOL = 1e-2 if SMOKE else float(os.environ.get("TOL", 1e-5))
MAX_NOISELESS = 4 if SMOKE else 2 * -(-int(os.environ.get("MAX_NOISELESS", 40)) // 2)  # whole sweeps
RAMP = [100] * 2 + [200] * 2 if SMOKE else [BOND // 2] * 6 + [BOND] * 6  # 7359654's first 12 half-sweeps
THRD = 1e-9  # Davidson threshold (squared residual) of every half-sweep, as the OBC runs
N_THREADS = int(os.environ.get("OMP_NUM_THREADS", 4))
STACK_GB = int(os.environ.get("STACK_GB", 32))
SCRATCH = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp") / f"block2_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
FOLDER = Path("/mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_6x6_U8_pbc") / ("smoke" if SMOKE else "state_00")
UHF_STATE = Path(os.environ.get("UHF_STATE", FOLDER / "uhf.npz"))
UHF_GUESSES = 4 if SMOKE else int(os.environ.get("UHF_GUESSES", 200))

# OBC job 7359654's first 12 half-sweeps (512 x 6, 1024 x 6): E and discarded weight at the end of each
OBC_RAMP = [(-21.5511250053, 1.96e-5), (-22.2249007114, 2.60e-4), (-22.3922232625, 5.12e-4), (-22.4480744565, 7.39e-4),
            (-22.4852394015, 7.98e-4), (-22.5170570662, 7.82e-4), (-22.7844392316, 1.24e-4), (-22.8444752907, 3.29e-4),
            (-22.8666252387, 4.23e-4), (-22.8744536187, 4.87e-4), (-22.8797923413, 5.10e-4), (-22.8826356805, 5.40e-4)]

# the torus, row-major sites y * L + x: the OBC bonds of dmrg_trial_6x6_block2.py, then the x-wrap and y-wrap bonds
bonds = [(y * L + x, y * L + x + 1) for y in range(L) for x in range(L - 1)]
bonds += [(y * L + x, (y + 1) * L + x) for y in range(L - 1) for x in range(L)]
bonds += [(y * L + L - 1, y * L) for y in range(L)]
bonds += [((L - 1) * L + x, x) for x in range(L)]
h1 = np.zeros((N, N))
for i, j in bonds:
    h1[i, j] = h1[j, i] = -t
assert len(set(map(frozenset, bonds))) == len(bonds) == 2 * N and np.all((h1 != 0).sum(axis=1) == 4)

if START is None:
    OUT = Path(os.environ.get("OUT", FOLDER / f"dmrg_chi{BOND}_block2.npz"))
else:
    with np.load(START) as z:  # the bond labels only: one row per state
        start_bond = max(len(z[f"q{i}"]) for i in range(N + 1))
    OUT = Path(os.environ.get("OUT", START.parent / f"dmrg_chi{BOND}_from{start_bond}_block2.npz"))
STATE_DIR = OUT.with_name(OUT.stem + "_mps")
RECORD_FILE = OUT.with_name(OUT.stem + "_mps.json")
if OUT.exists() and not SMOKE:
    raise SystemExit(f"{OUT} exists: pass another OUT (this script never overwrites a trial)")
if SMOKE:  # from scratch every time
    shutil.rmtree(STATE_DIR, ignore_errors=True)
    RECORD_FILE.unlink(missing_ok=True)
print(f"6x6 torus: {len(bonds)} bonds (OBC 60), U = {U:g}, {n_up} up + {n_dn} down{' (SMOKE)' if SMOKE else ''}; "
      f"{'ramp ' + str(sorted(set(RAMP))) + ', then ' if START is None else 'from ' + str(START) + ', '}"
      f"bond {BOND}: {NOISY} noisy half-sweeps (noise {NOISE:g}), noiseless full sweeps until |dE| < {TOL:g} (at most "
      f"{MAX_NOISELESS} half-sweeps); {N_THREADS} threads; out {OUT}", flush=True)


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


def start_sites():
    """The start as sector blocks, right-canonical, and its record: the torus UHF determinant (no START) or the START
    trial (checked against this torus)."""
    if START is None:
        if UHF_STATE.exists():
            with np.load(UHF_STATE) as z:
                uhf = {k: z[k] for k in z.files}
            print(f"UHF reused from {UHF_STATE}", flush=True)
            if "h1" not in uhf or not np.allclose(uhf["h1"], h1):
                raise SystemExit(f"{UHF_STATE} was not made for this torus (no h1, or another one)")
        else:
            uhf = torus_uhf(UHF_GUESSES)
            UHF_STATE.parent.mkdir(parents=True, exist_ok=True)
            tmp = UHF_STATE.with_name(f"{UHF_STATE.stem}.tmp.npz")
            np.savez(tmp, **uhf)
            os.replace(tmp, UHF_STATE)
            print(f"saved {UHF_STATE}", flush=True)
        Ca, Cb = np.asarray(uhf["Ca"]), np.asarray(uhf["Cb"])
        if Ca.shape != (N, n_up) or Cb.shape != (N, n_dn):
            raise SystemExit(f"{UHF_STATE} has orbitals {Ca.shape}, {Cb.shape}: not 6x6 with {n_up} + {n_dn}")
        gmps = sd_to_gmps(Ca, Cb, chi=CHI_CHANNEL)
        start = dict(kind="uhf", uhf_state=str(UHF_STATE), uhf_seed=int(uhf["seed"]), uhf_energy=float(uhf["energy"]),
                     chi_channel=CHI_CHANNEL, gmps_discarded=float(gmps.discarded))
        sites = [site_blocks(A, ql, qr) for A, ql, qr in zip(gmps.tensors, gmps.charges[:-1], gmps.charges[1:])]
        del gmps
        print(f"UHF seed {start['uhf_seed']} (E_UHF {start['uhf_energy']:.8f}) as a GMPS: chi_channel {CHI_CHANNEL}, "
              f"discarded {start['gmps_discarded']:.2e}", flush=True)
    else:
        trial = read_trial_file(START)
        if not (np.allclose(trial["h1"], h1) and trial["u"] == U and trial["nelec"] == (n_up, n_dn)):
            raise SystemExit(f"{START} was made for another system (not the 6x6 torus, U = {U:g}, {n_up} + {n_dn})")
        start = dict(kind="file", file=str(START), bond=int(start_bond), energy=float(trial["energy"]))
        sites = [site_blocks(A, ql, qr) for A, ql, qr in zip(trial["tensors"], trial["charges"][:-1],
                                                            trial["charges"][1:])]
        del trial  # the dense tensors; the blocks keep the nonzero parts
        print(f"warm start from {START}: bond {start_bond}, saved E = {start['energy']:.10f}", flush=True)
    prune_sectors(sites)
    right_canonicalize(sites)
    return sites, start


def write_record():
    tmp = RECORD_FILE.with_name(RECORD_FILE.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    os.replace(tmp, RECORD_FILE)


def run_call(phase, bond_dims, noises):
    """One block2 DMRG call (tol 0: every half-sweep runs), then the checkpoint: the state to STATE_DIR (block2's
    files), the call to the record. Returns the call's entry."""
    count = len(bond_dims)
    start = time.perf_counter()
    driver.dmrg(mpo, ket, n_sweeps=count, bond_dims=list(bond_dims), noises=list(noises), thrds=[THRD] * count,
                cutoff=0, tol=0, iprint=2)
    seconds = time.perf_counter() - start
    _, discarded, energies = driver.get_dmrg_results()
    entry = dict(phase=phase, bond_dims=[int(m) for m in bond_dims], noises=[float(x) for x in noises],
                 energies=[float(np.ravel(e)[0]) for e in energies], discarded=[float(x) for x in np.ravel(discarded)],
                 seconds=seconds)
    save_state(driver, SCRATCH, ket, STATE_DIR)
    record["calls"].append(entry)
    write_record()
    print(f"[{phase}] {count} half-sweeps at bond {bond_dims[-1]} in {seconds:.0f} s ({seconds / count:.0f} s each, "
          f"environments included): E = {entry['energies'][-1]:.10f}, discarded {entry['discarded'][-1]:.2e}",
          flush=True)
    return entry


def done(phase):
    return sum(len(c["bond_dims"]) for c in record["calls"] if c["phase"] == phase)


# ---- block2: the torus Hamiltonian (the OBC scripts' expression, more bonds) ---------------------------------------
SCRATCH.mkdir(parents=True, exist_ok=True)
driver = DMRGDriver(stack_mem=STACK_GB << 30, scratch=str(SCRATCH), symm_type=SymmetryTypes.SZ, n_threads=N_THREADS)
driver.initialize_system(n_sites=N, n_elec=n_up + n_dn, spin=n_up - n_dn)
hop = np.array([[i, j, j, i] for i, j in bonds]).flatten()  # c+_i c_j and c+_j c_i of every bond
b = driver.expr_builder()
b.add_term("cd", hop, -t)
b.add_term("CD", hop, -t)
b.add_term("cdCD", np.repeat(np.arange(N), 4), U)
mpo = driver.get_mpo(b.finalize(), iprint=2)  # prints the MPO bond (Mmpo) per site
identity = driver.get_identity_mpo()
b2_energy = lambda ket: float(driver.expectation(ket, mpo, ket) / driver.expectation(ket, identity, ket))

# ---- the state: the last checkpoint, or the start (UHF determinant or START) converted to block2 -------------------
if RECORD_FILE.exists() and STATE_DIR.exists():
    record = json.loads(RECORD_FILE.read_text())
    ket = load_saved_mps(driver, SCRATCH, STATE_DIR)
    print(f"resumed from {STATE_DIR} after {sum(len(c['bond_dims']) for c in record['calls'])} half-sweeps: "
          f"E = {record['calls'][-1]['energies'][-1]:.10f} (block2: {b2_energy(ket):.10f})", flush=True)
else:
    sites, start = start_sites()
    ket = to_block2_mps(sites, n_up, n_dn, driver, tag="KET")
    del sites
    start["energy_block2"] = e_b2 = b2_energy(ket)
    if START is None:
        print(f"determinant in block2: E = {e_b2:.10f} (E_UHF {start['uhf_energy']:.10f}; equal when nothing was "
              f"discarded)", flush=True)
    else:
        print(f"converted to block2: E = {e_b2:.10f} (saved {start['energy']:.10f}, difference "
              f"{e_b2 - start['energy']:.1e})", flush=True)
        if abs(e_b2 - start["energy"]) > 1.0e-8 * abs(start["energy"]):  # a changed state would waste the run
            raise SystemExit("the converted MPS does not have the saved energy")
    record = dict(start=start, bond=BOND, noise=NOISE, tol=TOL, calls=[])

# ---- DMRG: the ramp (no START), noisy half-sweeps at BOND, noiseless full sweeps until |dE| < TOL --------------------
if START is None and not done("ramp"):
    run_call("ramp", RAMP, [NOISE] * len(RAMP))
    ramp = record["calls"][0]
    if not SMOKE and BOND == 1024 and len(ramp["energies"]) == len(OBC_RAMP):
        print("ramp against the OBC job 7359654 (another Hamiltonian: compare the discarded weights; the times are in "
              "the Time elapsed lines of both logs)", flush=True)
        for k, (m, e, dw, (e_obc, dw_obc)) in enumerate(zip(ramp["bond_dims"], ramp["energies"], ramp["discarded"],
                                                            OBC_RAMP)):
            print(f"  half-sweep {k + 1:2d} bond {m:4d}: torus E = {e:.10f} DW {dw:.2e} | OBC E = {e_obc:.10f} DW "
                  f"{dw_obc:.2e}", flush=True)
while done("noisy") < NOISY:
    count = min(10, NOISY - done("noisy"))
    run_call("noisy", [BOND] * count, [NOISE] * count)
calls = record["calls"]
converged = bool(calls and calls[-1].get("converged", False))
previous = calls[-1]["energies"][-1] if calls else record["start"]["energy_block2"]
while done("noiseless") < MAX_NOISELESS and not converged:
    entry = run_call("noiseless", [BOND] * 2, [0.0] * 2)
    entry["change"] = abs(entry["energies"][-1] - previous)
    entry["converged"] = converged = entry["change"] < TOL
    write_record()
    print(f"  full sweep: |dE| = {entry['change']:.2e} ({'below' if converged else 'above'} TOL {TOL:g})", flush=True)
    previous = entry["energies"][-1]

calls = record["calls"]
sweep_bond_dims = [m for c in calls for m in c["bond_dims"]]
sweep_noises = [x for c in calls for x in c["noises"]]
sweep_energies = [e for c in calls for e in c["energies"]]
sweep_discarded = [x for c in calls for x in c["discarded"]]
dmrg_seconds = sum(c["seconds"] for c in calls)
e_last = sweep_energies[-1]
last_change = next((c["change"] for c in reversed(calls) if "change" in c), None)
e_var = b2_energy(ket)
verdict = "CONVERGED" if converged else "NOT CONVERGED"
print(f"block2 DMRG {verdict} at bond {BOND}: {len(sweep_energies)} half-sweeps in {dmrg_seconds:.0f} s "
      f"({dmrg_seconds / 3600:.2f} h); last half-sweep E = {e_last:.10f}, last full-sweep |dE| = "
      f"{last_change if last_change is not None else float('nan'):.2e}; variational E = {e_var:.10f}", flush=True)
for phase in ("ramp", "noisy", "noiseless"):
    mine = [c for c in calls if c["phase"] == phase]
    if mine:
        count, seconds = sum(len(c["bond_dims"]) for c in mine), sum(c["seconds"] for c in mine)
        print(f"  {phase:9s}: {count:3d} half-sweeps, {seconds / count:6.0f} s each (environments included); last "
              f"E = {mine[-1]['energies'][-1]:.10f}, discarded {mine[-1]['discarded'][-1]:.2e}", flush=True)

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
except SystemExit as failure:  # keep the state, under a name nobody loads by accident
    print(f"WARNING: {failure}; saving as _UNCHECKED", flush=True)
    checked = False
    OUT = OUT.with_name(OUT.stem + "_UNCHECKED.npz")
rdm1 = np.stack([expectations["one_body"][0].T, expectations["one_body"][1].T]).real
meta = dict(code="block2 SZ DMRG (slurm/dmrg_trial_6x6_block2_pbc.py)",
            boundary="periodic in x and y (6x6 torus), row-major sites y * L + x", bond=BOND, converged=converged,
            tol=TOL, last_full_sweep_change=last_change, noise=NOISE, noisy=NOISY, max_noiseless=MAX_NOISELESS,
            start=record["start"], bond_dims=sweep_bond_dims, noises=sweep_noises, sweep_energies=sweep_energies,
            sweep_discarded=sweep_discarded, energy_last_sweep=e_last, dmrg_seconds=dmrg_seconds, threads=N_THREADS,
            spin_square=s2, conversion_checked=checked, block2_state=str(STATE_DIR), record=str(RECORD_FILE),
            sz_bond_max=int(max(A.shape[2] for A in tensors)))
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
print(f"SUMMARY 6x6 torus bond {BOND}: {verdict} (last full-sweep |dE| "
      f"{last_change if last_change is not None else float('nan'):.2e}, TOL {TOL:g}); {len(sweep_energies)} half-sweeps "
      f"in {dmrg_seconds:.0f} s ({dmrg_seconds / 3600:.2f} h, {N_THREADS} threads); last half-sweep E = {e_last:.10f} "
      f"(discarded {sweep_discarded[-1]:.2e}); variational E = {e_var:.10f} ({e_var / N:.8f} per site)", flush=True)
