# L = 100 Hubbard chain: CPMC with a 90°-rotated MPS trial, compared with the unrotated trial

Runs from 2026-09-28 to 2026-10-03 on rusty (whole A100-SXM4-80GB cards). Report written 2026-10-04.
Every number below is taken from the run logs and block logs listed in [Appendix A](#appendix-a-logs). The
analysis script that produced the tables is in [§8.4](#84-analysis-script).

## Summary

- **Four production runs used the 90°-rotated DMRG trial without S_z labels**, at χ_T = 8 and 16. Each χ_T
  was run twice, with the walker plan and the walker start taken from natural orbitals of the trial's 1-RDM
  **after** or **before** the rotation. All four finished cleanly: no outlier blocks, no population collapse.
- **Before and after converge to the same energy.**
  - T8: the "before" run gives −30.1418(29). The "after" run's last quarter is −30.147.
  - T16: the "before" run gives −32.4057(5). The "after" run's last quarter is −32.406.

  The "after" runs' full means differ only because they were still equilibrating during sampling.
- **Natural orbitals from before the rotation are the better choice.**
  - Each block is 1.4–1.9× cheaper.
  - The run equilibrates within the 200 equilibration blocks.
  - The walkers barely touch the node: 10–53 node encounters per run, against 1231–9557 for "after".

  The "after" start determinant is nearly orthogonal to the rotated trial (overlap −2.7e-23 at T8).
- **The rotation does not lower the CPMC energy.**
  - T16: the rotated runs give −32.406 to −32.409. The unrotated run gave −32.406(3), but it was not
    equilibrated.
  - T8: the rotated runs are about 0.1 higher than the unrotated run (−30.14 against −30.243(5)).

  The DMRG reference (χ = 200) is −32.5458.
- **The rotation does reduce the noise at T16.** Noise per unit imaginary time drops 1.5–1.9×, which is
  2.3–3.7× less variance. At equal dt that makes the rotated runs about 1.7–2× more statistically efficient
  per GPU hour. At T8 only the "after" plan reduces the noise.
- **Caveats.**
  - The unrotated runs used dt = 0.01 and only 60 equilibration blocks.
  - No run reached a blocking plateau, so every quoted error is a lower bound.
  - An unrotated reference at dt = 0.005 with the same settings is still missing ([§9](#9-next-steps)).

## 1. System, trials and common settings

| | |
|---|---|
| Hamiltonian | open Hubbard chain, L = 100, t = 1, U = 8, half filling (N↑, N↓) = (50, 50) ([`hopping_matrix`](../mps_cpmc_gpu.py)) |
| Reference energy | DMRG χ = 200, 30 sweeps: **−32.545775** ([`dmrg_reference.py`](../dmrg_reference.py); also printed by [`trial_spin_check.py`](../trial_spin_check.py)) |
| Trials | pyblock3 DMRG with SZ symmetry (U(1)×U(1): N and S_z), 30 sweeps. Cached in `trot/gmps/trial_cache/L100_n50-50_t1_U8_chi{8,16,32}_sw30_seed0.npz` |
| Walkers | 400 Slater determinants. Each spin channel is converted to an MPS with bond dimension χ_w = 32 per channel, using the adaptive orbital plan with kept counts frozen on a reference determinant |
| CPMC | 20 steps per block, weight floor 1e-8, population control as in trot, seed 1234, mixed-estimator energy, blocking analysis ([`trot.stat_utils`](../../stat_utils.py)) |
| Engine | [`mps_cpmc_gpu.py`](../mps_cpmc_gpu.py) with the device kernels in [`gpu.py`](../gpu.py), driven by [`run_mps_sweep_gpu.py`](../run_mps_sweep_gpu.py) |

DMRG trial energies:

| χ_T | Davidson | ⟨T\|H\|T⟩ | gap to reference |
|---|---|---|---|
| 8 | −29.971545 | −29.970996 | 2.57 |
| 16 | −32.364238 | −32.364090 | 0.18 |
| 32 | — | −32.536555 | 0.009 |

The χ_T = 8 DMRG is stuck in a poor state: −0.300 per site, against about −0.321 expected from L = 32–48. Its
CPMC energies are dominated by that trial.

## 2. The rotated trial

The SZ DMRG trial is spin contaminated. [`trial_spin_check.py`](../trial_spin_check.py) (jobs 7144822–24)
measures its spin content:

| χ_T | ⟨S²⟩ | singlet weight w₀ | E(trial) | E(singlet-projected) | E(90°, projected onto S_z = 0) | sector weight at 90° | singlet fraction after 90° |
|---|---|---|---|---|---|---|---|
| 8 | 10.342 | 0.0883 | −29.97100 | −29.98015 | −29.97598 | 0.173475 | 0.509 |
| 16 | 2.723 | 0.2737 | −32.36409 | −32.37320 | −32.36982 | 0.330270 | 0.829 |
| 32 | 0.398 | 0.8027 | −32.53656 | −32.54161 | −32.54150 | — | 0.9998 |

**The rotation.** R(β) = exp(−iβS^y) is applied on every site by
[`trot.trial.mps.rotate_spin`](../../trial/mps.py) with `spin_rotation_y(90)`. Projected onto the walkers'
S_z = 0 sector, a rotation by β multiplies the spin-S part of the trial by the Legendre polynomial P_S(cos β).
At 90° that removes every odd-S component. The theory is in [`spin_projection.tex`](spin_projection.tex).

The rotated trial can be used in two equivalent ways:

| | A: projected ([`make_mps_trial`](../../trial/mps.py)) | B: as it is, no S_z labels ([`RotatedMpsTrial`](../../trial/mps_rotation.py)) |
|---|---|---|
| trial | rotated, then projected exactly onto (50, 50) | rotated tensors unchanged; nothing is projected |
| bond labels | (N↑, N↓) | particle number N only, read off the tensors ([`gpu.number_labels`](../gpu.py)) |
| trial bonds, χ_T = 8 / 16 | 162 / 226 | 8 / 16 |
| H\|trial⟩ bonds, χ_T = 8 / 16 | 681 / 895 | 38 / 78 |
| overlaps | ⟨PT\|φ⟩ | √w · ⟨PT\|φ⟩ (walkers sit in one S_z sector) |
| local energies, CPMC trajectory | identical | identical |

Method B pairs each walker label (N↑, N↓) with the trial's N = N↑ + N↓ block. The walker's two spin channels
stay separate, so no d = 4 walker is ever formed. Overlaps, energies and three CPMC steps agree between A and B
to 1e-9; see [§7](#7-validation). All production runs used B (`--rotated-trial as_is`).

**Where the walker plan and start come from** (`--natural-rdm1`, [`Config.natural_rdm1`](../mps_cpmc_gpu.py)).
The plan reference determinant, the per-channel bond plans and the walkers' starting determinant are all the
top-N natural orbitals of one 1-RDM:

| | after (default) | before |
|---|---|---|
| 1-RDM | the rotated trial's: (ρ↑ + ρ↓)/2 at 90°, i.e. spin-averaged | the DMRG trial's own |
| natural-orbital gap, T8 / T16 | 0.014 / 0.016 | 0.142 / 0.158 |
| orbital-plan gates, T8 / T16 | 841 / 852 | 511 / 579 (the same as β = 0) |
| reference truncation at χ_w = 32, T8 / T16 | 2.1e-6 / 3.6e-6 | 2.3e-15 / 1.7e-11 |

## 3. All L = 100 runs

The error is the blocking SE* (a lower bound: no run reached a plateau). The time is the wall time of the
Slurm job.

| # | job | trial | walker plan & start | dt | eql + blocks | E (SE*) | wall | s / block |
|---|---|---|---|---|---|---|---|---|
| U1 | 7131566 | T8 unrotated | natural (DMRG trial) | 0.01 | 60 + 200 | −30.2430 (46) | 0:59 | 10.4 |
| U2 | 7131567 | T16 unrotated | natural (DMRG trial) | 0.01 | 60 + 200 | −32.4063 (30) | 1:24 | 15.3 |
| U3 | 7131568 | T32 unrotated | natural (DMRG trial) | 0.01 | 60 + 200 | −32.5405 (2) | 1:33 | 18.2 |
| U4 | 7134170 | T8 unrotated | natural (DMRG trial) | 0.05 | 60 + 200 | −30.2846 (111) | 0:59 | 11.4 |
| U5 | 7134171 | T16 unrotated | natural (DMRG trial) | 0.05 | 60 + 200 | −32.4606 (49) | 1:20 | 15.8 |
| O1 | 7154096 | T8 rotated 90°, A (old trot-native script) | pyscf UHF (walker bonds ≤ 8 per channel) | 0.005 | 200 + 400 | −30.1885 (13) | 0:55 | 3.1 |
| O2 | 7154097 | T16 rotated 90°, A (old trot-native script) | pyscf UHF (walker bonds ≤ 8 per channel) | 0.005 | 200 + 400 | −32.4091 (9) | 1:02 | 3.2 |
| R1 | 7161618 | T8 rotated 90°, B | after the rotation | 0.005 | 200 + 400 | −30.1292 (31) | 4:17 | 24.3 |
| R2 | 7161622 | T8 rotated 90°, B | before the rotation | 0.005 | 200 + 400 | −30.1418 (29) | 2:19 | 12.7 |
| R3 | 7161619 | T16 rotated 90°, B | after the rotation | 0.005 | 200 + 400 | −32.4076 (4) | 4:51 | 27.8 |
| R4 | 7161624 | T16 rotated 90°, B | before the rotation | 0.005 | 200 + 400 | −32.4057 (5) | 3:36 | 20.1 |

All runs except O1 and O2 used χ_w = 32 per channel and the same engine. O1 and O2 used a pyscf UHF determinant
as the plan reference. That froze the walker bonds at ≤ 8 per channel (64 combined), so they ran at about 3 s per
block (4–9× faster than R1–R4), with a different and larger walker truncation. They are not a clean χ_w = 32
comparison. Their errors are Gamma-method SEs (the script's default); their blocking SEs are similar.

## 4. Rotated runs: natural orbitals before vs after the rotation

Each sampling quarter is 100 blocks, i.e. 10 τ.

| run | start overlap | weighted mean of each sampling quarter | E (SE*) | node encounters: block 0 / equilibration / sampling | s / block |
|---|---|---|---|---|---|
| R1 T8 after | −2.7e-23 | −30.1165, −30.1214, −30.1317, **−30.1470** | −30.1292 (31) | 6655 / 1032 / 1870 | 24.3 |
| R2 T8 before | 2.0e-7 | −30.1454, −30.1342, −30.1425, −30.1453 | **−30.1418 (29)** | 0 / 11 / 42 | 12.7 |
| R3 T16 after | 4.6e-10 | −32.4092, −32.4077, −32.4069, **−32.4064** | −32.4076 (4) | 1171 / 32 / 28 | 27.8 |
| R4 T16 before | 3.2e-5 | −32.4069, −32.4056, −32.4057, −32.4047 | **−32.4057 (5)** | 0 / 1 / 9 | 20.1 |

For comparison, the unrotated trial's start overlaps are 2.6e-4 (T8) and 2.2e-4 (T16).

- **The "after" runs were still equilibrating while sampling.** R1 drifts down by 0.03 over 40 τ. R3 drifts
  up by 0.003. Their last quarters agree with the flat "before" runs.
- **The "after" start determinant is the problem.** Natural orbitals of the spin-averaged 1-RDM give a nearly
  unpolarized, Fermi-sea-like determinant. It is almost orthogonal to the rotated trial: most of the node
  encounters happen in the first block, and at T8 the walkers keep crossing the node during sampling (1870
  encounters, against 42 for "before").
- **The "after" plan truncates more.** Its reference determinant already loses 2e-6 of its weight at
  χ_w = 32, and it needs 841–852 gates against 511–579. That explains the 1.4–1.9× higher cost per block
  (half the GPU time is spent in batched 32×32 Jacobi eigendecompositions; see [§6](#6-cost-benchmarks-and-profile)).

**Recommendation:** use `--natural-rdm1 before` for rotated trials.

## 5. Rotated vs unrotated

### 5.1 Energies

| χ_T | unrotated, dt 0.01 | unrotated, dt 0.05 | rotated, after | rotated, before | rotated, old UHF walkers | DMRG χ = 200 |
|---|---|---|---|---|---|---|
| 8 | −30.2430 (46), halves −30.2408 / −30.2451 | −30.2846 (111) | −30.1292 (31), last quarter −30.1470 | −30.1418 (29) | −30.1885 (13) | −32.5458 |
| 16 | −32.4063 (30), halves −32.3951 / −32.4175 | −32.4606 (49) | −32.4076 (4) | −32.4057 (5) | −32.4091 (9) | −32.5458 |
| 32 | −32.5405 (2) | — | — | — | — | −32.5458 |

- **T16.** The rotated runs agree with one another (−32.406 to −32.409). The unrotated dt = 0.01 run had not
  equilibrated: its halves drift by 0.022, and its second half (−32.4175) lies below every rotated run. With
  that run, the rotation's effect on the energy cannot be resolved.
- **T8.** Every rotated run is 0.05–0.11 above the unrotated −30.243, which is flat across its halves. A
  smaller dt raises the energy (dt 0.05 → 0.01 moves it up by 0.04), but going from 0.01 to 0.005 should move
  it far less than 0.1. So at T8 the rotated trial most likely gives a *higher* constrained-path energy. This
  is the badly converged χ = 8 trial: after the 90° projection its singlet fraction is still only 0.51.
- **χ_T, not the rotation, controls the energy.** T16 is 0.14 above the reference whatever the trial setup;
  T32 unrotated is 0.005 above.

### 5.2 Noise and efficiency

Each run's block energies are averaged over windows of 1 τ, and "noise per 1 τ" is the scatter between
neighbouring windows (std of the differences / √2). That removes slow drift and makes runs with different dt
comparable. With 40 windows per run, each value is uncertain by about ±11%. The relative efficiency is
(σ² × cost per block) of the unrotated run divided by the same quantity for the rotated run: the speed-up in
GPU time to a given error, at equal dt. The unrotated runs' cost per block (10.4 s and 15.3 s) does not depend
on dt.

| χ_T | run | noise per 1 τ | variance vs unrotated | s / block | efficiency vs unrotated, equal dt |
|---|---|---|---|---|---|
| 16 | U2 unrotated (dt 0.01) | 0.0027 | 1 | 15.3 | 1 |
| 16 | R3 rotated, after | **0.0014** | 0.27 | 27.8 | **2.0×** |
| 16 | R4 rotated, before | **0.0018** | 0.44 | 20.1 | **1.7×** |
| 16 | O2 rotated, old UHF walkers | 0.0017 | 0.40 | 3.2 | (different χ_w) |
| 8 | U1 unrotated (dt 0.01) | 0.0095 | 1 | 10.4 | 1 |
| 8 | R1 rotated, after | **0.0052** | 0.30 | 24.3 | **1.4×** |
| 8 | R2 rotated, before | 0.0098 | 1.06 | 12.7 | 0.8× |
| 8 | O1 rotated, old UHF walkers | 0.0058 | 0.37 | 3.1 | (different χ_w) |
| 32 | U3 unrotated (scale) | 0.0006 | — | 18.2 | — |

- At T16 the rotated trial reduces the variance 2.3–3.7× with either plan, more than paying for its higher
  cost per block.
- At T8 the variance drops only when the walkers are set up from a spin-symmetric 1-RDM (the "after" plan, or
  the old UHF-walker runs). The "before" plan, which is otherwise the better choice, is as noisy as the
  unrotated trial.
- At their actual timesteps (dt 0.01 against 0.005), cost per τ and variance per τ roughly cancel. The equal-dt
  comparison is the relevant one, because dt is chosen for the Trotter error.

### 5.3 Caveats

1. **Different dt.** The unrotated runs used dt 0.01 and 0.05; every rotated run used dt 0.005.
2. **Short equilibration in the unrotated runs.** They had 60 equilibration blocks (12 τ at dt 0.01). U2 was
   still drifting.
3. **No blocking plateau in any run.** At the block size the analysis picks, the SE is already 2.2–3.8× the
   naive one and still rising, so every SE* is a lower bound. Realistic errors are about ±0.001 (T16) and ±0.005 (T8).
4. **One seed per configuration.**

## 6. Cost: benchmarks and profile

Benchmarks use 400 walkers and χ_w = 32 ([`bench_mps_cpmc_gpu.py`](../bench_mps_cpmc_gpu.py); jobs
7160376–81 and 7161621/23). The production column is the measured wall time per block.

| configuration | T8 ms/step | T8 energy ms | T16 ms/step | T16 energy ms | production s/block, T8 / T16 |
|---|---|---|---|---|---|
| β = 0 | 524 | 337 | 880 | 604 | 10.4 / 15.3 (old runs) |
| 90°, A projected, after | 1896 | 1188 | 2139 | 1507 | — |
| 90°, B as_is, after | 1891 | 1183 | 2134 | 1508 | 24.3 / 27.8 |
| 90°, B as_is, before | 681 | 573 | 1147 | 1113 | 12.7 / 20.1 |

- **A and B cost the same** (the same contraction work, 39.5M multiply-adds per walker at T8). B's advantage
  is a lighter host setup: no projection, and a much smaller H|trial⟩.
- **The walker plan sets the cost, not the trial.** With "after", half the GPU time goes to batched 32×32
  Jacobi eigendecompositions (`batch_parallel_jacobi_algo2`, 1.4 ms each, about 700 per step). The profile
  traces are in `L100_U8_bench/trace_*`.
- **The engine is launch-bound.** The GPU is busy 10–13% of the wall time at β = 0 and 27–31% for the rotated
  runs, at 0.1–0.2% of FP64 peak.
- **trot's native ops run at the engine's speed.** With `engine="batched"`, trot's own step is 1.00–1.02× the
  engine's in all six benchmarks.
- **The benchmarks overestimate production time.** They predicted 39.0 / 44.2 s per block for "after" (actual
  24.3 / 27.8) and 14.2 / 24.0 for "before" (actual 12.7 / 20.1). Future time limits should be sized from the
  production s/block.

## 7. Validation

| job | tests | result |
|---|---|---|
| 7160368 | [`tests/test_gmps_mps_cpmc_gpu.py`](../../../tests/test_gmps_mps_cpmc_gpu.py) (GPU; includes as_is vs projected vs exact enumeration, and three steps) | 38 / 38 passed |
| 7160369 | [`tests/test_gmps_mps_cpmc_2d_gpu.py`](../../../tests/test_gmps_mps_cpmc_2d_gpu.py) (GPU) | 64 / 64 passed |
| 7160370 | [`tests/test_mps_rotated.py`](../../../tests/test_mps_rotated.py) (GPU: batched N-labelled engine vs the dense reference, 24 overlap/energy cases, steps, run_qmc_mps) | 58 / 58 passed |
| 7160371 | `tests/test_mps_cpmc.py -k "batched or engine"` (GPU) | 19 / 19 passed |
| 7160373 | `tests/test_mps_rotation.py tests/test_mps_rotated.py` (CPU) | 123 / 123 passed |
| 7160372 | `tests/test_mps_cpmc.py tests/test_mps_trial.py tests/test_mps_meas.py` (CPU) | 124 passed, 4 failed* |
| 7161620 | `tests/test_gmps_mps_cpmc_gpu.py -k natural_rdm1` (CPU) | 1 / 1 passed |

\* The four failures are `test_sd_and_sd_as_mps_cpmc_runs_are_identical[plain-rhf-32, nodal-fast,
nodal-slow, nodal-slow-vs-fast]`. They predate these changes and show identical numbers in job 7158350: the
energy of the first block differs (−1.0456 vs −1.1366) and the rest agree. The cause has not been
investigated yet.

## 8. How the runs were made

### 8.1 Code path

```
sbatch run_mps_gpu.sh                    # environment check (GPU backend, float64, small DMRG), then srun
  -> run_mps_sweep_gpu.py <args>         # builds mps_cpmc_gpu.Config and the run tag; one subprocess per run
    -> mps_cpmc_gpu.main(Config)         # build(): trial, rotation, natural orbitals, plans, engine; then run_qmc
      -> gpu.make_gpu_ops / make_half_step / make_factorized_plan / number_labels
```

- [`run_mps_gpu.sh`](../run_mps_gpu.sh): the GPU job wrapper (module load, venv, environment check, srun).
- [`run_mps_sweep_gpu.py`](../run_mps_sweep_gpu.py): flags to `Config`. The run tag encodes the setup:
  `_rot90_asis` for the rotated trial without S_z labels, `_NObefore` for natural orbitals before the rotation.
- [`mps_cpmc_gpu.py`](../mps_cpmc_gpu.py): `build()` (trial, rotation, natural orbitals, plans) and `main()`.
- [`gpu.py`](../gpu.py): conversion circuit, factorized walker-trial contractions (including the
  particle-number labels for B), half step.
- [`trot/trial/mps_rotation.py`](../../trial/mps_rotation.py): `RotatedMpsTrial`.
- [`trot/trial/mps.py`](../../trial/mps.py): `rotate_spin`, `spin_rotation_y`, `make_mps_trial`,
  `compress_mps_qn`.
- [`trot/meas/mps.py`](../../meas/mps.py): `trial_times_h` (H|trial⟩ with (N↑, N↓) or N labels).

The old trot-native rotated runs (O1, O2) used `rotated_dmrg_cpmc_gpu.py`. That script has since been removed
from the repo; its source is printed at the top of `trot/gmps/slurm/slurm-7154096.out`.

### 8.2 Code version

R1–R4 and their benchmarks and tests ran from branch `gmps_pt` at `a54b676` ("Adding new trial class …",
2026-10-02) plus uncommitted changes:

- particle-number labels in [`gpu.py`](../gpu.py), `trial_times_h` and `compress_mps_qn`;
- `--rotated-trial` and `--natural-rdm1` in [`mps_cpmc_gpu.py`](../mps_cpmc_gpu.py) and its drivers;
- the 2D block-form fixes restored in `make_factorized_plan` and `Setup.htrial`.

Commit them to pin these results. U1–U5 ran from the 2026-09-28/29 versions of `mps_cpmc_gpu.py`.

### 8.3 Submitted commands

All from `trot/gmps`. The script arguments are copied from each job's Slurm log (`args:` line).

```bash
cd /mnt/home/fnappi/trot_mps/trot/gmps
O=/mnt/ceph/users/fnappi/trot_walkers/L100_U8_cpmc
P=/mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench
T=/mnt/home/fnappi/trot_mps/tests
A100=(--gpus-per-task=a100-sxm4-80gb:1 --constraint="a100-80gb&sxm4" --cpus-per-task=3 --mem=48G)
RUN=(--L 100 --U 8 --chi-w 32 --walkers 400 --eql 200 --blocks 400 --steps 20 --dt 0.005 --dmrg-sweeps 30
     --plan-reference natural --walker-start natural --trial-rotation 90 --rotated-trial as_is
     --tag-suffix _dt0.005 --out $O)

# R1, R3: natural orbitals after the rotation (7161618, 7161619)
sbatch -J cpmc_rot90asis_T8  --time=11:00:00 "${A100[@]}" --export=ALL,TARGET=run_mps_sweep_gpu.py run_mps_gpu.sh --trial-chi 8  --natural-rdm1 after "${RUN[@]}"
sbatch -J cpmc_rot90asis_T16 --time=12:30:00 "${A100[@]}" --export=ALL,TARGET=run_mps_sweep_gpu.py run_mps_gpu.sh --trial-chi 16 --natural-rdm1 after "${RUN[@]}"

# R2, R4: natural orbitals before the rotation, after a unit test and a short benchmark (7161620-24)
t=$(sbatch --parsable -p genx -J test_natural_rdm1 --time=00:20:00 --cpus-per-task=2 --mem=8G \
    --export=ALL,TARGET=pytest run_mps_sweep.sh -q $T/test_gmps_mps_cpmc_gpu.py -k natural_rdm1)
for chi in 8 16; do
    b=$(sbatch --parsable -J b_rot90asis_NObefore_T$chi --time=00:30:00 "${A100[@]}" \
        --export=ALL,TARGET=bench_mps_cpmc_gpu.py run_mps_gpu.sh --L 100 --U 8 --trial-chi $chi --chi-w 32 \
        --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 --trial-rotation 90 --rotated-trial as_is \
        --natural-rdm1 before --out $P/rot90asis_NObefore_T$chi.jsonl)
    [ $chi = 8 ] && LIM=11:00:00 || LIM=12:30:00
    sbatch --dependency=afterok:$t:$b -J cpmc_rot90asis_NObefore_T$chi --time=$LIM "${A100[@]}" \
        --export=ALL,TARGET=run_mps_sweep_gpu.py run_mps_gpu.sh --trial-chi $chi --natural-rdm1 before "${RUN[@]}"
done

# Benchmarks 7160376-81: beta 0 / 90 projected / 90 as_is, chi 8 and 16 (also timing trot's native step, with profile)
for spec in 0:projected 90:projected 90:as_is; do beta=${spec%:*}; way=${spec#*:}; for chi in 8 16; do
    name=rot$beta$([ $way = as_is ] && echo asis)_T$chi
    sbatch -J b_$name --time=01:00:00 --gpus-per-task=a100-sxm4-80gb:1 --constraint="a100-80gb&sxm4" \
        --cpus-per-task=4 --mem=64G --export=ALL,TARGET=bench_mps_cpmc_gpu.py run_mps_gpu.sh \
        --L 100 --U 8 --trial-chi $chi --chi-w 32 --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 \
        --trial-rotation $beta --rotated-trial $way --trot --profile $P/trace_$name --out $P/$name.jsonl
done; done
```

Script arguments of the older runs, from their Slurm logs:

```bash
# U1-U3 (7131566-68), with --trial-chi 8 / 16 / 32
run_mps_sweep_gpu.py --L 100 --U 8 --trial-chi 8 --chi-w 32 --walkers 400 --eql 60 --blocks 200 --steps 20 --dt 0.01 \
    --seed 1234 --dmrg-sweeps 30 --plan-reference natural --walker-start natural --orbital-plan adaptive --save-walkers \
    --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8
# U4, U5 (7134170, 7134171): the same with --dt 0.05 --tag-suffix _dt0.05 --out .../L100_U8_dt0.05, trial chi 8 / 16
# O1, O2 (7154096, 7154097), trial chi 8 / 16
rotated_dmrg_cpmc_gpu.py --trial-chi 8 --walkers 400 --chi-w 32 --orbital-plan adaptive --eql 200 --blocks 400 \
    --dt 0.005 --tag-suffix _dt0.005 --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_rot90
# Spin content of the trials (7144822-24)
trial_spin_check.py --trial-chi 8      # and 16, 32
```

### 8.4 Analysis script

The statistics in §3–§5 (sampling quarters, noise per 1 τ, seconds per block, node encounters) come from the
block logs. The script reads only `blocks.jsonl` and `results.jsonl`:

```python
import json, math
from collections import defaultdict
W = "/mnt/ceph/users/fnappi/trot_walkers/"
for d in ["L100_U8", "L100_U8_dt0.05", "L100_U8_rot90", "L100_U8_cpmc"]:
    res = {json.loads(l)["tag"]: json.loads(l) for l in open(W + d + "/results.jsonl")}
    runs = defaultdict(list)
    for l in open(W + d + "/blocks.jsonl"):
        r = json.loads(l); runs[r["tag"]].append(r)
    for tag, bl in runs.items():
        bl.sort(key=lambda r: r["block"]); r = res[tag]; dt = r["dt"]
        s = [b for b in bl if b["phase"] != "equilibration"]
        e = [b["energy"] for b in s]; w = [b["weight"] for b in s]; n = len(e)
        wm = lambda a, b: sum(x * y for x, y in zip(e[a:b], w[a:b])) / sum(w[a:b])
        parts = 4 if n == 400 else 2                               # sampling quarters (or halves)
        segs = [wm(i * n // parts, (i + 1) * n // parts) for i in range(parts)]
        k = round(1.0 / (20 * dt))                                 # blocks per unit of imaginary time
        win = [sum(e[i:i + k]) / k for i in range(0, n - k + 1, k)]
        noise = math.sqrt(sum((win[i + 1] - win[i]) ** 2 for i in range(len(win) - 1)) / (len(win) - 1) / 2)
        sblk = (bl[-1]["seconds"] - bl[0]["seconds"]) / (len(bl) - 1)
        nodes0 = bl[0]["node_encounters"]
        nodes_eql = [b for b in bl if b["phase"] == "equilibration"][-1]["node_encounters"]
        print(f"{d} | {tag} | dt {dt} | E {r['cpmc_energy']:.5f} SE {r['cpmc_error']:.5f} | "
              f"segs {' '.join(f'{x:.4f}' for x in segs)} | noise {noise:.4f} | s/blk {sblk:.1f} | "
              f"nodes b0 {nodes0} eql {nodes_eql} end {bl[-1]['node_encounters']}")
```

### 8.5 Plots

[`plot_cpmc_runs.py`](../plot_cpmc_runs.py) plots block energies against τ. Its legend gives each run's trial
(unrotated, S_z-projected, or no S_z labels) and where its walker plan and start come from. Run it on genx;
the figures go to `trot/gmps/plots/`:

```bash
W=/mnt/ceph/users/fnappi/trot_walkers; P=/mnt/home/fnappi/trot_mps/trot/gmps/plots
PLOT=(-p genx --time=00:10:00 --cpus-per-task=2 --mem=4G --export=ALL,TARGET=plot_cpmc_runs.py)
for chi in 8 16; do
    sbatch "${PLOT[@]}" -J plot_T$chi run_mps_sweep.sh $W/L100_U8/blocks.jsonl $W/L100_U8_dt0.05/blocks.jsonl \
        $W/L100_U8_rot90/blocks.jsonl $W/L100_U8_cpmc/blocks.jsonl --trial-chi $chi \
        --out $P/L100_U8_T${chi}_all_runs.pdf
done
```

## 9. Next steps

1. **An unrotated reference at dt = 0.005**, with exactly R1–R4's settings (200 + 400 blocks). This separates
   the effect of the rotation from dt and equilibration, for both the energy and the variance. Expected about
   2 h (T8) and 3.3 h (T16).
2. **A χ_w = 48 check** of the rotated runs, to bound the walker truncation that the "after" plan makes
   visible (2e-6 already on the reference determinant).
3. **Longer runs or more seeds for T16,** to reach a blocking plateau.
4. **A rotated χ_T = 32 run.** There the 90° projection leaves a 0.9998 singlet fraction, and the projected
   trial energy (−32.5415) is already about 0.004 from the reference.

## Appendix A: logs

Every run directory holds `<tag>.log` (the full run output), `blocks.jsonl` (one line per block: energy,
weight, running estimate, node count, time) and `results.jsonl` (one record per run: all settings and
results). The Slurm job logs, `trot/gmps/slurm/slurm-<jobid>.out`, add the environment check and the wrapper
lines.

| run | log |
|---|---|
| U1–U3 | `/mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T{8,16,32}_w32_NOplan_NOstart_s1234.log` (+ `_walkers.npz`, every block's walkers) |
| U4, U5 | `/mnt/ceph/users/fnappi/trot_walkers/L100_U8_dt0.05/L100_U8_T{8,16}_w32_NOplan_NOstart_s1234_dt0.05.log` |
| O1, O2 | `trot/gmps/slurm/slurm-7154096.out`, `slurm-7154097.out`; results in `/mnt/ceph/users/fnappi/trot_walkers/L100_U8_rot90/` |
| R1–R4 | `/mnt/ceph/users/fnappi/trot_walkers/L100_U8_cpmc/L100_U8_T{8,16}_w32_NOplan_NOstart_rot90_asis[_NObefore]_s1234_dt0.005.log` |
| benchmarks | Slurm logs 7160376–81, 7161621, 7161623; `/mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/*.jsonl` and `trace_*/` |
| trial spin content | Slurm logs 7144822–24; `trot/gmps/trial_spin_check/L100_U8_T{8,16,32}_spin_check.{json,pdf}` |
| tests | Slurm logs 7160368–73, 7161620 |

The four rotated production logs are reproduced in full below; the other runs follow as excerpts.

### A.1 Rotated production runs R1–R4 (full logs)

<details>
<summary>R1: <code>/mnt/ceph/users/fnappi/trot_walkers/L100_U8_cpmc/L100_U8_T8_w32_NOplan_NOstart_rot90_asis_s1234_dt0.005.log</code></summary>

```text
jax 0.11.0, backend gpu, device NVIDIA A100-SXM4-80GB; linalg=batched, walker_qr=cholesky, energy=blocked
L=100 (50,50), U=8.0
trial loaded from /mnt/home/fnappi/trot_mps/trot/gmps/trial_cache/L100_n50-50_t1_U8_chi8_sw30_seed0.npz
trial rotated by 90 deg about y, used as it is (particle-number labels): bonds max 8
natural orbitals (plan reference, bond plans, walker start) from the trial's rdm1 after the rotation
DMRG Davidson energy=-29.971545036105; dense-MPS expectation=-29.970995640566
trial bonds: [1, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 1]
H|trial> compressed bonds (charge-labelled): [1, 4, 16, 24, 34, 35, 25, 35, 35, 28, 38, 33, 28, 38, 33, 33, 38, 28, 35, 35, 28, 38, 33, 33, 38, 28, 35, 35, 28, 38, 33, 35, 35, 33, 38, 32, 38, 33, 33, 38, 37, 38, 32, 38, 37, 38, 37, 38, 33, 35, 35, 35, 35, 35, 35, 35, 35, 35, 33, 38, 32, 38, 33, 35, 35, 35, 35, 28, 38, 33, 35, 35, 30, 38, 30, 35, 35, 28, 38, 33, 30, 38, 30, 33, 38, 28, 35, 35, 28, 38, 33, 28, 38, 33, 28, 38, 32, 24, 16, 4, 1]
trial natural orbitals: alpha gap n_N - n_N+1 = 0.014
plan reference: natural determinant; gates 841, 841
walkers start from the natural determinant, E=75.180562744263; orbital-plan infidelity 1.9e-09, 1.9e-09
walker truncation reference discarded weights: 2.059e-06, 2.059e-06
walker channel bonds: [1, 2, 4, 8, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 4, 2, 1]
conversion circuit: {'spins': 2, 'ops': 1772, 'gates': 841, 'moves': 931, 'closed_form_batches': 1475, 'qr_calls': 1162, 'eigh_calls': 706, 'max_qr': 20, 'max_eigh': 20, 'eigh_over_32': 0, 'max_bond': 32, 'dynamic_chi': None}; spin-batched=True
overlap plan: {'exact_entries': 159383, 'padded_entries': 573454, 'transitions': 4368, 'env_entries': 573454, 'contraction_fma': 39463912, 'max_pads': (11, 11, 6)}
energy plan:  {'exact_entries': 641599, 'padded_entries': 2690919, 'transitions': 6980, 'env_entries': 2690919, 'contraction_fma': 278478174, 'max_pads': (11, 11, 16)}
memory model: {'step_bytes_per_walker': 35869920, 'energy_bytes_per_walker': 52542880, 'data_bytes': 10555520}; device limit 76764151808; n_chunks 1 (energy 1)
initial overlap -2.653482e-23, local energy -31.5871437490 (201.8 s incl. compile)
self-check vs NumPy channel_mps: relative error alpha 1.8e-12, beta 1.7e-12
E1003 00:59:26.899293 1507126 slow_operation_alarm.cc:73] 
********************************
[Compiling module jit_run_blocks for GPU] Very slow compile? If you want to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
********************************
E1003 01:00:29.058942 1506602 slow_operation_alarm.cc:140] The operation took 3m2.159717376s

********************************
[Compiling module jit_run_blocks for GPU] Very slow compile? If you want to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
********************************
compiled run_blocks (200 blocks) in 532.2 s; memory {'temp_bytes': 4697849000, 'argument_bytes': 42561952, 'output_bytes': 32009720}
[eql  200/600]  E_chunk -30.1073113005  W 4.006226e+02  nodes       7687  t   4949.2 s
[blk  400/600]  E_chunk -30.1189574670  W 4.010171e+02  nodes       8625  t   9788.4 s
[blk  600/600]  E_chunk -30.1393447269  W 4.010791e+02  nodes       9557  t  14626.5 s
throughput 328.2 walker-steps/s over 14626.5 s (compile excluded)

Rejected 0 outlier blocks.

Final blocking analysis:
mu: -30.12915188468684  SE*: 0.003078494312579386  95% CI: (-30.135185733539494, -30.12311803583418)
selection: near_maximum_fallback  plateau_found: False

Blocking SE curve (ratio LOO):
      B      G             SE   SE/SE(B=1)
      1    400   7.998563e-04        1.000
      2    200   1.090110e-03        1.363
      3    133   1.304347e-03        1.631
      4    100   1.482218e-03        1.853
      5     80   1.624431e-03        2.031
      6     66   1.795905e-03        2.245
      7     57   1.898006e-03        2.373
      8     50   2.004154e-03        2.506
     10     40   2.198116e-03        2.748
     12     33   2.407951e-03        3.010
     14     28   2.682271e-03        3.353
     17     23   2.916059e-03        3.646
*    20     20   3.078494e-03        3.849

CPMC energy = -30.129151884686838 +/- 0.003078494312579386; elapsed=15163.9 s
```

</details>

<details>
<summary>R2: <code>/mnt/ceph/users/fnappi/trot_walkers/L100_U8_cpmc/L100_U8_T8_w32_NOplan_NOstart_rot90_asis_NObefore_s1234_dt0.005.log</code></summary>

```text
jax 0.11.0, backend gpu, device NVIDIA A100-SXM4-80GB; linalg=batched, walker_qr=cholesky, energy=blocked
L=100 (50,50), U=8.0
trial loaded from /mnt/home/fnappi/trot_mps/trot/gmps/trial_cache/L100_n50-50_t1_U8_chi8_sw30_seed0.npz
trial rotated by 90 deg about y, used as it is (particle-number labels): bonds max 8
natural orbitals (plan reference, bond plans, walker start) from the trial's rdm1 before the rotation
DMRG Davidson energy=-29.971545036105; dense-MPS expectation=-29.970995640566
trial bonds: [1, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 1]
H|trial> compressed bonds (charge-labelled): [1, 4, 16, 24, 34, 35, 25, 35, 35, 28, 38, 33, 28, 38, 33, 33, 38, 28, 35, 35, 28, 38, 33, 33, 38, 28, 35, 35, 28, 38, 33, 35, 35, 33, 38, 32, 38, 33, 33, 38, 37, 38, 32, 38, 37, 38, 37, 38, 33, 35, 35, 35, 35, 35, 35, 35, 35, 35, 33, 38, 32, 38, 33, 35, 35, 35, 35, 28, 38, 33, 35, 35, 30, 38, 30, 35, 35, 28, 38, 33, 30, 38, 30, 33, 38, 28, 35, 35, 28, 38, 33, 28, 38, 33, 28, 38, 32, 24, 16, 4, 1]
trial natural orbitals: alpha gap n_N - n_N+1 = 0.142
plan reference: natural determinant; gates 511, 510
walkers start from the natural determinant, E=47.234695682678; orbital-plan infidelity 1.5e-09, 1.6e-09
walker truncation reference discarded weights: 2.328e-15, 2.266e-15
walker channel bonds: [1, 2, 4, 8, 8, 16, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 16, 8, 8, 4, 2, 1]
conversion circuit: {'spins': 1, 'ops': 1117, 'gates': 511, 'moves': 606, 'closed_form_batches': 1168, 'qr_calls': 780, 'eigh_calls': 59, 'max_qr': 20, 'max_eigh': 20, 'eigh_over_32': 0, 'max_bond': 32, 'dynamic_chi': None}; spin-batched=False
note: spins converted separately (their orbital plans differ in particle number or gate sequence)
overlap plan: {'exact_entries': 159540, 'padded_entries': 604438, 'transitions': 4588, 'env_entries': 604438, 'contraction_fma': 42040364, 'max_pads': (10, 10, 6)}
energy plan:  {'exact_entries': 640222, 'padded_entries': 2849878, 'transitions': 7352, 'env_entries': 2849878, 'contraction_fma': 302087212, 'max_pads': (10, 10, 16)}
memory model: {'step_bytes_per_walker': 36738368, 'energy_bytes_per_walker': 53967136, 'data_bytes': 11166056}; device limit 76764151808; n_chunks 1 (energy 1)
initial overlap 2.037500e-07, local energy -29.9763674696 (181.7 s incl. compile)
self-check vs NumPy channel_mps: relative error alpha 8.8e-14, beta 9.2e-14
compiled run_blocks (200 blocks) in 487.5 s; memory {'temp_bytes': 4918113960, 'argument_bytes': 43172488, 'output_bytes': 32009720}
[eql  200/600]  E_chunk -30.1107276466  W 4.002642e+02  nodes         11  t   2549.0 s
[blk  400/600]  E_chunk -30.1397868570  W 4.000564e+02  nodes         31  t   5088.9 s
[blk  600/600]  E_chunk -30.1438926223  W 4.001313e+02  nodes         53  t   7628.1 s
throughput 629.2 walker-steps/s over 7628.1 s (compile excluded)

Rejected 0 outlier blocks.

Final blocking analysis:
mu: -30.14183993196063  SE*: 0.002876490527142666  95% CI: (-30.147477853393827, -30.13620201052743)
selection: near_maximum_fallback  plateau_found: False

Blocking SE curve (ratio LOO):
      B      G             SE   SE/SE(B=1)
      1    400   8.759140e-04        1.000
      2    200   1.193687e-03        1.363
      3    133   1.439231e-03        1.643
      4    100   1.620318e-03        1.850
      5     80   1.777892e-03        2.030
      6     66   1.948131e-03        2.224
      7     57   2.021414e-03        2.308
      8     50   2.176520e-03        2.485
     10     40   2.339473e-03        2.671
     12     33   2.547296e-03        2.908
     14     28   2.463573e-03        2.813
     17     23   2.596468e-03        2.964
*    20     20   2.876491e-03        3.284

CPMC energy = -30.14183993196063 +/- 0.002876490527142666; elapsed=8122.2 s
```

</details>

<details>
<summary>R3: <code>/mnt/ceph/users/fnappi/trot_walkers/L100_U8_cpmc/L100_U8_T16_w32_NOplan_NOstart_rot90_asis_s1234_dt0.005.log</code></summary>

```text
jax 0.11.0, backend gpu, device NVIDIA A100-SXM4-80GB; linalg=batched, walker_qr=cholesky, energy=blocked
L=100 (50,50), U=8.0
trial loaded from /mnt/home/fnappi/trot_mps/trot/gmps/trial_cache/L100_n50-50_t1_U8_chi16_sw30_seed0.npz
trial rotated by 90 deg about y, used as it is (particle-number labels): bonds max 16
natural orbitals (plan reference, bond plans, walker start) from the trial's rdm1 after the rotation
DMRG Davidson energy=-32.364238072212; dense-MPS expectation=-32.364090108229
trial bonds: [1, 4, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4, 1]
H|trial> compressed bonds (charge-labelled): [1, 4, 16, 56, 77, 69, 73, 73, 70, 77, 73, 76, 76, 76, 78, 78, 75, 77, 70, 73, 72, 70, 77, 73, 76, 76, 76, 78, 77, 77, 77, 78, 77, 75, 77, 69, 73, 75, 76, 71, 72, 76, 74, 77, 77, 77, 75, 77, 78, 77, 78, 77, 78, 77, 78, 77, 78, 77, 75, 77, 78, 77, 74, 76, 71, 73, 74, 73, 73, 70, 77, 77, 77, 75, 76, 76, 76, 78, 78, 75, 77, 70, 72, 74, 70, 77, 73, 76, 78, 77, 76, 76, 75, 77, 67, 70, 73, 53, 16, 4, 1]
trial natural orbitals: alpha gap n_N - n_N+1 = 0.016
plan reference: natural determinant; gates 852, 852
walkers start from the natural determinant, E=74.197425143235; orbital-plan infidelity 1.8e-09, 1.8e-09
walker truncation reference discarded weights: 3.581e-06, 3.581e-06
walker channel bonds: [1, 2, 4, 8, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 4, 2, 1]
conversion circuit: {'spins': 2, 'ops': 1795, 'gates': 852, 'moves': 943, 'closed_form_batches': 1439, 'qr_calls': 1164, 'eigh_calls': 707, 'max_qr': 20, 'max_eigh': 20, 'eigh_over_32': 0, 'max_bond': 32, 'dynamic_chi': None}; spin-batched=True
overlap plan: {'exact_entries': 310351, 'padded_entries': 1026438, 'transitions': 4312, 'env_entries': 1026438, 'contraction_fma': 82453652, 'max_pads': (10, 10, 9)}
energy plan:  {'exact_entries': 1379984, 'padded_entries': 5385642, 'transitions': 6860, 'env_entries': 5385642, 'contraction_fma': 806213302, 'max_pads': (10, 10, 31)}
memory model: {'step_bytes_per_walker': 42836096, 'energy_bytes_per_walker': 55301792, 'data_bytes': 47174416}; device limit 76764151808; n_chunks 1 (energy 1)
initial overlap 4.628356e-10, local energy -33.0885159324 (194.4 s incl. compile)
self-check vs NumPy channel_mps: relative error alpha 1.8e-12, beta 1.9e-12
E1003 05:44:42.375780 1046149 slow_operation_alarm.cc:73] 
********************************
[Compiling module jit_run_blocks for GPU] Very slow compile? If you want to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
********************************
E1003 05:45:12.068865 1045532 slow_operation_alarm.cc:140] The operation took 2m29.693158884s

********************************
[Compiling module jit_run_blocks for GPU] Very slow compile? If you want to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
********************************
compiled run_blocks (200 blocks) in 504.5 s; memory {'temp_bytes': 6131666600, 'argument_bytes': 79180848, 'output_bytes': 32009720}
[eql  200/600]  E_chunk -32.4136736044  W 3.998514e+02  nodes       1203  t   5652.9 s
[blk  400/600]  E_chunk -32.4084658973  W 4.000771e+02  nodes       1213  t  11172.6 s
[blk  600/600]  E_chunk -32.4066834492  W 4.000952e+02  nodes       1231  t  16693.1 s
throughput 287.5 walker-steps/s over 16693.1 s (compile excluded)

Rejected 0 outlier blocks.

Final blocking analysis:
mu: -32.40757465308937  SE*: 0.000428653267946102  95% CI: (-32.408414813494545, -32.406734492684194)
selection: near_maximum_fallback  plateau_found: False

Blocking SE curve (ratio LOO):
      B      G             SE   SE/SE(B=1)
      1    400   1.401734e-04        1.000
      2    200   1.849039e-04        1.319
      3    133   2.187772e-04        1.561
      4    100   2.456486e-04        1.752
      5     80   2.723433e-04        1.943
      6     66   2.868341e-04        2.046
      7     57   3.155668e-04        2.251
      8     50   3.244625e-04        2.315
     10     40   3.491661e-04        2.491
     12     33   3.699374e-04        2.639
     14     28   4.090786e-04        2.918
*    17     23   4.286533e-04        3.058
     20     20   4.421291e-04        3.154

CPMC energy = -32.40757465308937 +/- 0.000428653267946102; elapsed=17202.8 s
```

</details>

<details>
<summary>R4: <code>/mnt/ceph/users/fnappi/trot_walkers/L100_U8_cpmc/L100_U8_T16_w32_NOplan_NOstart_rot90_asis_NObefore_s1234_dt0.005.log</code></summary>

```text
jax 0.11.0, backend gpu, device NVIDIA A100-SXM4-80GB; linalg=batched, walker_qr=cholesky, energy=blocked
L=100 (50,50), U=8.0
trial loaded from /mnt/home/fnappi/trot_mps/trot/gmps/trial_cache/L100_n50-50_t1_U8_chi16_sw30_seed0.npz
trial rotated by 90 deg about y, used as it is (particle-number labels): bonds max 16
natural orbitals (plan reference, bond plans, walker start) from the trial's rdm1 before the rotation
DMRG Davidson energy=-32.364238072212; dense-MPS expectation=-32.364090108229
trial bonds: [1, 4, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4, 1]
H|trial> compressed bonds (charge-labelled): [1, 4, 16, 56, 77, 69, 73, 73, 70, 77, 73, 76, 76, 76, 78, 78, 75, 77, 70, 73, 72, 70, 77, 73, 76, 76, 76, 78, 77, 77, 77, 78, 77, 75, 77, 69, 73, 75, 76, 71, 72, 76, 74, 77, 77, 77, 75, 77, 78, 77, 78, 77, 78, 77, 78, 77, 78, 77, 75, 77, 78, 77, 74, 76, 71, 73, 74, 73, 73, 70, 77, 77, 77, 75, 76, 76, 76, 78, 78, 75, 77, 70, 72, 74, 70, 77, 73, 76, 78, 77, 76, 76, 75, 77, 67, 70, 73, 53, 16, 4, 1]
trial natural orbitals: alpha gap n_N - n_N+1 = 0.158
plan reference: natural determinant; gates 579, 578
walkers start from the natural determinant, E=45.063059982767; orbital-plan infidelity 1.6e-09, 1.6e-09
walker truncation reference discarded weights: 1.666e-11, 1.709e-11
walker channel bonds: [1, 2, 4, 8, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 4, 2, 1]
conversion circuit: {'spins': 1, 'ops': 1251, 'gates': 579, 'moves': 672, 'closed_form_batches': 1240, 'qr_calls': 852, 'eigh_calls': 194, 'max_qr': 20, 'max_eigh': 20, 'eigh_over_32': 0, 'max_bond': 32, 'dynamic_chi': None}; spin-batched=False
note: spins converted separately (their orbital plans differ in particle number or gate sequence)
overlap plan: {'exact_entries': 323748, 'padded_entries': 1242854, 'transitions': 4658, 'env_entries': 1242854, 'contraction_fma': 105471508, 'max_pads': (11, 11, 9)}
energy plan:  {'exact_entries': 1430385, 'padded_entries': 6551664, 'transitions': 7462, 'env_entries': 6551664, 'contraction_fma': 1035245720, 'max_pads': (11, 11, 31)}
memory model: {'step_bytes_per_walker': 49545776, 'energy_bytes_per_walker': 64695456, 'data_bytes': 51419512}; device limit 76764151808; n_chunks 1 (energy 1)
initial overlap 3.157559e-05, local energy -32.5931763175 (215.4 s incl. compile)
self-check vs NumPy channel_mps: relative error alpha 3.3e-13, beta 3.1e-13
E1003 05:46:43.342402 1046147 slow_operation_alarm.cc:73] 
********************************
[Compiling module jit_run_blocks for GPU] Very slow compile? If you want to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
********************************
E1003 05:47:06.105526 1045534 slow_operation_alarm.cc:140] The operation took 2m22.76320396s

********************************
[Compiling module jit_run_blocks for GPU] Very slow compile? If you want to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
********************************
compiled run_blocks (200 blocks) in 599.4 s; memory {'temp_bytes': 7425289896, 'argument_bytes': 83425944, 'output_bytes': 32009720}
[eql  200/600]  E_chunk -32.3979366361  W 3.998894e+02  nodes          1  t   4035.9 s
[blk  400/600]  E_chunk -32.4062477324  W 4.000843e+02  nodes          5  t   8045.7 s
[blk  600/600]  E_chunk -32.4052060356  W 4.000852e+02  nodes         10  t  12056.1 s
throughput 398.1 walker-steps/s over 12056.1 s (compile excluded)

Rejected 0 outlier blocks.

Final blocking analysis:
mu: -32.40572688341458  SE*: 0.0004967393785900328  95% CI: (-32.40670049259661, -32.40475327423255)
selection: near_maximum_fallback  plateau_found: False

Blocking SE curve (ratio LOO):
      B      G             SE   SE/SE(B=1)
      1    400   1.599770e-04        1.000
      2    200   2.141220e-04        1.338
      3    133   2.526443e-04        1.579
      4    100   2.865453e-04        1.791
      5     80   3.110893e-04        1.945
      6     66   3.338872e-04        2.087
      7     57   3.523387e-04        2.202
      8     50   3.694856e-04        2.310
     10     40   4.002124e-04        2.502
     12     33   4.268006e-04        2.668
     14     28   4.635329e-04        2.897
*    17     23   4.967394e-04        3.105
     20     20   4.801792e-04        3.002

CPMC energy = -32.40572688341458 +/- 0.0004967393785900328; elapsed=12663.7 s
```

</details>


### A.2 Unrotated runs U1–U5 (per-block lines shortened)

<details>
<summary>U1: <code>/mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T8_w32_NOplan_NOstart_s1234.log</code></summary>

```text
jax 0.11.0, backend gpu, device NVIDIA A100-SXM4-80GB; linalg=batched, walker_qr=cholesky, energy=blocked
L=100 (50,50), U=8.0
MPO site   0 / 100 .. D = 6
... (MPO construction: 100 'MPO site' lines, D = 6 throughout) ...
trial saved to /mnt/home/fnappi/trot_mps/trot/gmps/trial_cache/L100_n50-50_t1_U8_chi8_sw30_seed0.npz
DMRG Davidson energy=-29.971545036105; dense-MPS expectation=-29.970995640566
trial bonds: [1, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 1]
H|trial> compressed bonds (charge-labelled): [1, 4, 16, 24, 34, 35, 25, 35, 35, 28, 38, 33, 28, 38, 33, 33, 38, 28, 35, 35, 28, 38, 33, 33, 38, 28, 35, 35, 28, 38, 33, 35, 35, 33, 38, 32, 38, 33, 33, 38, 37, 38, 32, 38, 37, 38, 37, 38, 33, 35, 35, 35, 35, 35, 35, 35, 35, 35, 33, 38, 32, 38, 33, 35, 35, 35, 35, 28, 38, 33, 35, 35, 30, 38, 30, 35, 35, 28, 38, 33, 30, 38, 30, 33, 38, 28, 35, 35, 28, 38, 33, 28, 38, 33, 28, 38, 32, 24, 16, 4, 1]
trial natural orbitals: alpha gap n_N - n_N+1 = 0.142
plan reference: natural determinant; gates 511, 510
walkers start from the natural determinant, E=47.234695682678; orbital-plan infidelity 1.5e-09, 1.6e-09
walker truncation reference discarded weights: 2.328e-15, 2.266e-15
walker channel bonds: [1, 2, 4, 8, 8, 16, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 16, 8, 8, 4, 2, 1]
conversion circuit: {'spins': 1, 'ops': 1117, 'gates': 511, 'moves': 606, 'closed_form_batches': 1168, 'qr_calls': 780, 'eigh_calls': 59, 'max_qr': 20, 'max_eigh': 20, 'eigh_over_32': 0, 'max_bond': 32, 'dynamic_chi': None}; spin-batched=False
note: spins converted separately (their orbital plans differ in particle number or gate sequence)
overlap plan: {'exact_entries': 56071, 'padded_entries': 119970, 'transitions': 1764, 'env_entries': 119970, 'contraction_fma': 6921256, 'max_pads': (10, 10, 2)}
energy plan:  {'exact_entries': 232785, 'padded_entries': 751895, 'transitions': 3560, 'env_entries': 751895, 'contraction_fma': 61350628, 'max_pads': (10, 10, 8)}
memory model: {'step_bytes_per_walker': 19043584, 'energy_bytes_per_walker': 28941792, 'data_bytes': 1524048}; device limit 76764151808; n_chunks 1 (energy 1)
initial overlap 2.640806e-04, local energy -30.1362029012 (158.4 s incl. compile)
self-check vs NumPy channel_mps: relative error alpha 8.8e-14, beta 9.2e-14
saved the DMRG trial to /mnt/ceph/users/fnappi/trot_walkers/L100_U8/dmrg_trial_L100_U8_chi8.npz
walker snapshots: 261 x 400 walkers -> /mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T8_w32_NOplan_NOstart_s1234_walkers.npz (8.4 GB)
compiled run_blocks (1 blocks) in 451.5 s; memory {'temp_bytes': 1657370280, 'argument_bytes': 33530480, 'output_bytes': 32011352}
[eql    1/260]  E_chunk -30.0633224849  W 3.990068e+02  nodes          0  t     13.0 s
[eql    2/260]  E_chunk -30.0382188617  W 3.974291e+02  nodes          0  t     24.6 s
[eql    3/260]  E_chunk -30.0183214487  W 3.968802e+02  nodes          0  t     35.6 s
... (254 per-block lines omitted; every block is in blocks.jsonl) ...
[blk  258/260]  E_chunk -30.2594179528  W 4.007886e+02  nodes          0  t   2684.9 s
[blk  259/260]  E_chunk -30.2744332800  W 4.008758e+02  nodes          0  t   2695.3 s
[blk  260/260]  E_chunk -30.2937396783  W 4.012016e+02  nodes          0  t   2706.0 s
throughput 768.6 walker-steps/s over 2706.0 s (compile excluded)

Rejected 0 outlier blocks.

Final blocking analysis:
mu: -30.24298728212381  SE*: 0.004616687980895957  95% CI: (-30.252035990566362, -30.23393857368125)
selection: near_maximum_fallback  plateau_found: False

Blocking SE curve (ratio LOO):
      B      G             SE   SE/SE(B=1)
      1    200   1.736183e-03        1.000
      2    100   2.373445e-03        1.367
      3     66   2.819970e-03        1.624
      4     50   3.249487e-03        1.872
      5     40   3.480802e-03        2.005
      6     33   3.813454e-03        2.196
      7     28   4.153946e-03        2.393
      8     25   4.339944e-03        2.500
*     9     22   4.616688e-03        2.659
     10     20   4.780900e-03        2.754

CPMC energy = -30.242987282123806 +/- 0.004616687980895957; elapsed=3165.3 s
saved /mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T8_w32_NOplan_NOstart_s1234_walkers.npz: 261 snapshots, 260 blocks
```

</details>

<details>
<summary>U2: <code>/mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T16_w32_NOplan_NOstart_s1234.log</code></summary>

```text
jax 0.11.0, backend gpu, device NVIDIA A100-SXM4-80GB; linalg=batched, walker_qr=cholesky, energy=blocked
L=100 (50,50), U=8.0
MPO site   0 / 100 .. D = 6
... (MPO construction: 100 'MPO site' lines, D = 6 throughout) ...
trial saved to /mnt/home/fnappi/trot_mps/trot/gmps/trial_cache/L100_n50-50_t1_U8_chi16_sw30_seed0.npz
DMRG Davidson energy=-32.364238072212; dense-MPS expectation=-32.364090108229
trial bonds: [1, 4, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4, 1]
H|trial> compressed bonds (charge-labelled): [1, 4, 16, 56, 77, 69, 73, 73, 70, 77, 73, 76, 76, 76, 78, 78, 75, 77, 70, 73, 72, 70, 77, 73, 76, 76, 76, 78, 77, 77, 77, 78, 77, 75, 77, 69, 73, 75, 76, 71, 72, 76, 74, 77, 77, 77, 75, 77, 78, 77, 78, 77, 78, 77, 78, 77, 78, 77, 75, 77, 78, 77, 74, 76, 71, 73, 74, 73, 73, 70, 77, 77, 77, 75, 76, 76, 76, 78, 78, 75, 77, 70, 72, 74, 70, 77, 73, 76, 78, 77, 76, 76, 75, 77, 67, 70, 73, 53, 16, 4, 1]
trial natural orbitals: alpha gap n_N - n_N+1 = 0.158
plan reference: natural determinant; gates 579, 578
walkers start from the natural determinant, E=45.063059982767; orbital-plan infidelity 1.6e-09, 1.6e-09
walker truncation reference discarded weights: 1.666e-11, 1.709e-11
walker channel bonds: [1, 2, 4, 8, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 4, 2, 1]
conversion circuit: {'spins': 1, 'ops': 1251, 'gates': 579, 'moves': 672, 'closed_form_batches': 1240, 'qr_calls': 852, 'eigh_calls': 194, 'max_qr': 20, 'max_eigh': 20, 'eigh_over_32': 0, 'max_bond': 32, 'dynamic_chi': None}; spin-batched=False
note: spins converted separately (their orbital plans differ in particle number or gate sequence)
overlap plan: {'exact_entries': 110636, 'padded_entries': 286910, 'transitions': 2432, 'env_entries': 286910, 'contraction_fma': 17566676, 'max_pads': (11, 11, 4)}
energy plan:  {'exact_entries': 480920, 'padded_entries': 1940324, 'transitions': 4914, 'env_entries': 1940324, 'contraction_fma': 194775277, 'max_pads': (11, 11, 14)}
memory model: {'step_bytes_per_walker': 25082240, 'energy_bytes_per_walker': 39938176, 'data_bytes': 6586960}; device limit 76764151808; n_chunks 1 (energy 1)
initial overlap 2.246700e-04, local energy -32.5875888621 (191.9 s incl. compile)
self-check vs NumPy channel_mps: relative error alpha 3.3e-13, beta 3.1e-13
saved the DMRG trial to /mnt/ceph/users/fnappi/trot_walkers/L100_U8/dmrg_trial_L100_U8_chi16.npz
walker snapshots: 261 x 400 walkers -> /mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T16_w32_NOplan_NOstart_s1234_walkers.npz (8.4 GB)
compiled run_blocks (1 blocks) in 546.5 s; memory {'temp_bytes': 2699208360, 'argument_bytes': 38593392, 'output_bytes': 32011352}
[eql    1/260]  E_chunk -32.4518787839  W 3.973360e+02  nodes          0  t     20.4 s
[eql    2/260]  E_chunk -32.4068720860  W 3.948211e+02  nodes          0  t     37.9 s
[eql    3/260]  E_chunk -32.3893083067  W 3.944160e+02  nodes          0  t     54.5 s
... (254 per-block lines omitted; every block is in blocks.jsonl) ...
[blk  258/260]  E_chunk -32.4261305888  W 4.006138e+02  nodes          0  t   3945.9 s
[blk  259/260]  E_chunk -32.4259184671  W 4.003590e+02  nodes          0  t   3962.3 s
[blk  260/260]  E_chunk -32.4214279472  W 4.003576e+02  nodes          0  t   3978.3 s
throughput 522.8 walker-steps/s over 3978.3 s (compile excluded)

Rejected 0 outlier blocks.

Final blocking analysis:
mu: -32.40626778155059  SE*: 0.003036910921627488  95% CI: (-32.41222012695698, -32.4003154361442)
selection: near_maximum_fallback  plateau_found: False

Blocking SE curve (ratio LOO):
      B      G             SE   SE/SE(B=1)
      1    200   9.683969e-04        1.000
      2    100   1.358589e-03        1.403
      3     66   1.664910e-03        1.719
      4     50   1.915224e-03        1.978
      5     40   2.133192e-03        2.203
      6     33   2.349153e-03        2.426
      7     28   2.537492e-03        2.620
      8     25   2.714992e-03        2.804
      9     22   2.866932e-03        2.960
*    10     20   3.036911e-03        3.136

CPMC energy = -32.40626778155059 +/- 0.0030369109216274877; elapsed=4533.7 s
saved /mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T16_w32_NOplan_NOstart_s1234_walkers.npz: 261 snapshots, 260 blocks
```

</details>

<details>
<summary>U3: <code>/mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T32_w32_NOplan_NOstart_s1234.log</code></summary>

```text
jax 0.11.0, backend gpu, device NVIDIA A100-SXM4-80GB; linalg=batched, walker_qr=cholesky, energy=blocked
L=100 (50,50), U=8.0
MPO site   0 / 100 .. D = 6
... (MPO construction: 100 'MPO site' lines, D = 6 throughout) ...
trial saved to /mnt/home/fnappi/trot_mps/trot/gmps/trial_cache/L100_n50-50_t1_U8_chi32_sw30_seed0.npz
DMRG Davidson energy=-32.536644793813; dense-MPS expectation=-32.536555141977
trial bonds: [1, 4, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 4, 1]
H|trial> compressed bonds (charge-labelled): [1, 4, 16, 64, 151, 153, 155, 151, 152, 153, 149, 154, 150, 155, 154, 153, 156, 155, 158, 155, 156, 155, 156, 154, 150, 156, 157, 156, 157, 155, 155, 155, 157, 155, 157, 155, 155, 159, 158, 159, 158, 158, 155, 158, 158, 158, 158, 158, 158, 158, 158, 158, 153, 157, 156, 156, 156, 157, 156, 157, 156, 157, 156, 158, 156, 158, 155, 158, 158, 158, 158, 158, 158, 158, 153, 155, 156, 155, 157, 155, 158, 155, 157, 157, 150, 155, 156, 153, 154, 155, 155, 153, 154, 152, 156, 154, 151, 64, 16, 4, 1]
trial natural orbitals: alpha gap n_N - n_N+1 = 0.137
plan reference: natural determinant; gates 645, 645
walkers start from the natural determinant, E=55.734541353016; orbital-plan infidelity 1.4e-09, 1.5e-09
walker truncation reference discarded weights: 2.761e-10, 2.733e-10
walker channel bonds: [1, 2, 4, 8, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 4, 2, 1]
conversion circuit: {'spins': 2, 'ops': 1381, 'gates': 645, 'moves': 736, 'closed_form_batches': 1305, 'qr_calls': 916, 'eigh_calls': 334, 'max_qr': 20, 'max_eigh': 20, 'eigh_over_32': 0, 'max_bond': 32, 'dynamic_chi': None}; spin-batched=True
overlap plan: {'exact_entries': 220374, 'padded_entries': 675897, 'transitions': 2924, 'env_entries': 675897, 'contraction_fma': 52926312, 'max_pads': (11, 11, 7)}
energy plan:  {'exact_entries': 990115, 'padded_entries': 4939692, 'transitions': 5696, 'env_entries': 4939692, 'contraction_fma': 745746518, 'max_pads': (11, 11, 27)}
memory model: {'step_bytes_per_walker': 34557584, 'energy_bytes_per_walker': 52190192, 'data_bytes': 29039792}; device limit 76613156864; n_chunks 1 (energy 1)
initial overlap -1.237231e-04, local energy -32.7414200933 (109.5 s incl. compile)
self-check vs NumPy channel_mps: relative error alpha 6.2e-13, beta 6.1e-13
saved the DMRG trial to /mnt/ceph/users/fnappi/trot_walkers/L100_U8/dmrg_trial_L100_U8_chi32.npz
walker snapshots: 261 x 400 walkers -> /mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T32_w32_NOplan_NOstart_s1234_walkers.npz (8.4 GB)
compiled run_blocks (1 blocks) in 305.4 s; memory {'temp_bytes': 4452822184, 'argument_bytes': 61046224, 'output_bytes': 32011352}
[eql    1/260]  E_chunk -32.5763280140  W 3.962541e+02  nodes          0  t     24.5 s
[eql    2/260]  E_chunk -32.5523837693  W 3.941346e+02  nodes          0  t     45.9 s
[eql    3/260]  E_chunk -32.5457901994  W 3.943650e+02  nodes          0  t     66.4 s
... (254 per-block lines omitted; every block is in blocks.jsonl) ...
[blk  258/260]  E_chunk -32.5405266269  W 4.005096e+02  nodes          0  t   4710.6 s
[blk  259/260]  E_chunk -32.5403318600  W 4.005531e+02  nodes          0  t   4729.7 s
[blk  260/260]  E_chunk -32.5412007710  W 4.003268e+02  nodes          0  t   4748.6 s
throughput 438.0 walker-steps/s over 4748.6 s (compile excluded)

Rejected 0 outlier blocks.

Final blocking analysis:
mu: -32.54050533999875  SE*: 0.0001598135389349334  95% CI: (-32.540818574535066, -32.54019210546244)
selection: near_maximum_fallback  plateau_found: False

Blocking SE curve (ratio LOO):
      B      G             SE   SE/SE(B=1)
      1    200   7.272568e-05        1.000
      2    100   9.148509e-05        1.258
      3     66   1.087646e-04        1.496
      4     50   1.158192e-04        1.593
      5     40   1.270464e-04        1.747
      6     33   1.387899e-04        1.908
      7     28   1.489687e-04        2.048
      8     25   1.497816e-04        2.060
*     9     22   1.598135e-04        2.197
     10     20   1.542589e-04        2.121

CPMC energy = -32.54050533999875 +/- 0.00015981353893493343; elapsed=5059.0 s
saved /mnt/ceph/users/fnappi/trot_walkers/L100_U8/L100_U8_T32_w32_NOplan_NOstart_s1234_walkers.npz: 261 snapshots, 260 blocks
```

</details>

<details>
<summary>U4: <code>/mnt/ceph/users/fnappi/trot_walkers/L100_U8_dt0.05/L100_U8_T8_w32_NOplan_NOstart_s1234_dt0.05.log</code></summary>

```text
jax 0.11.0, backend gpu, device NVIDIA A100-SXM4-80GB; linalg=batched, walker_qr=cholesky, energy=blocked
L=100 (50,50), U=8.0
trial loaded from /mnt/home/fnappi/trot_mps/trot/gmps/trial_cache/L100_n50-50_t1_U8_chi8_sw30_seed0.npz
DMRG Davidson energy=-29.971545036105; dense-MPS expectation=-29.970995640566
trial bonds: [1, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 1]
H|trial> compressed bonds (charge-labelled): [1, 4, 16, 24, 34, 35, 25, 35, 35, 28, 38, 33, 28, 38, 33, 33, 38, 28, 35, 35, 28, 38, 33, 33, 38, 28, 35, 35, 28, 38, 33, 35, 35, 33, 38, 32, 38, 33, 33, 38, 37, 38, 32, 38, 37, 38, 37, 38, 33, 35, 35, 35, 35, 35, 35, 35, 35, 35, 33, 38, 32, 38, 33, 35, 35, 35, 35, 28, 38, 33, 35, 35, 30, 38, 30, 35, 35, 28, 38, 33, 30, 38, 30, 33, 38, 28, 35, 35, 28, 38, 33, 28, 38, 33, 28, 38, 32, 24, 16, 4, 1]
trial natural orbitals: alpha gap n_N - n_N+1 = 0.142
plan reference: natural determinant; gates 511, 510
walkers start from the natural determinant, E=47.234695682678; orbital-plan infidelity 1.5e-09, 1.6e-09
walker truncation reference discarded weights: 2.328e-15, 2.266e-15
walker channel bonds: [1, 2, 4, 8, 8, 16, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 16, 8, 8, 4, 2, 1]
conversion circuit: {'spins': 1, 'ops': 1117, 'gates': 511, 'moves': 606, 'closed_form_batches': 1168, 'qr_calls': 780, 'eigh_calls': 59, 'max_qr': 20, 'max_eigh': 20, 'eigh_over_32': 0, 'max_bond': 32, 'dynamic_chi': None}; spin-batched=False
note: spins converted separately (their orbital plans differ in particle number or gate sequence)
overlap plan: {'exact_entries': 56071, 'padded_entries': 119970, 'transitions': 1764, 'env_entries': 119970, 'contraction_fma': 6921256, 'max_pads': (10, 10, 2)}
energy plan:  {'exact_entries': 232785, 'padded_entries': 751895, 'transitions': 3560, 'env_entries': 751895, 'contraction_fma': 61350628, 'max_pads': (10, 10, 8)}
memory model: {'step_bytes_per_walker': 19043584, 'energy_bytes_per_walker': 28941792, 'data_bytes': 1524048}; device limit 76764151808; n_chunks 1 (energy 1)
initial overlap 2.640806e-04, local energy -30.1362029012 (23.0 s incl. compile)
self-check vs NumPy channel_mps: relative error alpha 8.8e-14, beta 9.2e-14
saved the DMRG trial to /mnt/ceph/users/fnappi/trot_walkers/L100_U8_dt0.05/dmrg_trial_L100_U8_chi8.npz
walker snapshots: 261 x 400 walkers -> /mnt/ceph/users/fnappi/trot_walkers/L100_U8_dt0.05/L100_U8_T8_w32_NOplan_NOstart_s1234_dt0.05_walkers.npz (8.4 GB)
compiled run_blocks (1 blocks) in 448.6 s; memory {'temp_bytes': 1657370280, 'argument_bytes': 33530480, 'output_bytes': 32011352}
[eql    1/260]  E_chunk -30.0141696191  W 4.520952e+02  nodes          0  t     12.5 s
[eql    2/260]  E_chunk -30.0295276875  W 4.521876e+02  nodes          0  t     23.0 s
[eql    3/260]  E_chunk -30.0397541285  W 4.560506e+02  nodes          0  t     33.6 s
... (254 per-block lines omitted; every block is in blocks.jsonl) ...
[blk  258/260]  E_chunk -30.3096771548  W 4.922152e+02  nodes          0  t   2939.6 s
[blk  259/260]  E_chunk -30.3154385464  W 4.892231e+02  nodes          0  t   2951.7 s
[blk  260/260]  E_chunk -30.3179561628  W 4.875337e+02  nodes          0  t   2963.6 s
throughput 701.9 walker-steps/s over 2963.6 s (compile excluded)

Rejected 0 outlier blocks.

Final blocking analysis:
mu: -30.28455152750903  SE*: 0.01114283902598934  95% CI: (-30.306391491999975, -30.262711563018094)
selection: near_maximum_fallback  plateau_found: False

Blocking SE curve (ratio LOO):
      B      G             SE   SE/SE(B=1)
      1    200   4.295551e-03        1.000
      2    100   5.878829e-03        1.369
      3     66   7.165342e-03        1.668
      4     50   8.130114e-03        1.893
      5     40   8.811423e-03        2.051
      6     33   9.651412e-03        2.247
      7     28   1.067212e-02        2.484
*     8     25   1.114284e-02        2.594
      9     22   1.162679e-02        2.707
     10     20   1.169182e-02        2.722

CPMC energy = -30.284551527509034 +/- 0.011142839025989344; elapsed=3419.1 s
saved /mnt/ceph/users/fnappi/trot_walkers/L100_U8_dt0.05/L100_U8_T8_w32_NOplan_NOstart_s1234_dt0.05_walkers.npz: 261 snapshots, 260 blocks
```

</details>

<details>
<summary>U5: <code>/mnt/ceph/users/fnappi/trot_walkers/L100_U8_dt0.05/L100_U8_T16_w32_NOplan_NOstart_s1234_dt0.05.log</code></summary>

```text
jax 0.11.0, backend gpu, device NVIDIA A100-SXM4-80GB; linalg=batched, walker_qr=cholesky, energy=blocked
L=100 (50,50), U=8.0
trial loaded from /mnt/home/fnappi/trot_mps/trot/gmps/trial_cache/L100_n50-50_t1_U8_chi16_sw30_seed0.npz
DMRG Davidson energy=-32.364238072212; dense-MPS expectation=-32.364090108229
trial bonds: [1, 4, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4, 1]
H|trial> compressed bonds (charge-labelled): [1, 4, 16, 56, 77, 69, 73, 73, 70, 77, 73, 76, 76, 76, 78, 78, 75, 77, 70, 73, 72, 70, 77, 73, 76, 76, 76, 78, 77, 77, 77, 78, 77, 75, 77, 69, 73, 75, 76, 71, 72, 76, 74, 77, 77, 77, 75, 77, 78, 77, 78, 77, 78, 77, 78, 77, 78, 77, 75, 77, 78, 77, 74, 76, 71, 73, 74, 73, 73, 70, 77, 77, 77, 75, 76, 76, 76, 78, 78, 75, 77, 70, 72, 74, 70, 77, 73, 76, 78, 77, 76, 76, 75, 77, 67, 70, 73, 53, 16, 4, 1]
trial natural orbitals: alpha gap n_N - n_N+1 = 0.158
plan reference: natural determinant; gates 579, 578
walkers start from the natural determinant, E=45.063059982767; orbital-plan infidelity 1.6e-09, 1.6e-09
walker truncation reference discarded weights: 1.666e-11, 1.709e-11
walker channel bonds: [1, 2, 4, 8, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 4, 2, 1]
conversion circuit: {'spins': 1, 'ops': 1251, 'gates': 579, 'moves': 672, 'closed_form_batches': 1240, 'qr_calls': 852, 'eigh_calls': 194, 'max_qr': 20, 'max_eigh': 20, 'eigh_over_32': 0, 'max_bond': 32, 'dynamic_chi': None}; spin-batched=False
note: spins converted separately (their orbital plans differ in particle number or gate sequence)
overlap plan: {'exact_entries': 110636, 'padded_entries': 286910, 'transitions': 2432, 'env_entries': 286910, 'contraction_fma': 17566676, 'max_pads': (11, 11, 4)}
energy plan:  {'exact_entries': 480920, 'padded_entries': 1940324, 'transitions': 4914, 'env_entries': 1940324, 'contraction_fma': 194775277, 'max_pads': (11, 11, 14)}
memory model: {'step_bytes_per_walker': 25082240, 'energy_bytes_per_walker': 39938176, 'data_bytes': 6586960}; device limit 76764151808; n_chunks 1 (energy 1)
initial overlap 2.246700e-04, local energy -32.5875888621 (26.9 s incl. compile)
self-check vs NumPy channel_mps: relative error alpha 3.3e-13, beta 3.1e-13
saved the DMRG trial to /mnt/ceph/users/fnappi/trot_walkers/L100_U8_dt0.05/dmrg_trial_L100_U8_chi16.npz
walker snapshots: 261 x 400 walkers -> /mnt/ceph/users/fnappi/trot_walkers/L100_U8_dt0.05/L100_U8_T16_w32_NOplan_NOstart_s1234_dt0.05_walkers.npz (8.4 GB)
compiled run_blocks (1 blocks) in 516.7 s; memory {'temp_bytes': 2699208360, 'argument_bytes': 38593392, 'output_bytes': 32011352}
[eql    1/260]  E_chunk -32.3776461949  W 4.418486e+02  nodes          0  t     19.6 s
[eql    2/260]  E_chunk -32.3733250653  W 4.408665e+02  nodes          0  t     35.4 s
[eql    3/260]  E_chunk -32.3717342787  W 4.417618e+02  nodes          0  t     50.9 s
... (254 per-block lines omitted; every block is in blocks.jsonl) ...
[blk  258/260]  E_chunk -32.4319199479  W 4.859033e+02  nodes          0  t   4086.2 s
[blk  259/260]  E_chunk -32.4320902916  W 4.841760e+02  nodes          0  t   4101.8 s
[blk  260/260]  E_chunk -32.4272861332  W 4.862981e+02  nodes          0  t   4117.7 s
throughput 505.1 walker-steps/s over 4117.7 s (compile excluded)

Rejected 0 outlier blocks.

Final blocking analysis:
mu: -32.46055142635136  SE*: 0.004884452979376149  95% CI: (-32.470124954190936, -32.45097789851178)
selection: near_maximum_fallback  plateau_found: False

Blocking SE curve (ratio LOO):
      B      G             SE   SE/SE(B=1)
      1    200   1.696772e-03        1.000
      2    100   2.324190e-03        1.370
      3     66   2.826026e-03        1.666
      4     50   3.233048e-03        1.905
      5     40   3.596447e-03        2.120
      6     33   3.832267e-03        2.259
      7     28   4.087520e-03        2.409
      8     25   4.446697e-03        2.621
      9     22   4.521596e-03        2.665
*    10     20   4.884453e-03        2.879

CPMC energy = -32.46055142635136 +/- 0.004884452979376149; elapsed=4642.3 s
saved /mnt/ceph/users/fnappi/trot_walkers/L100_U8_dt0.05/L100_U8_T16_w32_NOplan_NOstart_s1234_dt0.05_walkers.npz: 261 snapshots, 260 blocks
```

</details>


### A.3 Old trot-native rotated runs O1, O2 (Slurm log from the trial setup on)

The lines above these in the Slurm logs are the environment check, the script's source and the pyscf UHF output. Errors for O1 and O2 are Gamma-method SEs; their blocking SEs are similar (O1: 1.26e-3).

<details>
<summary>O1: <code>trot/gmps/slurm/slurm-7154096.out</code></summary>

```text
DMRG trial chi 8: Davidson -29.9715450361, <psi|H|psi> = -29.9709956406; rotated by 90 deg about y and projected onto (50, 50): sector weight 0.173475, <T|H|T> = -29.9759763706, bonds max 162 (unrotated 8)
trial_spin_check K = 1 for this trial: sector weight 0.173475 (difference 1.6e-14), energy -29.9759763706 (difference 7.1e-15)
MPS trial: norb=100, nelec=(50, 50), bonds [1, 4, 13, 22, 30, 38, 46, 54, 62, 70, 77, 86, 94, 101, 110, 118, 125, 134, 138, 146, 146, 151, 152, 152, 153, 154, 154, 154, 156, 155, 156, 158, 160, 156, 159, 160, 159, 160, 158, 159, 156, 157, 156, 157, 158, 159, 158, 159, 160, 162, 160, 162, 160, 162, 160, 162, 160, 162, 158, 157, 158, 157, 158, 158, 160, 162, 160, 156, 157, 154, 156, 154, 156, 140, 154, 152, 154, 148, 147, 148, 144, 126, 138, 134, 125, 118, 110, 102, 94, 85, 78, 70, 61, 54, 46, 37, 30, 22, 13, 4, 1]
  projected onto the walkers' sector, which holds 0.173475 of the norm
  <T|H|T>/<T|T> = -29.975976370613 (blocked kernel, H|T> bonds max 681)
walker plan: adaptive gates 291, 291; reference natural; walker bonds max 64
  channel a: reference discarded weight 0.000e+00
  channel b: reference discarded weight 0.000e+00
  walkers start from the natural determinant; orbital-plan infidelity 2.1e-11, 2.1e-11
  overlap environment entries {'dense': 794754, 'exact_blocks': 13477, 'padded_blocks': 36628, 'transitions': 2810}, dense/padded 21.70x
[chunks] selecting n_chunks automatically: allocator_limit=73208.0 MiB, budget=69547.6 MiB, probe_blocks=40, walkers_per_data_shard=400.
[chunks] n_chunks=1: compiler estimate 1010.6 MiB (compiled in 1054.4 s).
[chunks] selected n_chunks=1.

Equilibration:

        block           E_blk             W        nodes      t[s]
[eql    0/200]  -30.3662170173  4.000000e+02           0       0.0
[eql   40/200]  -30.2684194572  4.004262e+02         200     126.3
[eql   80/200]  -30.2078607303  4.014844e+02         434     249.9
[eql  120/200]  -30.1998430574  4.014543e+02         669     373.5
[eql  160/200]  -30.2001021766  4.013186e+02         914     497.1
[eql  200/200]  -30.1939653566  4.012438e+02        1158     620.7

Sampling:

        block           E_avg       E_err         E_block             W         nodes    dt[s/bl]     t[s]
[blk   40/400]  -30.1862216607   1.306e-03    -30.1862216607  4.011875e+02        1410      3.094     744.9
[blk   80/400]  -30.1849359445   1.736e-03    -30.1836531936  4.021148e+02        1681      3.100     868.9
[blk  120/400]  -30.1855682023   1.210e-03    -30.1868339032  4.012750e+02        1933      3.096     992.7
[blk  160/400]  -30.1866940146   1.212e-03    -30.1900718162  4.014824e+02        2176      3.100    1116.7
[blk  200/400]  -30.1877293781   1.706e-03    -30.1918747061  4.011397e+02        2396      3.099    1240.7
[blk  240/400]  -30.1889808118   1.987e-03    -30.1952435740  4.010813e+02        2623      3.097    1364.6
[blk  280/400]  -30.1887007413   1.731e-03    -30.1870201230  4.013335e+02        2858      3.099    1488.5
[blk  320/400]  -30.1886810039   1.475e-03    -30.1885428229  4.013174e+02        3097      3.095    1612.3
[blk  360/400]  -30.1881095450   1.417e-03    -30.1835354878  4.011571e+02        3321      3.099    1736.3
[blk  400/400]  -30.1885449802   1.306e-03    -30.1924553636  4.022190e+02        3547      3.098    1860.2

Rejected 0 outlier blocks.

Final statistical analysis:
  mean                    = -30.188544980203
  Gamma SE [primary]       = 1.306435e-03
  Gamma reliable          = yes
  Gamma window W          = 14
  tau_int                 = 3.4971550094128796
  effective samples       = 57.189343755619525
  Blocking SE [diagnostic] = 1.264183e-03
  Blocking B              = 17
  Blocking selection      = near_maximum_fallback (plateau_found=False)
  Reported method         = gamma (reliable=yes)

L100_U8_T8_w32_nw400_rot90_uhf_s1234_dt0.005: CPMC E = -30.18854498 +/- 0.00130643 (gamma); projected trial -29.97597637; DMRG reference -32.54577492
timing: setup 8 s (UHF, trial, projection); first block 1408 s after the run started (ops, H|T>, compile, 1 block); 3.09 s/block (2592 walker-steps/s)
projected wall time for 200 + 400 blocks (1 compile(s)): 54 min; suggested --time=02:00:00
saved /mnt/ceph/users/fnappi/trot_walkers/L100_U8_rot90/L100_U8_T8_w32_nw400_rot90_uhf_s1234_dt0.005_result.json, /mnt/ceph/users/fnappi/trot_walkers/L100_U8_rot90/results.jsonl, L100_U8_T8_w32_nw400_rot90_uhf_s1234_dt0.005_blocks.npz (3277 s total)
finish: Thu Oct  1 10:28:26 PM EDT 2026  rc=0
```

</details>

<details>
<summary>O2: <code>trot/gmps/slurm/slurm-7154097.out</code></summary>

```text
DMRG trial chi 16: Davidson -32.3642380722, <psi|H|psi> = -32.3640901082; rotated by 90 deg about y and projected onto (50, 50): sector weight 0.330270, <T|H|T> = -32.3698168368, bonds max 226 (unrotated 16)
trial_spin_check K = 1 for this trial: sector weight 0.330270 (difference 1.6e-14), energy -32.3698168368 (difference -5.0e-14)
MPS trial: norb=100, nelec=(50, 50), bonds [1, 4, 16, 36, 57, 74, 90, 106, 122, 137, 154, 168, 176, 186, 186, 194, 202, 201, 210, 207, 210, 206, 209, 206, 210, 214, 212, 216, 212, 220, 216, 220, 218, 220, 219, 226, 220, 226, 219, 222, 218, 225, 218, 225, 218, 225, 218, 224, 218, 224, 218, 224, 218, 224, 218, 224, 218, 224, 218, 225, 218, 225, 218, 225, 216, 220, 216, 220, 214, 216, 213, 216, 213, 216, 212, 214, 212, 212, 210, 204, 205, 202, 206, 201, 200, 197, 196, 192, 180, 170, 154, 138, 122, 105, 90, 74, 58, 36, 16, 4, 1]
  projected onto the walkers' sector, which holds 0.330270 of the norm
  <T|H|T>/<T|T> = -32.369816836846 (blocked kernel, H|T> bonds max 895)
walker plan: adaptive gates 291, 291; reference natural; walker bonds max 64
  channel a: reference discarded weight 0.000e+00
  channel b: reference discarded weight 0.000e+00
  walkers start from the natural determinant; orbital-plan infidelity 2.1e-11, 2.1e-11
  overlap environment entries {'dense': 1170914, 'exact_blocks': 26674, 'padded_blocks': 70228, 'transitions': 2818}, dense/padded 16.67x
[chunks] selecting n_chunks automatically: allocator_limit=73208.0 MiB, budget=69547.6 MiB, probe_blocks=40, walkers_per_data_shard=400.
[chunks] n_chunks=1: compiler estimate 1198.7 MiB (compiled in 1045.0 s).
[chunks] selected n_chunks=1.

Equilibration:

        block           E_blk             W        nodes      t[s]
[eql    0/200]  -32.4858833379  4.000000e+02           0       0.0
[eql   40/200]  -32.4393591257  3.998245e+02           1     133.5
[eql   80/200]  -32.4214564892  4.000249e+02           2     263.2
[eql  120/200]  -32.4133735686  4.002662e+02           9     392.7
[eql  160/200]  -32.4129623545  4.000953e+02          14     522.5
[eql  200/200]  -32.4094491725  4.000668e+02          24     652.3

Sampling:

        block           E_avg       E_err         E_block             W         nodes    dt[s/bl]     t[s]
[blk   40/400]  -32.4077758068   7.883e-04    -32.4077758068  4.000912e+02          25      3.248     782.8
[blk   80/400]  -32.4094043590   1.075e-03    -32.4110328197  4.001137e+02          28      3.244     912.6
[blk  120/400]  -32.4099430736   1.046e-03    -32.4110200929  4.002547e+02          36      3.248    1042.5
[blk  160/400]  -32.4087741795   1.284e-03    -32.4052667530  4.000683e+02          37      3.246    1172.3
[blk  200/400]  -32.4081973515   1.174e-03    -32.4058897675  4.000848e+02          41      3.244    1302.1
[blk  240/400]  -32.4083535842   9.606e-04    -32.4091348178  4.000865e+02          42      3.246    1431.9
[blk  280/400]  -32.4084299932   8.388e-04    -32.4088884951  4.000747e+02          45      3.247    1561.8
[blk  320/400]  -32.4083924757   7.452e-04    -32.4081298344  4.000818e+02          48      3.244    1691.6
[blk  360/400]  -32.4089230727   8.588e-04    -32.4131676780  4.001230e+02          54      3.247    1821.4
[blk  400/400]  -32.4091403043   8.746e-04    -32.4110955380  4.000783e+02          61      3.245    1951.3

Rejected 0 outlier blocks.

Final statistical analysis:
  mean                    = -32.409140304332
  Gamma SE [primary]       = 8.745887e-04
  Gamma reliable          = no
  Gamma window W          = 31
  tau_int                 = 10.370736124124834
  effective samples       = 19.28503411968527
  Blocking SE [diagnostic] = 5.621946e-04
  Blocking B              = 14
  Blocking selection      = near_maximum_fallback (plateau_found=False)
  Reported method         = gamma (reliable=no)
  Gamma warning           = effective sample size (19.3) is below the requested minimum (20.0)

L100_U8_T16_w32_nw400_rot90_uhf_s1234_dt0.005: CPMC E = -32.40914030 +/- 0.00087459 (gamma); projected trial -32.36981684; DMRG reference -32.54577492
timing: setup 31 s (UHF, trial, projection); first block 1694 s after the run started (ops, H|T>, compile, 1 block); 3.24 s/block (2471 walker-steps/s)
projected wall time for 200 + 400 blocks (1 compile(s)): 61 min; suggested --time=02:15:00
saved /mnt/ceph/users/fnappi/trot_walkers/L100_U8_rot90/L100_U8_T16_w32_nw400_rot90_uhf_s1234_dt0.005_result.json, /mnt/ceph/users/fnappi/trot_walkers/L100_U8_rot90/results.jsonl, L100_U8_T16_w32_nw400_rot90_uhf_s1234_dt0.005_blocks.npz (3678 s total)
finish: Thu Oct  1 11:30:43 PM EDT 2026  rc=0
```

</details>


### A.4 Benchmarks (Slurm logs, setup and timing lines)

<details>
<summary>job 7160376: <code>trot/gmps/slurm/slurm-7160376.out</code></summary>

```text
args:   --L 100 --U 8 --trial-chi 8 --chi-w 32 --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 --trial-rotation 0 --rotated-trial projected --trot --profile /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/trace_rot0_T8 --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/rot0_T8.jsonl
trial natural orbitals: alpha gap n_N - n_N+1 = 0.142
plan reference: natural determinant; gates 511, 510
walkers start from the natural determinant, E=47.234695682678; orbital-plan infidelity 1.5e-09, 1.6e-09
walker truncation reference discarded weights: 2.328e-15, 2.266e-15
overlap plan: {'exact_entries': 56071, 'padded_entries': 119970, 'transitions': 1764, 'env_entries': 119970, 'contraction_fma': 6921256, 'max_pads': (10, 10, 2)}
energy plan:  {'exact_entries': 232785, 'padded_entries': 751895, 'transitions': 3560, 'env_entries': 751895, 'contraction_fma': 61350628, 'max_pads': (10, 10, 8)}
memory model: {'step_bytes_per_walker': 19043584, 'energy_bytes_per_walker': 28941792, 'data_bytes': 1524048}; device limit 76613156864; n_chunks 1 (energy 1)
 walkers chunks compile s   ms/step  walker-steps/s   GFLOP/s  %peak  temp GB model GB energy ms
         trace: 222332 kernels per call, mean 11.3 us, GPU busy 10% of the wall time; classes (s) other 1.059, solver 0.713, fusion 0.467, gemm 0.220, copy 0.064
     400      1     192.8    524.42           762.8      16.7   0.09     1.44     7.62    336.96
            21.5%      830 x    652.8 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 32, 32, 16> >(int, int, int, b
            16.0%    15590 x     25.9 us  void jax::cuda::(anonymous namespace)::ProductOfElementaryHouseholderReflectorsSmallBatche
             9.8%     3640 x     68.1 us  void geqr2_batch_kernel_shmem<double, double, 8, 32>(int, int, int, double* const*, int, d
             9.0%     4290 x     52.7 us  void geqr2_batch_kernel_shmem<double, double, 16, 16>(int, int, int, double* const*, int, 
             4.5%     1980 x     56.9 us  void batch_parallel_jacobi_algo1<batch_syevj_params<double, 16, 16, 8> >(int, int, int, ba
             3.3%     3760 x     22.2 us  void geqr2_batch_kernel_shmem<double, double, 4, 64>(int, int, int, double* const*, int, d
```

</details>

<details>
<summary>job 7160377: <code>trot/gmps/slurm/slurm-7160377.out</code></summary>

```text
args:   --L 100 --U 8 --trial-chi 16 --chi-w 32 --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 --trial-rotation 0 --rotated-trial projected --trot --profile /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/trace_rot0_T16 --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/rot0_T16.jsonl
trial natural orbitals: alpha gap n_N - n_N+1 = 0.158
plan reference: natural determinant; gates 579, 578
walkers start from the natural determinant, E=45.063059982767; orbital-plan infidelity 1.6e-09, 1.6e-09
walker truncation reference discarded weights: 1.666e-11, 1.709e-11
overlap plan: {'exact_entries': 110636, 'padded_entries': 286910, 'transitions': 2432, 'env_entries': 286910, 'contraction_fma': 17566676, 'max_pads': (11, 11, 4)}
energy plan:  {'exact_entries': 480920, 'padded_entries': 1940324, 'transitions': 4914, 'env_entries': 1940324, 'contraction_fma': 194775277, 'max_pads': (11, 11, 14)}
memory model: {'step_bytes_per_walker': 25082240, 'energy_bytes_per_walker': 39938176, 'data_bytes': 6586960}; device limit 76613156864; n_chunks 1 (energy 1)
 walkers chunks compile s   ms/step  walker-steps/s   GFLOP/s  %peak  temp GB model GB energy ms
         trace: 272352 kernels per call, mean 15.7 us, GPU busy 13% of the wall time; classes (s) solver 1.754, other 1.305, fusion 0.762, gemm 0.392, copy 0.076
     400      1     258.1    879.77           454.7      20.0   0.10     2.54    10.03    603.82
            32.1%     2110 x    652.7 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 32, 32, 16> >(int, int, int, b
            12.6%    17030 x     31.7 us  void jax::cuda::(anonymous namespace)::ProductOfElementaryHouseholderReflectorsSmallBatche
             7.5%     5650 x     56.6 us  void geqr2_batch_kernel_shmem<double, double, 16, 16>(int, int, int, double* const*, int, 
             6.0%     3700 x     69.5 us  void geqr2_batch_kernel_shmem<double, double, 8, 32>(int, int, int, double* const*, int, d
             4.0%     1460 x    118.0 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 16, 16, 8> >(int, int, int, ba
             3.9%     2260 x     74.0 us  void batch_parallel_jacobi_algo1<batch_syevj_params<double, 16, 16, 8> >(int, int, int, ba
```

</details>

<details>
<summary>job 7160378: <code>trot/gmps/slurm/slurm-7160378.out</code></summary>

```text
args:   --L 100 --U 8 --trial-chi 8 --chi-w 32 --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 --trial-rotation 90 --rotated-trial projected --trot --profile /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/trace_rot90_T8 --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/rot90_T8.jsonl
trial rotated by 90 deg about y and projected onto (50,50): sector weight 0.173475, bonds max 162
trial natural orbitals: alpha gap n_N - n_N+1 = 0.014
plan reference: natural determinant; gates 841, 841
walkers start from the natural determinant, E=75.180562744263; orbital-plan infidelity 1.9e-09, 1.9e-09
walker truncation reference discarded weights: 2.059e-06, 2.059e-06
overlap plan: {'exact_entries': 159321, 'padded_entries': 573390, 'transitions': 4368, 'env_entries': 573390, 'contraction_fma': 39462744, 'max_pads': (11, 11, 6)}
energy plan:  {'exact_entries': 640863, 'padded_entries': 2690389, 'transitions': 6980, 'env_entries': 2690389, 'contraction_fma': 278450354, 'max_pads': (11, 11, 16)}
memory model: {'step_bytes_per_walker': 35868896, 'energy_bytes_per_walker': 52542880, 'data_bytes': 10521568}; device limit 76613156864; n_chunks 1 (energy 1)
 walkers chunks compile s   ms/step  walker-steps/s   GFLOP/s  %peak  temp GB model GB energy ms
         trace: 239432 kernels per call, mean 39.2 us, GPU busy 28% of the wall time; classes (s) solver 5.747, other 1.553, fusion 1.262, gemm 0.769, copy 0.064
     400      1     198.6   1895.93           211.0      24.3   0.12     4.70    14.35   1187.83
            50.2%     3450 x   1366.7 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 32, 32, 16> >(int, int, int, b
            10.3%     4310 x    223.5 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 16, 16, 8> >(int, int, int, ba
            10.0%    11620 x     80.7 us  void jax::cuda::(anonymous namespace)::ProductOfElementaryHouseholderReflectorsSmallBatche
             4.0%     5420 x     68.7 us  void geqr2_batch_kernel_shmem<double, double, 16, 16>(int, int, int, double* const*, int, 
             1.6%     7320 x     20.0 us  gemm_fusion_dot_6544
             1.4%     1850 x     70.5 us  void geqr2_batch_kernel_shmem<double, double, 8, 32>(int, int, int, double* const*, int, d
```

</details>

<details>
<summary>job 7160379: <code>trot/gmps/slurm/slurm-7160379.out</code></summary>

```text
args:   --L 100 --U 8 --trial-chi 16 --chi-w 32 --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 --trial-rotation 90 --rotated-trial projected --trot --profile /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/trace_rot90_T16 --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/rot90_T16.jsonl
trial rotated by 90 deg about y and projected onto (50,50): sector weight 0.330270, bonds max 226
trial natural orbitals: alpha gap n_N - n_N+1 = 0.016
plan reference: natural determinant; gates 852, 852
walkers start from the natural determinant, E=74.197425143235; orbital-plan infidelity 1.8e-09, 1.8e-09
walker truncation reference discarded weights: 3.581e-06, 3.581e-06
overlap plan: {'exact_entries': 310133, 'padded_entries': 1026106, 'transitions': 4312, 'env_entries': 1026106, 'contraction_fma': 82441890, 'max_pads': (10, 10, 9)}
energy plan:  {'exact_entries': 1370815, 'padded_entries': 5356148, 'transitions': 6860, 'env_entries': 5356148, 'contraction_fma': 800054546, 'max_pads': (10, 10, 30)}
memory model: {'step_bytes_per_walker': 42830784, 'energy_bytes_per_walker': 55301792, 'data_bytes': 46398224}; device limit 76613156864; n_chunks 1 (energy 1)
 walkers chunks compile s   ms/step  walker-steps/s   GFLOP/s  %peak  temp GB model GB energy ms
         trace: 240417 kernels per call, mean 44.0 us, GPU busy 31% of the wall time; classes (s) solver 6.368, fusion 1.620, other 1.540, gemm 0.987, copy 0.064
     400      1     199.3   2138.78           187.0      28.8   0.15     6.13    17.13   1506.89
            51.1%     3670 x   1473.1 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 32, 32, 16> >(int, int, int, b
             8.8%    11640 x     79.9 us  void jax::cuda::(anonymous namespace)::ProductOfElementaryHouseholderReflectorsSmallBatche
             8.3%     3980 x    221.4 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 16, 16, 8> >(int, int, int, ba
             3.5%     5540 x     66.6 us  void geqr2_batch_kernel_shmem<double, double, 16, 16>(int, int, int, double* const*, int, 
             1.4%     7540 x     20.0 us  gemm_fusion_dot_6587
             1.2%     1850 x     70.5 us  void geqr2_batch_kernel_shmem<double, double, 8, 32>(int, int, int, double* const*, int, d
```

</details>

<details>
<summary>job 7160380: <code>trot/gmps/slurm/slurm-7160380.out</code></summary>

```text
args:   --L 100 --U 8 --trial-chi 8 --chi-w 32 --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 --trial-rotation 90 --rotated-trial as_is --trot --profile /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/trace_rot90asis_T8 --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/rot90asis_T8.jsonl
trial rotated by 90 deg about y, used as it is (particle-number labels): bonds max 8
trial natural orbitals: alpha gap n_N - n_N+1 = 0.014
plan reference: natural determinant; gates 841, 841
walkers start from the natural determinant, E=75.180562744263; orbital-plan infidelity 1.9e-09, 1.9e-09
walker truncation reference discarded weights: 2.059e-06, 2.059e-06
overlap plan: {'exact_entries': 159383, 'padded_entries': 573454, 'transitions': 4368, 'env_entries': 573454, 'contraction_fma': 39463912, 'max_pads': (11, 11, 6)}
energy plan:  {'exact_entries': 641599, 'padded_entries': 2690919, 'transitions': 6980, 'env_entries': 2690919, 'contraction_fma': 278478174, 'max_pads': (11, 11, 16)}
memory model: {'step_bytes_per_walker': 35869920, 'energy_bytes_per_walker': 52542880, 'data_bytes': 10555520}; device limit 76613156864; n_chunks 1 (energy 1)
 walkers chunks compile s   ms/step  walker-steps/s   GFLOP/s  %peak  temp GB model GB energy ms
         trace: 239477 kernels per call, mean 39.1 us, GPU busy 27% of the wall time; classes (s) solver 5.724, other 1.549, fusion 1.264, gemm 0.769, copy 0.064
     400      1     223.3   1890.98           211.5      24.4   0.13     4.70    14.35   1183.01
            50.2%     3450 x   1361.9 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 32, 32, 16> >(int, int, int, b
            10.2%     4310 x    222.1 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 16, 16, 8> >(int, int, int, ba
            10.0%    11620 x     80.6 us  void jax::cuda::(anonymous namespace)::ProductOfElementaryHouseholderReflectorsSmallBatche
             4.0%     5420 x     68.4 us  void geqr2_batch_kernel_shmem<double, double, 16, 16>(int, int, int, double* const*, int, 
             1.6%     7320 x     20.0 us  gemm_fusion_dot_6549
             1.4%     1850 x     70.1 us  void geqr2_batch_kernel_shmem<double, double, 8, 32>(int, int, int, double* const*, int, d
```

</details>

<details>
<summary>job 7160381: <code>trot/gmps/slurm/slurm-7160381.out</code></summary>

```text
args:   --L 100 --U 8 --trial-chi 16 --chi-w 32 --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 --trial-rotation 90 --rotated-trial as_is --trot --profile /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/trace_rot90asis_T16 --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/rot90asis_T16.jsonl
trial rotated by 90 deg about y, used as it is (particle-number labels): bonds max 16
trial natural orbitals: alpha gap n_N - n_N+1 = 0.016
plan reference: natural determinant; gates 852, 852
walkers start from the natural determinant, E=74.197425143235; orbital-plan infidelity 1.8e-09, 1.8e-09
walker truncation reference discarded weights: 3.581e-06, 3.581e-06
overlap plan: {'exact_entries': 310351, 'padded_entries': 1026438, 'transitions': 4312, 'env_entries': 1026438, 'contraction_fma': 82453652, 'max_pads': (10, 10, 9)}
energy plan:  {'exact_entries': 1379984, 'padded_entries': 5385642, 'transitions': 6860, 'env_entries': 5385642, 'contraction_fma': 806213302, 'max_pads': (10, 10, 31)}
memory model: {'step_bytes_per_walker': 42836096, 'energy_bytes_per_walker': 55301792, 'data_bytes': 47174416}; device limit 76613156864; n_chunks 1 (energy 1)
 walkers chunks compile s   ms/step  walker-steps/s   GFLOP/s  %peak  temp GB model GB energy ms
         trace: 240472 kernels per call, mean 44.1 us, GPU busy 31% of the wall time; classes (s) solver 6.390, fusion 1.617, other 1.539, gemm 0.987, copy 0.064
     400      1     200.3   2134.43           187.4      28.9   0.15     6.13    17.13   1507.92
            51.2%     3670 x   1478.5 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 32, 32, 16> >(int, int, int, b
             8.8%    11640 x     79.8 us  void jax::cuda::(anonymous namespace)::ProductOfElementaryHouseholderReflectorsSmallBatche
             8.3%     3980 x    221.9 us  void batch_parallel_jacobi_algo2<batch_syevj_params<double, 16, 16, 8> >(int, int, int, ba
             3.5%     5540 x     66.8 us  void geqr2_batch_kernel_shmem<double, double, 16, 16>(int, int, int, double* const*, int, 
             1.4%     7540 x     20.1 us  gemm_fusion_dot_6592
             1.2%     1850 x     70.6 us  void geqr2_batch_kernel_shmem<double, double, 8, 32>(int, int, int, double* const*, int, d
```

</details>

<details>
<summary>job 7161621: <code>trot/gmps/slurm/slurm-7161621.out</code></summary>

```text
args:   --L 100 --U 8 --trial-chi 8 --chi-w 32 --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 --trial-rotation 90 --rotated-trial as_is --natural-rdm1 before --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/rot90asis_NObefore_T8.jsonl
trial rotated by 90 deg about y, used as it is (particle-number labels): bonds max 8
natural orbitals (plan reference, bond plans, walker start) from the trial's rdm1 before the rotation
trial natural orbitals: alpha gap n_N - n_N+1 = 0.142
plan reference: natural determinant; gates 511, 510
walkers start from the natural determinant, E=47.234695682678; orbital-plan infidelity 1.5e-09, 1.6e-09
walker truncation reference discarded weights: 2.328e-15, 2.266e-15
overlap plan: {'exact_entries': 159540, 'padded_entries': 604438, 'transitions': 4588, 'env_entries': 604438, 'contraction_fma': 42040364, 'max_pads': (10, 10, 6)}
energy plan:  {'exact_entries': 640222, 'padded_entries': 2849878, 'transitions': 7352, 'env_entries': 2849878, 'contraction_fma': 302087212, 'max_pads': (10, 10, 16)}
memory model: {'step_bytes_per_walker': 36738368, 'energy_bytes_per_walker': 53967136, 'data_bytes': 11166056}; device limit 76613156864; n_chunks 1 (energy 1)
 walkers chunks compile s   ms/step  walker-steps/s   GFLOP/s  %peak  temp GB model GB energy ms
     400      1     230.3    681.35           587.1      30.7   0.16     4.92    14.70    572.62
```

</details>

<details>
<summary>job 7161623: <code>trot/gmps/slurm/slurm-7161623.out</code></summary>

```text
args:   --L 100 --U 8 --trial-chi 16 --chi-w 32 --walkers 400 --steps 5 --repeats 3 --dmrg-sweeps 30 --trial-rotation 90 --rotated-trial as_is --natural-rdm1 before --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_bench/rot90asis_NObefore_T16.jsonl
trial rotated by 90 deg about y, used as it is (particle-number labels): bonds max 16
natural orbitals (plan reference, bond plans, walker start) from the trial's rdm1 before the rotation
trial natural orbitals: alpha gap n_N - n_N+1 = 0.158
plan reference: natural determinant; gates 579, 578
walkers start from the natural determinant, E=45.063059982767; orbital-plan infidelity 1.6e-09, 1.6e-09
walker truncation reference discarded weights: 1.666e-11, 1.709e-11
overlap plan: {'exact_entries': 323748, 'padded_entries': 1242854, 'transitions': 4658, 'env_entries': 1242854, 'contraction_fma': 105471508, 'max_pads': (11, 11, 9)}
energy plan:  {'exact_entries': 1430385, 'padded_entries': 6551664, 'transitions': 7462, 'env_entries': 6551664, 'contraction_fma': 1035245720, 'max_pads': (11, 11, 31)}
memory model: {'step_bytes_per_walker': 49545776, 'energy_bytes_per_walker': 64695456, 'data_bytes': 51419512}; device limit 76613156864; n_chunks 1 (energy 1)
 walkers chunks compile s   ms/step  walker-steps/s   GFLOP/s  %peak  temp GB model GB energy ms
     400      1     295.8   1147.12           348.7      41.5   0.21     7.42    19.82   1112.70
```

</details>
