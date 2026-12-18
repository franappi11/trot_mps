# Handoff for the cluster agent: wall-free warm-start trials for the L=100 CPMC runs (2026-10-05)

You are picking up the L=100 Hubbard-chain CPMC study on rusty. Background is in
[`L100_rotated_trial_runs.md`](L100_rotated_trial_runs.md) (runs R1–R4, U1–U5, O1–O2). This note explains
what was found since that report, which runs the user will submit, and what to check in their output.

## 1. The question

**What was seen.** The L=100, U=8 runs plateau above the DMRG reference E_ref = −32.5458 (χ=200):
- T16 is about +0.14 above, rotated or not;
- T8 is about +2.3 above, and slightly worse when rotated.

The unrotated runs had **0 node encounters**, so the constrained-path condition never acted.

**What was expected.** On small systems the 90° spin rotation of the trial (projected onto S_z = 0, or used as it
is) removes most of the bias.

## 2. Findings (laptop, 2026-10-04/05)

### 2.1 The rotation works when the trial has no domain walls

L=8 U=8 (exact walkers, 100 walkers, τ≈24) and L=16 U=8, from `rotated_dmrg_trial_study.py`:

| System | Trial | Plain CPMC − ref | Rotated CPMC − ref |
|---|---|---|---|
| L=8 | UHF | +0.065 ± 0.185 | −0.004 ± 0.011 |
| L=8 | DMRG χ=2 (Néel) | +0.485 | +0.030 |
| L=8 | DMRG χ=6 | +0.030 | +0.0025 |
| L=16 | DMRG χ=6 | +0.061 | +0.0007 |

The trial energy does not predict the bias. The χ=2 Néel trial has the same variational energy plain and
rotated, yet its bias drops 16×.

### 2.2 Low-χ random-start DMRG at large L has domain walls, and the rotation cannot fix them

A domain wall is a sign change of the staggered magnetisation m_i = (−1)^i ⟨S^z_i⟩, which is a localized
spinon. Each wall costs about 0.24 in trial energy (L=32, χ=4). A global rotation fixes the global spin direction
but not localized walls.

| Trials | Walls |
|---|---|
| L ≤ 16, all χ | 0 |
| L=64 random start, χ = 6 / 8 / 12 / 16 | 30 / 14 / 6 / 4 |
| L=100 cluster T16 | 4, at bonds ≈ 13, 32, 70, 87 |
| L=100 cluster T8 | many |
| L=100 cluster T32 | 0 |

**Controlled test**: L=32, U=8, χ=6, walker χ=16. The same method and bond, with different DMRG seeds:

| χ=6 trial | Walls | Plain CPMC − ref | Rotated CPMC − ref |
|---|---|---|---|
| seed 0 | 0 | +0.106 | **+0.0049** (−95%) |
| seed 1 | 6 | +0.234 | **+0.202** (−14%; same plateau shape as L=100 T16) |

### 2.3 The fix: warm-start DMRG trials

The recipe:
1. Run random-start DMRG at χ=32 with **30 sweeps**, which ends wall-free.
2. Compress it to the target χ with pyblock3 `mps.compress(max_bond_dim=χ)`.
3. Re-optimise at χ: 12 sweeps, noise 1e-6, then 2 sweeps without noise.

Code: `warm_dmrg` in `rotated_dmrg_trial_study.py`; files built by `build_warm_trials.py`. The source must be
wall-free: χ=32 with 14 sweeps, and χ=64/128 random starts with 14 sweeps, all still have walls.

L=100, U=8 results:

| Trial | Walls | E_var − E_ref | Cluster trial it replaces |
|---|---|---|---|
| warm χ=16 | 0 | 0.023 (exact singlet) | T16: 0.18, 4 walls |
| warm χ=8 | 0 | 0.26 (99.5% singlet after the 90° rotation) | T8: 2.57, many walls |

The files, in mps_cpmc_gpu's trial-cache format (keys `A{i}`, `q{i}`, `energy`; gitignored, so the user copies
them by hand):
```
trot/gmps/trial_cache_warm/L100_n50-50_t1_U8_chi16_sw30_seed0.npz
trot/gmps/trial_cache_warm/L100_n50-50_t1_U8_chi8_sw30_seed0.npz
```
`mps_cpmc_gpu._trial_cache_file` builds this name from `--trial-chi`, `--dmrg-sweeps 30` and the default
`dmrg_seed=0`. With `--trial-cache trial_cache_warm` the driver loads the file and skips DMRG. If the file is
missing, **it runs a random-start DMRG instead and writes the cache.** So check that the log says
`trial loaded from .../trial_cache_warm/...` and not `trial saved to`.

### 2.4 A bias without walls or nodes: a poor guiding function (resolved 2026-10-05)

**What was seen.** The L=8 χ=4 DMRG singlet trial has 0 walls and E_var − E0 = +0.53. Its runs have 0 nodes and
exact walkers, yet CPMC sits at +0.073 to +0.082. This was independent of dt, walker number, clip, cap, seed and
propagator, while the exact mixed estimator from the same start reaches E0.

**The cause is statistical: infinite variance from a poor importance function.** The MPS code is not involved.

| Test | Result |
|---|---|
| The same trial as a dense 4900-amplitude vector, through trot's `cpmc_slow` with no MPS code | +0.07324 ± 0.00796, identical |
| MPS overlap and local energy of every walker along a trajectory, against exact enumeration | agree to ~1e-13 |
| No population control, cap off, 4000 walkers | below |

In the no-population-control run, the mean walker weight matches its exact expectation ⟨T\|e^{−τ(H−E_T)}\|φ0⟩/⟨T\|φ0⟩
to 0.1% up to τ=1. It then falls behind (0.97 at τ=2, 0.87 at τ=3.5) while the energy runs about 0.05–0.08 high.
At τ=4 one walker jumps to about 1000× the mean weight, the effective sample size drops from 2164 to 14, and the
estimate swings to −2.2.

The expectation is exact, but the weights are heavy-tailed (the infinite-variance problem of Shi & Zhang, PRE 93,
033303, 2016). The trial under-weights regions of walker space where the ground state has weight. The rare walkers
that reach those regions carry the missing weight, which builds up to the 1000× spikes. Normal runs almost never
contain such a walker, at roughly 1 per 10⁴ walker·τ, so they settle at the "spike-free" value.

These are not near-node events. A zero-free guide built from the same trial, sqrt(⟨T\|φ⟩² + ε²⟨T\|H\|φ⟩²), let
walkers cross T's nodes, and none ever did (sign exactly −1 at every checkpoint, ε = 0.05 / 0.2 / 1). Yet the leak
and the bias stayed: +0.072 / +0.028 ± 0.024 / +0.050 ± 0.011. So no reweighting built from this one trial
fixes it; only a better trial does.

**Proof.** Run the same projection guided by a near-exact DMRG χ=64 state, and get the χ=4 mixed energy by
reweighting each walker by ⟨T\|φ⟩/⟨G\|φ⟩, where T is the χ=4 trial and G the χ=64 guide:

| τ | Guided by χ=4 | Guided by χ=64, χ=4 energy reweighted | Exact |
|---|---|---|---|
| 1.5 | +0.118 | +0.067 ± 0.010 | +0.067 |
| 2.5 | +0.123 | +0.035 ± 0.011 | +0.036 |

**χ ladder at L=8, U=8** (single trial; 400 walkers, τ≈24; `rotated_dmrg_trial_study.py --ladder`; data in
`study_runs/chi_ladder_L8_U8.jsonl`):

| Trial χ | E_var − E0 | Plain CPMC − E0 | Rotated CPMC − E0 | Weight missing at τ=4, plain |
|---|---|---|---|---|
| 2 (Néel) | +2.42 | +0.519 ± 0.012 | +0.008 ± 0.009 | 58% |
| 3 | +1.23 | +0.028 ± 0.017 | −0.007 ± 0.004 | 0% |
| 4 (singlet) | +0.53 | +0.073 ± 0.012 | singlet: same | 16% |
| 5 = 6 (same state) | +0.10 / +0.026 rotated | +0.042 ± 0.004 | +0.0008 ± 0.0011 | 1% |
| 8 | +0.005 | +0.0009 ± 0.0006 | not run (singlet) | 0% |
| 12 | +0.003 | +0.0009 ± 0.0002 | +0.0004 ± 0.0002 | 0% |

There are two separate effects:
1. **Heavy-tailed weights** (χ=2 plain, χ=4). The no-population-control leak test catches these. Neither the trial
   energy nor a guide built from the same trial predicts or fixes them.
2. **Spin-broken trials** (χ=5/6 plain). Small leak and slow projection; the 90° rotation removes this bias.

Every rotated or singlet trial with E_var − E0 ≲ 0.03 at L=8 (≈ 0.004 per site) gave a bias ≤ 0.001. The
remaining ~0.001 is probably dt / population control; it was not checked.

**For the cluster runs.**
- "0 node encounters" does not mean "exact".
- Warm χ=16 (0.0002 per site) is far inside the L=8 safe range. Warm χ=8 rotated (0.0026 per site) is near its
  edge. Extrapolating from L=8 to L=100 is not proven.
- A trial with a large variational error can bias CPMC through its role as importance function, even without
  walls.
- W16 (E_var error 0.023) should be little affected. W8 (0.26) may keep some residual bias of this kind.
- **Signs of it in a log:** rare blocks far below the plateau, very uneven walker weights, and a plateau that
  does not move with dt or walker number.
- **Do not interpret a small leftover bias in W16 or W8 as walls without checking the trial's walls first.**

### 2.5 Code state, for context

- HEAD is `8c94844` (`gmps_pt`). The study scripts and this note are not committed yet; the user will commit or
  copy them.
- trot now has three ways to use a spin-rotated MPS trial. All give identical CPMC runs to ~1e-13 against the
  rotated GhfTrial:
  - projection: `make_mps_trial(rotate_spin(...))`;
  - the S_z-conserving MPO: `trot/trial/mps_rotation.rotate_spin_mpo`;
  - as it is, without S_z labels: `RotatedMpsTrial`.

  The GPU script's `--rotated-trial projected | as_is` corresponds to the first and third.
- **Laptop benchmark (trot-native code).** JIT compile time dominates at L ≥ 32: about 280 s at L=32 and about
  1850 s at L=64, with up to 38 GB peak RSS. The as-is trial keeps the input bond; the projected one grows from
  16 to 392 at L=64. Per-walker cost is dominated by the walker-to-MPS conversion, not by the trial contraction.

## 3. The runs the user will submit

These use R1–R4's settings plus the warm cache, from `/mnt/home/fnappi/trot_mps/trot/gmps`.

**Prerequisites:**
1. Copy the two npz files to `trot/gmps/trial_cache_warm/` on rusty.
2. Pull or copy the scripts.
3. Optionally, check the trials (section 4).

```bash
cd /mnt/home/fnappi/trot_mps/trot/gmps
A100=(--gpus-per-task=a100-sxm4-80gb:1 --constraint="a100-80gb&sxm4" --cpus-per-task=3 --mem=48G)
RUN=(--L 100 --U 8 --chi-w 32 --walkers 400 --eql 200 --blocks 400 --steps 20 --dt 0.005 --dmrg-sweeps 30
     --plan-reference natural --walker-start natural --trial-cache trial_cache_warm --tag-suffix _warm_dt0.005
     --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_warm)

# W16: wall-free singlet, no rotation needed
sbatch -J cpmc_warm_T16 --time=05:00:00 "${A100[@]}" --export=ALL,TARGET=run_mps_sweep_gpu.py run_mps_gpu.sh \
    --trial-chi 16 "${RUN[@]}"
# W8: plain
sbatch -J cpmc_warm_T8  --time=04:00:00 "${A100[@]}" --export=ALL,TARGET=run_mps_sweep_gpu.py run_mps_gpu.sh \
    --trial-chi 8 "${RUN[@]}"
# W8r: rotated as it is, natural orbitals before the rotation (the report's recommended plan)
sbatch -J cpmc_warm_T8r --time=05:00:00 "${A100[@]}" --export=ALL,TARGET=run_mps_sweep_gpu.py run_mps_gpu.sh \
    --trial-chi 8 --trial-rotation 90 --rotated-trial as_is --natural-rdm1 before "${RUN[@]}"
```

**Optional W32r.** The existing T32 trial already has 0 walls. It uses the default cache `trial_cache`,
`--dmrg-sweeps 30` as in U3, and needs about 20 s per block:
```bash
sbatch -J cpmc_rot_T32 --time=06:00:00 "${A100[@]}" --export=ALL,TARGET=run_mps_sweep_gpu.py run_mps_gpu.sh \
    --L 100 --U 8 --trial-chi 32 --chi-w 32 --walkers 400 --eql 200 --blocks 400 --steps 20 --dt 0.005 \
    --dmrg-sweeps 30 --plan-reference natural --walker-start natural --trial-rotation 90 --rotated-trial as_is \
    --natural-rdm1 before --tag-suffix _dt0.005 --out /mnt/ceph/users/fnappi/trot_walkers/L100_U8_warm
```

**Time limits** come from the report's costs: 10–20 s per block for 600 blocks, plus setup and compile. Raise
them if the log shows slower blocks.

## 4. Checking the trials (CPU, a few seconds)

```python
import sys; sys.path.insert(0, "trot/gmps")
import numpy as np
from trot.config import configure_once; configure_once()
from trot.trial.mps import one_rdm
from rotated_dmrg_trial_study import domain_walls
for chi in (8, 16):
    f = np.load(f"trot/gmps/trial_cache_warm/L100_n50-50_t1_U8_chi{chi}_sw30_seed0.npz")
    A = [f[f"A{i}"] for i in range(100)]
    walls, max_m, _ = domain_walls(np.stack(one_rdm(A)))
    print(chi, "walls", walls, "max |m|", round(max_m, 3), "E", float(f["energy"]))   # expect walls 0
```
Expected energies: −32.5227 for χ=16 (stored value −32.52268, E_ref + 0.023) and about −32.29 for χ=8
(E_ref + 0.26).

## 5. What to report back

For each run:
- mean energy, blocking error, and E − E_ref (E_ref = −32.5458);
- total node encounters;
- whether the block energies still drift in the last quarter;
- s / block, and whether the trial was loaded from the cache.

Compare against the old trials: T16 about +0.14, T8 about +2.3, T8 rotated about +2.4.

What the domain-wall hypothesis predicts:

| Run | Prediction |
|---|---|
| W16 | bias far below +0.14, ideally ≲ 0.01 (the L=32 wall-free rotated runs reached +0.005) |
| W8r | bias far below +2.3, and comparable to W16 or somewhat above |
| W8 plain | a moderate bias, like the L=32 wall-free plain run (+0.1) |
| W32r | bias ≲ 0.005 |

If W16 still sits several hundredths above E_ref with 0 walls and 0 nodes, that is the open residual bias of
section 2.4, not walls. Flag it to the user rather than chasing it on the cluster.
