# Symmetric walks and symmetric trials in MPS-CPMC: 4x4, 6x6 and 8x8

Status: 2026-12-11, 16:00. This is the follow-up to [symmetrizing_walkers_README.md](symmetrizing_walkers_README.md), the
4x4 notebook study. Everything in sections 2–6 and 8 is final. The CPMC batch in section 7 is still running, so its
numbers are snapshots.

The question: on the 4x4, symmetrizing the walkers cut the CPMC error by 4x. Does that carry over to the doped 6x6 and
8x8? If not, why not, and can a symmetric trial be built instead?

## Summary

- **The 4x4 gain comes from the estimator, not from the walk.** P_B1 T's mixed estimator, measured on walkers sampled
  with the plain trial T, already gives the B1 walk's energy: −10.1085(36) against −10.1076(18). The walk itself, with
  P T in the importance function and the constraint, changes the population by +0.001(4). It only shortens the
  autocorrelation and the error bar. All five 4x4 pairs show the same split (section 2).
- **This works on the 4x4 because the walkers see all eight copies of the trial, with B1's signs.** The median
  ⟨T|gW⟩/⟨T|W⟩ is C2 +0.84, σx +0.59, σd −0.38, C4 −0.27. The trial's largest component outside B1 is A1 (22%), and
  only the x↔y operations (σd, σd', C4, C4³) remove it.
- **On the 6x6, symmetric walks gain at most about 0.04, against a bias of 0.40–0.45.**
  - seedu8 trial (bond 256, C2v-symmetric): C2v+ −0.037(16), B1 −0.032(13) at walker bond 32 (section 4).
  - Walked T256 trial (no symmetry): all 17 symmetric walks at walker bond 32 are equal to plain or worse, by up to
    +0.14.
- **Why the 6x6 copies don't help (section 5).** There are three regimes:
  - *x↔y copies invisible.* The walkers never see them on any row-major 6x6 trial (median |r| ≈ 0.002).
  - *C2 and σx/σy copies visible, but nothing to gain.* The walkers see them only on trials that are already nearly
    C2v-symmetric, so P T ≈ T.
  - *Copies seen with random sign.* On a trial with no symmetry, P T and T have opposite signs on up to 18% of the
    walkers. The constraint changes and the energy gets worse.

  Choosing another irrep does not fix this: both signs of every operation were run (section 5.2).
- **The data point to B1 as the 6x6 ground-state irrep.** Walks with χ(σd) = −1 are 0.06–0.13 lower than those with
  χ(σd) = +1. The converged high-bond trials are even under C2 and σx (with the spin flip). The 4x4 ground state is B1
  exactly. The irrep choice was therefore not the problem; the wrong irrep makes things worse.
- **On a row-major path, a bond-256 trial cannot be made symmetric (section 6).**
  - The exact x↔y sum A ± σd A is isotropic, but every fit back to bond 256 returns kinetic h − v ≈ −5.2 to −6.0.
  - Alternating projections reach 83–99% symmetric weight, but ⟨H⟩ rises by 0.7–3.5 at bond 256 (0.2–0.5 at bond
    512) and the overlap with T falls to 0.44–0.69.
  - Targeted truncation (keeping vertical-bond correlations) does not change h − v.

  The anisotropy comes from the bond budget of the row-major path: every cut crosses 6 vertical bonds and 1 horizontal.
- **The diagonal path (sites ordered by x + y) does not solve it.** It makes one diagonal mirror visible, but it hides
  σx, σy, C4 and C2. That mirror removes A1 and B2, which are only 3–7% of these trials. The diagonal trials are worse
  in CPMC at the same bond (section 7).
- **The 8x8 estimator-only probe of 2026-12-09 was a fair test after all.** It found −0.015 from σx/σy and nothing from
  the x↔y operations. On the 4x4 the estimator alone reproduces the walk's gain, so no symmetric walk is expected to help
  at 8x8 either (section 8).
- **Preliminary: the largest effect today is not symmetry.** Trials compressed from bond 1024 to 256 sit 0.2–0.4 lower
  in CPMC than converged 256 trials, although their ⟨T|H|T⟩ is higher (section 7).
- **Open question.** On the converged October 256 trial, the C2v+ walk is 0.15–0.2 below the plain walk so far. Nothing
  above predicts this: the trial's C2, σx and σy copies are invisible (≤ 0.02), and its C2v projection removes only 5% of
  the trial error. The finals come at about 20:00, then the estimator/population split.

## 1. Setup

| | |
|---|---|
| 6x6 model | open 6x6 square, sites `y * L + x` (row-major), t = 1, U = 8, (16, 16) electrons |
| 6x6 reference | E_ref = −23.5158, block2 DMRG at bond 8000 (variational; `uhf_dmrg_6x6_U8/state_00/dmrg_chi8000_from5000_block2*`). Plain MPS-CPMC with a compressed bond-1024 trial reached −23.5221(22) (2026-10-26, job 7311621), so the true E_0 is probably a little lower. The reference's own ⟨S·S⟩ is not perfectly x↔y-symmetric (asymmetry 2.8e-2; C2 3e-4, σx 5e-3). |
| 4x4 model | open 4x4 square, U = 8, (7, 7) electrons; E_FCI = −10.1218936956, in B1 |
| 6x6 CPMC | 128 walkers, dt = 0.01, 20 steps per block, 30 equilibration + 100 sampling blocks, walker bond 32 per channel (64 where stated), measurement bond 64, trial rotated by 90° about y |
| 4x4 CPMC (GPU reruns of the notebook) | 128 walkers, dt = 0.01, 10 steps per block, 50 + 200 blocks, walker bond 16 or exact, exact measurement |
| Errors | `gamma_analysis_ratio` on the weighted block energies |

**The walks** ([symmetric_walk.py](symmetric_walk.py), the notebook's `sym_field_sweep` as a module):
- A *symmetric walk* with combination S replaces T by P_S T = (1/|S|) Σ_{g∈S} χ(g) g T everywhere: in the importance
  function, the field choice, the constraint and the estimator. The images gW are the walker's orbital rows permuted.
  They are exact, and each is converted like any walker, so the projection of T is exact. Labels:
  - `B1`: all eight operations, with B1's characters;
  - `C2v+`: `A1@E,C2,sigma_x,sigma_y`;
  - `{E,σd}(−)`: E and σd, with χ(σd) = −1;
  - `sign@...`: arbitrary signs on a subgroup.
- Every block measures all eight images, so any combination's estimator can be recomputed on any run.

**The diagnostics** (`symmetric_walk.why`, `sym_walk_study.py compare`). A symmetric run is paired with the plain run on
the same trial and settings:
- *Estimator part:* P T's reweighted mixed estimator on the plain run's walkers, minus E_plain. This is what P T changes
  in the estimate alone.
- *Population part:* E_sym minus the estimator part's value. This is what walking with P T changes in the sampled
  population.
- *Walkers' view:* per operation g, r_g = ⟨T|gW⟩/⟨T|W⟩ at the measurement bond (median, 10–90%). The *share* is the
  median of ⟨T|P W⟩/⟨T|W⟩. The *node mismatch* is the fraction of walkers where ⟨T|P W⟩ and ⟨T|W⟩ differ in sign.
- *Sign flips:* the fraction of plain walkers whose reweighting factor is ≤ 0. Above about 5%, the reweighted estimator,
  and with it the estimator/population split, is unreliable; only the totals count.
- *Trial characters:* ⟨T|gT⟩ from [trial_point_group.py](trial_point_group.py), and ⟨T|F gT⟩ with F the global spin
  flip. The rotated trial is symmetric under g when either is close to ±1.

## 2. 4x4: the gain is in the estimator

From `sym_walk_study.py compare` (job 7665493), runs in `trot_walkers/sym_walk/20261209-173959/runs4`.

| trial (⟨T\|H\|T⟩) | walker bond | walk | plain | symmetric | difference | estimator | population |
|---|---|---|---|---|---|---|---|
| notebook DMRG 128, Néel (−9.8174) | 16 | B1 | −10.0320(80) | −10.1076(18) | −0.0757 | −0.0765 | +0.0008 |
| same | 16 | {E,σd}(−) | −10.0320(80) | −10.1004(39) | −0.0684 | −0.0665 | −0.0019 |
| same | exact | {E,σd}(−) | −10.0358(68) | −10.0979(38) | −0.0621 | −0.0579 | −0.0042 |
| UHF-seeded DMRG 128, rotated (−9.8088) | 16 | B1 (180 blocks, timed out) | −10.0591(37) | −10.1201(21) | −0.0609 | −0.0554 | −0.0056 |
| same | 16 | {E,σd}(−) | −10.0591(37) | −10.1024(22) | −0.0433 | −0.0368 | −0.0065 |

- **The population part is zero within errors in every pair.** It is about 2σ for the UHF-seeded trial. The B1 walk's
  real advantage is precision: error 0.0018 against 0.0080, and autocorrelation 2.0 against 4.9 blocks. The laptop
  notebook's plain run had not equilibrated.
- **The B1 walk with the UHF-seeded trial lands 0.0018 above E_FCI.**

Walkers' view on the plain runs (median r):

| trial | C2 | σx | σy | σd | σd' | C4 | share B1 | share A1 |
|---|---|---|---|---|---|---|---|---|
| Néel DMRG 128 | +0.84 | +0.59 | +0.67 | −0.38 | −0.37 | −0.27 | 0.60 | 0.22 |
| UHF-seeded DMRG 128 | +1.00 | +0.33 | +0.33 | −0.74 | −0.74 | −0.19 | 0.58 | 0.10 |

Every copy is seen, and with B1's sign. The trial-side screen agrees: C2 +1.00, σx +0.69 / +0.43, σd −0.41 / −0.72, B1
weight 0.60 / 0.59.

## 3. The 6x6 trials and their symmetry

Trial characters, given as plain ⟨T|gT⟩ / with spin flip ⟨T|F gT⟩ (bold where either is clearly nonzero). They come from
the `--characters-only` screens in `plots/point_group_sym/`. On the row-major path the x↔y copies of a trial are lossy:
their energy rises by 0.5–1.5 even at cap 4096. So the x↔y characters below are trial-side estimates; the walker-side
values in section 4 use exact images.

| trial | path, bond | converged | ⟨T\|H\|T⟩ | C2 | σx | σy | x↔y (σd, σd', C4) |
|---|---|---|---|---|---|---|---|
| walked T256 (`uhf_dmrg_6x6_U8/state_00/dmrg_chi256`, pyblock3, 20 sweeps) | row, 256 | no | −22.11853 | 0.00 | 0.00 | 0.00 | ≤ 0.013 |
| seedu8 (`seedu8_chi256`) | row, 256 | to ±1e-4 | −22.27274 | **0.944** | **0.601** (F) | **0.635** (F) | ≤ 0.002 |
| oct256 = UHF rank 0, October seed (`uhf10000/c256_chi256`) | row, 256 | yes | −22.43005 | 0.001 / 0.016 | 0.019 / 0.010 | 0.004 | σd' −0.136 (lossy copy), others ≤ 0.034 |
| neel256 = UHF rank 1, Néel (`uhf1000/c256_chi256`) | row, 256 | yes | −22.28499 | **0.913** | **0.577** (F) | **0.632** (F) | ≤ 0.001 |
| rank 2 | row, 256 | yes | −22.29530 | 0.073 | 0.069 (F) | **0.795** (F) | ≤ 0.004 |
| rank 4 | row, 256 | yes | −22.29186 | **0.996** | 0.069 (F) | 0.069 (F) | −0.035 |
| rank 5 | row, 256 | yes | −22.29362 | 0.299 | 0.181 (F) | 0.433 (F) | ≤ 0.006 |
| October 1024 | row, 1024 | yes | −23.08702 | **0.795** (F) | **0.942** (F) | **0.754** | ≤ 0.022 |
| Néel 1024 | row, 1024 | yes | −23.09945 | **0.995** (F) | **0.950** (F) | **0.946** | ≤ 0.017 |
| Néel 2048 | row, 2048 | yes | −23.28479 | **1.000** (F) | **0.974** (F) | **0.974** | ≈ −0.05 |
| Néel 2048 compressed to 1024 / 256 | row | – | −23.0338 / −21.7854 | **0.999 / 0.984** (F) | **0.958 / 0.876** (F) | **0.958 / 0.876** | ≈ −0.04 / −0.02 |
| October 1024 compressed to 256 (octw0) / targeted, weight 1 (octw1) | row | – | −22.0996 / −21.7547 | not screened | | | |
| Néel 1024 compressed to 256 (neelw0) / targeted, weight 1 (neelw1) | row | – | −22.0881 / −21.7626 | not screened | | | |
| T1024c (compressed, 2026-10-26) | row, 1024 | – | −23.02304 | **0.994** (F) | **0.956** (F) | **0.952** | ≈ −0.05 |
| October, diagonal path | diag, 256 | yes | −22.06632 | 0.00 | 0.017 (F) | 0.006 (F) | σd **−0.119**, σd' 0.006 |
| Néel, diagonal path | diag, 256 | yes | −22.28084 | – | – | – | σd **−0.877** (from the trial-sum job) |
| October, diagonal path | diag, 1024 | yes | −23.02359 | 0.156 (F) | 0.019 | 0.007 | σd' **−0.682**, σd −0.18 (F), C4 ≤ 0.014 |
| Néel, diagonal path | diag, 1024 | yes | −23.02311 | 0.162 (F) | 0.017 | 0.013 | σd' **−0.914**, σd −0.15 (F), C4 ≤ 0.013 |

"Converged" is the test of [dmrg_trial_su2_block2.py](dmrg_trial_su2_block2.py). It passes only if all of these hold:
full-sweep dE < 1e-6; projected remaining gain < 1e-5 (mean decay over 8 decreases); site pattern change < 1e-4;
1 − fidelity < 1e-6.

What the table shows:
- **At bond 256, converged trials from different UHF starts are different states with different symmetry.** October
  has none. Néel is C2v-symmetric (σx/σy only with the spin flip). Rank 2 keeps only σy, rank 4 only C2.
- **From bond 1024 on, the row-major trials are C2v-symmetric with the spin flip.**
- **No row-major trial shows an x↔y character.**
- **On the diagonal path exactly one diagonal mirror is visible.** σx, σy and C4 drop to ≤ 0.02, and C2 to ≤ 0.16 with
  the flip. The diagonal 1024 trials' irrep weights (with F) are B1 0.27 / 0.29, A2 0.24 / 0.27, E 0.42 / 0.41,
  A1 + B2 0.07 / 0.03.

## 4. 6x6 symmetric walks

### 4.1 Walked T256 (no symmetry), walker bond 32

Runs in `sym_walk/20261209-182130/runs6` and `20261209-190346/runs6`. Plain: −23.0692(108), +0.447 above E_ref.
Differences are symmetric minus plain; errors ±0.013–0.023.

| walk | symmetric | difference | | walk | symmetric | difference |
|---|---|---|---|---|---|---|
| B1 | −23.0571(121) | +0.012 | | A1 | −22.9431(70) | +0.126 |
| A2 | −23.0561(150) | +0.013 | | B2 | −22.9313(130) | +0.138 |
| C2v+ | −23.0381(109) | +0.031 | | {E,C4,C2,C4³}(+,+,+) / (−,+,−) | −23.0159 / −23.0213 | +0.053 / +0.048 |
| {E,σd}(−) | −23.0614(104) | +0.008 | | {E,σd}(+) | −22.9887(158) | +0.081 |
| {E,σd'}(−) | −23.0602(149) | +0.009 | | {E,σd'}(+) | −23.0046(139) | +0.065 |
| {E,C2}(−) | −23.0404(223) | +0.029 | | {E,C2}(+) | −23.0356(139) | +0.034 |
| {E,σx}(−) | −23.0447(146) | +0.025 | | {E,σx}(+) | −22.9942(128) | +0.075 |
| {E,σy}(−) | −23.0502(135) | +0.019 | | {E,σy}(+) | −23.0563(187) | +0.013 |

- **At walker bond 32, none of the 17 walks is better than plain.**
- **At walker bond 16, B1 was 0.041(16) below plain** (−23.0372 against −22.9960), while A1 was 0.080 above. At bond 16
  the images lose 60–78% of their overlap in conversion (median), against 11–17% at bond 32. So the bond-16 results are
  the less trustworthy ones.

### 4.2 seedu8 (C2v-symmetric, converged to ±1e-4)

Runs in `sym_walk/20261210-112347/cand6`. ⟨T|H|T⟩ −22.27274.

| walker bond | walk | E | E − E_ref | difference | estimator | population |
|---|---|---|---|---|---|---|
| 32 | plain | −23.0788(115) | +0.437 | | | |
| 32 | C2v+ | −23.1157(104) | +0.400 | −0.037 | −0.029 | −0.008 |
| 32 | B1 | −23.1110(67) | +0.405 | −0.032 | −0.071 | +0.039 |
| 64 | plain | −23.0969(175) | +0.419 | | | |
| 64 | C2v+ | −23.1056(141) | +0.410 | −0.009 | −0.022 | +0.013 |
| 64 | B1 (partial, still running) | −23.146(12) | +0.370 | −0.049 | −0.076 | +0.027 |

- **C2v+ at bond 32 is a 4x4-type gain, but small:** about 8% of the bias, mostly in the estimator.
- **B1 = C2v+ at bond 32.** The x↔y half adds nothing.
- **The B1 split is carried entirely by σx and σy** (−0.012 each); C2 and the x↔y operations give 0.

Cost per block at walker bond 32: plain 185 s, C2v+ 225 s, B1 331 s. At bond 64: plain 229 s, C2v+ 430 s, B1 744 s.

### 4.3 What the walkers see, 4x4 to 8x8

Median r = ⟨T|gW⟩/⟨T|W⟩ on the plain walkers; 10–90% ranges in brackets.

| trial | C2 | σx | σy | x↔y | share B1 | share A1 |
|---|---|---|---|---|---|---|
| 4x4 Néel DMRG 128 | +0.84 | +0.59 | +0.67 | σd −0.38, C4 −0.27 | 0.60 | 0.22 |
| 6x6 seedu8 | +0.97 [0.69, 1.27] | +0.57 [0.08, 1.46] | +0.58 | ≈ −0.002 [−0.20, +0.11] | 0.41 | 0.39 |
| 6x6 walked T256 | 0.00 [−0.39, +0.38] | −0.05 [−0.84, +0.67] | +0.01 [−0.40, +0.43] | ≈ −0.005 [−0.38, +0.28] | 0.12 | 0.11 |
| 8x8 production trial, bond 64 (12-09 probe, \|r\|) | 0.99 | 0.92 | 0.92 | 0.01–0.02 (20% > 0.1) | – | – |

The walkers' view follows the trial characters of section 3. The x↔y copies are invisible on every 6x6 and 8x8 trial.
On seedu8 the B1 and A1 shares are equal, so its walkers cannot tell B1 from A1.

## 5. Why the 6x6 copies do not help

### 5.1 Three regimes

| regime | where | walkers' view | effect |
|---|---|---|---|
| coherent | 4x4, all operations; 6x6 seedu8 C2/σx/σy; 8x8 C2/σx/σy | r has the irrep's sign on most walkers | estimator gain, population part ≈ 0; the gain is small when the trial is already nearly symmetric |
| random sign | 6x6 walked T256, every operation | median r ≈ 0, spread to ±0.4–0.8 | P T and T differ in sign on 2–8% (2 operations), 7–12% (4) or 14–18% (8) of the walkers; equal or worse |
| invisible | x↔y operations on every row-major 6x6 and 8x8 trial | \|r\| ≈ 0.002–0.02 | nothing |

**How random signs change the nodes.** With two operations, ⟨PT|W⟩ = ⟨T|W⟩ (1 + χ r)/2, so the walker's overlap
changes sign wherever χ r < −1.
- If r has a consistent sign and χ matches it, flips are rare (node mismatch ≤ 0.04 on the 4x4).
- If r is positive on some walkers and negative on others, χ = +1 and χ = −1 only change *which* walkers flip, not how
  many. More operations mean more random terms, and more flips.

**Why the signs are random.** The irrep fixes only the relative sign of the ground-state part of T and of its copy gT.
The rest of T, its error, maps to a different error in every copy. On a poor, symmetry-broken trial on 36 sites
(⟨T|H|T⟩ 1.40 above E_ref), the walkers' overlaps with the copies are dominated by those unrelated error parts. The irrep
shares on the plain walkers show this: about 1/8 for every irrep.
- Walker truncation is not the cause. seedu8 shows coherent C2 and σx ratios at the same walker and measurement bonds.

### 5.2 It is not the wrong irrep

Both signs of every operation were run on the walked T256 (table 4.1):

| operation | χ = +: difference / flips | χ = −: difference / flips |
|---|---|---|
| C2 | +0.034 / 0.037 | +0.029 / 0.036 |
| σx | +0.075 / 0.078 | +0.025 / 0.059 |
| σy | +0.013 / 0.037 | +0.019 / 0.040 |
| σd | +0.081 / 0.035 | +0.008 / 0.027 |
| σd' | +0.065 / 0.030 | +0.009 / 0.018 |
| all eight | A1 +0.126 / 0.18; B1 +0.012 / 0.15 | A2 +0.013 / 0.14; B2 +0.138 / 0.155 |

- **Flips are about the same for both signs**, which is the random-sign signature. A wrong irrep would show consistent
  ratios against the characters, as the 4x4 A1 run does, and the other sign would then help.
- **Neither sign helps.**
- **The sign of σd matters.** χ(σd) = −1 (B1, A2, σd−, σd'−) is 0.06–0.13 better than +1 (A1, B2, σd+, σd'+). The
  converged high-bond trials are even under C2 and σx with the flip, which leaves A1 or B1. Together these point to B1.

## 6. Making the trial symmetric instead (trial-side tests)

Trial-side copies are for testing only. In production, symmetrization acts on the walkers, because a copy of a walker
costs much less than a copy of the trial. The walk of section 4 already contains the exact trial sums: the B1 walk's
trial P_B1 T includes T ± σd T exactly. The tests below ask whether a symmetric bond-256 MPS trial exists, and what the
truncation does to it.

**Trial sum, A ± σd A** ([trial_sum.py](trial_sum.py) `--partner-op sigma_d`; A = Néel 256, kinetic h / v):

| state | kinetic h / v | AF nearest-neighbour h / v | ⟨H⟩ | note |
|---|---|---|---|---|
| A | −19.81 / −12.34 | 0.0876 / 0.0412 | −22.28499 | |
| B = σd A, cap 4096 / 8192 | −12.21 / −18.80; −12.30 / −19.31 | | +0.44 / +0.16 above A | 11.5% / 5.6% of the norm lost |
| exact sum, cap 4096 / 8192 | −16.01 / −15.57; −16.05 / −15.82 | 0.0648 / 0.0644 | A + B −22.060, A − B −22.067 (cap 4096) | nearly isotropic |
| A + B fitted at 256 / 512 / 1024 (cap 4096) | h − v −5.18 / −2.98 / −1.57 | 0.074 / 0.054 at 256 | −20.667 at 256 | fidelity 0.84 / 0.92 / 0.97 |

**Scheme A: alternating projections**, X ← compress(P X) ([trial_point_group.py](trial_point_group.py) `--project`;
`plots/symc_6x6/`):

| start | projection, bond | symmetric weight, rounds 0 → 3 | ⟨H⟩, rounds 0 → 3 | \|⟨X\|T⟩\| | kinetic h − v |
|---|---|---|---|---|---|
| October 256 | C2v+, 256 | 0.26 → 0.99 | −22.430 → −21.123 | 0.46 | −5.90 → −8.37 |
| October 256 | C2v+, 512 | 0.26 → 0.995 | −22.430 → −21.913 | 0.49 | −5.90 → −7.17 |
| Néel 256 | C2v+, 256 | 0.48 → 0.99 | −22.285 → −21.580 | 0.67 | −7.47 → −9.13 |
| Néel 256 | C2v+, 512 | 0.48 → 0.998 | −22.285 → −22.104 | 0.69 | −7.47 → −8.20 |
| Néel 256 | B1 (all 8), 256, 2 rounds | 0.24 → 0.83 | −22.285 → −18.767 | 0.44 | −7.47 → −4.49 |

**Scheme B: targeted truncation** ([targeted_trial.py](targeted_trial.py)). The truncation keeps the trial plus weighted
target states O T, so each cut is truncated by ρ_T + w Σ ρ_{O T}:

| source | targets | weight | fidelity to source | ⟨H⟩ | kinetic h − v |
|---|---|---|---|---|---|
| October 1024 (h − v −4.42) → 256 | kin_v, af_v | 0 / 0.1 / 0.3 / 1 | 0.946 / 0.939 / 0.932 / 0.923 | −22.100 / −21.997 / −21.886 / −21.755 | −5.85 / −5.71 / −5.49 / −5.03 |
| Néel 1024 (h − v −4.39) → 256 | kin_v, af_v | 0 / 0.1 / 0.3 / 1 | 0.944 / 0.938 / 0.931 / 0.922 | −22.088 / −21.991 / −21.888 / −21.763 | −5.83 / −5.72 / −5.54 / −5.13 |
| Néel 256 + σd image (cap 8192, h − v −0.23) → 256 | kin_h, kin_v | 0 / 0.3 / 1 | 0.82 / 0.82 / 0.81 | −20.250 / −20.236 / −20.169 | −5.40 / −5.76 / −6.02 |

The second sign of the last row is still running.

**Scheme C: the diagonal path** ([site_order.py](site_order.py); `dmrg_trial_su2_block2.py --order diag`):
- σd becomes a reversal inside each diagonal. Its copy is nearly exact: 1–3e-4 lost at cap 2048, 55 swaps, 8 s.
- C2 is still the chain reversal.
- About 11 bonds cross the middle cut, against 7 row-major.
- The Néel diagonal trial is nearly isotropic: kinetic −15.46 / −16.78, AF 0.0624 / 0.0691. A − σd A fitted at 256 has
  fidelity 0.994, ⟨H⟩ −22.21303, and is isotropic.
- σx, σy and C4 become the invisible copies (section 3), and the trials are worse at the same bond (section 7).

What these tests show:
- **The exact sums and projections are isotropic.**
- **A row-major bond-256 MPS cannot hold an isotropic state.** Every fit returns to h − v ≈ −5 to −6, with or without
  targets. Forcing the symmetry costs 0.7–3.5 in ⟨H⟩ at bond 256 (0.2–0.5 at 512) and a third to a half of the overlap
  with T.

None of these trials has been tested in CPMC yet. Trial energy is not trial quality, so CPMC decides; the first three
are queued (section 7).

## 7. Today's CPMC batch (preliminary)

Snapshots at 16:03 on 2026-12-11. Batch directory: `sym_walk/20261211-112848/cand6`. The logs print every 10th block
(single blocks ±0.05). E_est is the run's running estimate, not a sampling average. E_ref = −23.5158. Every run is far
below its trial's ⟨T|H|T⟩.

| trial | ⟨T\|H\|T⟩ | plain: last logged blocks → E_est | C2v+: last logged blocks → E_est |
|---|---|---|---|
| oct256 | −22.43005 | −23.23, −23.18, −23.23 (blocks 60–80) → −23.23 | −23.43, −23.35, −23.42 (blocks 40–60) → −23.40 |
| neel256 | −22.28499 | −23.01, −22.96, −23.06 → −23.02 | −22.99, −23.17, −23.15 → −23.11 |
| rank 2 | −22.29530 | → −23.05 | → −23.08 |
| rank 4 | −22.29186 | → −23.07 | → −23.06 |
| octw0 / octw1 | −22.0996 / −21.7547 | → −23.43 / −23.42 | not run |
| neelw0 / neelw1 | −22.0881 / −21.7626 | → −23.47 / −23.46 | not run |
| October / Néel, diagonal path | −22.06632 / −22.28084 | → −23.00 / −22.98 | B1 subgroup walks queued |

- **Compressed trials (1024 → 256):** about 0.2 below oct256 plain and about 0.4 below the other converged 256 trials,
  despite higher trial energies. Targeted (weight 1) and plain (weight 0) compressions are equal so far. This is the
  same pattern as T1024c on 2026-10-26: trial energy −23.02304, plain CPMC −23.5221(22).
- **oct256, C2v+ against plain:** the gap shrank from about 0.24 (block 20) to about 0.15 (blocks 40–60).
  - Both runs are still drifting up. The plain run went from about −23.33 to −23.22, so 30 equilibration blocks are too
    few for this trial.
  - If the gap survives, it is not the 4x4 mechanism, because there is nothing visible to fix in the estimator. It would
    be a population effect: walking with a sum of nearly orthogonal copies changes the nodes.
- **neel256:** C2v+ may be about 0.09 lower, consistent with the coherent regime (C2 0.91, σx 0.58 with F).
- **rank 2 and rank 4:** no difference.
- **Diagonal-path trials:** the worst plain walks of the batch.

Expected finishes:

| run | expected |
|---|---|
| diagonal October plain | ~16:45 |
| diagonal Néel plain | ~17:40 |
| seedu8 B1 at walker bond 64 | ~18:00 |
| row-major plain runs | ~18:10 |
| C2v+ runs | ~19:55 |

Queued behind the GPU job limit: the diagonal B1-subgroup walks (`B1@E,C2,sigma_d,sigma_d'` on Néel diagonal,
`B1@E,sigma_d` on October diagonal), and plain walks on the scheme-A C2v+ trials (October, Néel) and on the A + σd A fit
at 256.

## 8. 8x8

Production trial (block2 SZ, bond 2048, row-major); walker symmetry probe of 2026-12-09
(`downloads/walker_symmetry_8x8_20261209/`). The probe is estimator-only: P T's local energy on walkers sampled with T.
- The trial is already nearly C2v-symmetric (walkers' |r|: C2 0.99, σx/σy 0.92). The x↔y copies are invisible
  (0.01–0.02).
- σx+ −0.0146(51) and σy+ −0.0144(51). Full B1 −0.041(29), A1 +0.009(37). σd+, σd'+ and C4+ are worse by 0.06–0.09.
  The σd− and C4− combinations are zero within errors.
- On 2026-12-09 this was caveated as "not a symmetric walk". Section 2 shows that on the 4x4 the estimator alone
  reproduces the walk's gain, so the probe was a fair test.
- A DMRG partner trial with the transposed UHF seed (B) does not fix the path anisotropy (h − v +0.026 against +0.022
  for A). CPMC with B is worse: bias 1.058 against 0.739.

## 9. What to expect for larger systems

- **The estimator-type gain (the 4x4 mechanism) should fade with size.** It needs copies that are visible but not yet
  symmetric. For a trial that breaks a symmetry over the whole lattice, the overlap with its copy should fall roughly
  exponentially with the number of sites. What remains are copies the trial nearly keeps, where P T ≈ T. The numbers
  follow this:
  - 4x4: almost all of the bias removed;
  - 6x6: about 8% (seedu8 C2v+);
  - 8x8: σx/σy −0.015, nothing from the rest.
- **The population-type effect is not understood.** On the walked T256 it costs up to +0.14. On oct256 it may gain
  about 0.15 (preliminary). It does not need visible copies, so the scaling argument above does not cover it.
- **C2v+ is cheap.** It costs about 1.2x a plain walk at walker bond 32, so even a modest real gain would be worth
  having. B1 costs about 1.8x at bond 32 and 3.3x at bond 64.

## 10. Caveats

- **One seed per run, 100 sampling blocks.** Single 0.03–0.04 differences are 2–2.5σ. 30 equilibration blocks are too
  few for some trials (oct256 plain still drifting at block 80).
- **E_ref is a DMRG variational energy, not E_0.**
- **Walker and measurement truncation.** Images are converted at walker bond 32 (11–17% median overlap error on the
  walked T256) and the ratios are measured at bond 64, not exactly.
- **The estimator/population split is reliable only with few sign flips.** For the walked T256 (7–18% flips) only the
  totals count.
- **Trial-side x↔y characters on the row-major path come from lossy copies.** The walker-side ratios use exact images
  and confirm that these copies are invisible.
- **No exact 6x6 sector energies exist.** "B1" is inferred from the sign data, not computed.

## 11. Next

- Read the finals tonight. Run `sym_walk_study.py compare` (stage `why6`) on `sym_walk/20261211-112848/cand6`. The
  oct256 pair decides whether a population-type gain exists.
- If the oct256 gap survives, check it is reproducible:
  - a second seed of the oct256 plain + C2v+ pair;
  - C2v+ on the compressed trials (octw0, octw1, neelw0, neelw1);
  - plain + C2v+ on Néel 2048 → 256.
- Test the trial-side candidates of section 6 in CPMC (queued) instead of judging them by ⟨T|H|T⟩.
- Consider longer equilibration (60+ blocks) for the converged 256 trials.

## 12. Files

| what | where |
|---|---|
| walks, diagnostics | [symmetric_walk.py](symmetric_walk.py) (`why`, `walkers_view`, `estimators`, `image_split`) |
| driver (prepare, run, collect, compare) | [sym_walk_study.py](sym_walk_study.py) |
| Slurm stages | [submit_sym_walk.sh](submit_sym_walk.sh) (runs4, runs6, cand6, screen6, trial6, seeds6, tsum6/6d, symc6, tgt6, diag6, scr6, why6) |
| trial screens, projections (scheme A) | [trial_point_group.py](trial_point_group.py); outputs `plots/point_group_sym/`, `plots/symc_6x6/` |
| trial sums | [trial_sum.py](trial_sum.py); trials in `trot_trials/sym_walk_6x6/trial_sum/` |
| targeted truncation (scheme B) | [targeted_trial.py](targeted_trial.py); trials in `trot_trials/sym_walk_6x6/targeted/` |
| diagonal path (scheme C) | [site_order.py](site_order.py), `dmrg_trial_su2_block2.py --order diag`; trials in `trot_trials/sym_walk_6x6/diag/` |
| converged trials, UHF scan | [dmrg_trial_su2_block2.py](dmrg_trial_su2_block2.py) (`--uhf-rank`, `--uhf-scan-cache`, convergence test); trials in `trot_trials/sym_walk_6x6/uhf10000/`, `uhf1000/` |
| tests | `tests/test_symmetric_walk.py`, `tests/test_error_budget_tools.py` |
| CPMC runs | `/mnt/ceph/users/fnappi/trot_walkers/sym_walk/<stamp>/` (runs4: 20261209-173959; runs6: 20261209-182130, 20261209-190346; seedu8: 20261210-112347; today: 20261211-112848) |
| estimator/population split | `plots/sym_walk_why/why_20261211-143025.json`, log `slurm/why6-7665493.out` |
| 4x4 notebook study | [symmetrizing_walkers_README.md](symmetrizing_walkers_README.md), [symmetrizing_walkers.ipynb](symmetrizing_walkers.ipynb) |
| 8x8 probe | `downloads/walker_symmetry_8x8_20261209/` |

Trial paths without a prefix are under `/mnt/ceph/users/fnappi/trot_trials/`.
