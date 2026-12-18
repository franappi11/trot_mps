# Spin-projected trials for MPS-CPMC: plan

Status: plan, 2026-12-12. Nothing in sections 3–5 is implemented yet. The numbers in [section 8](#8-measured-inputs) were
measured on the laptop on 2026-12-11/12. Follows [symmetrizing_walkers_README.md](symmetrizing_walkers_README.md) (4x4)
and [symmetrizing_walkers_6x6_README.md](symmetrizing_walkers_6x6_README.md) (6x6, cluster).

## Summary

- **On the 6x6, the trials break spin symmetry far more than lattice symmetry.**
  - The bond-256 Néel DMRG trial is only 25% S = 0 (⟨S²⟩ = 3.23); the bond-128 one is 22% (⟨S²⟩ = 3.85).
  - The 4x4 bond-128 trial, where symmetrizing the walkers helped, is 96% S = 0.
  - On the 6x6, no point-group copy is visible to the walkers except σy combined with the spin flip F.
- **The production 90° rotation is only a partial spin projection.** It removes odd S but keeps S = 2 with amplitude
  −1/2 and S = 4 with amplitude 3/8. On the bond-256 Néel trial, the trial the walkers see is still about 19% S = 2 by
  weight.
- **Full projection onto S = 0 is a short sum over exact copies of the trial.**

  ⟨P₀T|W⟩ = Σ_k (g_k/2) ⟨U_y(β_k) T|W⟩,

  with K = 5 Gauss–Legendre angles, β = 25.0°, 57.4°, 90.0°, 122.6° and 155.0°. K = 5 is exact through S = 9, and the
  trials have no weight above S = 7.
  - Each copy U_y(β)T is the trial with a 4x4 unitary on every site: exact, at the same bond.
  - The walker is converted once and contracted with every copy.
  - The 90° production trial is the middle copy.
- **Spin and point-group projections commute and can be combined.** After P₀ the spin flip acts as +1, so lattice
  symmetries that the trials keep only together with F become plain symmetries of P₀T. On the bond-256 Néel trial that
  is σy (walkers' ⟨T|Fσy W⟩/⟨T|W⟩ ≈ +0.75). The x↔y operations stay invisible.
- **Suggested order:**
  1. Validation (section 5).
  2. An estimator-only probe on saved plain populations (section 6.1). This costs no new walks; on the 4x4, the
     estimator alone reproduced the whole gain of the symmetric walk.
  3. Walks: plain, P₀, and P₀ combined with C2v+ or {E, σy} (section 6.2).

## 1. Why spin

From the 6x6 study and the laptop checks of 2026-12-11:

- **Point-group copies of a row-major 6x6 trial are invisible or already symmetric.**
  - x↔y operations: |⟨T|gW⟩/⟨T|W⟩| ≈ 0.002 on every row-major trial.
  - C2, σx, σy: visible only on trials that are already nearly C2v-symmetric, and only with the spin flip.
  - An independent laptop check with the bond-128 Néel trial: the image overlaps are about 1e-3 of the walker's own.
    The B1-projected overlap is exactly ⟨T|W⟩/8, so a symmetric walk equals the plain walk.
  - Per-image walker plans do not change this. The x↔y images convert 3–5x worse than the walker even with their
    optimal truncation: that loss is set by the site order, not by the plan.
- **Spin contamination is large** (section 8), and spin-rotated copies avoid both problems of the point-group copies:
  - A global spin rotation is a product of on-site unitaries. Its copy of an MPS is exact at the same bond, with no
    swaps and no truncation.
  - U_y(β)T → T as β → 0, so the copies are visible by construction.
- **The 90° rotation is not enough.** On S_z = 0 states, the rotation multiplies the spin-S part by P_S(cos β)
  (`spin_rotation_y` in trot/trial/mps.py). At 90° the factors are 1, 0, −1/2, 0, 3/8, …: it acts as (1 + F)/2
  followed by a reweighting of the even-S parts, not as a projection onto S = 0.

## 2. The projector

T is a real MPS with S_z = 0 (N_up = N_dn), and the walkers are UHF determinants in the same sector. Write
T = Σ_S c_S |S, 0⟩. On the walkers' sector:

    ⟨U_y(β) T|W⟩ = Σ_S c_S d^S_00(β) ⟨S, 0|W⟩,   d^S_00(β) = P_S(cos β)   (real; even in β)

Since (1/2) ∫_{−1}^{1} P_S(x) dx = δ_{S0}:

    ⟨P₀T|W⟩ = (1/2) ∫_0^π sin β ⟨U_y(β)T|W⟩ dβ = Σ_{k=1}^{K} (g_k / 2) ⟨U_y(β_k) T|W⟩,   x_k = cos β_k

Here (x_k, g_k) is the K-point Gauss–Legendre rule, with Σ g_k = 2.

**Choosing K.** The integrand is a polynomial of degree S_max in x, where S_max is the largest S in T. The same holds
for ⟨U T|H|W⟩, because H commutes with U and S². The rule is exact when 2K − 1 ≥ S_max.

Convergence of ⟨T|P₀|T⟩ = c_0² for the bond-256 Néel trial:

| K | ⟨T\|P₀\|T⟩ | angles (°) |
|---|---|---|
| 2 | 0.2517303 | 54.7, 125.3 |
| 3 | 0.2550017 | 39.2, 90.0, 140.8 |
| 4 | 0.25501388 | 30.6, 70.1, 109.9, 149.4 |
| **5** | **0.2550139081** | **25.0, 57.4, 90.0, 122.6, 155.0** |
| 6, 8 | 0.2550139081 | |

Use K = 5. Rerun this check for each new trial; `rotated_dmrg_trial_study.spin_distribution` gives the weights.

**The local energy:**

    E_L = Σ_k a_k ⟨C_k|H|W⟩ / Σ_k a_k ⟨C_k|W⟩,   C_k = U_y(β_k) T,   a_k = g_k / 2

**The ground state is assumed to be a singlet.** Check this for both lattices: the 4x4 (7, 7) FCI root's S(S+1) was
never printed (fci_4x4_hubbard.ipynb, cell 3 has no output).

## 3. Building the copies

```python
import numpy as np
from numpy.polynomial.legendre import leggauss
from trot.trial.mps import make_mps_trial, rotate_spin, spin_rotation_y

K = 5
x, g = leggauss(K)
betas = np.degrees(np.arccos(x))   # 155.0, 122.6, 90.0, 57.4, 25.0
weights = g / 2                    # a_k, sum 1
copies = [make_mps_trial(rotate_spin(trial.tensors, spin_rotation_y(b)), nelec=trial.nelec, rdm1=trial.rdm1)
          for b in betas]          # particle-number labels, bond unchanged, used as they are
```

- **Use the N-labelled copies, as the 90° production trial does.** `rotate_mps_trial`, which projects onto
  (N_up, N_dn) with exact labels, grows the bond. On the bond-256 Néel trial at 57.4° it gave bond 3799 in 152 s.
- **Normalization.** `make_mps_trial` rescales only the first tensor, by a positive factor. A spin rotation keeps the
  norm, so every copy has ⟨C_k|C_k⟩ = ⟨T|T⟩ = 1 and its overlaps are ⟨U T|W⟩ themselves. Validation V2 checks the
  signs.
- **One walker plan for all copies.** Freeze the plan on T's natural orbitals, as production does for the rotated
  trial. Build one meas context per copy: `make_mps_meas_ops_hubbard(plan).build_meas_ctx(ham, C_k)`.
- **The copies probably share their layout.** At generic angles they likely have the same N labels and bond sizes, so
  their overlap plans may be identical. Then the per-copy contractions can be vmapped. Check this before relying on
  it.

## 4. The walk

### 4.1 Overlaps and energies

Per walker and half step:
1. Convert the walker once: `wb, prefactor = kernels.convert_batch(ca, cb)`. The conversion does not depend on the
   trial.
2. For every copy, compute `right_k = engine.right_environments(wb, data_k.trial, overlap_plan_k)` and
   `o_k = prefactor * right_k[0][..., 0, 0, 0, 0]`.
3. Combine: O_P = Σ_k a_k o_k.

The constraint, the importance-function weight and the population control all use O_P, exactly as P W is used in
`symmetric_walk.py`. The local energy is section 2's formula, with `(e_k, o_k)` from each copy's
`energies_overlaps`.

### 4.2 HS sweep with K copies

This is simpler than the point-group sweep:
- **One site order for every copy.** The copies sit on the trial side, so every copy sees the same walker MPS in the
  same site order. Fields act on the walker and are not transformed.
- **Proposals at site i:** Σ_k a_k · prefactor · (diagonal(x) @ marginal_k(i)), where `marginal_k` comes from copy
  k's left environment at i, its parts at i, and its right environment at i + 1.
- **Field update:** draw one field from the constrained ratios as usual. Every copy's left environment then takes that
  field's diagonal, and the right environments stay valid.

This is `sym_field_sweep` with s = i for every copy, one prefactor, and per-copy `parts` and `pads`.

### 4.3 Combined with the point group

With images gW for g in S (characters χ) and copies k:

    ⟨P₀ P_S T|W⟩ = (1/|S|) Σ_{g∈S} Σ_k a_k χ(g) ⟨C_k|gW⟩

This needs |S| conversions and K·|S| contractions per walker. In the sweep, image g takes the field at g(i) (as in
`sym_field_sweep`), and each (k, g) pair has its own environments. The projectors commute, so the order does not matter.

**Which S.** After P₀, F = +1, so use the characters as plain lattice characters. On the cluster trials that are
C2v-symmetric with F (C2, σx, σy), C2v+ or {E, σy}(+) are the candidates. The x↔y operations will still be invisible.
First check visibility on the trial at hand: compute ⟨T|F g W⟩/⟨T|W⟩ on plain walkers; F swaps the spin channels,
`(cb, ca)`.

### 4.4 Relation to the 90° rotation

- **P₀ makes the 90° rotation redundant.** A singlet is invariant under every rotation, so P₀ U(90°) T = P₀T. Use the
  unrotated T with its 5 copies; this is identical to the rotated trial with its own copies.
- **Fair comparisons.** A plain run with the 90° rotated trial is the K = 1 member of this family (only β = 90°, with
  weight 1). The fair baselines are plain-unrotated, plain-rotated and P₀.

## 5. Validation before production

| | test | pass criterion |
|---|---|---|
| V1 | Spin decomposition of each trial; K convergence of ⟨T\|P₀\|T⟩ as in section 2 | weights sum to 1; K = 5 equals K = 8 to 1e-10 |
| V2 | Exact small system: 3x3 (4, 4), U = 8, DMRG at a small bond (spin-broken). CI vector from `fci_tools.mps_to_fci`; exact P₀ from S² (pyscf `fci.spin_op.contract_ss`, Löwdin product over S' = 1…S_max); random UHF determinants W, with CI coefficients det(Wa[A]) det(Wb[B]) in the alpha-block convention | ratio ⟨P₀T\|W⟩/⟨T\|W⟩ from the copies, at an exact walker conversion, equals the CI value to 1e-12; the same for the local energy (H P₀T from pyscf `contract_2e`) |
| V3 | Sweep with one copy, β = 0, weight 1 | walkers, overlaps, weights and node counts identical to `engine.field_sweep` |
| V4 | Sweep with K = 5 and an exact walker conversion | O_P after the sweep equals Σ a_k ⟨C_k\|W'⟩ from a reconversion, to 1e-14 |
| V5 | 4x4 (7, 7) end to end, bond-128 Néel trial (96% S = 0) | P₀ walk agrees with plain or improves it; P₀ combined with B1 is at least as good as B1 alone (−10.108 against E_FCI −10.12189) |

V5 is a sanity check, not a test of the idea: the 4x4 trial is nearly a singlet already, so P₀ should change little
there.

## 6. Runs on the cluster

Use the 6x6 study's settings: 128 walkers, dt = 0.01, 20 steps per block, walker bond 32, measurement bond 64. Use at
least 60 equilibration blocks: 30 were too few for the converged 256 trials.

### 6.1 Estimator-only probe (no new walks)

On saved plain populations, the `sym_walk` run files and the snapshots on Ceph, compute o_k and e_k for the 5 copies.
For each population report:
- the share O_P/O_T: median and 10–90%;
- the sign-mismatch fraction, O_P/O_T ≤ 0;
- the reweighted mixed estimator E_P = Σ w (O_P/O_T) E_P,L / Σ w (O_P/O_T), against E_plain.

Above about 5% sign mismatch, trust only the walks. Add the C2v+ / {E, σy} combinations on top of P₀ from the same
numbers; the images gW are needed only for the operations in S.

Suggested trials:
- **neel256:** C2v with F; its P₀ should make C2v visible.
- **oct256:** no symmetry; the open C2v+ question.
- **seedu8.**
- **One compressed trial, octw0 or neelw0:** the best plain 256 trials.
- **T1024c** if affordable.

### 6.2 Walks

For each of 2–3 trials from 6.1 with a promising probe: plain (unrotated), plain (90° rotated, the production
baseline), P₀, and P₀ combined with C2v+ or {E, σy}. Use the same seed and settings, and the estimator/population split
of `sym_walk_study.py compare` (P₀T's estimator on the plain walkers against the P₀ walk).

### 6.3 Cost

| walk | conversions per walker | trial contractions per walker |
|---|---|---|
| plain | 1 | 1 |
| P₀, K = 5 | 1 | 5 |
| P₀ with \|S\| point-group images | \|S\| | 5\|S\| |

- **Contraction cost.** Each contraction costs what the 90° production trial's does: N labels, merged S_z sectors.
- **Memory is the risk:** five sets of trial blocks and of H|T⟩ blocks, one per copy. On the laptop, at bond 128 and
  walker bond 16, one SZ trial's H|T⟩ blocks took 447 MB, and the N-labelled copies will be larger. If the device
  memory does not hold them, measure the energies one copy at a time, or use the MPO energy path.

## 7. What to look for

- **The share O_P/O_T.** For a walker population close to the singlet ground state, O_P is not small relative to O_T.
  A share near c_0² (0.25) with a large spread means the S ≠ 0 parts carry the overlap, and P₀ will change the nodes.
- **Sign mismatch.** As with the point group, P₀ helps only if O_P and O_T mostly agree in sign, or if the walk with P₀
  finds better nodes. Report both.
- **Energy against cost.** A useful result is a gain of more than 2σ on at least two trials, with the
  estimator/population split. Compare it with the cheaper levers already known: compressed trials (0.2–0.4) and the
  measurement bond (0.1–0.2).

## 8. Measured inputs

Laptop, pyblock3 DMRG with a Néel start, 20 sweeps, sites y·L + x, unrotated.

Spin weights (K = 16 Gauss–Legendre on ⟨T|U_y(β)|T⟩, as `rotated_dmrg_trial_study.spin_distribution`):

| trial | ⟨T\|H\|T⟩ | S = 0 | 1 | 2 | 3 | 4 | 5 | ≥ 6 | ⟨S²⟩ |
|---|---|---|---|---|---|---|---|---|---|
| 6x6 (16, 16), bond 128 | −21.66596 | 0.221 | 0.410 | 0.262 | 0.088 | 0.017 | 0.002 | 1.6e-4 | 3.85 |
| 6x6 (16, 16), bond 256 | −22.28012 | 0.255 | 0.437 | 0.237 | 0.062 | 0.008 | 6.6e-4 | 4e-5 | 3.23 |
| 4x4 (7, 7), bond 128 | −9.81742 | 0.960 | 0.039 | 4.0e-4 | 4.5e-5 | 3e-6 | 0 | 0 | ≈ 0.08 |

Checks:
- f(90°) = ⟨T|U(90°)|T⟩ = 0.13958 for the 6x6 bond-256 trial, equal to Σ w_S P_S(0).
- For that trial, the 90°-rotated trial that the walkers see has S-weights 0.255 (S = 0), 0.237/4 (S = 2) and
  0.008·9/64 (S = 4): about 80% S = 0 after normalization.

Walkers' view of the 6x6 bond-256 trial: 32 walkers after 8 plain blocks, walker bond 16. Median
⟨T|gW⟩/⟨T|W⟩ [10–90%] and ⟨T|F g W⟩/⟨T|W⟩:

| g | plain | with F |
|---|---|---|
| E | 1 | +0.0000 [+0.0000, +0.0001] |
| C4 | −0.0000 [−0.0003, +0.0001] | +0.0000 [−0.0051, +0.0012] |
| C2 | +0.0021 [−0.0008, +0.0108] | +0.0002 [−0.0006, +0.0014] |
| C4³ | −0.0000 [−0.0008, +0.0005] | +0.0000 [−0.0012, +0.0028] |
| σx | +0.0001 [−0.0012, +0.0019] | +0.0023 [−0.0002, +0.0123] |
| σy | +0.0000 [−0.0000, +0.0001] | **+0.754 [+0.602, +1.076]** |
| σd | −0.0003 [−0.0017, +0.0008] | −0.0000 [−0.0003, +0.0002] |
| σd' | +0.0000 [−0.0013, +0.0012] | −0.0000 [−0.0004, +0.0001] |

What the table shows:
- **F alone is invisible**, at 0.0000: the trial is strongly magnetized.
- **σy is visible with F**, and stays at +0.75 rather than 1. This is the copy that P₀ turns into a plain lattice
  symmetry, which makes {E, σy}(+) the point-group candidate for this trial.

Kernel timings on the laptop CPU (32 walkers, unrotated SZ trial; another job running at the same time):

| trial bond, walker bond | plain half steps (even + odd) | plain measurement | {E, σd} half steps | {E, σd} measurement |
|---|---|---|---|---|
| 128, 16 | 1.27 s | 3.3 s | 2.6 s | 5.0 s |
| 256, 16 | 1.38 s | 5.6 s | 4.8 s | 11.8 s |
| 256, 32 | 4.0 s | 79 s | 11.2 s | – |

## 9. Risks and open questions

- **Nodes.** P₀T has different nodes from T. The walk may lose or gain through the population, not only through the
  estimator. This is the same open question as the oct256 C2v+ gap.
- **Walker plan.** The plan is frozen on T's natural orbitals. P₀T's 1-RDM has the same spin-summed part but no
  staggered moment, so walkers started from T's natural orbitals start magnetized. Try both starts if the
  equilibration is long.
- **Cost against benefit.** K = 5 contractions per walker. If the probe shows less than about 0.05, compressed trials
  and the measurement bond are better uses of the GPU hours.
- **The singlet assumption.** Confirm that the 4x4 (7, 7) FCI ground state is S = 0. For the 6x6, Liu et al.'s SU(2)
  DMRG targets S = 0.
- **SU(2) DMRG.** This would be the variation-after-projection alternative: the best singlet at a given multiplet bond.
  It would need to be expanded to an S_z MPS for MPS-CPMC, with a bond a few times larger. Comparing it with P₀T at
  equal CPMC cost would separate "symmetric nodes" from "better trial".
