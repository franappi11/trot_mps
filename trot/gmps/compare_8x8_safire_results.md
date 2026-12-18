# 8×8 Hubbard: spin correlations of MPS-CPMC and SAFIRE against DMRG

System: 8×8 Hubbard model with open boundaries, U/t = 8, 28↑ + 28↓ electrons (n = 0.875).
Source: `compare_8x8_safire.ipynb`. The short-range error plots are cells 11–13 (2026-11-23).

## Methods and energies

| method | trial | E | E − E_DMRG | spin correlation used |
|---|---|---|---|---|
| DMRG SU(2), D = 32k (reference) | — | −44.6974 | 0 | ⅓⟨S_i·S_j⟩ |
| MPS-CPMC | DMRG χ = 2048 (E_T = −43.5434) | −44.348(9) | +0.349 | mixed ⟨S^z_i S^z_j⟩ |
| SAFIRE CP-AFQMC | UHF solved at U = 8 | −43.69(7) | +1.007 | ⅓⟨S_i·S_j⟩, back-propagated, τ_BP = 3 |
| SAFIRE CP-AFQMC | UHF solved at U = 4 | −44.851(13) | −0.153 | ⅓⟨S_i·S_j⟩, back-propagated, τ_BP = 3 |

The DMRG energy is variational and not extrapolated. The SAFIRE (trial U = 4) energy lies 0.15 *below* it. Its error
bar was still growing with the rebinning size, so it is probably closer to 0.015 than 0.013.

## How the error is measured

- **Symmetrisation:** every correlation matrix, DMRG included, is averaged over the 8 point-group operations of the
  open square.
- **Distance shells:** the comparison uses the site pairs (i < j) at |d| = 1, √2, 2 and √5. These shells contain
  112, 98, 96 and 168 pairs, 474 in all.
- **L1 error of a shell:** the mean over its pairs of |C_QMC − C_DMRG|.
- **Relative error of a shell:** Σ|C_QMC − C_DMRG| / Σ|C_DMRG| over its pairs, which equals the L1 error divided by
  the mean |C_DMRG|. The mean |C_DMRG| is 0.0623, 0.0181, 0.0149 and 0.0140 for the four shells.
  - A ratio of sums is used, not a pair-by-pair ratio. A few pairs at √2 and √5 have |C_DMRG| < 0.002, and their own
    ratios reach 150–250 %.
- **Error bars:** a shell's error is (1/N)·√(Σ σ_p²) over its N pairs, which treats the pairs as independent.
  - SAFIRE, mean: σ_p is safiretools' own error (optimal rebinning, then the standard error).
  - MPS-CPMC, mean: σ_p comes from bins of 5 of its 70 sampling blocks.
  - Median, both methods: σ_p comes from 1000 bootstrap resamples of the bins or blocks.
- **Outlier bins:** "outliers dropped" removes the 6 of 86 SAFIRE bins that have a pair more than 100 robust σ from
  that pair's median (bins 3, 8, 11, 44, 47 and 60).

## Results

### L1 error, mean |C_QMC − C_DMRG|

| \|d\| | pairs | MPS-CPMC, mean | MPS-CPMC, median | SAFIRE U=4, mean, outliers dropped | SAFIRE U=4, mean, all bins | SAFIRE U=4, median |
|---|---|---|---|---|---|---|
| 1  | 112 | 0.0090(1) | 0.0091(1) | 0.0047(4) | 0.0046(4) | 0.0095(2) |
| √2 | 98  | 0.0081(1) | 0.0079(1) | 0.0053(2) | 0.0050(2) | 0.0053(1) |
| 2  | 96  | 0.0088(1) | 0.0086(1) | 0.0031(2) | 0.0030(2) | 0.0025(1) |
| √5 | 168 | 0.0071(1) | 0.0071(1) | 0.0029(2) | 0.0034(3) | 0.0033(1) |
| all | 474 | 0.00808(4) | 0.00805(3) | 0.00386(13) | 0.00392(14) | 0.00503(6) |

Statistical noise alone, with no bias, would already give an L1 error of about √(2/π)·σ_p:

| \|d\| | MPS-CPMC | SAFIRE U=4, outliers dropped |
|---|---|---|
| 1  | 0.0008 | 0.0026 |
| √2 | 0.0007 | 0.0015 |
| 2  | 0.0007 | 0.0014 |
| √5 | 0.0007 | 0.0016 |

### Relative error (%)

| \|d\| | MPS-CPMC, mean | MPS-CPMC, median | SAFIRE U=4, mean, outliers dropped | SAFIRE U=4, mean, all bins | SAFIRE U=4, median |
|---|---|---|---|---|---|
| 1  | 14.4(2) | 14.6(1) | 7.6(6)  | 7.5(6)  | 15.2(3) |
| √2 | 44.7(5) | 44.0(4) | 29.1(11) | 27.5(11) | 29.6(6) |
| 2  | 59.3(7) | 57.7(5) | 21.0(14) | 20.0(15) | 17.0(5) |
| √5 | 50.5(5) | 50.6(4) | 20.6(15) | 24.2(20) | 23.5(4) |
| all | 30.6(2) | 30.5(1) | 14.6(5) | 14.9(6) | 19.0(2) |

### All 35 distance classes (cell 6)

Here each class is the mean over its pairs of the sign-corrected correlation, and the table gives the mean
|C_QMC − C_DMRG| over the classes.

| | MPS-CPMC | SAFIRE U=8 | SAFIRE U=4 |
|---|---|---|---|
| 12 shortest classes | 0.0045 | 0.0026 | 0.0018 |
| all 35 classes | 0.0061 | 0.0085 | 0.0032 |

## Findings

1. **MPS-CPMC is about twice as far from DMRG as SAFIRE (trial U = 4).** This holds at every shell from |d| = 1
   to √5. Over all 474 pairs the error is 0.0081 against 0.0039, or 30.6 % against 14.6 % relative.

2. **The MPS-CPMC error is a systematic weakening of the antiferromagnetic correlations, not noise.**
   - In every shell, 95–100 % of the pairs have |C_MPS-CPMC| < |C_DMRG|.
   - The signed (staggered) difference equals −L1 to within 0.0001.
   - Its error bars are 0.0001, and noise alone would account for only about 0.0007 of the L1 error.
   - The nearest-neighbour class mean is 0.0534(4) against 0.0623 for DMRG.
   - This matches its energy, which is 0.35 above a variational bound.

3. **The absolute MPS-CPMC error is nearly flat in distance (0.007–0.009), so its relative error grows.** It is
   14 % at |d| = 1 and 45–59 % at √2 to √5, where the correlations are 3–4 times smaller.

4. **For SAFIRE (trial U = 4), the outlier bins do not matter at these short distances.** The total L1 error is
   0.00386(13) with them dropped and 0.00392(14) with all bins.
   - A large part of SAFIRE's L1 error is statistical. Noise alone would give 0.0026 at |d| = 1, more than half of
     the measured 0.0047, and about 0.0015 at the other shells (a quarter to a half of the measured value).
   - Its real bias is therefore smaller than the table suggests, and MPS-CPMC's bias is more than twice SAFIRE's.

5. **Median vs mean:**
   - For MPS-CPMC the median and the mean agree to 0.0002 in every shell.
   - For SAFIRE the median doubles the |d| = 1 error, from 0.0046 to 0.0095. The outlier bins do not cause this:
     the mean over all bins is 0.0046.
   - SAFIRE's per-bin nearest-neighbour values are skewed, with a tail toward stronger antiferromagnetic
     correlation, so their median sits below their mean. The median then estimates something other than the
     expectation value. The mean is the number to quote.
   - With the median, the two methods have the same |d| = 1 error (about 0.009). From √2 on, MPS-CPMC is still 1.5–3.4
     times worse.

## Caveats

- **The estimators differ.**
  - MPS-CPMC uses the mixed estimator ⟨T|S^z_i S^z_j|Φ⟩/⟨T|Φ⟩, so its error contains the error of the trial
    itself as well as the bias of the constraint.
  - SAFIRE back-propagates over τ_BP = 3. A check on 2026-11-11 (τ_BP = 1, 2, 3) found |d| = 1 converged, and |d| = √2
    to √5 within 1σ between τ_BP = 2 and 3.
- **The reference is not exact.** DMRG at D = 32k is variational and not extrapolated, and SAFIRE (trial U = 4) has a
  lower energy. Differences of order 0.001–0.003 should not be called errors without a D series or an extrapolation
  in the discarded weight.
- **The shell error bars are lower bounds.** All pairs in a shell come from the same samples, so they are correlated,
  not independent. Also, |difference| is biased upward by noise; see the noise-alone table.
- The MPS-CPMC median ignores the block weights. The mean uses them.
- SAFIRE with the trial at U = 8 is left out of the shell analysis. It has only 26 BP bins, and one outlier bin sets
  its |d| = 1 value.
