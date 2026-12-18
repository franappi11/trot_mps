# Symmetrized walkers in MPS-CPMC: 4x4 Hubbard test

Runs from 2026-12-09 on a laptop CPU (M1 Mac). Notebook: [symmetrizing_walkers.ipynb](symmetrizing_walkers.ipynb).
Every CPMC number below is in that notebook's outputs. The exact sector energies were computed with a separate script
(see [Appendix](#appendix-exact-energy-per-sector)).

## Summary

- **Symmetrizing the walkers cuts the CPMC energy error (E − E_FCI) by about 4x.** Each walker W is replaced by
  P W = (1/8) Σ_g χ(g) gW before it is converted to an MPS, using the 8 point-group operations of the open square. With
  B1 characters, CPMC gives −10.1042(54), 0.018 above the exact energy. Plain walkers give −10.0444(150), 0.078 above.
- **The ground state is in B1.** Lanczos in each symmetry sector gives:
  - B1: −10.1218936956, which is the FCI energy;
  - A1: −9.9747596, 0.147 above the ground state.
- **CPMC in A1 is far from A1's exact energy.** The A1 run gives −9.7556(62), 0.22 above the lowest A1 state. Only a
  fifth of the bond-128 trial's overlap is in A1, so the A1-projected trial is poor. The A1 vs B1 question has to be
  settled by the exact energies, not by comparing the two CPMC runs.
- **Two operations give most of the gain.** B1's characters on a subgroup of the operations:
  - {E, σd}: −10.1008(82), at 2.1x the cost of a plain run;
  - {E, C2, σd, σd'}: −10.0896(77), at 3.8x;
  - all 8 operations: −10.1042(54), at 7.7x.

  The three agree within 1.6 error bars. Telling them apart at the 0.01 level needs longer runs.
- **The cost scales with the number of images per walker.** Each image is converted separately, and its environments
  are swept separately.

## 1. Setup

| | |
|---|---|
| Model | open 4x4 square, sites `y * L + x`, t = 1, U = 8, (7, 7) electrons (n = 0.875) |
| Exact energy | E_FCI = −10.1218936956 (fci_4x4_hubbard.ipynb, ex_2d_4x4.py; reproduced by the B1 Lanczos to 3e-11) |
| Trial | pyblock3 DMRG, bond 128, Néel start, 20 sweeps: ⟨T\|H\|T⟩ = −9.817419 (+0.304), 49 s |
| Walkers | determinants, converted to MPS with the walker plan frozen on the trial's natural orbitals, `walker_channel_chi = 16` |
| CPMC | 32 walkers, dt = 0.01, 10 steps per block, 30 equilibration + 70 sampling blocks, weight floor 1e-8, seed 1234 |
| Errors | `trot.stat_utils.gamma_analysis_ratio` on the 70 weighted block energies |

All runs start from the same determinant (the trial's natural orbitals, `init_walkers`) with the same seed.

## 2. What the notebook does

### 2.1 Plain MPS-CPMC with the engine's kernels (case 1)

The loop calls the engine's kernels directly instead of using `run_qmc`:
- `kernels.step_batch`
- `kernels.energies_overlaps`
- `kernels.batch_qr`

One step is two half steps:
1. exp(−dt K/2), overlap ratio, HS field sweep.
2. exp(−dt K/2), overlap ratio, population-control shift.

A block is 10 steps, then:
- QR;
- local energies, with outliers farther than sqrt(2/dt) from the running estimate replaced by it;
- block energy and its EMA;
- comb.

From the same state, this reproduces `trot.prop.mps_cpmc.block` to rounding.

### 2.2 Symmetrized walkers (case 2)

The image gW is the walker with its orbital rows permuted, so that row g(s) of gW is row s of W, for both spins. It is a
determinant, so it is converted and contracted with T like any walker:

- overlap: ⟨T|PW⟩ = (1/n) Σ_g χ(g) ⟨T|gW⟩
- local energy: Σ_g χ(g) ⟨T|H|gW⟩ / Σ_g χ(g) ⟨T|gW⟩ (H commutes with g)

P is Hermitian and commutes with H, so this is CPMC with the trial PT:
- the importance function, the constraint and the mixed estimator all belong to the projected trial;
- the walkers themselves are propagated unchanged, and only their overlaps and energies see P.

**HS sweep (`sym_field_sweep`).** The field at site i of W acts on site g(i) of the image gW, because
g B_i(x) = B_{g(i)}(x) g.
- Each image is converted once per half step.
- Both field proposals at site i are Σ_g χ(g) (diagonal · marginals of image g at site g(i)).
- One field is drawn for W, and every image absorbs it at its own site.
- The images visit their MPS sites in different orders, so each image keeps its own left and right environments and
  recomputes them lazily.
- The code uses private engine functions (`engine._apply`, `_parts`, `_local`, `_cut`, `_total`, `_kernel_marginal`,
  `_layout`).

**Choosing the operations.** `sym_of(irrep, names)` picks the operations and the irrep's characters on them, and
`run_sym(sym)` runs case 2 with them. The operations are the first cell's functions:

| | E | C4 | C2 | C4³ | σx | σy | σd | σd' |
|---|---|---|---|---|---|---|---|---|
| notebook name | identity | rotate_90 | rotate_180 | rotate_270 | reflection_left_right | reflection_up_down | reflection_diagonal | reflection_antidiagonal |
| A1 | + | + | + | + | + | + | + | + |
| A2 | + | + | + | + | − | − | − | − |
| B1 (d_x²−y²) | + | − | + | − | + | + | − | − |
| B2 (d_xy) | + | − | + | − | − | − | + | + |

Only two signs are free: the sign under the axis mirrors and the sign under the diagonal mirrors. The 90° rotation's
sign is their product, and C2 is always +. The 2D irrep E is not used: it is odd under C2, and no single sign per
operation describes it.

### 2.3 Subgroups

For a subgroup S of the operations, P_S = (1/|S|) Σ_{g∈S} χ(g) g is still a projector that commutes with H. It keeps
every irrep whose characters agree with χ on S. The run is still CPMC with the trial P_S T. It removes less of the
trial's other sectors, and each walker needs |S| images instead of 8. To separate B1 from A1, S must contain an
operation on which their characters differ: a diagonal mirror or a 90° rotation.

| S, with B1's characters | sectors kept | images |
|---|---|---|
| all 8 | B1 | 8 |
| {E, C2, σd, σd'}, (+, +, −, −) | B1, A2 | 4 |
| {E, σd}, (+, −) | B1, A2, half of E | 2 |
| {E, C4, C2, C4³}, (+, −, +, −) (not run) | B1, B2 | 4 |

## 3. Checks

- **Plain loop.** One block from the same state gives the same result as `mps_cpmc.block`: walkers, weights,
  overlaps and RNG key match to about 1e-16.
- **Sweep with only the identity.** `sym_field_sweep` with S = {E} gives exactly `engine.field_sweep`: identical
  walkers, overlaps, weights and node counts.
- **Sweep with all 8 operations.** With an exact walker conversion, the overlap after the sweep equals
  Σ_g χ(g) ⟨T|gW'⟩ / 8, recomputed by converting the swept walker W' again, to 1e-15.
- **Images.** `images()` agrees with the first cell's `apply_op` for every operation. h1 is invariant under all 8
  permutations.
- **Reproducibility.** Rerunning the notebook reproduced the B1 run block by block (−10.10421 ± 0.00538 both times).
- **Exact sector code.** The Lanczos code (appendix) was checked against pyscf on the 3x3 model with (4, 4) electrons:
  - H·ψ agrees with pyscf's `contract_2e` to 4e-14;
  - [H, g] vanishes to 7e-15;
  - the lowest energy of every sector (A1, A2, B1, B2, E) matches the corresponding pyscf root: to 1e-8 for B1, A2
    and B2. For A1 and E, Lanczos lies 8e-6 and 3e-7 below pyscf's higher roots, which were less converged.

## 4. The trial's symmetry

For a trial inside one sector, ⟨T|gW⟩/⟨T|W⟩ = χ(g) for every walker. The table shows this ratio over the 32 walkers at
the end of the plain run:

| | E | C4 | C2 | C4³ | σx | σy | σd | σd' |
|---|---|---|---|---|---|---|---|---|
| median | +1.000 | −0.277 | +1.081 | −0.284 | +0.544 | +0.540 | −0.344 | −0.380 |
| 10–90 % | [1, 1] | [−2.93, +0.05] | [+0.67, +1.50] | [−3.20, +0.11] | [+0.06, +1.33] | [+0.00, +1.33] | [−1.42, −0.05] | [−2.49, −0.06] |

The bond-128 trial is in no single sector:
- The ratios are far from ±1.
- Their signs follow B1.
- C2 is the operation the trial respects best.

The share of the overlap that each projection keeps, median of ⟨T|PW⟩/⟨T|W⟩:

| projection | share kept |
|---|---|
| A1 | 0.201 |
| A2 | 0.129 |
| B1 | 0.636 |
| B2 | 0.103 |
| B1 on {E, C2, σd, σd'} | 0.730 |
| B1 on {E, σd} | 0.672 |

## 5. Exact energy per sector

Lanczos on the full (7, 7) space (11440² = 130,873,600 determinants), restricted to one sector (appendix):

| sector | lowest energy | above the ground state | Lanczos iterations |
|---|---|---|---|
| B1 | −10.121893695572 | 0 (equals E_FCI to 3e-11) | 160 |
| A1 | −9.974759634990 | 0.147 | 129 |

A2, B2 and E were not computed. Since the B1 energy equals the FCI energy, the ground state is B1.

## 6. CPMC results

| run | images | E | error | E − E_FCI | E − (exact lowest in its sector) | node encounters | time |
|---|---|---|---|---|---|---|---|
| DMRG trial ⟨T\|H\|T⟩ | – | −9.81742 | – | +0.30447 | – | – | 49 s |
| plain walkers | 1 | −10.04440 | 0.01497 | +0.07750 | +0.0775 | 14 | 202 s |
| B1, 8 ops | 8 | −10.10421 | 0.00538 | +0.01769 | +0.0177 | 9 | 1562 s |
| A1, 8 ops | 8 | −9.75560 | 0.00620 | +0.36629 | +0.2192 | 11 | 4930 s* |
| B1 on {E, C2, σd, σd'} | 4 | −10.08958 | 0.00771 | +0.03231 | +0.0323 | 22 | 767 s |
| B1 on {E, σd} | 2 | −10.10078 | 0.00820 | +0.02112 | +0.0211 | 9 | 421 s |

\* includes about 50 minutes during which the laptop was asleep; the run's own compute time was about 1790 s.

How the runs compare (difference divided by the combined error bar):

| comparison | difference | σ |
|---|---|---|
| B1 8 ops − plain | −0.060 | 3.8 |
| B1 8 ops − B1 on {E, C2, σd, σd'} | −0.015 | 1.6 |
| B1 8 ops − B1 on {E, σd} | −0.003 | 0.3 |
| B1 on {E, σd} − B1 on {E, C2, σd, σd'} | −0.011 | 1.0 |

What the runs show:

- **The plain run had not equilibrated.**
  - Its running energy estimate went from −9.99 at the end of equilibration to −10.06 at the end of sampling.
  - Its block energies wander slowly.

  So its mean is probably too high and its error bar too small. All the symmetrized B1 runs settle within about 20
  blocks.
- **The A1 run stays far above its own sector's energy.** Its block energies level off between −9.70 and −9.80, 0.22
  above the exact A1 energy on average. The A1-projected trial keeps a fifth of the overlap and was never optimized
  for A1. A sector's CPMC energy is only as good as the trial's part in that sector.
- **The 4-operation run doing worse than the 2-operation run is within noise** (1.0σ). It removes more of the trial's
  other sectors, but with these error bars the three symmetrized runs are indistinguishable.

## 7. Cost

Per walker and half step, every image needs:
- one conversion;
- 16 right environments built after the conversion;
- the left and right environment updates of its own sweep.

The images visit their sites out of order, so the sweep recomputes environments that a field has made stale. The table
counts those updates per sweep for the 4x4 row-major order, from a replay of `sym_field_sweep`'s caching rule:

| operation | E | C4 | C2 | C4³ | σx | σy | σd | σd' |
|---|---|---|---|---|---|---|---|---|
| environment updates per sweep | 15 | 90 | 30 | 99 | 36 | 45 | 81 | 96 |

| run | images | environment updates (sweep + 16 per conversion) | measured time | relative to plain |
|---|---|---|---|---|
| plain | 1 | 31 | 202 s | 1x |
| B1 on {E, σd} | 2 | 128 | 421 s | 2.1x |
| B1 on {E, C2, σd, σd'} | 4 | 286 | 767 s | 3.8x |
| B1, 8 ops | 8 | 620 | 1562 s | 7.7x |

The operations that separate B1 from A1 (the diagonal mirrors and the 90° rotations) are the ones that scramble the site
order the most. On this lattice, C2 and the axis mirrors are cheap, but they cannot tell A1 from B1.

## 8. Caveats

- **One seed, 70 sampling blocks.** The three symmetrized B1 runs cannot be ranked at the 0.01 level. The plain run's
  error bar is probably underestimated (section 6).
- **Every image carries its own conversion error at walker bond 16.** The walker plan is frozen on the asymmetric
  trial's natural orbitals, so the images are converted with a plan that does not match their orientation.
  `walker_channel_chi = 32` is nearly exact at 4x4 and would remove this error from the comparison.
- **One trial.** The bond-128 DMRG is mostly B1. With a more symmetric or a better trial, the gains could be smaller.
  With a trial whose largest component outside B1 is not A1, a different subgroup could be the right one.
- **Private engine API.** The symmetrized sweep relies on the engine's private functions (section 2.2), which could
  change.
- **Exact energies for A1 and B1 only.** The lowest A2, B2 and E states were not computed.

## 9. Next steps

- Run longer, or with several seeds, to tell {E, σd} from all 8 operations, and to equilibrate the plain run.
- Rerun at `walker_channel_chi = 32` to remove the walker-truncation error from the comparison.
- Run B1 on {E, C4, C2, C4³}, the other 4-operation subgroup that removes A1.
- Try {E, σd} on 8x8, where the 8-image cost matters most. `walker_symmetry_probe.py` already measures the
  subgroups offline on saved 8x8 populations.
- Projecting the trial once instead (`trial_point_group.py`) costs as much as a plain run. That module's notes say its
  σd and C4 copies were too lossy on 8x8, but at 4x4 it could serve as a cross-check.

## Appendix: exact energy per sector

The CI vector is ψ[a, b], with up strings a and down strings b in pyscf's order (the conventions of `fci_tools.py`).
The Hamiltonian acts as

  H ψ = A ψ + ψ Aᵀ + U D ∘ ψ,

where:
- A is the hopping matrix between strings: an 11440 × 11440 sparse matrix, with sign (−1)^(number of occupied sites
  strictly between i and j) for c†_j c_i;
- D[a, b] = popcount(a & b) is the number of doubly occupied sites.

Site permutations act on each spin string with the sign of reordering its electrons, as `fci_tools.permute_ci` does.
The projectors are products of commuting two-term factors:

  P = (1 + s_x σx)/2 · (1 + s_y σy)/2 · (1 + s_d σd)/2,

with (s_x, s_y, s_d) = A1 (+, +, +), A2 (−, −, −), B1 (+, +, −), B2 (−, −, +); P_E = (1 − C2)/2.

The Lanczos itself:
- It is a plain three-term Lanczos without reorthogonalization, applied to P H P.
- P is applied after every H, so round-off cannot bring a lower sector into the Krylov space.
- It starts from a random vector projected onto the sector.
- It stops when the lowest Ritz value changes by less than 1e-10 over 5 iterations.

Cost: about 20 s per iteration on one core, about 7 GB of memory, about 45–50 minutes per sector. pyscf's own FCI on this machine
runs single-threaded and did not finish in over an hour.
