"""An MPS trial for MPS-CPMC of the pi/2-flux triangular Hofstadter-Hubbard model on a YC cylinder, with block2.

The model of arXiv:2510.19907 (Gallegos, Magaldi, Millis, White): H = -t sum_<ij>,s exp(i A_ij) c+_is c_js
+ U sum_i n_i,up n_i,dn with pi/2 flux through every triangle, one electron per site, on YC cylinders (Ly sites around
the periodic y, Lx rings along the open x; site x * Ly + y, one ring after the other, the paper's MPS order), in a
gauge invariant under y -> y + 1 (trot.ham.flux_lattices.triangular_flux_cylinder: "midpoint", or "divic", the gauge
of cylinder_pumping.py). A flux phi threaded through the cylinder (the paper's Phi_ext) is phi for both spins
(--kind charge, charge pumping) or +phi up / -phi down (--kind spin, spin pumping). --u-ramp U_i U_f grows U linearly
ring by ring (the paper's scans).

Three sources of the state, all ending in block2 SZ | CPX (the Hamiltonian is complex: no gauge makes it real):
- DMRG here, from a random MPS (--bond-dims, --sweeps, --final-sweeps);
- --from-mps DIR: a state cylinder_pumping.py saved (gs_YC<Ly>x<Lx>_U<U>_mps, SZ runs, Divic gauge by default). Its
  <H> must reproduce the energy of the run's npz (--gs-npz, default DIR's name without _mps + .npz), which checks
  that h1, U and the gauge are the DMRG's; the densities are checked against the npz's too. --extend-bond B then
  sweeps on at bond B from it (warm start; --save-mps keeps the result in the same format).
- --su2-mps DIR (su2_state): a state cylinder_pumping.py --su2 saved (SU2|CPX, an exact singlet), optionally brought
  to --su2-bond multiplets (compression and SU(2) sweeps), converted exactly to SZ by block2's mps_change_to_sz: a
  singlet trial with the walkers' (N_up, N_dn) labels, the full spin projection at the cost of an unrotated trial.
  Measurements of the loaded state as it is, then stop (any of them together, one load of e.g. the YC5 D1000 state):
  --su2-overlap DIR [DIR ...] its fidelity with other saved SU(2) states (su2_overlaps); --su2-es NPZ its entanglement
  spectra at ring cuts, every SU(2) level expanded into its 2S + 1 S^z levels (su2_ring_spectra); --su2-one-body NPZ
  its one-body G_s[i, j] and bond dimerization (su2_one_body); --su2-densities NPZ (su2_site_densities).
Every trial's <S^2> is printed and kept in its meta (spin_square).
--compress CHI [CHI ...] writes one trial per bond dimension: block2's compress_mps (one SVD sweep, as trot's
compress_mps_qn) of a copy of the state, <out stem>_chi<CHI>.npz (0: the state as it is, at --out). Every trial gets
its own <H> and npdm.

For every trial the script measures its own one-body density matrix (the rdm1 the walkers start from) and with
--expectations all also <S^z_i S^z_j> and <S^+_i S^-_j> (for the extrapolated estimators 2 <O>_mixed - <O>_trial of
hofstadter_observables.py), converts the MPS to trot's dense charge-labelled format (trot.gmps.block2_tools.
from_block2_mps), checks its densities and nearest-neighbour hops against block2's npdm, prints its entanglement
entropies at the cuts (--cuts, sites left of the cut; default the paper's, trot.gmps.entanglement.default_cuts) and
writes a trial file (trot.gmps.trial_files.save_trial_file) that run_mps_cpmc.py --trial-file runs as it is (complex
walkers, phaseless constraint), with es_<trial stem>.npz next to it (its entanglement spectra in cylinder_pumping.py's
es format, for plot_entanglement_spectrum.py). --reference-es also writes the state's own spectra to
es_<out stem>_full.npz, the reference for the trials' and for the CPMC's (hofstadter_observables.py --es-dir), when no
trial keeps the whole state.

It needs numpy and block2 only (~/.trot312_block2), no JAX.

    python hofstadter_cylinder_trial.py --Ly 3 --Lx 12 --U 8 --bond-dims 256 512 1024 --out .../yc3x12_U8.npz
    python hofstadter_cylinder_trial.py --Ly 3 --Lx 12 --U 8 --phi 0.785398 --kind spin --out ...
    python hofstadter_cylinder_trial.py --Ly 3 --Lx 24 --u-ramp 6 15 --out ...
    python hofstadter_cylinder_trial.py --Ly 3 --Lx 40 --from-mps .../YC3x40/gs_YC3x40_U8_mps --compress 256 512 \\
        --out .../trials/yc3x40_U8.npz
    python hofstadter_cylinder_trial.py --Ly 3 --Lx 40 --from-mps .../YC3x40/gs_YC3x40_U8_mps --extend-bond 2048 \\
        --save-mps .../YC3x40/gs_YC3x40_U8_M2048_mps --compress 2048 --expectations one_body --out ...
    python hofstadter_cylinder_trial.py --Ly 3 --Lx 40 --from-mps .../YC3x40/gs_YC3x40_U8_M256_mps --flux-path \\
        --kind charge --flux-start -0.25 --expectations one_body --out .../trials/flux/yc3x40_U8_chi256.npz

CHECKS OF ANY STATE (the trial study, notes/trial_fidelity_and_symmetry.md Section 11):
- --reference-su2 DIR: a saved SU(2) state (the YC5 D1000), converted exactly to SZ (reference_to_sz; its <H> checked
  against its run npz, which also checks the gauge and U): the fidelity |<ref|psi>| / norms of the state (after the
  DMRG, sweeps or dressing) and of every trial is printed and kept in the meta (reference_fidelity);
- --translation-overlaps JSON: <psi|T_y^m|psi> / <psi|psi> of the state and of every trial (ring_translation.py: the
  exact ring transfer on sector blocks, no dense tensors: the D1000 reference too) and the K_y weights;
- --measure-trials FILE ...: no DMRG: each trial file loaded into block2 (seed_mps), its <H>, <S^2> and the two checks
  above, to --measure-out JSON; --rewrite-dir DIR writes each again there with its block2 npdm (--expectations: the
  rdm1 the walkers start from, which run_mps_cpmc.py would otherwise compute in O(L^2 chi^3)) and es_*.npz
  (population_refit.py's trials have none).
--allow-unconverged loads a --su2-mps / --from-mps state whose run npz says "not converged" (a short parent: a few
sweeps at a larger bond, test 1); --su2-final-noise keeps the noise on in the last SU(2) sweeps (test 2).

STRONG COUPLING (--spin-model ORDER, test 4): the fresh DMRG optimises the effective spin Hamiltonian of
strong_coupling.py (the Schrieffer-Wolff series to ORDER = 2, 3 or 4 in t / U, exact cluster by cluster) plus
--spin-penalty sum_i n_i,up n_i,dn (the state stays singly occupied: the spin terms conserve every n_i), not H: M has
only spin entanglement. --sw-dress then applies the first-order SW unitary e^S (S = (T_-1 - T_+1) / U: the doublon-
holon pairs, block2 td_dmrg with K = i S over t = i in --sw-steps RK4 steps at bond --sw-bond) and the trials
(--compress) are compressions of e^S|M>. <H> and the trial file are the true Hubbard ones.

REFERENCE-FREE OPTIMISATION AT THE TRIAL BOND (notes Section 12): energy minimisation at a fixed bond spends the
Schmidt space on short-range charge dressing (worth ~U) and loses spin structure (worth ~J), the error CPMC cannot
absorb. Besides the rotated frame above (--spin-model --sw-dress --sw-bond = the trial bond):
- --su2-filter-tau TAU (filtered_fixed_point): the fixed point of T <- P_D[e^(-TAU H) T] from the --su2-bond
  compression (imaginary-time TDVP at the working bond --su2-filter-bond, then the truncation back to --su2-bond),
  the stationary point of F_tau = <T|e^(-TAU H)|T> / <T|T> on the bond-D manifold: an error at Delta above E0 costs
  1 - exp(-TAU Delta), the energy at TAU -> 0, the fidelity at TAU Delta >> 1;
- --su2-cut-spin MU: the SU(2) sweeps minimise H - MU sum_c S_L(c)^2 (S_L(c) the spin left of ring cut c), a reward
  for the spin fluctuation through the cuts (F_S = <S_L^2> / 3 in a singlet). The full sum is unbounded in the length
  (polarised domains or edge spins: MU 0.1 and 0.3 ran away at YC5x40), so --su2-cut-spin-window W rewards only its
  local part sum_c -S_L^W(c) . S_R^W(c), the W rings on each side of each cut (a bounded exchange between rings);
  --ring-field is the isotropy knob;
- --nroots (state-averaged basis): the lowest root is chosen among every root extracted (extract_lowest_root).
Each SU(2) run of these prints the mean F_S over the bulk ring cuts (cut_fs_meter).

--flux-path (flux_path): the flux of --kind threaded from the --from-mps ground state along cylinder_pumping.py's path
(--flux-steps, --flux-start, --flux-sweeps noiseless half-sweeps per step at the state's bond), each step's state the
trial at its flux, as it is: <out stem>_<kind><s tag>_k<KK>.npz, with the states and a summary (Q_L, S^z_L, overlaps)
next to them.

The electrons default to one per site with the smallest S_z >= 0 (N_up = ceil(L/2)); --n-up/--n-down change the sector
(the gaps of the paper: (N_up, N_dn) = (N/2+1, N/2-1) for the triplet, N +- 1 and N +- 2 for the charge gaps).
Each bond dimension of --bond-dims gets --sweeps sweeps (noise 1e-4 on the first, 1e-5 later), the last one also
--final-sweeps noiseless ones. The DMRG starts from a random MPS at the first bond dimension.

Environment: OMP_NUM_THREADS (block2 threads), STACK_GB (block2 memory pool, default 24), B2_SCRATCH or TMPDIR (the
scratch directory, deleted at the end).
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root: trot's NumPy-only modules

from pyblock2.driver.core import DMRGDriver, SymmetryTypes  # noqa: E402

from trot.gmps import entanglement as ent  # noqa: E402
from trot.gmps.block2_tools import (  # noqa: E402
    from_block2_mps,
    from_block2_sites,
    prune_sectors,
    right_canonicalize,
    site_blocks,
)
from trot.gmps.hofstadter import ring_translation as rt  # noqa: E402
from trot.gmps.hofstadter import strong_coupling as sc  # noqa: E402
from trot.gmps.hofstadter.gaussian_seed import to_block2_mps_cpx  # noqa: E402
from trot.gmps.hofstadter.hofstadter_observables import mean_bond_dimerization  # noqa: E402
from trot.gmps.trial_files import read_trial_file, save_trial_file  # noqa: E402
from trot.ham.flux_lattices import (  # noqa: E402
    CYLINDER_GAUGES,
    cylinder_u_ramp,
    ring_dimerized,
    ring_modulated,
    ring_pairs,
    ring_scaled,
    triangle_fluxes,
    triangular_cylinder_triangles,
    triangular_flux_cylinder,
    triangular_flux_xc_cylinder,
    triangular_xc_triangles,
)


def su2_measurements(args):
    """The SU(2) measurement options given (each measures the --su2-mps state as it is; then the run stops)."""
    given = {"--su2-densities": args.su2_densities is not None, "--su2-overlap": bool(args.su2_overlap),
             "--su2-es": args.su2_es is not None, "--su2-one-body": args.su2_one_body is not None}
    return [name for name, on in given.items() if on]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--Lx", type=int, required=True, help="rings (YC) or columns (XC) along the open direction")
    parser.add_argument("--Ly", type=int, required=True,
                        help="sites around the cylinder: per ring (YC; 3, 5, 7 in arXiv:2510.19907) or per column (XC)")
    parser.add_argument("--geometry", choices=["yc", "xc"], default="yc",
                        help="yc: circumference along a bond (trot.ham.flux_lattices.triangular_flux_cylinder); xc: "
                             "along a next-nearest-neighbour direction, the sqrt(3)L tori of arXiv:2608.02753 opened "
                             "(triangular_flux_xc_cylinder; --Lx 12 --Ly 4 is their 48-site cluster), midpoint gauge")
    parser.add_argument("--u-steps", type=int, default=1,
                        help="DMRG only: start at U = 0 and raise U as U k/u_steps (k = 0 .. u_steps-1), --sweeps "
                             "sweeps each at the first bond dimension, before the bond ladder at U (1: start at U)")
    parser.add_argument("--U", type=float, default=None, help="on-site U (or --u-ramp; --from-mps: the npz's)")
    parser.add_argument("--u-ramp", type=float, nargs=2, default=None, metavar=("U_FIRST", "U_LAST"),
                        help="U growing linearly from the first ring to the last")
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--flux", type=float, default=np.pi / 2, help="flux per triangle (default pi/2)")
    parser.add_argument("--phi", type=float, default=0.0, help="flux threaded through the cylinder")
    parser.add_argument("--kind", choices=["charge", "spin"], default="charge",
                        help="charge: both spins see phi; spin: up phi, down -phi")
    parser.add_argument("--gauge", choices=CYLINDER_GAUGES, default=None,
                        help="the hopping phases (trot.ham.flux_lattices); default divic with --from-mps (the gauge "
                             "of cylinder_pumping.py), midpoint otherwise")
    parser.add_argument("--n-up", type=int, default=None)
    parser.add_argument("--n-down", type=int, default=None)
    parser.add_argument("--bond-dims", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--sweeps", type=int, default=4, help="sweeps at every bond dimension")
    parser.add_argument("--final-sweeps", type=int, default=4, help="noiseless sweeps at the last bond dimension")
    parser.add_argument("--from-mps", type=Path, default=None,
                        help="no DMRG: the block2 MPS directory cylinder_pumping.py saved (gs_<name>_mps, tag SAVED)")
    parser.add_argument("--gs-npz", type=Path, default=None,
                        help="--from-mps: the run's npz (energy, densities, U); default the directory's name without "
                             "_mps, .npz")
    parser.add_argument("--extend-bond", type=int, default=None,
                        help="--from-mps: more DMRG at this bond dimension from the loaded state first (warm start), "
                             "e.g. 2048 from cylinder_pumping.py's 1000")
    parser.add_argument("--extend-sweeps", type=int, default=8,
                        help="--extend-bond: half-sweeps, the first half with noise --extend-noise, then noiseless "
                             "(they stop early once the energy changes by less than 1e-8)")
    parser.add_argument("--extend-noise", type=float, default=1e-5)
    parser.add_argument("--allow-unconverged", action="store_true",
                        help="--from-mps / --su2-mps: load the state even if its run npz says it is not converged (a "
                             "short parent: a few sweeps at a larger bond, saved with --su2-save-mps; test 1)")
    checks = parser.add_argument_group("checks of any state (the trial study; see CHECKS OF ANY STATE below)")
    checks.add_argument("--reference-su2", type=Path, default=None,
                        help="a saved SU(2) state (cylinder_pumping.py --su2 format, e.g. the YC5 D1000): the fidelity "
                             "|<ref|psi>| / norms of the state and of every trial with it (in SZ, exactly converted)")
    checks.add_argument("--translation-overlaps", type=Path, default=None, metavar="JSON",
                        help="YC: <psi|T_y^m|psi> / <psi|psi> and the K_y weights of the state and of every trial (exact "
                             "block ring transfer, ring_translation.py), printed and written to this json")
    checks.add_argument("--measure-trials", type=Path, nargs="+", default=None, metavar="FILE",
                        help="no DMRG: load each trial file (h1, U and electrons must be the run's) and measure its <H>, "
                             "<S^2>, --reference-su2 fidelity and --translation-overlaps; then stop")
    checks.add_argument("--measure-out", type=Path, default=None, help="--measure-trials: the numbers as json")
    checks.add_argument("--rewrite-dir", type=Path, default=None,
                        help="--measure-trials: write every trial again in this directory (same name) with block2's npdm "
                             "(--expectations), <H> and es_*.npz")
    strong = parser.add_argument_group("strong coupling (test 4; see STRONG COUPLING below)")
    strong.add_argument("--spin-model", type=int, choices=[0, 2, 3, 4], default=0,
                        help="the fresh DMRG optimises the effective spin Hamiltonian to this order in t / U (strong_"
                             "coupling.py; 3 has the triangles' chirality, 4 ring exchange) instead of H (0: H)")
    strong.add_argument("--spin-penalty", type=float, default=50.0,
                        help="--spin-model: + this times sum_i n_i,up n_i,dn in the sweeps (single occupancy)")
    strong.add_argument("--sw-dress", action="store_true",
                        help="--spin-model: apply the first-order SW unitary e^S to the DMRG state before the trials")
    strong.add_argument("--sw-steps", type=int, default=4, help="--sw-dress: RK4 steps from t = 0 to i")
    strong.add_argument("--sw-bond", type=int, default=None,
                        help="--sw-dress: the bond of the dressed state (default twice the DMRG's last bond)")
    shape = parser.add_argument_group("the trial's own optimisation at its bond (the IQH/CSL study: order and phase "
                                      "structure without a larger bond)")
    shape.add_argument("--dimer-field", type=float, default=0.0,
                       help="optimise the state (every DMRG sweep: the ramp, --extend-bond, the SU(2) sweeps, "
                            "--seed-trial) in h1 with the hops between rings x and x + 1 scaled by 1 + delta (-1)^x "
                            "(flux_lattices.ring_dimerized: a column-dimerization field); <H>, the checks and the trial "
                            "file are those of the true h1, the trial's bond dimerization is printed (YC)")
    shape.add_argument("--ring-field", type=float, default=0.0,
                       help="optimise the state (every DMRG sweep, as --dimer-field) in h1 with the hops within each "
                            "ring scaled by 1 - epsilon (flux_lattices.ring_scaled): energy-optimised DMRG at a small "
                            "bond over-binds the rings and under-binds the inter-ring bonds, losing the CSL's long-range "
                            "spin structure; a positive epsilon pushes back. <H> and the trial file are the true h1's; "
                            "combines with --dimer-field")
    shape.add_argument("--ring-modulation", type=float, default=0.0,
                       help="optimise the state (every DMRG sweep, as --dimer-field) in h1 with the hop (x, y) - (x, "
                            "y + 1) of every ring scaled by 1 + epsilon cos(2 pi (y + 1/2) / Ly) "
                            "(flux_lattices.ring_modulated): breaks the ring translation on purpose (the causal test "
                            "of a broken K_y in the trial). <H> and the trial file are the true h1's; combines with "
                            "the other fields and with --su2-fidelity-reward")
    shape.add_argument("--nroots", type=int, default=1,
                       help="state-averaged DMRG over the lowest NROOTS states (equal weights; fresh DMRG only), the "
                            "trial its lowest root (block2 split_mps): the shared basis has to keep the low-lying "
                            "excitations (spin sectors, dimer fluctuations) that a ground-state-only energy optimisation "
                            "at a small bond truncates first")
    shape.add_argument("--root-weights", type=float, nargs="+", default=None,
                       help="--nroots: the state-average weights, one per root (default equal), e.g. 0.6 0.2 0.2")
    shape.add_argument("--spin-reward", type=float, default=0.0,
                       help="optimise the state (every SZ DMRG sweep, as --dimer-field) in H - LAMBDA sum_x sum_r "
                            "(-1)^r S_ring(x) . S_ring(x + r), r in --spin-reward-range (add_ring_spin_reward): a reward "
                            "for the CSL's staggered long-range ring spin correlations, which energy-optimised DMRG at a "
                            "small bond loses; <H> and the trial are the true h1's, and every trial prints the "
                            "correlation sum (and a check of the spin terms against block2's S^2)")
    shape.add_argument("--spin-reward-range", type=int, nargs=2, default=[2, 0], metavar=("R_MIN", "R_MAX"),
                       help="--spin-reward: the ring distances rewarded (R_MAX 0: up to Lx - 1; default 2 0: all but "
                            "the nearest rings)")
    shape.add_argument("--seed-trial", type=Path, default=None,
                       help="start the DMRG from this trial file's MPS (e.g. hofstadter/parton_trial.py's Gutzwiller-"
                            "projected Chern insulator, the CSL's parton phase structure) instead of a random state: "
                            "--sweeps half-sweeps at the last --bond-dims with --seed-noise, then --final-sweeps "
                            "noiseless ones; the file's h1 and nelec must be the run's")
    shape.add_argument("--seed-noise", type=float, default=0.0,
                       help="--seed-trial: noise of the first --sweeps half-sweeps (0: plain descent from the seed, "
                            "which strong noise would wash out)")
    su2 = parser.add_argument_group("SU(2) source (--su2-mps): an exact spin singlet, converted to SZ")
    su2.add_argument("--su2-mps", type=Path, default=None,
                     help="instead of --from-mps: a cylinder_pumping.py --su2 state (gs_<name>_su2_mps, block2 SU2|CPX, "
                          "bond dims in multiplets), optionally brought to --su2-bond multiplets, then converted to SZ "
                          "(block2's mps_change_to_sz): a trial that is an exact singlet with (N_up, N_dn) labels (see "
                          "SU(2) SOURCE below)")
    su2.add_argument("--su2-bond", type=int, default=None,
                     help="--su2-mps: compress the state to this many multiplets, then converge an SU(2) DMRG there "
                          "(--su2-noisy-sweeps, then noiseless sweeps until |DE| < --su2-tol; default: convert it as "
                          "it is)")
    su2.add_argument("--su2-noisy-sweeps", type=int, default=20,
                     help="--su2-bond: half-sweeps with noise --su2-noise after the compression")
    su2.add_argument("--su2-max-sweeps", type=int, default=80,
                     help="--su2-bond: noiseless half-sweeps at most after the noisy ones; they stop once the energy "
                          "changes by less than --su2-tol between two half-sweeps (converged)")
    su2.add_argument("--su2-tol", type=float, default=1e-7)
    su2.add_argument("--su2-fidelity-reward", type=float, default=0.0,
                     help="--su2-bond sweeps: optimise <H> - LAMBDA |<loaded|psi>|^2 instead of <H> (block2 dmrg "
                          "proj_mpss = the loaded state, proj_weights = -LAMBDA): a dial between energy-optimised DMRG "
                          "(0) and the compression (large LAMBDA); the swept state's fidelity with the loaded one is "
                          "printed and kept in the meta (the dose-response test of the spin-entanglement error)")
    su2.add_argument("--su2-cut-spin", type=float, default=0.0,
                     help="--su2-bond sweeps: optimise <H> - MU sum_c S_L(c)^2 instead of <H>, S_L(c) the total spin "
                          "left of ring cut c = 1 .. Lx - 1 (su2_cut_spin_terms; <S_L(c)^2> = 3 F_S(c) in a singlet): a "
                          "reward for the spin fluctuation through the cuts that energy-optimised DMRG at a small bond "
                          "loses (method 3b of notes Section 12); the bulk mean F_S is printed before and after. "
                          "UNBOUNDED without --su2-cut-spin-window (MU 0.1 and 0.3 ran away at YC5x40)")
    su2.add_argument("--su2-cut-spin-window", type=int, default=0,
                     help="--su2-cut-spin: reward only the local part of S_L(c)^2, sum_c -S_L^W(c) . S_R^W(c) with "
                          "the spin of the W rings on each side of each cut (windowed_cut_spin_weights): an exchange "
                          "between rings within 2 W - 1 of each other, bounded per cut. 0 (default): the full sum, "
                          "which a state with polarised domains or edge spins can grow as Lx^3 at an energy cost "
                          "~Lx. With --reference-su2 the reference's two bulk F_S values are printed (validation)")
    su2.add_argument("--su2-noise", type=float, default=1e-5)
    su2.add_argument("--su2-final-noise", type=float, default=0.0,
                     help="--su2-bond: the noise of the last (--su2-max-sweeps) half-sweeps, 0 by default: with it on, "
                          "the kept states are chosen for the perturbed density matrix (block2's perturbative noise: "
                          "the directions H|psi> needs) rather than for the energy optimum at the bond (test 2; give "
                          "--su2-tol 0 for a fixed number of them)")
    su2.add_argument("--su2-save-mps", type=Path, default=None,
                     help="--su2-mps: save the SU(2) state after the sweeps (cylinder_pumping.py's format, tag SAVED; "
                          "loadable with --su2-mps)")
    su2.add_argument("--su2-densities", type=Path, default=None,
                     help="--su2-mps: write the loaded state's densities and double occupancy <n_i,up n_i,dn> per site "
                          "to this npz and stop (no compression, conversion or trial): the run npz's keys plus double, "
                          "read by state_densities.py (the YC5 SU(2) references have no trial file; see "
                          "su2_site_densities)")
    su2.add_argument("--su2-overlap", type=Path, nargs="+", default=None,
                     help="--su2-mps: the fidelity |<loaded|state>| / norms of the loaded state with each of these "
                          "saved SU(2) states (cylinder_pumping.py --su2 or --su2-save-mps directories, e.g. a D200 "
                          "trial's state against its D1000 parent), and their <H>; then stop (see su2_overlaps)")
    su2.add_argument("--su2-overlap-out", type=Path, default=None,
                     help="--su2-overlap: also write the numbers to this json")
    su2.add_argument("--su2-es", type=Path, default=None,
                     help="--su2-mps: the entanglement spectra of the loaded state at the ring cuts (--cuts, sites, "
                          "whole rings; default the paper's), each reduced Schmidt value of a spin-S multiplet as "
                          "2S + 1 levels lambda^2 / (2S + 1) in the S^z sectors, written as cylinder_pumping.py's "
                          "es_*.npz (es_symmetry.py, plot_entanglement_spectrum.py); then stop (su2_ring_spectra)")
    su2.add_argument("--su2-one-body", type=Path, default=None,
                     help="--su2-mps: the loaded state's one-body G_s[i, j] = <c+_is c_js> (the spin-summed SU(2) "
                          "1-pdm / 2 for each spin of the singlet), checked against <H_kin>, with its bond "
                          "dimerization, to this npz; then stop (su2_one_body)")
    parser.add_argument("--save-mps", type=Path, default=None,
                        help="save the state (after --extend-bond) as a block2 MPS directory in cylinder_pumping.py's "
                             "format (tag SAVED, loadable with --from-mps), right after the DMRG")
    parser.add_argument("--reference-es", action="store_true",
                        help="also the entanglement spectra of the state itself, es_<out stem>_full.npz, when no trial "
                             "keeps all of it")
    filt = parser.add_argument_group("filtered-fidelity fixed point (--su2-filter-tau; method 2 of notes Section 12)")
    filt.add_argument("--su2-filter-tau", type=float, default=0.0,
                      help="--su2-bond without sweeps: iterate T <- P_D[e^(-TAU H) T] from the compression "
                           "(filtered_fixed_point): imaginary-time evolution over TAU at --su2-filter-bond, then the "
                           "truncation back to --su2-bond; the trial is the fixed point (0: off)")
    filt.add_argument("--su2-filter-bond", type=int, default=None,
                      help="the working bond D' of the imaginary-time step (default 2 x --su2-bond): a convergence "
                           "parameter, the result must not depend on it")
    filt.add_argument("--su2-filter-dt", type=float, default=0.1, help="imaginary-time step (rounded to TAU / n)")
    filt.add_argument("--su2-filter-iters", type=int, default=3, help="fixed-point iterations at most")
    filt.add_argument("--su2-filter-tol", type=float, default=1e-4,
                      help="stop once 1 - |<T_k|T_k+1>| / norms < this between two iterates")
    filt.add_argument("--su2-filter-method", choices=["tdvp", "rk4"], default="tdvp",
                      help="block2 td_dmrg: tdvp (two-site TDVP, exact local exponentials: stable for any step) or "
                           "rk4 (time-step targeting: unstable once dt x (E - E0) > 2.8, use dt <= 0.04 at U = 15)")
    parser.add_argument("--compress", type=int, nargs="+", default=None,
                        help="one trial per bond dimension (block2 compress_mps), <out stem>_chi<CHI>.npz; 0 = the "
                             "state as it is, at --out (the default); a bond >= the state's keeps it whole")
    parser.add_argument("--expectations", choices=["all", "one_body", "none"], default="all",
                        help="the trial's npdm: one_body (+ spin_density, the walkers' rdm1), all (+ szsz, spsm), none "
                             "(no rdm1 in the file: run_mps_cpmc.py then computes it, O(L^2 chi^3))")
    parser.add_argument("--no-expectations", action="store_true", help="same as --expectations none")
    parser.add_argument("--cuts", type=int, nargs="+", default=None,
                        help="entanglement printout: sites left of each cut (default the paper's, Lx/4, Lx/4+1, Lx/2, "
                             "Lx/2+1 rings)")
    parser.add_argument("--out", type=Path, default=None, help="the trial file (.npz) to write (not with --no-trial)")
    parser.add_argument("--no-trial", action="store_true",
                        help="stop before the trials: the state's SZ bond, <H> and <S^2> only (with --save-mps / "
                             "--su2-save-mps the state is kept, e.g. to compare --su2-bond settings first)")
    flux = parser.add_argument_group("adiabatic flux path (--flux-path): one trial per threaded flux, from --from-mps")
    flux.add_argument("--flux-path", action="store_true",
                      help="thread the flux (--kind) through the cylinder as cylinder_pumping.py's flux stage does, "
                           "from the --from-mps ground state at its bond, and write a trial at every flux of the cycle "
                           "(see FLUX PATH below)")
    flux.add_argument("--flux-steps", type=int, default=16, help="steps from 0 to 2 pi (cylinder_pumping.py's default)")
    flux.add_argument("--flux-start", type=float, default=0.0,
                      help="first thread from 0 to this flux (units of 2 pi, a multiple of 1/flux_steps), then the 2 pi "
                           "cycle from there (cylinder_pumping.py's --flux-start: -0.25 for the IQH charge pump, -0.5 "
                           "for a spin pump)")
    flux.add_argument("--flux-sweeps", type=int, default=4, help="half-sweeps per step, without noise")
    flux.add_argument("--flux-dav-tol", type=float, default=1e-8)
    flux.add_argument("--flux-dav-max-iter", type=int, default=4000)
    flux.add_argument("--flux-bond", type=int, default=None, help="the steps' bond dimension (default the state's)")
    flux.add_argument("--flux-trials", choices=["cycle", "all"], default="cycle",
                      help="cycle: trials at the cycle's fluxes only (not on the way to --flux-start); all: every step")
    flux.add_argument("--reference-npz", type=Path, default=None,
                      help="a cylinder_pumping.py flux_*.npz of the same path: its energies, Q_L and S^z_L are printed "
                           "next to these at the same fluxes (another bond: Q_L and S^z_L should agree, E nearly)")
    args = parser.parse_args(argv)
    if args.no_expectations:
        args.expectations = "none"
    if args.su2_overlap_out is not None and not args.su2_overlap:
        parser.error("--su2-overlap-out needs --su2-overlap")
    if su2_measurements(args):
        named = ", ".join(su2_measurements(args))
        if args.su2_mps is None:
            parser.error(f"{named}: measurements of a --su2-mps state")
        if args.su2_bond or args.compress or args.flux_path or args.su2_save_mps or args.out or args.reference_es:
            parser.error(f"{named} measure the --su2-mps state as it is and write nothing else: no --su2-bond, "
                         "--compress, --flux-path, --su2-save-mps, --reference-es or --out")
        args.no_trial = True
        if args.reference_su2 or args.translation_overlaps:
            parser.error(f"{named} stop before the SZ state: no --reference-su2 or --translation-overlaps (measure "
                         "the --su2-mps state as it is with --no-trial instead)")
    if args.measure_trials:
        if (args.from_mps or args.su2_mps or args.flux_path or args.compress or args.out or args.extend_bond
                or args.spin_model or args.nroots > 1 or args.seed_trial or args.save_mps or args.reference_es
                or args.u_ramp is not None or args.u_steps > 1):
            parser.error("--measure-trials measures trial files as they are: no state source (--from-mps, --su2-mps, "
                         "--seed-trial, --spin-model), --compress, --out, --save-mps, --reference-es or U ramp")
        args.no_trial = True
    elif args.measure_out is not None or args.rewrite_dir is not None:
        parser.error("--measure-out and --rewrite-dir go with --measure-trials")
    if args.translation_overlaps is not None and (args.geometry != "yc" or args.flux_path):
        parser.error("--translation-overlaps: YC rings (site x Ly + y), no --flux-path")
    if args.allow_unconverged and args.from_mps is None and args.su2_mps is None:
        parser.error("--allow-unconverged goes with --from-mps or --su2-mps")
    if args.su2_final_noise < 0 or (args.su2_final_noise and not args.su2_bond):
        parser.error("--su2-final-noise: a noise >= 0 for the --su2-bond sweeps")
    if args.spin_model:
        if (args.from_mps is not None or args.su2_mps is not None or args.seed_trial is not None or args.nroots > 1
                or args.flux_path or args.u_ramp is not None or args.u_steps > 1 or args.spin_reward
                or args.dimer_field or args.ring_field or args.ring_modulation):
            parser.error("--spin-model: a fresh DMRG from a random state at a uniform U, without --from-mps, --su2-mps, "
                         "--seed-trial, --nroots, --flux-path, --u-steps, sweep fields or rewards")
        if args.spin_penalty <= 0:
            parser.error("--spin-penalty must be positive")
    if args.sw_dress and not args.spin_model:
        parser.error("--sw-dress dresses a --spin-model state")
    if args.sw_steps < 1 or (args.sw_bond is not None and args.sw_bond < 1):
        parser.error("--sw-steps and --sw-bond must be positive")
    if args.out is None and not args.no_trial:
        parser.error("--out is required (except with --no-trial)")
    if args.no_trial and (args.flux_path or args.compress or args.reference_es):
        parser.error("--no-trial writes no files: no --flux-path, --compress or --reference-es")
    if args.flux_path:
        if args.from_mps is None:
            parser.error("--flux-path starts from a --from-mps ground state")
        if args.phi != 0.0 or args.compress or args.extend_bond or args.save_mps or args.geometry != "yc":
            parser.error("--flux-path: no --phi, --compress, --extend-bond or --save-mps; YC only (the states are the "
                         "trials, at the ground state's bond)")
        n_pre = abs(args.flux_start) * args.flux_steps
        if abs(n_pre - round(n_pre)) > 1e-9:
            parser.error("--flux-start must be a multiple of 1/flux_steps")
        if args.expectations == "none":
            parser.error("--flux-path measures every state's densities: --expectations one_body or all")
    if args.from_mps is None and args.su2_mps is None and (args.U is None) == (args.u_ramp is None):
        parser.error("give --U or --u-ramp")
    if args.from_mps is not None and args.u_ramp is not None:
        parser.error("--from-mps takes U from the run's npz (a uniform U)")
    if args.extend_bond is not None and args.from_mps is None:
        parser.error("--extend-bond continues a --from-mps state (without it, use --bond-dims)")
    if args.su2_mps is not None:
        if args.from_mps is not None or args.flux_path:
            parser.error("--su2-mps replaces --from-mps (and has no --flux-path)")
        if args.u_ramp is not None or args.kind == "spin" and args.phi or args.geometry != "yc":
            parser.error("--su2-mps: YC, a uniform U (the run's) and no spin flux (SU(2) symmetric H)")
    elif args.su2_bond is not None or args.su2_save_mps is not None:
        parser.error("--su2-bond and --su2-save-mps need --su2-mps")
    fields = args.dimer_field or args.ring_field or args.ring_modulation
    if fields and (args.geometry != "yc" or args.flux_path):
        parser.error("--dimer-field / --ring-field / --ring-modulation: YC rings (index x Ly + y), no --flux-path")
    if fields and ((args.su2_mps is not None and not args.su2_bond)
                   or (args.from_mps is not None and not args.extend_bond)):
        parser.error("--dimer-field / --ring-field / --ring-modulation act in the sweeps: with --su2-mps give "
                     "--su2-bond, with --from-mps --extend-bond")
    if args.su2_fidelity_reward:
        if args.su2_fidelity_reward < 0:
            parser.error("--su2-fidelity-reward is a reward (lambda >= 0)")
        if args.su2_mps is None or not args.su2_bond or not (args.su2_noisy_sweeps or args.su2_max_sweeps):
            parser.error("--su2-fidelity-reward acts in the SU(2) sweeps: give --su2-mps, --su2-bond and sweeps")
    if args.su2_cut_spin:
        if args.su2_cut_spin < 0:
            parser.error("--su2-cut-spin is a reward (MU >= 0)")
        if args.su2_mps is None or not args.su2_bond or not (args.su2_noisy_sweeps or args.su2_max_sweeps):
            parser.error("--su2-cut-spin acts in the SU(2) sweeps: give --su2-mps, --su2-bond and sweeps")
    if args.su2_cut_spin_window < 0:
        parser.error("--su2-cut-spin-window W: W >= 1 rings (0: the full, unbounded sum)")
    if args.su2_cut_spin_window and not args.su2_cut_spin:
        parser.error("--su2-cut-spin-window goes with --su2-cut-spin")
    filter_given = (args.su2_filter_bond is not None or args.su2_filter_dt != 0.1 or args.su2_filter_iters != 3
                    or args.su2_filter_tol != 1e-4 or args.su2_filter_method != "tdvp")
    if args.su2_filter_tau:
        if args.su2_filter_tau < 0:
            parser.error("--su2-filter-tau must be positive")
        if args.su2_mps is None or not args.su2_bond:
            parser.error("--su2-filter-tau filters the --su2-bond compression of a --su2-mps state")
        if args.su2_noisy_sweeps or args.su2_max_sweeps:
            parser.error("--su2-filter-tau: the trial is the filter's fixed point, which energy sweeps would undo: "
                         "give --su2-noisy-sweeps 0 --su2-max-sweeps 0")
        if fields or args.su2_fidelity_reward or args.su2_cut_spin:
            parser.error("--su2-filter-tau has no sweeps: no sweep fields, --su2-fidelity-reward or --su2-cut-spin")
        if not 0 < args.su2_filter_dt <= args.su2_filter_tau:
            parser.error("--su2-filter-dt: 0 < dt <= --su2-filter-tau")
        if args.su2_filter_iters < 1 or args.su2_filter_tol < 0:
            parser.error("--su2-filter-iters >= 1 and --su2-filter-tol >= 0")
        if args.su2_filter_bond is not None and args.su2_filter_bond < args.su2_bond:
            parser.error("--su2-filter-bond is the working bond: at least --su2-bond")
    elif filter_given:
        parser.error("--su2-filter-bond / -dt / -iters / -tol / -method go with --su2-filter-tau")
    if args.spin_reward:
        if args.geometry != "yc" or args.flux_path or args.su2_mps is not None:
            parser.error("--spin-reward: YC rings, SZ sweeps (no --su2-mps), no --flux-path")
        if args.from_mps is not None and not args.extend_bond:
            parser.error("--spin-reward acts in the sweeps: with --from-mps give --extend-bond")
        if args.spin_reward_range[0] < 1 or (args.spin_reward_range[1] and
                                             args.spin_reward_range[1] < args.spin_reward_range[0]):
            parser.error("--spin-reward-range: 1 <= R_MIN <= R_MAX (R_MAX 0: up to Lx - 1)")
    if args.nroots < 1:
        parser.error("--nroots must be positive")
    if args.root_weights is not None and (len(args.root_weights) != args.nroots or args.nroots < 2
                                          or min(args.root_weights) <= 0):
        parser.error("--root-weights: one positive weight per root, with --nroots > 1")
    if args.nroots > 1 and (args.from_mps is not None or args.su2_mps is not None or args.seed_trial is not None
                            or args.flux_path):
        parser.error("--nroots: a fresh state-averaged DMRG (no --from-mps, --su2-mps, --seed-trial, --flux-path)")
    if args.seed_trial is not None:
        if args.from_mps is not None or args.su2_mps is not None or args.flux_path:
            parser.error("--seed-trial replaces the random start of a fresh DMRG: no --from-mps, --su2-mps, "
                         "--flux-path")
        if args.u_steps > 1:
            parser.error("--seed-trial starts at the final U: no --u-steps")
    return args


def hamiltonian_mpo(driver, h_up, h_dn, u, extra=None):
    """sum_ij (h_up[i, j] c+_i,up c_j,up + h_dn[i, j] c+_i,dn c_j,dn) + sum_i u_i n_i,up n_i,dn (c, d: up; C, D: down;
    the same expressions and conventions as ../slurm/hofstadter_flux_threading.py and cylinder_pumping.py); extra:
    an optional function adding more terms to the expression builder (--spin-reward)."""
    n = len(h_up)
    b = driver.expr_builder()
    i, j = np.nonzero(h_up)
    b.add_term("cd", np.column_stack([i, j]).ravel(), h_up[i, j])
    i, j = np.nonzero(h_dn)
    b.add_term("CD", np.column_stack([i, j]).ravel(), h_dn[i, j])
    on_site = float(u) if np.ndim(u) == 0 else np.asarray(u, dtype=float)  # one value, or one per site (term)
    b.add_term("cdCD", np.repeat(np.arange(n), 4), on_site)
    if extra is not None:
        extra(b)
    return driver.get_mpo(b.finalize(), iprint=0)


# S_i . S_j = S^z_i S^z_j + (S^+_i S^-_j + S^-_i S^+_j) / 2 in SZ expressions: S^z = (n_up - n_dn) / 2 with n_up = "cd",
# n_dn = "CD"; S^+ = c+_up c_dn = "cD", S^- = c+_dn c_up = "Cd" (each a bosonic pair: no fermionic sign between sites)
SPIN_DOT_TERMS = (("cdcd", 0.25), ("cdCD", -0.25), ("CDcd", -0.25), ("CDCD", 0.25), ("cDCd", 0.5), ("CdcD", 0.5))


def add_spin_dot(b, i, j, weights):
    """sum_k weights[k] S_{i_k} . S_{j_k} into an SZ expression builder (sites i_k, j_k; i = j gives S_i^2)."""
    i, j = np.asarray(i, dtype=int), np.asarray(j, dtype=int)
    if len(i) == 0:
        return
    index = np.column_stack([i, i, j, j]).ravel()
    for expr, factor in SPIN_DOT_TERMS:
        b.add_term(expr, index, factor * np.asarray(weights, dtype=float))


def add_ring_spin_reward(b, lam, Lx, Ly, r_min, r_max):
    """-lam sum_x sum_{r_min <= r <= r_max} (-1)^r S_ring(x) . S_ring(x + r) (flux_lattices.ring_pairs): a reward for
    the staggered (along x) long-range ring spin correlations of the CSL. In the exact YC3x40 U15 state the ring sums
    alternate in sign with r (r = 1: -0.27, 2: +0.046, 3: -0.036, ...) and decay slowly; energy-optimised DMRG at bond
    256 keeps the r = 1 one (even 0.002 too strong) and loses the longer ones (28% left at r = 10), which a positive
    lam pushes back while r_min = 2 leaves the nearest rings alone."""
    i, j, r = ring_pairs(Lx, Ly, r_min, r_max)
    add_spin_dot(b, i, j, -lam * (-1.0) ** r)


def su2_hamiltonian_mpo(driver, h, u, extra=None):
    """hamiltonian_mpo in SU(2) mode for a spin-independent h, as cylinder_pumping.py --su2 builds it: (C+D)0 on (i, j)
    is sum_s c+_is c_js / sqrt2, and ((C+(C+D)0)1+D)0 on (i, i, i, i) is n_i,up n_i,dn; extra: an optional function
    adding more terms to the expression builder (--su2-cut-spin)."""
    n = len(h)
    b = driver.expr_builder()
    i, j = np.nonzero(h)
    b.add_term("(C+D)0", np.column_stack([i, j]).ravel(), np.sqrt(2) * h[i, j])
    on_site = float(u) if np.ndim(u) == 0 else np.asarray(u, dtype=float)
    b.add_term("((C+(C+D)0)1+D)0", np.repeat(np.arange(n), 4), on_site)
    if extra is not None:
        extra(b)
    return driver.get_mpo(b.finalize(), iprint=0)


# S_i . S_j in SU(2) expressions: the spin densities (C+D)2 of sites i and j (rank-1 tensor operators) coupled to a
# singlet, times -sqrt3 / 2 (block2's spin-spin correlator). tests/test_complex_mps.py pins the factor: sum_ij S_i . S_j
# of these terms is block2's S^2 on an S = 1 state, and the cut sums are 3 F_S of the Fock space.
SU2_SPIN_DOT = ("((C+D)2+(C+D)2)0", -np.sqrt(3.0) / 2.0)


def bulk_ring_cuts(Lx):
    """The ring cuts c (c rings left of the cut) of the middle half, Lx / 4 <= c <= Lx - Lx / 4 (all cuts at Lx < 4):
    the bulk where F_S is compared (es_symmetry's 10 and 11 rings at Lx = 40)."""
    cuts = [c for c in range(1, Lx) if Lx // 4 <= c <= Lx - Lx // 4]
    return cuts or list(range(1, Lx))


def cut_spin_weights(Lx, Ly, cuts=None):
    """w[i, j] = the number of ring cuts c in cuts (default 1 .. Lx - 1) with both sites i and j left of c, i.e. with
    max(ring_i, ring_j) < c (site x Ly + y in ring x): sum_{c in cuts} S_L(c)^2 = sum_ij w[i, j] S_i . S_j."""
    cuts = np.arange(1, Lx) if cuts is None else np.asarray(cuts, dtype=int)
    ring = np.arange(Lx * Ly) // Ly
    deepest = np.maximum.outer(ring, ring)
    return (deepest[None, :, :] < cuts[:, None, None]).sum(axis=0).astype(float)


def add_su2_spin_dot(b, i, j, weights):
    """sum_k weights[k] S_{i_k} . S_{j_k} into an SU(2) expression builder (sites i_k, j_k; i = j gives S_i^2)."""
    i, j = np.asarray(i, dtype=int), np.asarray(j, dtype=int)
    if len(i) == 0:
        return
    expr, factor = SU2_SPIN_DOT
    b.add_term(expr, np.column_stack([i, i, j, j]).ravel(), factor * np.asarray(weights, dtype=float))


def windowed_cut_spin_weights(Lx, Ly, window, cuts=None):
    """The local form of the cut-spin sum (--su2-cut-spin-window W): sum_{c in cuts} -S_L^W(c) . S_R^W(c), with
    S_L^W(c) the spin of the W rings left of cut c (rings c - W .. c - 1) and S_R^W(c) that of the W rings right of it
    (rings c .. c + W - 1), as sum_ij w[i, j] S_i . S_j (w symmetric: -1/2 per ordered pair and cut).

    In a singlet -S_L . S_R = S_L^2, so at W >= Lx this is cut_spin_weights' sum on every singlet. At finite W only
    pairs within 2 W - 1 rings enter, each with at most W cuts: a local exchange between rings. Its value per cut is at
    most s (s + 1), s = W Ly / 2. The full sum is unbounded in the length: polarised domains, or edge spins coupled into
    a singlet through the bulk, gain about Lx^3 at an energy cost about Lx (MU 0.1 and 0.3 ran away at YC5x40, notes
    Section 12). Here the edge spins gain nothing and a domain wall gains a bounded amount."""
    cuts = np.arange(1, Lx) if cuts is None else np.asarray(cuts, dtype=int)
    ring = np.arange(Lx * Ly) // Ly
    w = np.zeros((Lx * Ly, Lx * Ly))
    for c in cuts:
        left = ((ring >= c - window) & (ring < c)).astype(float)
        right = ((ring >= c) & (ring < c + window)).astype(float)
        w -= 0.5 * (np.outer(left, right) + np.outer(right, left))
    return w


def su2_cut_spin_terms(b, Lx, Ly, scale, cuts=None, window=0):
    """scale x sum_{c in cuts} S_L(c)^2 into an SU(2) expression builder (cut_spin_weights; --su2-cut-spin adds it
    with scale = -MU, a reward); with window W > 0 its local form, scale x sum_c -S_L^W(c) . S_R^W(c)
    (windowed_cut_spin_weights, --su2-cut-spin-window)."""
    w = windowed_cut_spin_weights(Lx, Ly, window, cuts) if window else cut_spin_weights(Lx, Ly, cuts)
    i, j = np.nonzero(w)
    add_su2_spin_dot(b, i, j, scale * w[i, j])


def cut_fs_meter(driver, identity, Lx, Ly, window=0):
    """A function state -> the mean over the bulk ring cuts (bulk_ring_cuts) of F_S(c) = <S_L(c)^2> / 3 (the spin
    fluctuation through the cut of a singlet, es_symmetry's F_S), from one SU(2) MPO of the cut sums. With window W > 0,
    the part of it within W rings on each side of the cut, <-S_L^W(c) . S_R^W(c)> / 3 (windowed_cut_spin_weights):
    F_S minus this is carried by spin correlations reaching further than W rings from the cut."""
    cuts = bulk_ring_cuts(Lx)
    b = driver.expr_builder()
    su2_cut_spin_terms(b, Lx, Ly, 1.0, cuts, window=window)
    meter = driver.get_mpo(b.finalize(), iprint=0)

    def mean_fs(state):
        norm = complex(driver.expectation(state, identity, state)).real
        return complex(driver.expectation(state, meter, state)).real / norm / 3.0 / len(cuts)

    return mean_fs


def filtered_fixed_point(driver, mpo, identity, ket, *, tau, dt, bond, filter_bond, iters, tol, method="tdvp",
                         loaded=None, reference=None, cut=None, say=print):
    """--su2-filter-tau: the fixed point of T <- P_D[e^(-tau H) T] / norm from ket (the compression to bond D).

    Each iteration evolves T in imaginary time over tau (block2 td_dmrg, exp(-t mpo) with real t, steps of about dt,
    normalised, working bond filter_bond from a two-site MPS), then truncates it back to bond D (compress_mps, one
    SVD sweep: the bond-D state closest to the filtered one). A stationary point of F_tau = <T|e^(-tau H)|T> / <T|T>
    on the bond-D manifold satisfies exactly this, so the iteration converges to the bond-D state that prices an
    error component at Delta above E0 by 1 - exp(-tau Delta): the energy (Delta tau) for Delta << 1 / tau, the
    fidelity (1) for Delta >> 1 / tau. filter_bond is a convergence parameter, not a parent state. Stops once
    1 - |<T_k|T_k+1>| / norms < tol. loaded / reference: states whose fidelity with every iterate is printed (the
    loaded state and --reference-su2, validation only); cut: cut_fs_meter's function. Returns (T, info for the
    meta)."""
    n_steps = max(1, int(round(tau / dt)))
    dt = tau / n_steps

    def norm(state):
        return abs(complex(driver.expectation(state, identity, state)))

    def fidelity(a, b):
        return abs(complex(driver.expectation(a, identity, b))) / np.sqrt(norm(a) * norm(b))

    say(f"filtered fixed point: tau {tau:g} in {n_steps} {method} steps of {dt:g} at working bond {filter_bond}, "
        f"then back to {bond}; at most {iters} iterations, stop at 1 - |<T_k|T_k+1>| < {tol:g}")
    rows, change, converged = [], float("inf"), False
    for k in range(iters):
        start = time.perf_counter()
        previous = driver.copy_mps(ket, tag=f"FPREV{k}")
        work, _ = driver.adjust_mps(driver.copy_mps(ket, tag=f"FIN{k}"), dot=2)
        filtered = driver.td_dmrg(mpo, work, delta_t=dt, target_t=tau, final_mps_tag=f"FILT{k}", te_type=method,
                                  n_steps=n_steps, bond_dims=[filter_bond] * n_steps, n_sub_sweeps=2,
                                  normalize_mps=True, hermitian=True, krylov_conv_thrd=1e-10, iprint=1)
        e_filtered = expectation_energy(driver, mpo, identity, filtered).real
        grown = int(filtered.info.get_max_bond_dimension())
        # block2's discarded weights are those of the unnormalised step (imaginary time multiplies the norm^2 by about
        # exp(-dt E) per step: 1773 at dt 0.1, 1.3e8 at dt 0.25 for YC5 U15), so each is divided by its step's norm^2
        te = driver._te
        discarded = float(max((abs(complex(d)) / max(abs(complex(s)), 1e-300) for d, s in zip(te.dws, te.normsqs)),
                              default=0.0))
        # validation only: how close the evolved state gets before the truncation costs it anything
        f_filtered = fidelity(reference, filtered) if reference is not None else None
        driver.compress_mps(filtered, max_bond_dim=bond)
        ket = filtered
        energy = expectation_energy(driver, mpo, identity, ket).real
        change = 1.0 - fidelity(previous, ket)
        row = dict(iteration=k + 1, filtered_energy=e_filtered, filtered_bond=grown, filtered_discarded=discarded,
                   energy=energy, change=change, seconds=time.perf_counter() - start)
        line = (f"filter iteration {k + 1}: e^(-tau H) T at bond {grown} (max relative discarded {discarded:.1e}) <H> = "
                f"{e_filtered:.10f}")
        if f_filtered is not None:
            row["filtered_reference_fidelity"] = f_filtered
            line += f", |<ref|e^(-tau H) T>| = {f_filtered:.8f}"
        line += f"; back at bond {bond}: <H> = {energy:.10f}, 1 - |<T_prev|T>| = {change:.3e}"
        if loaded is not None:
            row["loaded_fidelity"] = fidelity(loaded, ket)
            line += f", |<loaded|T>| = {row['loaded_fidelity']:.8f}"
        if reference is not None:
            row["reference_fidelity"] = fidelity(reference, ket)
            line += f", |<ref|T>| = {row['reference_fidelity']:.8f}"
        if cut is not None:
            row["bulk_fs"] = cut(ket)
            line += f", bulk mean F_S = {row['bulk_fs']:.6f}"
        say(line + f" ({row['seconds']:.0f} s)")
        rows.append(row)
        if change < tol:
            converged = True
            break
    say(f"filtered fixed point {'CONVERGED' if converged else 'NOT CONVERGED'} after {len(rows)} iterations "
        f"(last change {change:.2e}, tol {tol:g})")
    return ket, dict(su2_filter_tau=tau, su2_filter_dt=dt, su2_filter_steps=n_steps, su2_filter_bond=filter_bond,
                     su2_filter_method=method, su2_filter_iterations=rows, su2_filter_converged=converged)


def extract_lowest_root(driver, ket, nroots, mpo, identity, s2_mpo, roots, say=print):
    """--nroots: the lowest root of a state-averaged MPS, in the basis all roots share. block2's split_mps of root 0
    once gave a wrong state (smoke 7496419: <H> +2.27 and <S^2> 4.3 against the root's -3.878), so every root is
    extracted from the MPS as the DMRG left it and from its one-site form, each candidate's <H> (of mpo: the sweep
    h1's) and <S^2> measured, and the candidate closest to the lowest state-averaged energy kept. Raises SystemExit if
    none is within 1e-5 (relative) of it. Returns (the root's MPS, the candidates' rows)."""
    target = min(roots)
    rows, best, best_error = [], None, float("inf")
    for form in ("as-left", "one-site"):
        letter = "A" if form == "as-left" else "O"
        multi = driver.copy_mps(ket, tag=f"SAMULTI{letter}")
        if form == "one-site":
            multi, _ = driver.adjust_mps(multi, dot=1)
        for k in range(nroots):
            try:
                state = driver.split_mps(multi, k, f"SAROOT{letter}{k}")
            except Exception as error:  # noqa: BLE001 (a failed extraction is one candidate less, reported)
                rows.append(dict(form=form, root=k, error=str(error)))
                say(f"split_mps root {k} ({form}): FAILED {error}")
                continue
            energy = expectation_energy(driver, mpo, identity, state).real
            s2 = spin_square(driver, s2_mpo, identity, state)
            rows.append(dict(form=form, root=k, energy=energy, spin_square=s2))
            say(f"split_mps root {k} ({form}): <H> = {energy:.10f}, <S^2> = {s2:.4e}")
            if abs(energy - target) < best_error:
                best, best_error = state, abs(energy - target)
    say(f"extracted lowest root: |<H> - lowest state-averaged energy {target:.10f}| = {best_error:.2e}")
    if best is None or best_error > 1e-5 * max(1.0, abs(target)):
        raise SystemExit("no split_mps extraction gave the lowest root: no trial saved")
    return best, rows


def check_run_energy(energy, gs):
    """The loaded state's <H> against the run's (its npz): the run's energy is the last sweep's (two-site, before its
    truncation), and <H> of the truncated state lies above it by about 15 x its discarded weight (bond 256: 2.1e-4,
    512: 2.2e-5 on YC3x40 U8), while another gauge, U or state is off by O(1)."""
    difference = energy.real - float(gs["energy"][-1])
    discarded = float(np.ravel(gs["discarded"])[-1]) if "discarded" in gs else 0.0
    tolerance = max(1e-4, 100 * discarded)
    print(f"<H> against the run's energy: {difference:+.2e} (its last discarded weight {discarded:.1e}, "
          f"tolerance {tolerance:.1e})", flush=True)
    if abs(difference) > tolerance:
        raise SystemExit("the loaded state's <H> is not the run's energy: another h1 (gauge), U or state")


def spin_square(driver, mpo, identity, state) -> float:
    """<S^2> of a state (block2's get_spin_square_mpo, normalised by <state|state>)."""
    return complex(driver.expectation(state, mpo, state) / driver.expectation(state, identity, state)).real


def su2_state(args, scratch, threads, h, u, n, nelec, gs, h_sweep=None):
    """SU(2) SOURCE (--su2-mps). The state cylinder_pumping.py --su2 saved is loaded in an SU2|CPX driver and its <H>
    checked against the run's; with --su2-bond D it is compressed to D multiplets (block2's compress_mps, one SVD
    sweep) and the SU(2) DMRG at D is converged: --su2-noisy-sweeps half-sweeps with noise --su2-noise, then noiseless
    ones until the energy changes by less than --su2-tol between two half-sweeps (at most --su2-max-sweeps; the log
    says CONVERGED or NOT CONVERGED, and so does the saved state's npz, which --su2-mps refuses unless converged).
    That is cheap in SU(2): D multiplets hold about 3 D SZ states. Then block2's mps_change_to_sz writes it to the
    scratch as an SZ
    MPS (tag ZKET), exactly: the SZ driver of main() loads it and checks that <H> is unchanged. The trial is then a
    spin singlet, <S^2> = 0, with the walkers' (N_up, N_dn) labels: the projection a 90 deg spin rotation of an SZ
    trial (run_mps_cpmc.py --trial-rotation) only does for odd spins, and at the cost of an unrotated trial (the
    rotation merges the S_z sectors of every bond: 4-5x the contraction work at YC5 chi_T 512). Returns a dict of the
    SU(2) side for the trial's meta: its <H> as loaded and after the sweeps, multiplets, half-sweeps."""
    if nelec[0] != nelec[1]:
        raise SystemExit(f"--su2-mps: a singlet needs N_up = N_dn, not {nelec}")
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=threads,
                        stack_mem=int(os.environ.get("STACK_GB", 24)) << 30)
    driver.initialize_system(n_sites=n, n_elec=sum(nelec), spin=0)  # as cylinder_pumping.py --su2
    mpo = su2_hamiltonian_mpo(driver, h, u)  # <H>, the checks
    # the sweeps (--dimer-field: the field's h; --su2-cut-spin: - MU sum_c S_L(c)^2, or with --su2-cut-spin-window W
    # - MU sum_c -S_L^W(c) . S_R^W(c); the energies and checks stay those of h)
    cut_spin = float(args.su2_cut_spin or 0.0)
    window = int(args.su2_cut_spin_window or 0)
    extra = None
    if cut_spin:
        def extra(b):
            su2_cut_spin_terms(b, args.Lx, args.Ly, -cut_spin, window=window)
    sweep_mpo = mpo if (h_sweep is None and extra is None) else su2_hamiltonian_mpo(
        driver, h if h_sweep is None else h_sweep, u, extra=extra)
    identity = driver.get_identity_mpo()
    ket = load_saved_mps(driver, scratch, args.su2_mps)
    energy = expectation_energy(driver, mpo, identity, ket)
    print(f"SU(2) state: <H> = {energy.real:.10f} (Im {energy.imag:.1e}), multiplets max "
          f"{ket.info.get_max_bond_dimension()}", flush=True)
    check_run_energy(energy, gs)
    if su2_measurements(args):
        if args.su2_densities is not None:
            su2_site_densities(driver, ket, h, u, energy, args.su2_densities, gs, args.su2_mps)
        if args.su2_one_body is not None:
            su2_one_body(driver, ket, h, u, args.Lx, args.Ly, energy.real, args.su2_one_body, args.su2_mps)
        if args.su2_es is not None:
            cuts = args.cuts or ent.default_cuts(args.Lx, args.Ly)
            su2_ring_spectra(driver, ket, args.Ly, cuts, energy.real, args.su2_es, u, n, su2=True,
                             what=f"SU(2) {Path(args.su2_mps).name}")
        if args.su2_overlap:
            su2_overlaps(driver, scratch, mpo, identity, ket, energy.real, args.su2_overlap, args.su2_overlap_out,
                         args.su2_mps)
        return None
    info = dict(su2_energy_loaded=energy.real, su2_bond=args.su2_bond, su2_half_sweeps=0)
    discarded = float(np.ravel(gs["discarded"])[-1]) if "discarded" in gs else 0.0
    if args.su2_bond:
        start = time.perf_counter()
        noisy, quiet = args.su2_noisy_sweeps, args.su2_max_sweeps
        original = driver.copy_mps(ket, tag="SU2ORIG") if not (noisy or quiet) else None
        # the loaded state, kept for the swept state's fidelity (and as the --su2-fidelity-reward target)
        phi = driver.copy_mps(ket, tag="SU2PHI") if (noisy or quiet) else None
        driver.compress_mps(ket, max_bond_dim=args.su2_bond)
        compressed = expectation_energy(driver, mpo, identity, ket)
        print(f"SU(2) state compressed to {args.su2_bond} multiplets: <H> = {compressed.real:.10f} "
              f"({compressed.real - energy.real:+.2e}; {time.perf_counter() - start:.0f} s)", flush=True)
        if original is not None:
            # --su2-noisy-sweeps 0 --su2-max-sweeps 0: the compression alone, the trial with the largest overlap with
            # the loaded state at this bond rather than the lowest energy (the trial-shape study: fidelity vs energy)
            norms = abs(driver.expectation(original, identity, original) * driver.expectation(ket, identity, ket))
            fidelity = abs(driver.expectation(original, identity, ket)) / np.sqrt(norms)
            print(f"SU(2) compression only (no sweeps): |<loaded|trial>| / norms = {fidelity:.10f}", flush=True)
            info.update(su2_compression_only=True, su2_fidelity=float(fidelity))
            energy = compressed
            noisy = quiet = None
        D = args.su2_bond
        cut = cut_w = None
        if cut_spin or args.su2_filter_tau:  # the spin fluctuation through the bulk ring cuts, before and after
            cut = cut_fs_meter(driver, identity, args.Lx, args.Ly)
            # --su2-cut-spin-window: also its part within W rings of the cut (the rewarded one)
            cut_w = cut_fs_meter(driver, identity, args.Lx, args.Ly, window) if window else None
            info["su2_bulk_fs_compressed"] = cut(ket)
            within = ""
            if cut_w is not None:
                info["su2_bulk_fs_window_compressed"] = cut_w(ket)
                within = f", within {window} rings of the cut {info['su2_bulk_fs_window_compressed']:.6f}"
            print(f"SU(2) state compressed to {D} multiplets: bulk mean F_S = {info['su2_bulk_fs_compressed']:.6f}"
                  f"{within} (ring cuts {bulk_ring_cuts(args.Lx)[0]} .. {bulk_ring_cuts(args.Lx)[-1]})", flush=True)
            if cut_spin and window:
                s_max = window * args.Ly / 2.0
                print(f"--su2-cut-spin {cut_spin:g} --su2-cut-spin-window {window}: the sweeps minimise <H> - "
                      f"{cut_spin:g} sum_c -S_L^{window}(c) . S_R^{window}(c) over the {args.Lx - 1} ring cuts (the spin "
                      f"of the {window} rings on each side of the cut; at most {s_max * (s_max + 1):g} per cut)",
                      flush=True)
            elif cut_spin:
                print(f"--su2-cut-spin {cut_spin:g}: the sweeps minimise <H> - {cut_spin:g} sum_c S_L(c)^2 over the "
                      f"{args.Lx - 1} ring cuts. WARNING: unbounded in the length (polarised domains, edge spins: "
                      f"MU 0.1 and 0.3 ran away at YC5x40); --su2-cut-spin-window W is the bounded form", flush=True)
            if cut_spin and args.reference_su2 is not None:
                # validation only: how much of the reference's F_S lies within the window (the window's choice)
                start_ref = time.perf_counter()
                reference = load_saved_mps(driver, scratch, args.reference_su2, tag="SU2CREF")
                info["su2_reference_bulk_fs"] = cut(reference)
                within = ""
                if cut_w is not None:
                    info["su2_reference_bulk_fs_window"] = cut_w(reference)
                    within = (f", within {window} rings of the cut {info['su2_reference_bulk_fs_window']:.6f} "
                              f"({info['su2_reference_bulk_fs_window'] / info['su2_reference_bulk_fs']:.1%})")
                print(f"reference {args.reference_su2}: bulk mean F_S = {info['su2_reference_bulk_fs']:.6f}{within} "
                      f"({time.perf_counter() - start_ref:.0f} s)", flush=True)
        if args.su2_filter_tau:
            reference = None
            if args.reference_su2 is not None:  # validation only: the fidelity of every iterate with the reference
                reference = load_saved_mps(driver, scratch, args.reference_su2, tag="SU2FREF")
            ket, filter_info = filtered_fixed_point(
                driver, mpo, identity, ket, tau=float(args.su2_filter_tau), dt=float(args.su2_filter_dt), bond=D,
                filter_bond=int(args.su2_filter_bond or 2 * D), iters=int(args.su2_filter_iters),
                tol=float(args.su2_filter_tol), method=args.su2_filter_method, loaded=original, reference=reference,
                cut=cut, say=lambda line: print(line, flush=True))
            info.update(filter_info)
            energy = expectation_energy(driver, mpo, identity, ket)
            norms = abs(driver.expectation(original, identity, original) * driver.expectation(ket, identity, ket))
            info["su2_fidelity"] = float(abs(driver.expectation(original, identity, ket)) / np.sqrt(norms))
            info["su2_bulk_fs"] = filter_info["su2_filter_iterations"][-1]["bulk_fs"]
            print(f"SU(2) filtered trial: <H> = {energy.real:.10f} ({energy.real - compressed.real:+.2e} against the "
                  f"compression), |<loaded|trial>| / norms = {info['su2_fidelity']:.10f}, bulk mean F_S = "
                  f"{info['su2_bulk_fs']:.6f}", flush=True)
    if args.su2_bond and noisy is not None:
        start = time.perf_counter()
        reward = float(args.su2_fidelity_reward or 0.0)
        # --su2-fidelity-reward: <H> - reward |<loaded|psi>|^2, block2's projection term with a negative weight. The
        # target is a copy of its own: block2 moves the projection MPS's canonical centre with the sweeps, and the
        # fidelity below is measured against phi, which the sweeps never touch
        target = driver.copy_mps(phi, tag="SU2TGT") if reward else None
        project = dict(proj_mpss=[target], proj_weights=[-reward]) if reward else {}
        if reward:
            print(f"--su2-fidelity-reward {reward:g}: the sweeps minimise <H> - {reward:g} |<loaded|psi>|^2",
                  flush=True)
        if noisy:  # all of them (tol 0)
            driver.dmrg(sweep_mpo, ket, n_sweeps=noisy, bond_dims=[D] * noisy, noises=[args.su2_noise] * noisy,
                        thrds=[1e-10] * noisy, tol=0.0, iprint=2, **project)
        # a call of its own: block2 compares a half-sweep with the one before it in the same call, so the stop needs
        # two noiseless half-sweeps within tol (in one call the first noiseless one could stop against the last noisy
        # one: job 7488384 stopped after one)
        # --su2-final-noise: the last half-sweeps keep a noise on (test 2): the trial is the last noisy sweep's state
        final_noise = float(args.su2_final_noise)
        driver.dmrg(sweep_mpo, ket, n_sweeps=quiet, bond_dims=[D] * quiet, noises=[final_noise] * quiet,
                    thrds=[1e-10] * quiet, tol=args.su2_tol, iprint=2, **project)
        seconds = time.perf_counter() - start
        _, dws, sweeps = driver.get_dmrg_results()  # the noiseless call's
        done = len(sweeps)
        last = [complex(np.ravel(e)[0]).real for e in sweeps[-2:]]
        change = abs(last[-1] - last[0]) if len(last) == 2 else float("inf")
        converged = done >= 2 and change < args.su2_tol
        discarded = float(np.ravel(dws)[-1])
        swept = expectation_energy(driver, mpo, identity, ket)
        info.update(su2_half_sweeps=noisy + done, su2_converged=bool(converged), su2_last_change=change,
                    su2_final_noise=final_noise)
        last_kind = "without noise" if not final_noise else f"with noise {final_noise:g} (--su2-final-noise)"
        print(f"SU(2) DMRG at {D} multiplets: {noisy} half-sweeps with noise {args.su2_noise:g}, then {done} "
              f"{last_kind}, in {seconds:.0f} s ({seconds / max(noisy + done, 1):.0f} s each); last |DE| between the "
              f"last two half-sweeps {change:.1e}: {'CONVERGED' if converged else 'NOT CONVERGED'} (tol {args.su2_tol:g}); "
              f"discarded weight {discarded:.1e}; <H> = {swept.real:.10f} ({swept.real - compressed.real:+.2e} "
              f"against the compressed state)", flush=True)
        norms = abs(driver.expectation(phi, identity, phi) * driver.expectation(ket, identity, ket))
        fidelity = abs(driver.expectation(phi, identity, ket)) / np.sqrt(norms)
        print(f"SU(2) swept state against the loaded one: |<loaded|trial>| / norms = {fidelity:.10f} "
              f"(fidelity reward {reward:g})", flush=True)
        info.update(su2_fidelity=float(fidelity), su2_fidelity_reward=reward)
        if target is not None:  # did the sweeps change the reward's target (block2 moving or truncating it)?
            t_norm = abs(driver.expectation(target, identity, target))
            kept = abs(driver.expectation(phi, identity, target)) / np.sqrt(
                abs(driver.expectation(phi, identity, phi)) * t_norm)
            to_target = abs(driver.expectation(target, identity, ket)) / np.sqrt(
                t_norm * abs(driver.expectation(ket, identity, ket)))
            print(f"SU(2) reward target after the sweeps: |<loaded|target>| / norms = {kept:.10f} (1: unchanged), "
                  f"multiplets max {target.info.get_max_bond_dimension()}; |<target|trial>| / norms = "
                  f"{to_target:.10f}", flush=True)
            info.update(su2_reward_target_kept=float(kept))
        energy = expectation_energy(driver, mpo, identity, ket)
        if cut is not None:
            info.update(su2_cut_spin=cut_spin, su2_cut_spin_window=window, su2_bulk_fs=cut(ket))
            within = ""
            if cut_w is not None:
                info["su2_bulk_fs_window"] = cut_w(ket)
                within = (f", within {window} rings of the cut {info['su2_bulk_fs_window']:.6f} (the compression's "
                          f"{info['su2_bulk_fs_window_compressed']:.6f})")
            print(f"SU(2) swept state: bulk mean F_S = {info['su2_bulk_fs']:.6f} (the compression's "
                  f"{info['su2_bulk_fs_compressed']:.6f}){within}; --su2-cut-spin {cut_spin:g}"
                  f"{f' --su2-cut-spin-window {window}' if window else ''}", flush=True)
    if args.su2_save_mps is not None:
        save_state(driver, scratch, ket, args.su2_save_mps)
        # its run npz, as cylinder_pumping.py writes one (the keys main() reads): --su2-mps loads the saved state as it
        # is, its <H> checked against this one; spin-traced densities, n_up = n_dn = n / 2 for the singlet
        density = np.real(np.asarray(driver.get_npdm(ket, pdm_type=1, mask=[0, 0]))).reshape(-1)
        npz = args.su2_save_mps.with_name(args.su2_save_mps.name.removesuffix("_mps") + ".npz")
        # main() loads only a "converged" state; one swept here is that only if the SU(2) DMRG converged
        state = "converged" if info.get("su2_converged", not args.su2_bond) else "not converged"
        np.savez(npz, Lx=gs["Lx"], Ly=gs["Ly"], U=gs["U"], energy=np.array([energy.real]),
                 discarded=np.array([discarded]), done=np.array([state]), n_up=density / 2, n_dn=density / 2,
                 source=str(args.su2_mps), multiplets=int(ket.info.get_max_bond_dimension()))
        print(f"its run npz: {npz} (N = {density.sum():.8f})", flush=True)
    s2 = spin_square(driver, driver.get_spin_square_mpo(iprint=0), identity, ket)
    info.update(su2_energy=energy.real, su2_spin_square=s2)
    start = time.perf_counter()
    driver.mps_change_to_sz(ket, "ZKET")  # written to the scratch; main()'s SZ driver loads it
    print(f"SU(2) state ({ket.info.get_max_bond_dimension()} multiplets, <S^2> = {s2:.2e}, <H> = "
          f"{energy.real:.10f}) converted to SZ in {time.perf_counter() - start:.0f} s", flush=True)
    return info


def su2_site_densities(driver, ket, h, u, energy, path, gs, source):
    """--su2-densities: the spin-traced density n_i (n_up = n_dn = n / 2 in the singlet) and the double occupancy
    D_i = <n_i,up n_i,dn> of the loaded SU(2) state, normalised by <ket|ket>. D_i comes from block2's spin-traced SU(2)
    2-pdm with all four indices equal (get_npdm, ((C+(C+D)0)1+D)0, mask 0000): documented as
    sum_{s,s'} <c+_is c+_is' c_is' c_is> = 2 D_i. That normalisation is checked against the energy: the hopping part
    K = <sum_ij sqrt2 h_ij (C+D)0> (su2_hamiltonian_mpo's terms, U = 0) plus sum_i u_i D_i must be <H> to 1e-7
    relative, else it stops and prints the factor the energy asks for. Written with the keys of cylinder_pumping.py's
    run npz (Lx, Ly, U, energy, done, n_up, n_dn) plus double, kinetic, source, multiplets: state_densities.py reads
    it as a ground-state npz, now with the double occupancy."""
    start = time.perf_counter()
    norm = complex(driver.expectation(ket, driver.get_identity_mpo(), ket)).real
    b = driver.expr_builder()
    i, j = np.nonzero(h)
    b.add_term("(C+D)0", np.column_stack([i, j]).ravel(), np.sqrt(2) * h[i, j])
    kinetic = complex(driver.expectation(ket, driver.get_mpo(b.finalize(), iprint=0), ket)) / norm
    density = np.real(np.asarray(driver.get_npdm(ket, pdm_type=1, mask=[0, 0], iprint=0))).reshape(-1) / norm
    diagonal = np.asarray(driver.get_npdm(ket, pdm_type=2, npdm_expr="((C+(C+D)0)1+D)0", mask=[0, 0, 0, 0],
                                          iprint=0)).reshape(-1) / norm
    double = 0.5 * np.real(diagonal)
    u_sites = np.broadcast_to(np.asarray(u, dtype=float), double.shape)
    interaction = float(np.sum(u_sites * double))
    mismatch = kinetic.real + interaction - energy.real
    factor = (energy.real - kinetic.real) / float(np.sum(u_sites * np.real(diagonal)))
    print(f"SU(2) densities ({time.perf_counter() - start:.0f} s): N = {density.sum():.8f}, <ket|ket> = {norm:.10f}; "
          f"K = {kinetic.real:.10f} (Im {kinetic.imag:.1e}), sum_i u_i D_i = {interaction:.10f}, K + sum u D - <H> = "
          f"{mismatch:+.2e} (the energy asks D = {factor:.8f} x the 2-pdm diagonal, 0.5 documented); mean D "
          f"{double.mean():.6f}, D in [{double.min():.6f}, {double.max():.6f}], max |Im diagonal| "
          f"{np.abs(np.imag(diagonal)).max():.1e}", flush=True)
    if abs(mismatch) > 1e-7 * abs(energy.real) + 1e-9:
        raise SystemExit("K + sum_i u_i D_i is not <H>: block2's SU(2) 2-pdm diagonal is not 2 D_i here (the factor "
                         "above); nothing written")
    np.savez(path, Lx=gs["Lx"], Ly=gs["Ly"], U=gs["U"], energy=np.array([energy.real]), done=np.array(["converged"]),
             n_up=density / 2, n_dn=density / 2, double=double, kinetic=np.array([kinetic.real]), source=str(source),
             multiplets=int(ket.info.get_max_bond_dimension()))
    print(f"densities and double occupancy written to {path}", flush=True)


def dense_checks(tensors):
    """From dense d=4 tensors, by NumPy: <n_i,up>, <n_i,dn> (2, L), <T|T>, and the nearest-neighbour
    <c+_i,up c_i+1,up> (L-1,) in trot's conventions (local operators as trot.trial.mps.one_rdm: c+_up P on site i,
    c_up on site i+1), to check the conversion and the convention of block2's npdm."""
    L = len(tensors)
    weights = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    create_up = np.zeros((4, 4))
    create_up[1, 0] = create_up[3, 2] = 1.0  # <q|c+_up|p> at [q, p]
    parity = np.diag([1.0, -1.0, -1.0, 1.0])
    site = lambda E, A, O: np.einsum("ab,apr,pq,bqs->rs", E, A.conj(), O, A, optimize=True)  # <A|O|A> with O[p, q] = <p|O|q>
    right = [np.ones((1, 1))]
    for A in reversed(tensors):
        right.append(np.einsum("apr,bps,rs->ab", A.conj(), A, right[-1], optimize=True))
    right = right[::-1]
    lefts = [np.ones((1, 1))]
    for A in tensors:
        lefts.append(site(lefts[-1], A, np.eye(4)))
    norm = float(np.real(right[0][0, 0]))
    densities = np.zeros((2, L))
    for i, A in enumerate(tensors):
        local = np.einsum("ab,apr,bps,rs->p", lefts[i], A.conj(), A, right[i + 1], optimize=True)
        densities[:, i] = np.real(weights @ local)
    hops = np.array([np.sum(site(site(lefts[i], tensors[i], create_up @ parity), tensors[i + 1], create_up.T)
                            * right[i + 2]) for i in range(L - 1)])
    return densities / norm, norm, hops / norm


def su2_one_body(driver, ket, h, u, Lx, Ly, energy, path, source):
    """--su2-one-body: G_s[i, j] = <c+_is c_js> of the loaded singlet, dm / 2 for both spins with dm block2's
    spin-summed SU(2) 1-pdm (get_npdm, pdm_type 1: dm[i, j] = sum_s <c+_is c_js>, normalised by <ket|ket>). The
    orientation is checked, not assumed: sum_ij h[i, j] G[i, j] over both spins must be the hopping energy <K> of the
    MPO sum_ij sqrt2 h[i, j] (C+D)0 to 1e-7 relative (the transpose fails it for a complex h), else it stops. Prints
    and saves the bond dimerization (hofstadter_observables: mean |O_x| over the middle half, the signed mean and the
    profile) and the spread around the rings. The npz: one_body (2, L, L), h1, u, Lx, Ly, energy, kinetic,
    dimerization, dimerization_profile, source."""
    from trot.gmps.hofstadter.hofstadter_observables import (bond_dimerization, bond_energies,
                                                             mean_bond_dimerization, x_bonds)

    start = time.perf_counter()
    norm = complex(driver.expectation(ket, driver.get_identity_mpo(), ket)).real
    b = driver.expr_builder()
    i, j = np.nonzero(h)
    b.add_term("(C+D)0", np.column_stack([i, j]).ravel(), np.sqrt(2) * h[i, j])
    kinetic = complex(driver.expectation(ket, driver.get_mpo(b.finalize(), iprint=0), ket)).real / norm
    dm = np.asarray(driver.get_npdm(ket, pdm_type=1, iprint=0)).reshape(len(h), len(h)) / norm
    candidates = {"dm": dm, "dm.T": dm.T}
    errors = {k: abs(float(np.real(np.sum(h * G))) - kinetic) for k, G in candidates.items()}
    best = min(errors, key=errors.get)
    print(f"SU(2) one-body ({time.perf_counter() - start:.0f} s): <K> = {kinetic:.10f}; sum h G - <K>: "
          + ", ".join(f"{k} {e:.1e}" for k, e in errors.items()) + f"; N = {np.real(np.trace(dm)):.8f}", flush=True)
    if errors[best] > 1e-7 * max(1.0, abs(kinetic)):
        raise SystemExit("neither orientation of block2's SU(2) 1-pdm gives <K>: nothing written")
    G = 0.5 * candidates[best]
    one_body = np.stack([G, G])
    a1, _, ring = x_bonds(Lx, Ly)
    profile = bond_dimerization(bond_energies(one_body, h, a1), Lx, Ly)
    middle = slice(Lx // 4, max(Lx // 4 + 1, Lx - 2 - Lx // 4))
    dimer = mean_bond_dimerization(one_body, h, Lx, Ly)
    e_ring = bond_energies(one_body, h, ring).reshape(Lx, Ly)
    print(f"bond dimerization {dimer:.6f} (mean |O_x| over the middle half), signed mean "
          f"{np.mean(profile[middle]):+.6f}; ring-bond energy spread around the rings (max) "
          f"{float(np.max(np.ptp(e_ring, axis=1))):.2e}", flush=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, one_body=one_body, h1=h, u=np.asarray(u, dtype=float), Lx=Lx, Ly=Ly, energy=energy,
             kinetic=kinetic, dimerization=dimer, dimerization_profile=profile, source=str(source),
             multiplets=int(ket.info.get_max_bond_dimension()))
    print(f"one-body written to {path}", flush=True)


def su2_ring_spectra(driver, ket, Ly, cut_sites, energy, path=None, u=None, n_sites=None, su2=True, what="state"):
    """The entanglement spectra of a block2 MPS at ring cuts, as cylinder_pumping.py's es stage computes them (one-site
    form, pyblock2 MPSTools, canonical centre on the last site of the left block, an SVD per left quantum number), for
    SZ or SU(2) states. In SU(2) the singular values are reduced: a singlet across the cut is
    sum_k sigma_k |[L_k R_k]_0> with |[L R]_0> = sum_m (-1)^(S-m) |L m>|R -m> / sqrt(2S + 1), so each sigma of a left
    spin-S multiplet gives 2S + 1 Schmidt values sigma^2 / (2S + 1), one in each S^z sector. Returns {ring: dict(p,
    N, twoS (2 S^z of the left block), mult (2S of the multiplet; -1 in SZ), weight (sum of the squares before
    normalisation, 1 for a normalised state), entropy)}; with path, writes the es_*.npz (eps = -ln p, N, dN, twoS,
    K = -1, entropy, mult_ and weight_<ring>)."""
    from pyblock2.algebra.io import MPSTools

    if any(c % Ly for c in cut_sites):
        raise SystemExit(f"--su2-es: the cuts must be whole rings (multiples of Ly = {Ly}), got {list(cut_sites)}")
    one, _ = driver.adjust_mps(driver.copy_mps(ket, tag="ESKET"), dot=1)
    pmps = MPSTools.from_block2(one)
    out = {}
    for c in sorted(set(int(c) for c in cut_sites)):
        centre = c - 1
        pmps.canonicalize(centre)
        groups = {}
        for block in pmps.tensors[centre].blocks:
            groups.setdefault(block.q_labels[-1], []).append(block.reduced.reshape(-1, block.reduced.shape[-1]))
        p, N, twos, mult = [], [], [], []
        for q, mats in groups.items():
            s = np.linalg.svd(np.concatenate(mats, axis=0), compute_uv=False)
            s = s[s > 1e-12]
            n, tw = int(q.n), int(q.twos)
            if su2:
                for twoz in range(-tw, tw + 1, 2):
                    p += list(s ** 2 / (tw + 1))
                    N += [n] * len(s)
                    twos += [twoz] * len(s)
                    mult += [tw] * len(s)
            else:
                p += list(s ** 2)
                N += [n] * len(s)
                twos += [tw] * len(s)
                mult += [-1] * len(s)
        p, N, twos, mult = (np.asarray(a) for a in (p, N, twos, mult))
        weight = float(p.sum())
        p = p / weight
        order = np.argsort(-p, kind="stable")
        p, N, twos, mult = p[order], N[order], twos[order], mult[order]
        entropy = float(-(p * np.log(p)).sum())
        out[c // Ly] = dict(p=p, N=N, twoS=twos, mult=mult, weight=weight, entropy=entropy)
        print(f"{what}: cut after {c // Ly} rings ({c} sites): S_vN = {entropy:.6f}, {len(p)} levels "
              f"({'multiplets expanded' if su2 else 'SZ'}), weight before normalisation {weight:.10f}; lowest: "
              + "; ".join(f"{-np.log(p[k]):.4f} {N[k] - c:+d} {twos[k]:+d}" for k in range(min(8, len(p)))),
              flush=True)
    if path is not None:
        rings = sorted(out)
        arrays = dict(U=float(np.mean(u)) if u is not None else np.nan, Lx=(n_sites or 0) // Ly, Ly=Ly,
                      symm=what, energy=energy, cuts=np.array(rings))
        for ring in rings:
            s = out[ring]
            arrays.update({f"eps_{ring}": -np.log(s["p"]), f"N_{ring}": s["N"], f"dN_{ring}": s["N"] - ring * Ly,
                           f"twoS_{ring}": s["twoS"], f"K_{ring}": np.full(len(s["p"]), -1),
                           f"entropy_{ring}": s["entropy"], f"mult_{ring}": s["mult"], f"weight_{ring}": s["weight"]})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        print(f"entanglement spectra written to {path}", flush=True)
    return out


def _is_saved_file(name):
    """A file of the block2 MPS tag SAVED (cylinder_pumping.py's save_mps format)."""
    return name.startswith(("F.MPS.SAVED.", "F.MPS.INFO.SAVED.")) or name == "SAVED-mps_info.bin"


def load_saved_mps(driver, scratch, mps_dir, tag="KET"):
    """A state cylinder_pumping.py saved (its save_mps: the files of tag SAVED), copied into the scratch and loaded as
    tag (a copy). The SAVED files of a state loaded before are removed first, so several states can be loaded one
    after the other (--su2-overlap), each under its own tag."""
    files = list(Path(mps_dir).iterdir())
    if not any(f.name == "SAVED-mps_info.bin" for f in files):
        raise SystemExit(f"{mps_dir} has no SAVED-mps_info.bin: not a cylinder_pumping.py MPS directory")
    for f in Path(scratch).iterdir():
        if _is_saved_file(f.name):
            f.unlink()
    for f in files:
        shutil.copy(f, Path(scratch) / f.name)
    return driver.copy_mps(driver.load_mps("SAVED"), tag=tag)


def su2_overlaps(driver, scratch, mpo, identity, ket, energy, mps_dirs, out=None, source=None):
    """--su2-overlap: the fidelity F = |<loaded|state>| / (||loaded|| ||state||) of the --su2-mps state with each other
    saved SU(2) state, both in this SU2|CPX driver (no conversion to SZ): e.g. the YC5 D200 trial's state
    (--su2-save-mps, compressed from the D1000 parent and swept at 200 multiplets) against that parent, the fidelity of
    the trial-shape study. F is the overlap's modulus, not its square (as the compression fidelities). Checks:
    - each state's <H> next to its run npz's energy (a --su2-save-mps state was saved with its own <H>: equal);
    - |<state|loaded>| against |<loaded|state>| (block2 aligns the canonical centres of bra and ket; must agree).
    Returns the rows (and writes them to out, json, if given)."""
    norm = abs(complex(driver.expectation(ket, identity, ket)))
    rows = []
    for k, mps_dir in enumerate(mps_dirs):
        start = time.perf_counter()
        if not Path(mps_dir).is_dir():  # a build that failed: the others are still measured
            print(f"{mps_dir}: MISSING, skipped", flush=True)
            rows.append(dict(state=str(mps_dir), missing=True))
            continue
        state = load_saved_mps(driver, scratch, mps_dir, tag=f"OTHER{k}")
        e_state = expectation_energy(driver, mpo, identity, state).real
        norm_state = abs(complex(driver.expectation(state, identity, state)))
        overlap = complex(driver.expectation(ket, identity, state))
        swapped = complex(driver.expectation(state, identity, ket))
        scale = np.sqrt(norm * norm_state)
        fidelity = abs(overlap) / scale
        mismatch = abs(abs(swapped) - abs(overlap)) / scale
        npz = Path(mps_dir).with_name(Path(mps_dir).name.removesuffix("_mps") + ".npz")
        run_energy = None
        if npz.exists():
            with np.load(npz, allow_pickle=False) as z:
                run_energy = float(np.ravel(z["energy"])[-1])
        multiplets = int(state.info.get_max_bond_dimension())
        against = (f"its run npz {run_energy:.10f}, {e_state - run_energy:+.1e}" if run_energy is not None
                   else "no run npz")
        print(f"{mps_dir}: {multiplets} multiplets, <H> = {e_state:.10f} ({against}; {e_state - energy:+.6f} "
              f"against the loaded state)", flush=True)
        print(f"  |<loaded|state>| / norms = {fidelity:.10f} (squared {fidelity ** 2:.10f}, 1 - F = "
              f"{1 - fidelity:.3e}); |<state|loaded>| differs by {mismatch:.1e}; {time.perf_counter() - start:.0f} s",
              flush=True)
        if mismatch > 1e-8:
            print("  WARNING: |<state|loaded>| != |<loaded|state>|: the overlap is not reliable", flush=True)
        rows.append(dict(state=str(mps_dir), multiplets=multiplets, energy=e_state, run_energy=run_energy,
                         fidelity=fidelity, fidelity_squared=fidelity ** 2, overlap=[overlap.real, overlap.imag],
                         swap_mismatch=mismatch, norm=norm_state))
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(dict(
            reference=None if source is None else str(source), reference_energy=energy, reference_norm=norm,
            reference_multiplets=int(ket.info.get_max_bond_dimension()), states=rows), indent=2))
        print(f"written to {out}", flush=True)
    return rows


def save_state(driver, scratch, ket, mps_dir):
    """The state as a block2 MPS directory like cylinder_pumping.py's save_mps (tag SAVED), written next to mps_dir
    first and renamed, so a killed job never leaves half a directory."""
    scratch, mps_dir = Path(scratch), Path(mps_dir)
    for f in scratch.iterdir():  # the loaded state's own SAVED files
        if _is_saved_file(f.name):
            f.unlink()
    driver.copy_mps(ket, tag="SAVED")
    new = mps_dir.with_name(mps_dir.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    for f in scratch.iterdir():
        if _is_saved_file(f.name):
            shutil.copy(f, new / f.name)
    shutil.rmtree(mps_dir, ignore_errors=True)
    new.rename(mps_dir)
    print(f"state saved to {mps_dir}", flush=True)


def expectation_energy(driver, mpo, identity, ket):
    return complex(driver.expectation(ket, mpo, ket) / driver.expectation(ket, identity, ket))


def reference_to_sz(path, scratch, threads, h, u, n):
    """--reference-su2: the saved SU(2) state in an SU2|CPX driver of its own, its <H> checked against its run npz (the
    same h1, gauge and U as this run, else it stops), converted exactly to SZ in the scratch (tag ZREF) for main()'s
    SZ driver. Returns its <H>."""
    path = Path(path)
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=threads,
                        stack_mem=int(os.environ.get("STACK_GB", 24)) << 30)
    driver.initialize_system(n_sites=n, n_elec=n, spin=0)
    mpo, identity = su2_hamiltonian_mpo(driver, h, u), driver.get_identity_mpo()
    ref = load_saved_mps(driver, scratch, path, tag="REFSU2")
    energy = expectation_energy(driver, mpo, identity, ref)
    npz = path.with_name(path.name.removesuffix("_mps") + ".npz")
    print(f"reference {path}: {ref.info.get_max_bond_dimension()} multiplets, <H> = {energy.real:.10f}", flush=True)
    check_run_energy(energy, dict(np.load(npz, allow_pickle=False)))
    start = time.perf_counter()
    driver.mps_change_to_sz(ref, "ZREF")
    print(f"reference converted to SZ in {time.perf_counter() - start:.0f} s", flush=True)
    return energy.real


class Reference:
    """The --reference-su2 state in the SZ driver: fidelity(state) = |<ref|state>| / (||ref|| ||state||)."""

    def __init__(self, driver, identity, energy):
        self.driver, self.identity, self.energy = driver, identity, energy
        self.mps = driver.load_mps("ZREF")
        self.norm = abs(complex(driver.expectation(self.mps, identity, self.mps)))
        print(f"reference in SZ: bond max {self.mps.info.get_max_bond_dimension()}, <ref|ref> = {self.norm:.10f}",
              flush=True)

    def fidelity(self, state):
        overlap = complex(self.driver.expectation(self.mps, self.identity, state))
        norm = abs(complex(self.driver.expectation(state, self.identity, state)))
        return abs(overlap) / np.sqrt(self.norm * norm)


def translation_report(sites, Lx, Ly, what):
    """--translation-overlaps of one state in block form: the overlaps, the K_y weights (printed); returns a dict."""
    start = time.perf_counter()
    c, norm = rt.translation_overlaps_blocks(sites, Lx, Ly)
    weights = rt.momentum_weights(c)
    print(f"{what}: {rt.translation_overlap_text(c, Ly)} ({time.perf_counter() - start:.0f} s, <psi|psi> {norm:.10f})",
          flush=True)
    print(f"{what}: {rt.momentum_weight_text(weights)}", flush=True)
    return dict(state=what, overlaps=[[float(x.real), float(x.imag)] for x in c],
                abs_overlaps=[float(abs(x)) for x in c], k_weights=[float(w) for w in weights], norm=norm)


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2))
    print(f"written to {path}", flush=True)


def measure_trials(args, driver, mpo, identity, s2_mpo, reference, h1, u, nelec, cuts):
    """--measure-trials: every trial file loaded into block2 (seed_mps: its h1, U and electrons must be the run's), its
    <H>, <S^2>, the fidelity with --reference-su2 and --translation-overlaps; --rewrite-dir writes it again there with
    block2's npdm and es_*.npz (write_trial). Rows to --measure-out."""
    rows = []
    if args.rewrite_dir is not None:
        Path(args.rewrite_dir).mkdir(parents=True, exist_ok=True)
    for path in args.measure_trials:
        if not Path(path).exists():  # a build that failed: the others are still measured
            print(f"{path}: MISSING, skipped", flush=True)
            rows.append(dict(trial=str(path), missing=True))
            continue
        start = time.perf_counter()
        meta = read_trial_file(path, tensors=False)["meta"]
        ket = seed_mps(driver, path, h1, u, nelec)
        energy = expectation_energy(driver, mpo, identity, ket)
        s2 = spin_square(driver, s2_mpo, identity, ket)
        row = dict(trial=str(path), energy=energy.real, file_energy=None, spin_square=s2,
                   bond=int(ket.info.get_max_bond_dimension()))
        with np.load(path, allow_pickle=False) as z:
            if "energy" in z.files:
                row["file_energy"] = float(z["energy"])
        line = f"{path}: bond {row['bond']}, <H> = {energy.real:.10f}"
        if row["file_energy"] is not None:
            line += f" (the file's {row['file_energy']:.10f}, {energy.real - row['file_energy']:+.1e})"
        line += f", <S^2> = {s2:.4e}"
        if reference is not None:
            row["reference_fidelity"] = reference.fidelity(ket)
            line += f"; |<ref|trial>| / norms = {row['reference_fidelity']:.10f}"
        print(line + f" ({time.perf_counter() - start:.0f} s)", flush=True)
        if args.translation_overlaps is not None:
            row["translation"] = translation_report(from_block2_sites(driver, ket, cpx=True, tag="TRANS"), args.Lx,
                                                    args.Ly, Path(path).name)
        if args.rewrite_dir is not None:
            new_meta = dict(meta, measured_from=str(path), reference_fidelity=row.get("reference_fidelity"),
                            translation_abs=(row.get("translation") or {}).get("abs_overlaps"))
            write_trial(driver, ket, energy, args.expectations, nelec, args.Lx, args.Ly, args.U, cuts,
                        Path(args.rewrite_dir) / Path(path).name, h1, u, new_meta)
        rows.append(row)
    if args.measure_out is not None:
        write_json(args.measure_out, dict(reference=None if args.reference_su2 is None else str(args.reference_su2),
                                          trials=rows))
    if args.translation_overlaps is not None:
        write_json(args.translation_overlaps, dict(source="--measure-trials", states=[
            dict(row["translation"], trial=row["trial"]) for row in rows if "translation" in row]))
    return rows


def spin_state_and_dressing(args, driver, mpo, identity, spin_mpo, double_mpo, ket, h1, u, reference, info, bond):
    """--spin-model: M, the DMRG state of the effective spin model: its <H_eff> (with the constant), double occupancy
    (0 up to the penalty), Hubbard <H> (~0: no hop stays inside the spin space) and --reference-su2 fidelity. With
    --sw-dress the state becomes e^S |M> (strong_coupling.sw_generator_terms; block2 td_dmrg computes exp(-t K)|M>,
    here K = i S and t = i in --sw-steps RK4 steps at bond --sw-bond): its norm against M's (the dressing is unitary:
    the loss is truncation), double occupancy and fidelity. info (the trial meta) gets the numbers. Returns the state
    the trials are made of."""
    norm = abs(complex(driver.expectation(ket, identity, ket)))
    e_spin = complex(driver.expectation(ket, spin_mpo, ket)).real / norm + info["spin_constant"]
    double = complex(driver.expectation(ket, double_mpo, ket)).real / norm
    e_hubbard = expectation_energy(driver, mpo, identity, ket).real
    info.update(spin_energy=e_spin, spin_double=double, spin_hubbard_energy=e_hubbard,
                spin_bond=int(ket.info.get_max_bond_dimension()))
    line = (f"spin-model state M (bond {info['spin_bond']}): <H_eff> = {e_spin:.10f}, sum_i <n_i,up n_i,dn> = "
            f"{double:.2e}, Hubbard <H> = {e_hubbard:.10f}")
    if reference is not None:
        info["spin_reference_fidelity"] = reference.fidelity(ket)
        line += f", |<ref|M>| / norms = {info['spin_reference_fidelity']:.10f}"
    print(line, flush=True)
    if double > 1e-4:  # a frozen charge defect: no dressing can fix it, and the trial would be orthogonal to the state
        raise SystemExit(f"M is not singly occupied (sum <n_up n_dn> = {double:.2e}): no trial written")
    if not args.sw_dress:
        return ket
    steps, sw_bond = args.sw_steps, args.sw_bond or 2 * int(bond)
    b = driver.expr_builder()
    sc.add_expressions(b, sc.sw_generator_terms(h1, u), scale=1j)  # K = i S: Hermitian
    generator = driver.get_mpo(b.finalize(), iprint=0)
    start = time.perf_counter()
    dressed = driver.td_dmrg(generator, ket, delta_t=1j / steps, target_t=1j, final_mps_tag="DRESSED", te_type="rk4",
                             n_steps=steps, bond_dims=[sw_bond] * steps, n_sub_sweeps=2, normalize_mps=False,
                             iprint=1)
    seconds = time.perf_counter() - start
    d_norm = abs(complex(driver.expectation(dressed, identity, dressed)))
    d_double = complex(driver.expectation(dressed, double_mpo, dressed)).real / d_norm
    info.update(sw_dress=True, sw_steps=steps, sw_bond=sw_bond, sw_norm_ratio=d_norm / norm, sw_double=d_double,
                sw_seconds=seconds, sw_discarded=[float(x) for x in np.ravel(driver._te.dws)])
    line = (f"--sw-dress: e^S |M> in {steps} RK4 steps at bond {sw_bond} ({seconds:.0f} s): bond max "
            f"{dressed.info.get_max_bond_dimension()}, <e^S M|e^S M> / <M|M> = {d_norm / norm:.8f} (1 for no "
            f"truncation), sum_i <n_i,up n_i,dn> = {d_double:.6f} (mean {d_double / len(h1[-1]):.6f} per site)")
    if reference is not None:
        info["sw_reference_fidelity"] = reference.fidelity(dressed)
        line += f", |<ref|e^S M>| / norms = {info['sw_reference_fidelity']:.10f}"
    print(line, flush=True)
    return dressed


def measure_expectations(driver, ket, which, nelec):
    """block2's npdm of the trial (<c+_i c_j>, and for "all" <n n> and <S^+ S^->), normalised by the exact particle
    number (block2 does not divide by <ket|ket>, which a compressed MPS does not have at 1)."""
    if which == "none":
        return {}
    gamma = np.array(driver.get_npdm(ket, npdm_expr=["cd", "CD"], mask=[0, 1], iprint=0))  # <c+_i c_j>
    scale = nelec[0] / np.trace(gamma[0]).real if nelec[0] else 1.0
    gamma = gamma * scale
    out = dict(one_body=gamma, spin_density=np.real(np.stack([np.diag(gamma[0]), np.diag(gamma[1])])))
    if which == "all":
        nn = scale * np.array(driver.get_npdm(ket, npdm_expr=["cdcd", "cdCD", "CDcd", "CDCD"], mask=[0, 0, 1, 1],
                                              iprint=0))
        out["szsz"] = np.real(0.25 * (nn[0] - nn[1] - nn[2] + nn[3]))
        out["spsm"] = scale * np.array(driver.get_npdm(ket, npdm_expr=["cDCd"], mask=[0, 0, 1, 1], iprint=0))[0]
    print(f"npdm: N_up {np.trace(gamma[0]).real:.8f}, N_dn {np.trace(gamma[1]).real:.8f} (normalised by "
          f"{scale:.10f})", flush=True)
    return out


def check_conversion(tensors, expectations, n):
    """The converted MPS against block2's npdm: densities, and <c+_i c_i+1> directly or conjugated (block2's
    convention; the expectations are conjugated to trot's if needed). Returns the densities."""
    densities, norm, hops = dense_checks(tensors)
    print(f"trot tensors: bonds max {max(A.shape[2] for A in tensors)}, <T|T> {norm:.12f}", flush=True)
    if expectations:
        error = np.abs(densities - expectations["spin_density"]).max()
        print(f"densities of the converted MPS vs block2's npdm: max difference {error:.1e}", flush=True)
        if error > 1e-8:
            raise SystemExit("the converted MPS does not have block2's densities: not saved")
        block2_hops = np.array([expectations["one_body"][0][i, i + 1] for i in range(n - 1)])
        direct, conjugate = np.abs(hops - block2_hops).max(), np.abs(hops - block2_hops.conj()).max()
        print(f"<c+_i c_i+1> of the converted MPS vs block2's npdm: {direct:.1e} (conjugated {conjugate:.1e})",
              flush=True)
        if direct > 1e-8 and conjugate <= 1e-8:
            expectations["one_body"] = expectations["one_body"].conj()
            if "spsm" in expectations:
                expectations["spsm"] = expectations["spsm"].conj()
        elif direct > 1e-8:
            raise SystemExit("block2's one-body density matrix does not match the converted MPS: not saved")
    return densities


def entanglement_report(tensors, labels, cuts, Ly, n_total, U, energy, what, es_path):
    """The trial's entropies at the cuts (printed) and its spectra as an es_*.npz (plot_entanglement_spectrum.py)."""
    grams, norm = ent.cut_grams(tensors, labels, cuts)
    spectra = {c: ent.cut_spectra(grams[c], norm) for c in cuts}
    for c in cuts:
        s_vn, s_2, _, _ = ent.entropies(spectra[c]["trial"][1])
        print(f"{what}: cut after {c} sites ({c / Ly:g} rings): S_vN = {s_vn:.6f}, S_2 = {s_2:.6f}, "
              f"{len(spectra[c]['trial'][1])} levels", flush=True)
    arrays = ent.es_arrays(spectra, "trial", Ly=Ly, n_total=n_total, n_sites=len(tensors), U=U, energy=energy,
                           symm=what)
    np.savez(es_path, **arrays)
    print(f"{what}: entanglement spectra saved to {es_path}", flush=True)


def seed_mps(driver, path, h1, u, nelec):
    """A trial file's MPS (trot's dense tensors, (N_up, N_dn) labels) as the block2 SZ|CPX start state (tag KET):
    block2_tools.site_blocks per site, prune_sectors, right_canonicalize, gaussian_seed.to_block2_mps_cpx (as
    cylinder_pumping.py seeds its U = 0 determinant). The file's h1, u and nelec must be the run's: another gauge, flux
    or U would make the seed a state of another Hamiltonian."""
    data = read_trial_file(path)
    n = len(data["tensors"])
    if tuple(data["nelec"]) != tuple(nelec):
        raise SystemExit(f"--seed-trial {path}: nelec {data['nelec']}, not the run's {tuple(nelec)}")
    if np.shape(data["h1"]) != np.shape(h1) or not np.allclose(data["h1"], h1, atol=1e-12):
        raise SystemExit(f"--seed-trial {path}: its h1 is not the run's (gauge, flux or size)")
    if not np.allclose(np.broadcast_to(data["u"], (n,)), np.broadcast_to(u, (n,))):
        raise SystemExit(f"--seed-trial {path}: its U is not the run's")
    charges = [np.asarray(q).reshape(-1, 2) for q in data["charges"]]
    sites = [site_blocks(A, charges[i], charges[i + 1]) for i, A in enumerate(data["tensors"])]
    prune_sectors(sites)
    right_canonicalize(sites)
    return to_block2_mps_cpx(sites, nelec[0], nelec[1], driver, tag="KET")


def singly_occupied_mps(driver, n, nelec):
    """A product state with one electron per site (block2 SZ|CPX, tag KET): up on the even sites, down on the odd ones
    (then up on the first odd sites if N_up > N_dn), the start of --spin-model. The spin model conserves every n_i and
    its noise (H|psi>) does too, so the DMRG stays singly occupied; from a random MPS it froze in a sector with charge
    defects (sw3 7577751: 2 doublons and 2 holons, <S^2> = 70, fidelity 0 with D1000)."""
    n_up, n_dn = nelec
    if n_up + n_dn != n:
        raise SystemExit(f"--spin-model: one electron per site, not N = {n_up + n_dn} on {n} sites")
    up = set(range(0, n, 2))
    extra = n_up - len(up)
    odd = list(range(1, n, 2))
    up = (set(sorted(up)[:n_up]) if extra < 0 else up | set(odd[:extra]))
    tensors, charges, q = [], [np.zeros((1, 2), dtype=int)], np.zeros(2, dtype=int)
    for i in range(n):
        A = np.zeros((1, 4, 1), dtype=complex)
        p = 1 if i in up else 2  # trot's local index n_up + 2 n_dn
        A[0, p, 0] = 1.0
        q = q + (np.array([1, 0]) if p == 1 else np.array([0, 1]))
        tensors.append(A)
        charges.append(q.reshape(1, 2).copy())
    sites = [site_blocks(A, charges[i], charges[i + 1]) for i, A in enumerate(tensors)]
    prune_sectors(sites)
    right_canonicalize(sites)
    return to_block2_mps_cpx(sites, n_up, n_dn, driver, tag="KET")


def trial_dimerization(expectations, h1, Lx, Ly):
    """The trial's column dimerization as hofstadter_observables summarises a CPMC run: the mean |O_x| over the middle
    half of bond_dimerization of the a1 bond energies from its one_body (trot's convention); None without one_body
    or for Lx < 3."""
    if not expectations or "one_body" not in expectations or Lx < 3:
        return None
    return mean_bond_dimerization(expectations["one_body"], h1, Lx, Ly)


def trial_path(out: Path, chi: int) -> Path:
    return out if chi == 0 else out.with_name(f"{out.stem}_chi{chi}{out.suffix or '.npz'}")


def write_trial(driver, state, energy, which, nelec, Lx, Ly, U, cuts, path, h1, u, meta, reference=None):
    """One trial file from a block2 state: its npdm (which), the conversion to trot's tensors and its checks, the
    entanglement report (es_<stem>.npz next to it) and save_trial_file. reference: densities (2, L) to compare with
    (the run's). Returns the converted densities (2, L)."""
    start = time.perf_counter()
    n = Lx * Ly
    expectations = measure_expectations(driver, state, which, nelec)
    tensors, labels = from_block2_mps(driver, state, cpx=True, tag="EXPORT")
    what = f"trial bond {max(A.shape[2] for A in tensors)}"
    densities = check_conversion(tensors, expectations, n)
    if reference is not None:
        print(f"{what}: densities against the run's: max difference {np.abs(densities - reference).max():.1e}",
              flush=True)
    entanglement_report(tensors, labels, cuts, Ly, sum(nelec), U, energy.real, what,
                        path.with_name(f"es_{path.stem}.npz"))
    rdm1 = None if not expectations else np.stack([expectations["one_body"][0].T, expectations["one_body"][1].T])
    saved = save_trial_file(path, tensors, labels, h1=h1, u=u, nelec=nelec, rdm1=rdm1, energy=energy.real,
                            meta=dict(meta, energy_imag=energy.imag, expectations=which), expectations=expectations)
    print(f"saved the trial to {saved} ({time.perf_counter() - start:.0f} s)", flush=True)
    return densities


def flux_phis(steps, start):
    """cylinder_pumping.py's flux path: from 0 to start x 2 pi (backwards for start < 0) in steps of 2 pi / steps,
    then the 2 pi cycle from there. Returns (phis, cycle0: the index of the cycle's first flux, the file tag)."""
    n_pre = int(round(abs(start) * steps))
    phis = 2 * np.pi * np.concatenate([np.sign(start) * np.arange(n_pre + 1) / steps,
                                       start + np.arange(1, steps + 1) / steps])
    return phis, n_pre, (f"_s{start:g}" if start else "")


def half_cylinder(densities, Lx, Ly):
    """(Q_L, S^z_L) of the left half (rings x < Lx / 2), as cylinder_pumping.py, and the edge regions' (charge excess,
    S^z) of its outer min(8, Lx / 4) rings, left then right."""
    n_up, n_dn = densities
    left = np.arange(Lx * Ly) < (Lx // 2) * Ly
    q_l, s_l = float(np.sum((n_up + n_dn)[left])), float(0.5 * np.sum((n_up - n_dn)[left]))
    edge = max(1, min(8, Lx // 4))
    q = (n_up + n_dn).reshape(Lx, Ly).sum(axis=1) - Ly
    s = 0.5 * (n_up - n_dn).reshape(Lx, Ly).sum(axis=1)
    return q_l, s_l, (float(q[:edge].sum()), float(s[:edge].sum()), float(q[-edge:].sum()), float(s[-edge:].sum()))


def flux_path(args, driver, scratch, ket, energy0, identity, gs, gauge, u, nelec, cuts):
    """FLUX PATH (--flux-path). The flux of --kind is threaded through the cylinder from the --from-mps ground state as
    in cylinder_pumping.py's flux stage (its path: --flux-steps, --flux-start; at each step --flux-sweeps noiseless
    half-sweeps at the state's bond, Davidson --flux-dav-tol, from the previous step's state; the same h1, Divic gauge
    with the threaded phi d_y / Ly on every bond, both spins for charge, -phi for the down spins for spin). Every step's
    state is the trial at that flux, as it is (no compression), like the zero-flux trials from cylinder_pumping.py's
    gs states: <out stem>_<kind><s tag>_k<KK>.npz (KK the step, the flux in the summary and the file's meta), for the
    cycle's fluxes (--flux-trials all: every step). Each step's state is also kept, <out stem>_<kind><s tag>_states/
    k<KK>_mps (block2, tag SAVED), and the summary <out stem>_<kind><s tag>_path.npz (phis, energies, densities,
    Q_L, S^z_L, |<previous|this>|, the trial files) is written after every step: a stopped job resumes after its last
    step. No --follow: a step where DMRG jumps to another branch (|<previous|this>| < 0.5, or Q_L / S^z_L moving by
    more than 0.3) is flagged, and the trial there is that branch's state."""
    Lx, Ly, n = args.Lx, args.Ly, args.Lx * args.Ly
    phis, cycle0, s_tag = flux_phis(args.flux_steps, args.flux_start)
    tag = f"{args.kind}{s_tag}" + (f"_n{args.flux_steps}x{args.flux_sweeps}"
                                   if (args.flux_steps, args.flux_sweeps) != (16, 4) else "")
    base = args.out.with_name(f"{args.out.stem}_{tag}")
    states = base.with_name(base.name + "_states")
    summary = base.with_name(base.name + "_path.npz")
    base.parent.mkdir(parents=True, exist_ok=True)
    # The state's bond: the gs run's last bond dimension. Not ket.info.bond_dim, which block2 leaves at its own
    # default (1024 for the bond-256 states: jobs 7460793-96 swept at 1024 and wrote 7.5 GB "chi256" trials).
    chi = args.flux_bond
    if chi is None and "bond_dims" in gs:
        chi = int(np.ravel(gs["bond_dims"])[-1])
    if chi is None:
        tensors, _ = from_block2_mps(driver, ket, cpx=True, tag="EXPORT")
        chi = max(A.shape[2] for A in tensors)
        del tensors
    ref = dict(np.load(args.reference_npz, allow_pickle=False)) if args.reference_npz else None
    print(f"flux path ({args.kind}): {len(phis)} fluxes, cycle from {phis[cycle0] / (2 * np.pi):+.4f} x 2pi, "
          f"{args.flux_sweeps} half-sweeps per step at bond {chi}, Davidson {args.flux_dav_tol:g}; trials "
          f"{base.name}_k<KK>.npz ({args.flux_trials}), states in {states}, summary {summary}", flush=True)

    def h1_at(phi):
        phi_dn = phi if args.kind == "charge" else -phi
        h1 = triangular_flux_cylinder(Lx, Ly, t=args.t, flux=args.flux, phi_up=phi, phi_dn=phi_dn, gauge=gauge)
        return h1, ((h1[0], h1[1]) if h1.ndim == 3 else (h1, h1))

    record = dict(np.load(summary, allow_pickle=False)) if summary.exists() else None
    if record is not None:
        if not np.allclose(record["phis"], phis):
            raise SystemExit(f"{summary} has another flux path")
        if int(record["bond"]) != chi:
            raise SystemExit(f"{summary} was swept at bond {int(record['bond'])}, not {chi}: remove it and its states")
        done = len(record["energies"])
        ket = load_saved_mps(driver, scratch, states / f"k{done - 1:02d}_mps")
        hist = {k: list(record[k]) for k in ("energies", "Q_L", "Sz_L", "overlap", "discarded")}
        hist["densities"] = list(record["densities"])
        trials = [str(x) for x in record["trials"]]
        print(f"continuing {summary} after step {done - 1} of {len(phis) - 1}", flush=True)
    else:
        done, trials = 0, []
        hist = {k: [] for k in ("energies", "Q_L", "Sz_L", "overlap", "discarded", "densities")}

    def save_summary():
        tmp = summary.with_name(summary.name + ".new.npz")
        np.savez(tmp, phis=phis, cycle0=cycle0, kind=args.kind, bond=chi, Lx=Lx, Ly=Ly, U=args.U,
                 flux_start=args.flux_start, flux_steps=args.flux_steps, flux_sweeps=args.flux_sweeps,
                 energies=np.array(hist["energies"]), Q_L=np.array(hist["Q_L"]), Sz_L=np.array(hist["Sz_L"]),
                 overlap=np.array(hist["overlap"]), discarded=np.array(hist["discarded"]),
                 densities=np.array(hist["densities"]), trials=np.array(trials, dtype=str))
        os.replace(tmp, summary)

    for k in range(done, len(phis)):
        phi = phis[k]
        start = time.perf_counter()
        h1, (h_up, h_dn) = h1_at(phi)
        mpo = hamiltonian_mpo(driver, h_up, h_dn, u)
        overlap, discarded = 1.0, 0.0
        if k == 0:
            energy = energy0
        else:
            previous = driver.copy_mps(ket, tag="PREV")
            m = args.flux_sweeps
            driver.dmrg(mpo, ket, n_sweeps=m, bond_dims=[chi] * m, noises=[0.0] * m, thrds=[args.flux_dav_tol] * m,
                        tol=0.0, iprint=2, dav_max_iter=args.flux_dav_max_iter)
            _, dws, _ = driver.get_dmrg_results()
            discarded = float(np.ravel(dws)[-1])
            energy = expectation_energy(driver, mpo, identity, ket)
            overlap = float(abs(driver.expectation(previous, identity, ket)))
        save_state(driver, scratch, ket, states / f"k{k:02d}_mps")
        path = base.with_name(f"{base.name}_k{k:02d}.npz")
        if k >= cycle0 or args.flux_trials == "all":
            meta = dict(model="triangular Hofstadter-Hubbard, YC cylinder", paper="arXiv:2510.19907", geometry="yc",
                        Lx=Lx, Ly=Ly, t=args.t, flux=args.flux, phi=float(phi), kind=args.kind, gauge=gauge,
                        U=args.U, n_up=nelec[0], n_down=nelec[1], code="block2 SZ|CPX",
                        source=f"{args.from_mps} + flux path {tag} step {k}", flux_step=k, flux_cycle0=cycle0,
                        flux_start=args.flux_start, flux_steps=args.flux_steps, flux_sweeps=args.flux_sweeps,
                        bond=chi, state_energy=energy.real)
            reference = np.stack([gs["n_up"], gs["n_dn"]]) if k == 0 else None
            densities = write_trial(driver, ket, energy, args.expectations, nelec, Lx, Ly, args.U, cuts, path, h1, u,
                                    meta, reference)
            trials.append(str(path))
        else:
            densities = measure_expectations(driver, ket, "one_body", nelec)["spin_density"]
            trials.append("")
        q_l, s_l, edges = half_cylinder(densities, Lx, Ly)
        flags = []
        if k > 0 and overlap < 0.5:
            flags.append("OVERLAP")
        if k > 0 and max(abs(q_l - hist["Q_L"][-1]), abs(s_l - hist["Sz_L"][-1])) > 0.3:
            flags.append("JUMP")
        for key, value in (("energies", energy.real), ("Q_L", q_l), ("Sz_L", s_l), ("overlap", overlap),
                           ("discarded", discarded), ("densities", densities)):
            hist[key].append(value)
        save_summary()
        line = (f"flux {phi / (2 * np.pi):+.4f} x 2pi (step {k}): <H> = {energy.real:.10f}, Q_L - Q_L(0) = "
                f"{q_l - hist['Q_L'][0]:+.4f}, S^z_L - S^z_L(0) = {s_l - hist['Sz_L'][0]:+.4f}, |<previous|this>| = "
                f"{overlap:.4f}, discarded {discarded:.1e}; edges (charge, S^z) left ({edges[0]:+.3f}, {edges[1]:+.3f})"
                f" right ({edges[2]:+.3f}, {edges[3]:+.3f}); {time.perf_counter() - start:.0f} s")
        if ref is not None:
            match = np.flatnonzero(np.abs(np.asarray(ref["phis"])[:len(ref["energies"])] - phi) < 1e-9)
            if match.size:
                j = int(match[0])
                line += (f"; reference: E {float(ref['energies'][j]):.8f} ({energy.real - float(ref['energies'][j]):+.1e}),"
                         f" Q_L {float(ref['Q_L'][j]) - float(ref['Q_L'][0]):+.4f}, "
                         f"S^z_L {float(ref['Sz_L'][j]) - float(ref['Sz_L'][0]):+.4f}")
        print(line + (f"; flags {'+'.join(flags)}" if flags else ""), flush=True)
    q, s = np.array(hist["Q_L"]), np.array(hist["Sz_L"])
    print(f"done: over the cycle from {phis[cycle0] / (2 * np.pi):+.4f} x 2pi, Delta Q_L = {q[-1] - q[cycle0]:+.4f}, "
          f"Delta S^z_L = {s[-1] - s[cycle0]:+.4f}; min |<previous|this>| = "
          f"{min(hist['overlap'][1:], default=1.0):.4f}; {sum(bool(t) for t in trials)} trials", flush=True)


def main(argv=None):
    args = parse_args(argv)
    Lx, Ly = args.Lx, args.Ly
    n = Lx * Ly
    source = args.from_mps if args.from_mps is not None else args.su2_mps  # a cylinder_pumping.py state, or None
    gauge = args.gauge or ("divic" if source is not None and args.geometry == "yc" else "midpoint")
    if args.geometry == "xc" and gauge != "midpoint":
        raise SystemExit("the XC cylinder has the midpoint (Landau) gauge only")
    gs = None
    if source is not None:
        npz = args.gs_npz or source.with_name(source.name.removesuffix("_mps") + ".npz")
        gs = dict(np.load(npz, allow_pickle=False))
        if int(gs["Lx"]) != Lx or int(gs["Ly"]) != Ly:
            raise SystemExit(f"{npz} is a YC{int(gs['Ly'])}x{int(gs['Lx'])} run, not YC{Ly}x{Lx}")
        if args.U is not None and float(gs["U"]) != args.U:
            raise SystemExit(f"{npz} has U = {float(gs['U'])}, not {args.U}")
        args.U = float(gs["U"])
        if "converged" not in [str(x) for x in gs["done"]]:
            if not args.allow_unconverged:
                raise SystemExit(f"{npz}: the ground state is not converged (--allow-unconverged loads it anyway)")
            print(f"WARNING: {npz} says {[str(x) for x in gs['done']]}: loaded anyway (--allow-unconverged, a short "
                  "parent)", flush=True)
        print(f"state from {source} (run {npz}: E = {float(gs['energy'][-1]):.10f})", flush=True)
    phi_dn = args.phi if args.kind == "charge" else -args.phi
    if args.geometry == "xc":
        h1 = triangular_flux_xc_cylinder(Lx, Ly, t=args.t, flux=args.flux, phi_up=args.phi, phi_dn=phi_dn)
        triangles = triangular_xc_triangles(Lx, Ly)
    else:
        h1 = triangular_flux_cylinder(Lx, Ly, t=args.t, flux=args.flux, phi_up=args.phi, phi_dn=phi_dn, gauge=gauge)
        triangles = triangular_cylinder_triangles(Lx, Ly)
    h_up, h_dn = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    fluxes = triangle_fluxes(h_up, triangles)
    assert np.allclose(np.exp(1j * fluxes), np.exp(1j * args.flux), atol=1e-12), "the flux per triangle is wrong"
    # --dimer-field / --ring-field: the h1 every DMRG sweep optimises in (the energies, checks and the trial file keep h1)
    fields = bool(args.dimer_field or args.ring_field or args.ring_modulation)
    h_sweep = ring_dimerized(h1, Lx, Ly, args.dimer_field) if args.dimer_field else h1
    h_sweep = ring_scaled(h_sweep, Lx, Ly, args.ring_field) if args.ring_field else h_sweep
    h_sweep = ring_modulated(h_sweep, Lx, Ly, args.ring_modulation) if args.ring_modulation else h_sweep
    if args.ring_modulation:
        print(f"--ring-modulation {args.ring_modulation:g}: the sweeps optimise in h1 with the ring hops (x, y) - "
              f"(x, y + 1) times 1 + {args.ring_modulation:g} cos(2 pi (y + 1/2) / Ly); <H> and the trial are the "
              f"true h1's", flush=True)
    hs_up, hs_dn = (h_sweep[0], h_sweep[1]) if h_sweep.ndim == 3 else (h_sweep, h_sweep)
    if args.dimer_field:
        print(f"--dimer-field {args.dimer_field:g}: the sweeps optimise in h1 with the hops between rings x and x + 1 "
              f"times 1 + {args.dimer_field:g} (-1)^x; <H> and the trial are the true h1's", flush=True)
    if args.ring_field:
        print(f"--ring-field {args.ring_field:g}: the sweeps optimise in h1 with the hops within each ring times "
              f"1 - {args.ring_field:g}; <H> and the trial are the true h1's", flush=True)
    u = args.U if args.u_ramp is None else cylinder_u_ramp(Lx, Ly, *args.u_ramp)
    n_up = (n + 1) // 2 if args.n_up is None else args.n_up
    n_dn = n // 2 if args.n_down is None else args.n_down
    cuts = tuple(sorted(set(args.cuts))) if args.cuts else ent.default_cuts(Lx, Ly)
    chis = sorted(set(args.compress)) if args.compress else [0]
    print(f"{args.geometry.upper()}{Ly} x {Lx} ({n} sites), flux {args.flux:g} per triangle ({gauge} gauge), "
          f"threaded phi {args.phi:g} "
          f"({args.kind}), U {args.U if args.u_ramp is None else f'{args.u_ramp[0]:g} -> {args.u_ramp[1]:g}'}, "
          f"(N_up, N_dn) = ({n_up}, {n_dn}); trials at bond {chis} (0: as it is), cuts {list(cuts)}", flush=True)

    scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch /= f"block2_hh_cyl_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    scratch.mkdir(parents=True, exist_ok=True)
    threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    su2 = None
    if args.su2_mps is not None:  # SU(2) first; its driver's memory frame is replaced by the SZ driver's below
        if not np.allclose(h_up, h_dn):
            raise SystemExit("--su2-mps needs the same hoppings for both spins")
        su2 = su2_state(args, scratch, threads, h_up, u, n, (n_up, n_dn), gs,
                        h_sweep=hs_up if fields else None)
        if su2_measurements(args):  # measured in su2_state: nothing else to do
            shutil.rmtree(scratch, ignore_errors=True)
            return
    ref_energy = None
    if args.reference_su2 is not None:  # its own SU(2) driver, converted to SZ on disk (ZREF) before the SZ driver
        if n_up != n_dn or not np.allclose(h_up, h_dn) or np.ndim(u) != 0:
            raise SystemExit("--reference-su2: a singlet sector, the same hoppings for both spins and a uniform U")
        ref_energy = reference_to_sz(args.reference_su2, scratch, threads, h_up, u, n)
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ | SymmetryTypes.CPX, n_threads=threads,
                        stack_mem=int(os.environ.get("STACK_GB", 24)) << 30)
    try:
        driver.initialize_system(n_sites=n, n_elec=n_up + n_dn, spin=n_up - n_dn)
        mpo = hamiltonian_mpo(driver, h_up, h_dn, u)
        reference = None
        if ref_energy is not None:
            reference = Reference(driver, driver.get_identity_mpo(), ref_energy)
        if args.measure_trials:
            measure_trials(args, driver, mpo, driver.get_identity_mpo(), driver.get_spin_square_mpo(iprint=0),
                           reference, h1, u, (n_up, n_dn), cuts)
            return
        spin_mpo, double_mpo, spin_info = None, None, None
        if args.spin_model:  # the sweeps optimise the effective spin model (+ the single-occupancy penalty), not H
            start = time.perf_counter()
            terms, clusters = sc.effective_spin_terms(h1, u, args.spin_model)
            summary = sc.term_summary(terms, h1)
            constant, expressions = sc.spin_expressions(terms)
            b = driver.expr_builder()
            sc.add_expressions(b, expressions)
            spin_mpo = driver.get_mpo(b.finalize(), iprint=0)
            b = driver.expr_builder()
            b.add_term("cdCD", np.repeat(np.arange(n), 4), 1.0)  # sum_i n_i,up n_i,dn
            double_mpo = driver.get_mpo(b.finalize(), iprint=0)
            b = driver.expr_builder()
            sc.add_expressions(b, expressions)
            b.add_term("cdCD", np.repeat(np.arange(n), 4), float(args.spin_penalty))
            spin_sweep_mpo = driver.get_mpo(b.finalize(), iprint=0)
            spin_info = dict(spin_model=args.spin_model, spin_penalty=args.spin_penalty, spin_constant=constant.real,
                             spin_clusters={str(k): v for k, v in clusters.items()}, spin_summary=summary)
            print(f"--spin-model {args.spin_model}: the effective spin Hamiltonian to order (t/U)^{args.spin_model - 1} "
                  f"from {sum(clusters.values())} connected clusters {clusters} in {time.perf_counter() - start:.0f} s: "
                  f"constant {constant.real:.8f}, J_nn {summary['J_nn']:.6f} (4 t^2 / U = {4 / float(u):.6f} for |t| "
                  f"= 1), largest further two-spin {summary['J_far_max']:.2e}, chirality |K| max "
                  f"{summary['chiral_max']:.6f}, four-spin max {summary['four_spin_max']:.2e}; terms by support size "
                  f"{summary['counts']}, {sum(len(c) for _, c in expressions.values())} block2 strings; the sweeps "
                  f"add {args.spin_penalty:g} sum_i n_i,up n_i,dn", flush=True)
        reward, staggered_mpo, s2_check_mpo = None, None, None
        if args.spin_reward:  # the sweeps' H gets the reward; the trial's diagnostics measure its correlation sum
            r_min, r_max = args.spin_reward_range[0], args.spin_reward_range[1] or None
            reward = lambda b: add_ring_spin_reward(b, args.spin_reward, Lx, Ly, r_min, r_max)  # noqa: E731
            b = driver.expr_builder()
            add_ring_spin_reward(b, -1.0, Lx, Ly, r_min, r_max)  # sum_x sum_r (-1)^r S_ring(x) . S_ring(x + r)
            staggered_mpo = driver.get_mpo(b.finalize(), iprint=0)
            b = driver.expr_builder()  # sum_ij S_i . S_j = S_total^2 from the same spin terms: checked against block2's
            ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            add_spin_dot(b, ii.ravel(), jj.ravel(), np.ones(n * n))
            s2_check_mpo = driver.get_mpo(b.finalize(), iprint=0)
            print(f"--spin-reward {args.spin_reward:g}: the sweeps optimise H - {args.spin_reward:g} sum_x sum_r (-1)^r "
                  f"S_ring(x) . S_ring(x + r), r = {r_min} .. {r_max or Lx - 1}; <H> and the trial are the true h1's",
                  flush=True)
        sweep_mpo = hamiltonian_mpo(driver, hs_up, hs_dn, u, extra=reward) if (fields or reward) else mpo
        if args.spin_model:
            sweep_mpo = spin_sweep_mpo
        identity = driver.get_identity_mpo()
        s2_mpo = driver.get_spin_square_mpo(iprint=0)
        bond_dims, noises, seconds = [], [], 0.0
        state_averaged = None  # --nroots > 1: the roots' energies
        if su2 is not None:
            ket = driver.copy_mps(driver.load_mps("ZKET"), tag="KET")
            print(f"SZ state from the SU(2) one: bond max {ket.info.get_max_bond_dimension()}", flush=True)
        elif args.from_mps is not None:
            ket = load_saved_mps(driver, scratch, args.from_mps)
        elif args.seed_trial is not None:
            ket = seed_mps(driver, args.seed_trial, h1, u, (n_up, n_dn))
            seed_energy = expectation_energy(driver, mpo, identity, ket)
            print(f"seed {args.seed_trial}: bond max {ket.info.get_max_bond_dimension()}, <H> = "
                  f"{seed_energy.real:.10f}", flush=True)
            M = args.bond_dims[-1]
            bond_dims = [M] * (args.sweeps + args.final_sweeps)
            noises = [args.seed_noise] * args.sweeps + [0.0] * args.final_sweeps
            start = time.perf_counter()
            e_last = driver.dmrg(sweep_mpo, ket, n_sweeps=len(bond_dims), bond_dims=bond_dims, noises=noises,
                                 thrds=[1e-8] * len(bond_dims), tol=0.0, iprint=2)
            seconds = time.perf_counter() - start
            print(f"block2 DMRG from the seed at bond {M}: {len(bond_dims)} half-sweeps ({args.sweeps} with noise "
                  f"{args.seed_noise:g}) in {seconds:.0f} s, last sweep {complex(np.ravel(e_last)[0]).real:.10f}",
                  flush=True)
        else:
            M = args.bond_dims
            bond_dims = [m for m in M for _ in range(args.sweeps)] + [M[-1]] * args.final_sweeps
            noises = [1e-4] * args.sweeps + [1e-5] * (args.sweeps * (len(M) - 1)) + [0.0] * args.final_sweeps
            thrds = [1e-8] * len(bond_dims)
            if args.spin_model:  # singly occupied from the start: the spin model cannot move charge
                ket = singly_occupied_mps(driver, n, (n_up, n_dn))
            else:
                ket = driver.get_random_mps(tag="KET", bond_dim=M[0], nroots=args.nroots)
            if args.root_weights is not None:  # the state average's weights (block2main's "weights")
                ket.weights = driver.bw.VectorFP([float(w) / sum(args.root_weights) for w in args.root_weights])
            start = time.perf_counter()
            for k in range(args.u_steps if args.u_steps > 1 else 0):  # U = 0, U/n, ..., U (n-1)/n first
                u_k = u * k / args.u_steps
                e_k = driver.dmrg(hamiltonian_mpo(driver, hs_up, hs_dn, u_k), ket, n_sweeps=args.sweeps,
                                  bond_dims=[M[0]] * args.sweeps, noises=[1e-4] * args.sweeps,
                                  thrds=[1e-8] * args.sweeps, iprint=2)
                print(f"U ramp {k}/{args.u_steps} (U = {np.max(u_k):g}): E = {complex(np.ravel(e_k)[0]).real:.10f}",
                      flush=True)
            e_last = driver.dmrg(sweep_mpo, ket, n_sweeps=len(bond_dims), bond_dims=bond_dims, noises=noises,
                                 thrds=thrds, iprint=2)
            seconds = time.perf_counter() - start
            print(f"block2 DMRG: {seconds:.0f} s, last sweep {complex(np.ravel(e_last)[0]).real:.10f}", flush=True)
            if args.nroots > 1:  # the trial: the lowest root, in the basis shared by all of them
                roots = [complex(e).real for e in np.ravel(e_last)]
                print(f"state-averaged DMRG over {args.nroots} roots: energies (of the sweep h1) "
                      + ", ".join(f"{e:.10f}" for e in roots), flush=True)
                # the extracted root must be the root: its <H> of the sweep h1 is the state average's lowest energy
                # (smoke 7496419: split_mps of root 0 gave <H> +2.27 and <S^2> 4.3 against the root's -3.878)
                ket, candidates = extract_lowest_root(driver, ket, args.nroots, sweep_mpo, identity, s2_mpo, roots,
                                                      say=lambda line: print(line, flush=True))
                state_averaged = dict(nroots=args.nroots, root_energies=roots, root_weights=args.root_weights,
                                      extraction=candidates)
        if spin_info is not None:  # M: the spin model's state; then e^S |M> (--sw-dress)
            ket = spin_state_and_dressing(args, driver, mpo, identity, spin_mpo, double_mpo, ket, h1, u, reference,
                                          spin_info, M[-1])
        energy = expectation_energy(driver, mpo, identity, ket)
        print(f"<H> = {energy.real:.10f} (Im {energy.imag:.1e})", flush=True)
        if su2 is not None:  # mps_change_to_sz is exact: the SZ <H> is the SU(2) state's
            difference = energy.real - su2["su2_energy"]
            print(f"<H> against the SU(2) state's: {difference:+.2e}", flush=True)
            if abs(difference) > 1e-6:
                raise SystemExit("the SU(2) -> SZ conversion changed <H>: not saved")
        elif gs is not None:
            check_run_energy(energy, gs)
        if args.flux_path:  # the zero-flux state is checked: thread the flux from it, a trial per flux
            flux_path(args, driver, scratch, ket, energy, identity, gs, gauge, u, (n_up, n_dn), cuts)
            return
        if args.extend_bond:
            half_sweeps = args.extend_sweeps
            bond_dims = [args.extend_bond] * half_sweeps
            noises = [args.extend_noise] * (half_sweeps // 2) + [0.0] * (half_sweeps - half_sweeps // 2)
            start = time.perf_counter()
            driver.dmrg(sweep_mpo, ket, n_sweeps=half_sweeps, bond_dims=bond_dims, noises=noises,
                        thrds=[1e-10] * half_sweeps, tol=1e-8, iprint=2)
            seconds = time.perf_counter() - start
            _, dws, sweeps = driver.get_dmrg_results()
            done = len(sweeps)
            bond_dims, noises = bond_dims[:done], noises[:done]
            previous, energy = energy, expectation_energy(driver, mpo, identity, ket)
            print(f"DMRG at bond {args.extend_bond} from the loaded state: {done} half-sweeps in {seconds:.0f} s "
                  f"({seconds / max(done, 1):.0f} s each), discarded weight {float(np.ravel(dws)[-1]):.1e}; <H> = "
                  f"{energy.real:.10f} ({energy.real - previous.real:+.2e} against the loaded state)", flush=True)
        if args.save_mps is not None:
            save_state(driver, scratch, ket, args.save_mps)
        state_checks = {}  # --reference-su2 and --translation-overlaps of the state (and below of every trial)
        if reference is not None:
            state_checks["reference_fidelity"] = reference.fidelity(ket)
            print(f"state (bond {ket.info.get_max_bond_dimension()}): |<ref|state>| / norms = "
                  f"{state_checks['reference_fidelity']:.10f} (reference {args.reference_su2}, <H> "
                  f"{reference.energy:.10f})", flush=True)
        translations = []
        if args.translation_overlaps is not None:
            translations.append(translation_report(from_block2_sites(driver, ket, cpx=True, tag="TRANS"), Lx, Ly,
                                                   f"state bond {ket.info.get_max_bond_dimension()}"))
            state_checks["translation_abs"] = translations[-1]["abs_overlaps"]
            write_json(args.translation_overlaps, dict(source=str(source) if source is not None else "DMRG",
                                                       energy=energy.real, states=translations))
        if args.no_trial:
            s2 = spin_square(driver, s2_mpo, identity, ket)
            print(f"--no-trial: SZ state bond max {ket.info.get_max_bond_dimension()}, <H> = {energy.real:.10f}, "
                  f"<S^2> = {s2:.4e}" + (f"; SU(2) multiplets {args.su2_bond or 'as loaded'}, <H> "
                                         f"{su2['su2_energy']:.10f}" if su2 is not None else ""), flush=True)
            return

        if args.reference_es:  # the state's own spectra: the reference of the trials' and the CPMC's
            tensors, labels = from_block2_mps(driver, ket, cpx=True, tag="EXPORTFULL")
            if gs is not None:
                densities, _, _ = dense_checks(tensors)
                print(f"uncompressed state: densities against the run's: max difference "
                      f"{np.abs(densities - np.stack([gs['n_up'], gs['n_dn']])).max():.1e}", flush=True)
            entanglement_report(tensors, labels, cuts, Ly, n_up + n_dn, args.U, energy.real,
                                f"state bond {max(A.shape[2] for A in tensors)}",
                                args.out.with_name(f"es_{args.out.stem}_full.npz"))
            del tensors

        for chi in chis:
            start = time.perf_counter()
            state = ket
            if chi:
                state = driver.copy_mps(ket, tag=f"C{chi}")
                driver.compress_mps(state, max_bond_dim=chi)
            e_state = expectation_energy(driver, mpo, identity, state) if chi else energy
            s2 = spin_square(driver, s2_mpo, identity, state)  # 0 for a singlet; S_z = 0 states mix in S > 0
            expectations = measure_expectations(driver, state, args.expectations, (n_up, n_dn))
            tensors, labels = from_block2_mps(driver, state, cpx=True, tag=f"EXPORT{chi}")
            what = f"trial bond {max(A.shape[2] for A in tensors)}"
            print(f"{what}: <H> = {e_state.real:.10f} ({e_state.real - energy.real:+.2e} against the state), "
                  f"<S^2> = {s2:.4e}", flush=True)
            staggered = None
            if staggered_mpo is not None:  # --spin-reward: the rewarded correlation sum, and the spin terms' check
                norm = driver.expectation(state, identity, state)
                staggered = complex(driver.expectation(state, staggered_mpo, state) / norm).real
                s2_terms = complex(driver.expectation(state, s2_check_mpo, state) / norm).real
                print(f"{what}: sum_x sum_r (-1)^r <S_ring(x) . S_ring(x + r)> = {staggered:.8f} (the rewarded sum); "
                      f"S^2 from the reward's spin terms {s2_terms:.6e} against block2's {s2:.6e} "
                      f"({s2_terms - s2:+.1e})", flush=True)
                if abs(s2_terms - s2) > 1e-6 * max(1.0, abs(s2)):  # wrong spin terms: the reward is not S . S
                    raise SystemExit("the spin terms of --spin-reward do not reproduce block2's S^2: not saved")
            if chi:  # the compression's fidelity with the uncompressed state (the trial-shape study: fidelity vs energy)
                norms = abs(driver.expectation(ket, identity, ket) * driver.expectation(state, identity, state))
                fidelity = abs(driver.expectation(ket, identity, state)) / np.sqrt(norms)
                print(f"{what}: |<state|trial>| / norms = {fidelity:.10f} (the compressed trial against the state)",
                      flush=True)
            densities = check_conversion(tensors, expectations, n)
            dimerization = trial_dimerization(expectations, h1, Lx, Ly) if args.geometry == "yc" else None
            if dimerization is not None:
                print(f"{what}: bond dimerization {dimerization:.6f} (mean |O_x| of the a1 bond energies over the "
                      f"middle half, as hofstadter_observables.py's bond_dimerization of a CPMC run)", flush=True)
            if gs is not None:
                print(f"{what}: densities against the run's: max difference "
                      f"{np.abs(densities - np.stack([gs['n_up'], gs['n_dn']])).max():.1e}", flush=True)
            checks = {}
            if reference is not None:
                checks["reference_fidelity"] = reference.fidelity(state)
                print(f"{what}: |<ref|trial>| / norms = {checks['reference_fidelity']:.10f} (reference "
                      f"{args.reference_su2})", flush=True)
            if args.translation_overlaps is not None:
                translations.append(translation_report(rt.dense_to_blocks(tensors, labels), Lx, Ly, what))
                checks["translation_abs"] = translations[-1]["abs_overlaps"]
                write_json(args.translation_overlaps, dict(source=str(source) if source is not None else "DMRG",
                                                           energy=energy.real, states=translations))
            path = trial_path(args.out, chi)
            entanglement_report(tensors, labels, cuts, Ly, n_up + n_dn, args.U, e_state.real, what,
                                path.with_name(f"es_{path.stem}.npz"))
            meta = dict(model=f"triangular Hofstadter-Hubbard, {args.geometry.upper()} cylinder",
                        paper="arXiv:2510.19907" if args.geometry == "yc" else "arXiv:2608.02753 (opened)",
                        geometry=args.geometry, u_steps=args.u_steps, Lx=Lx, Ly=Ly,
                        t=args.t, flux=args.flux, phi=args.phi, kind=args.kind, gauge=gauge,
                        U=args.U, u_ramp=args.u_ramp, n_up=n_up, n_down=n_dn, bond_dims=bond_dims, noises=noises,
                        dmrg_seconds=seconds, energy_imag=e_state.imag,
                        code="block2 SZ|CPX" if su2 is None else "block2 SU2|CPX -> SZ|CPX (mps_change_to_sz)",
                        source=str(source) if source is not None else "DMRG",
                        extended_to=args.extend_bond, state_energy=energy.real, compressed_to=chi or None,
                        expectations=args.expectations, spin_square=s2, dimer_field=args.dimer_field,
                        ring_field=args.ring_field, ring_modulation=args.ring_modulation,
                        state_averaged=state_averaged,
                        spin_reward=args.spin_reward, spin_reward_range=list(args.spin_reward_range),
                        staggered_ring_spin=staggered,
                        seed_trial=None if args.seed_trial is None else str(args.seed_trial),
                        trial_dimerization=dimerization, **(su2 or {}), **(spin_info or {}), **checks,
                        state_checks=state_checks or None,
                        reference_su2=None if args.reference_su2 is None else str(args.reference_su2))
            rdm1 = None if not expectations else np.stack([expectations["one_body"][0].T,
                                                           expectations["one_body"][1].T])
            saved = save_trial_file(path, tensors, labels, h1=h1, u=u, nelec=(n_up, n_dn), rdm1=rdm1,
                                    energy=e_state.real, meta=meta, expectations=expectations)
            print(f"saved the trial to {saved} ({time.perf_counter() - start:.0f} s)", flush=True)
            del tensors
    finally:
        driver.finalize()
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
