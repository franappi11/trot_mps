"""Determinant CPMC of the doped square Hubbard model with a one-determinant trial: the engine-independent reference
of the MPS-CPMC error budget (notes/error_budget_8x8.md, phase 1).

trot's plain CPMC (trot.prop.cpmc_slow) with exact determinant overlaps, the same discrete spin HS decomposition,
importance sampling, comb and local-energy estimator as MPS-CPMC (trot.prop.mps_cpmc), on unrestricted walkers.
It generalizes uhf_8x8_doped.py (job 7288791: free-electron trial, -45.006(10)) with command-line options:

- --trial free:   the closed-shell free-electron determinant (the lowest levels of h1; refused when the last occupied
                  level is degenerate with the first empty one);
- --trial uhf:    a UHF determinant (Ca, Cb) of an npz file (--orbitals; default the 8x8 UHF seed of the DMRG
                  trials, uhf_dmrg_8x8_U8/state_00/uhf.npz), or with --u-eff X the pyscf UHF solved at U = X from
                  a Neel guess (the Hamiltonian keeps --u; X small: weakly ordered trials, cf. SAFIRE's U_eff);
- --trial safire: SAFIRE's UHF trial solved at U = 4 (no net staggered moment, but local moments up to 0.39),
                  exported by safire_trial_to_npz.py.
--rotation 90 turns the determinant about y as MPS-CPMC turns its trials (the GHF [[Ca, Cb], [Ca, -Cb]] / sqrt 2,
the first run of uhf_6x6_doped.py); default 0 for free and safire.
The energy estimate starts at --initial-e-estimate, default E0_REFERENCE (the doped 8x8: -45.087): see there why
the trial's own energy (+1.42 for the free-electron one) cannot be the start.

--dt, --walkers, --steps (per block), --eql, --blocks, --seed, --weight-floor (default 1e-8, MPS-CPMC's; trot's
QmcParams default and job 7288791 used 1e-3) set the run. The mixed estimator of <S^z_i S^z_j> comes from the
density correlations of the GHF measurement ops, 1/4 (uu - ud - du + dd), per block (szsz_blocks.npz, the format of
ex_6x6_doped_diag.py's; --no-szsz skips it). Results in --out: result.npz (energy, energy_err, block_energies,
block_weights, n_eql, e_det, tau_int, szsz, szsz_blocks), szsz_blocks.npz, manifest.json, and walkers_<n>.npz every
--save-every blocks.

--symmetrize projects the trial onto a 1D irrep of the open square's C4v (--irrep, default the lowest projected
energy): sum_g chi(g) R_g |SD>, up to 8 determinants (MultiGhfTrial, float64), so the trial, and with it the walkers'
importance function, treats x and y alike. Its exact characters, weights and projected energies are printed; e_det is
the projected <T|H|T> (the single determinant's as e_det_single), trial_szsz.npz its own C, C_x (szszdiag's trial).

--bp-tau T1 T2 ... adds back-propagated spin correlations (trot.prop.cpmc_bp, the same walk and block energies):
mixed_ss3/ and bp/tau<T>/ in --out are run folders of 1/3 <S.S> for error_budget_8x8.py szszdiag (run_with_bp).

    sbatch --gpus-per-task=h100:1 --constraint=h100-sxm5 --cpus-per-task=3 --mem=64G --time=02:00:00 \\
        --export=ALL,TARGET=det_cpmc_8x8.py run_mps_gpu.sh --trial free --dt 0.005 --walkers 1000 \\
        --out /mnt/ceph/users/fnappi/trot_walkers/det_8x8_doped/free_dt0.005_w1000
"""

from trot.config import configure_once

configure_once()  # float64

import argparse
import dataclasses
import json
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np

STATE = Path("/mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8/state_00")
ORBITALS = {"uhf": STATE / "uhf.npz", "safire": STATE / "safire_uhf_ueff4.npz"}
U = 8.0
# The energy estimate must start within sqrt(2/dt) (20 at dt 0.005) of the answer: trot.prop.blocks replaces every
# local energy farther than that from the running estimate by the estimate itself, so a start far off never moves.
# 2026-11-23 (d8_free, d8_free_dt0.01, d8_free_w250: 7531770/73/74): the free-electron trial's own energy, +1.42, is
# 46 above E_0, and the runs stayed at +1.36 / +1.40 / +1.36. Default start: the DMRG extrapolation (00-energies.txt).
E0_REFERENCE = {(8, (28, 28), 8.0): -45.087}


def square_h1(side, t=1.0):
    """The open side x side square lattice, site y * side + x (ex_6x6_doped_diag.hubbard_h1's order)."""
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


def free_electron_orbitals(h1, nelec, gap=1e-8):
    """(Ca, Cb): the lowest n_up and n_dn levels of h1. A last occupied level degenerate with the first empty one (an
    open shell, no unique determinant) is refused."""
    levels, vectors = np.linalg.eigh(h1)
    for n in set(nelec):
        if n < len(levels) and levels[n] - levels[n - 1] < gap:
            raise SystemExit(f"{n} electrons fill a degenerate shell (levels {levels[n - 1]:.8f}, {levels[n]:.8f}): "
                             "the free-electron determinant is not unique")
    return vectors[:, :nelec[0]], vectors[:, :nelec[1]]


def load_orbitals(path, nelec):
    """(Ca, Cb) of an npz with keys Ca, Cb (occupied columns), real; checked against nelec."""
    with np.load(path) as z:
        Ca, Cb = np.asarray(z["Ca"]), np.asarray(z["Cb"])
    for C in (Ca, Cb):
        if np.iscomplexobj(C):
            if np.abs(C.imag).max() > 1e-10:
                raise SystemExit(f"{path}: complex orbitals")
    Ca, Cb = np.real(Ca), np.real(Cb)
    if (Ca.shape[1], Cb.shape[1]) != tuple(nelec):
        raise SystemExit(f"{path}: {Ca.shape[1]} + {Cb.shape[1]} electrons, not {nelec}")
    return Ca, Cb


def uhf_orbitals(h1, u_eff, nelec, moment=0.3, max_cycle=500, max_reruns=5):
    """(Ca, Cb, E_UHF, stable): pyscf UHF of the Hubbard model at U = u_eff from a Neel guess (densities n/2 +- moment
    on the two sublattices), rerun from the unstable direction until internally stable (uhf_dmrg_scan.run_uhf)."""
    from pyscf import ao2mo, gto, scf

    n = len(h1)
    side = int(round(np.sqrt(n)))
    eri = np.zeros((n,) * 4)
    eri[np.arange(n), np.arange(n), np.arange(n), np.arange(n)] = u_eff
    mol = gto.M(verbose=0)
    mol.incore_anyway = True
    mol.nelec = tuple(nelec)
    mf = scf.UHF(mol)
    mf.get_hcore = lambda *args: h1
    mf.get_ovlp = lambda *args: np.eye(n)
    mf._eri = ao2mo.restore(8, eri, n)
    mf.max_cycle = max_cycle
    stag = (-1.0) ** (np.arange(n) % side + np.arange(n) // side)
    fill = np.array(nelec, dtype=float) / n
    mf.kernel(np.stack([np.diag(np.clip(fill[0] + moment * stag, 0.0, 1.0)),
                        np.diag(np.clip(fill[1] - moment * stag, 0.0, 1.0))]))
    stable = False
    for _ in range(max_reruns):
        mo, _, stable, _ = mf.stability(return_status=True)
        if stable:
            break
        mf.kernel(mf.make_rdm1(mo, mf.mo_occ))
    Ca = mf.mo_coeff[0][:, mf.mo_occ[0] > 0]
    Cb = mf.mo_coeff[1][:, mf.mo_occ[1] > 0]
    return Ca, Cb, float(mf.e_tot), bool(stable)


def ghf_orbitals(Ca, Cb, rotation, orthonormalize=True):
    """The (2 N, n_up + n_dn) GHF orbitals of SD(Ca, Cb), turned by `rotation` (0 or 90 degrees) about y. The QR of
    orthonormalize may flip columns (R = diag(+-1) for orthonormal input), which flips the determinant's sign: harmless
    for one determinant, wrong for the terms of a sum, whose orbitals must already be orthonormal (False)."""
    n = Ca.shape[0]
    if orthonormalize:
        Ca, Cb = np.linalg.qr(Ca)[0], np.linalg.qr(Cb)[0]
    if rotation == 0:
        mo = np.zeros((2 * n, Ca.shape[1] + Cb.shape[1]))
        mo[:n, :Ca.shape[1]] = Ca
        mo[n:, Ca.shape[1]:] = Cb
        return mo
    if rotation == 90:
        return np.block([[Ca, Cb], [Ca, -Cb]]) / np.sqrt(2.0)
    raise SystemExit("--rotation must be 0 or 90")


def determinant_energy(h1, Ca, Cb, u):
    """<SD|H|SD> of an unrestricted determinant: the one-body part and the Hartree term U sum_i n_i,up n_i,dn."""
    Pa, Pb = (Q @ Q.T for Q in (np.linalg.qr(Ca)[0], np.linalg.qr(Cb)[0]))
    return float(np.trace(h1 @ (Pa + Pb)) + u * np.dot(np.diag(Pa), np.diag(Pb)))


def spin_square(Ca, Cb):
    """<S^2> of SD(Ca, Cb): S_z (S_z + 1) + N_dn - sum |<a_i|b_j>|^2 (orthonormalized orbitals)."""
    Qa, Qb = np.linalg.qr(Ca)[0], np.linalg.qr(Cb)[0]
    sz = 0.5 * (Qa.shape[1] - Qb.shape[1])
    return float(sz * (sz + 1.0) + Qb.shape[1] - np.sum((Qa.T @ Qb) ** 2))


def szsz_from_density_corr(dc):
    """<S^z_i S^z_j> from the density correlations (..., 3, N, N) = (uu, ud, dd): 1/4 (uu - ud - du + dd), du = ud^T."""
    dc = np.asarray(dc)
    uu, ud, dd = dc[..., 0, :, :], dc[..., 1, :, :], dc[..., 2, :, :]
    return 0.25 * (uu - ud - np.swapaxes(ud, -1, -2) + dd)


def image_orbitals(Ca, Cb, perm):
    """The orbitals of R_g |SD(Ca, Cb)> for perm (the content of site i moves to perm[i], trial_point_group): a
    determinant transforms with its orbitals, phi'_j = phi_{g^-1(j)}, no extra sign."""
    inverse = np.empty_like(perm)
    inverse[perm] = np.arange(len(perm))
    return Ca[inverse], Cb[inverse]


def uhf_pair(h1, u, A, B):
    """(<A|B>, <A|H|B>) of two unrestricted determinants A = (Ca, Cb), B (orthonormal columns): nonorthogonal Wick with
    M_s = C_B,s (C_A,s^T C_B,s)^-1 C_A,s^T, <c+_i c_j> = M_s[j, i]; (0, 0) when they are orthogonal."""
    S = [A[s].T @ B[s] for s in (0, 1)]
    overlap = float(np.linalg.det(S[0]) * np.linalg.det(S[1]))
    if abs(overlap) < 1e-14:
        return overlap, 0.0
    M = [B[s] @ np.linalg.solve(S[s], A[s].T) for s in (0, 1)]
    energy = float(sum(np.trace(h1 @ m) for m in M) + u * np.dot(np.diag(M[0]), np.diag(M[1])))
    return overlap, overlap * energy


def transition_green(A, B):
    """(<A|B>, [G_up, G_dn], smallest singular value of A_s^T B_s) of two unrestricted determinants A = (Ca, Cb), B
    (orthonormal columns, the same electron numbers): G_s[a, b] = <A|c+_a,s c_b,s|B> / <A|B> = M_s[b, a] (uhf_pair's
    M_s); G is None when <A|B> = 0 to machine precision."""
    S = [A[s].T @ B[s] for s in (0, 1)]
    overlap = float(np.linalg.det(S[0]) * np.linalg.det(S[1]))
    sigma = min(float(np.linalg.svd(s, compute_uv=False).min()) if s.size else 1.0 for s in S)
    if abs(overlap) < 1e-14:
        return overlap, None, sigma
    return overlap, [(B[s] @ np.linalg.solve(S[s], A[s].T)).T for s in (0, 1)], sigma


def collinear_correlations(G):
    """(<S^z_i S^z_j>, <S^x_i S^x_j>) of a (transition) density G = [G_up, G_dn] without up-down contractions (both
    sides S_z eigenstates), Wick as trot.prop.cpmc_bp.spin_corr_from_green with G_ud = 0; <S^x S^x> = (<S^+ S^-> +
    <S^- S^+>) / 4."""
    gu, gd = G
    nu, nd = np.diag(gu), np.diag(gd)
    eye = np.eye(len(nu))
    uu = np.outer(nu, nu) - gu * gu.T + np.diag(nu)
    dd = np.outer(nd, nd) - gd * gd.T + np.diag(nd)
    ud = np.outer(nu, nd)
    zz = 0.25 * (uu - ud - ud.T + dd)
    pm, mp = gu * (eye - gd.T), gd * (eye - gu.T)
    return zz, 0.25 * (pm + mp)


def multi_det_correlations(h1, u, dets, coeffs, log=print, details=False):
    """(C, C_x, energy) of sum_k coeffs_k |D_k>, D_k = (Ca, Cb) with orthonormal columns: sum_kl c_k c_l <D_k|O|D_l> /
    sum_kl c_k c_l <D_k|D_l>, nonorthogonal Wick per pair (transition_green). Pairs orthogonal to machine precision
    are left out (exact for one-body terms only when no single overlap singular value vanishes): the smallest
    singular value over the pairs is logged. details=True adds a 4th item dict(gamma (2, N, N), gamma_s[i, j] =
    <c+_is c_js>, norm = sum_kl c_k c_l <D_k|D_l>, smallest)."""
    num_c = num_x = 0.0
    num_e = norm = 0.0
    num_g = np.zeros((2,) + np.shape(h1))
    smallest = np.inf
    for k, A in enumerate(dets):
        for l, B in enumerate(dets):
            ov, G, sigma = transition_green(A, B)
            smallest = min(smallest, sigma)
            if G is None:
                continue
            zz, xx = collinear_correlations(G)
            w = coeffs[k] * coeffs[l] * ov
            num_c, num_x, norm = num_c + w * zz, num_x + w * xx, norm + w
            num_e += w * (float(np.sum(h1 * (G[0] + G[1]))) + u * float(np.dot(np.diag(G[0]), np.diag(G[1]))))
            if details:
                num_g += w * np.stack(G)
    log(f"trial correlations from {len(dets)} determinant(s): norm {norm:.6e}, smallest overlap singular value over "
        f"the pairs {smallest:.3e}")
    if details:
        return num_c / norm, num_x / norm, num_e / norm, dict(gamma=num_g / norm, norm=float(norm),
                                                              smallest=float(smallest))
    return num_c / norm, num_x / norm, num_e / norm


def symmetrized_trial(h1, u, Ca, Cb, side, irrep, rotation, log=print):
    """The determinant projected onto a 1D irrep of the open square's C4v (trial_point_group's operations and
    characters): sum_g chi(g) R_g |SD>, each image turned by `rotation` as the single trial (the spin flip is not
    projected: a rotated trial's walkers see it projected anyway, notes/error_budget_8x8.md). The diagonal mirrors and
    90-degree rotations make it isotropic (x <-> y). Images equal to an earlier one up to sign are merged, images that
    cancel dropped. Returns (ci, GHF mos (ndets, 2 L, N), irrep, table, dets): table the exact characters <D|R_g D>,
    every irrep's weight <D|P|D> and projected energy <P D|H|P D> / <P D|P D> (the irrep 'auto' = the lowest of these
    among the 1D irreps with weight); dets the kept images' (Ca, Cb) before the rotation (multi_det_correlations). The
    images keep the orthonormal orbitals of the permuted rows (no QR: its column signs would flip determinants)."""
    from trot.gmps.trial_point_group import OPERATIONS, chi, point_group, weights_and_energies

    perms = point_group(side)
    Qa, Qb = np.linalg.qr(Ca)[0], np.linalg.qr(Cb)[0]
    images = {g: image_orbitals(Qa, Qb, perms[g]) for g in OPERATIONS}
    pairs = {g: uhf_pair(h1, u, (Qa, Qb), images[g]) for g in OPERATIONS}
    c = {g: pairs[g][0] for g in OPERATIONS}
    h = {g: pairs[g][1] for g in OPERATIONS}  # <D|H R_g D> (H commutes with R_g)
    table = weights_and_energies(c, h)
    log("trial symmetry: <D|R_g D> " + ", ".join(f"{g} {c[g]:+.5f}" for g in OPERATIONS))
    for name, (w, e) in table.items():
        log(f"  {name:3s} weight {w:.6f}  projected energy {e:.6f}")
    candidates = [g for g in ("A1", "A2", "B1", "B2") if table[g][0] > 1e-6]
    if irrep == "auto":
        irrep = min(candidates, key=lambda n: table[n][1])
    elif irrep not in candidates:
        raise SystemExit(f"--irrep {irrep}: the trial has no weight there (candidates {candidates})")
    kept, coeffs = [], []
    for g in OPERATIONS:
        coef = chi(irrep, g) / len(OPERATIONS)
        A = images[g]
        for k, B in enumerate(kept):
            ov = uhf_pair(h1, u, B, A)[0]
            if abs(abs(ov) - 1.0) < 1e-9:  # the same determinant up to sign
                coeffs[k] += coef * np.sign(ov)
                break
        else:
            kept.append(A)
            coeffs.append(coef)
    keep = [k for k, a in enumerate(coeffs) if abs(a) > 1e-12]
    mos = np.stack([ghf_orbitals(*kept[k], rotation, orthonormalize=False) for k in keep])
    ci = np.array([coeffs[k] for k in keep])
    log(f"symmetrized trial: C4v irrep {irrep}, {len(keep)} distinct determinants (of {len(OPERATIONS)} images)")
    return ci, mos, irrep, table, [kept[k] for k in keep]


def trial_orbitals(args, h1, nelec):
    if args.trial == "free":
        return free_electron_orbitals(h1, nelec)
    if args.u_eff is not None:
        if args.trial != "uhf":
            raise SystemExit("--u-eff goes with --trial uhf")
        Ca, Cb, e_uhf, stable = uhf_orbitals(h1, args.u_eff, nelec)
        print(f"UHF at U_eff {args.u_eff:g} (Neel guess): E_UHF {e_uhf:.8f} (at U_eff), "
              f"{'stable' if stable else 'NOT stable after the reruns'}", flush=True)
        return Ca, Cb
    return load_orbitals(args.orbitals or ORBITALS[args.trial], nelec)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--side", type=int, default=8, help="open side x side square lattice (default 8)")
    parser.add_argument("--nelec", type=int, nargs=2, default=None, help="n_up n_dn (default 28 28 on the 8x8)")
    parser.add_argument("--u", type=float, default=U)
    parser.add_argument("--trial", choices=["free", "uhf", "safire"], default="free")
    parser.add_argument("--orbitals", type=Path, default=None, help="npz with Ca, Cb (trial uhf / safire)")
    parser.add_argument("--u-eff", type=float, default=None,
                        help="trial uhf: solve the UHF at this U (Neel guess, pyscf) instead of reading --orbitals; "
                             "the orbitals are saved to --out/orbitals.npz")
    parser.add_argument("--rotation", type=float, default=None, help="0 or 90 (default: 90 for uhf, else 0)")
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--walkers", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=50, help="steps per block (default 50)")
    parser.add_argument("--eql", type=int, default=100, help="equilibration blocks (default 100)")
    parser.add_argument("--blocks", type=int, default=400, help="sampling blocks (default 400)")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--weight-floor", type=float, default=1e-8)
    parser.add_argument("--initial-e-estimate", type=float, default=None,
                        help="start of the energy estimate (population control, and the centre of the window "
                             "+-sqrt(2/dt) outside which trot replaces local energies by the estimate); default the "
                             "reference E_0 of E0_REFERENCE for its system, else the start walkers' mean local energy")
    parser.add_argument("--n-chunks", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0, help="walkers every this many blocks (0: none)")
    parser.add_argument("--no-szsz", action="store_true")
    parser.add_argument("--symmetrize", action="store_true",
                        help="project the trial determinant onto a 1D irrep of the open square's C4v (8 images, "
                             "merged when equal): an isotropic multi-determinant trial (MultiGhfTrial, float64)")
    parser.add_argument("--irrep", default="auto", choices=["auto", "A1", "A2", "B1", "B2"],
                        help="--symmetrize: the irrep (default: the lowest projected energy among those with weight)")
    parser.add_argument("--bp-tau", type=float, nargs="*", default=None,
                        help="back-propagated spin correlations (trot.prop.cpmc_bp) at these imaginary-time lengths, "
                             "multiples of --steps x --dt (e.g. 1 2 3 at the defaults: 4, 8, 12 blocks); the walk is "
                             "the same as without (same seed, same block energies); see run_with_bp for the files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from trot.core.ops import o_density_corr
    from trot.core.system import System
    from trot.driver import run_qmc
    from trot.ham.hubbard import HamHubbard
    from trot.meas.ghf import make_ghf_meas_ops_hubbard
    from trot.prop import blocks
    from trot.prop.blocks import make_periodic_state_saver
    from trot.prop.cpmc_slow import make_prop_ops
    from trot.prop.types import QmcParams
    from trot.trial.ghf import GhfTrial, make_ghf_trial_ops

    h1 = square_h1(args.side)
    n = len(h1)
    nelec = tuple(args.nelec) if args.nelec else {8: (28, 28), 6: (16, 16), 4: (7, 7)}[args.side]
    rotation = args.rotation if args.rotation is not None else (90.0 if args.trial == "uhf" else 0.0)
    Ca, Cb = trial_orbitals(args, h1, nelec)
    e_det, s2 = determinant_energy(h1, Ca, Cb, args.u), spin_square(Ca, Cb)
    stag = (-1.0) ** (np.arange(n) % args.side + np.arange(n) // args.side)
    Qa, Qb = np.linalg.qr(Ca)[0], np.linalg.qr(Cb)[0]
    moments = 0.5 * (np.sum(Qa ** 2, axis=1) - np.sum(Qb ** 2, axis=1))
    m_stag = float(np.mean(stag * moments))
    print(f"trial {args.trial} (rotation {rotation:g}): E_det {e_det:.8f}, <S^2> {s2:.6f}, staggered m {m_stag:+.4f}, "
          f"max |<S^z_i>| {np.abs(moments).max():.4f}, mean |<S^z_i>| {np.abs(moments).mean():.4f}; "
          f"{args.side}x{args.side}, nelec {nelec}, U {args.u:g}", flush=True)
    e_start = args.initial_e_estimate
    if e_start is None:
        e_start = E0_REFERENCE.get((args.side, tuple(nelec), float(args.u)))
    window = float(np.sqrt(2.0 / args.dt))
    if e_start is None:
        print(f"energy estimate starts at the start walkers' mean local energy: it must be within {window:.1f} "
              f"(sqrt(2/dt)) of the answer, or the run stays there", flush=True)
    else:
        print(f"energy estimate starts at {e_start:.4f} (local energies beyond +-{window:.1f} of the running "
              f"estimate are replaced by it)", flush=True)

    out = args.out
    if (out / "result.npz").exists():
        raise SystemExit(f"{out} already holds a result")
    out.mkdir(parents=True, exist_ok=True)
    params = QmcParams(n_walkers=args.walkers, n_blocks=args.blocks, n_eql_blocks=args.eql, dt=args.dt,
                       n_prop_steps=args.steps, weight_floor=args.weight_floor, seed=args.seed, n_chunks=args.n_chunks)
    if args.u_eff is not None:
        np.savez(out / "orbitals.npz", Ca=Ca, Cb=Cb, nelec=np.asarray(nelec), u_eff=args.u_eff)
    manifest = dict(trial=args.trial, orbitals=str(args.orbitals or ORBITALS.get(args.trial, "")), rotation=rotation,
                    e_det=e_det, spin_square=s2, staggered_m=m_stag, max_moment=float(np.abs(moments).max()),
                    mean_moment=float(np.abs(moments).mean()), u_eff=args.u_eff, side=args.side,
                    nelec=list(nelec), u=args.u, initial_e_estimate=e_start,
                    params=dataclasses.asdict(params), job=os.environ.get("SLURM_JOB_ID"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    sys = System(n, nelec, "unrestricted")
    ham = HamHubbard(jnp.asarray(h1), args.u)
    if args.symmetrize:
        from trot.meas.multi_ghf import make_multi_ghf_meas_ops_hubbard
        from trot.trial.multi_ghf import MultiGhfTrial, make_multi_ghf_trial_ops

        log = lambda s: print(s, flush=True)  # noqa: E731
        ci, mos, irrep, table, dets = symmetrized_trial(h1, args.u, Ca, Cb, args.side, args.irrep, rotation, log=log)
        trial = MultiGhfTrial(ci_coeffs=jnp.asarray(ci), mo_coeffs=jnp.asarray(mos), green_real_dtype=jnp.float64,
                              green_complex_dtype=jnp.complex128)
        meas_ops, trial_ops = make_multi_ghf_meas_ops_hubbard(sys), make_multi_ghf_trial_ops(sys)
        # the projected trial's own correlations (its frame, before the rotation) for error_budget_8x8.py szszdiag
        C, C_x, e_sum = multi_det_correlations(h1, args.u, dets, ci, log=log)
        log(f"projected trial <T|H|T> {table[irrep][1]:.8f} (characters), {e_sum:.8f} (sum over the determinants); "
            f"single determinant {e_det:.8f}")
        np.savez(out / "trial_szsz.npz", C=C, C_x=C_x, energy=e_sum, ci=ci, irrep=irrep)
        manifest.update(symmetrize="C4v", irrep=irrep, ndets=len(ci), e_det_single=e_det, e_det=table[irrep][1],
                        e_det_sum=e_sum, irrep_table={k: list(v) for k, v in table.items()})
        e_det = table[irrep][1]  # the projected trial's <T|H|T>
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    else:
        trial = GhfTrial(jnp.asarray(ghf_orbitals(Ca, Cb, rotation)))
        meas_ops, trial_ops = make_ghf_meas_ops_hubbard(sys), make_ghf_trial_ops(sys)
    prop_ops = make_prop_ops(ham, "unrestricted")
    prop_ctx = prop_ops.build_prop_ctx(ham, None, params)
    meas_ctx = meas_ops.build_meas_ctx(ham, trial)
    if args.save_every > 0:
        block_fn, save = make_periodic_state_saver(out, every=args.save_every, base_block_fn=blocks.block)
    else:
        block_fn, save = blocks.block, None
    state = prop_ops.init_prop_state(
        sys=sys, ham_data=ham, trial_ops=trial_ops, trial_data=trial, meas_ops=meas_ops, params=params,
        meas_ctx=meas_ctx,
        initial_e_estimate=None if e_start is None else jnp.asarray(e_start))
    if args.bp_tau:
        run_with_bp(args, out, manifest, e_det, sys=sys, params=params, ham=ham, trial=trial, meas_ops=meas_ops,
                    meas_ctx=meas_ctx, prop_ctx=prop_ctx, state=state)
        return
    observables = () if args.no_szsz else (o_density_corr,)
    run = run_qmc(sys=sys, params=params, ham_data=ham, trial_data=trial, trial_ops=trial_ops, meas_ops=meas_ops,
                  prop_ops=prop_ops, prop_ctx=prop_ctx, meas_ctx=meas_ctx, block_fn=block_fn, state=state,
                  observable_names=observables)
    if save is not None:
        print("walkers saved to", save(), flush=True)

    result = dict(energy=float(run.mean_energy), energy_err=float(run.stderr_energy),
                  block_energies=np.asarray(run.block_energies), block_weights=np.asarray(run.block_weights),
                  n_eql=args.eql, e_det=e_det, tau_int=np.nan if run.tau_int is None else float(run.tau_int))
    if observables:
        szsz_blocks = szsz_from_density_corr(run.block_observables[o_density_corr])
        # the error of szsz comes from its blocks (error_budget_8x8.py), not from the components' errors
        result.update(szsz=szsz_from_density_corr(run.observable_means[o_density_corr]), szsz_blocks=szsz_blocks)
        np.savez(out / "szsz_blocks.npz", szsz_blocks=szsz_blocks, block_energies=np.asarray(run.block_energies),
                 block_weights=np.asarray(run.block_weights), n_eql=args.eql,
                 sampling=np.arange(len(szsz_blocks)) >= len(szsz_blocks) - args.blocks)
    np.savez(out / "result.npz", **result)
    print(f"E = {result['energy']:.8f} +- {result['energy_err']:.8f} (trial {args.trial}, E_det {e_det:.6f}); "
          f"results in {out}", flush=True)


def write_run_folder(folder, base_manifest, *, blocks, weights, sampling, estimator, observable, energy, energy_err,
                     copies=(), extra=None, zz=None):
    """A run folder error_budget_8x8.py szszdiag reads: szsz_blocks.npz (the blocks of `observable`, their weights and
    sampling mask), result.npz (the run's energy), manifest.json (the run's, with estimator / observable / extra), and
    copies of the run's trial files that exist (orbitals.npz of the --u-eff trials, trial_szsz.npz of --symmetrize)."""
    folder.mkdir(parents=True, exist_ok=True)
    arrays = dict(szsz_blocks=np.asarray(blocks), block_weights=np.asarray(weights), n_eql=0,
                  sampling=np.asarray(sampling, dtype=bool))
    if zz is not None:
        arrays["zz_blocks"] = np.asarray(zz)
    np.savez(folder / "szsz_blocks.npz", **arrays)
    np.savez(folder / "result.npz", energy=energy, energy_err=energy_err)
    manifest = dict(base_manifest, estimator=estimator, observable=observable, **(extra or {}))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    for path in copies:
        if Path(path).exists():
            with np.load(path) as z:
                np.savez(folder / Path(path).name, **{k: z[k] for k in z.files})


def bond_means(M, side):
    """(mean over the horizontal, mean over the vertical) nearest-neighbour entries M[i, j] (sites y side + x)."""
    idx = np.arange(side * side).reshape(side, side)
    return float(M[idx[:, :-1], idx[:, 1:]].mean()), float(M[idx[:-1, :], idx[1:, :]].mean())


def run_with_bp(args, out, manifest, e_det, *, sys, params, ham, trial, meas_ops, meas_ctx, prop_ctx, state):
    """--bp-tau: the walk of run_qmc with back-propagated spin correlations (trot.prop.cpmc_bp.run_cpmc_bp). Writes
    in --out, besides result.npz / szsz_blocks.npz (the mixed <S^z S^z> per block, as without BP):
      mixed_ss3/      the mixed 1/3 <S.S> per block (observable S.S/3, estimator mixed),
      bp/tau<T>/      the back-propagated 1/3 <S.S> per BP window of length T (estimator back-propagated), and its
                      <S^z S^z> (zz_blocks); the window weights are the walkers' total weight at its end,
    each a run folder for error_budget_8x8.py szszdiag (manifest, result.npz with the run's energy, the trial files).
    The energy is analysed as run_qmc does (outlier blocks rejected, then _analyze_energy_errors). Printed: the
    horizontal and vertical nearest-neighbour means of 1/3 <S.S>, mixed and back-propagated (isotropy)."""
    from trot.driver import _analyze_energy_errors
    from trot.prop.cpmc_bp import run_cpmc_bp
    from trot.stat_utils import reject_outliers

    block_tau = args.steps * args.dt
    lengths = {}
    for tau in args.bp_tau:
        j = int(round(tau / block_tau))
        if j < 1 or abs(j * block_tau - tau) > 1e-9 * max(1.0, tau):
            raise SystemExit(f"--bp-tau {tau:g} is not a multiple of --steps x --dt = {block_tau:g}")
        lengths[j] = tau
    print(f"back-propagation: tau {sorted(lengths.values())} = {sorted(lengths)} blocks of {args.steps} steps; one "
          f"window every {max(lengths)} sampling blocks", flush=True)
    res = run_cpmc_bp(sys=sys, params=params, ham_data=ham, trial_data=trial, meas_ops=meas_ops, meas_ctx=meas_ctx,
                      prop_ctx=prop_ctx, state=state, bp_blocks=tuple(lengths), log=lambda s: print(s, flush=True))
    energies, weights = res["block_energies"], res["block_weights"]
    sampling = np.arange(len(energies)) >= args.eql
    _, keep = reject_outliers(np.column_stack((energies[sampling], weights[sampling])), obs=0)
    print(f"Rejected {int(np.sum(~keep))} outlier blocks.", flush=True)
    analysis = _analyze_energy_errors(energies[sampling][keep], weights[sampling][keep],
                                      error_method=params.error_method)
    zz, xy = res["zz_mixed"], res["xy_mixed"]
    w_s = weights[sampling]
    result = dict(energy=float(analysis.mean), energy_err=float(analysis.stderr), block_energies=energies,
                  block_weights=weights, n_eql=args.eql, e_det=e_det, tau_int=np.nan,
                  szsz=np.tensordot(w_s, zz[sampling], axes=1) / w_s.sum(), szsz_blocks=zz,
                  bp_tau=np.array(sorted(lengths.values())))
    np.savez(out / "szsz_blocks.npz", szsz_blocks=zz, block_energies=energies, block_weights=weights, n_eql=args.eql,
             sampling=sampling)
    np.savez(out / "result.npz", **result)
    common = dict(energy=result["energy"], energy_err=result["energy_err"],
                  copies=(out / "orbitals.npz", out / "trial_szsz.npz"))
    ss3_mixed = (zz + xy) / 3.0
    write_run_folder(out / "mixed_ss3", manifest, blocks=ss3_mixed, weights=weights, sampling=sampling,
                     estimator="mixed", observable="S.S/3", **common)
    h, v = bond_means(np.tensordot(w_s, ss3_mixed[sampling], axes=1) / w_s.sum(), args.side)
    print(f"mixed: mean 1/3 <S.S> on nearest-neighbour bonds: horizontal {h:+.5f}, vertical {v:+.5f}", flush=True)
    for j, tau in sorted(lengths.items()):
        d = res["bp"][j]
        if len(d["weight"]) == 0:
            print(f"tau {tau:g}: no complete BP window", flush=True)
            continue
        write_run_folder(out / "bp" / f"tau{tau:g}", manifest, blocks=(d["zz"] + d["xy"]) / 3.0, zz=d["zz"],
                         weights=d["weight"], sampling=np.ones(len(d["weight"]), dtype=bool),
                         estimator="back-propagated", observable="S.S/3",
                         extra=dict(bp_tau=tau, bp_blocks=j, bp_windows=len(d["weight"])), **common)
        w = np.asarray(d["weight"])
        h, v = bond_means(np.tensordot(w, (d["zz"] + d["xy"]) / 3.0, axes=1) / w.sum(), args.side)
        print(f"tau {tau:g}: {len(w)} windows; BP mean 1/3 <S.S> on nearest-neighbour bonds: horizontal {h:+.5f}, "
              f"vertical {v:+.5f}", flush=True)
    print(f"E = {result['energy']:.8f} +- {result['energy_err']:.8f} (trial {args.trial}, E_det {e_det:.6f}); "
          f"BP in {out}/bp, mixed 1/3 <S.S> in {out}/mixed_ss3", flush=True)


if __name__ == "__main__":
    main()
