"""Gutzwiller-dressed singlet trials for the doped 8x8 (2026-12-07): P_g |T>, P_g = prod_i (1 - (1 - g) n_i,up n_i,dn),
scanned over g.

Why. The SU(2) singlet solved at U_eff = 4 (dmrg_trial_su2_block2.py --U 4 --trial-u 8) has a weak-coupling structure
(no charge stripe, double occupancy 0.092, a gap of 0.58 at N in its natural occupations) and gives the best MPS-CPMC
spin correlations (474 short-range pairs: 14.0 % against 24.6-32.5 % for the U = 8 SZ trials), but a poor energy at
U = 8 (E_T -33.80; SZ chi 2048 -43.54) and, after the measurement corrections, a bias of +0.82 (SZ chi 2048 +0.62).
P_g is a product of on-site factors: it keeps the bond dimension, the singlet (n_up n_dn commutes with every S_i), the
particle numbers and the parent's spatial pattern, and pulls the double occupancy towards U = 8's ~0.036. The scan says
per g how much of the parent's structure survives and what the factor buys at U = 8, so that CPMC runs only at the g
worth it.

Per g (one Slurm job per g; several g in one call run one after another in one block2 driver):
  1. the parent trial file's dense tensors as charge-sector blocks (block2_tools.site_blocks, read one site at a time),
     the doublon blocks (local state 3 = |up dn>) times g, as hofstadter/parton_trial.project does on dense tensors
     (g = 0 drops them);
  2. <T|P_g^2|T> / <T|T> (the weight the factor keeps), the overlap with the parent |<T|P_g T>| / norms, and with every
     --compare trial file (e.g. the U = 8 singlet), contracted sector by sector;
  3. right-canonical and normalised into block2 (block2_tools, as dmrg_continue.py --measure-only): <H> at the file's U
     (8) and at the parent's DMRG U (meta dmrg_u, 4); block2's npdm (hofstadter_cylinder_trial.measure_expectations
     "all": <c+_i c_j> per spin, <S^z_i S^z_j>, <S^+_i S^-_j>);
  4. from these: <S^2> = sum (C + 2 C_x) (0 for a singlet), the double occupancy d_i = n_i / 2 - 2 <(S^z_i)^2>, checked
     against the two energies (E_U - E_U' = sum_i (U - U') d_i; a failed check saves no trial), the local moment
     <S_i^2> = 3 <(S^z_i)^2>, the hole densities, the natural occupations per spin (error_budget_8x8.natural_stats),
     and the state's own <S^z S^z> against --reference (the DMRG D = 32k correlations, as error_budget_8x8.py shells):
     L1 errors per shell (|d| = 1, sqrt2, 2, sqrt5), over the 474 pairs of the four shells with the relative error of
     compare_8x8_safire_results.md's table (L1 / mean |C_ref| of the same pairs), over every pair, the signed shell
     means, and the staggered structure factor's difference dS (error_budget_8x8.correlation_metrics);
  5. --save-trial: the state as a trial file (block2_tools.from_block2_mps, checked against the npdm; rdm1, the energy
     at U, the npdm as expect_*, meta gutzwiller_g and spin_square), <parent stem>_g<g>.npz in --trial-dir (default
     the parent's folder), for ex_8x8_doped.py --trial-file (rotation 0 by default: spin_square ~ 0).

Writes <out-dir>/gutzwiller_g<g>.npz per g: the scalars, n_up, n_dn, double, local_moment, holes, C, C_x, one_body,
natural (2, L, descending), natural_stats / metrics / compare as JSON strings. --collect DIR (NumPy and matplotlib
only, no block2) reads them all: two tables sorted by g, DIR/summary.json and the figures <out>.pdf (energy, overlaps,
double occupancy, correlation errors, natural gap, hole spread against g), <out>_holes.pdf, <out>_double.pdf and
<out>_natural.pdf (error_budget_8x8's map and spectrum figures, one panel / line per g).

Cost: the U_eff 4 D800 trial's <H>, <S^2> and npdm in block2 (job 7632680, 32 Ice Lake threads, SZ bond 2266) took
< 9 min; with the parent's read and one --compare file ~15-20 min per g. --save-trial adds the dense conversion, its
check and the ~7 GB file (~40 min in that job). Host memory: one dense site tensor at a time while reading (the blocks
are ~1/50 of the dense tensors at 8x8), block2's stack (STACK_GB).

    cd /mnt/home/fnappi/trot_mps/trot/gmps
    OMP_NUM_THREADS=24 STACK_GB=64 python gutzwiller_scan.py --g 0.6 --out-dir plots/gutzwiller_ueff4_S2048 \\
        --compare "U8 singlet=/mnt/ceph/users/fnappi/trot_trials/su2_8x8_U8/rhf_S2048.npz"
    python gutzwiller_scan.py --collect plots/gutzwiller_ueff4_S2048

The scan needs block2 (~/.trot312_block2: B2_SCRATCH or TMPDIR for its scratch, OMP_NUM_THREADS, STACK_GB); --collect
runs in either environment.
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root

from trot.gmps import error_budget_8x8 as budget  # noqa: E402  (NumPy only)

HERE = Path(__file__).resolve().parent
PARENT = Path("/mnt/ceph/users/fnappi/trot_trials/su2_8x8_U8/ueff4_S2048.npz")  # the trial of 7534615 / 7577579
REFERENCE = HERE / "03-spin-correlation-D32k.txt"
DOUBLON = 3  # local index n_up + 2 n_dn of |up dn> (trial_files, block2_tools.PHYSICAL)


# ---------------------------------------------------------------- charge-sector blocks (block2_tools' form)

def trial_blocks(path):
    """A trial file's MPS as block2_tools.site_blocks' blocks {(left (N_up, N_dn), p): matrix}, read one site at a time
    (a bond-2048 8x8 trial is ~7 GB dense), the sectors that do not run from the vacuum to the target pruned; and the
    file's other arrays (trial_files.read_trial_file without the tensors)."""
    from trot.gmps.block2_tools import prune_sectors, site_blocks
    from trot.gmps.trial_files import read_trial_file

    info = read_trial_file(path, tensors=False)
    n = info["h1"].shape[-1]
    sites = []
    with np.load(path, allow_pickle=False) as z:
        for i in range(n):
            sites.append(site_blocks(np.asarray(z[f"A{i}"]), np.asarray(z[f"q{i}"]), np.asarray(z[f"q{i + 1}"])))
    prune_sectors(sites)
    return sites, info


def gutzwiller_blocks(sites, g):
    """P_g on blocks: every block of the doublon state times g (g = 0: those blocks dropped, then the sectors nothing
    reaches pruned). The other blocks are shared with `sites`: prune_sectors and right_canonicalize rebind the list's
    entries and never write into a block."""
    from trot.gmps.block2_tools import prune_sectors

    out = [{key: (B * g if key[1] == DOUBLON else B) for key, B in site.items() if g != 0 or key[1] != DOUBLON}
           for site in sites]
    prune_sectors(out)
    return out


def block_overlap(bra, ket):
    """<bra|ket> of two MPS in block form (any sector dimensions; the bra conjugated), contracted sector by sector."""
    from trot.gmps.block2_tools import shift

    env = {(0, 0): np.ones((1, 1))}
    for bra_site, ket_site in zip(bra, ket):
        new = {}
        for (s, p), B in ket_site.items():
            A = bra_site.get((s, p))
            if A is None or s not in env:
                continue
            term = A.conj().T @ (env[s] @ B)
            t = shift(s, p)
            new[t] = new[t] + term if t in new else term
        env = new
    return complex(sum(np.sum(block) for block in env.values()))


def normalised_right_canonical(sites):
    """A right-canonical copy (block2_tools.right_canonicalize: site 0 keeps the norm), site 0 divided by the norm."""
    from trot.gmps.block2_tools import right_canonicalize

    sites = list(sites)
    right_canonicalize(sites)
    norm = math.sqrt(sum(float(np.sum(np.abs(B) ** 2)) for B in sites[0].values()))
    sites[0] = {key: B / norm for key, B in sites[0].items()}
    return sites


# ---------------------------------------------------------------- what is measured

def correlation_report(C, ref, side):
    """C (the state's <S^z S^z>) against ref: error_budget_8x8.correlation_metrics (L1 per shell, 'short' over the four
    shells' pairs, 'all', dS) plus per shell and for 'short' the relative error (L1 / mean |ref| of the same pairs, %)
    and the signed shell means of both, everything averaged over the point group first."""
    metrics = budget.correlation_metrics(C, ref, side)
    T, R = budget.symmetrize(C, side), budget.symmetrize(ref, side)
    pairs = budget.shell_pairs(side)
    short = tuple(np.concatenate([pairs[s][k] for s, _ in budget.SHELLS]) for k in (0, 1))
    for s, name in budget.SHELLS:
        metrics[f"relative_{name}"] = float(100.0 * metrics[f"shell_{name}"] / np.abs(R[pairs[s]]).mean())
        metrics[f"mean_{name}"] = float(T[pairs[s]].mean())
        metrics[f"ref_mean_{name}"] = float(R[pairs[s]].mean())
    metrics["relative_short"] = float(100.0 * metrics["short"] / np.abs(R[short]).mean())
    metrics["short_pairs"] = int(len(short[0]))
    return metrics


def derived(expectations, nelec):
    """From measure_expectations' npdm: gamma (2, L, L), n_up, n_dn, C, C_x (as error_budget_8x8.trial_correlations:
    (spsm + spsm^T) / 4 off the diagonal, diag C_x = diag C), <S^2>, d_i, the natural occupations and their numbers."""
    gamma = np.real(np.asarray(expectations["one_body"]))
    n_up, n_dn = np.diagonal(gamma[0]).copy(), np.diagonal(gamma[1]).copy()
    C = np.real(np.asarray(expectations["szsz"]))
    spsm = np.real(np.asarray(expectations["spsm"]))
    C_x = 0.25 * (spsm + spsm.T)
    np.fill_diagonal(C_x, np.diag(C))
    naturals = [budget.natural_stats(gamma[s], nelec[s]) for s in (0, 1)]
    return dict(gamma=gamma, n_up=n_up, n_dn=n_dn, C=C, C_x=C_x, s2=float(C.sum() + 2.0 * C_x.sum()),
                double=0.5 * (n_up + n_dn) - 2.0 * np.diag(C), naturals=naturals)


# ---------------------------------------------------------------- the scan

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, default=PARENT,
                        help=f"the parent trial file (default {PARENT}; e.g. ueff4_D800.npz next to it)")
    parser.add_argument("--g", type=float, nargs="+", default=None,
                        help="doublon amplitudes (1: the parent, 0: no double occupancy); one Slurm job per g")
    parser.add_argument("--out-dir", type=Path, default=None, help="gutzwiller_g<g>.npz per g (keep it in home)")
    parser.add_argument("--reference", type=Path, default=REFERENCE,
                        help="spin correlations as error_budget_8x8.py shells' --reference (default the D = 32k "
                             "table next to this script); a missing file skips the comparison")
    parser.add_argument("--reference-key", default=None)
    parser.add_argument("--compare", action="append", default=[], metavar="LABEL=FILE",
                        help="also the overlap with this trial file (repeatable)")
    parser.add_argument("--save-trial", action="store_true",
                        help="write every g's state as a trial file <parent stem>_g<g>.npz (~7 GB at bond 2048)")
    parser.add_argument("--trial-dir", type=Path, default=None, help="--save-trial's folder (default: the parent's)")
    parser.add_argument("--collect", type=Path, default=None, metavar="DIR",
                        help="no scan: the table and figures of DIR's gutzwiller_g*.npz")
    parser.add_argument("--out", type=Path, default=None,
                        help="--collect's figure (default DIR/gutzwiller_scan.pdf; also _holes, _double, _natural)")
    args = parser.parse_args(argv)
    if args.collect is None and (args.g is None or args.out_dir is None):
        parser.error("a scan needs --g and --out-dir (or --collect DIR)")
    return args


def scan(args):
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    from trot.gmps.block2_tools import from_block2_mps, to_block2_mps
    from trot.gmps.hofstadter.hofstadter_cylinder_trial import (check_conversion, expectation_energy,
                                                                hamiltonian_mpo, measure_expectations)
    from trot.gmps.trial_files import save_trial_file

    clock = time.perf_counter
    start = clock()
    base, info = trial_blocks(args.trial)
    h1, u, nelec, meta = info["h1"], info["u"], info["nelec"], info["meta"]
    n = h1.shape[-1]
    side = int(round(math.sqrt(n)))
    u_dmrg = meta.get("dmrg_u")
    base_norm = block_overlap(base, base).real
    parent_energy = np.nan if info["energy"] is None else float(info["energy"])
    print(f"parent {args.trial}: {n} sites, (N_up, N_dn) = {nelec}, U = {np.mean(u):g} (DMRG U {u_dmrg}), saved <H> "
          f"{parent_energy:.10f}, <T|T> {base_norm:.12f} ({clock() - start:.0f} s)", flush=True)

    ref = None
    if args.reference and Path(args.reference).exists():
        ref = budget.load_reference(args.reference, args.reference_key)
        if ref.shape != (n, n):
            raise SystemExit(f"{args.reference}: correlations {ref.shape}, the trial has {n} sites")
        print(f"reference correlations: {args.reference}", flush=True)
    else:
        print(f"no reference ({args.reference} not found): no correlation errors", flush=True)

    compares = {}
    for item in args.compare:
        label, _, file = item.rpartition("=")
        label = label or Path(file).stem
        t0 = clock()
        other, other_info = trial_blocks(Path(file))
        if tuple(other_info["nelec"]) != tuple(nelec) or other_info["h1"].shape != h1.shape:
            raise SystemExit(f"{file}: another system ({other_info['nelec']}, {other_info['h1'].shape})")
        compares[label] = (other, block_overlap(other, other).real)
        print(f"compare {label}: {file} (saved <H> {other_info['energy']}; {clock() - t0:.0f} s)", flush=True)

    threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch /= f"block2_gutzwiller_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    scratch.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trial_dir = args.trial_dir or args.trial.parent
    try:
        driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ, n_threads=threads,
                            stack_mem=int(os.environ.get("STACK_GB", 32)) << 30)
        driver.initialize_system(n_sites=n, n_elec=sum(nelec), spin=nelec[0] - nelec[1])
        h_up, h_dn = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
        identity = driver.get_identity_mpo()
        mpos = {"u": (u, hamiltonian_mpo(driver, h_up, h_dn, u))}
        if u_dmrg is not None and not np.allclose(u_dmrg, u):
            mpos["u_dmrg"] = (u_dmrg, hamiltonian_mpo(driver, h_up, h_dn, u_dmrg))

        for index, g in enumerate(args.g):
            t0 = clock()
            scaled = gutzwiller_blocks(base, g)
            norm = block_overlap(scaled, scaled).real
            fidelity = abs(block_overlap(base, scaled)) / math.sqrt(base_norm * norm)
            overlaps = {label: abs(block_overlap(other, scaled)) / math.sqrt(other_norm * norm)
                        for label, (other, other_norm) in compares.items()}
            ket = to_block2_mps(normalised_right_canonical(scaled), *nelec, driver, tag=f"GZ{index}")
            del scaled
            energies = {key: float(expectation_energy(driver, mpo, identity, ket).real)
                        for key, (_, mpo) in mpos.items()}
            expectations = measure_expectations(driver, ket, "all", nelec)
            d = derived(expectations, nelec)
            check = None
            if "u_dmrg" in energies:  # E_U - E_U' = sum_i (U_i - U'_i) d_i: the normalisation and the d_i formula
                du = np.broadcast_to(np.asarray(u, float) - np.asarray(u_dmrg, float), (n,))
                check = energies["u"] - energies["u_dmrg"] - float(du @ d["double"])
            holes = 1.0 - d["n_up"] - d["n_dn"]
            metrics = correlation_report(d["C"], ref, side) if ref is not None else {}
            stats = [s for _, s in d["naturals"]]
            record = dict(
                g=g, parent=str(args.trial), u=np.asarray(u, float), u_dmrg=np.nan if u_dmrg is None else u_dmrg,
                energy=energies["u"], energy_dmrg=energies.get("u_dmrg", np.nan), parent_energy=parent_energy,
                weight=norm / base_norm, fidelity=fidelity, s2=d["s2"],
                singlet_error=float(np.abs(d["C"] - d["C_x"]).max()),
                energy_check=np.nan if check is None else check, n_up=d["n_up"], n_dn=d["n_dn"], double=d["double"],
                local_moment=3.0 * np.diag(d["C"]), holes=holes, C=d["C"], C_x=d["C_x"], one_body=d["gamma"],
                natural=np.stack([occ for occ, _ in d["naturals"]]), natural_stats=json.dumps(stats),
                metrics=json.dumps(metrics), compare=json.dumps(overlaps), reference=str(args.reference),
                seconds=clock() - t0)
            out = args.out_dir / f"gutzwiller_g{g:g}.npz"
            np.savez(out, **record)

            print(f"\ng {g:g}: <T|P_g^2|T> / <T|T> {norm / base_norm:.6f}, |<T|P_g T>| / norms {fidelity:.8f}"
                  + "".join(f", |<{label}|P_g T>| {v:.6f}" for label, v in overlaps.items()), flush=True)
            print(f"  <H> at U = {np.mean(u):g}: {energies['u']:.10f} (parent {parent_energy:.10f})"
                  + (f"; at U = {u_dmrg:g}: {energies['u_dmrg']:.10f}; check E_U - E_U' - sum (U - U') d_i = "
                     f"{check:.1e}" if check is not None else ""), flush=True)
            print(f"  <S^2> = {d['s2']:.2e} (max |C - C_x| {record['singlet_error']:.1e}); N {d['n_up'].sum():.8f} + "
                  f"{d['n_dn'].sum():.8f}", flush=True)
            print(f"  double occupancy {d['double'].mean():.5f} (min {d['double'].min():.5f}, max "
                  f"{d['double'].max():.5f}), <S_i^2> {3.0 * np.diag(d['C']).mean():.5f}, holes min / max "
                  f"{holes.min():.4f} / {holes.max():.4f} (std {holes.std():.4f})", flush=True)
            print("  natural occupations (up | dn): in [0.1, 0.9], entropy, gap at N: "
                  + " | ".join(f"{s['fractional']} {s['entropy']:.3f} {s['gap']:.4f}" for s in stats), flush=True)
            if metrics:
                shells = " ".join(f"{name} {metrics[f'shell_{name}']:.5f}" for _, name in budget.SHELLS)
                print(f"  <S^z S^z> vs reference, L1: |d| = {shells}; {metrics['short_pairs']} pairs "
                      f"{metrics['short']:.5f} ({metrics['relative_short']:.2f} %); all pairs {metrics['all']:.5f}; "
                      f"nn mean {metrics['mean_1']:+.5f} (ref {metrics['ref_mean_1']:+.5f}); dS {metrics['dS']:+.4f}",
                      flush=True)
            print(f"  wrote {out} ({clock() - t0:.0f} s)", flush=True)

            if args.save_trial:
                if check is not None and abs(check) > 1e-6 * max(1.0, abs(energies["u"])):
                    print(f"  energy check failed ({check:.1e}): trial NOT saved", flush=True)
                    continue
                t1 = clock()
                tensors, labels = from_block2_mps(driver, ket, tag=f"EGZ{index}")
                check_conversion(tensors, expectations, n)  # densities and hops against the npdm (may conjugate)
                rdm1 = np.stack([expectations["one_body"][0].T, expectations["one_body"][1].T]).real
                trial_meta = dict(meta)
                trial_meta.update(code="gutzwiller_scan.py: prod_i (1 - (1 - g) n_i,up n_i,dn) on the parent",
                                  gutzwiller_g=g, gutzwiller_parent=str(args.trial), parent_energy=parent_energy,
                                  parent_overlap=fidelity, spin_square=d["s2"],
                                  double_occupancy=float(d["double"].mean()),
                                  sz_bond_max=int(max(A.shape[2] for A in tensors)))
                if "u_dmrg" in energies:
                    trial_meta["energy_at_dmrg_u"] = energies["u_dmrg"]
                path = trial_dir / f"{args.trial.stem}_g{g:g}.npz"
                save_trial_file(path, tensors, labels, h1=h1, u=u, nelec=nelec, rdm1=rdm1, energy=energies["u"],
                                meta=trial_meta, expectations=expectations)
                del tensors
                print(f"  saved the trial {path} ({clock() - t1:.0f} s)", flush=True)
        driver.finalize()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"\ndone ({clock() - start:.0f} s)", flush=True)


# ---------------------------------------------------------------- --collect

def load_record(path):
    with np.load(path, allow_pickle=False) as z:
        r = {k: z[k] for k in z.files}
    for key in ("natural_stats", "metrics", "compare"):
        r[key] = json.loads(str(r[key]))
    for key in ("parent", "reference"):
        r[key] = str(r[key])
    for key in ("g", "energy", "energy_dmrg", "parent_energy", "weight", "fidelity", "s2", "singlet_error",
                "energy_check", "u_dmrg", "seconds"):
        r[key] = float(r[key])
    return r


def collect(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(args.collect.glob("gutzwiller_g*.npz"))
    if not files:
        raise SystemExit(f"{args.collect}: no gutzwiller_g*.npz")
    rows = sorted((load_record(f) for f in files), key=lambda r: -r["g"])
    labels = sorted({label for r in rows for label in r["compare"]})
    first = rows[0]
    print(f"parent {first['parent']}: saved <H> {first['parent_energy']:.6f} at U = {np.mean(first['u']):g}; "
          f"reference {first['reference']}")
    print(f"\n{'g':>5s} {'E_T(U)':>12s} {'E(U_dmrg)':>12s} {'weight':>8s} {'overlap':>9s}"
          + "".join(f" {label[:14]:>14s}" for label in labels)
          + f" {'d mean':>7s} {'min':>6s} {'max':>6s} {'<S_i^2>':>7s} {'holes min':>9s} {'max':>6s} {'std':>6s} "
            f"{'<S^2>':>8s} {'check':>8s}")
    for r in rows:
        d, holes = r["double"], r["holes"]
        print(f"{r['g']:5g} {r['energy']:12.6f} {r['energy_dmrg']:12.6f} {r['weight']:8.5f} {r['fidelity']:9.6f}"
              + "".join(f" {r['compare'].get(label, float('nan')):14.6f}" for label in labels)
              + f" {d.mean():7.4f} {d.min():6.4f} {d.max():6.4f} {r['local_moment'].mean():7.4f} {holes.min():9.4f} "
                f"{holes.max():6.4f} {holes.std():6.4f} {r['s2']:8.1e} {r['energy_check']:8.1e}")
    have_metrics = all(r["metrics"] for r in rows)
    print(f"\n{'g':>5s}  natural (up): {'frac':>4s} {'entropy':>8s} {'gap':>6s}"
          + ("   <S^z S^z> L1:" + "".join(f" {name:>7s}" for _, name in budget.SHELLS)
             + f" {'short':>7s} {'rel %':>6s} {'all':>7s} {'dS':>7s}   nn mean (ref)" if have_metrics else ""))
    for r in rows:
        s = r["natural_stats"][0]
        line = f"{r['g']:5g}  {'':13s} {s['fractional']:4d} {s['entropy']:8.3f} {s['gap']:6.4f}"
        if have_metrics:
            m = r["metrics"]
            line += (" " * 16 + "".join(f" {m[f'shell_{name}']:7.4f}" for _, name in budget.SHELLS)
                     + f" {m['short']:7.4f} {m['relative_short']:6.2f} {m['all']:7.4f} {m['dS']:+7.3f}   "
                       f"{m['mean_1']:+.4f} ({m['ref_mean_1']:+.4f})")
        print(line)

    summary = args.collect / "summary.json"
    keep = ("g", "energy", "energy_dmrg", "weight", "fidelity", "compare", "s2", "energy_check", "natural_stats",
            "metrics")
    summary.write_text(json.dumps(dict(parent=first["parent"], reference=first["reference"], rows=[
        dict({k: r[k] for k in keep}, double_mean=float(r["double"].mean()), local_moment_mean=float(
            r["local_moment"].mean()), holes_min=float(r["holes"].min()), holes_max=float(r["holes"].max()),
             holes_std=float(r["holes"].std())) for r in rows]), indent=1))
    print(f"\nwrote {summary}")

    out = args.out or args.collect / "gutzwiller_scan.pdf"
    g = np.array([r["g"] for r in rows])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    style = dict(marker="o", markersize=4, linewidth=1.5)

    def panel(ax, title, ylabel):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("g (doublon amplitude)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, linewidth=0.5)

    ax = axes[0, 0]
    ax.plot(g, [r["energy"] for r in rows], color="C0", **style)
    panel(ax, f"<T|H|T> at U = {np.mean(first['u']):g}", "energy")
    ax = axes[0, 1]
    ax.plot(g, [r["fidelity"] for r in rows], color="C0", label="parent (g = 1)", **style)
    for k, label in enumerate(labels, start=1):
        ax.plot(g, [r["compare"].get(label, np.nan) for r in rows], color=f"C{k}", label=label, **style)
    ax.legend(fontsize=8)
    panel(ax, "overlap |<X|P_g T>| / norms", "overlap")
    ax = axes[0, 2]
    ax.plot(g, [r["double"].mean() for r in rows], color="C0", **style)
    ax.fill_between(g, [r["double"].min() for r in rows], [r["double"].max() for r in rows], color="C0", alpha=0.15,
                    linewidth=0)
    panel(ax, "double occupancy (mean; band: min-max over sites)", "<n_up n_dn>")
    ax = axes[1, 0]
    if have_metrics:
        for k, (_, name) in enumerate(budget.SHELLS):
            ax.plot(g, [r["metrics"][f"shell_{name}"] for r in rows], color=f"C{k}", label=f"|d| = {name}", **style)
        ax.plot(g, [r["metrics"]["short"] for r in rows], color="0.2", label=f"{first['metrics']['short_pairs']} pairs",
                **dict(style, linewidth=2.5))
        ax.legend(fontsize=8)
    panel(ax, "the trial's <S^z S^z> vs reference (L1)", "mean |C - C_ref|")
    ax = axes[1, 1]
    ax.plot(g, [r["natural_stats"][0]["gap"] for r in rows], color="C0", **style)
    panel(ax, "natural occupations: gap at N (up spin)", "n_N - n_N+1")
    ax = axes[1, 2]
    ax.plot(g, [r["holes"].std() for r in rows], color="C0", **style)
    panel(ax, "hole density: spread over sites", "std of 1 - <n_i>")
    fig.suptitle(f"Gutzwiller scan of {Path(first['parent']).name}")
    budget.save_figure(fig, out)
    plt.close(fig)

    side = int(round(math.sqrt(len(first["holes"]))))
    names = [f"g = {r['g']:g}" for r in rows]
    cols = min(5, len(rows))
    for name, key, cmap, bar in (("holes", "holes", "Blues", r"holes $1 - \langle n_i\rangle$"),
                                 ("double", "double", "Purples", r"$\langle n_{i\uparrow} n_{i\downarrow}\rangle$")):
        values = [r[key].reshape(side, side) for r in rows]
        top = max(0.05, max(float(v.max()) for v in values))
        fig = budget.map_grid(plt, names, values, cmap, 0.0, top, bar, cols)
        fig.suptitle(f"Gutzwiller scan of {Path(first['parent']).name}")
        budget.save_figure(fig, out.with_name(f"{out.stem}_{name}{out.suffix}"))
        plt.close(fig)
    naturals = [[(r["natural"][0], None), (r["natural"][1], None)] for r in rows]
    fig = budget.natural_figure(plt, names, naturals, [int(round(float(r["n_up"].sum()))) for r in rows])
    fig.suptitle(f"Gutzwiller scan of {Path(first['parent']).name}")
    budget.save_figure(fig, out.with_name(f"{out.stem}_natural{out.suffix}"))
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    if args.collect is not None:
        collect(args)
    else:
        scan(args)


if __name__ == "__main__":
    main()
