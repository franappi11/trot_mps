"""Two MPS trials of the same system summed, T_s = A + s B (s = +1, -1), and compressed to several bonds: how much of
the sum a given bond keeps (2026-12-08, the doped 8x8 anisotropy study).

The case it was written for: A the UHF-seeded DMRG trial (stripes running across the MPS path, which goes along x:
site y L + x), B the DMRG trial grown the same way from the transposed seed (slurm/dmrg_trial_8x8_block2_pbc.py
BOUNDARY=open UHF_TRANSPOSE=1: stripes along the path). A + s B treats the two orientations alike, as the exact
(x <-> y symmetric) ground state does. B's overall sign is a DMRG gauge, so both signs are computed.

Per sign s and bond chi (--chi; 'exact' = bond A + bond B, where A + s B fits exactly):
  - X = block2's variational fit of A + s B at bond chi (DMRGDriver.addition: two-site sweeps from X = A, --fit-sweeps
    half-sweeps or until the norm changes less than --fit-tol): at a given bond the best X in the 2-norm, better than
    an SVD truncation of the direct sum;
  - per state X: the fidelity |<X|A> + s <X|B>| / |A + s B| (what the bond keeps; ~1 at 'exact'), <H> at the
    file's U, and the effective <H> of (1 + F) X (F = exp(-i pi S^x), up <-> down: the walkers of a trial turned by 90
    degrees about y see (1 + F) T / 2; equal to <H> for a singlet), <S^2>, and from block2's npdm the anisotropy numbers
    of error_budget_8x8.py aniso (the AF nearest-neighbour 1/3 <S.S> on horizontal and vertical bonds, the kinetic
    energy on horizontal and vertical bonds, E_U, the moments' modulation along y and x, the breaking of each
    point-group class), the point-group asymmetry of n_i and <S^z S^z> (trial_point_group.summary_of) and the
    <S^z S^z> errors against --reference.
The inputs first: <A|B>, <F A|A>, <F B|B>, <F A|B>, the same with H, and from these 2 x 2 matrices the exact sums'
<H> and effective <H> (no compression: a check of the direct sums), and both inputs' own npdm numbers.

--save best (default): for every --chi value the trial file of the sign with the lower effective <H> (all: both,
none: no files), <label>_<p|m>_<chi>.npz in --trial-dir (default the partner's folder), the format of
trial_point_group.py's projected trials (rdm1, npdm, energy, meta with the fidelity). Writes
<out-dir>/trial_sum_<label>.json (every number) and .npz (the npdm arrays per state).

    cd /mnt/home/fnappi/trot_mps/trot/gmps
    OMP_NUM_THREADS=32 STACK_GB=64 python trial_sum.py --trial A.npz --partner B.npz --chi 2048 3072 exact \\
        --out-dir plots/trial_sum_8x8

Needs block2 (~/.trot312_block2: B2_SCRATCH or TMPDIR, OMP_NUM_THREADS, STACK_GB).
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
from trot.gmps.gutzwiller_scan import (  # noqa: E402
    REFERENCE,
    block_overlap,
    correlation_report,
    derived,
    normalised_right_canonical,
    trial_blocks,
)
from trot.gmps.trial_point_group import (  # noqa: E402
    arrays_of,
    check_group,
    flipped_sites,
    max_bond_of,
    normalised,
    point_group,
    summary_of,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, required=True, help="trial file A")
    parser.add_argument("--partner", type=Path, required=True, help="trial file B (same h1, U, electrons)")
    parser.add_argument("--label", default=None, help="name of the outputs (default <A stem>_plus_<B folder>)")
    parser.add_argument("--signs", type=float, nargs="+", default=[1.0, -1.0], help="s of A + s B (default 1 -1)")
    parser.add_argument("--chi", nargs="+", default=["exact"],
                        help="bonds of the fitted sums; 'exact' = bond A + bond B (A + s B fits exactly)")
    parser.add_argument("--fit-sweeps", type=int, default=20, help="half-sweeps of block2's addition (default 20)")
    parser.add_argument("--fit-tol", type=float, default=1e-10, help="its convergence threshold on the norm")
    parser.add_argument("--save", choices=["best", "all", "none"], default="best")
    parser.add_argument("--trial-dir", type=Path, default=None, help="where trial files go (default: B's folder)")
    parser.add_argument("--out-dir", type=Path, required=True, help="trial_sum_<label>.json / .npz (keep it in home)")
    parser.add_argument("--reference", type=Path, default=REFERENCE, help="as error_budget_8x8.py shells' --reference")
    parser.add_argument("--reference-key", default=None)
    args = parser.parse_args(argv)
    for chi in args.chi:
        if chi != "exact" and not chi.isdigit():
            parser.error(f"--chi takes bonds or 'exact', not {chi}")
    if any(abs(abs(s) - 1.0) > 1e-12 for s in args.signs):
        parser.error("--signs takes +1 and/or -1")
    return args


def sum_energies(m, s):
    """(<H>, effective <H>) of A + s B from the matrix elements of normalised A, B: m has ab = <A|B>, faa = <F A|A>,
    fbb, fab = <F A|B> (= <F B|A>), the same with H (haa, hbb, hab, hfaa, hfbb, hfab); effective = of (1 + F)(A + s B),
    F unitary, F^2 = 1, [F, H] = 0: <X|(1 + F) H|X> / <X|(1 + F)|X>."""
    norm = 2.0 + 2.0 * s * m["ab"]
    h = m["haa"] + m["hbb"] + 2.0 * s * m["hab"]
    if m.get("faa") is None:
        return h / norm, None
    norm_f = norm + m["faa"] + m["fbb"] + 2.0 * s * m["fab"]
    h_f = h + m["hfaa"] + m["hfbb"] + 2.0 * s * m["hfab"]
    return h / norm, h_f / norm_f


def observables(d, h1, u, side, perms, ref, short):
    """The npdm numbers of one state (aniso's and trial_point_group's): 1/3 <S.S> = (C + 2 C_x) / 3 on the bonds,
    the energy by bond direction, the moments' modulation, the symmetry breaking per class, the summary and the
    correlation errors against ref."""
    full = (d["C"] + 2.0 * d["C_x"]) / 3.0
    af_h, af_v = (float(a) for a in budget.af_nn(full, side))
    e = budget.energy_by_direction(d["gamma"], h1, np.broadcast_to(np.asarray(u, float), (side * side,)), d["C"],
                                   side)
    mod_y, mod_x = budget.modulation(4.0 * np.diag(full), side)
    metrics = correlation_report(d["C"], ref, side) if ref is not None else {}
    return dict(af_h=af_h, af_v=af_v, af_h_minus_v=af_h - af_v, kin_h=e["kin_h"], kin_v=e["kin_v"],
                kin_v_minus_h=e["kin_v"] - e["kin_h"], E_U=e["E_U"], energy_npdm=e["total"], mod_y=mod_y,
                mod_x=mod_x, breaking=budget.symmetry_breaking(full, side, short), **summary_of(d, metrics, perms))


def run(args):
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    from trot.gmps.block2_tools import from_block2_mps, from_block2_sites, prune_sectors, to_block2_mps
    from trot.gmps.hofstadter.hofstadter_cylinder_trial import (check_conversion, expectation_energy,
                                                                hamiltonian_mpo, measure_expectations)
    from trot.gmps.trial_files import save_trial_file

    clock = time.perf_counter
    start = clock()

    def log(text):
        print(f"[{clock() - start:7.0f} s] {text}", flush=True)

    label = args.label or f"{args.trial.stem}_plus_{args.partner.parent.name}"
    blocks_a, info_a = trial_blocks(args.trial)
    blocks_b, info_b = trial_blocks(args.partner)
    for blocks, path in ((blocks_a, args.trial), (blocks_b, args.partner)):
        if any(np.iscomplexobj(B) for site in blocks for B in site.values()):
            raise SystemExit(f"{path}: complex trials are not supported (block2 SZ, real)")
    h1, u, nelec, meta = info_a["h1"], info_a["u"], tuple(info_a["nelec"]), info_a["meta"]
    if not (np.allclose(info_b["h1"], h1) and np.allclose(info_b["u"], u) and tuple(info_b["nelec"]) == nelec):
        raise SystemExit(f"{args.partner} is not a trial of {args.trial}'s system (h1, U, electrons)")
    n = h1.shape[-1]
    side = int(round(math.sqrt(n)))
    if side * side != n:
        raise SystemExit(f"{n} sites: not a square")
    perms = point_group(side)
    check_group(perms, h1)
    bond_a, bond_b = max_bond_of(blocks_a), max_bond_of(blocks_b)
    A, _ = normalised(normalised_right_canonical(blocks_a))
    B, _ = normalised(normalised_right_canonical(blocks_b))
    del blocks_a, blocks_b
    chis = [bond_a + bond_b if c == "exact" else int(c) for c in args.chi]
    log(f"{label}: A {args.trial} (bond {bond_a}, saved <H> {info_a['energy']}), B {args.partner} (bond {bond_b}, "
        f"saved <H> {info_b['energy']}); {side}x{side}, (N_up, N_dn) = {nelec}, U = {np.mean(u):g}; signs "
        f"{args.signs}, bonds {dict(zip(args.chi, chis))}")

    flip = nelec[0] == nelec[1]
    FA, FB = (flipped_sites(A, nelec), flipped_sites(B, nelec)) if flip else (None, None)
    m = dict(ab=block_overlap(A, B).real)
    if flip:
        m.update(faa=block_overlap(FA, A).real, fbb=block_overlap(FB, B).real, fab=block_overlap(FA, B).real,
                 fba=block_overlap(FB, A).real)
    log("overlaps: <A|B> {ab:+.6e}".format(**m)
        + (", <F A|A> {faa:+.6f}, <F B|B> {fbb:+.6f}, <F A|B> {fab:+.6e} (<F B|A> {fba:+.6e})".format(**m)
           if flip else ""))

    threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch /= f"block2_trial_sum_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    scratch.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trial_dir = args.trial_dir or args.partner.parent
    ref = None
    if args.reference and Path(args.reference).exists():
        ref = budget.load_reference(args.reference, args.reference_key)
        if ref.shape != (n, n):
            raise SystemExit(f"{args.reference}: correlations {ref.shape}, the trials have {n} sites")
    short = budget.shell_index(side)[-1][1]
    result = dict(label=label, trial=str(args.trial), partner=str(args.partner), side=side, nelec=list(nelec),
                  u=float(np.mean(u)), bond_a=bond_a, bond_b=bond_b, energy_a_saved=info_a["energy"],
                  energy_b_saved=info_b["energy"], signs=list(args.signs), chi=list(args.chi),
                  fit_sweeps=args.fit_sweeps, fit_tol=args.fit_tol,
                  reference=str(args.reference) if ref is not None else None, overlaps=dict(m))
    arrays = {}
    try:
        driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ, n_threads=threads,
                            stack_mem=int(os.environ.get("STACK_GB", 32)) << 30)
        driver.initialize_system(n_sites=n, n_elec=sum(nelec), spin=nelec[0] - nelec[1])
        h_up, h_dn = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
        identity = driver.get_identity_mpo()
        mpo = hamiltonian_mpo(driver, h_up, h_dn, u)
        counter = iter(range(10**6))

        def b2(sites):
            sites = list(sites)
            prune_sectors(sites)
            return to_block2_mps(normalised_right_canonical(sites), *nelec, driver, tag=f"TS{next(counter)}")

        def element(bra, ket):
            return float(np.real(driver.expectation(bra, mpo, ket)
                                 / np.sqrt(driver.expectation(bra, identity, bra)
                                           * driver.expectation(ket, identity, ket))))

        # ---- the inputs: matrix elements, the exact sums' energies, their own npdm --------------------------------
        t0 = clock()
        kA, kB = b2(A), b2(B)
        m.update(haa=element(kA, kA), hbb=element(kB, kB), hab=element(kA, kB))
        if flip:
            kFA, kFB = b2(FA), b2(FB)
            m.update(hfaa=element(kFA, kA), hfbb=element(kFB, kB), hfab=element(kFA, kB), hfba=element(kFB, kA))
        result["overlaps"] = dict(m)
        inputs = {}
        for name, ket, f_self, hf_self in (("A", kA, m.get("faa"), m.get("hfaa")),
                                           ("B", kB, m.get("fbb"), m.get("hfbb"))):
            e = m["haa"] if name == "A" else m["hbb"]
            e_eff = (e + hf_self) / (1.0 + f_self) if flip else None
            d = derived(measure_expectations(driver, ket, "all", nelec), nelec)
            inputs[name] = dict(energy=e, energy_effective=e_eff, **observables(d, h1, u, side, perms, ref, short))
            arrays.update(arrays_of(name, d))
        result["inputs"] = inputs
        log("H: <A|H|A> {haa:.8f}, <B|H|B> {hbb:.8f}, <A|H|B> {hab:+.6e}".format(**m)
            + (", <F A|H|A> {hfaa:+.6f}, <F B|H|B> {hfbb:+.6f}, <F A|H|B> {hfab:+.6e} (<F B|H|A> {hfba:+.6e})"
               .format(**m) if flip else "") + f" ({clock() - t0:.0f} s)")
        for name, r in inputs.items():
            log(f"input {name}: <H> {r['energy']:.8f}"
                + (f" (effective {r['energy_effective']:.8f})" if r["energy_effective"] is not None else "")
                + f", AF nn h {r['af_h']:.4f} v {r['af_v']:.4f}, kinetic h {r['kin_h']:.4f} v {r['kin_v']:.4f}, "
                f"E_U {r['E_U']:.4f}, moments modulated along y {r['mod_y']:.4f} / x {r['mod_x']:.4f}")
        exact = {}
        for s in args.signs:
            e, e_eff = sum_energies(m, s)
            exact[f"{s:+g}"] = dict(energy=e, energy_effective=e_eff, norm2=2.0 + 2.0 * s * m["ab"])
            log(f"exact A {'+' if s > 0 else '-'} B (from the 2 x 2 matrices): <H> {e:.8f}"
                + (f", effective {e_eff:.8f}" if e_eff is not None else ""))
        result["exact_from_inputs"] = exact

        # ---- the sums, per bond: both signs fitted by block2, then the trial file of the better one ------------------
        kA2, _ = driver.adjust_mps(driver.copy_mps(kA, tag="TSA2"), dot=2)  # two-site form: the fit's bond can grow
        kB2, _ = driver.adjust_mps(driver.copy_mps(kB, tag="TSB2"), dot=2)
        result["sums"] = {}
        for chi_name, chi in zip(args.chi, chis):
            done = {}
            for s in args.signs:
                t0 = clock()
                key = f"{s:+g}"
                bra, _ = driver.adjust_mps(driver.copy_mps(kA2, tag=f"TSX{next(counter)}"), dot=2)  # start: X = A
                fit_norm = float(np.real(driver.addition(bra, kA2, kB2, mpo_a=1.0, mpo_b=float(s),
                                                         n_sweeps=args.fit_sweeps, tol=args.fit_tol,
                                                         bra_bond_dims=[chi], ket_a_bond_dims=[bond_a],
                                                         ket_b_bond_dims=[bond_b], iprint=1)))
                X = from_block2_sites(driver, bra, tag=f"TSE{next(counter)}")
                prune_sectors(X)
                X, _ = normalised(normalised_right_canonical(X))
                fidelity = abs(block_overlap(X, A).real + s * block_overlap(X, B).real) / math.sqrt(
                    exact[key]["norm2"])
                discarded = 1.0 - fidelity ** 2  # the weight of A + s B outside X
                ket = b2(X)
                energy = float(expectation_energy(driver, mpo, identity, ket).real)
                energy_eff = None
                if flip:
                    FX = flipped_sites(X, nelec)
                    f_x = block_overlap(FX, X).real
                    energy_eff = (energy + element(b2(FX), ket)) / (1.0 + f_x)
                    del FX
                expectations = measure_expectations(driver, ket, "all", nelec)
                d = derived(expectations, nelec)
                record = dict(chi=chi, bond=max_bond_of(X), discarded=discarded, fidelity=fidelity, fit_norm=fit_norm,
                              energy=energy, energy_effective=energy_eff,
                              **observables(d, h1, u, side, perms, ref, short))
                prefix = f"{'p' if s > 0 else 'm'}_{chi_name}"
                arrays.update(arrays_of(prefix, d))
                result["sums"].setdefault(key, {})[chi_name] = record
                log(f"A {'+' if s > 0 else '-'} B at {chi_name} (bond {record['bond']}): fidelity {fidelity:.8f}, "
                    f"discarded {discarded:.3e}, <H> {energy:.8f}"
                    + (f", effective {energy_eff:.8f}" if energy_eff is not None else "")
                    + f", <S^2> {d['s2']:.4f}, AF nn h {record['af_h']:.4f} v {record['af_v']:.4f}, kinetic h "
                    f"{record['kin_h']:.4f} v {record['kin_v']:.4f} ({clock() - t0:.0f} s)")
                done[s] = (record, ket, expectations, d)
                del X, bra
            if args.save == "none":
                continue
            ranked = sorted(done, key=lambda s: (done[s][0]["energy_effective"] if flip else done[s][0]["energy"]))
            for s in (ranked if args.save == "all" else ranked[:1]):
                t0 = clock()
                record, ket, expectations, d = done[s]
                tensors, labels = from_block2_mps(driver, ket, tag=f"ETS{next(counter)}")
                check_conversion(tensors, expectations, n)
                rdm1 = np.stack([expectations["one_body"][0].T, expectations["one_body"][1].T]).real
                trial_meta = dict(meta)
                trial_meta.update(code="trial_sum.py: A + s B fitted at a bond (block2 addition)",
                                  sum_trial=str(args.trial),
                                  sum_partner=str(args.partner), sum_sign=s, sum_chi=chi_name,
                                  sum_fidelity=record["fidelity"], sum_energy_effective=record["energy_effective"],
                                  spin_square=d["s2"], sz_bond_max=int(max(A_.shape[2] for A_ in tensors)))
                path = trial_dir / f"{label}_{'p' if s > 0 else 'm'}_{chi_name}.npz"
                save_trial_file(path, tensors, labels, h1=h1, u=u, nelec=nelec, rdm1=rdm1, energy=record["energy"],
                                meta=trial_meta, expectations=expectations)
                record["trial_file"] = str(path)
                del tensors
                log(f"saved {path} ({clock() - t0:.0f} s)")
            del done
        driver.finalize()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        out_json = args.out_dir / f"trial_sum_{label}.json"
        out_json.write_text(json.dumps(result, indent=1, default=float))
        np.savez(args.out_dir / f"trial_sum_{label}.npz", perms=np.stack(list(perms.values())), **arrays)
        log(f"wrote {out_json} and its .npz")
    return result


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
