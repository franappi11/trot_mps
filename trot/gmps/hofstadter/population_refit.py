"""The CPMC walker population as the parent of a better trial (test 3 of the trial study, notes/
trial_fidelity_and_symmetry.md Section 11), NumPy only: the trial refit to the population at the cuts of a run's
"entanglement" observable.

The constrained walk represents Psi_c = sum_k w_k W_k / <T|W_k> (Section 5): with T = Psi_0 + delta and
Psi_c = Psi_0 + eps, eps ~ b delta and b ~ 0.2 for the energy-optimised trials, so the population is closer to the
ground state than its trial. A run's entanglement observable (trot.gmps.entanglement) is the walkers' weighted mean of

    M_c[t', t] = <TL_t' TR_t|Psi_c> / <T|Psi_c>

at each cut bond c, in the trial's own bond basis (T = sum_t |TL_t> |TR_t>). It is linear in Psi_c: the projection
of the population onto the span of the trial's left and right states at c,

    P_c Psi_c / <T|Psi_c> = sum_{t', t} X_c[t', t] |TL_t'> |TR_t>,   X_c = G_L^+ M_c (G_R^T)^+,

G_L, G_R the trial's Gram matrices at c (X_c = 1 / <T|T> for Psi_c = T). P_c Psi_c is the trial with its bond matrix at
c replaced by the population's: the population's Schmidt spectrum inside the trial's left and right bases. In
orthonormal bases (G_L = U g U^H, G_R = V h V^H) its coefficient matrix is C = g^(-1/2) U^H M_c conj(V) h^(-1/2), the
trial's C_T = g^(1/2) U^H conj(V) h^(1/2) / <T|T>, and the refit spectrum is the squared singular values of C.

Unlike the mixed and extrapolated spectra (cut_spectra: eigenvalues of rho_mix and of 2 rho_mix - rho_T, which a
nearly exact run at U15 still put 0.2-0.3 below the reference entropy), this is the spectrum of a state. The mean M_c
is unbiased; its squares are not (the walkers' noise adds weight to every level). The split-half product
Herm(C_1 C_2^H), C_1 and C_2 from the two halves of the blocks, removes that bias (its noise can make small
eigenvalues negative; their weight is reported).

Per cut, against a reference (--reference-es, e.g. the D1000's es_*.npz): S, the largest level, F_S = <(S^z_L)^2>
(the spin correlation through the cut that the energy-optimised trials lose), F_N, the sector distance (es_symmetry.py)
and |<T|P_c Psi_c>| / norms (how far the population moves the trial at c), for the trial, the refit (mean) and its
split-half version, with jackknife errors over bins of blocks. es_<label>_<kind>.npz files go to --out-dir.

--trial-out FILE: the run's trial with X_c (blended with the trial's: (1 - eta) X_T + eta X_c, --eta) inserted at
--refit-cuts (default all of the observable's). One cut gives P_c Psi_c exactly; several multiply their corrections,
which is the population's state only for cuts farther apart than the correlation length (each X_c was measured with
the unchanged trial). The file has no rdm1 or energy: hofstadter_cylinder_trial.py --measure-trials --rewrite-dir adds
them (and the fidelity with --reference-su2) before a CPMC run.

    python population_refit.py --observables RUN/..._observables.npz --label D200 \\
        --reference-es results/yc5_symmetry/es_YC5x40_U15_su2_D1000.npz --out-dir results/population_refit \\
        [--trial-out trials/yc5x40_U15_su2D200_popfit.npz --refit-cuts 50 100 --eta 1]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root: trot's NumPy-only modules

from trot.gmps import entanglement as ent  # noqa: E402
from trot.gmps.hofstadter import es_symmetry as ess  # noqa: E402
from trot.gmps.hofstadter.hofstadter_observables import load as load_observables  # noqa: E402
from trot.gmps.trial_files import read_trial_file, save_trial_file  # noqa: E402

KINDS = ("trial", "refit", "refit_split")


# ---------------------------------------------------------------------------------------------
# One cut
# ---------------------------------------------------------------------------------------------


def _directions(G, cutoff):
    g, U = np.linalg.eigh(0.5 * (G + G.conj().T))
    keep = g > cutoff
    return g[keep], U[:, keep]


def refit_cut(sectors, mixed, norm, relative_cutoff=1.0e-13):
    """{label: dict(C, C_T, g, U, h, V, covered)} at one cut. sectors: cut_grams' {label: (indices, G_L, G_R)};
    mixed: {label: M} (unpack_cut; a label the walkers do not reach keeps the trial's own M_T = G_L G_R^T / <T|T>);
    directions of G_L or G_R below relative_cutoff x their largest eigenvalue at the cut are dropped (zero norm)."""
    largest_l = max((np.linalg.eigvalsh(0.5 * (GL + GL.conj().T)).max(initial=0.0) for _, GL, _ in sectors.values()),
                    default=0.0)
    largest_r = max((np.linalg.eigvalsh(0.5 * (GR + GR.conj().T)).max(initial=0.0) for _, _, GR in sectors.values()),
                    default=0.0)
    out = {}
    for label, (_, GL, GR) in sorted(sectors.items()):
        g, U = _directions(GL, relative_cutoff * largest_l)
        h, V = _directions(GR, relative_cutoff * largest_r)
        if len(g) == 0 or len(h) == 0:
            continue
        M = None if mixed is None else mixed.get(label)
        covered = M is not None
        if M is None:
            M = GL @ GR.T / norm
        left = (U / np.sqrt(g)).conj().T  # g^(-1/2) U^H
        right = V.conj() / np.sqrt(h)  # conj(V) h^(-1/2)
        C = left @ M @ right
        C_T = (np.sqrt(g)[:, None] * U.conj().T) @ (V.conj() * np.sqrt(h)[None, :]) / norm
        out[label] = dict(C=C, C_T=C_T, g=g, U=U, h=h, V=V, covered=covered)
    return out


def bond_matrix(piece):
    """X = U g^(-1/2) C h^(-1/2) V^T: the refit's coefficients in the trial's own bond basis of that label."""
    return (piece["U"] / np.sqrt(piece["g"])) @ piece["C"] @ (piece["V"] / np.sqrt(piece["h"])).T


def spectrum(pieces, kind, other=None):
    """(labels (n, 2), values (n,)) of one kind: 'trial' (squared singular values of C_T), 'refit' (of C), or
    'refit_split' (eigenvalues of Herm(C C_other^H), other the second half's pieces)."""
    labels, values = [], []
    for label, piece in pieces.items():
        if kind == "trial":
            v = np.linalg.svd(piece["C_T"], compute_uv=False) ** 2
        elif kind == "refit":
            v = np.linalg.svd(piece["C"], compute_uv=False) ** 2
        else:
            X = piece["C"] @ other[label]["C"].conj().T
            v = np.linalg.eigvalsh(0.5 * (X + X.conj().T))
        labels += [label] * len(v)
        values += list(np.real(v))
    return ent.labels_of(np.asarray(labels).reshape(len(labels), -1)), np.asarray(values)


def move(pieces, norm):
    """|<T|P_c Psi_c>| / (||T|| ||P_c Psi_c||) = 1 / sqrt(<T|T> sum ||C||_F^2) (<T|P_c Psi_c> = Tr M_c = 1 by
    construction): 1 when the population does not change the trial at this cut."""
    return 1.0 / np.sqrt(norm * sum(float(np.sum(np.abs(p["C"]) ** 2)) for p in pieces.values()))


def quantities(labels, values, n_left, filling=1.0):
    """S, the largest level, F_S = <(S^z_L)^2>, F_N = <(N_L - n_left filling)^2> of a spectrum normalised over its
    positive part, and the weight of its negative part (relative to the positive one)."""
    labels, values = ent.labels_of(labels), np.asarray(values, dtype=float)
    positive = values > 0
    total = values[positive].sum()
    p = values[positive] / total
    lab = labels[positive]
    sz = 0.5 * (lab[:, 0] - lab[:, 1]).astype(float)
    dn = lab.sum(axis=1) - n_left * filling
    nz = p > 0
    return dict(S=float(-(p[nz] * np.log(p[nz])).sum()), top=float(p.max(initial=0.0)),
                F_S=float(np.sum(p * sz ** 2)), F_N=float(np.sum(p * dn ** 2)),
                negative=float(-values[~positive].sum() / total) if total > 0 else np.nan)


# ---------------------------------------------------------------------------------------------
# A run
# ---------------------------------------------------------------------------------------------


def _means(vectors, weights):
    weights = np.asarray(weights, dtype=float)
    return np.tensordot(weights, vectors, axes=1) / weights.sum()


def analyse_run(data, cuts=None, bin_size=10, relative_cutoff=1.0e-13):
    """Per cut of the run's entanglement observable: the refit pieces of the weighted mean over all sampling blocks,
    of the two halves of the blocks, and of the jackknife bins. data: hofstadter_observables.load's dict. Returns
    {cut: dict(pieces, halves (a, b), jack [pieces...], sectors)} and the run's norm, layouts."""
    all_cuts, layouts, grams, norm = data["entanglement"]
    blocks = np.asarray(data["block_entanglement"])
    vectors = blocks[:, 0] + 1j * blocks[:, 1]
    weights = np.asarray(data["weights"], dtype=float)
    if len(weights) != len(vectors):
        raise SystemExit(f"{len(weights)} block weights for {len(vectors)} entanglement blocks")
    n = len(weights)
    want = list(all_cuts) if cuts is None else [c for c in all_cuts if c in set(cuts)]
    if not want:
        raise SystemExit(f"none of the cuts {cuts} is among the observable's {list(all_cuts)}")
    half = n // 2
    mean = ent.split_cuts(_means(vectors, weights), layouts)
    first = ent.split_cuts(_means(vectors[:half], weights[:half]), layouts)
    second = ent.split_cuts(_means(vectors[half:], weights[half:]), layouts)
    n_bins = n // bin_size
    jack = []
    for j in range(n_bins if n_bins >= 2 else 0):
        keep = np.ones(n, bool)
        keep[j * bin_size:(j + 1) * bin_size] = False
        keep[n_bins * bin_size:] = False
        jack.append(ent.split_cuts(_means(vectors[keep], weights[keep]), layouts))
    out = {}
    for k, c in enumerate(all_cuts):
        if c not in want:
            continue
        sectors = grams[c]
        pieces = refit_cut(sectors, mean[k], norm, relative_cutoff)
        # the trial weight of the labels no walker reaches (their trial block stands in): ||C_T||^2 <T|T> per label
        uncovered = float(sum(np.sum(np.abs(p["C_T"]) ** 2) for p in pieces.values() if not p["covered"]) * norm)
        out[c] = dict(sectors=sectors, pieces=pieces, uncovered=uncovered,
                      halves=(refit_cut(sectors, first[k], norm, relative_cutoff),
                              refit_cut(sectors, second[k], norm, relative_cutoff)),
                      jack=[refit_cut(sectors, J[k], norm, relative_cutoff) for J in jack])
    return out, norm, n


def cut_numbers(found, norm, n_left, filling):
    """The quantities of every kind at one cut, with jackknife errors (trial and refit) and move."""
    pieces, (a, b) = found["pieces"], found["halves"]
    rows = {}
    for kind in KINDS:
        labels, values = (spectrum(a, kind, b) if kind == "refit_split" else spectrum(pieces, kind))
        q = quantities(labels, values, n_left, filling)
        if kind == "refit" and found["jack"]:
            samples = np.array([[quantities(*spectrum(J, "refit"), n_left, filling)[key]
                                 for key in ("S", "top", "F_S", "F_N")] + [move(J, norm)] for J in found["jack"]])
            nb = len(samples)
            err = np.sqrt((nb - 1) / nb * np.sum((samples - samples.mean(axis=0)) ** 2, axis=0))
            q.update({f"d{key}": float(e) for key, e in zip(("S", "top", "F_S", "F_N", "move"), err)})
        rows[kind] = dict(q, labels=labels, values=values)
    rows["move"] = move(pieces, norm)
    rows["uncovered"] = found["uncovered"]
    return rows


# ---------------------------------------------------------------------------------------------
# The new trial
# ---------------------------------------------------------------------------------------------


def normalised_trial(path):
    """The trial file's tensors with the first one scaled to <T|T> = 1, as make_mps_trial does before the run computes
    its Gram matrices (the observable's basis), the charges and the file's dict."""
    data = read_trial_file(path)
    tensors, charges = [np.asarray(A) for A in data["tensors"]], [np.asarray(q) for q in data["charges"]]
    _, norm = ent.cut_grams(tensors, charges, [1])
    tensors[0] = tensors[0] / np.sqrt(norm)
    return tensors, charges, data


def check_basis(tensors, charges, grams, cuts, tolerance=1.0e-6):
    """The run's Gram matrices against those of these tensors at the cuts: the observable's basis is this trial's
    (largest relative difference returned; it stops above tolerance)."""
    mine, _ = ent.cut_grams(tensors, charges, cuts)
    worst = 0.0
    for c in cuts:
        for label, (_, GL, GR) in grams[c].items():
            _, gl, gr = mine[c][label]
            for X, Y in ((GL, gl), (GR, gr)):
                worst = max(worst, float(np.abs(X - Y).max() / max(np.abs(Y).max(), 1e-300)))
    if worst > tolerance:
        raise SystemExit(f"the run's Gram matrices differ from this trial's by {worst:.1e}: another trial or gauge")
    return worst


def insert_bond_matrices(tensors, charges, bond_matrices):
    """New tensors with X_c applied on the right bond of site c - 1, per (N_up, N_dn) label of bond c (sector_index
    order, the grams' and the observable's): A'[:, p, idx] = A[:, p, idx] X. bond_matrices {c: {label: X}}."""
    new = [np.array(A, dtype=complex, copy=True) for A in tensors]
    for c, blocks in bond_matrices.items():
        index = ent.sector_index(ent.labels_of(charges[c]))
        A = new[c - 1]
        for label, X in blocks.items():
            idx = index[label]
            A[:, :, idx] = np.einsum("apt,ts->aps", A[:, :, idx], X)
    return new


def refit_bond_matrices(found, norm, eta=1.0):
    """{label: (1 - eta) X_T + eta X} at one cut (X_T = 1 / <T|T>: eta = 0 keeps the trial)."""
    out = {}
    for label, piece in found["pieces"].items():
        X = bond_matrix(piece)
        out[label] = (1.0 - eta) * np.eye(len(X)) / norm + eta * X
    return out


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--observables", type=Path, required=True,
                        help="a run_mps_cpmc.py observables file with the entanglement observable")
    parser.add_argument("--trial", type=Path, default=None, help="the run's trial file (default: the file's own)")
    parser.add_argument("--label", default=None, help="the run's name in the tables and file names")
    parser.add_argument("--cuts", type=int, nargs="+", default=None, help="cuts (sites left of them; default all)")
    parser.add_argument("--bin-size", type=int, default=10, help="blocks per jackknife bin")
    parser.add_argument("--relative-cutoff", type=float, default=1.0e-13)
    parser.add_argument("--reference-es", type=Path, default=None, help="an es_*.npz to compare with (the D1000's)")
    parser.add_argument("--out-dir", type=Path, required=True, help="es_<label>_<kind>.npz, the json and the csv")
    parser.add_argument("--trial-out", type=Path, default=None, help="write the refit trial here")
    parser.add_argument("--refit-cuts", type=int, nargs="+", default=None,
                        help="--trial-out: the cuts whose bond matrices are replaced (default all of the observable's)")
    parser.add_argument("--eta", type=float, default=1.0, help="--trial-out: (1 - eta) X_T + eta X_c")
    args = parser.parse_args(argv)
    if args.trial_out is not None and not 0.0 <= args.eta <= 1.5:
        parser.error("--eta between 0 (the trial) and 1 (the refit), at most 1.5")
    return args


def main(argv=None):
    args = parse_args(argv)
    data = load_observables(args.observables)
    if "entanglement" not in data or "block_entanglement" not in data:
        raise SystemExit(f"{args.observables} has no entanglement observable")
    with np.load(args.observables, allow_pickle=False) as z:
        trial_path = args.trial or (Path(str(z["trial_file"])) if "trial_file" in z.files else None)
    label = args.label or args.observables.parent.name
    nelec = data["nelec"]
    L = data["h1"].shape[-1]
    filling = sum(nelec) / L
    found, norm, n_blocks = analyse_run(data, args.cuts, args.bin_size, args.relative_cutoff)
    print(f"{args.observables}: {n_blocks} sampling blocks, cuts {sorted(found)}, <T|T> = {norm:.10f}, trial "
          f"{trial_path}", flush=True)
    meta = {}
    if trial_path is not None and Path(trial_path).exists():
        meta = read_trial_file(trial_path, tensors=False)["meta"]
    Ly = int(meta.get("Ly", 0)) or None
    U = float(np.mean(data["u"]))
    reference = ess.load_es(args.reference_es) if args.reference_es is not None else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table, csv_rows = {}, []
    spectra_by_cut = {}
    for c, f in sorted(found.items()):
        rows = cut_numbers(f, norm, c, filling)
        table[c] = rows
        spectra_by_cut[c] = {kind: (rows[kind]["labels"], rows[kind]["values"]) for kind in KINDS}
    files = {}
    if Ly:
        for kind in KINDS:
            arrays = ent.es_arrays(spectra_by_cut, kind, Ly=Ly, n_total=sum(nelec), n_sites=L, U=U, energy=np.nan,
                                   symm=f"{label} {kind} (population_refit.py)")
            files[kind] = args.out_dir / f"es_{label}_{kind}.npz"
            np.savez(files[kind], **arrays)
    for c, rows in sorted(table.items()):
        ring = c // Ly if Ly and c % Ly == 0 else None
        ref = reference["cuts"].get(ring) if (reference is not None and ring is not None) else None
        ref_q = None
        if ref is not None:
            ref_q = ess.quantities(ref)
            ref_q["top"] = float(ref["p"].max())
            ref_w = ess.sector_weights(ref)
        print(f"cut {c} sites" + (f" ({ring} rings)" if ring is not None else "") + f": the population moves the "
              f"trial to |<T|P_c Psi_c>| / norms = {rows['move']:.6f} +- {rows['refit'].get('dmove', np.nan):.6f}; "
              f"trial weight in sectors no walker reaches {rows['uncovered']:.1e}", flush=True)
        for kind in KINDS:
            q = rows[kind]
            tv = np.nan
            if ref is not None and kind in files:
                tv = ess.tv_distance(ess.sector_weights(ess.load_es(files[kind])["cuts"][ring]), ref_w)
            err = (lambda key: f" +- {q[f'd{key}']:.4f}" if f"d{key}" in q else "")  # noqa: E731
            print(f"  {kind:12s} S {q['S']:.4f}{err('S')}, top {q['top']:.4f}{err('top')}, F_S {q['F_S']:.4f}"
                  f"{err('F_S')}, F_N {q['F_N']:.4f}{err('F_N')}, negative {q['negative']:.1e}, sector TV to the "
                  f"reference {tv:.4f}", flush=True)
            csv_rows.append(dict(run=label, cut=c, ring=ring, kind=kind, S=q["S"], top=q["top"], F_S=q["F_S"],
                                 F_N=q["F_N"], negative=q["negative"], tv=tv, move=rows["move"],
                                 dS=q.get("dS"), dtop=q.get("dtop"), dF_S=q.get("dF_S")))
        if ref_q is not None:
            print(f"  {'reference':12s} S {ref_q['S']:.4f}, top {ref_q['top']:.4f}, F_S {ref_q['F_S']:.4f}, F_N "
                  f"{ref_q['F_N']:.4f} ({args.reference_es})", flush=True)
            csv_rows.append(dict(run="reference", cut=c, ring=ring, kind="reference", S=ref_q["S"], top=ref_q["top"],
                                 F_S=ref_q["F_S"], F_N=ref_q["F_N"], negative=0.0, tv=0.0, move=np.nan))
    csv_path = args.out_dir / f"refit_{label}.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    summary = {str(c): {kind: {k: v for k, v in rows[kind].items() if k not in ("labels", "values")}
                        for kind in KINDS} | dict(move=rows["move"], uncovered=rows["uncovered"])
               for c, rows in table.items()}
    (args.out_dir / f"refit_{label}.json").write_text(json.dumps(dict(
        observables=str(args.observables), trial=str(trial_path), blocks=n_blocks, cuts=summary,
        es_files={k: str(v) for k, v in files.items()}), indent=2, default=float))
    print(f"tables: {csv_path} and refit_{label}.json; spectra: {[str(v) for v in files.values()]}", flush=True)

    if args.trial_out is not None:
        if trial_path is None:
            raise SystemExit("--trial-out needs the run's trial file (--trial)")
        tensors, charges, file_data = normalised_trial(trial_path)
        refit_cuts = sorted(found) if args.refit_cuts is None else sorted(set(args.refit_cuts))
        missing = [c for c in refit_cuts if c not in found]
        if missing:
            raise SystemExit(f"--refit-cuts {missing} are not among the analysed cuts {sorted(found)}")
        worst = check_basis(tensors, charges, {c: found[c]["sectors"] for c in refit_cuts}, refit_cuts)
        new = insert_bond_matrices(tensors, charges, {c: refit_bond_matrices(found[c], norm, args.eta)
                                                      for c in refit_cuts})
        new_meta = dict(file_data["meta"], population_refit=dict(
            observables=str(args.observables), parent_trial=str(trial_path), cuts=refit_cuts, eta=args.eta,
            blocks=n_blocks, moves={str(c): table[c]["move"] for c in refit_cuts}, gram_check=worst))
        saved = save_trial_file(args.trial_out, new, charges, h1=file_data["h1"], u=file_data["u"],
                                nelec=file_data["nelec"], meta=new_meta)
        print(f"refit trial (X_c at cuts {refit_cuts}, eta {args.eta:g}; the run's Gram matrices match this trial's to "
              f"{worst:.1e}) written to {saved}: no rdm1 or energy yet (hofstadter_cylinder_trial.py --measure-trials "
              f"--rewrite-dir)", flush=True)
    return table


if __name__ == "__main__":
    main()
