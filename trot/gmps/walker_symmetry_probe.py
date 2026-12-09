"""Point-group symmetry applied to the walkers instead of the trial: a probe on saved MPS-CPMC walkers (2026-12-08, the
doped 8x8 error budget; the swapped trial copies of trial_point_group.py were too lossy for sigma_d and C4).

The symmetric trial P T = sum_g chi(g) R_g T is never built: <R_g T|phi> = <T|R_g^-1 phi>, and the image of a determinant
walker is the determinant of its permuted orbital rows (det_cpmc_8x8.image_orbitals: exact, spin channels kept apart).
For a 1D irrep chi(g^-1) = chi(g), so <P T|phi> = sum_g chi(g) v_g with v_g = <T|R_g phi>, and as H commutes with R_g the
local energy is E_S = sum_g chi(g) <T|H|R_g phi> / sum_g chi(g) v_g. Each image is converted and contracted with T like
any walker (dense walker legs, the production settings), with the gates frozen on the image of the run's reference
determinant (rank_exact: the same block sizes; E takes the run's own walker_plan.pkl when it is next to the walkers).
A spin-rotated SZ trial needs no flip copy: the walkers see (1 + F) T already (trial_point_group's docstring).

The probe measures, on a saved population (ex_6x6_doped_diag.py --save-every files: the walkers after the comb, equal
weights; repeated walkers measured once and counted), what a walk with the symmetric trial would meet:

  v_g(b)      <T|R_g phi> at every walker bond b of --bonds (overlaps only; the largest bond is the reference);
  E_g         <T|H|R_g phi> / <T|R_g phi> and its overlap at --measure-bond (the MPO energy, as production);
  self_g      <phi|R_g phi> / <phi|phi> (exact, determinants): how far each walker is from symmetric.

Then the report (also --combine of the value files of jobs that computed different --operations):
  1. the walkers' own symmetry |self_g|;
  2. how large the images' overlaps are next to the walker's, |v_g / v_E| at each bond;
  3. how well each image converts: v_g(b) / v_g(reference bond), median, 10-90 % range and sign flips, E next to the
     images (the propagation bond 16 is what the walk's importance function and constraint use);
  4. for every symmetric combination of --operations (the 1D irreps of C4v restricted to them: + and - for {E,
     sigma_d}, A1 A2 B1 B2 for all eight), O_S / O_E at each bond: the share of walkers with O_S / O_E < 0 (on the other
     side of the symmetric trial's node: its constraint would remove them) and with |O_S / O_E - 1| large, and the
     sign flips of O_S between the propagation and the reference bond against O_E's own;
  5. the local energies at --measure-bond: E_E against E_S, plain population means (the block's outlier rule: farther
     than 20 from the median replaced by it) with the paired difference, and reweighted by r = O(m) / O_E(prop): the
     population was sampled with T's importance function and constraint, so these show the size of the effect, they
     are not a symmetric CPMC run;
  6. how much each operation matters: E_S - E_E split exactly by image, sum over g != E of
     chi(g) <T|R_g phi> (E_g - E_E) / O_S per walker (means over the walkers both energies keep), and the median weight
     |chi(g) <T|R_g phi> / O_S| of each image in the symmetric overlap; and points 4-6 again for every smaller subgroup
     of the operations measured (each involution g alone as {E, g} with both signs, {E, C2, sigma_x, sigma_y},
     {E, C2, sigma_d, sigma_d'}, {E, C4, C2, C4^3}), with the subgroup's own sign characters (chi(C2) = -1 included:
     the restrictions of C4v's 2D irrep). If the operations are not a group (some jobs missing) only their subgroups
     are reported. A summary per combination closes the report (all populations together).

Outputs: <--out>_values.npz (every value, the walkers' indices and counts; load_values reads it), rewritten after every
stage (per operation: the bonds up to --measure-bond, the local energies, then the larger bonds), so a job stopped by
its time limit keeps what it finished; --combine reports the operations with local energies on the bonds they all
have. And <--out>_report.json. Real trials only (the dense walker legs and the MPO energy are real-only). One H100:

    sbatch -J sym_probe -o "slurm/%x-%j.out" --gpus-per-task=h100:1 --cpus-per-task=3 --mem=180G --time=06:00:00 \\
        --export=ALL,TARGET=walker_symmetry_probe.py,TROT_TRIAL_GEMM=cublas,TROT_PROP_GEMM=cublas run_mps_gpu.sh \\
        --walkers <run>/walkers_block0060.npz <run>/walkers_block0100.npz \\
        --trial-file <trials>/dmrg_chi2048_block2.npz --side 8 --operations E sigma_d --out <dir>/sigma_d
"""

from trot.config import configure_once

configure_once()  # float64

import argparse
import itertools
import json
import math
import os
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from trot.gmps import dense_conversion as dc
from trot.gmps import engine
from trot.gmps.det_cpmc_8x8 import image_orbitals
from trot.gmps.ex_6x6_doped_diag import U, default_rotation, hubbard_h1, load_trial
from trot.gmps.trial_point_group import OPERATIONS, check_group, chi, compose, point_group
from trot.gmps.utils import make_orbital_plan
from trot.ham.hubbard import HamHubbard
from trot.meas.mps import build_mps_meas_ctx
from trot.trial.mps import make_dense_walker_plan, natural_orbitals

ONE_D = ("A1", "A2", "B1", "B2")
CLIP = 20.0  # the block's outlier rule: |E_L - E_ref| > sqrt(2 / dt) = 20 at dt 0.005


def key_name(op):
    """A file-safe name of an operation (sigma_d' -> sigma_dp, C4^3 -> C43)."""
    return op.replace("'", "p").replace("^", "")


# ---------------------------------------------------------------- the group

def combinations(operations):
    """[(label, {op: chi})]: the 1D irreps of C4v restricted to `operations` (which must contain E and be closed under
    composition), irreps with the same restriction merged ("A1/B2" and "A2/B1" for {E, sigma_d})."""
    if "E" not in operations:
        raise SystemExit("the operations must include E")
    perms = point_group(3)
    keys = {tuple(perms[g]) for g in operations}
    for g in operations:
        for h in operations:
            if tuple(compose(perms[g], perms[h])) not in keys:
                raise SystemExit(f"the operations {list(operations)} are not a group: {g} after {h} is missing")
    merged = {}
    for irrep in ONE_D:
        chars = tuple(chi(irrep, g) for g in operations)
        merged.setdefault(chars, []).append(irrep)
    return [("/".join(names), dict(zip(operations, chars))) for chars, names in merged.items()]


def ordered(operations):
    return [g for g in OPERATIONS if g in operations]


def is_group(operations):
    """Whether `operations` contain E and are closed under composition."""
    perms = point_group(3)
    keys = {tuple(perms[g]) for g in operations}
    return "E" in operations and all(tuple(compose(perms[g], perms[h])) in keys for g in operations for h in operations)


def subgroups(operations):
    """[(name, ops)]: the subgroups of `operations` with two or more elements, the whole set left out, smallest first
    ("{E, sigma_d}", ["E", "sigma_d"])."""
    ops = ordered(operations)
    if "E" not in ops:
        return []
    rest = [g for g in ops if g != "E"]
    out = []
    for size in range(1, len(rest)):
        for chosen in itertools.combinations(rest, size):
            group = ["E", *chosen]
            if is_group(group):
                out.append(("{" + ", ".join(group) + "}", group))
    return out


def sign_characters(group):
    """[(label, {op: +-1})]: the real one-dimensional characters of a group of operations (the homomorphisms to +-1,
    chi(E) = 1), labelled by their signs ("C2+ sigma_x- sigma_y-")."""
    perms = point_group(3)
    name = {tuple(perms[g]): g for g in group}
    rest = [g for g in group if g != "E"]
    out = []
    for signs in itertools.product((1, -1), repeat=len(rest)):
        chars = {"E": 1, **dict(zip(rest, signs))}
        if all(chars[name[tuple(compose(perms[g], perms[h]))]] == chars[g] * chars[h] for g in group for h in group):
            out.append((" ".join(f"{g}{'+' if chars[g] > 0 else '-'}" for g in rest), chars))
    return out


# ---------------------------------------------------------------- the walkers

def load_population(path, limit=0):
    """(up, dn, index, counts, meta): the distinct walkers of a saved population in their first order of appearance,
    their indices in the file and how many times each occurs (population control's copies), at most `limit` (0: all)."""
    with np.load(path) as z:
        up, dn = np.real(np.asarray(z["up"])), np.real(np.asarray(z["dn"]))
        meta = dict(file=str(path), walkers=int(len(up)),
                    block=int(z["block"]) if "block" in z.files else -1,
                    energy=float(z["energy"]) if "energy" in z.files else float("nan"))
    flat = np.concatenate([up.reshape(len(up), -1), dn.reshape(len(dn), -1)], axis=1)
    _, first, counts = np.unique(flat, axis=0, return_index=True, return_counts=True)
    order = np.argsort(first)
    index, counts = first[order], counts[order]
    if limit:
        index, counts = index[:limit], counts[:limit]
    meta["distinct"] = int(len(index))
    return up[index], dn[index], index, counts, meta


def images(up, dn, perm):
    """The walkers R_g phi, (n, sites, N) each: every walker's orbital rows permuted as image_orbitals permutes one
    determinant's (the content of site i moves to perm[i])."""
    inverse = np.empty_like(perm)
    inverse[perm] = np.arange(len(perm))
    return up[:, inverse], dn[:, inverse]


def self_overlaps(up, dn, perm):
    """<phi|R_g phi> / <phi|phi> of every walker: det(Q^T R_g Q) per spin with Q the orthonormalised orbitals."""
    qa, qb = (np.linalg.qr(C)[0] for C in (up, dn))
    ia, ib = images(qa, qb, perm)
    return np.linalg.det(np.einsum("wia,wib->wab", qa, ia)) * np.linalg.det(np.einsum("wia,wib->wab", qb, ib))


def chunk_of(bond, budget):
    """Walkers per chunk at a walker bond: the largest power of two <= budget / bond^2, between 1 and 16."""
    size = max(1, int(budget) // int(bond) ** 2)
    return int(min(16, 2 ** int(math.floor(math.log2(size)))))


def padded(x, n):
    """x with its first entry repeated to n rows (the shapes of every file the same: one compile)."""
    return np.concatenate([x, np.repeat(x[:1], n - len(x), axis=0)]) if n > len(x) else x


def batched(kernel, n_chunks):
    """kernel(ca, cb, data) over a padded walker batch in n_chunks sequential chunks, jitted."""
    return jax.jit(lambda a, c, d: engine.chunked(lambda x, y: kernel(x, y, d), n_chunks, a, c))


# ---------------------------------------------------------------- the measurements

def measure_operation(op, perm, populations, trial, ham, reference, orbital_plans, bonds, measure_bond, budget,
                      energy_chunk, log, checkpoint=lambda out: None):
    """{tag: {"ov": {bond: v_g}, "E": E_g, "ovm": overlaps of the energy}} of one operation on every population. The
    stages run as the bonds up to the measurement bond, the local energies, then the larger bonds (the most expensive
    last), and checkpoint(out) is called after each with what is done so far."""
    Ra, Rb = image_orbitals(*reference, perm)
    if orbital_plans is None:
        orbital_plans = tuple(make_orbital_plan(R, "rank_exact", 1.0e-10) for R in (Ra, Rb))
    plans = {b: make_dense_walker_plan(Ra, Rb, orbital_plans, dc.DenseSpec(int(b)), walker_qr="auto") for b in bonds}
    start = time.perf_counter()
    ctx_m = build_mps_meas_ctx(ham, trial, plan=plans[measure_bond], kernel="mpo")
    log(f"{op}: measurement context at bond {measure_bond} ({time.perf_counter() - start:.0f} s; <T|H|T> "
        f"{ctx_m.trial_energy:.6f})")
    n_pad = max(len(p["up"]) for p in populations.values())
    sizes = [chunk_of(b, budget) for b in bonds] + [int(energy_chunk)]
    step = max(sizes)
    n_pad = -(-n_pad // step) * step
    images_of = {tag: tuple(jnp.asarray(padded(x, n_pad)) for x in images(p["up"], p["dn"], perm))
                 for tag, p in populations.items()}
    out = {tag: {"ov": {}} for tag in populations}
    stages = [b for b in bonds if b <= measure_bond] + ["energy"] + [b for b in bonds if b > measure_bond]
    for stage in stages:
        if stage == "energy":
            data = ctx_m.data()
            n_chunks = n_pad // int(energy_chunk)
            energies = batched(ctx_m.kernels.energies_overlaps, n_chunks)
            for i, (tag, (ia, ib)) in enumerate(images_of.items()):
                start = time.perf_counter()
                e, o = (np.asarray(x)[:len(populations[tag]["up"])]
                        for x in jax.block_until_ready(energies(ia, ib, data)))
                out[tag]["E"], out[tag]["ovm"] = e, o
                log(f"{op}: local energies at bond {measure_bond} of {tag}: {time.perf_counter() - start:.0f} s"
                    f"{' (compile included)' if i == 0 else ''}; overlaps as the bond-{measure_bond} pass: largest "
                    f"relative difference "
                    f"{np.max(np.abs(o - out[tag]['ov'][measure_bond]) / np.maximum(np.abs(o), 1e-300)):.1e}")
            checkpoint(out)
            continue
        b = stage
        ctx = ctx_m if b == measure_bond else build_mps_meas_ctx(ham, trial, plan=plans[b], kernel="mpo",
                                                                    measure_plan=plans[measure_bond],
                                                                    measure_ctx=ctx_m)
        data = ctx.data()
        n_chunks = n_pad // chunk_of(b, budget)
        overlaps = batched(ctx.kernels.overlaps, n_chunks)
        for i, (tag, (ia, ib)) in enumerate(images_of.items()):
            start = time.perf_counter()
            values = np.asarray(jax.block_until_ready(overlaps(ia, ib, data)))[:len(populations[tag]["up"])]
            out[tag]["ov"][b] = values
            log(f"{op}: overlaps at bond {b} of {tag} ({len(values)} walkers, {n_chunks} chunks): "
                f"{time.perf_counter() - start:.0f} s{' (compile included)' if i == 0 else ''}")
        if b != measure_bond:
            del ctx
        checkpoint(out)
    stats = jax.devices()[0].memory_stats() or {}
    if stats:
        log(f"{op}: device peak {stats.get('peak_bytes_in_use', 0) / 2 ** 30:.1f} GiB")
    return out


# ---------------------------------------------------------------- values files

def save_values(path, values):
    """Everything measured so far (written after every stage, so a job stopped by its time limit keeps it); meta
    "measured": per operation its bonds and whether its local energies are in."""
    arrays, measured = {}, {}
    for tag in values["tags"]:
        rec = values[tag]
        arrays[f"{tag}__index"], arrays[f"{tag}__counts"] = rec["index"], rec["counts"]
        for g in rec["self"]:
            arrays[f"{tag}__self__{key_name(g)}"] = rec["self"][g]
        for g, by_bond in rec["ov"].items():
            for b, v in by_bond.items():
                arrays[f"{tag}__ov__{key_name(g)}__{b}"] = v
            measured[g] = dict(bonds=sorted(int(b) for b in by_bond), energy=g in rec["E"])
        for g in rec["E"]:
            arrays[f"{tag}__E__{key_name(g)}"] = rec["E"][g]
            arrays[f"{tag}__ovm__{key_name(g)}"] = rec["ovm"][g]
    meta = {k: values[k] for k in ("tags", "bonds", "measure_bond", "trial_file", "rotation", "meta")}
    meta["operations"], meta["measured"] = ordered(measured), measured
    np.savez(path, meta=json.dumps(meta), **arrays)


def load_values(*paths, log=print):
    """The values of one or more files (jobs with the same walkers, different operations), merged: {"tags",
    "operations", "bonds", "measure_bond", "meta", tag: {"index", "counts", "self": {g}, "E": {g}, "ovm": {g}, "ov":
    {g: {bond}}}}. Operations without local energies (a job stopped early) are left out, and the bonds are those
    measured for every operation kept. An operation in several files is taken from the last one. Files written before
    2026-12-08 evening (no meta "measured") hold every bond and the energies of each of their operations."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:  # a job that stopped before its first stage wrote nothing
        log(f"left out, no values file: {', '.join(missing)}")
    paths = [p for p in paths if Path(p).exists()]
    if not paths:
        raise SystemExit("none of the values files exists")
    have, first = {}, None
    for path in paths:
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            arrays = {k: np.asarray(z[k]) for k in z.files if k != "meta"}
        if first is None:
            first = meta
        for k in ("tags", "measure_bond", "trial_file", "rotation"):
            if meta[k] != first[k]:
                raise SystemExit(f"{path}: another {k} ({meta[k]} against {first[k]})")
        measured = meta.get("measured") or {g: dict(bonds=meta["bonds"], energy=True) for g in meta["operations"]}
        for g, m in measured.items():
            have[g] = (path, arrays, sorted(int(b) for b in m["bonds"]), bool(m["energy"]))
    dropped = ordered([g for g, h in have.items() if not h[3]])
    operations = ordered([g for g, h in have.items() if h[3]])
    if dropped:
        log(f"left out, no local energies yet: {', '.join(dropped)}")
    bonds = sorted(set.intersection(*(set(have[g][2]) for g in operations))) if operations else []
    every = sorted(set().union(*(set(h[2]) for h in have.values()))) if have else []
    if bonds != every:
        log(f"bonds measured for every operation kept: {bonds} (of {every})")
    values = dict(tags=first["tags"], operations=operations, bonds=bonds, measure_bond=int(first["measure_bond"]),
                  trial_file=first["trial_file"], rotation=first["rotation"], meta=first["meta"])
    for tag in values["tags"]:
        rec = None
        for g in operations:
            path, arrays, _, _ = have[g]
            index, counts = arrays[f"{tag}__index"], arrays[f"{tag}__counts"]
            if rec is None:
                rec = dict(index=index, counts=counts, self={}, E={}, ovm={}, ov={})
            elif not (np.array_equal(rec["index"], index) and np.array_equal(rec["counts"], counts)):
                raise SystemExit(f"{path}: other walkers in {tag}")
            name = key_name(g)
            rec["self"][g] = arrays[f"{tag}__self__{name}"]
            rec["E"][g], rec["ovm"][g] = arrays[f"{tag}__E__{name}"], arrays[f"{tag}__ovm__{name}"]
            rec["ov"][g] = {b: arrays[f"{tag}__ov__{name}__{b}"] for b in bonds}
        values[tag] = rec
    return values


# ---------------------------------------------------------------- the report

def symmetric(rec, chars, bond):
    """(O_S, O_S / O_E) at a walker bond: O_S = sum_g chi(g) <T|R_g phi>."""
    o = sum(c * rec["ov"][g][bond] for g, c in chars.items())
    return o, o / rec["ov"]["E"][bond]


def symmetric_energy(rec, chars):
    """(E_S, O_S) at the measurement bond: sum_g chi(g) <T|H|R_g phi> / sum_g chi(g) <T|R_g phi>."""
    numerator = sum(c * rec["E"][g] * rec["ovm"][g] for g, c in chars.items())
    overlap = sum(c * rec["ovm"][g] for g, c in chars.items())
    return numerator / overlap, overlap


def _pop(x, counts):
    return np.repeat(np.asarray(x, dtype=float), np.asarray(counts, dtype=int))


def _share(mask):
    return float(np.mean(mask)) if np.size(mask) else float("nan")


def _quantiles(x, qs=(10, 50, 90)):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, q)) if len(x) else float("nan") for q in qs]


def _kept(e):
    """The walkers the block's outlier rule keeps: finite and within CLIP of the median."""
    finite = np.isfinite(e)
    median = float(np.median(e[finite])) if finite.any() else 0.0
    return finite & (np.abs(np.where(finite, e, median) - median) <= CLIP)


def _clipped(e):
    """The block's outlier rule against the median: (values, how many replaced)."""
    finite = np.isfinite(e)
    median = float(np.median(e[finite])) if finite.any() else float("nan")
    bad = ~_kept(e)
    return np.where(bad, median, e), int(bad.sum())


def _weighted(e, w):
    total = float(np.sum(w))
    return float(np.sum(w * e) / total) if total != 0 else float("nan")


def report_population(rec, operations, bonds, measure_bond, prop_bond, combos, log, subs=()):
    counts = rec["counts"]
    ref = max(bonds)
    images_ = [g for g in operations if g != "E"]
    out = dict(walkers=int(np.sum(counts)), distinct=int(len(counts)), self={}, ratio={}, conversion={}, combos={})
    for g in images_:
        s = np.abs(_pop(rec["self"][g], counts))
        out["self"][g] = dict(median=float(np.median(s)), q90=float(np.percentile(s, 90)), max=float(s.max()))
        log(f"  |<phi|R_g phi>| {g}: median {out['self'][g]['median']:.2e}, 90 % {out['self'][g]['q90']:.2e}, max "
            f"{out['self'][g]['max']:.2e}")
    for g in images_:
        out["ratio"][g] = {}
        parts = []
        for b in bonds:
            r = np.abs(_pop(rec["ov"][g][b] / rec["ov"]["E"][b], counts))
            out["ratio"][g][b] = dict(median=float(np.median(r)), q90=float(np.percentile(r, 90)), max=float(r.max()),
                                      above_0_1=_share(r > 0.1), above_1=_share(r > 1.0))
            d = out["ratio"][g][b]
            parts.append(f"b{b} {d['median']:.2e} / {d['q90']:.2e} / {d['max']:.2e} ({100 * d['above_0_1']:.1f} % > "
                         f"0.1, {100 * d['above_1']:.1f} % > 1)")
        log(f"  |<T|R_g phi> / <T|phi>| {g} (median / 90 % / max): " + "; ".join(parts))
    for g in operations:
        out["conversion"][g] = {}
        parts = []
        for b in bonds:
            if b == ref:
                continue
            a = _pop(rec["ov"][g][b] / rec["ov"][g][ref], counts)
            lo, mid, hi = _quantiles(np.abs(a))
            out["conversion"][g][b] = dict(q10=lo, median=mid, q90=hi, flips=_share(a < 0))
            parts.append(f"b{b} {mid:.3f} [{lo:.3f}, {hi:.3f}] flips {100 * _share(a < 0):.1f} %")
        log(f"  <T|R_g phi>(b) / (b{ref}) {g}, |ratio| median [10 %, 90 %]: " + "; ".join(parts))
    for label, chars in combos:
        out["combos"][label] = _combination(rec, label, chars, bonds, measure_bond, prop_bond, log)
    out["subgroups"] = {}
    for label, chars in subs:
        out["subgroups"][label] = _combination(rec, label, chars, bonds, measure_bond, prop_bond, log)
    return out


def _combination(rec, label, chars, bonds, measure_bond, prop_bond, log):
    """Points 4-6 of the docstring for one symmetric combination (chars: {op: chi})."""
    counts, ref = rec["counts"], max(bonds)
    e_plain, n_e = _clipped(_pop(rec["E"]["E"], counts))
    r_e = _pop(rec["ovm"]["E"] / rec["ov"]["E"][prop_bond], counts)
    c = dict(chars={g: int(v) for g, v in chars.items()}, bonds={})
    parts = []
    for b in bonds:
        o_s, rel = symmetric(rec, chars, b)
        rel = _pop(rel, counts)
        c["bonds"][b] = dict(negative=_share(rel < 0), off_0_1=_share(np.abs(rel - 1) > 0.1),
                             off_0_5=_share(np.abs(rel - 1) > 0.5), median_dev=float(np.median(np.abs(rel - 1))))
        d = c["bonds"][b]
        parts.append(f"b{b} {100 * d['negative']:.2f} % < 0, {100 * d['off_0_1']:.1f} % off > 0.1, "
                     f"{100 * d['off_0_5']:.1f} % > 0.5")
    o_prop, _ = symmetric(rec, chars, prop_bond)
    o_ref, _ = symmetric(rec, chars, ref)
    c["flips_S"] = _share(_pop(o_prop * o_ref, counts) < 0)
    c["flips_E"] = _share(_pop(rec["ov"]["E"][prop_bond] * rec["ov"]["E"][ref], counts) < 0)
    e_s, o_m = symmetric_energy(rec, chars)
    e_s_plain, n_s = _clipped(_pop(e_s, counts))
    diff = e_s_plain - e_plain
    r_s = _pop(o_m / rec["ov"]["E"][prop_bond], counts)
    c["energy"] = dict(E_plain=float(np.mean(e_plain)), S_plain=float(np.mean(e_s_plain)),
                       diff=float(np.mean(diff)), diff_err=float(np.std(diff) / math.sqrt(max(len(counts), 1))),
                       E_rw=_weighted(e_plain, r_e), S_rw=_weighted(e_s_plain, r_s), negative_rw=_share(r_s < 0),
                       replaced_E=n_e, replaced_S=n_s)
    # the shift split by image: E_S - E_E = sum_g chi(g) O_g (E_g - E_E) / O_S per walker (the E term is zero)
    images_ = [g for g in chars if g != "E"]
    terms = {g: _pop(chars[g] * rec["ovm"][g] * (rec["E"][g] - rec["E"]["E"]) / o_m, counts) for g in images_}
    keep = _kept(_pop(e_s, counts)) & _kept(_pop(rec["E"]["E"], counts))
    for t in terms.values():
        keep &= np.isfinite(t)
    n_keep = int(keep.sum())
    error = lambda x: float(np.std(x) / math.sqrt(max(len(counts), 1))) if len(x) else float("nan")
    c["by_image"] = {g: dict(shift=float(np.mean(t[keep])) if n_keep else float("nan"), error=error(t[keep]),
                             weight=float(np.median(np.abs(_pop(chars[g] * rec["ovm"][g] / o_m, counts)))))
                     for g, t in terms.items()}
    c["by_image_kept"] = n_keep
    c["by_image_sum"] = float(sum(d["shift"] for d in c["by_image"].values()))
    d = c["energy"]
    log(f"  {label} (" + ", ".join(f"{g} {v:+d}" for g, v in chars.items()) + "): O_S / O_E " + "; ".join(parts))
    log(f"    sign of O_S flips between bond {prop_bond} and {ref}: {100 * c['flips_S']:.2f} % (O_E: "
        f"{100 * c['flips_E']:.2f} %)")
    log(f"    local energy at bond {measure_bond}: E_T {d['E_plain']:.4f}, E_S {d['S_plain']:.4f}, E_S - E_T "
        f"{d['diff']:+.4f} +- {d['diff_err']:.4f} (plain, {n_e} / {n_s} replaced); reweighted by O(m) / "
        f"O_E({prop_bond}): E_T {d['E_rw']:.4f}, E_S {d['S_rw']:.4f} ({100 * d['negative_rw']:.2f} % negative r)")
    log(f"    E_S - E_T by image ({n_keep} walkers kept; sum {c['by_image_sum']:+.4f}): "
        + "; ".join(f"{g} {v['shift']:+.4f} +- {v['error']:.4f} (weight in O_S {v['weight']:.2e})"
                    for g, v in c["by_image"].items()))
    return c


def summary(pop, prop_bond, log):
    """One line per combination (main, then subgroups): the energy shift, the node share at the propagation bond and
    the shift by image."""
    log(f"== summary: E_S - E_T (plain) | O_S / O_E < 0 at bond {prop_bond} | E_S - E_T by image")
    for kind in ("combos", "subgroups"):
        for label, c in pop.get(kind, {}).items():
            e = c["energy"]
            images_ = ", ".join(f"{g} {v['shift']:+.4f}" for g, v in c["by_image"].items())
            log(f"  {label:<44s} {e['diff']:+.4f} +- {e['diff_err']:.4f} | "
                f"{100 * c['bonds'][prop_bond]['negative']:6.2f} % | {images_}")


def report(values, prop_bond, log=print):
    operations, bonds, measure_bond = values["operations"], values["bonds"], values["measure_bond"]
    if "E" not in operations:
        raise SystemExit("the report needs E among the operations (--combine the E job's values)")
    if prop_bond not in bonds:
        raise SystemExit(f"--prop-bond {prop_bond} is not one of the bonds {bonds}")
    group = is_group(operations)
    combos = combinations(operations) if group else []
    subs = [(f"{name} {label}", chars) for name, ops in subgroups(operations) for label, chars in sign_characters(ops)]
    if not combos and not subs:
        raise SystemExit(f"the operations {operations} contain no group with an image: nothing to combine")
    log(f"trial {values['trial_file']} (rotation {values['rotation']:g}); operations {', '.join(operations)}; bonds "
        f"{bonds} (reference {max(bonds)}, propagation {prop_bond}); energies at {measure_bond}; combinations "
        + (", ".join(label for label, _ in combos) if group else "none (the operations are not a group: only their "
           "subgroups)") + f"; subgroup combinations {len(subs)}")
    out = dict(operations=operations, bonds=bonds, measure_bond=measure_bond, prop_bond=prop_bond,
               combinations={label: {g: int(v) for g, v in chars.items()} for label, chars in combos},
               subgroups={label: {g: int(v) for g, v in chars.items()} for label, chars in subs}, populations={})
    pooled = None
    for tag in values["tags"]:
        meta = values["meta"][tag]
        log(f"== {tag} ({Path(meta['file']).name}): {meta['walkers']} walkers, {meta['distinct']} distinct; the "
            f"block's energy {meta['energy']:.4f}")
        out["populations"][tag] = report_population(values[tag], operations, bonds, measure_bond, prop_bond, combos,
                                                    log, subs)
        rec = values[tag]
        if pooled is None:
            pooled = {k: (np.array(v) if k in ("index", "counts") else {g: (dict(x) if isinstance(x, dict) else x)
                                                                          for g, x in v.items()})
                      for k, v in rec.items()}
            continue
        pooled["counts"] = np.concatenate([pooled["counts"], rec["counts"]])
        for part in ("self", "E", "ovm"):
            for g in operations:
                pooled[part][g] = np.concatenate([pooled[part][g], rec[part][g]])
        for g in operations:
            for b in bonds:
                pooled["ov"][g][b] = np.concatenate([pooled["ov"][g][b], rec["ov"][g][b]])
    if len(values["tags"]) > 1:
        log(f"== all {len(values['tags'])} populations together")
        out["pooled"] = report_population(pooled, operations, bonds, measure_bond, prop_bond, combos, log, subs)
    summary(out.get("pooled") or out["populations"][values["tags"][-1]], prop_bond, log)
    return out


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--walkers", type=Path, nargs="+", default=[], help="saved populations (walkers_block*.npz)")
    p.add_argument("--trial-file", type=Path, default=None)
    p.add_argument("--side", type=int, default=8)
    p.add_argument("--rotation", type=float, default=None,
                   help="the trial's spin rotation about y (default: ex_6x6_doped_diag.default_rotation: 90 for an SZ "
                        "trial, 0 for a singlet)")
    p.add_argument("--operations", nargs="+", default=["E", "sigma_d"],
                   help=f"the images this job measures, of {', '.join(OPERATIONS)}, or all (the report needs E and a "
                        "group: --combine the files of split jobs)")
    p.add_argument("--bonds", type=int, nargs="+", default=[16, 32, 64, 128],
                   help="walker bonds of the overlaps (the largest is the reference)")
    p.add_argument("--measure-bond", type=int, default=64, help="walker bond of the local energies (one of --bonds)")
    p.add_argument("--prop-bond", type=int, default=0,
                   help="the walk's own bond (its importance function): default the smallest bond measured")
    p.add_argument("--plan-file", default="auto",
                   help="the run's walker_plan.pkl for E (auto: next to the first walkers file if there; none: the "
                        "gates frozen on the trial's natural determinant as make_walker_plan does)")
    p.add_argument("--max-walkers", type=int, default=0, help="distinct walkers per population (0: all)")
    p.add_argument("--chunk-budget", type=int, default=4096,
                   help="walkers per overlap chunk: the largest power of two <= this / bond^2, at most 16")
    p.add_argument("--energy-chunk", type=int, default=1, help="walkers per local-energy chunk (a power of two <= 16)")
    p.add_argument("--combine", type=Path, nargs="+", default=[],
                   help="no measurement: merge these value files (one per job) and write the report")
    p.add_argument("--out", type=Path, required=True, help="prefix of <out>_values.npz and <out>_report.json")
    args = p.parse_args(argv)
    if "all" in args.operations:
        args.operations = list(OPERATIONS)
    unknown = set(args.operations) - set(OPERATIONS)
    if unknown:
        p.error(f"unknown operations {sorted(unknown)}")
    args.operations = ordered(args.operations)
    args.bonds = sorted(set(args.bonds))
    if args.combine:  # the bonds, the operations and the measurement bond come from the files
        return args
    if not args.walkers or args.trial_file is None:
        p.error("--walkers and --trial-file are needed (or --combine)")
    if args.measure_bond not in args.bonds:
        p.error("--measure-bond must be one of --bonds")
    if args.prop_bond and args.prop_bond not in args.bonds:
        p.error("--prop-bond must be one of --bonds")
    if args.energy_chunk < 1 or args.energy_chunk > 16 or args.energy_chunk & (args.energy_chunk - 1):
        p.error("--energy-chunk must be a power of two <= 16")
    return args


def main(argv=None):
    args = parse_args(argv)
    clock = time.perf_counter
    start = clock()

    def log(text):
        print(f"[{clock() - start:7.0f} s] {text}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.combine:
        values = load_values(*args.combine)
    else:
        jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/trot_jax_compile"))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
        h1 = hubbard_h1(args.side)
        perms = point_group(args.side)
        check_group(perms, h1)
        rotation = default_rotation(args.trial_file) if args.rotation is None else args.rotation
        trial, _, nelec = load_trial(args.trial_file, rotation, h1=h1, with_htrial=False)
        ham = HamHubbard(jnp.asarray(h1), U)
        log(f"trial {args.trial_file}, rotation {rotation:g}, nelec {nelec}; device {jax.devices()[0].device_kind}; "
            f"TROT_TRIAL_GEMM={os.environ.get('TROT_TRIAL_GEMM', 'default')}, TROT_PROP_GEMM="
            f"{os.environ.get('TROT_PROP_GEMM', 'default')}")
        plan_file = args.plan_file
        if plan_file == "auto":
            candidate = args.walkers[0].parent / "walker_plan.pkl"
            plan_file = str(candidate) if candidate.exists() else "none"
        if plan_file != "none":
            with open(plan_file, "rb") as handle:
                saved = pickle.load(handle)
            reference = tuple(np.asarray(R) for R in saved["reference"])
            e_plans = tuple(saved["orbital_plans"])
            log(f"E's gates: the run's own plan {plan_file}; the images' frozen on the image of its reference")
        else:
            rdm1 = np.asarray(trial.rdm1)
            reference = tuple(natural_orbitals(rdm1[s], nelec[s])[0] for s in (0, 1))
            e_plans = None
            log("gates frozen on the trial's natural determinant (and its images)")
        populations, meta, tags = {}, {}, []
        for path in args.walkers:
            up, dn, index, counts, info = load_population(path, args.max_walkers)
            tag = f"block{info['block']:04d}" if info["block"] >= 0 else path.stem
            if tag in populations:
                tag = f"{tag}_{len(tags)}"
            populations[tag] = dict(up=up, dn=dn, index=index, counts=counts)
            meta[tag] = info
            tags.append(tag)
            log(f"{tag}: {path} ({info['walkers']} walkers, {info['distinct']} distinct measured; block energy "
                f"{info['energy']:.4f})")
        values = dict(tags=tags, operations=args.operations, bonds=args.bonds, measure_bond=args.measure_bond,
                      trial_file=str(args.trial_file), rotation=float(rotation), meta=meta)
        for tag in tags:
            p = populations[tag]
            values[tag] = dict(index=p["index"], counts=p["counts"], self={}, E={}, ovm={}, ov={})
        for op in args.operations:
            for tag in tags:
                p = populations[tag]
                values[tag]["self"][op] = self_overlaps(p["up"], p["dn"], perms[op])

            def checkpoint(out, op=op):  # after every stage: a job stopped by its time limit keeps what it did
                for tag in tags:
                    rec = values[tag]
                    rec["ov"][op] = dict(out[tag]["ov"])
                    if "E" in out[tag]:
                        rec["E"][op], rec["ovm"][op] = out[tag]["E"], out[tag]["ovm"]
                save_values(f"{args.out}_values.npz", values)

            measure_operation(op, perms[op], populations, trial, ham, reference, e_plans if op == "E" else None,
                              args.bonds, args.measure_bond, args.chunk_budget, args.energy_chunk, log, checkpoint)
            log(f"{op} done; values written to {args.out}_values.npz")
    if ("E" in values["operations"] and len(values["operations"]) > 1) or args.combine:
        result = report(values, args.prop_bond or min(values["bonds"]), log)
        Path(f"{args.out}_report.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
        log(f"wrote {args.out}_report.json")
    else:
        log("no report: it needs E and at least one image (--combine the value files of the split jobs)")


if __name__ == "__main__":
    main()
