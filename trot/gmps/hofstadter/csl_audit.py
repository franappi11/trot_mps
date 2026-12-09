"""Paired production-overlap audit on saved complex determinant walkers.

Uses the real production MPS overlap kernels and fixed orbital plans. Reads
trial_files NPZ and explicit walker NPZ/parts paths; never searches data trees.
Both HS candidates and a kinetic half step are evaluated on identical walkers
for every bond and trial. This recomputes endpoints, not cached field-sweep
environments; existing test_complex_mps tests cover the cached sweep itself.

The highest requested GMPS bond is a numerical reference, not assumed exact.
An exact uncapped reference is allowed only for <=12 sites. No simulation jobs
are submitted by this tool.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from trot.gmps.hofstadter.csl_benchmark import hs_rows, ratio_metrics, write_json
from trot.gmps.trial_files import read_trial_file


def load_walkers(path, *, snapshot=-1, limit=4):
    """Load only requested walkers from .parts memmaps; retain complex128 data.

    NPZ members must be decompressed whole by NumPy. Prefer .parts for large
    trajectories, or supply a compact single-population NPZ.
    """
    path = Path(path)
    metadata = {}
    if path.is_dir():
        progress = json.loads((path / "progress.json").read_text())
        count = int(progress["snapshots"])
        index = snapshot if snapshot >= 0 else count + snapshot
        if not 0 <= index < count:
            raise ValueError("snapshot is outside the completed .parts snapshots")
        arrays = [np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                  for name in ("up", "dn")]
        up, dn = (np.array(a[index, :limit], dtype=complex) for a in arrays)
    else:
        with np.load(path, allow_pickle=False) as data:
            values = []
            for name in ("up", "dn"):
                a = data[name]
                if a.ndim == 4:
                    a = a[snapshot]
                elif a.ndim != 3:
                    raise ValueError("walker arrays must have shape (walkers,sites,electrons), optionally snapshots first")
                values.append(np.array(a[:limit], dtype=complex))
            up, dn = values
            metadata = {key: np.asarray(data[key]) for key in
                        ("h1", "u", "nelec", "reference_up", "reference_dn") if key in data}
    if up.ndim != 3 or dn.ndim != 3 or up.shape[:2] != dn.shape[:2] or len(up) == 0:
        raise ValueError("inconsistent or empty up/dn walker arrays")
    if not np.isfinite(up).all() or not np.isfinite(dn).all():
        raise ValueError("snapshot contains nonfinite walkers")
    for array in (up, dn):
        gram = np.swapaxes(array.conj(), -1, -2) @ array
        if np.min(np.linalg.eigvalsh(gram)) <= 1e-13 * np.max(np.linalg.eigvalsh(gram)):
            raise ValueError("snapshot has rank-deficient occupied orbitals")
    # Orbital subspace is what matters; normalize without discarding complex phases.
    return (np.linalg.qr(up)[0], np.linalg.qr(dn)[0]), metadata


def validate_model(trial, walkers, metadata):
    up, dn = walkers
    n = trial["h1"].shape[-1]
    if up.shape[1:] != (n, trial["nelec"][0]) or dn.shape[1:] != (n, trial["nelec"][1]):
        raise ValueError("walkers and trial have different dimensions/filling")
    for key in ("h1", "u", "nelec"):
        if key in metadata and not np.allclose(metadata[key], trial[key], atol=1e-12, rtol=0):
            raise ValueError(f"walker snapshot and trial have different {key}")


def evaluator(trial_file, reference, chi, mode):
    """One compiled fixed production plan; no DMRG or host approximation."""
    import jax
    import jax.numpy as jnp
    from trot.gmps import engine
    from trot.trial.mps import conj_sites, make_mps_trial, make_walker_plan_from_reference

    trial = make_mps_trial(trial_file["tensors"], trial_file["charges"], nelec=trial_file["nelec"],
                           rdm1=trial_file["rdm1"])
    plan = make_walker_plan_from_reference(*reference, orbital_plan=mode, walker_channel_chi=chi)
    kernels = engine.kernels_for(plan, trial.charges, energy=None)
    data = engine.DeviceData(engine.plan_blocks(conj_sites(trial.tensors), kernels.overlap_plan), (), (), None, None)
    evaluate = jax.jit(lambda a, b: kernels.overlaps(a, b, data))

    def overlap(up, dn):
        return np.asarray(evaluate(jnp.asarray(up), jnp.asarray(dn)))
    return overlap


def proposal_endpoints(walkers, h1, u, dt, channel, sites):
    """Fixed independent proposals from each snapshot walker (not a sampled path)."""
    up, dn = walkers
    h = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    k = tuple(expm(-dt * a / 2) for a in h)
    hs = hs_rows(u, dt, channel)
    arrays_a, arrays_b, pairs, kinds = [], [], [], []

    def add(a, b):
        arrays_a.append(a.copy())
        arrays_b.append(b.copy())
        return len(arrays_a) - 1

    for a, b in zip(up, dn):
        old = add(a, b)
        ak, bk = k[0] @ a, k[1] @ b
        new = add(ak, bk)
        pairs.append((old, new))
        kinds.append("kinetic")
        for i in sites:
            for factors in hs:
                ca, cb = ak.copy(), bk.copy()
                ca[i] *= factors[0]
                cb[i] *= factors[1]
                ca[:, 0] *= factors[2]
                candidate = add(ca, cb)
                pairs.append((new, candidate))
                kinds.append("hs")
    return (np.stack(arrays_a), np.stack(arrays_b)), np.array(pairs), np.array(kinds)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument("--reference-trial", type=Path, help="higher quality trial of the SAME model; optional")
    p.add_argument("--walkers", type=Path, required=True, help="explicit NPZ or .parts path")
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--snapshot", type=int, default=-1)
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--chis", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--exact", action="store_true", help="uncapped maximal-plan reference, <=12 sites only")
    p.add_argument("--orbital-plan", choices=("adaptive", "rank_exact", "maximal"), default="adaptive")
    p.add_argument("--reference-orbitals", type=Path, help="NPZ with reference_up,reference_dn used by the production plan")
    p.add_argument("--sites", type=int, nargs="+", help="default: up to 8 evenly spaced sites")
    p.add_argument("--dt", type=float, default=.005)
    p.add_argument("--hs-channel", choices=("spin", "charge"), default="spin")
    p.add_argument("--floor", type=float, default=1e-8)
    p.add_argument("--near-zero", type=float, default=1e-280,
                   help="absolute overlap exclusion threshold; production overlaps can be exponentially small")
    p.add_argument("--batch", type=int, default=1, help="bound kernel batch memory")
    p.add_argument("--max-phase-rms", type=float, help="optional acceptance threshold; exit 2 if exceeded or unmeasurable")
    args = p.parse_args(argv)
    if (min(args.limit, args.batch, *args.chis) < 1 or len(set(args.chis)) < 2
            or min(args.floor, args.near_zero) < 0 or not np.isfinite([args.dt, args.floor, args.near_zero]).all()
            or args.dt <= 0):
        p.error("use positive limit/batch/bonds/dt, >=2 distinct bonds, finite nonnegative thresholds")
    if args.max_phase_rms is not None and (not np.isfinite(args.max_phase_rms) or args.max_phase_rms < 0):
        p.error("max-phase-rms must be finite and nonnegative")
    trial = read_trial_file(args.trial)
    n = trial["h1"].shape[-1]
    if args.exact and n > 12:
        p.error("uncapped conversion is exponential; --exact is limited to <=12 sites")
    if min(trial["nelec"]) < 1 or sum(trial["nelec"]) != n or np.ndim(trial["u"]) != 0:
        p.error("this audit currently requires uniform U and half filling with both spins present")
    walkers, metadata = load_walkers(args.walkers, snapshot=args.snapshot, limit=args.limit)
    validate_model(trial, walkers, metadata)
    other = read_trial_file(args.reference_trial) if args.reference_trial else None
    if other:
        validate_model(other, walkers, dict(h1=trial["h1"], u=trial["u"], nelec=trial["nelec"]))
    sites = args.sites if args.sites is not None else np.unique(np.linspace(0, n - 1, min(8, n), dtype=int))
    if min(sites) < 0 or max(sites) >= n:
        p.error("sites are out of range")
    if args.reference_orbitals:
        with np.load(args.reference_orbitals, allow_pickle=False) as data:
            reference = (data["reference_up"], data["reference_dn"])
        orbitals_source = str(args.reference_orbitals)
    elif "reference_up" in metadata and "reference_dn" in metadata:
        reference = (metadata["reference_up"], metadata["reference_dn"])
        orbitals_source = "reference orbitals saved in snapshot"
    else:
        # Declare this fallback: a production natural plan may have a different gauge.
        from scipy.linalg import eigh
        if trial["rdm1"] is None:
            p.error("trial lacks rdm1; pass --reference-orbitals from the production plan")
        reference = tuple(eigh(trial["rdm1"][s])[1][:, ::-1][:, :trial["nelec"][s]] for s in (0, 1))
        orbitals_source = "trial natural orbitals; may differ from the original production plan"
    for s, a in enumerate(reference):
        if a.shape != (n, trial["nelec"][s]) or not np.isfinite(a).all() or not np.allclose(
                a.conj().T @ a, np.eye(a.shape[1]), atol=1e-8):
            p.error("reference orbitals must have the right dimensions and orthonormal columns")
    args.out.mkdir(parents=True, exist_ok=False)
    from trot import config
    config.configure_once(single_precision=False, matmul_precision="highest")
    endpoints, pairs, kinds = proposal_endpoints(walkers, trial["h1"], trial["u"], args.dt,
                                                 args.hs_channel, sites)
    values = {}
    settings = [(f"chi{chi}", chi, args.orbital_plan) for chi in sorted(set(args.chis))]
    if args.exact:
        settings.append(("exact", None, "maximal"))
    for name, chi, mode in settings:
        print(f"{name}: {len(endpoints[0])} fixed endpoints, batch {args.batch}", flush=True)
        evaluate = evaluator(trial, reference, chi, mode)
        values[name] = np.concatenate([evaluate(endpoints[0][i:i + args.batch], endpoints[1][i:i + args.batch])
                                       for i in range(0, len(endpoints[0]), args.batch)])[pairs]
    ref_name = settings[-1][0]
    report = dict(parameters=vars(args), reference=ref_name, reference_is_exact=args.exact,
                  orbitals_source=orbitals_source,
                  sampling="independent kinetic/HS proposals from saved snapshots, not a sampled CP path",
                  metadata_verified=[k for k in ("h1", "u", "nelec") if k in metadata], comparisons={})
    failed = False
    for name, _, _ in settings[:-1]:
        row = {}
        for kind in ("kinetic", "hs"):
            mask = kinds == kind
            row[kind] = ratio_metrics(values[ref_name][mask], values[name][mask], args.floor, args.near_zero)
            metric = row[kind]
            if args.max_phase_rms is not None and (metric["phase_rms"] is None
                                                   or metric["phase_rms"] > args.max_phase_rms):
                failed = True
        report["comparisons"][name] = row
    if other:
        _, chi, mode = settings[-1]
        evaluate = evaluator(other, reference, chi, mode)
        values["reference_trial"] = np.concatenate([
            evaluate(endpoints[0][i:i + args.batch], endpoints[1][i:i + args.batch])
            for i in range(0, len(endpoints[0]), args.batch)])[pairs]
        report["trial_comparison"] = ratio_metrics(values["reference_trial"], values[ref_name],
                                                     args.floor, args.near_zero)
    report["threshold_failed"] = failed
    np.savez(args.out / "ratios.npz", **values, kinds=kinds, endpoint_pairs=pairs)
    write_json(args.out / "report.json", report)
    print(f"Saved {args.out / 'report.json'}", flush=True)
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
