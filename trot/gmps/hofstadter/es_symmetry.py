"""Symmetry-resolved entanglement of cylinder states, from their entanglement spectra (es_*.npz), NumPy only.

The question behind it (YC5x40, U = 15, the CSL): the energy-optimised SU(2) D200 trial leaves 22% of its energy error
in MPS-CPMC, the D1000 state compressed to 200 multiplets 1%, and the entropies at consecutive ring cuts show that the
first one is dimerized along the cylinder (S after 10 and 11 rings 1.958 / 2.130) where the reference and the
compressed trial are uniform (2.311 / 2.306, 2.307 / 2.301). This script puts numbers on how each state's
entanglement is spread over the symmetry sectors, cut by cut, against a reference state.

Every level of a spectrum carries the left block's Delta N (charge relative to the filling), 2 S^z and, for --ky DMRG
states (cylinder_pumping.py) or trial_symmetry.py --momentum-es files, the momentum K_y. With p the normalised
Schmidt weights (eps = -ln p) and p_q the weight of a sector q = (Delta N, 2 S^z), per cut:
- S = -sum p ln p, split into the number entropy S_num = -sum_q p_q ln p_q (the fluctuations between symmetry
  sectors) and the configurational entropy S_conf = S - S_num = sum_q p_q S_q (the structure inside the sectors);
- the bipartite fluctuations F_N = <Delta N_L^2> = sum p dN^2 and F_S = <(S^z_L)^2> = sum p (2Sz / 2)^2. For a state
  with total S^z = 0 the latter is -sum_{i in L, j in R} <S^z_i S^z_j>, the spin correlation through the cut, which
  the energy-optimised CSL trials lose; with N fixed, F_N is the charge correlation through the cut (the compressed
  trials' errors are charge fluctuations);
- the total-variation distance (1/2) sum_q |p_q - p_q^ref| of the sector weights from the reference's, and with
  momentum labels on both sides the same over (q, K), minimised over K -> (+-K + c) mod Ly (the --ky basis and the
  translation operator of the trials may differ by a sign or an origin of K);
- for consecutive cuts (after l and l + 1 rings) the alternation delta S = S(l) - S(l + 1), and of F_S, F_N, S_num:
  0 in a state uniform along the cylinder, so the part beyond the reference's is the translation symmetry the state
  breaks (the column dimerization);
- with momentum labels: the K weights of the largest sectors and the number of levels per K among the lowest
  --count levels of each (the CSL's chiral counting 1, 1, 2, 3, 5, ...); a trial_symmetry.py --momentum-es file also
  has the coherence Tr rho^2 - sum_K Tr (P_K rho P_K)^2 (how far rho_L is from commuting with the ring translation).

    python es_symmetry.py --states ref=trials/es_D1000.npz D200=trials/es_yc5x40_U15_su2D200.npz \\
        cmp200=trials/es_yc5x40_U15_su2cmp200.npz --reference ref [--cuts 10 11 20 21] [--out results/x.npz]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_es(path):
    """{meta..., "cuts": {ring: dict(p, dN, twoS, K, entropy_file, extras)}} of one es_*.npz (cylinder_pumping.py,
    hofstadter_cylinder_trial.py, hofstadter_observables.py --es-dir, trial_symmetry.py --momentum-es); p renormalised
    from eps = -ln p (the files store normalised levels, a CPMC mixed spectrum may not be)."""
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    cuts = {}
    for ring in np.atleast_1d(data["cuts"]).astype(int):
        p = np.exp(-np.asarray(data[f"eps_{ring}"], dtype=float))
        total = p.sum()
        K = np.asarray(data.get(f"K_{ring}", np.full(len(p), -1))).astype(int)
        cut = dict(p=p / total, dN=np.asarray(data[f"dN_{ring}"]), twoS=np.asarray(data[f"twoS_{ring}"]).astype(int),
                   K=K, has_k=bool(len(K) and np.all(K >= 0)), entropy_file=float(data.get(f"entropy_{ring}", np.nan)),
                   trace=float(total))
        for extra in ("coherence", "purity", "entropy_dephased", "weight"):
            if f"{extra}_{ring}" in data:
                cut[extra] = float(data[f"{extra}_{ring}"])
        cuts[int(ring)] = cut
    Ly = int(data["Ly"]) if "Ly" in data else None
    energy = float(data["energy"]) if "energy" in data else np.nan
    symm = str(data["symm"]) if "symm" in data else ""
    out = dict(path=str(path), Ly=Ly, energy=energy, symm=symm, cuts=cuts)
    if "global_weights" in data:
        out["global_weights"] = np.asarray(data["global_weights"], dtype=float)
    if "translation_overlaps" in data:
        out["translation_overlaps"] = np.asarray(data["translation_overlaps"], dtype=complex)
    return out


def _key(dn):
    return round(float(dn), 6)


def sector_weights(cut, with_k=False):
    """{(dN, 2Sz) or (dN, 2Sz, K): summed weight}."""
    out = {}
    for p, dn, tw, K in zip(cut["p"], cut["dN"], cut["twoS"], cut["K"]):
        key = (_key(dn), int(tw), int(K)) if with_k else (_key(dn), int(tw))
        out[key] = out.get(key, 0.0) + float(p)
    return out


def quantities(cut):
    """The per-cut numbers of the module docstring (without the reference)."""
    p = cut["p"]
    nz = p > 0
    S = float(-(p[nz] * np.log(p[nz])).sum())
    q = np.array(list(sector_weights(cut).values()))
    q = q[q > 0]
    S_num = float(-(q * np.log(q)).sum())
    dn = np.asarray(cut["dN"], dtype=float)
    sz = 0.5 * np.asarray(cut["twoS"], dtype=float)
    return dict(S=S, S_file=cut["entropy_file"], S_num=S_num, S_conf=S - S_num, F_N=float(np.sum(p * dn ** 2)),
                F_S=float(np.sum(p * sz ** 2)), mean_dN=float(np.sum(p * dn)), mean_Sz=float(np.sum(p * sz)),
                levels=int(len(p)), coherence=cut.get("coherence", np.nan),
                S_dephased=cut.get("entropy_dephased", np.nan))


def tv_distance(a, b):
    """(1/2) sum |a - b| over the union of the keys."""
    return 0.5 * float(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b)))


def k_maps(Ly):
    """The relabellings K -> (s K + c) mod Ly, s = +-1, c = 0 .. Ly - 1, as (s, c)."""
    return [(s, c) for s in (1, -1) for c in range(Ly)]


def relabel(weights, Ly, s, c):
    return {(dn, tw, (s * K + c) % Ly): w for (dn, tw, K), w in weights.items()}


def best_k_distance(state, reference, Ly):
    """min over k_maps of the (q, K) total-variation distance, and the map that reaches it."""
    best = None
    for s, c in k_maps(Ly):
        d = tv_distance(relabel(state, Ly, s, c), reference)
        if best is None or d < best[0] - 1e-15:
            best = (d, (s, c))
    return best


def k_counting(cut, sector, count, Ly):
    """Levels per K among the `count` lowest levels of one (dN, 2Sz) sector (an array of length Ly)."""
    dn, tw = sector
    mask = (np.isclose(np.asarray(cut["dN"], dtype=float), dn)) & (cut["twoS"] == tw)
    order = np.argsort(-cut["p"][mask], kind="stable")[:count]
    return np.bincount(cut["K"][mask][order], minlength=Ly)


def analyse(states, reference, cuts=None, count=10, k_reference=None):
    """{label: {ring: quantities + tv (+ tv_k, k_map)}} and the alternations {label: {(l, l+1): {name: delta}}}.
    tv is against `reference`; tv_k (states with momentum labels) against `k_reference` (default `reference`), a
    state with K labels (a --ky DMRG run) when the best reference has none (an SU(2) state)."""
    ref = states[reference]
    kref = states[k_reference or reference]
    common = set(ref["cuts"])
    for s in states.values():
        common &= set(s["cuts"])
    rings = sorted(common if cuts is None else set(cuts) & common)
    if not rings:
        raise SystemExit("no cut common to every state (and --cuts)")
    Ly = ref["Ly"] or next((s["Ly"] for s in states.values() if s["Ly"]), None)
    table, alternation = {}, {}
    for label, s in states.items():
        rows = {}
        for ring in rings:
            cut = s["cuts"][ring]
            row = quantities(cut)
            row["tv"] = tv_distance(sector_weights(cut), sector_weights(ref["cuts"][ring]))
            if cut["has_k"] and kref["cuts"][ring]["has_k"] and Ly:
                d, m = best_k_distance(sector_weights(cut, True), sector_weights(kref["cuts"][ring], True), Ly)
                row["tv_k"], row["k_map"] = d, m
            rows[ring] = row
        table[label] = rows
        alternation[label] = {(a, a + 1): {k: rows[a][k] - rows[a + 1][k] for k in ("S", "S_num", "F_S", "F_N")}
                              for a in rings if a + 1 in rings}
    return rings, table, alternation


def report(states, reference, rings, table, alternation, levels=10, count=10, n_sectors=8, k_reference=None):
    labels = list(states)
    width = max(len(x) for x in labels)
    print(f"reference: {reference} ({states[reference]['path']}); TV(q,K) against {k_reference or reference}")
    for label in labels:
        s = states[label]
        extra = ""
        if "global_weights" in s:
            w = s["global_weights"]
            extra = f"; K_y weights {np.array2string(w, precision=6)} (outside the largest {1 - w.max():.2e})"
        if "translation_overlaps" in s:
            c = s["translation_overlaps"]
            extra += "; |<T|T_y^m|T>| " + ", ".join(f"{abs(z):.8f}" for z in c[1:])
        print(f"  {label:{width}s}: {s['symm']} E {s['energy']:.6f}{extra}")
    for ring in rings:
        print(f"\n== cut after {ring} rings: S = S_num + S_conf, F_N = <dN^2>, F_S = <(S^z_L)^2>, TV = sector "
              f"distance from {reference}")
        print(f"  {'state':{width}s}   {'S':>8s} {'S_num':>8s} {'S_conf':>8s} {'F_N':>8s} {'F_S':>8s} {'TV':>8s} "
              f"{'TV(q,K)':>9s} {'coherence':>10s} {'levels':>7s}")
        for label in labels:
            r = table[label][ring]
            tvk = f"{r['tv_k']:9.5f}" if "tv_k" in r else f"{'-':>9s}"
            coh = f"{r['coherence']:10.2e}" if np.isfinite(r["coherence"]) else f"{'-':>10s}"
            print(f"  {label:{width}s}   {r['S']:8.5f} {r['S_num']:8.5f} {r['S_conf']:8.5f} {r['F_N']:8.5f} "
                  f"{r['F_S']:8.5f} {r['tv']:8.5f} {tvk} {coh} {r['levels']:7d}")
        ref_weights = sector_weights(states[reference]["cuts"][ring])
        top = sorted(ref_weights, key=lambda k: -ref_weights[k])[:n_sectors]
        print(f"  sector weights (dN, 2Sz), the reference's largest {len(top)}:")
        print(f"  {'state':{width}s}   " + " ".join(f"{f'({k[0]:+g},{k[1]:+d})':>10s}" for k in top))
        for label in labels:
            w = sector_weights(states[label]["cuts"][ring])
            print(f"  {label:{width}s}   " + " ".join(f"{w.get(k, 0.0):10.6f}" for k in top))
        for label in labels:
            cut = states[label]["cuts"][ring]
            order = np.argsort(-cut["p"], kind="stable")[:levels]
            k_text = (lambda i: f" {cut['K'][i]}") if cut["has_k"] else (lambda i: "")
            print(f"  {label:{width}s} lowest (eps dN 2Sz{' K' if cut['has_k'] else ''}): " + "; ".join(
                f"{-np.log(cut['p'][i]):.3f} {float(cut['dN'][i]):+g} {cut['twoS'][i]:+d}{k_text(i)}"
                for i in order))
        Ly = states[reference]["Ly"]
        for label in labels:
            cut = states[label]["cuts"][ring]
            if not cut["has_k"] or not Ly:
                continue
            w = sector_weights(cut)
            for sector in sorted(w, key=lambda k: -w[k])[:2]:
                per_k = np.zeros(Ly)
                for (dn, tw, K), v in sector_weights(cut, True).items():
                    if (dn, tw) == sector:
                        per_k[K] += v
                print(f"  {label:{width}s} sector ({sector[0]:+g},{sector[1]:+d}): K weights "
                      f"{np.array2string(per_k, precision=5)}, levels per K among the lowest {count} "
                      f"{k_counting(cut, sector, count, Ly).tolist()}"
                      + (f" (K map to the reference {table[label][ring]['k_map']})"
                         if "k_map" in table[label][ring] else ""))
    pairs = sorted({p for a in alternation.values() for p in a})
    if pairs:
        print("\n== alternation between consecutive cuts (0 for a state uniform along the cylinder)")
        for pair in pairs:
            ref_delta = alternation[reference][pair]
            print(f"  rings {pair[0]} / {pair[1]}:")
            for label in labels:
                d = alternation[label][pair]
                print(f"    {label:{width}s} dS {d['S']:+.5f} (beyond the reference {d['S'] - ref_delta['S']:+.5f}), "
                      f"dS_num {d['S_num']:+.5f}, dF_S {d['F_S']:+.5f}, dF_N {d['F_N']:+.5f}")


def write_csv(path, rings, table, alternation):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state", "cut", "quantity", "value"])
        for label, rows in table.items():
            for ring in rings:
                for name, value in rows[ring].items():
                    if name == "k_map":
                        value = f"{value[0]:+d}K{value[1]:+d}"
                    w.writerow([label, ring, name, value])
            for (a, b), d in alternation[label].items():
                for name, value in d.items():
                    w.writerow([label, f"{a}-{b}", f"alternation_{name}", value])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--states", nargs="+", required=True, help="LABEL=PATH of es_*.npz files")
    parser.add_argument("--reference", required=True, help="the label of the reference state")
    parser.add_argument("--k-reference", default=None,
                        help="the label of a state with K_y labels for the (q, K) distance (default --reference)")
    parser.add_argument("--cuts", type=int, nargs="+", default=None, help="rings (default every common cut)")
    parser.add_argument("--levels", type=int, default=10, help="lowest levels printed per state and cut")
    parser.add_argument("--count", type=int, default=10, help="levels per sector for the K counting")
    parser.add_argument("--out", type=Path, default=None, help="npz with the table (quantity x state x cut)")
    parser.add_argument("--csv", type=Path, default=None, help="long-format csv of every number")
    parser.add_argument("--skip-missing", action="store_true",
                        help="leave out the states whose file does not exist (a build that failed) instead of stopping")
    args = parser.parse_args(argv)
    states = {}
    for item in args.states:
        label, sep, path = item.partition("=")
        if not sep or not path:
            parser.error(f"--states takes LABEL=PATH, got {item}")
        if args.skip_missing and not Path(path).exists():
            print(f"{label}: {path} MISSING, left out")
            continue
        states[label] = load_es(Path(path))
    for name in (args.reference, args.k_reference):
        if name is not None and name not in states:
            parser.error(f"reference {name} is not one of the labels {list(states)}")
    rings, table, alternation = analyse(states, args.reference, args.cuts, args.count, args.k_reference)
    report(states, args.reference, rings, table, alternation, args.levels, args.count, k_reference=args.k_reference)
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.csv, rings, table, alternation)
        print(f"\nwritten to {args.csv}")
    if args.out is not None:
        names = ["S", "S_num", "S_conf", "F_N", "F_S", "tv", "coherence"]
        labels = list(states)
        values = np.array([[[table[s][r].get(n, np.nan) for r in rings] for s in labels] for n in names])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, quantities=np.array(names), states=np.array(labels), cuts=np.array(rings), values=values,
                 reference=args.reference, paths=np.array([states[s]["path"] for s in labels]))
        print(f"written to {args.out}")
    return table, alternation


if __name__ == "__main__":
    main()
