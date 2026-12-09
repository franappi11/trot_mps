"""Figures of the finite-difference energy against the production (classical MPO) energy, as in
fd_local_energy_4x4.ipynb, from the profiler's fd runs (profile_6x6_engines.py --stages fd --save-values ...).

Every log slurm/profile_6x6_engines-<id>.out whose run saved fd values is one point: (lattice side, trial bond, walker
file, walker bond); the newest job wins a point measured twice. The walkers of one (side, trial bond, walker file) group
are the same saved walkers at every walker bond, cut to the group's smallest count. Per group:
  fd_errors_<group>.pdf   (every figure is a PDF, plus a PNG where this cluster's Agg text rendering works: save_figure) like the notebook's last figure: |E - E_ref| per walker (dots) and its rms (lines) against the
                          walker bond, for the one-body part, the U term and the total, and the conversion's discarded
                          weight. The methods (each with one marker and colour in every figure, METHODS): classical
                          (the production energy), FD with the production conversion at its run's step, or instead,
                          where the exact (svd) conversion was scanned, FD with it at its smallest step (the step -> 0
                          limit), and with --others the tangent (per weight) and excitation energies. Without the U term at the
                          largest bond (FD passes stop below it) the U term's reference is E2 at the largest bond that
                          has it, and the one-body one E_ref minus that. E_ref is the classical energy at the group's largest walker
                          bond where it fitted (with --reference-bonds the hopping groups' MPOs reach larger bonds:
                          reference_m<bond> in the npz); there FD is drawn against it (the FD error alone). As the
                          discarded weight goes to 0 the classical energy becomes the exact local energy; the dashed
                          line is the reference's own remaining error, estimated from its last two bond doublings
                          (geometric convergence), below which differences are not resolved. The U term is
                          the same number for both (the interaction-only MPO on the same converted walker),
                          E1_classical = E_classical - E2.
  fd_steps_<group>.png    like the notebook's step scan: |E1_FD(e) - E1_classical| against the FD step e at each walker
                          bond, median and largest over the walkers (sign flips left out).
  fd_eps_<group>.png      the reference FD passes (--reference-converters at --reference-fd-bonds, each at --fd-eps and
                          the steps of --fd-eps-scan): one panel per walker bond, |E_FD(e) - E_ref| against the step e
                          per conversion, median and largest over the walkers (sign flips left out), with the classical
                          (production) energy at the same bond as horizontal lines, and with --others the medians of
                          the tangent and excitation energies there (no step) as dash-dotted ones. The passes of several jobs on the
                          same walkers merge (one job per conversion).
  fd_walker_<group>.png   like the notebook's step figure, for one walker (--walker): |FD(e) - classical| at the same
                          walker bond against the step e, one line per walker bond and conversion, for the one-body
                          part and the U term (no step: the conversions' difference).
A group's walkers are the first ones of the file, or with --distinct-walkers the first distinct ones: another group.
and over all groups
  fd_cost.png             seconds per 400 walkers of the energy, classical through the production path
                          (classical_production@k) and FD (fd_production@k) in the same chunks, against the walker bond
                          (left) and, at walker bond 64, the trial bond (right). Runs without the fair classical stage
                          (before 2026-11-03) are left out.
The data of every point go to --data (one npz, keys "<group>/m<bond>/<name>"). With --study NPZ ... only the FD study's
figures of those files (plot_study: fd_study_walkers_ and fd_study_population_<npz name>). Plain text
labels (mathtext crashed an earlier plot here). CPU, seconds, from this folder:

    sbatch -p genx --cpus-per-task=1 --mem=4G --time=00:10:00 -J plot_fd \\
        --export=ALL,TARGET=plot_fd_energy.py run_mps_sweep.sh
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/ceph/users/fnappi/trot_walkers/fd_energy_summary.npz")
TIMING = re.compile(r"^\s+dense\s+(\S+)\s+([\d.]+) ms\s+x[\d.]+\s+=\s+([\d.]+) s/block", re.M)
# fd_energy.CONVERTERS, their FD energy's colours; the classical energy is C1 everywhere
CONVERTERS = {"production": "C0", "exact": "C3", "qr": "C8", "svd": "C5", "sector": "darkgreen", "sector_exact": "purple"}
# (marker, colour) of every method in every figure: the colour follows the method, never its position in a figure
METHODS = {"classical": ("s", "C1"), "FD": ("o", CONVERTERS["production"]), "FD exact": ("o", CONVERTERS["exact"]),
           "FD svd": ("o", CONVERTERS["svd"]), "excitation": ("D", "C2"), "tangent w1": ("^", "C4"),
           "tangent w0.3": ("v", "C6"), "tangent w3": ("<", "C9")}


def style(method):
    return METHODS.get(method, ("^", "C7"))  # another tangent weight: grey


def save_figure(fig, path):
    """Save the figure as a PDF (path with the suffix .pdf, always) and as a PNG (path, optional). The Agg rasterizer's
    FreeType fails on this cluster for any text ("FT_Render_Glyph ... raster overflow": jobs 7394962, 7399474, 7399539,
    also plot_measurement_bond.py and plot_cpmc_runs.py), mathtext or plain; the PDF embeds glyph outlines and is written
    first, the PNG is tried and skipped with a message when it fails."""
    pdf = Path(path).with_suffix(".pdf")
    fig.savefig(pdf)
    print(f"saved {pdf}", flush=True)
    try:
        fig.savefig(path, dpi=130)
        print(f"saved {path}", flush=True)
    except RuntimeError as error:
        print(f"no PNG ({error}); use the PDF", flush=True)


def flag(args, name, default=None, cast=str):
    match = re.search(rf"--{name} (\S+)", args)
    return cast(match.group(1)) if match else default


def first(values, prefix):
    """The array of the first key starting with prefix (any chunk size), or None."""
    key = next((k for k in sorted(values) if k.startswith(prefix)), None)
    return None if key is None else np.asarray(values[key])


def reference_scans(values, eps):
    """{walker bond: {conversion: {FD step: (E, ok)}}} of the reference FD passes: the run at --fd-eps (eps) and the
    runs at the steps of --fd-eps-scan (keys fd_reference_[<conversion>_]m<bond>[_step<e>], the production conversion
    without a name)."""
    scans = {}
    for converter in CONVERTERS:
        tag = "" if converter == "production" else f"{converter}_"
        for key in values:
            match = re.fullmatch(rf"fd_reference_{tag}m(\d+)(_step(.+))?", key)
            if match is None:
                continue
            chi, step = int(match.group(1)), float(match.group(3)) if match.group(3) else eps
            E = np.asarray(values[key])
            ok = values.get(f"fd_reference_ok_{tag}m{chi}{match.group(2) or ''}", np.ones(len(E), bool))
            scans.setdefault(chi, {}).setdefault(converter, {})[step] = (E, np.asarray(ok).astype(bool))
    return scans


def scan_e2(values, chi):
    """{conversion: E2 per walker} of the reference FD passes at walker bond chi (the U term of the conversion's walker,
    the same at every step)."""
    out = {}
    for converter in CONVERTERS:
        key = f"fd_reference_e2_{'' if converter == 'production' else f'{converter}_'}m{chi}"
        if key in values:
            out[converter] = np.asarray(values[key])
    return out


def others(values, chi, bond):
    """{method: (E, E1, E2, ok)} of the local energies without a step at walker bond chi: the tangent energy per weight
    ("tangent w<w>") and the excitation energy, from their reference passes (tangent_reference_w<w>_m<chi>,
    excitation_reference_m<chi>) or, at the run's measurement bond, from the timed stages (tangent_w<w>_energies@k,
    excitation_energies@k)."""
    out = {}
    for key in values:
        match = re.fullmatch(rf"tangent_reference_w(.+)_m{chi}", key)
        if match:
            w = match.group(1)
            out[f"tangent w{w}"] = [values[f"tangent_reference_{p}w{w}_m{chi}"] for p in ("", "e1_", "e2_", "ok_")]
        elif key == f"excitation_reference_m{chi}":
            out["excitation"] = [values[f"excitation_reference_{p}m{chi}"] for p in ("", "e1_", "e2_", "ok_")]
    if chi == bond:
        for key in sorted(values):
            match = re.fullmatch(r"(tangent_w(.+)|excitation)_energies@(\d+)", key)
            name = None if match is None else f"tangent w{match.group(2)}" if match.group(2) else "excitation"
            if name is not None and name not in out:
                out[name] = [values[f"{match.group(1)}_{p}@{match.group(3)}"] for p in ("energies", "e1", "e2", "ok")]
    return {m: (np.asarray(E), np.asarray(e1), np.asarray(e2), np.asarray(ok).astype(bool))
            for m, (E, e1, e2, ok) in out.items()}


# Jobs whose values are wrong and must not enter the figures (the reason; --exclude adds more)
EXCLUDED = {7399589: "8x8 T1024 classical energy at walker bond 512: median -3.70 against -44.17 at bonds 128 and 256, "
                      "although its discarded weights (median 9.5e-6) continue the trend; not understood (an index overflow "
                      "past 2^31 elements at bond 512 is suspected)"}


def runs(logs, excluded=EXCLUDED):
    """{(side, trial bond, walker file, distinct): {walker bond: point}} of the logs' fd runs; a point holds the
    per-walker values (classical, fd, e1, e2, ok, the step scan, the reference FD passes' scans per conversion) and the
    per-400-walker seconds of the fair timing pairs."""
    groups = {}
    for log in sorted(logs, key=lambda p: int(re.search(r"-(\d+)\.out$", p.name).group(1))):
        job = int(re.search(r"-(\d+)\.out$", log.name).group(1))
        if job in excluded:
            print(f"{log.name}: left out ({excluded[job]})")
            continue
        text = log.read_text(errors="replace")
        match = re.search(r"^args:\s+(.*)$", text, re.M)
        if match is None or "--stages" not in match.group(1) or " fd" not in match.group(1):
            continue
        args = match.group(1)
        save = flag(args, "save-values")
        path = Path(f"{save}_dense.npz") if save else None
        if path is None or not path.exists():
            continue
        side, trial, walkers = flag(args, "side", 6, int), flag(args, "chi", 0, int), flag(args, "walkers", "")
        bond = flag(args, "measure-chi", 0, int) or flag(args, "chi-w", 16, int)
        n_walkers = flag(args, "n-walkers", 400, int)
        with np.load(path) as z:
            values = {k: z[k] for k in z.files}
        classical = first(values, "classical_production@")
        if classical is None:
            classical = first(values, "energies@")
        fd, e1, e2 = (first(values, f"fd_production_{k}@") for k in ("energies", "e1", "e2"))
        if classical is None and fd is not None:  # the classical energy did not fit at this walker bond: FD only
            classical = np.full(len(fd), np.nan)
        ok = first(values, "fd_production_ok@")
        steps = {float(k[len("fd_production_step"):]): np.asarray(values[k]) for k in values
                 if k.startswith("fd_production_step") and not k.endswith("_ok")}
        seconds = {name: float(s) / n_walkers * 400.0 for name, _, s in TIMING.findall(text)}
        fair = sorted(name.split("@")[1] for name in seconds if name.startswith("classical_production@"))
        cost = next(((seconds[f"classical_production@{k}"], seconds[f"fd_production@{k}"], int(k)) for k in fair
                     if f"fd_production@{k}" in seconds), None)
        key = (side, trial, walkers, "--distinct-walkers" in args)
        group = groups.setdefault(key, {})
        eps = flag(args, "fd-eps", 1e-4, float)
        scans = reference_scans(values, eps)
        for chi in sorted(set(scans) | {int(k[len("reference_m"):]) for k in values if re.fullmatch(r"reference_m\d+", k)}):
            # --reference-bonds: the classical energy (hopping groups) at a larger walker bond; --reference-fd-bonds:
            # the FD energy there, per conversion of --reference-converters (a job may have either)
            reference, scan = values.get(f"reference_m{chi}"), scans.get(chi, {})
            size = len(reference) if reference is not None else len(next(iter(next(iter(scan.values())).values()))[0])
            missing = np.full(size, np.nan)
            put(group, chi, dict(job=f"{log.name} (reference)", classical=missing if reference is None else reference,
                                 fd=values.get(f"fd_reference_m{chi}", missing),
                                 e1=values.get(f"fd_reference_e1_m{chi}", missing),
                                 e2=values.get(f"fd_reference_e2_m{chi}", missing),
                                 ok=values.get(f"fd_reference_ok_m{chi}", np.ones(size, bool)).astype(bool),
                                 steps={}, cost=None, discarded=values.get(f"discarded_m{chi}"), scan=scan,
                                 scan_e2=scan_e2(values, chi), extra=others(values, chi, bond), eps=eps))
        if fd is not None:  # a reference-only run (--fd-converters with none) has no timed point
            put(group, bond, dict(job=log.name, classical=classical, fd=fd, e1=e1, e2=e2,
                                  ok=np.ones(len(fd), bool) if ok is None else ok.astype(bool), steps=steps,
                                  cost=cost, discarded=values.get(f"discarded_m{bond}"), scan={}, scan_e2={},
                                  extra=others(values, bond, bond), eps=eps))
        if not group:
            del groups[key]
    return groups


def put(group, bond, point):
    """A point replaces the one already at its bond (later jobs are newer), keeping what it lacks: the step scan and
    the timing of a timed run, the discarded weight of a reference, the reference FD scans of other conversions, and an
    FD or classical energy the new point does not have (a reference whose FD stage was killed, a timed run where the
    classical energy did not fit, a job of FD passes only). Every run measures the first walkers of the same file, so
    arrays of other lengths are cut to the group's count later."""
    old = group.get(bond)
    if old is not None:
        point["scan"] = {**old["scan"], **point["scan"]}
        point["scan_e2"] = {**old["scan_e2"], **point["scan_e2"]}
        point["extra"] = {**old["extra"], **point["extra"]}
        if point["discarded"] is None:
            point["discarded"] = old["discarded"]
        if not point["steps"]:
            point["steps"], point["cost"] = old["steps"], point["cost"] or old["cost"]
        if not np.isfinite(point["fd"]).any() and np.isfinite(old["fd"]).any():
            for name in ("fd", "e1", "e2", "ok", "eps"):
                point[name] = old[name]
        if not np.isfinite(point["classical"]).any() and np.isfinite(old["classical"]).any():
            point["classical"] = old["classical"]
    group[bond] = point


def label(key):
    side, trial, _, distinct = key
    return f"{side}x{side}_T{trial}" + ("_distinct" if distinct else "")


def cut(group):
    """The group's points with every per-walker array cut to the group's smallest walker count."""
    n = min(len(p["fd"]) for p in group.values())
    out = {}
    for bond, p in group.items():
        q = dict(p)
        for name in ("classical", "fd", "e1", "e2", "ok"):
            q[name] = p[name][:n]
        q["discarded"] = None if p["discarded"] is None else p["discarded"][:n]
        q["steps"] = {e: v[:n] for e, v in p["steps"].items()}
        q["scan"] = {c: {e: (E[:n], ok[:n]) for e, (E, ok) in s.items()} for c, s in p["scan"].items()}
        q["scan_e2"] = {c: e2[:n] for c, e2 in p["scan_e2"].items()}
        q["extra"] = {m: tuple(x[:n] for x in v) for m, v in p["extra"].items()}
        out[bond] = q
    return out, n


def finite_enough(values):
    """Whether a bond's classical energies can serve: finite for at least 90% of the walkers (a conversion that failed
    for one walker, 8x8 T1024 bond 256 in job 7399585, leaves that walker out of every comparison, not the bond)."""
    return bool(np.isfinite(values).mean() >= 0.9)


def reference_floor(group, measured):
    """The median of the reference's own error, from the geometric convergence of the classical energy over its last
    two bond doublings (profile_6x6_engines.ground_truth_uncertainty), or None with fewer than three bonds."""
    if len(measured) < 3:
        return None
    older, old, new = (group[b]["classical"] for b in measured[-3:])
    last, prev = np.abs(new - old), np.abs(old - older)
    converging = prev > last
    return np.nanmedian(np.where(converging, last ** 2 / np.where(converging, prev - last, 1.0), last))


def bond_axis(ax, bonds):
    """Walker bonds on a log2 axis, ticked at the measured ones."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(bonds, [str(b) for b in bonds])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def series(group, bonds, n, show_others=False):
    """{method: (label, {walker bond: (E, E1, E2, ok)})} of every local energy of a (cut) group: classical, the FD
    energy with the production conversion at its run's step ("FD"), FD with the exact or svd conversion at its smallest
    scanned step (the step -> 0 limit; where there is one, "FD" is left out: its step error and noise are in
    fd_eps_<group>.png), and with show_others the tangent and excitation energies (the points' extra)."""
    out = {}
    for bond in bonds:
        p = group[bond]
        if finite_enough(p["classical"]):
            out.setdefault("classical", ("classical (production)", {}))[1][bond] = (
                p["classical"], p["classical"] - p["e2"], p["e2"], np.ones(n, bool))
        if np.isfinite(p["fd"]).any():
            out.setdefault("FD", (f"FD, production conversion, step {p['eps']:g}", {}))[1][bond] = (
                p["fd"], p["e1"], p["e2"], p["ok"])
        for converter in ("exact", "svd"):
            scan, e2 = p["scan"].get(converter), p["scan_e2"].get(converter)
            if scan and e2 is not None:
                step = min(scan)
                E, ok = scan[step]
                out.setdefault(f"FD {converter}", (f"FD, {converter} conversion, step {step:g}", {}))[1][bond] = (
                    E, E - e2, e2, ok)
        for method, value in (p["extra"].items() if show_others else ()):
            out.setdefault(method, (f"{method} (production conversion)", {}))[1][bond] = value
    if "FD exact" in out or "FD svd" in out:
        out.pop("FD", None)
    return out


def plot_errors(key, group, out, show_others=False):
    group, n = cut(group)
    bonds = sorted(group)
    measured = [b for b in bonds if finite_enough(group[b]["classical"])]
    if not measured:
        return
    reference = measured[-1]  # the largest walker bond where the classical energy fitted
    ref = group[reference]
    # the U term's reference: E2 of the reference's walkers, else of the largest bond that has it (the FD passes, which
    # give E2, may stop below the largest reference bond); the one-body reference is E_ref minus it
    with_e2 = [b for b in measured if np.isfinite(group[b]["e2"]).all()]
    e2_bond = reference if reference in with_e2 else with_e2[-1] if with_e2 else None
    e2_ref = group[e2_bond]["e2"] if e2_bond is not None else np.full(n, np.nan)
    wanted = {"one-body": ref["classical"] - e2_ref, "U term": e2_ref, "total": ref["classical"]}
    floor = reference_floor(group, measured)
    methods = series(group, bonds, n, show_others)
    shift = {m: 2.0 ** (0.06 * (k - (len(methods) - 1) / 2)) for k, m in enumerate(methods)}  # dots side by side
    fig, axes = plt.subplots(1, 4, figsize=(22, 5), constrained_layout=True)
    for ax, term in zip(axes[:3], wanted):
        if floor is not None and term == "total":
            ax.axhline(max(floor, 1e-16), color="gray", ls="--", label="the reference's own error (median)")
        for method, (text, points) in methods.items():
            marker, color = style(method)
            xs, rms = [], []
            for bond, (E, E1, E2, ok) in sorted(points.items()):
                if (method == "classical" and bond == reference) or \
                        (method in ("classical", "FD") and term == "U term" and bond == e2_bond):
                    continue  # the reference itself (the production conversion's E2 is the classical one's)
                value = {"one-body": E1, "U term": E2, "total": E}[term]
                error = np.abs(value - wanted[term])[ok]
                error = np.maximum(error[np.isfinite(error)], 1e-16)  # sign flips of runs without the ok flag: inf
                if not len(error):
                    continue
                ax.semilogy(np.full(len(error), bond * shift[method]), error, marker, color=color, alpha=0.3, ms=4)
                xs.append(bond * shift[method])
                rms.append(np.sqrt(np.mean(error ** 2)))
            if xs:
                ax.semilogy(xs, rms, marker + "-", color=color, label=f"{text}, rms over walkers")
        title = term if term == "total" or e2_bond in (reference, None) else \
            f"{term} (E2 reference at bond {e2_bond}: no E2 at {reference})"
        ax.set(xlabel="walker bond", title=title)
        bond_axis(ax, bonds)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(f"|E - E_ref| (E_ref: classical at bond {reference})")
    axes[2].legend(fontsize=8)
    weighed = [b for b in bonds if group[b]["discarded"] is not None]  # --reference-bonds runs
    for bond in weighed:
        d = np.maximum(group[bond]["discarded"], 1e-16)
        axes[3].semilogy(np.full(len(d), bond), d, "d", color="k", alpha=0.3, ms=4)
    if weighed:
        axes[3].semilogy(weighed, [np.median(np.maximum(group[b]["discarded"], 1e-16)) for b in weighed], "d-",
                         color="k", label="median")
        axes[3].legend()
    axes[3].set(xlabel="walker bond", ylabel="1 - |W~|^2", title="discarded weight of the conversion")
    bond_axis(axes[3], bonds)
    axes[3].grid(True, alpha=0.3)
    fig.suptitle(f"{label(key)}: {n} walkers against the classical energy at walker bond {reference}", fontsize=14)
    save_figure(fig, out / f"fd_errors_{label(key)}.png")
    plt.close(fig)


def plot_walker(key, group, out, walker=0):
    """The notebook's step figure for one walker: |FD(e) - classical| at the same walker bond (the classical energy of
    the production conversion: the FD error alone for that conversion, plus the conversions' difference for another)
    against the step, one colour per walker bond, one line style per conversion."""
    group, n = cut(group)
    if walker >= n:
        return
    bonds = [b for b in sorted(group) if group[b]["scan"] and np.isfinite(group[b]["classical"][walker])
             and np.isfinite(group[b]["e2"][walker])]
    if not bonds:
        return
    lines = {"production": "o-", "exact": "s--", "svd": "^:", "qr": "v-."}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for i, bond in enumerate(bonds):
        p = group[bond]
        e2 = p["e2"][walker]  # the production conversion's U term, the classical energy's
        e1 = p["classical"][walker] - e2
        for converter, scan in sorted(p["scan"].items()):
            if converter not in p["scan_e2"]:
                continue
            e2_fd = p["scan_e2"][converter][walker]
            eps = np.array(sorted(scan))
            one = np.array([abs(scan[e][0][walker] - e2_fd - e1) if scan[e][1][walker] else np.nan for e in eps])
            text = f"walker bond {bond}, {converter} conversion"
            axes[0].loglog(eps, np.maximum(one, 1e-16), lines.get(converter, "o-"), color=f"C{i}", label=text)
            axes[1].loglog(eps, np.full(len(eps), max(abs(e2_fd - e2), 1e-16)), lines.get(converter, "o-"),
                           color=f"C{i}", label=text)
    for ax, title in zip(axes, ("one-body", "U term (no step: the conversions' difference)")):
        ax.set(xlabel="one-body step e", ylabel="|FD - classical|", title=title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{label(key)}: CPMC walker {walker}", fontsize=16)
    save_figure(fig, out / f"fd_walker_{label(key)}.png")
    plt.close(fig)


def plot_steps(key, group, out):
    group, n = cut(group)
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for i, bond in enumerate(sorted(group)):
        p = group[bond]
        if not p["steps"] or not finite_enough(p["classical"]):
            continue
        e1_classical = p["classical"] - p["e2"]
        eps = np.array(sorted(p["steps"]))
        errors = [np.abs(p["steps"][e] - p["e2"] - e1_classical) for e in eps]
        errors = [np.maximum(x[np.isfinite(x)], 1e-16) for x in errors]  # sign flips (inf) left out
        median = [np.median(x) if len(x) else np.nan for x in errors]
        worst = [np.max(x) if len(x) else np.nan for x in errors]
        ax.loglog(eps, median, "o-", color=f"C{i}", label=f"walker bond {bond}, median")
        ax.loglog(eps, worst, "^:", color=f"C{i}", label=f"walker bond {bond}, largest")
    ax.set(xlabel="FD step e", ylabel="|E1_FD(e) - E1_classical| (same converted walker)",
           title=f"{label(key)}: the FD error alone, {n} walkers")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    save_figure(fig, out / f"fd_steps_{label(key)}.png")
    plt.close(fig)


def plot_eps(key, group, out, show_others=False):
    group, n = cut(group)
    measured = [b for b in sorted(group) if finite_enough(group[b]["classical"])]
    bonds = [b for b in sorted(group) if group[b]["scan"]]
    if not measured or not bonds:
        return
    reference = measured[-1]
    ref = group[reference]["classical"]
    floor = reference_floor(group, measured)
    fig, axes = plt.subplots(1, len(bonds), figsize=(6 * len(bonds), 4.8), squeeze=False, sharey=True,
                             constrained_layout=True)
    for ax, bond in zip(axes[0], bonds):
        p = group[bond]
        for converter, scan in p["scan"].items():
            eps = np.array(sorted(scan))
            errors = [np.abs(scan[e][0] - ref)[scan[e][1]] for e in eps]
            errors = [np.maximum(x[np.isfinite(x)], 1e-16) for x in errors]  # sign flips left out
            color = CONVERTERS[converter]
            ax.loglog(eps, [np.median(x) if len(x) else np.nan for x in errors], "o-", color=color,
                      label=f"FD, {converter} conversion, median")
            ax.loglog(eps, [np.max(x) if len(x) else np.nan for x in errors], "^:", color=color,
                      label=f"FD, {converter} conversion, largest")
        if bond in measured and bond != reference:
            error = np.maximum(np.abs(p["classical"] - ref), 1e-16)
            color = style("classical")[1]
            ax.axhline(np.median(error), color=color, label="classical (production) at this bond, median")
            ax.axhline(np.max(error), color=color, ls=":", label="classical (production) at this bond, largest")
        for method, (E, _, _, ok) in (sorted(p["extra"].items()) if show_others else ()):  # no step: the median here
            error = np.abs(E - ref)[ok]
            error = error[np.isfinite(error)]
            if len(error):
                ax.axhline(max(np.median(error), 1e-16), color=style(method)[1], ls="-.",
                           label=f"{method} at this bond, median")
        if floor is not None:
            ax.axhline(max(floor, 1e-16), color="gray", ls="--", label="the reference's own error (median)")
        ax.set(xlabel="FD step e", title=f"walker bond {bond}")
        ax.grid(True, alpha=0.3)
    axes[0][0].set_ylabel(f"|E - E_ref| (E_ref: classical at bond {reference})")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{label(key)}: {n} walkers, FD by step against the converged classical energy", fontsize=14)
    save_figure(fig, out / f"fd_eps_{label(key)}.png")
    plt.close(fig)


def plot_cost(groups, out):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for i, (key, group) in enumerate(sorted(groups.items())):
        bonds = [b for b in sorted(group) if group[b]["cost"] is not None]
        if len(bonds) > 1:
            left.semilogy(bonds, [group[b]["cost"][0] for b in bonds], "s-", color=f"C{i}",
                          label=f"{label(key)} classical")
            left.semilogy(bonds, [group[b]["cost"][1] for b in bonds], "o--", color=f"C{i}", label=f"{label(key)} FD")
    left.set(xlabel="walker bond", ylabel="s per 400 walkers (energy only)", title="cost against the walker bond")
    left.set_xscale("log", base=2)
    for side in sorted({key[0] for key in groups}):
        points = sorted((key[1], group[64]["cost"]) for key, group in groups.items()
                        if key[0] == side and 64 in group and group[64]["cost"] is not None)
        if points:
            trials = [t for t, _ in points]
            right.loglog(trials, [c[0] for _, c in points], "s-", label=f"{side}x{side} classical")
            right.loglog(trials, [c[1] for _, c in points], "o--", label=f"{side}x{side} FD")
    right.set(xlabel="trial bond", ylabel="s per 400 walkers (energy only)", title="cost at walker bond 64")
    for ax in (left, right):
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    save_figure(fig, out / "fd_cost.png")
    plt.close(fig)


def save(groups, path):
    arrays = {}
    for key, group in groups.items():
        for bond, p in group.items():
            prefix = f"{label(key)}/m{bond}"
            for name in ("classical", "fd", "e1", "e2", "ok"):
                arrays[f"{prefix}/{name}"] = p[name]
            if p["discarded"] is not None:
                arrays[f"{prefix}/discarded"] = p["discarded"]
            for e, v in p["steps"].items():
                arrays[f"{prefix}/step{e:g}"] = v
            for converter, scan in p["scan"].items():
                for e, (E, ok) in scan.items():
                    arrays[f"{prefix}/fd_{converter}_step{e:g}"], arrays[f"{prefix}/fd_{converter}_step{e:g}_ok"] = E, ok
            for converter, e2 in p["scan_e2"].items():
                arrays[f"{prefix}/fd_{converter}_e2"] = e2
            for method, values in p["extra"].items():
                for name, v in zip(("energies", "e1", "e2", "ok"), values):
                    arrays[f"{prefix}/{method.replace(' ', '_')}_{name}"] = v
            if p["cost"] is not None:
                arrays[f"{prefix}/seconds_per_400_classical_fd_chunk"] = np.array(p["cost"], float)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return len(arrays)


# the FD study's figures: its walker bond, the larger bond of its detailed walkers, the switches (kept-set changes)
STUDY = {"bond": "C0", "reference bond": "C2", "classical": METHODS["classical"][1], "switch": "0.55"}
FROZEN = ("C3", "C4", "C5", "C6")  # the frozen choice's scans, one per tie in the study's order


def plot_study(path, out):
    """--study: the figures of an FD study (profile_6x6_engines.py --fd-study, its --save-values npz), named after it:
      fd_study_walkers_<name>   per detailed walker (one row each): the truncated overlap minus the reference slope,
                                r(e) = log|O(e)| - log|O(0)| - e E1_ref, against the step e (symmetric log axis), at the
                                study bond (free choice and each frozen one) and at the larger bond, with the study
                                bond's kept-set switches (grey lines); |FD(h) - E_ref| against the FD step h for the
                                same, the production energy's error as a horizontal line and the steps where a switch
                                enters the window [-h, h] circled; and the Schmidt weights around the cut of the gate
                                that switches nearest to e = 0 (the last kept one and the first dropped one coloured).
      fd_study_population_<name> over all walkers: the FD error's median and largest against h, free and frozen, with
                                the production energy's; the share of walkers with a switch in the window against h,
                                with 2 rho h (rho the switches per unit step near 0); the error at the smallest
                                reported step against the switches in its window; walker by walker the frozen
                                choice's error against the free one's at the reported steps (study_steps); the error's
                                survival function P(|FD - E_ref| > x) there; and each single switch's jump of r(e)
                                against the cut amplitude over |<T|Q>| (the orthonormalised walker's overlap), with
                                the line y = x.
    It also prints the table of the profiler's study (FD - E_ref per variant at study_steps, with each frozen choice
    walker by walker against the free one, and the 5 worst free walkers), so that a checkpoint of a job killed before
    its own printout still gives it: the ties are then the frozen scans the checkpoint holds."""
    with np.load(path) as f:
        v = {key: f[key] for key in f.files if key.startswith("study_")}
    if "study_eps" not in v:
        print(f"{path}: no FD study values")
        return
    name = Path(path).stem
    eps, h = v["study_eps"], v["study_h"]
    zero, bond = len(h), int(v["study_bond"])
    E_ref, ok = v["study_reference"], v["study_fd_ok"].astype(bool)
    error = np.where(ok, np.abs(v["study_fd"] - E_ref[:, None]), np.nan)
    production = np.abs(v["study_production"] - E_ref) if "study_production" in v else None
    log_unit, in_window = v["study_log_unit"], v["study_in_window"]
    selected = [int(i) for i in v["study_selected"]]
    ref_bond = int(v["study_ref_bond"]) if "study_ref_bond" in v else None
    floor = 1e-16
    steps = [int(np.argmin(np.abs(np.log(h / s)))) for s in v.get("study_steps", [1e-2, 1e-3])]
    if "study_freeze_ties" in v:
        ties = [float(t) for t in v["study_freeze_ties"]]
    else:  # a checkpoint of a job killed before its last tie: the ties whose scans it holds
        ties = sorted(float(m.group(1)) for key in v if (m := re.fullmatch(r"study_frozen_t(.+)_fd", key)))
    variants = [("free", error, STUDY["bond"])]  # (label, |FD - E_ref| (walkers, h), colour), the ties in their order
    signed = [np.where(ok, v["study_fd"] - E_ref[:, None], np.nan)]
    for tie, colour in zip(ties, FROZEN):
        tag = f"study_frozen_t{tie:g}"
        signed.append(np.where(v[f"{tag}_fd_ok"].astype(bool), v[f"{tag}_fd"] - E_ref[:, None], np.nan))
        variants.append((f"frozen, tie {tie:g}", np.abs(signed[-1]), colour))

    print(f"{name}: FD - E_ref over {len(E_ref)} walkers at bond {bond} (|d|: median, rms, largest; mean signed d +- "
          f"standard error; sign flips left out)" + (
              f"; production: median {np.median(production):.2e}, largest {np.max(production):.2e}, mean "
              f"{np.mean(v['study_production'] - E_ref):+.2e}" if production is not None else ""))
    for (label_, err, _), d in zip(variants, signed):
        for j in steps:
            x = d[:, j][np.isfinite(d[:, j])]
            line = (f"  {label_:<16} h {h[j]:.0e}: median {np.median(np.abs(x)):.2e}, rms {np.sqrt(np.mean(x ** 2)):.2e}"
                    f", largest {np.max(np.abs(x)):.2e}; mean {np.mean(x):+.2e} +- "
                    f"{np.std(x, ddof=1) / np.sqrt(len(x)):.1e}; {len(d) - len(x)} sign flips")
            if err is not error:  # walker by walker against the free choice
                both = np.isfinite(err[:, j]) & np.isfinite(error[:, j])
                line += (f"; below the free error for {int((err[both, j] < error[both, j]).sum())} of {int(both.sum())}"
                         f" walkers, median ratio {np.median(err[both, j] / error[both, j]):.2f}")
            print(line)
    for j in steps:
        worst = np.argsort(np.nan_to_num(error[:, j], nan=-1.0))[::-1][:5]
        print(f"  h {h[j]:.0e}, the 5 worst free walkers (free -> frozen per tie; switches in [-h, h]): " + "; ".join(
            f"{i}: {error[i, j]:.1e} -> " + ", ".join(f"{err[i, j]:.1e}" for _, err, _ in variants[1:])
            + f" [{int(in_window[i, j])}]" for i in worst), flush=True)

    fig, axes = plt.subplots(len(selected), 3, figsize=(17, 3.4 * len(selected)), constrained_layout=True,
                             squeeze=False)
    gates0 = v["study_gap0_c0"].shape[1] if "study_gap0_c0" in v else 0
    for r, i in enumerate(selected):
        switches = v["study_switches"][i]
        ax = axes[r, 0]
        for k in np.flatnonzero(switches):
            ax.axvline(0.5 * (eps[k] + eps[k + 1]), color=STUDY["switch"], lw=0.6, alpha=0.5)
        ax.plot(eps, v["study_residual"][i], ".-", color=STUDY["bond"], lw=1, ms=3, label=f"walker bond {bond}")
        for (label_, _, colour), tie in zip(variants[1:], ties):
            ax.plot(eps, v[f"study_frozen_t{tie:g}_residual"][i], ".-", color=colour, lw=1, ms=3,
                    label=f"bond {bond}, {label_}")
        if ref_bond:
            log_o, e2 = v["study_ref_log_o"][r], v["study_ref_e2"][r]
            ax.plot(eps, log_o - log_o[zero] - eps * (E_ref[i] - e2[zero]), ".-", color=STUDY["reference bond"],
                    lw=1, ms=3, label=f"walker bond {ref_bond}")
        ax.set_xscale("symlog", linthresh=h[0])
        ax.set(xlabel="step e", ylabel="r(e) = log|O(e)| - log|O(0)| - e E1_ref",
               title=f"walker {i}: {int(switches.sum())} switches on the grid (grey)")
        ax = axes[r, 1]
        ax.loglog(h, np.maximum(error[i], floor), ".-", color=STUDY["bond"], lw=1, ms=3, label=f"FD, bond {bond}")
        enters = np.flatnonzero(np.diff(in_window[i]) > 0) + 1
        ax.loglog(h[enters], np.maximum(error[i, enters], floor), "o", mfc="none", color="k", ms=7,
                  label="a switch enters [-h, h]")
        for label_, err, colour in variants[1:]:
            ax.loglog(h, np.maximum(err[i], floor), ".-", color=colour, lw=1, ms=3, label=f"FD, {label_}")
        if ref_bond:
            ref_error = np.where(v["study_ref_fd_ok"][r], np.abs(v["study_ref_fd"][r] - E_ref[i]), np.nan)
            ax.loglog(h, np.maximum(ref_error, floor), ".-", color=STUDY["reference bond"], lw=1, ms=3,
                      label=f"FD, bond {ref_bond}")
        if production is not None:
            ax.axhline(max(production[i], floor), color=STUDY["classical"], ls="--", label=f"production, bond {bond}")
        ax.set(xlabel="FD step h", ylabel="|E - E_ref|",
               title=f"E_ref {E_ref[i]:.4f}, |<T|Q>| {np.exp(log_unit[i, zero]):.1e}")
        ax = axes[r, 2]
        c, g = (int(x) for x in v["study_focus"][r])
        weights = v[f"study_focus_weights_{i}"]
        w = weights.shape[1] // 2
        for k in range(weights.shape[1]):
            if k not in (w - 1, w):
                ax.semilogy(eps, weights[:, k], color=STUDY["switch"], lw=0.6)
        ax.semilogy(eps, weights[:, w - 1], color=STUDY["bond"], lw=1.5, label="last kept")
        ax.semilogy(eps, weights[:, w], color="C3", lw=1.5, label="first dropped")
        column = v[f"study_switches_{i}"][:, g + (gates0 if c == 1 else 0)]
        for k in np.flatnonzero(column):
            ax.axvline(0.5 * (eps[k] + eps[k + 1]), color="C3", lw=0.8, ls=":")
        ax.set_xscale("symlog", linthresh=h[0])
        ax.set(xlabel="step e", ylabel="Schmidt weight / norm",
               title=f"{'up' if c == 0 else 'down'} channel, gate {g}: the {2 * w} weights around the cut")
        if r == 0:
            for ax in axes[0]:
                ax.legend(fontsize=8)
        for ax in axes[r]:
            ax.grid(True, alpha=0.3)
    fig.suptitle(f"{name}: why some walkers' FD energies are far off (study bond {bond}, "
                 f"{v['study_converter']} conversion)", fontsize=14)
    save_figure(fig, out / f"fd_study_walkers_{name}.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(19, 9.5), constrained_layout=True)
    ax = axes[0, 0]
    for label_, err, colour in variants:
        ax.loglog(h, np.nanmedian(err, axis=0), "-", color=colour, label=f"{label_}: median")
        ax.loglog(h, np.nanmax(err, axis=0), ":", color=colour, label=f"{label_}: largest")
    if production is not None:
        ax.axhline(np.median(production), color=STUDY["classical"], ls="-", label="production median")
        ax.axhline(np.max(production), color=STUDY["classical"], ls=":", label="production largest")
    ax.set(xlabel="FD step h", ylabel="|E - E_ref| over walkers", title=f"{len(E_ref)} walkers, bond {bond}")
    ax = axes[0, 1]
    ax.semilogx(h, np.mean(in_window > 0, axis=0), ".-", color=STUDY["bond"], label="walkers with a switch in [-h, h]")
    central = (np.abs(eps[:-1]) <= 1e-3) & (np.abs(eps[1:]) <= 1e-3)
    if central.any():
        span = eps[1:][central].max() - eps[:-1][central].min()
        rho = v["study_switches"][:, central].sum() / len(E_ref) / span
        ax.semilogx(h, np.minimum(1.0, 2.0 * rho * h), "--", color=STUDY["switch"],
                    label=f"2 rho h, rho = {rho:.0f} switches per unit step")
    ax.set(xlabel="FD step h", ylabel="share of walkers", ylim=(0, 1.05),
           title="kept-set switches inside the FD window")
    ax = axes[0, 2]
    j = steps[-1]
    rng = np.random.default_rng(0)
    count = np.minimum(in_window[:, j], 5)
    ax.semilogy(count + rng.uniform(-0.15, 0.15, len(count)), np.maximum(error[:, j], floor), "o", color=STUDY["bond"],
                alpha=0.6, ms=5, label=f"free choice, h = {h[j]:.0e}")
    if production is not None:
        ax.axhline(np.median(production), color=STUDY["classical"], ls="--", label="production median")
    ax.set_xticks(range(6), ["0", "1", "2", "3", "4", "5+"])
    ax.set(xlabel=f"switches within [-h, h], h = {h[j]:.0e}", ylabel="|FD - E_ref| per walker",
           title="the error against the switches in the window")
    ax = axes[1, 0]  # walker by walker: free against frozen
    markers = ["o", "s", "^", "v"]
    for label_, err, colour in variants[1:]:
        for marker, j in zip(markers, steps):
            ax.loglog(np.maximum(error[:, j], floor), np.maximum(err[:, j], floor), marker, color=colour, alpha=0.6,
                      ms=5, mfc="none" if marker != "o" else colour, label=f"{label_}, h = {h[j]:.0e}")
    finite = error[:, steps][np.isfinite(error[:, steps])]
    if len(finite):
        line = np.array([max(finite.min(), floor), finite.max()])
        ax.loglog(line, line, "--", color=STUDY["switch"], label="y = x")
    if production is not None:
        ax.axhline(np.median(production), color=STUDY["classical"], ls="-", label="production median")
    ax.set(xlabel="|FD - E_ref|, free choice", ylabel="|FD - E_ref|, frozen choice",
           title="walker by walker: below the line the freezing helped")
    ax = axes[1, 1]
    for label_, err, colour in variants:
        for ls, j in zip(["-", "--", "-.", ":"], steps):
            e = np.sort(err[:, j][np.isfinite(err[:, j])])
            if len(e):
                ax.loglog(np.maximum(e, floor), 1.0 - np.arange(len(e)) / len(e), ls, color=colour,
                          drawstyle="steps-post", label=f"{label_}, h = {h[j]:.0e}")
    ax.set(xlabel="x", ylabel="P(|FD - E_ref| > x)", title="the error's tail")
    ax = axes[1, 2]
    if "study_jump" in v:
        walker, interval = v["study_jump_walker"], v["study_jump_interval"]
        unit = np.exp(np.minimum(log_unit[walker, interval], log_unit[walker, interval + 1]))
        x, y = v["study_jump_cut"] / unit, np.abs(v["study_jump"])
        ax.loglog(np.maximum(x, floor), np.maximum(y, floor), "o", color=STUDY["bond"], alpha=0.5, ms=4,
                  label=f"{len(x)} single switches")
        line = np.array([np.min(x[x > 0]), np.max(x)]) if (x > 0).any() else np.array([1e-6, 1.0])
        ax.loglog(line, line, "--", color=STUDY["switch"], label="y = x")
    ax.set(xlabel="cut amplitude / |<T|Q>|", ylabel="|jump of r(e)| across the switch", title="the jumps (free choice)")
    for ax in axes.ravel():
        ax.grid(True, alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    fig.suptitle(f"{name}: the FD error over the walkers, free and frozen choice", fontsize=14)
    save_figure(fig, out / f"fd_study_population_{name}.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--logs", default=str(HERE / "slurm"), help="folder of the profiler logs")
    parser.add_argument("--out", type=Path, default=HERE / "fd_energy_plots", help="figures (home, not Ceph)")
    parser.add_argument("--data", type=Path, default=DATA, help="all points in one npz")
    parser.add_argument("--walker", type=int, default=0, help="the walker of fd_walker_<group>.png")
    parser.add_argument("--exclude", type=int, nargs="*", default=[],
                        help="job ids whose logs to leave out, besides EXCLUDED")
    parser.add_argument("--others", action="store_true",
                        help="also draw the tangent and excitation energies (default: production and FD only)")
    parser.add_argument("--study", type=Path, nargs="*", default=[],
                        help="only the FD study's figures (plot_study) of these npz files (profile_6x6_engines.py "
                             "--fd-study --save-values)")
    args = parser.parse_args()
    if args.study:
        args.out.mkdir(parents=True, exist_ok=True)
        for path in args.study:
            plot_study(path, args.out)
        return
    excluded = {**EXCLUDED, **{job: "--exclude" for job in args.exclude}}
    groups = runs(Path(args.logs).glob("profile_6x6_engines-*.out"), excluded)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, group in sorted(groups.items()):
        print(f"{label(key)} ({key[2]}): walker bonds {sorted(group)}, jobs "
              f"{', '.join(group[b]['job'] for b in sorted(group))}")
        if len(group) > 1:
            plot_errors(key, group, args.out, args.others)
        plot_steps(key, group, args.out)
        plot_eps(key, group, args.out, args.others)
        plot_walker(key, group, args.out, args.walker)
    plot_cost(groups, args.out)
    print(f"figures in {args.out}; {save(groups, args.data)} arrays in {args.data}")


if __name__ == "__main__":
    main()
