"""The doped 8x8 error budget of MPS-CPMC (notes/error_budget_8x8.md): the analysis of every study, one subcommand
each, CPU only and quick (no JAX).

  dmrg FILE              the DMRG reference extrapolated in the discarded weight: the summary format of
                         00-energies.txt ('D = ... E = ... DW = ...' lines, its own 'D = infinity' line printed), or a
                         CSV / whitespace table with a header naming the bond (bond, D, M or bond_dim), energy (energy
                         or E) and discarded weight (discarded, discarded_weight, truncation or dw) columns; linear fits
                         E = E_0 + k dw over the 3 and the 4 largest bonds.
  shells RUN ...         the short-range spin-correlation errors of compare_8x8_safire_results.md for runs (an
                         ex_6x6_doped_diag.py or det_cpmc_8x8.py output folder, or its szsz_blocks.npz) against
                         --reference (an L^2 x L^2 matrix of 1/3 <S_i.S_j>: .npy, an .npz with --reference-key, a
                         block2 _szsz.npz, whose (C + 2 C_x) / 3 is used, or the text table of
                         03-spin-correlation-D32k.txt, X1 Y1 X2 Y2 <S.S>, divided by 3). Every matrix is averaged
                         over the square's 8 point-group operations; shells |d| = 1, sqrt2, 2, sqrt5 (112, 98, 96,
                         168 pairs on the 8x8); the L1 error mean |C - C_ref| and the relative error sum |C - C_ref| / sum |C_ref|, with
                         errors from bins of --bin sampling blocks as in the .md. With --trial-szsz (a block2 _szsz.npz
                         of the trial) also the extrapolated estimator 2 mixed - trial, the trial's own <S^z S^z> taken
                         as C_x for a run with the trial rotated by 90 degrees (manifest.json) and as C otherwise.
  fraction LABEL:E_T:E:ERR ...
                         the surviving fraction b of the trial's energy error (E = E_0 + b (E_T - E_0), weighted
                         least squares over the runs) and the reference-free E_0 = (E - b E_T) / (1 - b)
                         (notes/hofstadter_iqh_vs_csl_cpmc.md, section 7); --reference adds b against a given E_0.
  remeasure m=FILE ...   profile_6x6_engines.py --save-values files of the same walkers measured at walker bond m
                         (keys fused_energies@k / energies@k, fused_szsz@k): per bond the mean local-energy shift
                         against the largest m (paired, with its standard error), and the shell-averaged szsz
                         shift; --reference FILE, a --stages fd --reference-bonds file: its classical energies
                         reference_m<chi> of the first walkers against the same walkers at each m (the shift to the
                         exact limit). Also the limit m -> infinity (2026-12-01): E_inf + A/m through the two largest
                         bonds, E_inf + A m^-p and E_inf + A exp(-m/xi) through the three largest, with jackknife
                         errors and each bond's E_m - E_inf (the production's m64 correction), also on the medians.
  reweight ENERGIES --prop OV --better OV ...
                         the walkers' mixed energy sum r E_L / sum r with r = <T|phi>_better / <T|phi>_prop: the
                         walk's importance function is its own (bond-16) overlap, the trial's estimator needs the
                         trial's; with r's spread, effective walkers and the shift's jackknife error.
  moments LABEL=FILE ... the trials' spin densities: maps of the staggered moment (-1)^(x+y) <S^z_i> (the colours
                         and orientation of SAFIRE's prepare.py uhf_spin_density.png: one colour = Neel order, a sign
                         change = an antiphase domain wall) and of the hole density 1 - <n_i>, one panel per trial,
                         and a table (m_s, mean / max |S^z|, antiphase bonds, holes). FILE is an MPS trial file (its
                         rdm1: the MPS's own 1-RDM, before any rotation), a pyscf uhf.npz (rdm1), a dmrg_continue.py
                         _szsz.npz (n_up / n_dn) or an orbitals file (Ca / Cb: det_cpmc_8x8.py orbitals.npz,
                         safire_trial_to_npz.py); sites in trot's order y * L + x. --out X.pdf writes X_spin.pdf, X_holes.pdf, X.npz.
                         Occupations (2026-12-07), a second table: the double occupancy d_i = <n_up,i n_dn,i> = n_i / 2
                         - 2 <(S^z_i)^2> and the local moment <S_i^2> = 3 <(S^z_i)^2> from the diagonal of the trial's
                         <S^z S^z> (its npdm, a _szsz.npz, a determinant, or the <stem>_szsz.npz next to an MPS trial
                         file), and per spin the natural occupations of its one-body matrix (in [0.1, 0.9], entropy, gap
                         at N, as trot.trial.mps.natural_occupation_stats); X_double.pdf (the trials with correlations)
                         and X_natural.pdf (the spectra), all in X.npz. An SU(2) singlet has <S^z_i> = 0 on every site:
                         its spin map is empty and its moments show in <S_i^2> and d_i only.
                         LABEL=FILE@DEG: the trial turned by DEG about y as the production runs use it (90 for the SZ
                         trials), everything in the walkers' frame: n'_s = sum_t R[s, t]^2 n_t, <S^x_i>' = sin(DEG)
                         <S^z_i> (a third table and X_spin_x.pdf), the natural occupations of the turned spin-diagonal
                         blocks (spin averaged at 90: the "after" rdm1 of gmps.trials.make_trial). n_i, d_i and <S_i^2>
                         do not change.
  trialcorr MANIFEST     does a trial's distance from the true spin correlations rank its CP bias? (2026-11-30.) For
                         every trial of MANIFEST (trial_corr_8x8.json: det CPMC run folders, MPS-CPMC trials with their
                         energies) its own <S^z_i S^z_j> and <S^x_i S^x_j> (Wick for determinants, the npdm of MPS
                         trials), as the walkers see it ('seen': C_x for a trial turned by 90 degrees, C otherwise)
                         and rotation invariant ('full': 1/3 <S.S>), against --reference and the extrapolated szsz of
                         --target-run det CPMC runs (2 mixed - their trial); L1 errors (|d| = 1, the four shells,
                         every pair) and the staggered structure factor's difference; then Spearman's rank correlation
                         of each metric with E - E_0 over the determinant trials (exact overlaps), the MPS trials and
                         all. No CPMC and no DMRG: only files that exist. --out: everything as JSON.

  szszdiag [LABEL=]RUN ...
                         why one trial's MPS-CPMC <S^z S^z> is closer to the reference than another's (2026-12-07).
                         Per run (an MPS-CPMC or det_cpmc_8x8.py folder: szsz_blocks.npz, manifest.json; the trial
                         found from the manifest: an MPS trial file's npdm or the <stem>_szsz.npz next to it, a
                         determinant's orbitals; or a SAFIRE run exported by safire_run_to_npz.py, whose blocks are
                         back-propagated 1/3 <S.S> per bin, compared with the trial's own 1/3 <S.S>, rows 'BP') the
                         trial's own correlations as the walkers see them (C_x when turned by 90 degrees) and the mixed
                         estimate; with --extrapolated also 2 mixed - trial, which to first order is the walkers' own
                         state (mixed - exact = (trial - exact + walkers - exact) / 2): meaningful only for a precise
                         trial (not the U_eff singlets, user 2026-12-07). Per shell
                         the L1 error and the AF-signed error mean s_ij (C - C_ref), s_ij = (-1)^(x_i+y_i+x_j+y_j)
                         (> 0: more antiferromagnetic than the reference), with errors from bins of --bin blocks: a
                         small mixed error from a trial and a walker state erring in opposite directions shows up as
                         signed trial and extrapolated errors of opposite sign. Also against every --target-run's
                         extrapolated estimate (det CPMC near E_0: a second reference), the run's energies with the
                         trial's <T|H|T>, and where the error sits: the AF-signed error of every nearest-neighbour
                         bond (unsymmetrised run, symmetrised reference), averaged by column (horizontal bonds) and
                         row (vertical bonds), so a deficit on the trial's domain wall stands out; --out X.pdf writes
                         the bond maps (trial, mixed, extrapolated per run) and X.npz.
  reweight ...           (2026-12-07) with fused_szsz@ in the energies file also the AF-signed shell means of the
                         walkers' szsz, plain and reweighted, and their shift with a jackknife error.
  aniso [LABEL=]SOURCE ...
                         is the x <-> y anisotropy of the MPS states a source of error? (2026-12-07.) The exact ground
                         state of the open square has every point-group symmetry; the trials and walkers are MPS whose
                         path runs along x (site y L + x), so a truncation cuts vertical bonds (sites L apart on the
                         path) more than horizontal ones, and a DMRG state may also pick a stripe orientation. For the
                         reference (unsymmetrised), each trial (its own 1/3 <S.S>; for a run also as the walkers see
                         it) and each run's mixed estimate (outlier blocks dropped): 1. reference-free structure: the
                         AF nearest-neighbour correlation on horizontal and vertical bonds and h - v (+- bins for the
                         mixed), the local moments' modulation along y and x (stripe orientation), the breaking of each
                         symmetry class (axis mirrors, C2, C4, diagonal mirrors); 2. the distance from the reference as
                         given and transposed (the reference's X may be either axis) and the nn errors against the
                         closer one; 3. the trials' kinetic energy on horizontal and vertical bonds (equal in the exact
                         ground state), E_U, their sum against the saved <T|H|T>, and the hole modulation; 4. per run
                         the mixed - trial shift on horizontal and vertical bonds (do the walkers repair the two
                         directions alike?) with E, <T|H|T> and E - E_0. --out X.pdf: moments, bond correlations and
                         bond errors per state; X.npz. A SOURCE may also be a determinant (Ca, Cb; 2026-12-08, the
                         SAFIRE UHF trials): no MPS path, so its h - v is the stripe pattern's alone; table 3 at --u.
                         A SAFIRE run folder (safire_run_to_npz.py) is a run whose estimate row is 'BP' (back-
                         propagated) instead of 'mixed'; with its OneRDM bins (onerdm_blocks) table 3 also gives the
                         BP kinetic energy per bond direction and E_U +- bins. 5. holes, double occupancy and natural
                         occupations of every state with a one-body matrix (trials, BP estimates).

    python error_budget_8x8.py shells /mnt/ceph/users/fnappi/trot_walkers/sq8x8_doped/<run> --reference ref.npy \\
        --trial-szsz /mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8/state_00/dmrg_chi2048_block2_szsz.npz
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

SHELLS = ((1, "1"), (2, "sqrt2"), (4, "2"), (5, "sqrt5"))  # |d|^2 and its name


# ---------------------------------------------------------------- the square lattice (site y * L + x)

def point_group(side):
    """The 8 operations of the open side x side square as site permutations (site y * side + x)."""
    x, y = np.arange(side * side) % side, np.arange(side * side) // side
    r = side - 1
    images = [(x, y), (r - x, y), (x, r - y), (r - x, r - y), (y, x), (r - y, x), (y, r - x), (r - y, r - x)]
    return [b * side + a for a, b in images]


def symmetrize(C, side):
    """C (..., n, n) averaged over the point group: mean_g C[g][:, g]."""
    C = np.asarray(C, dtype=float)
    return np.mean([C[..., p, :][..., :, p] for p in point_group(side)], axis=0)


def shell_pairs(side):
    """{|d|^2: (i, j) index arrays of the pairs i < j at that squared distance} for the four SHELLS."""
    n = side * side
    x, y = np.arange(n) % side, np.arange(n) // side
    d2 = (x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2
    i, j = np.triu_indices(n, 1)
    return {s: (i[d2[i, j] == s], j[d2[i, j] == s]) for s, _ in SHELLS}


# ---------------------------------------------------------------- dmrg

def read_table(path):
    """A header + numbers table (comma or whitespace separated) as {lower-case column name: array}."""
    text = Path(path).read_text().strip().splitlines()
    sep = "," if "," in text[0] else None
    names = [h.strip().lower() for h in text[0].split(sep)]
    rows = [[float(v) for v in line.split(sep)] for line in text[1:] if line.strip() and not line.startswith("#")]
    data = np.array(rows)
    return {name: data[:, k] for k, name in enumerate(names)}


def pick(table, *names):
    for name in names:
        if name in table:
            return table[name]
    raise SystemExit(f"none of the columns {names} in the table ({', '.join(table)})")


def linear_fit(x, y, w=None):
    """Weighted least squares y = a + b x: (a, b, covariance)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    A = np.stack([np.ones_like(x), x], axis=1)
    cov = np.linalg.inv(A.T @ (w[:, None] * A))
    a, b = cov @ (A.T @ (w * y))
    return float(a), float(b), cov


def read_dmrg_lines(path):
    """The DMRG summary format of 00-energies.txt ('D = 32000 E = -44.69741191 (total) ... DW = 9.57e-05' per bond,
    'D = infinity E = ... (+/- ..., total)' for the author's extrapolation): (table, (E_inf, error) or None)."""
    import re

    rows, extrapolated = [], None
    number = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    for line in Path(path).read_text().splitlines():
        m = re.search(rf"D\s*=\s*(\d+)\s+E\s*=\s*({number}).*DW\s*=\s*({number})", line)
        if m:
            rows.append([float(m.group(1)), float(m.group(2)), float(m.group(3))])
            continue
        m = re.search(rf"D\s*=\s*infinity\s+E\s*=\s*({number})\s*\(\+/-\s*({number})", line)
        if m:
            extrapolated = (float(m.group(1)), float(m.group(2)))
    if not rows:
        return None, None
    data = np.array(rows)
    return {"bond": data[:, 0], "energy": data[:, 1], "discarded": data[:, 2]}, extrapolated


def cmd_dmrg(args):
    table, extrapolated = read_dmrg_lines(args.file)
    if table is None:
        table = read_table(args.file)
    elif extrapolated is not None:
        print(f"the file's own extrapolation: E(D = infinity) = {extrapolated[0]:.6f} +- {extrapolated[1]:.6f}")
    bond = pick(table, "bond", "d", "m", "bond_dim", "bond_dimension")
    energy = pick(table, "energy", "e")
    dw = pick(table, "discarded", "discarded_weight", "truncation", "dw", "trunc_err")
    order = np.argsort(bond)
    bond, energy, dw = bond[order], energy[order], dw[order]
    print("bond      energy            discarded")
    for b, e, d in zip(bond, energy, dw):
        print(f"{int(b):6d}  {e:16.10f}  {d:.3e}")
    fits = []
    for k in (3, 4):
        if len(bond) >= k:
            a, slope, _ = linear_fit(dw[-k:], energy[-k:])
            fits.append(a)
            print(f"last {k} bonds: E_0 = {a:.6f} (slope {slope:.2f}; E(largest bond) - E_0 = {energy[-1] - a:+.4f})")
    if len(fits) == 2:
        print(f"E_0 = {np.mean(fits):.5f} +- {abs(fits[0] - fits[1]) / 2:.5f} (half the spread of the two fits)")


# ---------------------------------------------------------------- shells

def load_reference(path, key=None):
    """1/3 <S_i.S_j> from .npy, an .npz key, a block2 _szsz.npz (C, C_x: (C + 2 C_x) / 3), or a text table
    'X1 Y1 X2 Y2 <S(X1,Y1).S(X2,Y2)>' (03-spin-correlation-D32k.txt: the full <S.S>, divided by 3 here; site
    Y * L + X; which axis is x does not matter, every matrix is averaged over the point group)."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix in (".txt", ".dat"):
        rows = np.array([[float(v) for v in line.split()] for line in path.read_text().splitlines()[1:]
                         if line.strip() and not line.lstrip().startswith("#")])
        side = int(rows[:, :4].max()) + 1
        C = np.full((side * side, side * side), np.nan)
        C[(rows[:, 1] * side + rows[:, 0]).astype(int), (rows[:, 3] * side + rows[:, 2]).astype(int)] = rows[:, 4]
        if np.isnan(C).any():
            raise SystemExit(f"{path}: {int(np.isnan(C).sum())} pairs missing")
        return C / 3.0
    with np.load(path) as z:
        if key:
            return np.asarray(z[key])
        if "C" in z.files and "C_x" in z.files:
            return (np.asarray(z["C"]) + 2.0 * np.asarray(z["C_x"])) / 3.0
        raise SystemExit(f"{path}: give --reference-key (keys {', '.join(z.files)})")


def sampling_mask(z, n_blocks):
    """The sampling blocks of a szsz_blocks.npz (open NpzFile): its 'sampling' flags, else the blocks from n_eql on."""
    if "sampling" in z.files and np.size(z["sampling"]) == n_blocks:
        return np.asarray(z["sampling"], bool)
    n_eql = int(z["n_eql"]) if "n_eql" in z.files else 0
    return np.arange(n_blocks) >= min(n_eql, n_blocks - 1)


def run_one_body(path):
    """The sampling blocks' one-body matrices (b, 2, n, n) of a run folder whose szsz_blocks.npz has onerdm_blocks
    (safire_run_to_npz.py: SAFIRE's back-propagated OneRDM), in run_blocks' block order; None without them."""
    path = Path(path)
    blocks_file = path / "szsz_blocks.npz" if path.is_dir() else path
    if not blocks_file.exists():
        return None
    with np.load(blocks_file) as z:
        if "onerdm_blocks" not in z.files:
            return None
        G = np.real(np.asarray(z["onerdm_blocks"]))
        return G[sampling_mask(z, len(z["szsz_blocks"]))]


def run_blocks(path):
    """(sampling szsz blocks (b, n, n), their weights, rotation or None, label) of a run folder or szsz_blocks.npz."""
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    blocks_file = path / "szsz_blocks.npz" if path.is_dir() else path
    if not blocks_file.exists():
        result = folder / "result.npz"
        if not result.exists():
            raise SystemExit(f"{folder}: no szsz_blocks.npz or result.npz")
        blocks_file = result
    with np.load(blocks_file) as z:
        S = np.asarray(z["szsz_blocks"])
        weights = np.asarray(z["block_weights"]) if "block_weights" in z.files else np.ones(len(S))
        keep = sampling_mask(z, len(S))
    weights = weights[-len(S):] if len(weights) >= len(S) else np.ones(len(S))
    rotation = None
    manifest = folder / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        rotation = m.get("rotation_degrees", m.get("rotation"))
    return S[keep], weights[keep], rotation, folder.name


def shell_table(C_bins, weights, ref, side, n_bin):
    """Per shell (L1 mean, its error, relative %, its error) of the weighted mean of C_bins against ref, errors from
    bins of n_bin blocks (each pair's standard error, the pairs taken as independent, as in the .md)."""
    pairs = shell_pairs(side)
    n_blocks = len(C_bins)
    n_bins = max(n_blocks // n_bin, 1)
    used = n_bins * n_bin
    Cb = symmetrize(C_bins[-used:], side)
    wb = weights[-used:]
    bins = np.array([np.average(Cb[k * n_bin:(k + 1) * n_bin], axis=0, weights=wb[k * n_bin:(k + 1) * n_bin])
                     for k in range(n_bins)])
    mean = np.average(bins, axis=0, weights=np.add.reduceat(wb, np.arange(0, used, n_bin)))
    sigma = bins.std(axis=0, ddof=1) / np.sqrt(n_bins) if n_bins > 1 else np.full_like(mean, np.nan)
    ref = symmetrize(ref, side)
    rows = {}
    for s, name in SHELLS:
        i, j = pairs[s]
        diff = np.abs(mean[i, j] - ref[i, j])
        l1, l1_err = diff.mean(), np.sqrt(np.sum(sigma[i, j] ** 2)) / len(i)
        scale = np.abs(ref[i, j]).mean()
        rows[name] = (l1, l1_err, 100 * l1 / scale, 100 * l1_err / scale, len(i), mean[i, j].mean(), ref[i, j].mean())
    return rows


def print_shells(title, rows):
    print(title)
    print("  |d|     pairs  L1 error            relative %       mean C (run / ref)")
    for name, (l1, e1, rel, erel, n, mc, mr) in rows.items():
        print(f"  {name:6s}  {n:5d}  {l1:.5f}({e1:.5f})  {rel:6.1f}({erel:4.1f})  {mc:+.5f} / {mr:+.5f}")


def cmd_shells(args):
    ref = load_reference(args.reference, args.reference_key)
    side = int(round(math.sqrt(ref.shape[0])))
    trial = None
    if args.trial_szsz:
        with np.load(args.trial_szsz) as z:
            trial = {k: np.asarray(z[k]) for k in ("C", "C_x") if k in z.files}
    for run in args.runs:
        S, w, rotation, label = run_blocks(run)
        print_shells(f"{label}: mixed <S^z S^z>, {len(S)} sampling blocks (rotation {rotation})",
                     shell_table(S, w, ref, side, args.bin))
        if trial:
            component = args.trial_component or ("C_x" if rotation and float(rotation) == 90.0 else "C")
            T = trial[component]
            print_shells(f"{label}: the trial's own <S^z S^z> ({component})",
                         shell_table(np.broadcast_to(T, S.shape).copy(), w, ref, side, args.bin))
            print_shells(f"{label}: extrapolated 2 mixed - trial", shell_table(2.0 * S - T, w, ref, side, args.bin))


# ---------------------------------------------------------------- fraction

def cmd_fraction(args):
    labels, e_trial, e, err = [], [], [], []
    for item in args.runs:
        label, *values = item.split(":")
        if len(values) != 3:
            raise SystemExit(f"{item}: LABEL:E_T:E:ERR")
        labels.append(label)
        e_trial.append(float(values[0]))
        e.append(float(values[1]))
        err.append(float(values[2]))
    e_trial, e, err = map(np.array, (e_trial, e, err))
    if len(e) < 2:
        raise SystemExit("two runs at least")
    a, b, cov = linear_fit(e_trial, e, 1.0 / err ** 2)
    e0 = a / (1.0 - b)
    grad = np.array([1.0 / (1.0 - b), a / (1.0 - b) ** 2])  # dE_0 / d(a, b)
    e0_err = float(np.sqrt(grad @ cov @ grad))
    print("run          E_T           E_CPMC          E_CPMC - E_T")
    for label, t, x, s in zip(labels, e_trial, e, err):
        print(f"{label:10s}  {t:12.5f}  {x:12.5f}({s:.5f})  {x - t:+.4f}")
    print(f"surviving fraction b = {b:.3f} +- {np.sqrt(cov[1, 1]):.3f}; reference-free E_0 = {e0:.5f} +- {e0_err:.5f}"
          + ("" if len(e) > 2 else " (two runs: exact solve, the error is from theirs only)"))
    if args.reference is not None:
        for label, t, x in zip(labels, e_trial, e):
            b_ref = (x - args.reference) / (t - args.reference)
            print(f"  against E_ref {args.reference:.5f}: {label} b = {b_ref:.3f}")


# ---------------------------------------------------------------- remeasure

def first_key(z, *prefixes):
    for prefix in prefixes:
        keys = sorted(k for k in z.files if k.startswith(prefix))
        if keys:
            return keys[0]
    return None


LIMIT_FORMS = ("1/m", "power", "exp")


def _bisect(g, target, lo, hi, steps=200):
    """k in [lo, hi] with g(k) = target for a monotone g (geometric bisection), None when target is outside g's range
    there."""
    g_lo, g_hi = g(lo), g(hi)
    if not min(g_lo, g_hi) < target < max(g_lo, g_hi):
        return None
    rising = g_hi > g_lo
    for _ in range(steps):
        mid = math.sqrt(lo * hi)
        if (g(mid) < target) == rising:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def limit_fits(bonds, levels):
    """The measurement-bond limit E_inf from the levels E_m (paired means or medians, bonds ascending) of the largest
    bonds: "1/m", E_inf + A / m through the two largest; "power", E_inf + A m^-p, and "exp", E_inf + A exp(-m / xi),
    through the three largest (p or xi from the ratio of the two steps; None when the steps change sign or do not
    shrink as the form needs). Returns {form: (E_inf, rate) or None}: rate 1 for 1/m, p, xi."""
    m, E = [float(x) for x in bonds], [float(x) for x in levels]
    fits = dict.fromkeys(LIMIT_FORMS)
    if len(m) < 2:
        return fits
    (m2, m3), (e2, e3) = m[-2:], E[-2:]
    fits["1/m"] = (e3 - (e2 - e3) / (m3 / m2 - 1.0), 1.0)
    if len(m) < 3:
        return fits
    m1, d1, d2 = m[-3], E[-3] - e2, e2 - e3
    if d1 * d2 <= 0:
        return fits
    forms = (("power", lambda k, x: x ** -k, 1e-3, 50.0), ("exp", lambda k, x: math.exp(-x / k), 1.0, 1e6))
    for form, basis, lo, hi in forms:
        k = _bisect(lambda k: (basis(k, m1) - basis(k, m2)) / (basis(k, m2) - basis(k, m3)), d1 / d2, lo, hi)
        if k is not None:
            f2, f3 = basis(k, m2), basis(k, m3)
            fits[form] = (e3 - d2 * f3 / (f2 - f3), k)
    return fits


def print_limits(bonds, energies, n):
    """limit_fits of the paired mean E_L over the first n walkers, with jackknife errors (leave one walker out) of
    E_inf and of each bond's E_m - E_inf, and of the paired medians (against the largest bond: robust to a few
    outlier walkers, no errors)."""
    X = np.stack([np.asarray(energies[m][:n], float) for m in bonds], axis=1)  # (n, bonds)
    means = X.mean(axis=0)
    loo = (X.sum(axis=0)[None, :] - X) / (n - 1)  # leave-one-out means
    fits, jack = limit_fits(bonds, means), [limit_fits(bonds, row) for row in loo]
    medians = np.median(X - X[:, -1:], axis=0)
    median_fits = limit_fits(bonds, medians)
    top = ", ".join(str(m) for m in bonds[-3:])
    print(f"measurement-bond limit E_inf from bonds {top} (1/m: the two largest; power, exp: the three), jackknife "
          f"errors over the {n} walkers; E_m - E_inf per bond, also from the paired medians")
    for form in LIMIT_FORMS:
        if fits[form] is None:
            print(f"  {form:5s}: no fit (the steps change sign or do not shrink as this form needs)")
            continue
        e_inf, rate = fits[form]
        ok = [j[form] is not None for j in jack]
        rows = np.array([[j[form][0]] + list(loo[i] - j[form][0]) for i, j in enumerate(jack) if ok[i]])
        err = (np.sqrt((n - 1) / n * np.sum((rows - rows.mean(axis=0)) ** 2, axis=0)) if all(ok)
               else np.full(len(bonds) + 1, np.nan))
        rate_text = {"1/m": "", "power": f", p {rate:.2f}", "exp": f", xi {rate:.1f}"}[form]
        dist = ", ".join(f"m{m} {means[i] - e_inf:+.4f}({err[i + 1]:.4f})" for i, m in enumerate(bonds))
        median = median_fits[form]
        median_text = ("no fit" if median is None
                       else ", ".join(f"m{m} {medians[i] - median[0]:+.4f}" for i, m in enumerate(bonds)))
        print(f"  {form:5s}: E_inf {e_inf:.5f} +- {err[0]:.5f}{rate_text}"
              + ("" if all(ok) else f" ({ok.count(False)} jackknife samples without a fit: no errors)"))
        print(f"         E_m - E_inf: {dist}")
        print(f"         medians:     {median_text}")


def cmd_remeasure(args):
    energies, szsz = {}, {}
    for item in args.files:
        m, path = item.split("=", 1)
        with np.load(path) as z:
            key = first_key(z, "fused_energies@", "energies@")
            if key is None:
                raise SystemExit(f"{path}: no energies (keys {', '.join(z.files)})")
            energies[int(m)] = np.asarray(z[key])
            skey = first_key(z, "fused_szsz@")
            if skey is not None:
                szsz[int(m)] = np.asarray(z[skey])
    bonds = sorted(energies)
    top = bonds[-1]
    n = min(len(energies[m]) for m in bonds)
    print(f"{n} walkers; shifts against bond {top} (paired: mean +- standard error, median)")
    for m in bonds:
        d = energies[m][:n] - energies[top][:n]
        print(f"  bond {m:4d}: mean E_L {np.mean(energies[m][:n]):.6f}, shift {np.mean(d):+.5f} +- "
              f"{np.std(d, ddof=1) / np.sqrt(n):.5f}, median {np.median(d):+.5f}, max |shift| {np.abs(d).max():.4f}")
    if len(bonds) >= 2 and n >= 3:
        print_limits(bonds, energies, n)
    if szsz and top in szsz:
        side = int(round(math.sqrt(szsz[top].shape[-1])))
        pairs = shell_pairs(side)
        for m in sorted(szsz):
            d = symmetrize(szsz[m][:n].mean(axis=0) - szsz[top][:n].mean(axis=0), side)
            shells = ", ".join(f"{name} {d[pairs[s]].mean():+.5f}" for s, name in SHELLS)
            print(f"  bond {m:4d}: szsz shift per shell (mean over pairs) {shells}")
    if args.reference:
        with np.load(args.reference) as z:
            refs = {int(k[len("reference_m"):]): np.asarray(z[k]) for k in z.files if k.startswith("reference_m")}
            uncertainty = np.asarray(z["reference_uncertainty"]) if "reference_uncertainty" in z.files else None
        best = max(refs)
        k = len(refs[best])
        print(f"exact-limit reference: classical energy at bond {best} on the first {k} walkers"
              + ("" if uncertainty is None else f" (its own uncertainty, median {np.median(uncertainty):.1e})"))
        for m in bonds:
            d = energies[m][:k] - refs[best]
            print(f"  bond {m:4d} - reference: mean {np.mean(d):+.5f} +- {np.std(d, ddof=1) / np.sqrt(k):.5f}, "
                  f"median {np.median(d):+.5f}")
        for chi in sorted(refs):
            d = refs[chi] - refs[best]
            print(f"  classical bond {chi:4d} - reference: mean {np.mean(d):+.5f}")


def load_overlaps(path):
    """The 'overlaps' of a profile_6x6_engines.py --stages propagation --save-values file (the walkers' overlaps with the
    trial at that walker bond, as the propagation computes them)."""
    with np.load(path) as z:
        if "overlaps" not in z.files:
            raise SystemExit(f"{path}: no overlaps (keys {', '.join(z.files)})")
        return np.real(np.asarray(z["overlaps"]))


def cmd_reweight(args):
    """The mixed energy of saved (equal-weight) walkers with the importance function the walk used, <T|phi> at walker
    bond --prop-bond, corrected to a better overlap: E = sum r E_L / sum r, r = <T|phi>_better / <T|phi>_prop. The
    walk samples |psi> weighted by its own overlaps; the mixed estimator of the trial needs weights with the trial's
    overlaps, so a walker-dependent truncation factor of the overlaps biases the plain mean sum E_L / n. With the
    walkers' szsz in the file (fused_szsz@), the same for the AF-signed shell means of <S^z S^z>."""
    with np.load(args.energies) as z:
        key = first_key(z, "fused_energies@", "energies@")
        if key is None:
            raise SystemExit(f"{args.energies}: no energies (keys {', '.join(z.files)})")
        energies = np.asarray(z[key])
        skey = first_key(z, "fused_szsz@")
        szsz = np.asarray(z[skey]) if skey is not None else None
    prop = load_overlaps(args.prop)
    for path in args.better:
        better = load_overlaps(path)
        n = min(len(energies), len(prop), len(better))
        E, r = energies[:n], better[:n] / prop[:n]
        flips = int((r <= 0).sum())
        plain = float(E.mean())
        weighted = float(np.sum(r * E) / np.sum(r))
        ess = float(np.sum(r) ** 2 / np.sum(r ** 2))
        jack = np.array([np.sum(np.delete(r * E, i)) / np.sum(np.delete(r, i)) - np.delete(E, i).mean()
                         for i in range(n)])
        err = float(np.sqrt((n - 1) / n * np.sum((jack - jack.mean()) ** 2)))
        print(f"{path} against {args.prop}, {n} walkers: r median {np.median(r):.3f} (min {r.min():.3f}, max "
              f"{r.max():.3f}, relative spread {np.std(r) / np.mean(r):.2f}), {flips} sign flips, effective walkers "
              f"{ess:.1f} of {n}", flush=True)
        print(f"  E_L {key}: plain mean {plain:.5f} +- {E.std(ddof=1) / np.sqrt(n):.5f}, reweighted {weighted:.5f}; "
              f"reweighted - plain {weighted - plain:+.5f} +- {err:.5f} (jackknife)", flush=True)
        if szsz is not None:
            v = walker_shell_means(np.real(szsz[:n]))  # (n, shells + short), AF-signed
            plain_v, rw_v = v.mean(axis=0), (r[:, None] * v).sum(axis=0) / r.sum()
            jack = np.array([(np.delete(r, i)[:, None] * np.delete(v, i, axis=0)).sum(axis=0) / np.delete(r, i).sum()
                             - np.delete(v, i, axis=0).mean(axis=0) for i in range(n)])
            err_v = np.sqrt((n - 1) / n * np.sum((jack - jack.mean(axis=0)) ** 2, axis=0))
            names = [name for _, name in SHELLS] + ["short"]
            print("  szsz AF-signed shell means s_ij C_ij (plain -> reweighted, shift +- jackknife): " + "; ".join(
                f"{nm} {p:+.5f} -> {q:+.5f} ({q - p:+.5f} +- {e:.5f})"
                for nm, p, q, e in zip(names, plain_v, rw_v, err_v)), flush=True)


# ---------------------------------------------------------------- moments

def trial_densities(path):
    """(n_up, n_dn, source) of a trial, sites in trot's order y * L + x: the diagonal of rdm1 (MPS trial files, whose
    rdm1 is the MPS's own unrotated 1-RDM; pyscf uhf.npz), else n_up / n_dn (dmrg_continue.py _szsz.npz), else the
    diagonal of the projector C (C^+ C)^-1 C^+ of the occupied orbitals Ca / Cb (det_cpmc_8x8.py orbitals.npz,
    safire_trial_to_npz.py; sum_k |C_ik|^2 when they are orthonormal)."""
    with np.load(path) as z:
        if "rdm1" in z.files:
            rdm1 = np.asarray(z["rdm1"])
            return np.real(np.diagonal(rdm1[0])).copy(), np.real(np.diagonal(rdm1[1])).copy(), "rdm1"
        if "n_up" in z.files and "n_dn" in z.files:
            return np.asarray(z["n_up"], float), np.asarray(z["n_dn"], float), "n_up/n_dn"
        if "Ca" in z.files and "Cb" in z.files:
            n_up, n_dn = (np.real(np.diagonal(P)).copy() for P in orbital_projectors(z["Ca"], z["Cb"]))
            return n_up, n_dn, "Ca/Cb"
    raise SystemExit(f"{path}: no rdm1, n_up / n_dn or Ca / Cb")


def orbital_projectors(Ca, Cb):
    """(P_up, P_dn) = C (C^+ C)^-1 C^+ per spin: a determinant's 1-RDM for any normalisation of its orbitals."""
    P = []
    for orbitals in (Ca, Cb):
        Cs = np.asarray(orbitals)
        P.append(Cs @ np.linalg.solve(Cs.conj().T @ Cs, Cs.conj().T))
    return P


def spin_rotation_y(beta_deg):
    """R of exp(-i beta S^y), |up> -> cos(beta/2)|up> + sin(beta/2)|dn> (beta in degrees): trot.trial.mps.spin_rotation_y,
    restated so this module stays NumPy-only (tests/test_error_budget_tools.py compares the two). The production runs
    use the SZ trials turned by 90 degrees (ex_6x6_doped_diag.default_rotation)."""
    b = np.deg2rad(float(beta_deg)) / 2.0
    return np.array([[np.cos(b), -np.sin(b)], [np.sin(b), np.cos(b)]])


def rotated_moments(n_up, n_dn, beta_deg):
    """The walkers'-frame densities of an S_z eigenstate turned by beta about y: (n_up', n_dn', <S^x_i>'). With
    U^+ c+_{i,s} U = sum_t R[s, t] c+_{i,t} and no up-down coherence before the turn (trot.trial.mps_rotation.rotated_rdm1),
    n'_s = sum_t R[s, t]^2 n_t and <S^+_i>' = <c+_i,up c_i,dn>' = sum_t R[up, t] R[dn, t] n_t, so the moment
    (0, 0, <S^z_i>) turns into (sin beta <S^z_i>, 0, cos beta <S^z_i>): at 90 degrees n'_up = n'_dn = n_i / 2 (no S^z
    left) and <S^x_i>' = <S^z_i>. n_i, the double occupancy and <S_i^2> do not change."""
    R = spin_rotation_y(beta_deg)
    n = np.stack([np.asarray(n_up, float), np.asarray(n_dn, float)])
    turned = (R ** 2) @ n
    return turned[0], turned[1], (R[0] * R[1]) @ n


def moment_maps(n_up, n_dn):
    """[y, x] maps of the staggered moment (-1)^(x+y) <S^z_i>, of <S^z_i> and of the hole density, and the table row:
    m_s, mean and max |S^z|, antiphase bonds (nearest neighbours whose staggered moments differ in sign, both above
    0.05: the length of the domain walls), holes min / mean / max."""
    side = int(round(math.sqrt(len(n_up))))
    if side * side != len(n_up):
        raise SystemExit(f"{len(n_up)} sites is not a square lattice")
    x, y = np.meshgrid(np.arange(side), np.arange(side))  # [y, x], site y * side + x
    sz = 0.5 * (np.asarray(n_up) - np.asarray(n_dn)).reshape(side, side)
    stag = (-1.0) ** (x + y) * sz
    holes = 1.0 - (np.asarray(n_up) + np.asarray(n_dn)).reshape(side, side)
    big = np.abs(stag) > 0.05
    walls = int(np.sum((stag[:, 1:] * stag[:, :-1] < 0) & big[:, 1:] & big[:, :-1])
                + np.sum((stag[1:, :] * stag[:-1, :] < 0) & big[1:, :] & big[:-1, :]))
    row = dict(N_up=float(np.sum(n_up)), N_dn=float(np.sum(n_dn)), m_s=float(stag.mean()),
               mean_abs=float(np.abs(sz).mean()), max_abs=float(np.abs(sz).max()), walls=walls,
               holes_min=float(holes.min()), holes_mean=float(holes.mean()), holes_max=float(holes.max()))
    return stag, sz, holes, row


def trial_one_body(path):
    """A trial's (2, L, L) one-body matrices for its natural occupations, or None: rdm1 (MPS trial files, pyscf
    uhf.npz), one_body (dmrg_continue.py _szsz.npz), the projectors of Ca / Cb (determinants: occupations 0 and 1).
    gamma and trot's rdm1 = gamma^T have the same eigenvalues."""
    with np.load(path) as z:
        if "rdm1" in z.files:
            return np.asarray(z["rdm1"])
        if "one_body" in z.files:
            return np.asarray(z["one_body"])
        if "Ca" in z.files and "Cb" in z.files:
            return np.stack(orbital_projectors(z["Ca"], z["Cb"]))
    return None


def trial_local_sz2(path):
    """(<(S^z_i)^2>, where) of a trial, or (None, "-"): the diagonal of its <S^z_i S^z_j> (trial_correlations: the
    file's own npdm, a _szsz.npz, a determinant), else of the <stem>_szsz.npz next to an MPS trial file
    (dmrg_continue.py --measure-only, slurm/dmrg_trial_8x8_block2.py). On one site (n_up - n_dn)^2 = n - 2 n_up n_dn,
    so <(S^z_i)^2> = (<n_i> - 2 d_i) / 4 gives the double occupancy d_i = <n_up,i n_dn,i>, and the local moment
    <S_i^2> = 3 <(S^z_i)^2> = 3 (<n_i> - 2 d_i) / 4 in any state."""
    path = Path(path)
    for source in (path, path.with_name(path.stem + "_szsz.npz")):
        if not source.exists():
            continue
        try:
            C, _, what = trial_correlations(source)
        except SystemExit:  # no correlations in this file
            continue
        return np.real(np.diagonal(C)).copy(), (what if source == path else source.name)
    return None, "-"


def natural_stats(gamma, n, fractional=(0.1, 0.9)):
    """One spin's natural occupations (descending, clipped to [0, 1]) and trot.trial.mps.natural_occupation_stats's
    numbers (this module stays NumPy-only): how many lie inside `fractional`, their entropy sum -x ln x - (1 - x)
    ln(1 - x) (0 for a determinant) and the gap between the n-th and (n + 1)-th largest (1 for a determinant)."""
    gamma = np.asarray(gamma)
    occupations = np.clip(np.linalg.eigvalsh(0.5 * (gamma + gamma.conj().T))[::-1].real, 0.0, 1.0)
    inner = occupations[(occupations > 0.0) & (occupations < 1.0)]
    low, high = fractional
    return occupations, dict(fractional=int(np.sum((occupations >= low) & (occupations <= high))),
                             entropy=float(-np.sum(inner * np.log(inner) + (1.0 - inner) * np.log1p(-inner))),
                             gap=float(occupations[n - 1] - occupations[n]) if 0 < n < len(occupations) else 1.0)


def cmd_moments(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, stags, szs, holes_all, ups, dns, doubles, sz2s, naturals, extras = [], [], [], [], [], [], [], [], [], []
    rotations, sx_stags, sx_rows, files = [], [], [], []
    print(f"{'trial':34s} {'source':9s} {'N_up':>6s} {'N_dn':>6s} {'m_s':>7s} {'<|Sz|>':>7s} {'max|Sz|':>7s} "
          f"{'walls':>5s}  holes min / mean / max")
    for item in args.trials:
        label, _, spec = item.rpartition("=")  # labels may contain '=', the paths do not
        file, _, angle = spec.partition("@")  # FILE@DEG: the trial turned by DEG about y (the walkers' frame)
        path = Path(file)
        label = label or path.stem
        beta = float(angle) if angle else 0.0
        n_up, n_dn, source = trial_densities(path)
        sx = np.zeros_like(np.asarray(n_up, float))  # <S^x_i>: 0 for an S_z eigenstate
        if beta:
            n_up, n_dn, sx = rotated_moments(n_up, n_dn, beta)
            source = f"{source}@{angle}"
        stag, sz, holes, row = moment_maps(n_up, n_dn)
        stag_x, _, _, row_x = moment_maps(0.5 * (n_up + n_dn) + sx, 0.5 * (n_up + n_dn) - sx)  # S^x in place of S^z
        rotations.append(beta)
        files.append(file)
        sx_stags.append(stag_x)
        sx_rows.append(row_x)
        labels.append(label)
        stags.append(stag)
        szs.append(sz)
        holes_all.append(holes)
        ups.append(np.asarray(n_up, float))
        dns.append(np.asarray(n_dn, float))
        print(f"{label:34s} {source:9s} {row['N_up']:6.2f} {row['N_dn']:6.2f} {row['m_s']:+7.3f} {row['mean_abs']:7.3f} "
              f"{row['max_abs']:7.3f} {row['walls']:5d}  {row['holes_min']:.3f} / {row['holes_mean']:.3f} / "
              f"{row['holes_max']:.3f}", flush=True)
        sz2, where = trial_local_sz2(path)  # <(S^z_i)^2> = <(S^x_i)^2> on one site: the same after any turn
        sz2s.append(sz2)
        doubles.append(None if sz2 is None else 0.5 * (ups[-1] + dns[-1]) - 2.0 * sz2)
        gamma = trial_one_body(path)
        if gamma is not None and beta:  # the walkers'-frame spin-diagonal blocks (natural_rdm1 "after")
            gamma = np.einsum("st,tij->sij", spin_rotation_y(beta) ** 2, gamma)
        naturals.append(None if gamma is None else [natural_stats(gamma[s], int(round(float(np.sum(n))))) for s, n in
                                                    enumerate((n_up, n_dn))])
        extras.append(where)

    if any(rotations):  # the moments a turn moved out of S^z: <S^x_i> in the walkers' frame
        print(f"\n{'in-plane (S^x)':34s} {'turn':>9s} {'':6s} {'':6s} {'m_s^x':>7s} {'<|Sx|>':>7s} {'max|Sx|':>7s} "
              f"{'walls':>5s}")
        for label, beta, row in zip(labels, rotations, sx_rows):
            print(f"{label:34s} {beta:8g}d {'':6s} {'':6s} {row['m_s']:+7.3f} {row['mean_abs']:7.3f} "
                  f"{row['max_abs']:7.3f} {row['walls']:5d}", flush=True)

    # occupations: double occupancy and local moment from <(S^z_i)^2>, natural occupations from the one-body matrices
    print(f"\n{'occupations':34s} {'d = <n_up n_dn>: mean':>21s} {'min':>7s} {'max':>7s} {'<S_i^2>':>8s}   natural "
          f"(up | dn): in [0.1, 0.9], entropy, gap at N   d from")
    for label, n_up, n_dn, d, sz2, nat, where in zip(labels, ups, dns, doubles, sz2s, naturals, extras):
        if d is None:
            part = f"{'-':>21s} {'-':>7s} {'-':>7s} {'-':>8s}"
        else:
            part = f"{d.mean():21.4f} {d.min():7.4f} {d.max():7.4f} {3.0 * sz2.mean():8.4f}"
            low, high = np.maximum(0.0, n_up + n_dn - 1.0), np.minimum(n_up, n_dn)
            if np.any(d < low - 1e-8) or np.any(d > high + 1e-8):  # max(0, n - 1) <= d <= min(n_up, n_dn)
                where += " (OUT OF BOUNDS: d outside [max(0, n - 1), min(n_up, n_dn)])"
        nat_part = "-" if nat is None else " | ".join(f"{s['fractional']:2d} {s['entropy']:7.3f} {s['gap']:.4f}"
                                                      for _, s in nat)
        print(f"{label:34s} {part}   {nat_part:36s} {where}", flush=True)

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    maps = out.with_suffix(".npz")  # first, so the numbers survive a failed drawing
    side = stags[0].shape[0]
    missing_map = np.full((side, side), np.nan)
    double_maps = [missing_map if d is None else d.reshape(side, side) for d in doubles]
    natural = np.stack([np.full((2, side * side), np.nan) if nat is None else np.stack([o for o, _ in nat])
                        for nat in naturals])
    np.savez(maps, labels=np.array(labels), staggered_sz=np.stack(stags), sz=np.stack(szs), holes=np.stack(holes_all),
             n_up=np.stack(ups), n_dn=np.stack(dns), double=np.stack(double_maps),
             local_moment=np.stack([missing_map if s is None else 3.0 * s.reshape(side, side) for s in sz2s]),
             natural=natural, staggered_sx=np.stack(sx_stags), rotation=np.array(rotations), files=np.array(files))
    print(f"wrote {maps} (maps indexed [trial, y, x]; n_up, n_dn [trial, site]; natural [trial, spin, k], descending; "
          f"nan: not in the file; all in the walkers' frame, each trial turned by its rotation about y)", flush=True)
    hole_max = max(0.05, max(float(h.max()) for h in holes_all))
    panels = [("spin", labels, stags, "RdBu_r", -0.5, 0.5, r"$(-1)^{x+y}\langle S^z_i\rangle$"),
              ("holes", labels, holes_all, "Blues", 0.0, hole_max, r"holes $1 - \langle n_i\rangle$")]
    if any(rotations):
        panels.append(("spin_x", labels, sx_stags, "RdBu_r", -0.5, 0.5, r"$(-1)^{x+y}\langle S^x_i\rangle$"))
    have = [k for k, d in enumerate(doubles) if d is not None]
    if have:  # the trials whose correlations were found
        panels.append(("double", [labels[k] for k in have], [double_maps[k] for k in have], "Purples", 0.0,
                       max(0.05, max(float(np.max(double_maps[k])) for k in have)),
                       r"double occupancy $\langle n_{i\uparrow} n_{i\downarrow}\rangle$"))
    for name, names, values, cmap, vmin, vmax, bar in panels:
        fig = map_grid(plt, names, values, cmap, vmin, vmax, bar, args.cols)
        fig.suptitle(args.title)  # as given; the colour bar names the quantity
        save_figure(fig, out.with_name(f"{out.stem}_{name}{out.suffix}"))
        plt.close(fig)
    if any(nat is not None for nat in naturals):
        fig = natural_figure(plt, labels, naturals, [int(round(float(u.sum()))) for u in ups])
        fig.suptitle(args.title)
        save_figure(fig, out.with_name(f"{out.stem}_natural{out.suffix}"))
        plt.close(fig)


def natural_figure(plt, labels, naturals, n_up):
    """The natural occupations of every trial with one-body matrices, descending: all of them (left) and the ten on
    either side of N_up (right, the first trial's N_up marked); up solid, down dashed, one colour per trial."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    centre = next(n for n, nat in zip(n_up, naturals) if nat is not None)
    for k, (label, nat) in enumerate(zip(labels, naturals)):
        if nat is None:
            continue
        colour = f"C{k % 10}"
        for s, style in ((0, "-"), (1, "--")):
            occupations = nat[s][0]
            index = np.arange(1, len(occupations) + 1)
            for ax in axes:
                ax.plot(index, occupations, style, color=colour, marker=".", markersize=3, linewidth=1,
                        label=label if (s == 0 and ax is axes[0]) else None)
    for ax in axes:
        ax.axvline(centre + 0.5, color="0.6", linewidth=0.8)
        ax.set_xlabel("natural orbital k (occupation descending)")
        ax.set_ylabel("occupation")
        ax.set_ylim(-0.02, 1.02)
    axes[1].set_xlim(centre - 10, centre + 11)
    axes[0].set_title("all (up solid, down dashed)", fontsize=9)
    axes[1].set_title(f"around N_up = {centre}", fontsize=9)
    axes[0].legend(fontsize=7)
    return fig


def map_grid(plt, labels, values, cmap, vmin, vmax, bar, max_cols):
    """One [y, x] map per trial (origin lower: x across, y up), titled by its label only, one shared colour bar."""
    n, side = len(labels), values[0].shape[0]
    cols = min(max_cols, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.7 * cols + 1.2, 2.8 * rows + 0.4), squeeze=False,
                             layout="constrained")
    image = None
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.set_visible(False)
            continue
        image = ax.imshow(values[k], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(labels[k], fontsize=9)
        ax.set_xticks(range(side))
        ax.set_yticks(range(side))
        ax.tick_params(labelsize=6, length=0)
        ax.set_xlabel("x", fontsize=7)
        ax.set_ylabel("y", fontsize=7)
    fig.colorbar(image, ax=axes, shrink=0.8, label=bar)
    return fig


def save_figure(fig, out):
    """fig to out; a PNG that fails falls back to PDF (as plot_cpmc_runs.py: the python/3.12.13 module's matplotlib
    fails rasterizing glyphs, "FT_Render_Glyph ... raster overflow"; a PDF embeds the glyph outlines)."""
    try:
        fig.savefig(out, dpi=150)
    except RuntimeError as error:
        if out.suffix.lower() == ".pdf":
            raise
        print(f"could not draw {out} ({error}); saving a PDF instead", flush=True)
        out = out.with_suffix(".pdf")
        fig.savefig(out)
    print(f"wrote {out}", flush=True)
    return out


# ---------------------------------------------------------------- trialcorr

RANK_METRICS = ("nn", "short", "all", "|dS|", "dS")


def determinant_correlations(Ca, Cb):
    """(C, C_x) = (<S^z_i S^z_j>, <S^x_i S^x_j>), diagonals included, of the unrestricted determinant SD(Ca, Cb) by
    Wick's theorem (a UHF determinant has no up-down contractions). P_s = C_s (C_s^+ C_s)^-1 C_s^+ (any normalisation
    of the orbitals), <c+_is c_js> = P_s[j, i], n_s = diag P_s, m = n_up - n_dn, elementwise products:
        C   = 1/4 [m m^T + diag(n_up + n_dn) - |P_up|^2 - |P_dn|^2]
        C_x = 1/4 [diag(n_up + n_dn) - 2 Re(P_up^* P_dn)]
    (<S^+_i S^-_j> = <c+_i,up c_j,up> <c_i,dn c+_j,dn>). Both diagonals are (n_up + n_dn - 2 n_up n_dn) / 4."""
    P = []
    for orbitals in (Ca, Cb):
        Cs = np.asarray(orbitals)
        P.append(Cs @ np.linalg.solve(Cs.conj().T @ Cs, Cs.conj().T))
    n_up, n_dn = (np.real(np.diag(p)) for p in P)
    m = n_up - n_dn
    diag = np.diag(n_up + n_dn)
    C = 0.25 * (np.outer(m, m) + diag - np.abs(P[0]) ** 2 - np.abs(P[1]) ** 2)
    C_x = 0.25 * (diag - 2.0 * np.real(np.conj(P[0]) * P[1]))
    return C, C_x


def trial_correlations(source, nelec=None, side=None):
    """(C, C_x, what) of a trial in its own frame (before any rotation), sites y * L + x. source is 'free' (the
    closed-shell free-electron determinant of the open side x side square, det_cpmc_8x8.free_electron_orbitals:
    needs nelec and side) or an npz with
      expect_szsz, expect_spsm  an MPS trial file with its npdm (dmrg_trial_su2_block2.py --expectations all):
                                C = szsz, C_x = (spsm + spsm^T) / 4 off the diagonal (<S^-_i S^+_j> = <S^+_j S^-_i>
                                for i != j), diag C_x = diag C (<(S^x_i)^2> = <(S^z_i)^2> on one site);
      C, C_x                    dmrg_continue.py --measure-only's _szsz.npz;
      Ca, Cb                    a determinant (det_cpmc_8x8.py orbitals.npz, pyscf uhf.npz, safire_trial_to_npz.py)."""
    if str(source) == "free":
        if nelec is None or side is None:
            raise SystemExit("the free-electron trial needs nelec and side")
        from trot.gmps.det_cpmc_8x8 import free_electron_orbitals, square_h1

        return (*determinant_correlations(*free_electron_orbitals(square_h1(int(side)), tuple(nelec))),
                "free electron")
    with np.load(source) as z:
        if "expect_szsz" in z.files and "expect_spsm" in z.files:
            C = np.real(np.asarray(z["expect_szsz"]))
            spsm = np.asarray(z["expect_spsm"])
            C_x = np.real(0.25 * (spsm + spsm.T))
            np.fill_diagonal(C_x, np.diag(C))
            return C, C_x, "trial npdm"
        if "C" in z.files and "C_x" in z.files:
            return np.asarray(z["C"], float), np.asarray(z["C_x"], float), "_szsz.npz"
        if "Ca" in z.files and "Cb" in z.files:
            Ca, Cb = np.asarray(z["Ca"]), np.asarray(z["Cb"])
            if nelec is not None and (Ca.shape[1], Cb.shape[1]) != tuple(nelec):
                raise SystemExit(f"{source}: {Ca.shape[1]} + {Cb.shape[1]} electrons, not {tuple(nelec)}")
            return (*determinant_correlations(Ca, Cb), "determinant")
    raise SystemExit(f"{source}: no expect_szsz / expect_spsm, C / C_x or Ca / Cb (an MPS trial file without its "
                     "npdm: dmrg_continue.py --start FILE --measure-only writes FILE's _szsz.npz)")


def resolve_entry(item):
    """A manifest entry -> dict(label, family, source, rotation, energy, error, corrected, corrected_error, nelec,
    side, spin_square, job, note). 'run': a det_cpmc_8x8.py output folder, whose manifest.json and result.npz give the
    trial (trial_szsz.npz in the folder, the --symmetrize trial's C and C_x; else orbitals.npz in the folder, else the
    manifest's orbitals file, else the free-electron determinant), the
    rotation, the energy and its error, nelec, side and the job (family 'det'); keys of the entry itself win, 'trial'
    naming the source."""
    entry = dict(family="mps", rotation=0.0, corrected=None, corrected_error=None, nelec=None, side=None,
                 spin_square=None, job=None, note="")
    run = item.get("run")
    if run:
        folder = Path(run)
        m = json.loads((folder / "manifest.json").read_text())
        with np.load(folder / "result.npz") as z:
            energy, error = float(z["energy"]), float(z["energy_err"])
        orbitals, projected = folder / "orbitals.npz", folder / "trial_szsz.npz"
        if projected.exists():  # --symmetrize: the projected trial's own C, C_x
            source = str(projected)
        else:
            source = str(orbitals) if orbitals.exists() else (m.get("orbitals") or
                                                              ("free" if m.get("trial") == "free" else None))
        entry.update(family="det", source=source, rotation=float(m.get("rotation") or 0.0), energy=energy,
                     error=error, nelec=m.get("nelec"), side=m.get("side"), spin_square=m.get("spin_square"),
                     job=m.get("job"), run=str(folder))
    entry.update({k: v for k, v in item.items() if k not in ("run", "trial")})
    if "trial" in item:
        entry["source"] = item["trial"]
    for key in ("label", "source", "energy", "error"):
        if entry.get(key) is None:
            raise SystemExit(f"manifest entry {item}: no {key}")
    return entry


def correlation_views(C, C_x, rotation):
    """{'seen': the <S^z S^z> in the walkers' frame (C_x for a trial turned by 90 degrees about y, C otherwise),
    'full': 1/3 <S_i.S_j> = (C + 2 C_x) / 3 (rotation invariant, the reference's quantity; S_z conserving trials)}."""
    seen = C_x if rotation is not None and float(rotation) == 90.0 else C
    return {"seen": seen, "full": (C + 2.0 * C_x) / 3.0}


def correlation_metrics(T, ref, side):
    """Distances of a correlation matrix T from ref, both averaged over the point group, pairs i < j only: the L1
    errors mean |T - ref| per shell ('shell_1' ...), of |d| = 1 ('nn'), of the four shells together ('short', 474
    pairs on the 8x8) and of every pair ('all'); S' = (1/N) sum_{i != j} (-1)^(x_i + y_i + x_j + y_j) C_ij (the
    staggered structure factor without its diagonal) of both, 'dS' = S'_T - S'_ref (> 0: more antiferromagnetic
    than the reference) and '|dS|'."""
    n = side * side
    T, ref = symmetrize(T, side), symmetrize(ref, side)
    diff = np.abs(T - ref)
    pairs = shell_pairs(side)
    short = tuple(np.concatenate([pairs[s][k] for s, _ in SHELLS]) for k in (0, 1))
    i, j = np.triu_indices(n, 1)
    stag = (-1.0) ** (np.arange(n) % side + np.arange(n) // side)
    off = 1.0 - np.eye(n)
    s_trial, s_ref = (float(stag @ (M * off) @ stag) / n for M in (T, ref))
    out = {f"shell_{name}": float(diff[pairs[s]].mean()) for s, name in SHELLS}
    out.update(nn=out["shell_1"], short=float(diff[short].mean()), all=float(diff[i, j].mean()), S_trial=s_trial,
               S_ref=s_ref, dS=s_trial - s_ref, **{"|dS|": abs(s_trial - s_ref)})
    return out


def average_ranks(x):
    """Ranks 0 .. n-1 of x, ties sharing their mean rank."""
    x = np.asarray(x, float)
    ranks = np.empty(len(x))
    ranks[np.argsort(x, kind="mergesort")] = np.arange(len(x), dtype=float)
    for value in np.unique(x):
        tie = x == value
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return ranks


def spearman(x, y, n_perm=20000, seed=0):
    """Spearman's rank correlation of x and y and its two-sided permutation p-value (n_perm random permutations of
    y's ranks); NaN for fewer than 3 points or a constant variable."""
    rx, ry = average_ranks(x), average_ranks(y)
    if len(rx) < 3 or np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan"), float("nan")
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    rp = ry[np.argsort(rng.random((n_perm, len(ry))), axis=1)]
    rxc, rpc = rx - rx.mean(), rp - rp.mean(axis=1, keepdims=True)
    null = (rpc @ rxc) / (np.linalg.norm(rpc, axis=1) * np.linalg.norm(rxc))
    return rho, float((np.sum(np.abs(null) >= abs(rho) - 1e-12) + 1) / (n_perm + 1))


def cmd_trialcorr(args):
    manifest = json.loads(args.manifest.read_text())
    e0 = args.e0 if args.e0 is not None else float(manifest["e0"])
    ref = load_reference(args.reference, args.reference_key)
    side = int(round(math.sqrt(ref.shape[0])))
    targets = {"reference": ref}
    for run in args.target_run:  # det CPMC runs near E_0: their extrapolated <S^z S^z> = 2 mixed - trial
        S, w, _, label = run_blocks(run)
        e = resolve_entry({"label": label, "run": str(run)})
        C, C_x, _ = trial_correlations(e["source"], e["nelec"], e["side"] or side)
        targets[f"extrap:{label}"] = 2.0 * np.average(S, axis=0, weights=w) - correlation_views(C, C_x,
                                                                                                e["rotation"])["seen"]
        print(f"target extrap:{label}: {run} ({len(S)} sampling blocks, its trial {e['source']}, rotation "
              f"{e['rotation']:g})", flush=True)
    rows = []
    for item in manifest["trials"]:
        e = resolve_entry(item)
        C, C_x, what = trial_correlations(e["source"], e["nelec"], e["side"] or side)
        if C.shape != ref.shape:
            raise SystemExit(f"{e['label']}: correlations {C.shape}, reference {ref.shape}")
        s2 = float(C.sum() + 2.0 * C_x.sum())
        if e["spin_square"] is not None and abs(s2 - float(e["spin_square"])) > 1e-6 * max(1.0, abs(s2)):
            raise SystemExit(f"{e['label']}: <S^2> from the correlations {s2:.8f}, its run's {e['spin_square']:.8f}")
        views = correlation_views(C, C_x, e["rotation"])
        bias = e["energy"] - e0
        best = bias if e["corrected"] is None else float(e["corrected"]) - e0
        metrics = {t: {v: correlation_metrics(M, T, side) for v, M in views.items()} for t, T in targets.items()}
        rows.append(dict(e, what=what, s2=s2, bias=bias, best=best, metrics=metrics))

    print(f"\nE_0 = {e0}; bias = E - E_0, best = the corrected MPS-CPMC value (production + measurement-bond limit + "
          "reweighting, one snapshot) where the manifest gives one\n")
    for target in targets:
        print(f"against {target} (L1 errors per pair; dS = S'(pi,pi) of the trial minus the target's, "
              f"target S' = {rows[0]['metrics'][target]['full']['S_ref']:+.4f})")
        head = "   ".join(" ".join(f"{name:>8s}" for name in (f"{v}: nn", "short", "all", "dS"))
                           for v in ("seen", "full"))
        print(f"  {'trial':30s} {'fam':3s} {'rot':>3s} {'E':>15s} {'bias':>6s} {'best':>6s} {'<S^2>':>6s}  {head}")
        for r in rows:
            m = r["metrics"][target]
            cols = "   ".join(" ".join(f"{m[v][k]:8.4f}" for k in ("nn", "short", "all", "dS"))
                               for v in ("seen", "full"))
            print(f"  {r['label']:30s} {r['family']:3s} {r['rotation']:3.0f} {r['energy']:9.3f}({r['error']:.3f}) "
                  f"{r['bias']:+6.2f} {r['best']:+6.2f} {r['s2']:6.2f}  {cols}", flush=True)
        print()

    groups = {"det": ([r for r in rows if r["family"] == "det"], "bias"),
              "mps raw": ([r for r in rows if r["family"] == "mps"], "bias"),
              "mps best": ([r for r in rows if r["family"] == "mps"], "best"),
              "all best": (rows, "best")}
    print("Spearman's rank correlation of each metric with the bias (permutation p-value); a criterion that works: "
          "rho near +1 in the det column (exact overlaps) and the same sign for the MPS trials")
    print(f"  {'target / view / metric':34s}" + "".join(f"{f'{g} (n={len(rs)})':>21s}" for g, (rs, _) in groups.items()))
    rankings = []
    for target in targets:
        for view in ("seen", "full"):
            for metric in RANK_METRICS:
                line = f"  {f'{target} {view} {metric}':34s}"
                for group, (rs, key) in groups.items():
                    rho, p = spearman([r["metrics"][target][view][metric] for r in rs], [r[key] for r in rs])
                    rankings.append(dict(target=target, view=view, metric=metric, group=group, rho=rho, p=p,
                                         n=len(rs)))
                    line += f"{rho:+11.2f} (p {p:.3f})" if np.isfinite(rho) else f"{'-':>21s}"
                print(line, flush=True)

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(e0=e0, manifest=str(args.manifest), reference=str(args.reference),
                                   targets=list(targets), trials=rows, rankings=rankings), indent=1, default=str))
    print(f"\nwrote {out}", flush=True)


# ---------------------------------------------------------------- szszdiag

def af_sign(side):
    """s_ij = (-1)^(x_i + y_i + x_j + y_j) (sites y side + x): s_ij C_ij > 0 for antiferromagnetic correlation."""
    st = (-1.0) ** (np.arange(side * side) % side + np.arange(side * side) // side)
    return np.outer(st, st)


def shell_index(side):
    """[(name, (i, j))] for the four SHELLS and 'short' (their pairs together: 474 on the 8x8)."""
    pairs = shell_pairs(side)
    out = [(name, pairs[s]) for s, name in SHELLS]
    out.append(("short", tuple(np.concatenate([pairs[s][k] for s, _ in SHELLS]) for k in (0, 1))))
    return out


def walker_shell_means(S):
    """(..., 5): for matrices S (..., L, L) the AF-signed mean s_ij C_ij of their point-group average over each shell
    and over the four shells' pairs ('short')."""
    S = np.asarray(S, dtype=float)
    side = int(round(math.sqrt(S.shape[-1])))
    signed = af_sign(side) * symmetrize(S, side)
    return np.stack([signed[..., i, j].mean(axis=-1) for _, (i, j) in shell_index(side)], axis=-1)


def outlier_blocks(S, ref_sym, n_mad):
    """(keep mask, per-block values, median, MAD): per block the AF-signed error over the four shells against ref_sym
    (walker_shell_means' 'short'); a block more than n_mad MADs from the median is an outlier (szszdiag, aniso)."""
    v = walker_shell_means(np.asarray(S) - ref_sym)[:, -1]
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    bad = np.abs(v - med) > n_mad * max(mad, 1e-12)
    return ~bad, v, med, mad


def binned(values, weights, n_bin):
    """(weighted mean, standard error) of per-block values (b, ...): bins of n_bin blocks, as shell_table."""
    b = len(values)
    n_bins = max(b // n_bin, 1)
    used = n_bins * n_bin
    v, w = np.asarray(values)[-used:], np.asarray(weights, dtype=float)[-used:]
    bins = np.array([np.average(v[k * n_bin:(k + 1) * n_bin], axis=0, weights=w[k * n_bin:(k + 1) * n_bin])
                     for k in range(n_bins)])
    mean = np.average(bins, axis=0, weights=np.add.reduceat(w, np.arange(0, used, n_bin)))
    err = bins.std(axis=0, ddof=1) / np.sqrt(n_bins) if n_bins > 1 else np.full_like(mean, np.nan)
    return mean, err


def run_trial(folder):
    """The trial of a run folder and the run's energies: dict(source, rotation, nelec, side, e_trial, energy, error).
    MPS-CPMC (manifest trial_file): that file if it holds its npdm (expect_szsz, expect_spsm), else the <stem>_szsz.npz
    next to it; e_trial its saved <T|H|T>. det_cpmc_8x8.py: resolve_entry's orbitals (or 'free'), e_trial the
    manifest's E_det."""
    folder = Path(folder)
    m = json.loads((folder / "manifest.json").read_text()) if (folder / "manifest.json").exists() else {}
    energy = error = None
    if (folder / "result.npz").exists():
        with np.load(folder / "result.npz") as z:
            if "energy" in z.files:
                energy = float(np.real(z["energy"]))
                error = float(z["energy_err"]) if "energy_err" in z.files else None
    if "trial_file" in m:
        path = Path(m["trial_file"])
        source, e_trial = path.with_name(path.stem + "_szsz.npz"), None
        if path.exists():
            with np.load(path) as z:
                if "energy" in z.files:
                    e_trial = float(z["energy"])
                if "expect_szsz" in z.files and "expect_spsm" in z.files:
                    source = path
        rotation = m.get("rotation_degrees", m.get("rotation"))
        return dict(source=source, rotation=float(rotation or 0.0), nelec=None, side=None, e_trial=e_trial,
                    energy=energy, error=error, observable="szsz", estimator="mixed")
    entry = resolve_entry({"label": folder.name, "run": str(folder)})
    e_det = m.get("e_det", m.get("E_det"))
    return dict(source=entry["source"], rotation=float(entry["rotation"] or 0.0), nelec=entry["nelec"],
                side=entry["side"], e_trial=None if e_det is None else float(e_det), energy=entry["energy"],
                error=entry["error"], observable=m.get("observable", "szsz"), estimator=m.get("estimator", "mixed"))


def bond_maps(M, side):
    """(horizontal (side, side-1), vertical (side-1, side)) of the nearest-neighbour entries M[i, j] (sites y side + x):
    h[y, x] for the bond (x, y)-(x+1, y), v[y, x] for (x, y)-(x, y+1)."""
    idx = np.arange(side * side).reshape(side, side)
    return M[idx[:, :-1], idx[:, 1:]], M[idx[:-1, :], idx[1:, :]]


def bond_map_figure(plt, columns, rows, side, title):
    """One panel per (row, column): the lattice's nearest-neighbour bonds coloured by their value (diverging, shared
    scale, 0 white); columns = [(label, {row: (h, v)})], rows = row names."""
    from matplotlib.collections import LineCollection

    vmax = max(max(float(np.abs(h).max()), float(np.abs(v).max())) for _, maps in columns for h, v in maps.values())
    vmax = max(vmax, 1e-6)
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(2.3 * len(columns) + 1.3, 2.4 * len(rows) + 0.6),
                             squeeze=False, layout="constrained")
    collection = None
    for c, (label, maps) in enumerate(columns):
        for r, row in enumerate(rows):
            ax = axes[r, c]
            h, v = maps[row]
            segments, values = [], []
            for y in range(side):
                for x in range(side - 1):
                    segments.append([(x, y), (x + 1, y)])
                    values.append(h[y, x])
            for y in range(side - 1):
                for x in range(side):
                    segments.append([(x, y), (x, y + 1)])
                    values.append(v[y, x])
            collection = LineCollection(segments, array=np.asarray(values), cmap="RdBu", linewidths=3.0)
            collection.set_clim(-vmax, vmax)
            ax.add_collection(collection)
            ax.set_xlim(-0.5, side - 0.5)
            ax.set_ylim(-0.5, side - 0.5)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(label, fontsize=8)
            if c == 0:
                ax.set_ylabel(row, fontsize=9)
    fig.colorbar(collection, ax=axes, shrink=0.7,
                 label=r"$s_{ij}(C_{ij} - C^{\rm ref}_{ij})$ on nearest-neighbour bonds ($>0$: more AF)")
    fig.suptitle(title, fontsize=10)
    return fig


def cmd_szszdiag(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = load_reference(args.reference, args.reference_key)
    side = int(round(math.sqrt(ref.shape[0])))
    ref_sym = symmetrize(ref, side)
    sign = af_sign(side)
    index = shell_index(side)
    names = [name for name, _ in index]

    def seen_trial(folder):  # the trial's own correlations in the run's observable (1/3 <S.S> for SAFIRE's runs)
        t = run_trial(folder)
        C, C_x, what = trial_correlations(t["source"], t["nelec"], t["side"] or side)
        view = "full" if t["observable"] == "S.S/3" else "seen"
        return t, correlation_views(C, C_x, t["rotation"])[view], what

    targets = {"D32k": ref_sym}
    for item in args.target_run:
        label, _, folder = str(item).rpartition("=")
        S, w, _, fname = run_blocks(folder)
        _, T, _ = seen_trial(folder)
        targets[f"extrap:{label or fname}"] = symmetrize(2.0 * np.average(np.real(S), axis=0, weights=w) - T, side)
    print(f"reference {args.reference}; asymmetry of the reference (largest |C - its point-group average|) "
          f"{float(np.abs(ref - ref_sym).max()):.1e}; targets: {', '.join(targets)}")
    print("s_ij = (-1)^(x_i+y_i+x_j+y_j); 'signed' = mean of s_ij (C_ij - C_ref) over the pairs (> 0: more "
          "antiferromagnetic than the target); 'mixed' = <T|O|W>/<T|W>, 'BP' = back-propagated (SAFIRE, or trot's "
          "det_cpmc_8x8.py --bp-tau: 1/3 <S.S>)" + ("; extrapolated = 2 mixed - trial (first order in the trial's error: only for precise "
                          "trials)" if args.extrapolated else ""))

    runs = []
    for item in args.runs:
        label, _, folder = str(item).rpartition("=")
        S, w, _, fname = run_blocks(folder)
        t, T, what = seen_trial(folder)
        runs.append(dict(label=label or fname, folder=str(folder), S=np.real(np.asarray(S)), w=np.asarray(w), T=T,
                         what=what, **t))
        runs[-1]["est"] = "BP" if t["estimator"] == "back-propagated" else "mixed"
        e = "-" if t["energy"] is None else f"{t['energy']:.4f}({t['error'] or 0:.4f})"
        et = "-" if t["e_trial"] is None else f"{t['e_trial']:.4f}"
        print(f"run {runs[-1]['label']}: {folder}, {len(S)} sampling blocks, rotation {t['rotation']:g}, E {e}, "
              f"<T|H|T> {et}, estimator {t['estimator']} ({t['observable']}), trial correlations from "
              f"{t['source']} ({what})")
        # outlier blocks: the per-block AF-signed error over the four shells against D32k, beyond --outlier MADs
        keep, v, med, mad = outlier_blocks(runs[-1]["S"], ref_sym, args.outlier)
        bad = ~keep
        runs[-1]["keep"] = keep
        print(f"  per-block 'short' signed error: median {med:+.5f}, MAD {mad:.5f}, range [{v.min():+.4f}, "
              f"{v.max():+.4f}]; {int(bad.sum())} blocks beyond {args.outlier:g} MAD"
              + (f" (sampling blocks {', '.join(str(k + 1) for k in np.flatnonzero(bad))}: "
                 + ", ".join(f"{x:+.3f}" for x in v[bad]) + ")" if bad.any() else ""), flush=True)

    out = {}
    for tname, target in targets.items():
        print(f"\nagainst {tname}: per shell L1 mean |C - C_t| / signed mean s (C - C_t) (+- bins of {args.bin})")
        print(f"  {'run':24s} {'estimator':12s} " + " ".join(f"{n + ' L1':>9s} {n + ' signed':>18s}" for n in names))
        for run in runs:
            T, S, w, keep, est = run["T"], run["S"], run["w"], run["keep"], run["est"]
            extrap = args.extrapolated and est == "mixed"
            variants = [("trial", None, None), (est, S, w)] + ([("extrapolated", 2.0 * S - T, w)] if extrap else [])
            if not keep.all():  # the same without the outlier blocks, and the per-pair median over the blocks
                variants += [(f"{est} clean", S[keep], w[keep])]
                variants += [("extrap clean", 2.0 * S[keep] - T, w[keep])] if extrap else []
                variants += [(f"{est} median", "median", None)]
            for est, blocks, weights in variants:
                if blocks is None or isinstance(blocks, str):
                    X = T if blocks is None else np.median(S, axis=0)
                    M = symmetrize(X, side)
                    signed, err = walker_shell_means((X - target)[None])[0], np.full(len(names), np.nan)
                else:
                    signed, err = binned(walker_shell_means(blocks - target), weights, args.bin)
                    M = symmetrize(np.average(blocks, axis=0, weights=weights), side)
                l1 = np.array([np.abs(M[i, j] - target[i, j]).mean() for _, (i, j) in index])
                out[f"{run['label']}|{tname}|{est}"] = dict(l1=l1.tolist(), signed=signed.tolist(), err=err.tolist())
                cols = " ".join(f"{a:9.5f} {b:+9.5f}({c:.5f})" if np.isfinite(c) else f"{a:9.5f} {b:+9.5f}{'':9s}"
                                for a, b, c in zip(l1, signed, err))
                print(f"  {run['label'][:24]:24s} {est:12s} {cols}", flush=True)

    print("\nwhere the error sits (against D32k, unsymmetrised run): AF-signed nearest-neighbour error, horizontal "
          "bonds "
          "averaged over rows by column x+1/2, vertical bonds over columns by row y+1/2")
    columns, arrays = [], {}
    for run in runs:
        T, S, w, keep = run["T"], run["S"], run["w"], run["keep"]
        M = np.average(S[keep], axis=0, weights=w[keep])  # without the outlier blocks
        maps = {}
        estimates = [("trial", "trial", T), (run["est"], "estimate", M)]
        if args.extrapolated and run["est"] == "mixed":
            estimates.append(("extrapolated", "extrapolated", 2.0 * M - T))
        for est, row, X in estimates:
            h, v = bond_maps(sign * (X - ref_sym), side)
            maps[row] = (h, v)
            arrays[f"{run['label']}__{est}"] = X
            arrays[f"{run['label']}__{est}_h"] = h
            arrays[f"{run['label']}__{est}_v"] = v
            print(f"  {run['label'][:24]:24s} {est:12s} by x: " + " ".join(f"{a:+.4f}" for a in h.mean(axis=0))
                  + "   by y: " + " ".join(f"{a:+.4f}" for a in v.mean(axis=1))
                  + f"   all h {h.mean():+.4f} v {v.mean():+.4f} h-v {h.mean() - v.mean():+.4f}", flush=True)
        columns.append((run["label"], maps))
    target_out = args.out.with_suffix(".npz")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target_out, reference=ref_sym, labels=np.array([r["label"] for r in runs]), shells=np.array(names),
             tables=json.dumps(out), **arrays)
    print(f"wrote {target_out}")
    rows = ["trial", "estimate"] + (["extrapolated"] if all("extrapolated" in m for _, m in columns) else [])
    fig = bond_map_figure(plt, columns, rows, side, f"nearest-neighbour spin-correlation errors against "
                                                    f"{Path(args.reference).name} (symmetrised); estimate = mixed "
                                                    f"or back-propagated (per run's manifest)")
    save_figure(fig, args.out)
    plt.close(fig)


# ---------------------------------------------------------------- aniso

# point_group's order: E, x -> r - x, y -> r - y, C2, x <-> y, the two quarter turns, the antidiagonal mirror
OPERATION_CLASSES = (("axis", (1, 2)), ("C2", (3,)), ("C4", (5, 6)), ("diag", (4, 7)))
TRANSPOSE = 4


def nn_bonds(side):
    """((i, j) of the horizontal bonds (x, y)-(x+1, y), (i, j) of the vertical bonds (x, y)-(x, y+1)), sites y side + x,
    in bond_maps' order. The MPS path of the trials and walkers runs along x (site y side + x), so a horizontal bond
    joins neighbours on the path and a vertical bond sites side apart."""
    idx = np.arange(side * side).reshape(side, side)
    return (idx[:, :-1].ravel(), idx[:, 1:].ravel()), (idx[:-1, :].ravel(), idx[1:, :].ravel())


def permuted(M, perm):
    """M (..., n, n) with both site indices permuted, M'[i, j] = M[perm[i], perm[j]] (symmetrize's convention)."""
    return np.asarray(M)[..., perm, :][..., :, perm]


def af_nn(M, side):
    """(mean of -M_ij over the horizontal bonds, over the vertical bonds) of M (..., n, n): > 0 antiferromagnetic."""
    (hi, hj), (vi, vj) = nn_bonds(side)
    M = np.asarray(M)
    return -M[..., hi, hj].mean(axis=-1), -M[..., vi, vj].mean(axis=-1)


def modulation(values, side):
    """(std over y of the row means, std over x of the column means) of site values: a pattern of stripes running
    along x (rows of holes) is modulated along y (first number large), stripes along y the other way."""
    grid = np.asarray(values, dtype=float).reshape(side, side)
    return float(grid.mean(axis=1).std()), float(grid.mean(axis=0).std())


def symmetry_breaking(M, side, pairs):
    """{class: mean |M_ij - (g M)_ij| over pairs, averaged over the class's operations} (OPERATION_CLASSES; 'axis' the
    mirrors x -> -x and y -> -y, 'diag' the diagonal mirrors): stripes along one axis keep 'axis' and C2 and break C4
    and 'diag'. 0 for every class in the exact (non-degenerate) ground state of the open square."""
    perms = point_group(side)
    i, j = pairs
    return {name: float(np.mean([np.abs(M[i, j] - permuted(M, perms[k])[i, j]).mean() for k in ops]))
            for name, ops in OPERATION_CLASSES}


def trial_energy_parts(path, u_determinant=8.0):
    """(gamma (2, n, n), gamma_s[i, j] = <c+_is c_js>, h1, u (n,), saved energy or None) of an MPS trial file with its
    npdm (expect_one_body) or a dmrg_continue.py _szsz.npz (one_body), both with h1 and u; of a determinant (Ca, Cb:
    pyscf uhf.npz, safire_trial_to_npz.py, det_cpmc_8x8.py orbitals.npz) its projectors on the open square
    (det_cpmc_8x8.square_h1) at U = u_determinant (the files carry no U), energy None (the sum is <D|H|D>); None for
    anything else. (Named apart from the moments' trial_one_body, which returns the matrix alone.)"""
    if str(path) == "free" or not Path(path).exists():
        return None
    with np.load(path) as z:
        key = next((k for k in ("expect_one_body", "one_body") if k in z.files), None)
        if key is not None and "h1" in z.files and "u" in z.files:
            gamma = np.real(np.asarray(z[key], dtype=complex))
            h1 = np.real(np.asarray(z["h1"], dtype=complex))
            u = np.broadcast_to(np.asarray(z["u"], dtype=float), (gamma.shape[-1],))
            energy = float(np.real(z["energy"])) if "energy" in z.files else None
            return gamma, h1, u, energy
        if "Ca" not in z.files or "Cb" not in z.files:
            return None
        gamma = np.real(np.stack(orbital_projectors(z["Ca"], z["Cb"])))  # real orbitals: P = P^T = gamma
    from trot.gmps.det_cpmc_8x8 import square_h1

    n = gamma.shape[-1]
    side = int(round(math.sqrt(n)))
    if side * side != n:
        raise SystemExit(f"{path}: {n} sites is not a square lattice")
    return gamma, square_h1(side), np.full(n, float(u_determinant)), None


def energy_by_direction(gamma, h1, u, C, side):
    """The energy of a state split by bond direction: dict(kin_h, kin_v, kin_other, E_U, total, n, d) from its one-body
    matrices gamma and its own <S^z_i S^z_j> C: a bond's kinetic energy h1_ij <c+_i c_j> + h1_ji <c+_j c_i> summed over
    spins, the horizontal and the vertical bonds apart (equal in a state with the x <-> y symmetry), kin_other the
    rest of h1 (0 on the plain square); d_i = <n_i,up n_i,dn> = n_i / 2 - 2 C_ii, E_U = sum_i u_i d_i."""
    h = h1 if h1.ndim == 3 else np.stack([h1, h1])
    K = h[0] * gamma[0] + h[1] * gamma[1]  # K[i, j] = sum_s h1_s[i, j] <c+_is c_js>
    (hi, hj), (vi, vj) = nn_bonds(side)
    kin_h = float(np.sum(K[hi, hj] + K[hj, hi]))
    kin_v = float(np.sum(K[vi, vj] + K[vj, vi]))
    n = np.diag(gamma[0]) + np.diag(gamma[1])
    d = 0.5 * n - 2.0 * np.diag(C)
    E_U = float(np.dot(u, d))
    return dict(kin_h=kin_h, kin_v=kin_v, kin_other=float(K.sum()) - kin_h - kin_v, E_U=E_U,
                total=float(K.sum()) + E_U, n=n, d=d)


def aniso_figure(plt, states, side, title):
    """One row per state: its local moments n_i - 2 d_i (4 C_ii: the probability of a singly occupied site; holes and
    doublons dark), its AF-signed nearest-neighbour correlations -C_ij on the bonds, and their AF-signed error against
    the reference in the orientation that matches the state best (none for the reference itself)."""
    from matplotlib.collections import LineCollection

    fig, axes = plt.subplots(len(states), 3, figsize=(8.6, 2.45 * len(states) + 0.7), squeeze=False,
                             layout="constrained")
    m_lo = min(float(s["moments"].min()) for s in states)
    m_hi = max(float(s["moments"].max()) for s in states)
    b_lo = min(min(float(s["h"].min()), float(s["v"].min())) for s in states)
    b_hi = max(max(float(s["h"].max()), float(s["v"].max())) for s in states)
    e_max = max([max(float(np.abs(s["err_h"]).max()), float(np.abs(s["err_v"]).max()))
                 for s in states if s["err_h"] is not None] + [1e-6])

    def bonds(ax, h, v, cmap, lo, hi):
        segments, values = [], []
        for y in range(side):
            for x in range(side - 1):
                segments.append([(x, y), (x + 1, y)])
                values.append(h[y, x])
        for y in range(side - 1):
            for x in range(side):
                segments.append([(x, y), (x, y + 1)])
                values.append(v[y, x])
        collection = LineCollection(segments, array=np.asarray(values), cmap=cmap, linewidths=3.0)
        collection.set_clim(lo, hi)
        ax.add_collection(collection)
        ax.set_xlim(-0.5, side - 0.5)
        ax.set_ylim(-0.5, side - 0.5)
        return collection

    handles = [None, None, None]
    for r, s in enumerate(states):
        ax = axes[r, 0]
        handles[0] = ax.imshow(s["moments"].reshape(side, side), origin="lower", cmap="magma", vmin=m_lo, vmax=m_hi)
        ax.set_ylabel(s["label"], fontsize=8)
        handles[1] = bonds(axes[r, 1], s["h"], s["v"], "viridis", b_lo, b_hi)
        if s["err_h"] is not None:
            handles[2] = bonds(axes[r, 2], s["err_h"], s["err_v"], "RdBu_r", -e_max, e_max)
            axes[r, 2].set_title(f"vs reference {s['orientation']}", fontsize=7)
        for ax in axes[r]:
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    labels = ("n - 2d (local moment)", "-C on nearest-neighbour bonds (> 0: AF)",
              "error -(C - C_ref) (> 0: more AF than the reference)")
    for c, handle in enumerate(handles):
        if handle is not None:
            fig.colorbar(handle, ax=axes[:, c], shrink=0.5, location="bottom", label=labels[c])
    fig.suptitle(title, fontsize=9)
    return fig


def cmd_aniso(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = np.real(np.asarray(load_reference(args.reference, args.reference_key), dtype=float))
    side = int(round(math.sqrt(ref.shape[0])))
    perms = point_group(side)
    ref_t = permuted(ref, perms[TRANSPOSE])
    ref_sym = symmetrize(ref, side)
    short = shell_index(side)[-1][1]
    states, runs, trials = [], [], []

    def describe(label, kind, M, compare=True, gamma=None):
        M = np.real(np.asarray(M, dtype=float))
        h, v = bond_maps(-M, side)
        s = dict(label=label, kind=kind, M=M, h=h, v=v, moments=4.0 * np.diag(M), err_h=None, err_v=None,
                 orientation="-", d_given=np.nan, d_transposed=np.nan, l1_matched=np.nan,
                 l1_sym=float(np.abs(M[short] - ref_sym[short]).mean()), breaking=symmetry_breaking(M, side, short),
                 one_body=None)
        s["af_h"], s["af_v"] = (float(a) for a in af_nn(M, side))
        s["mod_y"], s["mod_x"] = modulation(s["moments"], side)
        if compare:
            d_given = float(np.abs(M[short] - ref[short]).mean())
            d_t = float(np.abs(M[short] - ref_t[short]).mean())
            matched = ref if d_given <= d_t else ref_t
            s.update(d_given=d_given, d_transposed=d_t, l1_matched=min(d_given, d_t),
                     orientation="as given" if d_given <= d_t else "transposed")
            s["err_h"], s["err_v"] = bond_maps(-(M - matched), side)
        if gamma is not None:  # holes, double occupancy (diag M = (n - 2 d) / 4 in any state), natural occupations
            gamma = np.real(np.asarray(gamma, dtype=float))
            n = np.diagonal(gamma[0]) + np.diagonal(gamma[1])
            naturals = [natural_stats(gamma[k], int(round(float(np.trace(gamma[k]))))) for k in (0, 1)]
            s.update(one_body=gamma, holes=1.0 - n, double=0.5 * n - 2.0 * np.diag(M),
                     natural=np.stack([o for o, _ in naturals]), natural_stats=[st for _, st in naturals])
            s["holes_mod_y"], s["holes_mod_x"] = modulation(s["holes"], side)
        states.append(s)
        return s

    describe(f"reference {Path(args.reference).stem}", "reference", ref, compare=False)
    for item in args.states:
        label, _, source = str(item).rpartition("=")
        source = Path(source)
        label = label or source.name
        if source.is_dir():
            t = run_trial(source)
            C, C_x, what = trial_correlations(t["source"], t["nelec"], t["side"] or side)
            views = correlation_views(C, C_x, t["rotation"])
            parts = trial_energy_parts(t["source"], args.u)
            trial = describe(f"{label} trial", "trial", views["full"], gamma=None if parts is None else parts[0])
            # the trial in the run's observable: <S^z S^z> in the walkers' frame for MPS-CPMC, 1/3 <S.S> for SAFIRE's
            # back-propagated runs (as szshells' seen_trial; the BP estimate is not measured against the trial)
            view = "full" if t.get("observable") == "S.S/3" else "seen"
            if view == "seen" and np.abs(views["seen"] - views["full"]).max() > 1e-9:
                describe(f"{label} trial seen", "trial seen", views["seen"])
            S, w, _, _ = run_blocks(source)
            S = np.real(np.asarray(S, dtype=float))
            keep, _, _, _ = outlier_blocks(S, ref_sym, args.outlier)
            estimator = "BP" if str(t.get("estimator", "mixed")).startswith("back") else "mixed"
            G = run_one_body(source)
            G = None if G is None else G[keep]
            estimate = describe(f"{label} {estimator}", estimator, np.average(S[keep], axis=0, weights=w[keep]),
                                gamma=None if G is None else np.average(G, axis=0, weights=w[keep]))
            Ah, Av = af_nn(S[keep], side)
            Th, Tv = af_nn(views[view], side)
            run = dict(label=label, folder=str(source), estimate=estimate, estimator=estimator, trial=trial, t=t,
                       source=t["source"], C=C, blocks=int(len(S)), dropped=int((~keep).sum()), rotation=t["rotation"],
                       anis=binned(Ah - Av, w[keep], args.bin), shift_h=binned(Ah - Th, w[keep], args.bin),
                       shift_v=binned(Av - Tv, w[keep], args.bin),
                       shift_hv=binned((Ah - Th) - (Av - Tv), w[keep], args.bin), energy_bins=None)
            if G is not None and parts is not None:  # the estimate's energy by direction per block, +- bins
                _, h1, u, _ = parts
                kept = S[keep]
                per = [energy_by_direction(G[k], h1, u, kept[k], side) for k in range(len(G))]
                values = {q: np.array([p[q] for p in per]) for q in ("kin_h", "kin_v", "E_U", "total")}
                values["v_h"] = values["kin_v"] - values["kin_h"]
                run["energy_bins"] = {q: binned(x, w[keep], args.bin) for q, x in values.items()}
            estimate.update(af_hv_err=float(run["anis"][1]))
            runs.append(run)
            trials.append(dict(label=f"{label} trial", source=t["source"], C=C, e_trial=t["e_trial"], state=trial,
                               parts=parts))
        else:
            C, C_x, what = trial_correlations(source, None, side)
            parts = trial_energy_parts(source, args.u)
            trial = describe(label, "trial", correlation_views(C, C_x, 0.0)["full"],
                             gamma=None if parts is None else parts[0])
            trials.append(dict(label=label, source=source, C=C, e_trial=None, state=trial, parts=parts))

    print(f"reference {args.reference} (1/3 <S.S>, as given: site Y * L + X); E_0 = {args.e0:.4f}")
    print("convention: sites y * L + x; the MPS path of the trials and walkers runs along x, so horizontal bonds join "
          "path neighbours and vertical bonds sites L apart. The exact ground state of the open square (non-"
          "degenerate) has every symmetry: horizontal = vertical, every 'breaking' 0.")
    print("\n1. structure (no reference): AF nn = mean -C_ij over the horizontal (h) / vertical (v) bonds; moments = "
          "n - 2d, modulated along y (stripes along x) / along x; breaking = mean |C - gC| over the 474 short pairs")
    print(f"  {'state':30s} {'AF nn h':>8s} {'v':>8s} {'h-v':>18s}   {'mod y':>6s} {'mod x':>6s}   "
          + " ".join(f"{name:>7s}" for name, _ in OPERATION_CLASSES))
    for s in states:
        hv = f"{s['af_h'] - s['af_v']:+.4f}" + (f"({s['af_hv_err']:.4f})" if "af_hv_err" in s else "")
        print(f"  {s['label'][:30]:30s} {s['af_h']:8.4f} {s['af_v']:8.4f} {hv:>18s}   {s['mod_y']:6.3f} "
              f"{s['mod_x']:6.3f}   " + " ".join(f"{s['breaking'][name]:7.4f}" for name, _ in OPERATION_CLASSES),
              flush=True)

    print("\n2. against the reference in both orientations (the reference's X may be the trials' x or y): L1 = mean "
          "|C - C_ref| over the short pairs; the closer orientation is used for the AF-signed nn errors (> 0: more AF)")
    print(f"  {'state':30s} {'L1 given':>9s} {'L1 transp':>9s} {'matched':>10s} {'L1 sym':>8s}   {'nn err h':>9s} "
          f"{'nn err v':>9s}")
    for s in states[1:]:
        print(f"  {s['label'][:30]:30s} {s['d_given']:9.4f} {s['d_transposed']:9.4f} {s['orientation']:>10s} "
              f"{s['l1_sym']:8.4f}   {float(s['err_h'].mean()):+9.4f} {float(s['err_v'].mean()):+9.4f}", flush=True)

    print("\n3. the trials' energy by bond direction (their npdm: one-body matrix and <S^z S^z>); equal kinetic energies "
          "in the exact ground state; holes 1 - n modulated along y / x")
    print(f"  {'trial':30s} {'kin h':>10s} {'kin v':>10s} {'v - h':>8s} {'E_U':>9s} {'sum':>10s} {'saved E':>10s} "
          f"{'E - E_0':>8s}   {'holes y':>7s} {'holes x':>7s}")
    energies = {}
    for t in trials:
        parts = t["parts"]
        if parts is None:
            print(f"  {t['label'][:30]:30s} (no one-body matrix in {t['source']})")
            continue
        gamma, h1, u, saved = parts
        e = energy_by_direction(gamma, h1, u, t["C"], side)
        energies[t["label"]] = e
        saved = saved if saved is not None else t["e_trial"]
        ref_e = e["total"] if saved is None else saved
        hy, hx = modulation(1.0 - e["n"], side)
        other = f" (other h1 {e['kin_other']:+.4f})" if abs(e["kin_other"]) > 1e-9 else ""
        saved_text = "-" if saved is None else f"{saved:.4f}"
        print(f"  {t['label'][:30]:30s} {e['kin_h']:10.4f} {e['kin_v']:10.4f} {e['kin_v'] - e['kin_h']:+8.4f} "
              f"{e['E_U']:9.4f} {e['total']:10.4f} {saved_text:>10s} {ref_e - args.e0:+8.4f}   {hy:7.4f} "
              f"{hx:7.4f}{other}", flush=True)
    with_rdm = [r for r in runs if r["energy_bins"] is not None]
    if with_rdm:
        print(f"  the estimates with a one-body matrix (SAFIRE's back-propagated OneRDM), +- bins of {args.bin} blocks; "
              "'sum' is their energy from the 1-RDM and d, 'run E' the run's own energy:")
        print(f"  {'estimate':22s} {'kin h':>17s} {'kin v':>17s} {'v - h':>16s} {'E_U':>16s} {'sum':>17s} {'run E':>10s} "
              f"{'E - E_0':>8s}   {'holes y':>7s} {'holes x':>7s}")
        for r in with_rdm:
            b, s, t = r["energy_bins"], r["estimate"], r["t"]
            label = s["label"]
            energies[label] = {q: float(b[q][0]) for q in ("kin_h", "kin_v", "E_U", "total")}
            energies[label].update({f"{q}_err": float(b[q][1]) for q in ("kin_h", "kin_v", "v_h", "E_U", "total")},
                                   kin_other=0.0)
            run_e = "-" if t["energy"] is None else f"{t['energy']:.4f}"
            de = "-" if t["energy"] is None else f"{t['energy'] - args.e0:+.4f}"
            cols = " ".join(f"{float(b[q][0]):+.4f}({float(b[q][1]):.4f})" for q in ("kin_h", "kin_v", "v_h", "E_U",
                                                                                      "total"))
            print(f"  {label[:22]:22s} {cols} {run_e:>10s} {de:>8s}   {s['holes_mod_y']:7.4f} {s['holes_mod_x']:7.4f}",
                  flush=True)

    if runs:
        print(f"\n4. what the walkers change, by direction: estimate - trial (both as the walkers see them; the estimate "
              f"is mixed for MPS-CPMC, back-propagated (BP) for SAFIRE) of the mean AF nn correlation, horizontal and "
              f"vertical, +- bins of {args.bin} blocks; outlier blocks ({args.outlier:g} MAD) dropped")
        print(f"  {'run':22s} {'E':>18s} {'<T|H|T>':>9s} {'E - E_0':>8s}   {'estimate h-v':>17s} {'shift h':>17s} "
              f"{'shift v':>17s} {'shift h-v':>17s}")
        for r in runs:
            t = r["t"]
            e = "-" if t["energy"] is None else f"{t['energy']:.4f}({t['error'] or 0:.4f})"
            et = "-" if t["e_trial"] is None else f"{t['e_trial']:.4f}"
            de = "-" if t["energy"] is None else f"{t['energy'] - args.e0:+.4f}"
            cols = " ".join(f"{float(m):+.4f}({float(s):.4f})" for m, s in (r["anis"], r["shift_h"], r["shift_v"],
                                                                            r["shift_hv"]))
            print(f"  {r['label'][:22]:22s} {e:>18s} {et:>9s} {de:>8s}   {cols}   [{r['estimator']}, {r['blocks']} "
                  f"blocks, {r['dropped']} dropped, rotation {r['rotation']:g}]", flush=True)

    with_gamma = [s for s in states if s["one_body"] is not None]
    if with_gamma:
        print("\n5. occupations of every state with a one-body matrix: double occupancy d = n/2 - 2 C_ii (mean, min, "
              "max), holes 1 - n (std, modulation along y / x), natural occupations per spin (number in [0.1, 0.9], "
              "gap between the N-th and (N+1)-th)")
        print(f"  {'state':30s} {'d mean':>7s} {'d min':>7s} {'d max':>7s}   {'holes std':>9s} {'mod y':>6s} "
              f"{'mod x':>6s}   {'frac up':>7s} {'gap up':>7s} {'frac dn':>7s} {'gap dn':>7s}")
        for s in with_gamma:
            nat = s["natural_stats"]
            print(f"  {s['label'][:30]:30s} {s['double'].mean():7.4f} {s['double'].min():7.4f} {s['double'].max():7.4f}"
                  f"   {s['holes'].std():9.4f} {s['holes_mod_y']:6.3f} {s['holes_mod_x']:6.3f}   "
                  f"{nat[0]['fractional']:7d} {nat[0]['gap']:7.4f} {nat[1]['fractional']:7d} {nat[1]['gap']:7.4f}",
                  flush=True)

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for s in states:
        key = s["label"].replace(" ", "_")
        arrays[f"{key}__C"] = s["M"]
        arrays[f"{key}__moments"] = s["moments"]
        arrays[f"{key}__h"], arrays[f"{key}__v"] = s["h"], s["v"]
        if s["err_h"] is not None:
            arrays[f"{key}__err_h"], arrays[f"{key}__err_v"] = s["err_h"], s["err_v"]
        if s["one_body"] is not None:
            arrays[f"{key}__one_body"], arrays[f"{key}__natural"] = s["one_body"], s["natural"]
            arrays[f"{key}__holes"], arrays[f"{key}__double"] = s["holes"], s["double"]
    state_tables = {}
    for s in states:
        row = {k: s[k] for k in ("kind", "af_h", "af_v", "mod_y", "mod_x", "breaking", "orientation", "d_given",
                                 "d_transposed", "l1_sym")}
        if "af_hv_err" in s:
            row["af_hv_err"] = s["af_hv_err"]
        if s["one_body"] is not None:
            row.update(double_mean=float(s["double"].mean()), double_min=float(s["double"].min()),
                       double_max=float(s["double"].max()), holes_std=float(s["holes"].std()),
                       holes_mod_y=s["holes_mod_y"], holes_mod_x=s["holes_mod_x"], natural=s["natural_stats"])
        state_tables[s["label"]] = row
    tables = dict(states=state_tables,
                  energies={k: {q: e[q] for q in e if q not in ("n", "d")} for k, e in energies.items()},
                  runs={r["label"]: dict({q: [float(x) for x in r[q]] for q in ("anis", "shift_h", "shift_v",
                                                                                 "shift_hv")},
                                         estimator=r["estimator"], estimate=r["estimate"]["label"])
                        for r in runs})
    np.savez(out.with_suffix(".npz"), labels=np.array([s["label"] for s in states]),
             tables=json.dumps(tables, default=float), **arrays)
    print(f"wrote {out.with_suffix('.npz')}")
    fig = aniso_figure(plt, states, side, f"doped {side}x{side}: local moments, nearest-neighbour spin correlations "
                                          f"and their errors against {Path(args.reference).name}")
    save_figure(fig, out)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("dmrg", help="extrapolate the DMRG reference")
    p.add_argument("file", type=Path)
    p.set_defaults(func=cmd_dmrg)
    p = sub.add_parser("shells", help="short-range spin-correlation errors")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--reference-key", default=None)
    p.add_argument("--trial-szsz", type=Path, default=None)
    p.add_argument("--trial-component", choices=["C", "C_x"], default=None)
    p.add_argument("--bin", type=int, default=5, help="sampling blocks per bin (default 5, as the .md)")
    p.set_defaults(func=cmd_shells)
    p = sub.add_parser("fraction", help="surviving fraction of the trial error and E_0")
    p.add_argument("runs", nargs="+")
    p.add_argument("--reference", type=float, default=None)
    p.set_defaults(func=cmd_fraction)
    p = sub.add_parser("remeasure", help="local energies of the same walkers at several walker bonds")
    p.add_argument("files", nargs="+")
    p.add_argument("--reference", type=Path, default=None)
    p.set_defaults(func=cmd_remeasure)
    p = sub.add_parser("reweight", help="the mixed energy reweighted from the propagation's overlaps to better ones")
    p.add_argument("energies", type=Path, help="a --save-values file with fused_energies@k / energies@k")
    p.add_argument("--prop", type=Path, required=True, help="overlaps at the run's walker bond (ov16_dense.npz)")
    p.add_argument("--better", type=Path, nargs="+", required=True, help="overlaps at larger walker bonds")
    p.set_defaults(func=cmd_reweight)
    p = sub.add_parser("moments", help="spin-density (staggered S^z), hole-density and double-occupancy maps and "
                                       "natural occupations of trials")
    p.add_argument("trials", nargs="+", help="LABEL=FILE (or FILE: the label is its stem); FILE@DEG: turned by DEG "
                                             "degrees about y (the walkers' frame of a rotated trial)")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "plots" / "trial_moments_8x8.pdf",
                   help="figure (PDF by default: this environment's matplotlib cannot rasterize text for PNG; a PNG "
                        "that fails falls back to PDF): <stem>_spin, <stem>_holes, <stem>_double (trials with "
                        "correlations) and <stem>_natural (trials with one-body matrices); the numbers in <stem>.npz")
    p.add_argument("--cols", type=int, default=5, help="panels per row")
    p.add_argument("--title", default="doped 8x8 trials (unrotated)", help="both figures' title, as given")
    p.set_defaults(func=cmd_moments)
    p = sub.add_parser("trialcorr", help="does the trial's spin-correlation error rank its CP bias?")
    p.add_argument("manifest", type=Path, help="JSON: e0 and trials (run: a det_cpmc_8x8.py folder, or label, family, "
                                               "trial, rotation, energy, error, corrected)")
    p.add_argument("--reference", type=Path, required=True, help="as shells' (03-spin-correlation-D32k.txt)")
    p.add_argument("--reference-key", default=None)
    p.add_argument("--target-run", type=Path, nargs="*", default=[],
                   help="det CPMC run folders near E_0 whose extrapolated szsz (2 mixed - trial) are further targets")
    p.add_argument("--e0", type=float, default=None, help="default: the manifest's e0")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "plots" / "trial_corr_8x8.json")
    p.set_defaults(func=cmd_trialcorr)
    p = sub.add_parser("szszdiag", help="trial, mixed and extrapolated <S^z S^z> errors per run, signed, and where "
                                        "they sit on the lattice")
    p.add_argument("runs", nargs="+", help="[LABEL=]RUN: an MPS-CPMC or det_cpmc_8x8.py output folder")
    p.add_argument("--reference", type=Path, required=True, help="as shells' (03-spin-correlation-D32k.txt)")
    p.add_argument("--reference-key", default=None)
    p.add_argument("--target-run", nargs="*", default=[],
                   help="[LABEL=]det CPMC folders whose extrapolated szsz (2 mixed - trial) are further references")
    p.add_argument("--bin", type=int, default=5, help="sampling blocks per bin (default 5)")
    p.add_argument("--extrapolated", action="store_true",
                   help="also the extrapolated 2 mixed - trial (first order in the trial's error: meaningful only for "
                        "precise trials, not e.g. the U_eff singlets)")
    p.add_argument("--outlier", type=float, default=8.0,
                   help="a block whose AF-signed error over the four shells lies this many MADs from the median is "
                        "an outlier: the tables add 'mixed clean' / 'extrap clean' without such blocks and the "
                        "per-pair median; the bond maps use the clean mean (default 8)")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "plots" / "szsz_diag_8x8.pdf",
                   help="the bond-map figure (PDF); the matrices, maps and tables in <stem>.npz")
    p.set_defaults(func=cmd_szszdiag)
    p = sub.add_parser("aniso", help="x <-> y structure of the reference, the MPS trials and the MPS-CPMC estimates: "
                                     "orientation, symmetry breaking, energies and corrections by bond direction")
    p.add_argument("states", nargs="+", help="[LABEL=]SOURCE: an MPS-CPMC run folder (its trial and mixed estimate), "
                                             "a trial file with its npdm / a dmrg_continue.py _szsz.npz, or a "
                                             "determinant (Ca, Cb: uhf.npz, safire_trial_to_npz.py's file)")
    p.add_argument("--reference", type=Path, required=True, help="as szszdiag's (03-spin-correlation-D32k.txt)")
    p.add_argument("--reference-key", default=None)
    p.add_argument("--e0", type=float, default=-45.087, help="E_0 for E - E_0 (default the 8x8 DMRG extrapolation)")
    p.add_argument("--u", type=float, default=8.0,
                   help="U of the determinant entries' energies in table 3 (their files carry none; default 8)")
    p.add_argument("--bin", type=int, default=5, help="sampling blocks per bin (default 5)")
    p.add_argument("--outlier", type=float, default=8.0, help="as szszdiag's (default 8 MADs)")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "plots" / "aniso_8x8.pdf",
                   help="the figure (PDF); matrices, maps and tables in <stem>.npz")
    p.set_defaults(func=cmd_aniso)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
