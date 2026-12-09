"""Six IQH/CSL constraint diagnostics on exactly soluble, finite cylinders.

This is a NumPy/SciPy reference experiment, not a large-cylinder phase diagnosis.
It uses exact determinant overlaps and a site-by-site max(0, Re r) constraint,
matching the production algorithm's splitting. All cases have their own ED
reference. Released paths carry complex amplitudes and use uniform HS sampling.
Run ``python -m trot.gmps.hofstadter.csl_benchmark --help`` for the entry point.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh, expm_multiply

from trot.ham.flux_lattices import triangular_flux_cylinder, triangular_cylinder_triangles


def normalized(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-14:
        raise ValueError("zero or nonfinite state (check projection, filling and parton boundary orbitals)")
    return np.asarray(v, complex) / norm


class Sector:
    """Fixed (N_up,N_dn) sector in the interleaved fermion convention of trial_files.

    Only this sector is stored; no full-space operator matrices are constructed.
    A hard eight-site cap keeps accidental ED requests bounded.
    """

    def __init__(self, n, nelec=None):
        if not 2 <= n <= 8:
            raise ValueError("the exact benchmark supports 2..8 sites; use csl_audit for production data")
        self.n = n
        self.nelec = tuple(nelec or (n // 2, n // 2))
        self.up = np.array(list(combinations(range(n), self.nelec[0])), dtype=int)
        self.dn = np.array(list(combinations(range(n), self.nelec[1])), dtype=int)
        self.dim = len(self.up) * len(self.dn)
        self.occ = np.zeros((self.dim, 2 * n), dtype=int)
        self.sign = np.empty(self.dim)
        for k, (a, b) in enumerate((a, b) for a in self.up for b in self.dn):
            self.occ[k, 2 * a] = 1
            self.occ[k, 2 * b + 1] = 1
            self.sign[k] = (-1.) ** sum(j < i for i in a for j in b)
        self.bits = [sum(int(v) << i for i, v in enumerate(row)) for row in self.occ]
        self.lookup = {b: i for i, b in enumerate(self.bits)}
        self.digits = self.occ[:, 0::2] + 2 * self.occ[:, 1::2]
        self.full_indices = self.digits @ (4 ** np.arange(n - 1, -1, -1))
        self.doublons = (self.occ[:, 0::2] * self.occ[:, 1::2]).sum(axis=1)
        self.single = self.doublons == 0
        self._bonds = {}

    def monomial(self, operators):
        """Matrix of left-to-right (mode, creation) operators, including JW signs."""
        rows, cols, values = [], [], []
        for col, initial in enumerate(self.bits):
            bits, sign = initial, 1
            for mode, create in reversed(operators):
                occupied = (bits >> mode) & 1
                if occupied == create:
                    break
                sign *= (-1) ** ((bits & ((1 << mode) - 1)).bit_count())
                bits ^= 1 << mode
            else:
                if bits in self.lookup:
                    rows.append(self.lookup[bits])
                    cols.append(col)
                    values.append(sign)
        return sparse.csr_matrix((values, (rows, cols)), shape=(self.dim, self.dim), dtype=complex)

    def kinetic(self, h1):
        out = sparse.csr_matrix((self.dim, self.dim), dtype=complex)
        for spin in (0, 1):
            for i, j in zip(*np.nonzero(abs(h1) > 1e-13)):
                out += h1[i, j] * self.monomial(((2 * i + spin, True), (2 * j + spin, False)))
        return out

    def hamiltonian(self, h1, u):
        return self.kinetic(h1) + sparse.diags(u * self.doublons)

    def determinant(self, a, b):
        """Batched or single determinants; alpha orbitals precede beta orbitals."""
        a, b = np.asarray(a), np.asarray(b)
        if a.ndim == 2:
            return (np.linalg.det(a[self.up])[:, None] * np.linalg.det(b[self.dn])[None, :]).ravel() * self.sign
        da = np.linalg.det(a[:, self.up])
        db = np.linalg.det(b[:, self.dn])
        return (da[:, :, None] * db[:, None, :]).reshape(len(a), -1) * self.sign

    def bond(self, i, j):
        key = tuple(sorted((i, j)))
        if key not in self._bonds:
            z = .5 * (self.occ[:, 0::2] - self.occ[:, 1::2])
            out = sparse.diags(z[:, i] * z[:, j]).astype(complex).tocsr()
            for s in (0, 1):
                out += .5 * self.monomial(((2 * i + s, True), (2 * i + 1 - s, False),
                                          (2 * j + 1 - s, True), (2 * j + s, False)))
            self._bonds[key] = out
        return self._bonds[key]

    def observables(self, lx, ly):
        """Signed axial bond sum D, D^2, mean scalar chirality and total S^2.

        D^2 includes bond-bond correlations. With only two rings D is a bond
        statistic, not evidence of spontaneous dimer order.
        """
        zero = sparse.csr_matrix((self.dim, self.dim), dtype=complex)
        axial = [(x * ly + y, (x + 1) * ly + y, (-1) ** x)
                 for x in range(lx - 1) for y in range(ly)]
        dimer = sum((sign * self.bond(i, j) for i, j, sign in axial), zero) / len(axial)
        triangles = triangular_cylinder_triangles(lx, ly)
        chirality = zero.copy()
        for i, j, k in triangles:
            a, b = self.bond(i, j), self.bond(j, k)
            chirality += 1j * (a @ b - b @ a) / len(triangles)
        local_s2 = .75 * (self.occ.sum(axis=1) - 2 * self.doublons)
        s2 = sparse.diags(local_s2).astype(complex).tocsr()
        for i, j in combinations(range(self.n), 2):
            s2 += 2 * self.bond(i, j)
        return dict(double=sparse.diags(self.doublons / self.n), dimer=dimer,
                    dimer_squared=dimer @ dimer, chirality=chirality, spin_squared=s2)


def ground_state(h):
    if h.shape[0] <= 64:
        e, v = linalg.eigh(h.toarray())
        return float(e[0]), v[:, 0]
    # Deterministic start; smallest algebraic, never smallest magnitude.
    v0 = np.random.default_rng(139).normal(size=h.shape[0]).astype(complex)
    e, v = eigsh(h, k=1, which="SA", tol=1e-11, v0=v0)
    residual = np.linalg.norm(h @ v[:, 0] - e[0] * v[:, 0])
    if residual > 1e-8:
        raise RuntimeError(f"ED residual {residual:g} exceeds tolerance")
    return float(e[0]), normalized(v[:, 0])


def sector_mps(space, vector, chi=None):
    """Charge-preserving SVD with a global bond cap, suitable for small ED states."""
    full = np.zeros(4 ** space.n, dtype=complex)
    full[space.full_indices] = vector
    rest = full.reshape(1, -1)
    left = np.zeros((1, 2), dtype=int)
    physical = np.array(((0, 0), (1, 0), (0, 1), (1, 1)))
    tensors, charges = [], [left]
    for _ in range(space.n - 1):
        matrix = rest.reshape(len(left) * 4, -1)
        labels = (left[:, None, :] + physical).reshape(-1, 2)
        pieces = []
        for label in sorted(set(map(tuple, labels))):
            rows = np.flatnonzero(np.all(labels == label, axis=1))
            u, s, vh = linalg.svd(matrix[rows], full_matrices=False)
            for k in np.flatnonzero(s > 1e-13):
                pieces.append((s[k], label, rows, u[:, k], vh[k]))
        pieces.sort(key=lambda p: p[0], reverse=True)
        pieces = pieces[:chi] if chi else pieces
        if not pieces:
            raise ValueError("compression removed all sectors")
        a = np.zeros((len(left) * 4, len(pieces)), complex)
        for k, (_, _, rows, col, _) in enumerate(pieces):
            a[rows, k] = col
        tensors.append(a.reshape(len(left), 4, -1))
        left = np.array([p[1] for p in pieces])
        charges.append(left)
        rest = np.stack([p[0] * p[4] for p in pieces])
    last = rest.reshape(len(left), 4, 1).copy()
    allowed = np.all(left[:, None, :] + physical[None] == np.array(space.nelec), axis=-1)
    last[~allowed] = 0.  # enforce exact charge labels, including roundoff-size SVD leakage
    tensors.append(last)
    charges.append(np.array([space.nelec]))
    return tensors, tuple(charges)


def mps_vector(space, tensors):
    # Evaluate only sector strings; also works for imported small trial files.
    value = np.ones((space.dim, 1), complex)
    for i, a in enumerate(tensors):
        value = np.einsum("wa,awb->wb", value, np.asarray(a)[:, space.digits[:, i], :])
    return value[:, 0]


def compress_vector(space, vector, chi):
    return normalized(mps_vector(space, sector_mps(space, vector, chi)[0]))


def hs_rows(u, dt, channel):
    """[field,(up row,down row,determinant scalar)], including HS constants."""
    if channel == "spin":
        gamma = np.arccosh(np.exp(dt * u / 2))
        return np.array([[np.exp(-dt * u / 2 + x * gamma),
                          np.exp(-dt * u / 2 - x * gamma), 1.] for x in (1, -1)], complex)
    if channel != "charge":
        raise ValueError("channel must be spin or charge")
    gamma = np.arccos(np.exp(-dt * u / 2))
    return np.array([[np.exp(1j * x * gamma), np.exp(1j * x * gamma),
                      np.exp(-1j * x * gamma)] for x in (1, -1)])


def local_diagonal(rows):
    return np.stack((np.ones(2), rows[:, 0], rows[:, 1], rows[:, 0] * rows[:, 1]), axis=1) * rows[:, 2:3]


def restricted_s2(a, b):
    """<S^2> of normalized unrestricted determinants; invariant to orbital gauges."""
    if a.ndim == 2:
        a, b = a[None], b[None]
    qa, qb = np.linalg.qr(a)[0], np.linalg.qr(b)[0]
    sz = (a.shape[-1] - b.shape[-1]) / 2
    return sz * sz + (a.shape[-1] + b.shape[-1]) / 2 - np.sum(
        abs(np.swapaxes(qa.conj(), -1, -2) @ qb) ** 2, axis=(-1, -2))


def ratio_metrics(reference, candidate, floor=0., near_zero=1e-12):
    """Compare paired (old overlap,new overlap) arrays without classifying 0/0."""
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    valid = (np.isfinite(reference).all(axis=-1) & np.isfinite(candidate).all(axis=-1)
             & (abs(reference) > near_zero).all(axis=-1) & (abs(candidate) > near_zero).all(axis=-1))
    if not np.any(valid):
        return dict(total=len(valid), valid=0, excluded=len(valid), phase_rms=None,
                    relative_ratio_rms=None, constraint_disagreements=None, cosine_loss_difference=None)
    r = reference[valid, 1] / reference[valid, 0]
    c = candidate[valid, 1] / candidate[valid, 0]
    phase = np.angle(c / r)
    return dict(total=len(valid), valid=int(valid.sum()), excluded=int((~valid).sum()),
                phase_rms=float(np.sqrt(np.mean(phase ** 2))),
                relative_ratio_rms=float(np.sqrt(np.mean(abs(c / r - 1) ** 2))),
                constraint_disagreements=int(np.sum((c.real > floor) != (r.real > floor))),
                cosine_loss_difference=float(np.mean(np.maximum(0., np.cos(np.angle(c)))
                                                     - np.maximum(0., np.cos(np.angle(r))))))


@dataclass
class Population:
    up: np.ndarray
    dn: np.ndarray
    weights: np.ndarray


def mixed_values(space, trial, pop, operators):
    v = space.determinant(pop.up, pop.dn)
    overlaps = v @ trial.conj()
    live = pop.weights > 0
    if np.any(abs(overlaps[live]) < 1e-14):
        raise RuntimeError("live walker has singular importance overlap")
    local = {name: v @ (op.conj().T @ trial).conj() / np.where(live, overlaps, 1.)
             for name, op in operators.items()}
    means = {name: float(np.real(np.sum(pop.weights * value) / np.sum(pop.weights)))
             for name, value in local.items()}
    return means, overlaps


def cp_run(space, h1, u, trial, operators, *, dt, walkers, steps, equil, block, seed,
           initial=None, floor=0.):
    """Independent reference CPMC. Branch once per block; save matched path diagnostics.

    A zero proposal count and a dead walker are deliberately different counters.
    All overlaps are exact here; production contraction errors are audited separately.
    """
    rng = np.random.default_rng(seed)
    k = linalg.expm(-dt * h1 / 2)
    if initial is None:
        a = linalg.eigh(h1)[1][:, :space.nelec[0]]
        b = linalg.eigh(h1)[1][:, :space.nelec[1]]
        a, b = np.repeat(a[None], walkers, axis=0), np.repeat(b[None], walkers, axis=0)
    else:
        a, b = initial
        a, b = np.array(a, copy=True), np.array(b, copy=True)
    pop = Population(a, b, np.ones(walkers))
    rows = hs_rows(u, dt, operators.pop("_channel", "spin"))
    diag = local_diagonal(rows)
    shift = float(np.vdot(trial, operators["energy"] @ trial).real)
    trace = dict(hs_rejected_proposals=0, kinetic_rejected_updates=0, dead_walkers=0,
                 hs_phase_square=0., kinetic_phase_square=0., hs_events=0, kinetic_events=0,
                 hs_cosine_loss=0., kinetic_cosine_loss=0.)
    records, pairs, probe_a, probe_b = [], [], [], []
    ov = space.determinant(a, b) @ trial.conj()
    if np.any(abs(ov) < 1e-12):
        raise ValueError("start has zero overlap; choose a compatible trial/start sector")
    for step in range(equil + steps):
        for half in range(2):
            before = ov.copy()
            a, b = k @ a, k @ b
            v = space.determinant(a, b)
            ov = v @ trial.conj()
            live = pop.weights > 0
            ratio = ov / np.where(live, before, 1.)
            positive = np.where(live & np.isfinite(ratio) & (ratio.real > floor), ratio.real, 0.)
            trace["kinetic_rejected_updates"] += int(np.sum(live & (positive == 0)))
            phase = np.angle(ratio[live])
            trace["kinetic_phase_square"] += float(phase @ phase)
            trace["kinetic_events"] += len(phase)
            trace["kinetic_cosine_loss"] += float(np.sum(1 - np.maximum(0., np.cos(phase))))
            pop.weights *= positive
            if half == 1:
                break
            for site in range(space.n):
                live = pop.weights > 0
                old = ov.copy()
                proposed = np.stack([(v * diag[f, space.digits[:, site]]) @ trial.conj()
                                     for f in (0, 1)], axis=1)
                ratios = proposed / np.where(live, old, 1.)[:, None]
                rates = np.where(live[:, None] & np.isfinite(ratios) & (ratios.real > floor), ratios.real, 0.)
                trace["hs_rejected_proposals"] += int(np.sum(live[:, None] & (rates == 0)))
                norm = .5 * rates.sum(axis=1)
                fields = (rng.random(walkers) >= rates[:, 0] / np.where(norm > 0, 2 * norm, 1.)).astype(int)
                chosen = ratios[np.arange(walkers), fields]
                phase = np.angle(chosen[live])
                trace["hs_phase_square"] += float(phase @ phase)
                trace["hs_events"] += len(phase)
                trace["hs_cosine_loss"] += float(np.sum(1 - np.maximum(0., np.cos(phase))))
                if step >= equil and len(pairs) < 128:
                    pairs.extend(zip(old[:2], proposed[:2, 0]))
                factor = rows[fields]
                a[:, site] *= factor[:, :1]
                b[:, site] *= factor[:, 1:2]
                a[:, :, 0] *= factor[:, 2:3]
                v *= diag[fields[:, None], space.digits[None, :, site]]
                ov = proposed[np.arange(walkers), fields]
                pop.weights *= norm
        # Gauge normalization leaves |phi>/<T|phi> unchanged: no weight update.
        a, b = np.linalg.qr(a)[0], np.linalg.qr(b)[0]
        pop.up, pop.dn = a, b
        ov = space.determinant(a, b) @ trial.conj()
        pop.weights *= np.exp(dt * shift)
        trace["dead_walkers"] += int(np.sum(pop.weights == 0))
        if not np.isfinite(pop.weights).all() or pop.weights.sum() <= 0:
            raise RuntimeError(f"population collapsed at step {step}; no result is inferred")
        if (step + 1) % block == 0 or step + 1 == equil + steps:
            if step >= equil:
                means, _ = mixed_values(space, trial, pop, operators)
                means["tau"] = (step + 1) * dt
                means["walker_spin_squared"] = float(np.average(restricted_s2(a, b), weights=pop.weights))
                records.append(means)
                probe_a.append(a[0].copy())
                probe_b.append(b[0].copy())
            # Systematic resampling, common normalized weights afterwards.
            cdf = np.cumsum(pop.weights / pop.weights.sum())
            cdf[-1] = 1.
            indices = np.searchsorted(cdf, (rng.random() + np.arange(walkers)) / walkers)
            a, b, ov = a[indices].copy(), b[indices].copy(), ov[indices].copy()
            pop = Population(a, b, np.ones(walkers))
    if not records:
        raise ValueError("no measurement blocks; increase steps or reduce block")
    for name in ("hs", "kinetic"):
        count = max(1, trace[name + "_events"])
        trace[name + "_phase_rms"] = float(np.sqrt(trace[name + "_phase_square"] / count))
        trace[name + "_mean_cosine_loss"] = trace[name + "_cosine_loss"] / count
    means = {name: float(np.mean([r[name] for r in records])) for name in records[0] if name != "tau"}
    return dict(means=means, blocks=records, counters=trace), pop, (np.array(probe_a), np.array(probe_b))


def population_vector(space, trial, pop):
    """Undo CP importance sampling: sum_w w |phi>/<T|phi>."""
    v = space.determinant(pop.up, pop.dn)
    return np.sum((pop.weights / (v @ trial.conj()))[:, None] * v, axis=0)


def release(space, h1, u, trial, pop, times, dt, seed, channel="charge"):
    """Uniform-field free projection from a CP population, with complex weights.

    The CP weights are divided by their importance overlaps at the interface.
    No phaseless factor, real-part constraint or branching is used after release.
    """
    rng = np.random.default_rng(seed)
    h = space.hamiltonian(h1, u)
    a, b = pop.up.copy(), pop.dn.copy()
    v = space.determinant(a, b)
    coeff = pop.weights.astype(complex) / (v @ trial.conj())
    k = linalg.expm(-dt * h1 / 2)
    rows = hs_rows(u, dt, channel)
    requested = {int(round(t / dt)) for t in times}
    output = []
    for step in range(max(requested) + 1):
        if step in requested:
            v = space.determinant(a, b)
            z = coeff * (v @ trial.conj())
            denom = z.sum()
            phase = float(abs(denom) / np.sum(abs(z)))
            energy = None if abs(denom) < 1e-12 * np.sum(abs(z)) else complex(
                np.sum(coeff * (v @ (h @ trial).conj())) / denom)
            output.append(dict(tau=step * dt, energy_real=None if energy is None else energy.real,
                               energy_imag=None if energy is None else energy.imag,
                               average_phase=phase, phase_ess=float(abs(denom) ** 2 / np.sum(abs(z) ** 2)),
                               reliable=bool(phase > .1 and energy is not None)))
        if step == max(requested):
            break
        a, b = k @ a, k @ b
        fields = rng.integers(0, 2, size=(len(a), space.n))
        factors = rows[fields]
        a *= factors[:, :, 0, None]
        b *= factors[:, :, 1, None]
        coeff *= factors[:, :, 2].prod(axis=1)
        a, ra = np.linalg.qr(k @ a)
        b, rb = np.linalg.qr(k @ b)
        coeff *= np.linalg.det(ra) * np.linalg.det(rb)
        scale = np.max(abs(coeff))
        if not np.isfinite(scale) or scale == 0:
            raise RuntimeError("released population lost finite amplitudes")
        coeff /= scale  # common scalar cancels from every estimator
    return output


def parton_checks(space, physical_h1, u, ground, lx, ly, twists, dressing):
    h = space.hamiltonian(physical_h1, u)
    kinetic = space.kinetic(physical_h1)
    projected_ground = ground * space.single
    p0 = float(np.linalg.norm(projected_ground) ** 2)
    projected_ground = normalized(projected_ground)
    rows = []
    for twist in twists:
        internal_h1 = triangular_flux_cylinder(lx, ly, phi_up=twist, gauge="divic")
        eig, orbitals = linalg.eigh(internal_h1)
        nup, ndn = space.nelec
        bare = space.determinant(orbitals[:, :nup], orbitals[:, :ndn])
        raw = bare * space.single
        norm = float(np.linalg.norm(raw) ** 2)
        if norm < 1e-20:
            rows.append(dict(twist=twist, status="zero_projection", projected_norm_squared=norm))
            continue
        spin = normalized(raw)
        spin_fidelity = float(abs(np.vdot(projected_ground, spin)))
        # Leading inverse SW correction: -Q K P/U. P K P=0 at half filling.
        dressed = normalized(spin - dressing * (kinetic @ spin) / u)
        values = {}
        for name, v in (("projected", spin), ("sw_first_order", dressed)):
            values[name] = dict(energy=float(np.vdot(v, h @ v).real),
                                fidelity=float(abs(np.vdot(ground, v))),
                                double=float(np.vdot(v, space.doublons * v).real / space.n))
        rows.append(dict(twist=twist, status="ok", projected_norm_squared=norm,
                         orbital_gap=float(eig[nup] - eig[nup - 1]),
                         projected_spin_fidelity=spin_fidelity, **values))
    return dict(physical_h1_unchanged=True, ground_single_occupancy_weight=p0, twists=rows,
                dressing="normalized (1 - alpha K/U) P_G Phi; first order, not exact SW",
                alpha=dressing)


def eta_residual(h1):
    """Find unit-modulus onsite eta phases and test h_ij f_j + h_ji f_i=0."""
    n = len(h1)
    f = np.zeros(n, complex)
    for root in range(n):
        if abs(f[root]) > 0:
            continue
        f[root] = 1
        queue = [root]
        for i in queue:
            for j in np.flatnonzero(abs(h1[i]) > 1e-12):
                if abs(f[j]) == 0:
                    f[j] = -h1[j, i] / h1[i, j] * f[i]
                    queue.append(int(j))
    return float(np.max(abs(h1 * f[None, :] + h1.T * f[:, None])))


def estimate_replicas(values):
    values = np.asarray(values, float)
    return dict(mean=float(np.mean(values)),
                stderr=None if len(values) < 2 else float(np.std(values, ddof=1) / np.sqrt(len(values))),
                replicas=len(values), uncertainty="independent replicas; short-time/equilibration bias not included")


def write_json(path, value):
    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, (np.integer, np.bool_)):
            return v.item()
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        if isinstance(v, np.ndarray):
            return clean(v.tolist())
        if isinstance(v, Path):
            return str(v)
        return v
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")


def run_suite(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(schema_version=1, scope="finite-cluster diagnostics, not identification of IQH or CSL phases",
                  parameters=vars(args).copy(), python=platform.python_version(), numpy=np.__version__, cases={},
                  limitations=["No large-cylinder conclusion follows from these <=8-site clusters.",
                               "Exact overlaps isolate the constraint; use csl_audit on production walkers.",
                               "Short runs need independent-replica, projection-time and equilibration convergence.",
                               "Two-ring dimer observables cannot diagnose spontaneous dimer order.",
                               "First-order SW dressing is a trial family, not a controlled finite-U result."])
    cases = [(args.lx, args.ly, 0.)]
    if 4 in args.checks:
        cases += [(args.lx, args.ly, np.pi / 2), (2, 4, 0.)]
    cases = list(dict.fromkeys(cases))
    for lx, ly, phi in cases:
        space = Sector(lx * ly)
        h1 = triangular_flux_cylinder(lx, ly, phi_up=phi, gauge="divic")
        for u in args.u:
            key = f"YC{ly}x{lx}_U{u:g}_phi{phi / np.pi:g}pi"
            print(f"{key}: ED dimension {space.dim}", flush=True)
            h = space.hamiltonian(h1, u)
            e0, ground = ground_state(h)
            ops = dict(energy=h, **space.observables(lx, ly))
            exact = {name: float(np.vdot(ground, op @ ground).real) for name, op in ops.items()}
            trial = compress_vector(space, ground, args.trial_chi)
            trial_values = {name: float(np.vdot(trial, op @ trial).real) for name, op in ops.items()}
            case = dict(geometry=dict(lx=lx, ly=ly, external_phi=phi), u=u, exact=exact,
                        ed_residual=float(np.linalg.norm(h @ ground - e0 * ground)), trial=trial_values,
                        trial_fidelity=float(abs(np.vdot(ground, trial))), eta_pairing_residual=eta_residual(h1))
            report["cases"][key] = case
            # Artifacts can be fed directly to the real production-kernel audit.
            from trot.gmps.trial_files import save_trial_file
            for name, vector in (("trial", trial), ("reference", ground)):
                tensors, charges = sector_mps(space, vector)
                save_trial_file(out / f"{key}_{name}.npz", tensors, charges, h1=h1, u=u,
                                nelec=space.nelec, energy=float(np.vdot(vector, h @ vector).real),
                                meta=dict(Lx=lx, Ly=ly, phi=phi, source="exact-sector benchmark"))
            if 3 in args.checks:
                case["3_parton"] = parton_checks(space, h1, u, ground, lx, ly,
                                                args.twists, args.dressing)
            need_cp = bool(set(args.checks) & {1, 2, 4, 5, 6})
            if need_cp:
                channels = ("spin", "charge") if 2 in args.checks else ("spin",)
                runs, populations, probes = {}, {}, {}
                for channel in channels:
                    rows = []
                    for seed in args.seeds:
                        result, pop, probe = cp_run(space, h1, u, trial, dict(ops, _channel=channel),
                            dt=args.dt, walkers=args.walkers, steps=args.steps, equil=args.equil,
                            block=args.block, seed=seed)
                        rows.append(result)
                        populations[channel, seed], probes[channel, seed] = pop, probe
                    summary = {name: estimate_replicas([r["means"][name] for r in rows])
                               for name in rows[0]["means"]}
                    summary["energy_bias"] = summary["energy"]["mean"] - e0
                    summary["runs"] = rows
                    runs[channel] = summary
                case["2_hs_and_4_geometry"] = runs
                first_seed = args.seeds[0]
                pop = populations["spin", first_seed]
                probe = probes["spin", first_seed]
                np.savez(out / f"{key}_walkers.npz", up=pop.up, dn=pop.dn, weights=pop.weights,
                         h1=h1, u=u, nelec=space.nelec, trial=trial,
                         reference_up=linalg.eigh(h1)[1][:, :space.nelec[0]],
                         reference_dn=linalg.eigh(h1)[1][:, :space.nelec[1]])
                if 1 in args.checks:
                    case["1_overlap_ratios"] = overlap_check(space, h1, u, ground, trial, probe, args)
                if 5 in args.checks:
                    case["5_release"] = release_check(space, h1, u, trial, populations, args, e0)
                if 6 in args.checks:
                    case["6_controls"] = controls(space, h1, u, trial, ops, exact, args)
            write_json(out / "report.json", report)  # incremental results survive interruption
    report["elapsed_seconds"] = time.monotonic() - start
    write_json(out / "report.json", report)
    (out / "README.txt").write_text(
        "Checks: 1 paired overlap ratios; 2 spin/charge HS; 3 parton twist and SW dressing; "
        "4 geometry/flux controls; 5 constraint release; 6 dt/population and observable controls.\n"
        "report.json contains per-case exact and trial observables, replica means/errors, raw blocks, "
        "separate phase/rejection counters and limitations. No scientific hypothesis is forced to pass.\n"
        "For production overlaps use python -m trot.gmps.hofstadter.csl_audit --help.\n")
    print(f"Saved {out / 'report.json'} ({report['elapsed_seconds']:.1f} s)", flush=True)
    return report


def overlap_check(space, h1, u, ground, trial, probes, args):
    """Same walkers, proposals and trial: walker compression vs trial compression."""
    a, b = probes
    # Add kinetic and both-field proposals at every site on fixed endpoints.
    pairs, kinds = [], []
    k = linalg.expm(-args.dt * h1 / 2)
    rows = hs_rows(u, args.dt, "spin")
    for wa, wb in zip(a[:4], b[:4]):
        v = space.determinant(wa, wb)
        pairs.append((v, space.determinant(k @ wa, k @ wb)))
        kinds.append("kinetic")
        for site in range(space.n):
            for diag in local_diagonal(rows):
                pairs.append((v, v * diag[space.digits[:, site]]))
                kinds.append("hs")
    exact_overlaps = np.array([[np.vdot(trial, v) for v in pair] for pair in pairs])
    reference_overlaps = np.array([[np.vdot(ground, v) for v in pair] for pair in pairs])
    result = dict(trial_error=ratio_metrics(reference_overlaps, exact_overlaps), conversions={})
    # These are full d=4 state bond caps, not the per-spin GMPS cap in production.
    for chi in args.audit_chis:
        approximate = np.array([[np.vdot(trial, mps_vector(space, sector_mps(space, v, chi)[0]))
                                 for v in pair] for pair in pairs])
        result["conversions"][str(chi)] = {kind: ratio_metrics(exact_overlaps[np.array(kinds) == kind],
                                                            approximate[np.array(kinds) == kind])
                                                   for kind in ("hs", "kinetic")}
    result["bond_convention"] = "full state MPS cap; production audit uses per-spin GMPS cap"
    return result


def release_check(space, h1, u, trial, populations, args, e0):
    h = space.hamiltonian(h1, u)
    rows = []
    for seed in args.seeds:
        pop = populations["spin", seed]
        psi = population_vector(space, trial, pop)
        deterministic = []
        for requested in args.release_times:
            tau = round(requested / args.dt) * args.dt
            v = expm_multiply(-tau * h, psi) if tau else psi
            e = np.vdot(trial, h @ v) / np.vdot(trial, v)
            deterministic.append(dict(tau=tau, energy_real=float(e.real), energy_imag=float(e.imag)))
        rows.append(dict(seed=seed, deterministic=deterministic,
                         stochastic=release(space, h1, u, trial, pop, args.release_times,
                                            args.dt, seed + 100000)))
    summary = []
    for i in range(len(args.release_times)):
        values = [r["stochastic"][i]["energy_real"] for r in rows]
        summary.append(dict(tau=rows[0]["stochastic"][i]["tau"],
                            energy=None if any(v is None for v in values) else estimate_replicas(values)))
    return dict(exact_energy=e0, runs=rows, summary=summary,
                interpretation="compare stochastic release with deterministic release of the SAME CP population; "
                               "short-time motion need not be monotone or reach the ground state")


def controls(space, h1, u, trial, ops, exact, args):
    results = []
    tau_eql, tau_sample = args.equil * args.dt, args.steps * args.dt
    for dt in (args.dt, args.dt / 2):
        for walkers in (args.walkers, 2 * args.walkers):
            rows = []
            for seed in args.seeds:
                result, _, _ = cp_run(space, h1, u, trial, dict(ops, _channel="spin"), dt=dt,
                    walkers=walkers, equil=round(tau_eql / dt), steps=round(tau_sample / dt),
                    block=round(args.block * args.dt / dt), seed=seed)
                rows.append(result["means"])
            summary = {name: estimate_replicas([r[name] for r in rows]) for name in rows[0]}
            summary["observable_errors"] = {name: summary[name]["mean"] - value for name, value in exact.items()}
            results.append(dict(dt=dt, walkers=walkers, estimates=summary))
    # Exact pure vs mixed vs extrapolated estimates expose observable estimator bias.
    projected = normalized(expm_multiply(-(tau_eql + tau_sample) * ops["energy"], trial))
    estimators = {}
    for name, op in ops.items():
        tv = np.vdot(trial, op @ trial).real
        mix = (np.vdot(trial, op @ projected) / np.vdot(trial, projected)).real
        estimators[name] = dict(exact=exact[name], trial=float(tv), mixed=float(mix),
                                extrapolated=float(2 * mix - tv),
                                pure_projected=float(np.vdot(projected, op @ projected).real))
    return dict(equal_projection_times=True, tau_equilibration=tau_eql, tau_sample=tau_sample,
                grid=results, deterministic_estimator_bias=estimators,
                interpretation="mixed/extrapolated observable agreement is insufficient; inspect the pure "
                               "reference and independent-replica errors; these short runs are not convergence proof")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new output directory; existing paths are refused")
    p.add_argument("--checks", type=int, nargs="+", choices=range(1, 7), default=list(range(1, 7)))
    p.add_argument("--lx", type=int, default=2)
    p.add_argument("--ly", type=int, default=3)
    p.add_argument("--u", type=float, nargs="+", default=[8., 15.])
    p.add_argument("--trial-chi", type=int, default=8)
    p.add_argument("--audit-chis", type=int, nargs="+", default=[2, 8, 32])
    p.add_argument("--twists", type=float, nargs="+", default=[0., np.pi / 2, -np.pi / 2])
    p.add_argument("--dressing", type=float, default=1.)
    p.add_argument("--dt", type=float, default=.01)
    p.add_argument("--walkers", type=int, default=32)
    p.add_argument("--equil", type=int, default=100)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--block", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    p.add_argument("--release-times", type=float, nargs="+", default=[0., .05, .1, .2])
    a = p.parse_args(argv)
    if a.lx < 2 or a.ly < 3 or a.lx * a.ly > 8 or (a.lx * a.ly) % 2:
        p.error("use a half-filled cylinder with Lx>=2, Ly>=3 and an even number of sites <=8")
    if min(a.walkers, a.steps, a.block, a.trial_chi, *a.audit_chis) < 1 or a.equil < 0:
        p.error("positive walkers/steps/block/bonds and nonnegative equil are required")
    if (not np.isfinite(a.dt) or a.dt <= 0 or a.steps % a.block or a.equil % a.block
            or min(a.u) <= 0 or not np.isfinite(a.u).all()):
        p.error("finite positive dt,U and block-aligned equil/steps are required")
    if len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0:
        p.error("seeds must be distinct and nonnegative")
    if (not np.isfinite(a.release_times).all() or min(a.release_times) < 0
            or any(abs(t / a.dt - round(t / a.dt)) > 1e-8 for t in a.release_times)
            or a.release_times != sorted(set(a.release_times))):
        p.error("release times must be sorted, distinct, nonnegative multiples of dt")
    if not np.isfinite(a.twists).all() or not np.isfinite(a.dressing):
        p.error("twists and dressing must be finite")
    return a


def main(argv=None):
    args = parse_args(argv)
    run_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
