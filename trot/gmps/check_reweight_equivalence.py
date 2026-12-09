"""Numerical check: is the reweighted estimator the walk at the measurement's bond? (2026-12-02)

The question. A run whose walkers propagate at walker bond chi_w and are measured at bond m (QmcParamsMps
measure_channel_chi; run A) reports, with TROT_MEASURE_REWEIGHT, E_rw = sum w r E_L / sum w r, r = psi_m / psi_w: the
measurement's overlap over the walk's (trot.prop.mps_cpmc.reweighted_scalars). Is that what a run whose walkers
propagate at bond m (run B) gives: the local energy AND the weight at the larger bond?

What the code says (trot/gmps/engine.py: make_half_step, field_sweep; dense_engine.field_sweep has the same lines). At
HS site k the walker takes field x with probability p_k(x) = c(r_k(x)) / 2 / n_k (field 1: 1 - p_k(0)) and its weight
takes n_k = c(r_k(0)) / 2 + c(r_k(1)) / 2, with r_k(x) the site's overlap ratio and c(r) = r if r > weight_floor
else 0; each one-body half step multiplies the weight by c(psi_new / psi_old). There is no local-energy factor in the
weight. Along a path X of fields (n steps of L sites) the probability times the weight therefore telescopes:

    P_I(X) w_I(X) = alive_I(X) 2^(-L n) psi_I(phi_X) / psi_I(phi_0)

with psi_I the walk's own overlap (its importance function), phi_X the path's determinant (exact: fields and
exp(-dt K/2) act on the orbitals), alive_I(X) = 1 unless a chosen ratio of the path fell to or below the floor or the
cap fired. Hence

    E_rw(A) = sum_X alive_A psi_m(phi_X) E_m(phi_X) / sum_X alive_A psi_m(phi_X)
    E(B)    = sum_X alive_B psi_m(phi_X) E_m(phi_X) / sum_X alive_B psi_m(phi_X)

as long as psi_m (A's measurement) is B's importance function, i.e. the measurement plan at m is B's walker plan (same
reference, gates and kept counts). Without the constraint (alive = 1) they agree path by path up to the constant
psi_m(phi_0) / psi_A(phi_0), and with an exact m both are <T|H|Phi> / <T|Phi>, Phi the Trotter-projected state. With
the constraint the only difference left is which paths each walk kills: A by the signs of its bond-chi_w overlaps, B
by those at bond m. The plain A estimator, sum w E / sum w, weighs the paths with psi_A instead of psi_m.

How it is checked. Every field path of n_steps steps of one walker on the 2x3 Hubbard lattice of the tests (L = 6,
(3, 2) electrons, U = 4, 2^(6 n) paths) is enumerated with the engine's own kernels: step_batch with forced fields
(uniform randoms -inf / +inf) gives the overlap before (`now`) and after the sweep, the weight factor and the next
walkers; the same sweep with per-site HS factors set to 1 beyond site k gives the prefix overlaps, hence every site's
two ratios (the enumeration collects these prefixes on sector walker plans). A replica of make_half_step
(without population control, a factor common to all walkers) then gives P(X) and w(X) of every path for a floor and
cap. Checked and printed:

- replica = engine: its weight factor is step_batch's, its last prefix overlap step_batch's `after`, and
  engine.make_half_step on a walker batch with its own random numbers gives the replica's weights and overlaps;
- enumeration = Fock space: sum_X 2^(-L n) SD(phi_X) = (e^{-dt K/2} e^{-dt V} e^{-dt K/2})^n SD(phi_0) in the (3, 2)
  sector (the discrete HS is exact), whence E_proj = <T|H|Phi> / <T|Phi>;
- the closed form above for every path of A and B, free (weight_floor -inf, no cap) and constrained (--floor, --cap);
- A's measurement at m = B's walk: psi_m and E_m of every path's determinant;
- the estimators: E_A plain, E_A reweighted, E_B, E_proj, the hybrid "A's walk with B's kills" (must be E_B), the paths
  killed by A only / B only and their share of <T|Phi> (kept_* = sum over surviving paths of 2^(-L n) <T|phi_X> /
  <T|Phi>, signed).

Variants: "sector" (sector walker plan, blocked energy; free and constrained) and "dense-mpo" (dense walker plan, MPO
energy; the free case through the telescoped product, with the per-path psi_m / E_m checks). --mode mc runs Monte
Carlo on the same lattice instead (A at chi_w with its reweighted estimator, B at m; constraint and population control
on) for the long-projection answer.

    cd /mnt/home/fnappi/trot_mps/trot/gmps
    sbatch --time=02:00:00 --export=ALL,TARGET=check_reweight_equivalence.py run_mps_sweep.sh
    sbatch --time=03:00:00 --export=ALL,TARGET=check_reweight_equivalence.py run_mps_sweep.sh --mode mc \
        --out results_8x8_error_budget/reweight_check/reweight_check_mc.json
    sbatch --time=02:00:00 --export=ALL,TARGET=pytest run_mps_sweep.sh -q \
        /mnt/home/fnappi/trot_mps/tests/test_measure_reweight.py -k equals_the_walk
"""

from trot import config

config.configure_once()

import argparse
import dataclasses
import json
import os
import time
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

from tests.helpers import hubbard_fock as hf
from trot import driver as trot_driver
from trot.core.system import System
from trot.gmps import engine
from trot.gmps.driver import make_mps_cpmc_ops, prepare_mps_cpmc, run_prepared
from trot.ham.hubbard import HamHubbard, square_hopping_matrix
from trot.prop.types import PropState, QmcParamsMps
from trot.trial.mps import make_mps_trial, mps_trial_from_sd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "results_8x8_error_budget", "reweight_check", "reweight_check.json")

VARIANTS = {
    "sector": dict(),
    "dense-mpo": dict(energy_kernel="mpo", walker_conversion="dense"),
}
FREE = (-np.inf, np.inf)  # (weight_floor, weight_cap) of the free projection


# ============================================================================
# Model, trial, start walker
# ============================================================================

def build_model(u=4.0):
    """The 2x3 lattice of tests/test_mps_cpmc.py (_lattice23): periodic x 3 open, two on-site shifts, (3, 2) electrons."""
    h1 = square_hopping_matrix(2, 3, 1.0, "periodic", "open")
    h1[0, 0], h1[4, 4] = 0.3, -0.2
    nelec, L = (3, 2), len(h1)
    return SimpleNamespace(h1=h1, u=float(u), nelec=nelec, L=L, ham=HamHubbard(h1=jnp.asarray(h1), u=float(u)),
                           sys=System(norb=L, nelec=nelec, walker_kind="unrestricted"))


def build_trial(model, kind="noisy", noise=0.05, seed=5):
    """"exact": the ground state as an exact MPS; "noisy": its nonzero entries perturbed by noise * N(0, 1) (same
    labels, no longer an eigenstate; tests' _noisy_trial uses 0.05); "uhf": the staggered determinant as an MPS."""
    if kind == "uhf":
        return mps_trial_from_sd(*hf.staggered_determinant(model.h1, *model.nelec))
    _, psi = hf.ground_state(model.h1, model.u, *model.nelec)
    tensors, charges = hf.exact_mps_from_sector_state(psi, model.L, *model.nelec)
    exact = make_mps_trial(tensors, charges, nelec=model.nelec)
    if kind == "exact" or noise == 0:
        return exact
    rng = np.random.default_rng(seed)
    noisy = [np.asarray(A) + noise * rng.standard_normal(np.shape(A)) * (np.asarray(A) != 0) for A in exact.tensors]
    return make_mps_trial(noisy, exact.charge_arrays(), nelec=model.nelec)


def start_walker(model, seed=3):
    """A generic determinant: the staggered one after 40 unguided random-field steps (orthonormal)."""
    Ca, Cb = hf.staggered_determinant(model.h1, *model.nelec)
    return hf.random_field_walkers(model.h1, model.u, 0.1, Ca, Cb, n=1, steps=40, seed=seed)[0]


def make_params(variant, chi_w, m, **overrides):
    values = dict(dt=0.1, n_walkers=8, n_prop_steps=1, n_eql_blocks=1, n_blocks=1, seed=11, auto_n_chunks=False,
                  n_chunks=1, orbital_plan="maximal", walker_channel_chi=int(chi_w), measure_channel_chi=int(m))
    values.update(VARIANTS[variant])
    values.update(overrides)
    return QmcParamsMps(**values)


class Side:
    """One walk: the walker plan at bond chi_w with its measurement at bond m, and their jitted kernels."""

    def __init__(self, model, trial, variant, chi_w, m):
        self.model, self.variant, self.chi_w, self.m = model, variant, int(chi_w), int(m)
        self.params = make_params(variant, chi_w, m)
        self.ops = make_mps_cpmc_ops(model.ham, trial, model.sys, self.params)
        self.ctx = self.ops.meas_ops.build_meas_ctx(model.ham, trial)
        self.kernels, self.measure = self.ctx.kernels, self.ctx.measurement
        self.mdata = self.measure.data()
        self.prefix = self.params.walker_conversion == "sector"  # per-site HS factors: the sector sweep only
        self.step = jax.jit(self.kernels.step_batch, static_argnums=(3,))
        self.overlaps = jax.jit(self.kernels.overlaps)
        mk = self.measure.kernels
        if mk.energies_overlaps is not None:
            self.energies_overlaps = jax.jit(mk.energies_overlaps)
        else:
            energies, overlaps = jax.jit(mk.energies), jax.jit(mk.overlaps)
            self.energies_overlaps = lambda a, b, d: (energies(a, b, d), overlaps(a, b, d))

    def data(self, dt):
        """DeviceData with exp(-dt K/2) and the spin HS factors at this dt."""
        params = dataclasses.replace(self.params, dt=float(dt))
        return self.ctx.data(self.ops.prop_ops.build_prop_ctx(self.model.ham, None, params))

    def measure_batch(self, ca, cb, chunk):
        """(E_m, psi_m) of walker determinants: the local energy and the overlap of the measurement (its r numerator)."""
        es, os_ = [], []
        for i in range(0, len(ca), chunk):
            e, o = self.energies_overlaps(jnp.asarray(ca[i:i + chunk]), jnp.asarray(cb[i:i + chunk]), self.mdata)
            es.append(np.asarray(e))
            os_.append(np.asarray(o))
        return np.concatenate(es), np.concatenate(os_)


def build_sides(model, trial, variant, chi_w, measure_chis):
    """A at chi_w measured at each m, B at bond m (its measurement on its own plan, as a run at walker bond m)."""
    A = {m: Side(model, trial, variant, chi_w, m) for m in measure_chis}
    B = {m: Side(model, trial, variant, m, m) for m in measure_chis}
    return dict(A=A, B=B, chis=tuple(int(m) for m in measure_chis), variant=variant, chi_w=int(chi_w))


# ============================================================================
# Enumeration of the field paths with the engine's kernels
# ============================================================================

class Step(NamedTuple):
    even: bool  # a half step with the HS sweep
    now: np.ndarray  # overlap after exp(-dt K/2), before the fields (the walk's plan)
    after: np.ndarray | None  # overlap after the sweep (the stored overlap)
    psi: np.ndarray | None  # (L, n) prefix overlaps: fields up to site k (sector plans)
    factor: dict | None  # floor -> step_batch's weight factor
    x: np.ndarray | None  # (n, L) the path's fields


class Enumeration(NamedTuple):
    L: int
    ovl0: float
    steps: list
    walkers: tuple  # the paths' final determinants (n, L, N_up), (n, L, N_dn)
    dt: float
    prefix_vs_after: float  # max relative difference of the last prefix overlap and step_batch's after
    fields_vs_forced: float  # step_batch's walkers against the forced fields applied by hand (the forcing works)
    calls: int


def rel(a, b):
    """Norm-wise relative difference max|a - b| / max|b| (0 for empty or zero b)."""
    a, b = np.asarray(a), np.asarray(b)
    scale = np.max(np.abs(b)) if b.size else 0.0
    return float(np.max(np.abs(a - b)) / scale) if scale > 0 else float(np.max(np.abs(a - b), initial=0.0))


def enumerate_paths(side, data, phi0, n_steps, floors, dt):
    """Every field path of n_steps CPMC steps of the walker phi0 on side's walker plan: the even half step expands
    each walker into its 2^L children (child index = parent * 2^L + bits, field of site k = bit k), forced through
    step_batch's sampling rule (random -inf: field 0, +inf: field 1); the odd half step only propagates."""
    L = side.model.L
    nb = 2 ** L
    hs = np.asarray(data.hs)
    if hs.shape != (2, 2):
        raise ValueError(f"the spin HS factors (2, 2) are assumed, got {hs.shape}")
    x = (np.arange(nb)[:, None] >> np.arange(L)) & 1
    forced = jnp.asarray(np.where(x == 1, np.inf, -np.inf))
    idle = jnp.zeros((nb, L))
    floors_j = [jnp.asarray(f, jnp.float64) for f in floors]
    prefix_data = None
    if side.prefix:  # HS factors 1 beyond site k: the sweep's final overlap is the prefix overlap of sites <= k
        prefix_data = []
        for k in range(L):
            per_site = np.ones((L, 2, 2))
            per_site[: k + 1] = hs
            prefix_data.append(data._replace(hs=jnp.asarray(per_site)))
    exp_up, exp_dn = (np.asarray(e) for e in engine.spin_propagators(data.exp_h1_half))
    chosen = hs[x]  # (nb, L, 2): the forced fields' factors per site and spin
    ca, cb = (np.asarray(c, dtype=np.float64)[None] for c in phi0)
    ovl0 = float(np.asarray(side.overlaps(jnp.asarray(ca), jnp.asarray(cb), data))[0])
    steps, worst, forced_worst, calls = [], 0.0, 0.0, 0
    for half in range(2 * n_steps):
        wu, wd = exp_up @ ca, exp_dn @ cb
        if half % 2:
            now = [np.asarray(side.step(jnp.asarray(wu[i:i + nb]), jnp.asarray(wd[i:i + nb]), idle, False, data,
                                        floors_j[0])[2]) for i in range(0, len(wu), nb)]
            calls += len(now)
            steps.append(Step(False, np.concatenate(now), None, None, None, None))
            ca, cb = wu, wd
            continue
        out = dict(ca=[], cb=[], now=[], after=[], psi=[], factor=[[] for _ in floors])
        for p in range(len(wu)):
            a = jnp.asarray(np.broadcast_to(wu[p], (nb,) + wu.shape[1:]))
            b = jnp.asarray(np.broadcast_to(wd[p], (nb,) + wd.shape[1:]))
            for i, floor in enumerate(floors_j):
                ca2, cb2, now, after, factor, _ = side.step(a, b, forced, True, data, floor)
                out["factor"][i].append(np.asarray(factor))
                if i == 0:
                    for key, value in (("ca", ca2), ("cb", cb2), ("now", now), ("after", after)):
                        out[key].append(np.asarray(value))
                    forced_worst = max(forced_worst, rel(np.asarray(ca2), wu[p][None] * chosen[:, :, 0, None]),
                                       rel(np.asarray(cb2), wd[p][None] * chosen[:, :, 1, None]))
            calls += len(floors_j)
            if prefix_data is not None:
                out["psi"].append(np.stack([np.asarray(side.step(a, b, forced, True, d, floors_j[0])[3])
                                            for d in prefix_data]))
                calls += L
        after = np.concatenate(out["after"])
        psi = np.concatenate(out["psi"], axis=1) if prefix_data is not None else None
        if psi is not None:
            worst = max(worst, rel(psi[-1], after))
        steps.append(Step(True, np.concatenate(out["now"]), after, psi,
                          {f: np.concatenate(v) for f, v in zip(floors, out["factor"])}, np.tile(x, (len(wu), 1))))
        ca, cb = np.concatenate(out["ca"]), np.concatenate(out["cb"])
    return Enumeration(L, ovl0, steps, (ca, cb), float(dt), worst, forced_worst, calls)


# ============================================================================
# The replica of make_half_step's weights and field_sweep's probabilities
# ============================================================================

def constrain(ratio, floor):
    """engine.constrain_ratio for real ratios: r if finite and r > floor, else 0."""
    ratio = np.asarray(ratio)
    return np.where(np.isfinite(ratio) & (ratio > floor), ratio, 0.0)


def _divide(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(a) / np.asarray(b)


def sweep_replica(step, floor, L):
    """field_sweep's sampling probability of each path's fields, its weight factor prod_k n_k and whether every chosen
    ratio survived the floor, from the prefix overlaps (the other field's prefix: the path with bit k flipped)."""
    n = step.now.size
    index = np.arange(n)
    prev = step.now
    p, factor, chosen_alive = np.ones(n), np.ones(n), np.ones(n, bool)
    for k in range(L):
        psi = step.psi[k]
        mine, other = _divide(psi, prev), _divide(psi[index ^ (1 << k)], prev)
        xk = step.x[:, k]
        c0 = constrain(np.where(xk == 0, mine, other), floor)
        c1 = constrain(np.where(xk == 0, other, mine), floor)
        norm = 0.5 * c0 + 0.5 * c1
        p0 = np.divide(0.5 * c0, norm, out=np.zeros_like(norm), where=norm != 0)
        p = p * np.where(xk == 0, p0, 1.0 - p0)
        factor = factor * norm
        chosen_alive &= np.where(xk == 0, c0, c1) != 0
        prev = psi
    return p, factor, chosen_alive


class Walk(NamedTuple):
    P: np.ndarray | None  # sampling probability of each path (None: not available, dense plans)
    w: np.ndarray | None  # its weight
    Pw: np.ndarray  # their product: the path's contribution to every expectation
    alive: np.ndarray  # no chosen ratio at or below the floor
    capped: np.ndarray  # the weight cap fired on the path
    ovl: np.ndarray  # the stored overlap at the end (the walk's psi of phi_X)
    factor_vs_engine: float  # replica factor vs step_batch's (where the engine's log(norm) is defined)


def replica(enum: Enumeration, floor, cap, shift=0.0):
    """P(X) and w(X) of every path at this floor and cap: engine.make_half_step's weight update (ratio of the
    one-body step, cap, the sweep's factor, the finite check; on the odd half step the population-control factor
    exp(dt shift), a constant shift here as at a run's start (init_prop_state: the walkers' mean local energy), and
    the cap again) and field_sweep's probabilities. The shift is common to all paths: it cancels in every estimator
    and only sets the weights' scale for the cap (without it the weights grow like exp(-dt E) and the cap fires
    after a few steps at dt >= 0.5). Dense plans (no prefix overlaps): the free case only, as the telescoped product
    P w = prod c(now / old) 2^(-L) after / now."""
    nb = 2 ** enum.L
    prefix = enum.steps[0].psi is not None
    if not prefix and (np.isfinite(floor) or np.isfinite(cap)):
        return None
    grow = float(np.exp(enum.dt * shift))
    P, w, Pw = np.ones(1), np.ones(1), np.ones(1)
    alive, capped = np.ones(1, bool), np.zeros(1, bool)
    ovl = np.array([enum.ovl0])
    worst = 0.0
    for step in enum.steps:
        if step.even:
            parent = np.arange(step.now.size) // nb
            P, w, Pw, alive, capped, ovl = (v[parent] for v in (P, w, Pw, alive, capped, ovl))
        ratio = constrain(_divide(step.now, ovl), floor)
        alive = alive & (ratio != 0)
        w, Pw = w * ratio, Pw * ratio
        capped = capped | (w > cap)
        w = np.where(w > cap, 0.0, w)
        if step.even:
            if prefix:
                p, factor, chosen = sweep_replica(step, floor, enum.L)
                engine_factor = step.factor[floor]
                ok = np.isfinite(engine_factor) & (factor > 0)
                worst = max(worst, rel(factor[ok], engine_factor[ok]))
                P, w, alive = P * p, w * factor, alive & chosen
            else:
                Pw = Pw * 0.5 ** enum.L * _divide(step.after, step.now)
            ovl = step.after
        else:
            ovl = step.now
        w = np.where(np.isfinite(w), w, 0.0)
        if not step.even:
            w, Pw = w * grow, Pw * grow
            capped = capped | (w > cap)
            w = np.where(w > cap, 0.0, w)
    if prefix:
        return Walk(P, w, P * w, alive, capped, ovl, worst)
    return Walk(None, None, Pw, alive, capped, ovl, float("nan"))


def check_half_steps(side, data, walkers, floor, cap, dt, shift=0.0, seed=7):
    """engine.make_half_step (one full step, population-control shift `shift`) on a walker batch with its own random
    numbers against the replica's update from step_batch with those numbers: weights, overlaps, walkers (max
    relative)."""
    L = side.model.L
    params = dataclasses.replace(side.params, dt=float(dt), weight_floor=float(floor), weight_cap=float(cap))
    half = jax.jit(engine.make_half_step(side.kernels, params, 1))
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))
    n = ca.shape[0]
    ovl = side.overlaps(ca, cb, data)
    key = jax.random.PRNGKey(seed)
    state = PropState((ca, cb), jnp.ones(n), ovl, key, jnp.asarray(shift, jnp.float64), jnp.asarray(shift, jnp.float64),
                      jnp.zeros((), jnp.int64))
    s2 = half(half(state, jnp.asarray(0), data), jnp.asarray(1), data)

    _, subkey = jax.random.split(key)
    randoms = jax.random.uniform(subkey, (n, L))
    exp_up, exp_dn = engine.spin_propagators(data.exp_h1_half)
    fl = jnp.asarray(floor, jnp.float64)
    a2, b2, now, after, factor, _ = side.step(exp_up @ ca, exp_dn @ cb, randoms, True, data, fl)
    w = constrain(_divide(np.asarray(now), np.asarray(ovl)), floor)
    w = np.where(w > cap, 0.0, w) * np.asarray(factor)
    w = np.where(np.isfinite(w), w, 0.0)
    a3, b3, now2, *_ = side.step(exp_up @ a2, exp_dn @ b2, jnp.zeros((n, L)), False, data, fl)
    w = w * constrain(_divide(np.asarray(now2), np.asarray(after)), floor)
    w = np.where(w > cap, 0.0, w)
    w = np.where(np.isfinite(w), w, 0.0) * np.exp(dt * shift)
    w = np.where(w > cap, 0.0, w)
    return dict(weights=rel(np.asarray(s2.weights), w), overlaps=rel(np.asarray(s2.overlaps), np.asarray(now2)),
                walkers=max(rel(np.asarray(s2.walkers[0]), np.asarray(a3)),
                            rel(np.asarray(s2.walkers[1]), np.asarray(b3))),
                live=int(np.sum(w != 0)), n=int(n))


# ============================================================================
# Fock space
# ============================================================================

def sd_batch(ca, cb):
    """Alpha-block sector amplitudes det(Ca[A]) det(Cb[B]) of a batch of determinants: (n, n_A, n_B)."""
    L = ca.shape[1]
    rows_a, rows_b = hf.sector_basis(L, ca.shape[2])[0], hf.sector_basis(L, cb.shape[2])[0]
    da, db = np.linalg.det(ca[:, rows_a]), np.linalg.det(cb[:, rows_b])
    return da[:, :, None] * db[:, None, :]


def trotter_state(model, dt, n_steps, phi0):
    """(e^{-dt K/2} e^{-dt V} e^{-dt K/2})^n SD(phi0) in the sector (alpha-block amplitudes)."""
    K = hf.hubbard_sector_hamiltonian(model.h1, 0.0, *model.nelec)
    V = np.diag(hf.hubbard_sector_hamiltonian(np.zeros_like(model.h1), model.u, *model.nelec))
    half = scipy.linalg.expm(-0.5 * dt * K)
    amplitudes = hf.sd_amplitudes(*phi0)
    v = amplitudes.ravel()
    for _ in range(n_steps):
        v = half @ (np.exp(-dt * V) * (half @ v))
    return v.reshape(amplitudes.shape)


# ============================================================================
# The comparison
# ============================================================================

def _ratio(num, den):
    return float(num / den) if den != 0 else float("nan")


def _estimators(Pw, ovl, E, psi_m):
    live = Pw != 0
    r = np.where(live, _divide(psi_m, ovl), 0.0)
    E = np.where(live, E, 0.0)
    return _ratio(np.sum(Pw * E), np.sum(Pw)), _ratio(np.sum(Pw * r * E), np.sum(Pw * r)), r


def compare(sides, model, trial, *, dt, n_steps, floor, cap, phi0, check_walkers=None, shift=None, log=print):
    """The enumeration check at one dt for one variant (sides from build_sides). shift: the population-control energy
    shift of the replica (None: the start walker's exact local energy, as init_prop_state starts a run). Returns a
    dict of numbers."""
    A, B, chis = sides["A"], sides["B"], sides["chis"]
    L, nb = model.L, 2 ** model.L
    constrained = (float(floor), float(cap))
    floors = (FREE[0], constrained[0])
    t0 = time.time()
    walk_A = A[chis[0]]
    data_A = walk_A.data(dt)
    enum_A = enumerate_paths(walk_A, data_A, phi0, n_steps, floors, dt)
    ca, cb = enum_A.walkers
    n_paths = len(ca)
    norm = 0.5 ** (L * n_steps)

    T = hf.mps_sector_amplitudes(trial.tensors, *model.nelec)
    H = hf.hubbard_sector_hamiltonian(model.h1, model.u, *model.nelec)
    t = T.ravel()
    sd = sd_batch(ca, cb)
    psi_exact = np.einsum("ab,nab->n", T, sd)
    phi = trotter_state(model, dt, n_steps, phi0)
    t_phi = float(t @ phi.ravel())
    e_start = float(hf.local_energy(T, H, *phi0))
    shift = e_start if shift is None else float(shift)
    grown = float(np.exp(n_steps * dt * shift))  # the population-control factor of every path
    out = dict(variant=sides["variant"], chi_w=sides["chi_w"], dt=float(dt), n_steps=int(n_steps), paths=int(n_paths),
               floor=constrained[0], cap=constrained[1], shift=shift,
               E0=float(hf.ground_state(model.h1, model.u, *model.nelec)[0]),
               E_T=float(t @ H @ t / (t @ t)),
               E_mixed_start=e_start,
               E_proj=float(t @ H @ phi.ravel() / t_phi),
               checks=dict(fock_enumeration_vs_trotter=rel(norm * sd.sum(0), phi),
                           exact_overlap_vs_A_walk_rel_spread=None,
                           prefix_last_vs_after_A=enum_A.prefix_vs_after,
                           fields_vs_forced_A=enum_A.fields_vs_forced),
               rows=[])
    if check_walkers is not None:
        out["checks"]["half_step_A"] = {name: check_half_steps(walk_A, data_A, check_walkers, f, c, dt, shift)
                                        for name, (f, c) in (("free", FREE), ("constrained", constrained))}
    walks_A = {case: replica(enum_A, *fc, shift) for case, fc in (("free", FREE), ("constrained", constrained))}
    r_spread = _divide(psi_exact, walks_A["free"].ovl)
    out["checks"]["exact_overlap_vs_A_walk_rel_spread"] = float(np.ptp(r_spread) / np.max(np.abs(r_spread)))

    for m in chis:
        data_B = B[m].data(dt)
        enum_B = enumerate_paths(B[m], data_B, phi0, n_steps, floors, dt)
        E_A, psi_A = A[m].measure_batch(ca, cb, nb)
        E_B, psi_B = B[m].measure_batch(*enum_B.walkers, nb)
        checks = dict(walkers_A_vs_B=max(rel(enum_B.walkers[s], enum_A.walkers[s]) for s in (0, 1)),
                      A_measure_psi_vs_B_walk_psi=rel(psi_A, enum_B.steps[-1].now),
                      A_measure_psi_vs_B_measure_psi=rel(psi_A, psi_B),
                      A_measure_E_vs_B_measure_E=rel(E_A, E_B),
                      A_measure_psi_vs_exact=rel(psi_A, psi_exact),
                      prefix_last_vs_after_B=enum_B.prefix_vs_after)
        if check_walkers is not None and m == chis[-1]:
            checks["half_step_B"] = {name: check_half_steps(B[m], data_B, check_walkers, f, c, dt, shift)
                                     for name, (f, c) in (("free", FREE), ("constrained", constrained))}
        walks_B = {case: replica(enum_B, *fc, shift) for case, fc in (("free", FREE), ("constrained", constrained))}
        for case in ("free", "constrained"):
            wA, wB = walks_A[case], walks_B[case]
            if wA is None or wB is None:
                continue
            E_A_plain, E_A_rw, r = _estimators(wA.Pw, wA.ovl, E_A, psi_A)
            E_B_plain, _, _ = _estimators(wB.Pw, wB.ovl, E_B, psi_B)
            keep_A, keep_B = wA.alive & ~wA.capped, wB.alive & ~wB.capped
            row = dict(m=int(m), case=case, E_A_plain=E_A_plain, E_A_rw=E_A_rw, E_B=E_B_plain,
                       diff_rw_minus_B=E_A_rw - E_B_plain, diff_plain_minus_B=E_A_plain - E_B_plain,
                       E_B_minus_E_proj=E_B_plain - out["E_proj"], checks=checks,
                       factor_vs_engine_A=wA.factor_vs_engine, factor_vs_engine_B=wB.factor_vs_engine,
                       # P_A w_A r psi_A(phi0) and P_B w_B psi_B(phi0): both 2^(-L n) psi_m(phi_X) on surviving paths
                       per_path_rw_vs_B=rel(wA.Pw * r * enum_A.ovl0, wB.Pw * enum_B.ovl0),
                       norm_A=_ratio(np.sum(wA.Pw * r) * enum_A.ovl0, grown * t_phi),
                       norm_B=_ratio(np.sum(wB.Pw) * enum_B.ovl0, grown * t_phi),
                       sumP_A=None if wA.P is None else float(np.sum(wA.P)),
                       sumP_B=None if wB.P is None else float(np.sum(wB.P)),
                       # the floor's kills (a chosen ratio <= floor) and, separately, the cap's
                       killed_A_only=int(np.sum(~wA.alive & wB.alive)), killed_B_only=int(np.sum(wA.alive & ~wB.alive)),
                       killed_both=int(np.sum(~wA.alive & ~wB.alive)),
                       capped_A=int(np.sum(wA.capped & wA.alive)), capped_B=int(np.sum(wB.capped & wB.alive)),
                       kept_paths_differ=int(np.sum(keep_A != keep_B)),
                       kept_A=_ratio(norm * np.sum(np.where(keep_A, psi_exact, 0.0)), t_phi),
                       kept_B=_ratio(norm * np.sum(np.where(keep_B, psi_exact, 0.0)), t_phi))
            for name, w, ovl0 in (("A", wA, enum_A.ovl0), ("B", wB, enum_B.ovl0)):
                keep = w.alive & ~w.capped
                closed = np.where(keep, norm * grown * w.ovl / ovl0, 0.0)
                row[f"closed_form_{name}"] = rel(w.Pw, closed)
            if case == "constrained":  # A's free walk with B's kills: the reweighted estimator must become E_B
                free_A = walks_A["free"]
                Pw = np.where(keep_B, free_A.Pw, 0.0)
                row["E_hybrid"] = _estimators(Pw, free_A.ovl, E_A, psi_A)[1]
                row["hybrid_minus_B"] = row["E_hybrid"] - E_B_plain
            out["rows"].append(row)
    out["seconds"] = time.time() - t0
    out["engine_calls"] = enum_A.calls
    return out


def print_result(res, log=print):
    log(f"\n=== {res['variant']}  chi_w {res['chi_w']}  dt {res['dt']}  steps {res['n_steps']}  paths {res['paths']}  "
        f"({res['seconds']:.0f} s)")
    log(f"  E0 {res['E0']:.10f}  E_T {res['E_T']:.10f}  E_L(phi0) {res['E_mixed_start']:.10f}  "
        f"E_proj (exact free projection) {res['E_proj']:.10f}  shift {res['shift']:.6f}")
    c = res["checks"]
    log(f"  Fock: sum_X 2^-Ln SD(phi_X) vs Trotter product {c['fock_enumeration_vs_trotter']:.1e};  "
        f"forced fields applied {c['fields_vs_forced_A']:.1e};  "
        f"last prefix overlap vs step_batch after {c['prefix_last_vs_after_A']:.1e};  "
        f"exact/walk overlap ratio spread over paths {c['exact_overlap_vs_A_walk_rel_spread']:.2e}")
    for key in ("half_step_A",):
        if key in c:
            for case, d in c[key].items():
                log(f"  make_half_step vs replica ({key[-1]}, {case}): weights {d['weights']:.1e}  overlaps "
                    f"{d['overlaps']:.1e}  walkers {d['walkers']:.1e}  ({d['live']}/{d['n']} alive)")
    seen = set()
    for row in res["rows"]:
        k = row["checks"]
        if row["m"] not in seen:
            seen.add(row["m"])
            log(f"  m {row['m']}: walkers A vs B {k['walkers_A_vs_B']:.1e}; psi: A-measure vs B-walk "
                f"{k['A_measure_psi_vs_B_walk_psi']:.1e}, vs B-measure {k['A_measure_psi_vs_B_measure_psi']:.1e}, "
                f"vs exact {k['A_measure_psi_vs_exact']:.1e}; E_m: A-measure vs B-measure "
                f"{k['A_measure_E_vs_B_measure_E']:.1e}")
            for case, d in k.get("half_step_B", {}).items():
                log(f"  make_half_step vs replica (B, {case}): weights {d['weights']:.1e}  overlaps "
                    f"{d['overlaps']:.1e}  walkers {d['walkers']:.1e}  ({d['live']}/{d['n']} alive)")
    log(f"  {'m':>3} {'case':<11} {'E_A plain':>14} {'E_A rw':>14} {'E_B':>14} {'rw - B':>10} {'plain - B':>10} "
        f"{'B - proj':>10} {'hyb - B':>9} {'path rw/B':>9} {'closed A/B':>17} {'sumP A/B':>15} "
        f"{'kill A/B/both':>13} {'kept A/B':>15} {'cap A/B':>7} {'factor A/B':>17}")
    for row in res["rows"]:
        def f(v, fmt):
            return "-" if v is None else format(v, fmt)
        log(f"  {row['m']:>3} {row['case']:<11} {row['E_A_plain']:>14.10f} {row['E_A_rw']:>14.10f} "
            f"{row['E_B']:>14.10f} {row['diff_rw_minus_B']:>10.2e} {row['diff_plain_minus_B']:>10.2e} "
            f"{row['E_B_minus_E_proj']:>10.2e} {f(row.get('hybrid_minus_B'), '9.1e'):>9} "
            f"{row['per_path_rw_vs_B']:>9.1e} "
            f"{row['closed_form_A']:>8.1e}/{row['closed_form_B']:<8.1e} "
            f"{f(row['sumP_A'], '.5f'):>7}/{f(row['sumP_B'], '.5f'):<7} "
            f"{row['killed_A_only']:>4}/{row['killed_B_only']}/{row['killed_both']:<4} "
            f"{row['kept_A']:>7.4f}/{row['kept_B']:<7.4f} {row['capped_A']:>3}/{row['capped_B']:<3} "
            f"{f(row['factor_vs_engine_A'], '.1e'):>8}/{f(row['factor_vs_engine_B'], '.1e'):<8}")


# ============================================================================
# Monte Carlo on the same lattice
# ============================================================================

def run_mc(model, trial, variant, chi_w, m, args):
    """A run at walker bond chi_w measured at m (its reweighted estimator) and B at walker bond m, both constrained
    with population control: E, E_rw and their errors."""
    params = make_params(variant, chi_w, m, dt=args.mc_dt, n_walkers=args.mc_walkers, n_prop_steps=args.mc_steps,
                         n_eql_blocks=args.mc_eql, n_blocks=args.mc_blocks, seed=args.mc_seed,
                         weight_floor=args.floor, weight_cap=args.cap)
    run = prepare_mps_cpmc(sys=model.sys, params=params, ham_data=model.ham, trial=trial, verbose=False)
    result = run_prepared(run)
    rw = trot_driver.reweighted_energy_analysis(result.block_diagnostics, error_method=result.error_method)
    return dict(variant=variant, chi_w=int(chi_w), m=int(m), E=float(result.mean_energy),
                E_err=float(result.stderr_energy), E_rw=None if rw is None else rw["mean"],
                E_rw_err=None if rw is None else rw["stderr"])


# ============================================================================
# Main
# ============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description="Is the reweighted estimator (walk at chi_w, measured at m) the walk at "
                                             "bond m? Exact path enumeration on the 2x3 Hubbard lattice.")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--chi-w-sector", type=int, default=2, help="walker bond of run A, sector plan")
    ap.add_argument("--chi-w-dense", type=int, default=4, help="walker bond of run A, dense plan")
    ap.add_argument("--measure-chis", type=int, nargs="+", default=[4, 64],
                    help="measurement bonds m of A = walker bonds of B, sector (4 truncates, 64 is exact on 6 sites)")
    ap.add_argument("--measure-chis-dense", type=int, nargs="+", default=[64], help="the same, dense-mpo")
    ap.add_argument("--dts", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    ap.add_argument("--n-steps", type=int, default=2, help="CPMC steps enumerated (2^(6 n) paths)")
    ap.add_argument("--floor", type=float, default=1.0e-8, help="weight_floor of the constrained case (production)")
    ap.add_argument("--cap", type=float, default=100.0, help="weight_cap of the constrained case")
    ap.add_argument("--u", type=float, default=4.0)
    ap.add_argument("--trial", choices=("noisy", "exact", "uhf"), default="noisy")
    ap.add_argument("--trial-noise", type=float, default=0.05,
                    help="noisy trial: N(0, 1) noise on the exact MPS entries (0.2 ruins it: E_T -0.13 vs E0 -8.23)")
    ap.add_argument("--shift", type=float, default=None,
                    help="population-control energy shift of the replica (default: the start walker's local energy)")
    ap.add_argument("--trial-seed", type=int, default=5)
    ap.add_argument("--walker-seed", type=int, default=3)
    ap.add_argument("--no-half-step-check", action="store_true",
                    help="skip engine.make_half_step vs the replica (run at the first dt only)")
    ap.add_argument("--mode", choices=("enumeration", "mc"), default="enumeration",
                    help="enumeration: the exact path sums; mc: Monte Carlo runs A (reweighted) and B per variant and m")
    ap.add_argument("--mc-dt", type=float, default=0.05)
    ap.add_argument("--mc-walkers", type=int, default=200)
    ap.add_argument("--mc-steps", type=int, default=20)
    ap.add_argument("--mc-eql", type=int, default=20)
    ap.add_argument("--mc-blocks", type=int, default=200)
    ap.add_argument("--mc-seed", type=int, default=11)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    model = build_model(args.u)
    trial = build_trial(model, args.trial, args.trial_noise, args.trial_seed)
    phi0 = start_walker(model, args.walker_seed)
    rng = np.random.default_rng(args.walker_seed + 1)
    check_walkers = None if args.no_half_step_check else [
        (hf.nonorthonormal(a, rng), hf.nonorthonormal(b, rng))
        for a, b in hf.random_field_walkers(model.h1, model.u, 0.1, *phi0, n=8, steps=10, seed=args.walker_seed + 2)]
    print(f"2x3 Hubbard, U {model.u}, nelec {model.nelec}, trial {args.trial} (noise {args.trial_noise}); "
          f"jax {jax.__version__} on {jax.default_backend()}")
    results = dict(args=vars(args), enumeration=[], mc=[])
    for variant in args.variants if args.mode == "enumeration" else ():
        chi_w = args.chi_w_sector if variant == "sector" else args.chi_w_dense
        chis = args.measure_chis if variant == "sector" else args.measure_chis_dense
        sides = build_sides(model, trial, variant, chi_w, chis)
        for i, dt in enumerate(args.dts):
            res = compare(sides, model, trial, dt=dt, n_steps=args.n_steps, floor=args.floor, cap=args.cap,
                          phi0=phi0, check_walkers=check_walkers if i == 0 else None, shift=args.shift)
            print_result(res)
            results["enumeration"].append(res)
            _save(results, args.out)
    if args.mode == "mc":
        e0 = float(hf.ground_state(model.h1, model.u, *model.nelec)[0])
        print(f"\n=== Monte Carlo (dt {args.mc_dt}, {args.mc_walkers} walkers, {args.mc_eql}+{args.mc_blocks} blocks "
              f"of {args.mc_steps} steps, floor {args.floor}, cap {args.cap}); E0 {e0:.6f}")
        for variant in args.variants:
            chi_w = args.chi_w_sector if variant == "sector" else args.chi_w_dense
            chis = args.measure_chis if variant == "sector" else args.measure_chis_dense
            for m in chis:
                for label, (cw, mm) in (("A", (chi_w, m)), ("B", (m, m))):
                    row = dict(run=label, **run_mc(model, trial, variant, cw, mm, args))
                    results["mc"].append(row)
                    rw = "" if row["E_rw"] is None else f"  E_rw {row['E_rw']:.6f} +- {row['E_rw_err']:.6f}"
                    print(f"  {variant:<9} {label} chi_w {cw:>3} m {mm:>3}: E {row['E']:.6f} +- {row['E_err']:.6f}"
                          f"{rw}  (E - E0 {row['E'] - e0:+.6f})")
                    _save(results, args.out)
    print(f"\nresults: {args.out}")


def _save(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=1, default=float)


if __name__ == "__main__":
    main()
