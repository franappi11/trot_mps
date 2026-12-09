"""Local energies by finite differences on the GPU (trot/gmps/fd_local_energy_4x4.ipynb), next to the MPO energy of the
production measurement (dense_engine.mpo_contract with the whole Hubbard MPO).

For a walker W (both spins) the local energy <T|H|W> / <T|W> is E1 + E2:
  E1 = d/de log <T|exp(e H1)|W> at e = 0. exp(e H1)|W> is the determinant exp(e h1) W, so E1 is the central difference
       (log|O(+e)| - log|O(-e)|) / (2 e) of the overlaps O(+-e) = det R(+-e) <T|Q(+-e)> of the walkers
       exp(+-e h1) W = Q(+-e) R(+-e), each orthonormalised (its det R kept), converted and contracted with the trial.
       The log form leaves the error e^2 k3 / 6 (k3 the third cumulant of H1 in the mixed estimator) and adds the
       overlaps' noise divided by 2 e, so the conversion should be precise (DenseSpec(gate="jw", move="jw"),
       CONVERTERS["exact"]).
  E2 = U sum_i <T|n_i,up n_i,dn|W> / <T|W>: mpo_contract with the interaction-only MPO hubbard_mpo_from_h1(0, U) of
       bond 2 (the overlap channel and the finished one), so the production kernels (TROT_TRIAL_GEMM) run on 2 channel
       rows per site instead of the whole MPO's (26 on the 6x6, 34 on the 8x8).
W, W(+e) and W(-e) are converted together and go through one 2-channel sweep each: W's gives E2, all three their
overlaps (the double occupancies of W(+-e) are not used).

At a truncating walker bond the FD energy differentiates the truncated overlap, which loses the derivative's new
directions (of size e) against the walker's own discarded states: a bias independent of e, 10-24x the MPO energy's
error on the 6x6 (notes/fd_energy_findings.md). make_tangent_energy removes the step: per channel, with Q the
orthonormal walker and X = (1 - Q Q^T) h1 Q,
  H1 |Q> = tr(Q^T h1 Q) |Q> + d/dlam |det(Q + lam X)>,
and the second term (the single excitations of |Q>) is converted together with |Q> through the walker's own circuit,
every truncation keeping the largest Schmidt states of the pair (dense_conversion, "Tangent"). One 2-channel sweep of
the joint channels (dense_engine.mpo_environment) gives the overlap, both derivatives' overlaps and E2. Measured
(4x4, 6x6): 8-100x the FD error, as the sum of single excitations needs a far larger bond than the walker.
make_excitation_energy writes that sum as at most N determinants per channel (the natural transition orbitals of X,
excitation_terms) and converts each on its own, at the walker's bond: no compression of the sum, no step; the
prototype is tests/test_excitation_energy.py.

Why a few walkers' FD energies are far worse than the median's: the mechanism the FD study tests (make_overlap_scan,
profile_6x6_engines --fd-study, notes/fd_energy_findings.md section 14; the 6x6 data so far fit it: the same walkers
and the same errors with the production and the exact conversion, so not rounding, and a walker's error rising and
falling with the step). The truncated overlap log|<T|W_chi(e)>| is not a smooth function of e. A
gate's truncation keeps its chi largest Schmidt states; states of different charges (electrons left of the bond) sit in
different blocks of the gate's matrix, so their weights cross freely as e moves, and at a crossing at the cut the kept
set changes and the truncated overlap jumps. The FD energy at step h is the secant over [-h, h]: a crossing inside it
adds jump / (2 h). Crossings sit at random e per walker, so most walkers have none within a small h and a few have one:
a heavy tail whose size grows as 1/h. States of one charge repel instead (an avoided crossing): no jump, but a slope of
about amplitude / gap near it (_cut_spectrum's excess). The MPO energy evaluates the walker at e = 0 alone and feels
neither.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from trot.gmps import dense_engine, engine
from trot.meas.mps import hubbard_mpo_from_h1
from trot.trial.mps import make_dense_walker_plan

# the walker conversions of the FD energy: (gate, move) of DenseSpec, "production" the measurement plan's own
# sector: the sector-blocked SVD (trot.gmps.sector_svd) with gram fallback; sector_exact: with jw fallback, precise throughout
CONVERTERS = {"production": None, "qr": ("gram", "qr"), "exact": ("jw", "jw"), "svd": ("svd", "qr"),
              "sector": ("sector", "sector"), "sector_exact": ("sector_exact", "sector_exact")}


def fd_steps(h1, eps):
    """(2, L, L) exp(+eps h1) and exp(-eps h1), from the host eigendecomposition of the symmetric h1."""
    w, V = np.linalg.eigh(np.asarray(h1, dtype=float))
    return jnp.asarray(np.stack([(V * np.exp(sign * float(eps) * w)) @ V.T for sign in (1.0, -1.0)]))


def interaction_gathers(h1, u):
    """DeviceData.htrial of the interaction-only MPO U sum_i n_i,up n_i,dn (bond 2) for mpo_contract."""
    mpo = dense_engine.mpo_site_tensors(hubbard_mpo_from_h1(np.zeros_like(np.asarray(h1, dtype=float)), float(u)))
    return dense_engine.mpo_device_blocks(mpo)


def fd_plan(plan, converter="exact", chi=None):
    """The dense walker plan of an FD conversion (CONVERTERS): plan's reference and gate circuit with the converter's
    gates and centre moves, at bond chi (default plan's), with caches of its own. Its trial layout is plan's (it
    depends on the trial's labels alone), so plan's measurement trial blocks serve it."""
    if converter not in CONVERTERS:
        raise ValueError(f"converter must be one of {tuple(CONVERTERS)}, got {converter!r}")
    if plan.dense is None:
        raise ValueError("the FD energy needs a dense walker plan")
    if CONVERTERS[converter] is None and chi in (None, plan.dense.chi):
        return plan
    spec = plan.dense if CONVERTERS[converter] is None else plan.dense._replace(gate=CONVERTERS[converter][0],
                                                                                 move=CONVERTERS[converter][1])
    spec = spec._replace(chi=int(chi)) if chi is not None else spec
    Ra, Rb = plan.reference
    return make_dense_walker_plan(Ra, Rb, plan.orbital_plans, spec, sector_buckets=plan.sector_buckets,
                                  walker_qr=plan.walker_qr)


@dataclass(frozen=True, eq=False)
class FdEnergy:
    """The FD energy of a dense walker plan (make_fd_energy). convert(ca, cb, steps) -> the converted walkers W, W(+e),
    W(-e) of a batch, every leaf (n, 3, ...), with their log |det R gauge| and its sign; measure(*converted, trial,
    gathers, eps) -> (E, E1, E2, ok) per walker, ok False where the three overlaps' signs differ (a walker at a node)
    or a value is not finite; chunked(...) does both on all walkers, converting first as FusedMeasurement.chunked.
    Not a NamedTuple: jax.jit keeps a weak reference to the function (meas.mps.FusedMeasurement)."""
    convert: Callable
    measure: Callable

    def __call__(self, ca, cb, trial, gathers, steps, eps):
        converted = self.convert(ca, cb, steps)
        if engine.MEASURE_BARRIER:
            converted = jax.lax.optimization_barrier(converted)
        return self.measure(*converted, trial, gathers, eps)

    def chunked(self, ca, cb, trial, gathers, steps, eps, n_chunks):
        """(E, E1, E2, ok) of all walkers in n_chunks chunks (engine.chunked); with engine.MEASURE_CONVERT_CHUNK > 0
        the walkers are converted first, in chunks of up to that many (times 3), then contracted, with an optimization
        barrier between (MEASURE_BARRIER): the structure of FusedMeasurement.chunked plus that barrier, as
        ClassicalEnergy.chunked."""
        if engine.MEASURE_CONVERT_CHUNK <= 0:
            return engine.chunked(lambda a, b: self(a, b, trial, gathers, steps, eps), n_chunks, ca, cb)
        converted = engine.chunked(lambda a, b: self.convert(a, b, steps), engine.convert_chunks(ca.shape[0]), ca, cb)
        if engine.MEASURE_BARRIER:  # without it the compile took over 100 GB of host memory (jobs 7394966-71)
            converted = jax.lax.optimization_barrier(converted)
        return engine.chunked(lambda *walkers: self.measure(*walkers, trial, gathers, eps), n_chunks, *converted)


@dataclass(frozen=True, eq=False)
class ClassicalEnergy:
    """The MPO energy (numerator / overlap of mpo_contract) of walkers converted by a plan, exactly as the production
    measurement computes it (meas.mps.FusedMeasurement without szsz): convert(ca, cb) -> the converted walkers,
    measure(*converted, trial, gathers) -> local energies; chunked(...) converts first in chunks of up to
    MEASURE_CONVERT_CHUNK walkers, then measures in n_chunks chunks. With the measurement plan and the whole MPO's gathers
    it is the production energy; with an FD plan, the classical energy of the FD energy's converted walkers."""
    convert: Callable
    measure: Callable

    def __call__(self, ca, cb, trial, gathers):
        converted = self.convert(ca, cb)
        if engine.MEASURE_BARRIER:
            converted = jax.lax.optimization_barrier(converted)
        return self.measure(*converted, trial, gathers)

    def chunked(self, ca, cb, trial, gathers, n_chunks):
        if engine.MEASURE_CONVERT_CHUNK <= 0:
            return engine.chunked(lambda a, b: self(a, b, trial, gathers), n_chunks, ca, cb)
        converted = engine.chunked(self.convert, engine.convert_chunks(ca.shape[0]), ca, cb)
        if engine.MEASURE_BARRIER:  # as FdEnergy.chunked: the same structure for both, so the timings compare
            converted = jax.lax.optimization_barrier(converted)
        return engine.chunked(lambda *walkers: self.measure(*walkers, trial, gathers), n_chunks, *converted)


def _stacked(fn, x, n):
    """fn on x's leaves flattened from (n, 3, ...) to (3 n, ...), the result's leaves back to (n, 3, ...)."""
    out = fn(*jax.tree_util.tree_map(lambda y: y.reshape((-1,) + y.shape[2:]), x))
    return jax.tree_util.tree_map(lambda y: y.reshape((n, 3) + y.shape[1:]), out)


def make_fd_energy(plan, layout, batch_qr, sequential=False, freeze=False, tie=0.0) -> FdEnergy:
    """The FdEnergy of a dense walker plan (fd_plan) whose trial blocks have this layout (the measurement plan's
    overlap_plan.layout); batch_qr the plan's (engine.make_batch_qr), which returns positive det R. sequential: the
    sweeps of a chunk's walkers and of W, W(+e), W(-e) one at a time (lax.map) instead of together (vmap): a third of
    the intermediates per walker, for large walker bonds (the left-layout intermediate is 64 bond^2 chi_T bytes per
    walker and site: 17 GB at bond 512 and chi_T 1024). freeze (gram or jw gates): the frozen choice. W is converted
    first, each gate keeping its K largest states minus the near-ties inside a charge (relative gap below tie;
    dense_conversion._choose), and W(+-e) keep exactly as many states of each charge at each gate. So no kept state is
    traded for one of another charge between the three, and the overlap has no jumps (module docstring)."""
    convert_one = dense_engine.dense_converter(plan, labelled=True)
    frozen_one = dense_engine.dense_study_converter(plan, frozen=True, tie=tie) if freeze else None

    def orthonormal(a, b):
        qa, da = batch_qr(a)
        qb, db = batch_qr(b)
        return qa, qb, jnp.log(da) + jnp.log(db)

    def convert(ca, cb, steps):
        n = ca.shape[0]
        walkers = [jnp.stack([C, steps[0] @ C, steps[1] @ C], axis=1) for C in (ca, cb)]  # (n, 3, L, N)
        if not freeze:
            def one(a, b):
                qa, qb, log_det = orthonormal(a, b)
                alpha, beta, signs, gauge, labels = jax.vmap(convert_one)(qa, qb)
                return alpha, beta, signs, labels, log_det + jnp.log(jnp.abs(gauge)), jnp.sign(gauge)

            return _stacked(one, walkers, n)
        qa, qb, log_det = _stacked(orthonormal, walkers, n)  # (n, 3, ...)
        # W first, choosing its kept states per charge at every gate; then W(+-e), (2 n) walkers, with W's counts
        *w0, _, counts = jax.vmap(frozen_one)(qa[:, 0], qb[:, 0])
        flat = lambda x: x.reshape((2 * n,) + x.shape[2:])
        twice = jax.tree_util.tree_map(lambda c: jnp.repeat(c, 2, axis=0), counts)
        *w1, _, _ = jax.vmap(frozen_one)(flat(qa[:, 1:]), flat(qb[:, 1:]), twice)
        alpha, beta, signs, gauge, labels = jax.tree_util.tree_map(
            lambda x, y: jnp.concatenate([x[:, None], y.reshape((n, 2) + y.shape[1:])], axis=1), tuple(w0), tuple(w1))
        return alpha, beta, signs, labels, log_det + jnp.log(jnp.abs(gauge)), jnp.sign(gauge)

    def measure(alpha, beta, signs, labels, log_det, sign, trial, gathers, eps):
        n = log_det.shape[0]

        def sweep(a, b, s, q):
            one = lambda w: dense_engine.mpo_contract(*w[:3], trial, gathers, layout, w[3])
            return jax.lax.map(one, (a, b, s, q)) if sequential else jax.vmap(lambda *w: one(w))(a, b, s, q)

        overlap, numerator = _stacked(sweep, (alpha, beta, signs, labels), n)  # (n, 3)
        log_o = log_det + jnp.log(jnp.abs(overlap))
        sign_o = sign * jnp.sign(overlap)
        e1 = (log_o[:, 1] - log_o[:, 2]) / (2.0 * eps)
        e2 = numerator[:, 0] / overlap[:, 0]
        ok = (sign_o[:, 1] == sign_o[:, 0]) & (sign_o[:, 2] == sign_o[:, 0]) & jnp.isfinite(e1) & jnp.isfinite(e2)
        return e1 + e2, e1, e2, ok

    return FdEnergy(convert, measure)


def make_classical_energy(plan, layout, batch_qr) -> ClassicalEnergy:
    """The ClassicalEnergy of walkers converted by this plan, whose trial blocks have this layout: the convert and
    energy functions of meas.mps.fused_measurement (batch_qr, the labelled conversion, mpo_contract)."""
    convert_one = dense_engine.dense_converter(plan, labelled=True)

    def convert(ca, cb):
        qa, _ = batch_qr(ca)
        qb, _ = batch_qr(cb)
        alpha, beta, signs, _, labels = jax.vmap(convert_one)(qa, qb)
        return alpha, beta, signs, labels

    def measure(alpha, beta, signs, labels, trial, gathers):
        overlap, numerator = jax.vmap(lambda *w: dense_engine.mpo_contract(*w[:3], trial, gathers, layout, w[3]))(
            alpha, beta, signs, labels)
        return numerator / overlap

    return ClassicalEnergy(convert, measure)


def propagators(h1, eps):
    """(P, L, L) exp(e h1) at each step e of eps (P,), by fd_steps' formula (so equal to it at +-e, bit for bit)."""
    w, V = np.linalg.eigh(np.asarray(h1, dtype=float))
    return jnp.asarray(np.stack([(V * np.exp(float(e) * w)) @ V.T for e in np.atleast_1d(eps)]))


def make_overlap_scan(plan, layout, batch_qr, window=8, freeze=False, tie=0.0):
    """The overlap of one walker along the one-body direction, for the FD study (profile_6x6_engines --fd-study):
    scan(ca, cb, props, trial, gathers), with one walker's channels ca (L, N_up), cb (L, N_dn) and propagators props
    (P, L, L) (propagators(h1, e) at P steps e), returns (log_o, log_unit, sign, e2, spectra) per step, as
    make_fd_energy computes them:
      log_o    log |<T|W_chi(e)>|, W_chi(e) the converted (truncated) walker exp(e h1) W, its det R and gauge
               included: the FD energy at step h is (log_o(h) - log_o(-h)) / (2 h) plus the U term at e = 0;
      log_unit log |<T|Q_chi(e)>|, the same without det R: the orthonormalised walker's (norm 1 before the
               truncation), comparable between walkers;
      sign     the overlap's sign;
      e2       the U term of W_chi(e) (gathers: interaction_gathers);
      spectra  per channel (up, down) the Schmidt spectrum of every gate around its cut, window states either side
               (dense_engine.dense_study_converter; dense_conversion._cut_spectrum), leaves (P, gates, ...); empty
               dicts with window 0.
    freeze: make_fd_energy's frozen choice, the walker's own (at e = 0, near-ties inside a charge within tie dropped)
    imposed at every step. The P walkers are converted and contracted together (vmap): P is the memory knob."""
    convert_one = dense_engine.dense_study_converter(plan, window, frozen=freeze, tie=tie)

    def scan(ca, cb, props, trial, gathers):
        qa, da = batch_qr(jnp.einsum("pij,jk->pik", props, ca))
        qb, db = batch_qr(jnp.einsum("pij,jk->pik", props, cb))
        if freeze:  # the choice of the walker itself, e = 0
            q0a, _ = batch_qr(ca[None])
            q0b, _ = batch_qr(cb[None])
            counts = convert_one(q0a[0], q0b[0])[6]
            alpha, beta, signs, gauge, labels, spectra, _ = jax.vmap(lambda a, b: convert_one(a, b, counts))(qa, qb)
        else:
            alpha, beta, signs, gauge, labels, spectra, _ = jax.vmap(convert_one)(qa, qb)
        overlap, numerator = jax.vmap(lambda *w: dense_engine.mpo_contract(*w[:3], trial, gathers, layout, w[3]))(
            alpha, beta, signs, labels)
        log_unit = jnp.log(jnp.abs(gauge)) + jnp.log(jnp.abs(overlap))
        log_o = jnp.log(da) + jnp.log(db) + log_unit
        return log_o, log_unit, jnp.sign(gauge) * jnp.sign(overlap), numerator / overlap, spectra

    return scan


def tangent_directions(h1, Q):
    """(X, diagonal) of orthonormal walkers' channels Q (n, L, N): X = (1 - Q Q^T) h1 Q, the one-body operator's
    single excitations, and diagonal = tr(Q^T h1 Q), its expectation value in |Q>."""
    HQ = jnp.einsum("ij,njk->nik", h1, Q)
    overlaps = jnp.einsum("nik,nil->nkl", Q, HQ)
    return HQ - jnp.einsum("nik,nkl->nil", Q, overlaps), jnp.trace(overlaps, axis1=1, axis2=2)


def make_tangent_energy(plan, layout, batch_qr, h1, weight=1.0) -> ClassicalEnergy:
    """The tangent local energy (module docstring) of walkers converted by this dense walker plan, whose trial blocks
    have this layout, as a ClassicalEnergy: convert(ca, cb) -> the joint channels with each walker's one-body
    expectation value tr(Q^T h1 Q) (both spins) and the channels' scales; measure(*converted, trial, gathers) ->
    (E, E1, E2, ok) per walker with gathers the interaction-only MPO's (interaction_gathers), ok False where a value is
    not finite. weight: the derivative's norm against the walker's (1) in the truncations' choice of states. Exact
    without truncation, whatever the weight."""
    convert_one = dense_engine.dense_tangent_converter(plan)
    h1 = jnp.asarray(h1)

    def convert(ca, cb):
        qa, _ = batch_qr(ca)
        qb, _ = batch_qr(cb)
        (xa, da), (xb, db) = tangent_directions(h1, qa), tangent_directions(h1, qb)
        alpha, beta, signs, labels, _, scales = jax.vmap(lambda *w: convert_one(*w, weight))(qa, qb, xa, xb)
        return alpha, beta, signs, labels, da + db, scales

    def measure(alpha, beta, signs, labels, diagonal, scales, trial, gathers):
        E = jax.vmap(lambda *w: dense_engine.mpo_environment(*w[:3], trial, gathers, layout, w[3]))(
            alpha, beta, signs, labels)  # (n, 2, 2, 2, 1): (alpha state, beta state, overlap / finished term)
        overlap = E[:, 0, 0, 0, 0]
        e1 = diagonal + (E[:, 1, 0, 0, 0] / scales[:, 0] + E[:, 0, 1, 0, 0] / scales[:, 1]) / overlap
        e2 = E[:, 0, 0, 1, 0] / overlap
        return e1 + e2, e1, e2, jnp.isfinite(e1) & jnp.isfinite(e2)

    return ClassicalEnergy(convert, measure)


def excitation_terms(h1, Q, tolerance):
    """The one-body operator's action on orthonormal walkers' channels Q (n, L, N) as determinants (natural transition
    orbitals): with X = (1 - Q Q^T) h1 Q = sum_m sigma_m u_m v_m^T (its SVD),
      H1 |Q> = tr(Q^T h1 Q) |Q> + sum_m sigma_m |Q_m>,  Q_m = Q + (u_m - Q v_m) v_m^T,
    Q_m the walker with its orbital Q v_m replaced by u_m: orthonormal, orthogonal to |Q> and to each other. Returns
    (diagonal (n,), sigma (n, N), Q_m (n, N, L, N)); a term with sigma_m <= tolerance (X rank deficient: u_m is then
    arbitrary) gets sigma_m = 0 and Q_m = Q, a harmless determinant. Q_m does not change when (u_m, v_m) change sign
    together; within a degenerate sigma the choice of the pairs is the SVD's."""
    X, diagonal = tangent_directions(h1, Q)
    U, sigma, Vt = jnp.linalg.svd(X, full_matrices=False)  # (n, L, N), (n, N), (n, N, N)
    replaced = jnp.einsum("nlk,nmk->nml", Q, Vt)  # Q v_m, (n, N, L)
    excited = Q[:, None] + jnp.einsum("nml,nmk->nmlk", jnp.swapaxes(U, 1, 2) - replaced, Vt)
    keep = sigma > tolerance
    return diagonal, jnp.where(keep, sigma, 0.0), jnp.where(keep[..., None, None], excited, Q[:, None])


def make_excitation_energy(plan, layout, batch_qr, h1) -> ClassicalEnergy:
    """The excitation local energy of walkers converted by this dense walker plan, whose trial blocks have this layout,
    as a ClassicalEnergy: E1 = sum over channels of tr(Q^T h1 Q) + sum_m sigma_m <T|Q_m> / <T|Q> (excitation_terms),
    every determinant Q_m converted on its own, with its own truncation (dense_excitation_converter), so the one-body
    action is never compressed into one MPS (the tangent energy's flaw: notes/fd_energy_findings.md, section 11.1);
    E2 from the walker's own pair. convert(ca, cb) -> the 1 + Na + Nb converted pairs per walker, their det R and gauge
    factors, the diagonal and the sigmas; measure(*converted, trial, gathers) -> (E, E1, E2, ok) with gathers the
    interaction-only MPO's (interaction_gathers), ok False where a value is not finite. Exact without truncation. Cost:
    Na + Nb + 2 channel conversions and 1 + Na + Nb two-channel sweeps per walker (the sweeps' U terms of the excited
    pairs are not used)."""
    convert_one = dense_engine.dense_excitation_converter(plan)
    tolerance = 64.0 * np.finfo(float).eps * max(1.0, float(np.linalg.norm(np.asarray(h1, dtype=float), 2)))
    h1 = jnp.asarray(h1)

    def channel(C):
        """(diagonal, sigma, Q stack (n, 1 + N, L, N), its det R (n, 1 + N)) of one channel's walkers."""
        Q, _ = batch_qr(C)
        diagonal, sigma, excited = excitation_terms(h1, Q, tolerance)
        stack = jnp.concatenate([Q[:, None], excited], axis=1)
        n, m = stack.shape[:2]
        Q, det = batch_qr(stack.reshape((n * m,) + stack.shape[2:]))  # det 1 up to rounding: Q_m are orthonormal
        return diagonal, sigma, Q.reshape(stack.shape), det.reshape(n, m)

    def convert(ca, cb):
        (da, sa, qa, ra), (db, sb, qb, rb) = channel(ca), channel(cb)
        na, nb = sa.shape[1], sb.shape[1]
        alpha, beta, signs, gauge, labels = jax.vmap(convert_one)(qa, qb)  # leaves (n, 1 + Na + Nb, ...)
        factor = gauge * jnp.concatenate([ra * rb[:, :1], ra[:, :1] * rb[:, 1:]], axis=1)
        return alpha, beta, signs, labels, factor, da + db, jnp.concatenate([sa, sb], axis=1)

    def measure(alpha, beta, signs, labels, factor, diagonal, sigma, trial, gathers):
        def sweep(*w):
            return jax.vmap(lambda *p: dense_engine.mpo_contract(*p[:3], trial, gathers, layout, p[3]))(*w)

        overlap, numerator = jax.vmap(sweep)(alpha, beta, signs, labels)  # (n, 1 + Na + Nb)
        overlaps = factor * overlap
        e1 = diagonal + jnp.sum(sigma * overlaps[:, 1:], axis=1) / overlaps[:, 0]
        e2 = numerator[:, 0] / overlap[:, 0]
        return e1 + e2, e1, e2, jnp.isfinite(e1) & jnp.isfinite(e2)

    return ClassicalEnergy(convert, measure)


# ============================================================================
# The reference: the classical energy at large walker bonds
# ============================================================================

def hopping_groups(h1):
    """h1 as a sum of symmetric matrices, each holding the hoppings i < j of sites i whose spans (i, max j] never
    overlap, the first also the diagonal. hubbard_mpo_from_h1 gives a site's open hoppings one slot of four channels,
    so each group's MPO has bond 6 (the identity, one slot, the finished term) where the whole h1's has 2 + 4 x (the
    most sites open across a cut): 26 on the 6x6, 34 on the 8x8. The groups are the colours of the spans' interval
    graph, first fit by left end: exactly that most open sites (6 and 8)."""
    h1 = np.asarray(h1, dtype=float)
    upper = np.triu(h1, 1)
    ends, groups = [], []
    for i in range(len(h1)):
        partners = np.flatnonzero(upper[i])
        if not len(partners):
            continue
        g = next((g for g, end in enumerate(ends) if end <= i), None)
        if g is None:
            g = len(ends)
            ends.append(0)
            groups.append(np.zeros_like(h1))
        ends[g] = int(partners.max())
        groups[g][i, partners] = groups[g][partners, i] = upper[i, partners]
    groups = groups or [np.zeros_like(h1)]
    groups[0] = groups[0] + np.diag(np.diag(h1))
    return groups


def split_gathers(h1, u):
    """DeviceData.htrial of every hopping group's MPO (hopping_groups), the first with the interaction U: their
    mpo_contract numerators sum to the whole Hubbard MPO's."""
    return tuple(dense_engine.mpo_device_blocks(dense_engine.mpo_site_tensors(
        hubbard_mpo_from_h1(group, float(u) if k == 0 else 0.0))) for k, group in enumerate(hopping_groups(h1)))


def make_split_energy(plan, layout, batch_qr) -> ClassicalEnergy:
    """The classical energy of walkers converted by this plan through split_gathers: one sweep per hopping group, one
    after the other (an optimization barrier between them), one walker at a time (lax.map), summed. The same number as
    the whole MPO's (make_classical_energy) at a sixth of its memory, for the reference at large walker bonds.
    measure(*converted, trial, groups) -> (energies, discarded): the walker's discarded weight 1 - |W~|^2 (both
    channels; the converter's input is orthonormal, so it is 0 without truncation)."""
    from trot.gmps.dense_conversion import mps_norm2

    classical = make_classical_energy(plan, layout, batch_qr)

    def one(alpha, beta, signs, labels, trial, groups):
        total, overlap = 0.0, None
        for gathers in groups:
            overlap, numerator = dense_engine.mpo_contract(alpha, beta, signs, trial, gathers, layout, labels)
            total, alpha, beta, signs, trial = jax.lax.optimization_barrier((total + numerator, alpha, beta, signs,
                                                                               trial))
        return total / overlap, 1.0 - mps_norm2(alpha) * mps_norm2(beta)

    def measure(alpha, beta, signs, labels, trial, groups):
        return jax.lax.map(lambda w: one(*w, trial, groups), (alpha, beta, signs, labels))

    return ClassicalEnergy(classical.convert, measure)
