"""CPMC propagation for MPS trials (trot.trial.mps) with locally cached HS updates.

One step: a one-body half step, a diagonal HS sweep over the sites, a second one-body half step, and population
control, exactly as trot's CPMC. The sweep converts each walker once and caches its right environments, so both
field proposals at every site cost one environment contraction (trot.gmps.engine.field_sweep, batched over walkers).

Semantics: the overlap after each site is the recomputed overlap of the chosen proposal (fresh-overlap semantics,
as in trot.prop.cpmc_slow), and ratios at or below weight_floor are zeroed as in trot.prop.cpmc. trot.prop.cpmc
instead accumulates overlaps *= floored ratio, so when *both* proposals at a site are floored it stores a zero
overlap and kills the walker, while this step (and cpmc_slow) keeps it with weight times 1e-13. The trajectories
are identical whenever that event does not occur.

Complex h1 or trial (Peierls phases): the walkers and overlaps are complex, the HS fields stay real (spin
decomposition; params.hs_channel "charge" takes the spin-symmetric decomposition's complex fields instead, which
needs such a complex run), and every overlap ratio r is constrained by the phaseless rule max(0, Re r)
(trot.gmps.engine.constrain_ratio), which is the sign rule above for real ratios; the block averages Re E_L and the
real parts of the observables. A per-spin h1 (2, L, L) and a per-site U (L,) are supported (trot.ham.hubbard).

make_prop_ops(ham_data, sys, plan) is the factory, as trot.prop.cpmc.make_prop_ops: prop_ctx is trot's
HubbardCpmcCtx (exp(-dt K/2) and the HS factors) and the trial blocks come from meas_ctx (trot.meas.mps), which
also names the plan's engine. block is the MPS measurement block for trot.driver.run_qmc: trot.prop.blocks.block
with 2 n + 1 walker conversions per block of n steps (blocks.block, which also works, needs 2 n + 4), plus one per
requested observable (observable_names, e.g. "szsz": the mixed <S^z_i S^z_j>, trot.meas.mps).

The reweighted estimator (TROT_MEASURE_REWEIGHT, on by default since 2026-11-30): the walk samples with its own
overlaps (the walker plan's bond, e.g. 16 per channel) as importance function, but the mixed estimator of the trial
needs the trial's overlaps: E = sum w r E_L / sum w r, r = <T|W>_m / <T|W>_w, with <T|W>_m the overlap at the
measurement plan's bond, the local energy's own denominator (no extra conversion). The block keeps the plain
sum w E_L / sum w as its energy (the energy estimate, the outlier rule and the comb are unchanged, so the walk is the
same) and adds reweighted_scalars to its scalars; run_qmc reports both. On the doped 8x8 the bond-16 overlaps are
2-5x off and walker dependent; the offline correction (error_budget_8x8.py reweight, 40 walkers, r from bond 32) was
-0.02(3) for the magnetic SZ trial and +0.45(10) for the U_eff = 3 singlet trial (notes/error_budget_8x8.md).
TROT_MEASURE_REWEIGHT=0 measures as before (no overlaps out of the measurement).
"""

from __future__ import annotations

import os
from functools import partial
from typing import Callable

import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
from jax import lax

from trot import walkers as wk
from trot.gmps import engine
from trot.meas.mps import BATCHED_OBSERVABLES, MpsMeasCtx, check_meas_ctx, fused_measurement
from trot.prop.blocks import BlockObs
from trot.prop.hubbard_cpmc_ops import _build_prop_ctx
from trot.prop.types import PropOps, PropState
from trot.sharding import shard_prop_state
from trot.trial.mps import MpsWalkerPlan, needs_complex_walkers, rhf_orbitals
from trot.walkers import init_walkers

MEASURE_REWEIGHT = os.environ.get("TROT_MEASURE_REWEIGHT", "1") == "1"
REWEIGHT_KEYS = ("energy_rw", "weight_rw", "energy_rw_shift", "energy_rw_numerator", "energy_rw_shift_numerator",
                 "rw_mean", "rw_ess", "rw_flips", "rw_invalid")


def reweighted_scalars(local_energies, replaced, weights, e_ref, e_block, measured_overlaps, overlaps):
    """The block's reweighted mixed estimator: the walkers' weights times r = <T|W>_m / <T|W>_w, the measurement's
    overlap over the walk's own (both of the same walkers).

    local_energies: (n,) as measured (complex in a complex run); replaced: (n,) bool, the walkers whose energy the
    outlier rule (or a NaN) replaced by e_ref; weights: (n,) the plain estimator's weights (zero for a NaN energy);
    e_block: the plain block energy. A non-finite ratio or complex energy contribution gets zero weight in both sums.
    The raw numerators survive cancellation of the signed denominator within a block. Returns REWEIGHT_KEYS:
    energy_rw = Re sum w r E_L / Re sum w r (e_ref if that sum is zero; a real run's r and E_L are real),
    weight_rw = Re sum w r, energy_rw_shift = energy_rw - e_block, rw_mean = Re sum w r / sum w, rw_ess =
    (sum |w r|)^2 / sum |w r|^2 (the walkers that carry the reweighted estimate), rw_flips = the walkers with a weight
    and Re r <= 0. rw_invalid counts walkers with nonzero plain weight excluded from the reweighted sums."""
    real = jnp.result_type(float)
    valid_overlap = (overlaps != 0) & jnp.isfinite(overlaps)
    r = measured_overlaps / jnp.where(valid_overlap, overlaps, 1)
    energies = jnp.where(replaced, jnp.asarray(e_ref, local_energies.dtype), local_energies)
    wr = weights * r
    contribution = jnp.real(wr * energies)
    live = ((weights != 0) & valid_overlap & jnp.isfinite(wr) & jnp.isfinite(energies)
            & jnp.isfinite(contribution))
    wr = jnp.where(live, wr, 0)
    numerator = jnp.sum(jnp.where(live, contribution, 0))
    w_sum = jnp.sum(jnp.where(jnp.isfinite(weights), weights, 0))
    weight_rw = jnp.real(jnp.sum(wr))
    safe = jnp.where(weight_rw == 0, 1.0, weight_rw)
    energy_rw = jnp.where(weight_rw == 0, e_ref, numerator / safe).astype(real)
    abs_wr = jnp.abs(wr)
    max_abs_wr = jnp.max(abs_wr)
    abs_wr = abs_wr / jnp.where(max_abs_wr == 0, 1.0, max_abs_wr)
    norm2 = jnp.sum(abs_wr ** 2)
    return {
        "energy_rw": energy_rw,
        "weight_rw": weight_rw.astype(real),
        "energy_rw_shift": (energy_rw - e_block).astype(real),
        "energy_rw_numerator": numerator.astype(real),
        "energy_rw_shift_numerator": (numerator - weight_rw * e_block).astype(real),
        "rw_mean": (weight_rw / jnp.where(w_sum == 0, 1.0, w_sum)).astype(real),
        "rw_ess": (jnp.sum(abs_wr) ** 2 / jnp.where(norm2 == 0, 1.0, norm2)).astype(real),
        "rw_flips": jnp.sum(live & (jnp.real(r) <= 0)).astype(real),
        "rw_invalid": jnp.sum((weights != 0) & ~live).astype(real),
    }


def _start_values(meas_ctx: MpsMeasCtx):
    """Jitted overlaps (the context's walker plan) and local energies (its measurement plan) of a batch of given
    walkers, cached on the plan: fn(ca, cb, meas_ctx, n_chunks). The energies go in the block's measurement chunks
    (engine.measure_chunks): at production bonds 400 walkers in one chunk would not fit the card."""
    measure = meas_ctx.measurement
    key = ("start_values", meas_ctx.key[1:4], measure.plan, measure.key[1:4], measure.pair_support)
    fn = meas_ctx.plan.caches.get(key)
    if fn is None:
        kernels, measure_kernels = meas_ctx.kernels, measure.kernels

        @partial(jax.jit, static_argnames=("n_chunks",))
        def fn(ca, cb, ctx, n_chunks):
            data, measure_data = ctx.data(), ctx.measurement.data()
            overlaps = engine.chunked(lambda a, b: kernels.overlaps(a, b, data), n_chunks, ca, cb)
            energies = engine.chunked(lambda a, b: measure_kernels.energies(a, b, measure_data),
                                      engine.measure_chunks(ca.shape[0], n_chunks), ca, cb)
            return overlaps, energies

        meas_ctx.plan.caches[key] = fn
    return fn


def init_prop_state(*, sys, ham_data, trial_ops, trial_data, meas_ops, params, meas_ctx=None, initial_walkers=None,
                    initial_e_estimate=None, rdm1=None, mesh=None) -> PropState:
    """trot.prop.cpmc.init_prop_state for MPS trials.

    Walkers start from the natural orbitals of trial_ops.get_rdm1(trial_data), or of the free-fermion determinant
    of ham_data.h1 when params.walker_start == "rhf" (unless rdm1 or initial_walkers are given). init_walkers
    repeats one determinant, so it is converted once (the engine's jitted probe) and its overlap and local energy
    are broadcast: a batched program over the walkers costs as much compile time as the block itself (~10 min at
    L=100). Given initial_walkers are converted as a batch. The scalar leaves have strong dtypes, so the jitted
    block compiles once.
    """
    start = getattr(params, "walker_start", "natural")
    if start not in ("natural", "rhf"):
        raise ValueError(f"walker_start must be 'natural' or 'rhf', got {start!r}")
    if meas_ctx is None:
        meas_ctx = meas_ops.build_meas_ctx(ham_data, trial_data)
    given = initial_walkers is not None
    if not given:
        if rdm1 is None and start == "rhf":
            Ra, Rb = rhf_orbitals(ham_data, sys.nelec)
            rdm1 = jnp.asarray(np.stack([Ra @ Ra.conj().T, Rb @ Rb.conj().T]))
        if rdm1 is None:
            rdm1 = trial_ops.get_rdm1(trial_data)
        initial_walkers = init_walkers(sys=sys, rdm1=rdm1, n_walkers=params.n_walkers)
    # real walkers for a real h1 and trial; complex ones (and complex overlaps) for a complex h1 or trial, whose
    # weights the phaseless rule constrains (engine.constrain_ratio)
    complex_run = needs_complex_walkers(ham_data, trial_data)
    if complex_run:
        ca, cb = (jnp.asarray(w, dtype=jnp.result_type(complex)) for w in initial_walkers)
    else:
        ca, cb = (jnp.real(w) for w in initial_walkers)
    n = ca.shape[0]
    if given:
        overlaps, energies = _start_values(meas_ctx)(ca, cb, meas_ctx, engine.divisor_at_least(n, params.n_chunks))
    else:
        values = meas_ctx.kernels.jit_probe(ca[0], cb[0], meas_ctx.data())
        overlaps = jnp.full((n,), values["overlap"], dtype=jnp.result_type(complex if complex_run else float))
        measure = meas_ctx.measurement  # the local energy with the measurement plan's conversion, if any
        if measure is not meas_ctx:
            values = measure.kernels.jit_probe(ca[0], cb[0], measure.data())
        energies = values["energy"]
    e_est = jnp.mean(jnp.real(energies)) if initial_e_estimate is None else jnp.asarray(initial_e_estimate)
    e_est = e_est.astype(jnp.result_type(float))
    state = PropState((ca, cb), jnp.ones((n,)), overlaps, jax.random.PRNGKey(int(params.seed)), e_est, e_est,
                      jnp.zeros((), jnp.int64))
    return shard_prop_state(state, mesh)


def make_prop_ops(ham_data, sys, plan: MpsWalkerPlan) -> PropOps:
    """PropOps for MPS-CPMC with trial_data = MpsTrial and meas_ctx = MpsMeasCtx (make_mps_meas_ops_hubbard on the
    same plan). step is two half steps of the plan's engine over the whole walker batch (params.n_chunks chunks)."""
    if sys.walker_kind.lower() != "unrestricted":
        raise ValueError("MPS-CPMC needs walker_kind='unrestricted'")

    def build_prop_ctx(ham, _rdm1, params):
        return _build_prop_ctx(ham, params.dt, getattr(params, "hs_channel", "spin"))

    def step(state, *, params, ham_data, trial_data, trial_ops, meas_ops, meas_ctx, prop_ctx):
        check_meas_ctx(meas_ctx, plan, trial_data)
        n_chunks = engine.divisor_at_least(wk.n_walkers(state.walkers), params.n_chunks)
        half = engine.make_half_step(meas_ctx.kernels, params, n_chunks)
        data = meas_ctx.data(prop_ctx)
        return half(half(state, 0, data), 1, data)

    return PropOps(init_prop_state=init_prop_state, build_prop_ctx=build_prop_ctx, step=step)


# ---------------------------------------------------------------------------------------------
# The MPS measurement block
# ---------------------------------------------------------------------------------------------


def make_block(record: Callable | None = None, record_samples: Callable | None = None,
               record_observables: Callable | None = None):
    """trot.prop.blocks.block for MPS trials, with 2 n + 1 walker conversions per block of n steps.

    observable_names (of mps_block) selects trot.meas.mps.BATCHED_OBSERVABLES, averaged over the walkers with the
    energy's weights after the energy and before the comb, as blocks.block does; one more conversion each.

    The n steps are a scan over 2 n half steps with one conversion call site (engine.make_half_step). The walkers are
    then orthonormalised (the engine's batch_qr) and their overlaps rescaled by det R instead of reconverted; the
    energy is one more conversion; after the comb the overlaps are gathered. Outlier clipping, the e_estimate EMA,
    the comb and the RNG use are those of blocks.block, so both blocks agree to rounding (the conversion QRs its
    input, so the rescaled and gathered overlaps equal reconverted ones).

    record: optional host callable(up, dn, pre_comb_weights, comb_index, energy, weight, e_estimate, node_encounters)
      called after every block with the new walkers and the comb's input (trot.gmps.driver.WalkerSnapshots).
    record_samples: optional host callable(local_energy, e_ref, weights, comb_index, *observables) called after every
      block, before `record`, with the walkers' own measurements at the block's end (before the comb, so indexed like
      pre_comb_weights): local_energy (n,) as measured, before the outlier rule replaces any by e_ref (so a NaN or a
      spurious value is visible; the block average uses the replaced ones), e_ref the estimate that rule compares with,
      weights (n,) as the averages use them (zero for a walker with a NaN energy), comb_index as in `record`, and one
      (n, ...) array per observable_names entry, as measured (a zero-weight walker's may be NaN). Must return an int32.
    record_observables: optional host callable(energy, weight, *observables) called after every block, after
      record_samples and before `record`, with the block's energy, its total weight and one array per
      observable_names entry, the walkers' weighted mean: the values run_qmc collects as block_energies, block_weights
      and block_observables, handed over as each block ends so that a long run can save them before it finishes
      (ex_6x6_doped_diag.py's szsz_blocks.npz). Must return an int32.
    """
    record_spec = jax.ShapeDtypeStruct((), jnp.int32)

    def check(meas_ctx, observable_names):
        unknown = [name for name in observable_names if name not in BATCHED_OBSERVABLES]
        if unknown:
            raise ValueError(
                f"the MPS block measures the energy and the observables {sorted(BATCHED_OBSERVABLES)}, not {unknown}"
            )
        if not isinstance(meas_ctx, MpsMeasCtx):
            raise ValueError("the MPS block needs meas_ctx = meas_ops.build_meas_ctx(ham_data, trial_data)")

    def scan_steps(state, params, kernels, data):  # the block's 2 n half steps
        n_chunks = engine.divisor_at_least(wk.n_walkers(state.walkers), params.n_chunks)
        half_step = engine.make_half_step(kernels, params, n_chunks)
        state, _ = lax.scan(lambda s, i: (half_step(s, i, data), None), state, jnp.arange(2 * params.n_prop_steps))
        return state

    def mps_block(state: PropState, *, sys, params, ham_data, trial_data, trial_ops, meas_ops, meas_ctx, prop_ops,
                  prop_ctx, sr_fn=wk.stochastic_reconfiguration, observable_names=()):
        check(meas_ctx, observable_names)
        kernels, data = meas_ctx.kernels, meas_ctx.data(prop_ctx)
        state = scan_steps(state, params, kernels, data)
        return finish(state, sys=sys, params=params, kernels=kernels, data=data, meas_ctx=meas_ctx, sr_fn=sr_fn,
                      observable_names=observable_names)

    def propagate(state: PropState, *, sys, params, ham_data, trial_data, trial_ops, meas_ops, meas_ctx, prop_ops,
                  prop_ctx, sr_fn=wk.stochastic_reconfiguration, observable_names=()):
        """The block's propagation alone (its 2 n half steps): mps_block = measure(propagate(state)), each part a program
        of its own with TROT_SPLIT_BLOCK=1 (trot.driver.make_run_blocks)."""
        check(meas_ctx, observable_names)
        return scan_steps(state, params, meas_ctx.kernels, meas_ctx.data(prop_ctx))

    def measure(state: PropState, *, sys, params, ham_data, trial_data, trial_ops, meas_ops, meas_ctx, prop_ops,
                prop_ctx, sr_fn=wk.stochastic_reconfiguration, observable_names=()):
        """The block after its propagation: the energy and observables, the comb and the callbacks (propagate's
        partner): (state, BlockObs) as mps_block returns them."""
        check(meas_ctx, observable_names)
        return finish(state, sys=sys, params=params, kernels=meas_ctx.kernels, data=meas_ctx.data(prop_ctx),
                      meas_ctx=meas_ctx, sr_fn=sr_fn, observable_names=observable_names)

    def finish(state, *, sys, params, kernels, data, meas_ctx, sr_fn, observable_names):
        n = wk.n_walkers(state.walkers)
        n_chunks = engine.divisor_at_least(n, params.n_chunks)
        qu, du = kernels.batch_qr(state.walkers[0])
        qd, dd = kernels.batch_qr(state.walkers[1])
        overlaps = state.overlaps / (du * dd)

        # the energy and observables in chunks of <= MEASURE_CHUNK walkers, converted with the measurement plan if any
        # (QmcParamsMps.measure_channel_chi); the overlaps, the comb and the propagation keep the walker plan
        measure = meas_ctx.measurement
        m_kernels, m_data = (kernels, data) if measure is meas_ctx else (measure.kernels, measure.data())
        n_measure = engine.measure_chunks(n, n_chunks)
        reweight = MEASURE_REWEIGHT  # also the measurement's overlaps, for the reweighted estimator
        # one conversion per walker for all, if available
        fused = fused_measurement(measure, observable_names, m_data, overlaps=reweight)
        fused_samples, m_overlaps = (), None
        if fused is None and reweight:
            e_samples, m_overlaps = engine.chunked(lambda a, b: m_kernels.energies_overlaps(a, b, m_data), n_measure,
                                                   qu, qd)
        elif fused is None:
            e_samples = engine.chunked(lambda a, b: m_kernels.energies(a, b, m_data), n_measure, qu, qd)
        elif reweight:
            e_samples, m_overlaps, *fused_samples = fused.chunked(qu, qd, m_data, n_measure)
        else:
            e_samples, *fused_samples = fused.chunked(qu, qd, m_data, n_measure)
        e_full = e_samples
        e_samples = jnp.real(e_samples)  # a complex run's local energies: the phaseless estimator averages Re E_L
        e_measured = e_samples
        thresh = jnp.sqrt(2.0 / jnp.asarray(params.dt))
        e_ref = state.e_estimate
        is_nan = ~jnp.isfinite(e_samples)
        replaced = is_nan | (jnp.abs(e_samples - e_ref) > thresh)
        e_samples = jnp.where(replaced, e_ref, e_samples)
        weights = jnp.where(is_nan, 0.0, state.weights)
        w_sum = jnp.sum(weights)
        w_sum_safe = jnp.where(w_sum == 0, 1.0, w_sum)
        e_block = jnp.sum(weights * e_samples) / w_sum_safe
        e_block = jnp.where(w_sum == 0, e_ref, e_block)
        alpha = jnp.asarray(params.shift_ema, dtype=jnp.result_type(e_block))
        e_estimate = (1.0 - alpha) * state.e_estimate + alpha * e_block
        scalars = {"energy": e_block, "weight": w_sum}
        if m_overlaps is not None:  # the walk is unchanged: e_block still drives the estimate, the rule and the comb
            scalars.update(reweighted_scalars(e_full, replaced, weights, e_ref, e_block, m_overlaps, overlaps))

        observables, measured = {}, []
        for k, name in enumerate(observable_names):  # the weighted mean over the pre-comb walkers, as blocks.block
            samples = fused_samples[k] if fused_samples else engine.chunked(
                lambda a, b: BATCHED_OBSERVABLES[name](measure)(a, b, m_data), n_measure, qu, qd)
            measured.append(samples)
            w_shape = (n,) + (1,) * (samples.ndim - 1)
            samples = jnp.where(weights.reshape(w_shape) == 0.0, 0.0, samples)  # a dead walker's NaN must not leak (0 * NaN)
            mean = jnp.sum(weights.reshape(w_shape) * samples, axis=0) / w_sum_safe
            observables[name] = jnp.where(w_sum == 0, jnp.zeros_like(mean), mean)

        key, subkey = jax.random.split(state.rng_key)
        zeta = jax.random.uniform(subkey)
        if sr_fn is wk.stochastic_reconfiguration:
            idx = wk._sr_indices(weights, zeta, n)
            average = jnp.cumsum(jnp.abs(weights))[-1] / n
            walkers, new_overlaps = (qu[idx], qd[idx]), overlaps[idx]
            new_weights = jnp.full((n,), average, weights.dtype)
        else:  # a sharded comb (trot.driver with a mesh): no indices, so reconvert for the overlaps
            idx = jnp.full((n,), -1, jnp.int32)
            walkers, new_weights = sr_fn((qu, qd), weights, zeta, sys.walker_kind)
            new_overlaps = engine.chunked(lambda a, b: kernels.overlaps(a, b, data), n_chunks, *walkers)
        state = PropState(walkers, new_weights, new_overlaps, key, state.pop_control_ene_shift, e_estimate,
                          state.node_encounters)
        if record_samples is not None:
            jax.experimental.io_callback(record_samples, record_spec, e_measured, e_ref, weights,
                                         idx.astype(jnp.int32), *measured, ordered=True)
        if record_observables is not None:
            jax.experimental.io_callback(record_observables, record_spec, e_block, w_sum,
                                         *(observables[name] for name in observable_names), ordered=True)
        if record is not None:
            jax.experimental.io_callback(record, record_spec, walkers[0], walkers[1], weights, idx.astype(jnp.int32),
                                         e_block, w_sum, e_estimate, state.node_encounters, ordered=True)
        return state, BlockObs(scalars=scalars, observables=observables)

    mps_block.propagate, mps_block.measure = propagate, measure  # trot.driver.make_run_blocks's two programs
    return mps_block


block = make_block()
