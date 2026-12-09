from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh

from .. import walkers as wk
from ..core.ops import MeasOps, TrialOps, k_energy, require_cpmc_trial_ops
from ..core.system import System
from ..ham.hubbard import HamHubbard
from ..sharding import shard_prop_state
from ..walkers import init_walkers
from .hubbard_cpmc_ops import (
    HubbardCpmcCtx,
    HubbardCpmcOps,
    _build_prop_ctx,
    make_hubbard_cpmc_ops,
    sample_hs_field,
)
from .types import PropOps, PropState, QmcParamsBase


def is_complex_run(ham_data, trial_data) -> bool:
    """True when h1 or a trial array is complex: the walkers and overlaps are then complex and the overlap ratios are
    constrained by the phaseless rule (_importance)."""
    leaves = [ham_data.h1] + jax.tree_util.tree_leaves(trial_data)
    return any(jnp.iscomplexobj(leaf) for leaf in leaves)


def _importance(ratio, floor):
    """The constrained weight factor of an overlap ratio: the ratio itself, zeroed at or below the floor (trot's
    sign constraint) when real; max(0, Re ratio) floored the same way (the phaseless / constrained-phase rule,
    trot.gmps.engine.constrain_ratio) when complex. A ratio that is not finite (0/0 or x/0: a walker whose old
    overlap is 0, or a NaN overlap) gives 0: the walker dies (and counts as a node encounter) instead of carrying a
    NaN weight, which the population-control mean would spread to every walker (trot.prop.afqmc's imp_ph rule)."""
    finite = jnp.isfinite(ratio)
    ratio = jnp.real(ratio)
    return jnp.where(finite & (ratio > floor), ratio, 0.0)


def init_prop_state(
    *,
    sys: System,
    ham_data: HamHubbard,
    trial_ops: TrialOps,
    trial_data: Any,
    meas_ops: MeasOps,
    params: QmcParamsBase,
    meas_ctx: Any | None = None,
    initial_walkers: Any | None = None,
    initial_e_estimate: jax.Array | None = None,
    rdm1: jax.Array | None = None,
    mesh: Mesh | None = None,
) -> PropState:
    """
    Initialize CPMC propagation state.
    """
    n_walkers = params.n_walkers
    seed = params.seed
    key = jax.random.PRNGKey(int(seed))
    weights = jnp.ones((n_walkers,))

    if initial_walkers is None:
        if rdm1 is None:
            rdm1 = trial_ops.get_rdm1(trial_data)
        initial_walkers = init_walkers(sys=sys, rdm1=rdm1, n_walkers=n_walkers)

    # real walkers and overlaps for a real h1 and trial (trot's CPMC), complex ones otherwise (phaseless constraint)
    # (the charge HS decomposition's complex fields make every run complex)
    complex_run = is_complex_run(ham_data, trial_data) or getattr(params, "hs_channel", "spin") == "charge"
    to_walker =(lambda x: jnp.asarray(x, dtype=jnp.result_type(complex))) if complex_run else jnp.real
    initial_walkers = jax.tree_util.tree_map(to_walker, initial_walkers)

    overlaps = wk.vmap_chunked(
        trial_ops.overlap,
        n_chunks=params.n_chunks,
        in_axes=(0, None),
    )(initial_walkers, trial_data)
    overlaps = overlaps if complex_run else jnp.real(overlaps)

    e_est = None
    if initial_e_estimate is not None:
        e_est = jnp.asarray(initial_e_estimate)
    else:
        if meas_ctx is None:
            meas_ctx = meas_ops.build_meas_ctx(ham_data, trial_data)
        e_kernel = meas_ops.require_kernel(k_energy)
        e_samples = jnp.real(
            wk.vmap_chunked(e_kernel, n_chunks=params.n_chunks, in_axes=(0, None, None, None))(
                initial_walkers, ham_data, meas_ctx, trial_data
            )
        )
        e_est = jnp.mean(e_samples)
    pop_shift = e_est

    node_encounters = jnp.asarray(0)

    state = PropState(
        walkers=initial_walkers,
        weights=weights,
        overlaps=overlaps,
        rng_key=key,
        pop_control_ene_shift=pop_shift,
        e_estimate=e_est,
        node_encounters=node_encounters,
    )
    return shard_prop_state(state, mesh)


def cpmc_step(
    state: PropState,
    *,
    params: QmcParamsBase,
    trial_ops: TrialOps,
    trial_data: Any,
    meas_ops: MeasOps,
    cpmc_ops: HubbardCpmcOps,
    prop_ctx: HubbardCpmcCtx,
) -> PropState:
    """
    One CPMC step with discrete HS fields (params.hs_channel: spin, or the spin-symmetric charge decomposition) + fast
    updates.
    Requires:
      - trial_ops.calc_green
      - trial_ops.calc_overlap_ratio
      - trial_ops.update_green
    Walkers: unrestricted (w_up, w_dn), each (nw, n_sites, n_elec_spin).
    """
    green_ops = require_cpmc_trial_ops(trial_ops)

    key, subkey = jax.random.split(state.rng_key)
    walkers = state.walkers

    nw = wk.n_walkers(walkers)
    n_sites = cpmc_ops.n_sites()

    # uniform HS sampling
    uniform_rns = jax.random.uniform(subkey, (nw, n_sites))

    w_floor = float(getattr(params, "weight_floor", 1.0e-8))
    w_cap = float(getattr(params, "weight_cap", 100.0))
    damping = float(getattr(params, "pop_control_damping", 0.1))

    node_step = jnp.asarray(0)
    # complex walkers (complex h1 or trial, is_complex_run): complex overlaps, phaseless weights (_importance)
    complex_run = jnp.iscomplexobj(jax.tree_util.tree_leaves(walkers)[0])

    # one body half step
    walkers = wk.vmap_chunked(cpmc_ops.apply_one_body_half, params.n_chunks, in_axes=(0, None))(
        walkers, prop_ctx
    )

    overlaps_1 = wk.vmap_chunked(meas_ops.overlap, n_chunks=params.n_chunks, in_axes=(0, None))(
        walkers, trial_data
    )
    overlaps_1 = overlaps_1 if complex_run else jnp.real(overlaps_1)

    # constraint
    ratio_1 = _importance(overlaps_1 / state.overlaps, w_floor)
    node_step = node_step + jnp.sum(ratio_1 <= 0.0)

    weights = state.weights * ratio_1
    weights = jnp.where(weights > w_cap, 0.0, weights)

    # compute greens
    greens = wk.vmap_chunked(green_ops.calc_green, n_chunks=params.n_chunks, in_axes=(0, None))(
        walkers, trial_data
    )

    overlaps = overlaps_1

    hs_all = prop_ctx.hs_constant  # (2,2), or (n_sites,2,2) for a site-dependent U; (.., 2, 3) charge decomposition
    # the charge decomposition (hs_channel="charge"): a per-field scalar on the whole determinant, complex fields
    charge = hs_all.shape[-1] == 3
    if charge and not complex_run:
        raise ValueError("the charge HS decomposition (hs_channel='charge') has complex fields: it needs complex "
                         "walkers (init_prop_state makes them complex when params.hs_channel is 'charge')")

    # two body: scan over sites
    def scanned_fun(carry, x):
        walkers, overlaps, weights, greens, node = carry
        w_up, w_dn = walkers
        hs = hs_all[x] if hs_all.ndim == 3 else hs_all

        update_indices = jnp.stack(
            [jnp.array([0, x], dtype=jnp.int32), jnp.array([1, x], dtype=jnp.int32)],
            axis=0,
        )  # (2,2)

        # field 0 ratio
        u0_0 = hs[0, 0] - 1.0
        u1_0 = hs[0, 1] - 1.0
        upd0 = jnp.array([u0_0, u1_0], dtype=jnp.result_type(u0_0, u1_0))
        r0_full = wk.vmap_chunked(
            green_ops.calc_overlap_ratio,
            n_chunks=params.n_chunks,
            in_axes=(0, None, None),
        )(greens, update_indices, upd0)
        if charge:  # the field's factor on the whole determinant
            r0_full = r0_full * hs[0, 2]
        r0 = _importance(r0_full, w_floor)
        node = node + jnp.sum(r0 <= 0.0)

        # field 1 ratio
        u0_1 = hs[1, 0] - 1.0
        u1_1 = hs[1, 1] - 1.0
        upd1 = jnp.array([u0_1, u1_1], dtype=jnp.result_type(u0_1, u1_1))
        r1_full = wk.vmap_chunked(
            green_ops.calc_overlap_ratio,
            n_chunks=params.n_chunks,
            in_axes=(0, None, None),
        )(greens, update_indices, upd1)
        if charge:
            r1_full = r1_full * hs[1, 2]
        r1 = _importance(r1_full, w_floor)
        node = node + jnp.sum(r1 <= 0.0)

        field, norm = sample_hs_field(r0, r1, uniform_rns[:, x])
        choose0 = field == 0  # (nw,)

        # apply chosen HS constants to walker row x
        c_up = jnp.where(choose0, hs[0, 0], hs[1, 0])
        c_dn = jnp.where(choose0, hs[0, 1], hs[1, 1])

        w_up = w_up.at[:, x, :].mul(c_up[:, None])
        w_dn = w_dn.at[:, x, :].mul(c_dn[:, None])
        if charge:  # the scalar on the first orbital (as trot.gmps.engine.apply_fields); the Green's function is
            # unchanged by it
            scalar = jnp.where(choose0, hs[0, 2], hs[1, 2])
            if w_up.shape[-1] > 0:
                w_up = w_up.at[:, :, 0].mul(scalar[:, None])
            else:
                w_dn = w_dn.at[:, :, 0].mul(scalar[:, None])
        walkers = (w_up, w_dn)

        # Keep the overlap of the determinant we actually produced, including for a zero-weight walker.
        r_sel = jnp.where(choose0, r0_full, r1_full)
        overlaps = overlaps * (r_sel if complex_run else jnp.real(r_sel))
        weights = weights * norm

        # fast greens update
        upd_constants = jnp.stack([c_up - 1.0, c_dn - 1.0], axis=1)  # (nw,2)
        greens = wk.vmap_chunked(
            green_ops.update_green, n_chunks=params.n_chunks, in_axes=(0, None, 0)
        )(greens, update_indices, upd_constants)

        return (walkers, overlaps, weights, greens, node), None

    (walkers, overlaps, weights, greens, node_step), _ = lax.scan(
        scanned_fun,
        (walkers, overlaps, weights, greens, node_step),
        jnp.arange(n_sites, dtype=jnp.int32),
    )

    # one body half step (2)
    walkers = wk.vmap_chunked(cpmc_ops.apply_one_body_half, params.n_chunks, in_axes=(0, None))(
        walkers, prop_ctx
    )

    overlaps_2 = wk.vmap_chunked(meas_ops.overlap, params.n_chunks, in_axes=(0, None))(
        walkers, trial_data
    )
    overlaps_2 = overlaps_2 if complex_run else jnp.real(overlaps_2)

    ratio_2 = _importance(overlaps_2 / overlaps, w_floor)
    node_step = node_step + jnp.sum(ratio_2 <= 0.0)

    weights = weights * ratio_2
    weights = jnp.where(weights > w_cap, 0.0, weights)

    overlaps_new = overlaps_2

    # population control
    weights = weights * jnp.exp(prop_ctx.dt * state.pop_control_ene_shift)
    weights = jnp.where(weights > w_cap, 0.0, weights)

    avg_w = jnp.clip(jnp.mean(weights), min=1.0e-300)
    pop_shift_new = state.e_estimate - damping * (jnp.log(avg_w) / prop_ctx.dt)

    node_new = state.node_encounters + node_step

    return PropState(
        walkers=walkers,
        weights=weights,
        overlaps=overlaps_new,
        rng_key=key,
        pop_control_ene_shift=pop_shift_new,
        e_estimate=state.e_estimate,
        node_encounters=node_new,
    )


def make_prop_ops(
    ham_data: HamHubbard,
    walker_kind: str,
    trial_ops: TrialOps,
) -> PropOps:
    """
    Build PropOps for CPMC with fast updates.
    """
    cpmc_ops = make_hubbard_cpmc_ops(ham_data, walker_kind)

    def step(
        state: PropState,
        *,
        params: QmcParamsBase,
        ham_data: Any,
        trial_data: Any,
        trial_ops: TrialOps,
        meas_ops: MeasOps,
        meas_ctx: Any,
        prop_ctx: HubbardCpmcCtx,
    ) -> PropState:
        return cpmc_step(
            state,
            params=params,
            trial_data=trial_data,
            trial_ops=trial_ops,
            meas_ops=meas_ops,
            cpmc_ops=cpmc_ops,
            prop_ctx=prop_ctx,
        )

    def build_prop_ctx(
        ham_data: HamHubbard,
        trial_data: Any,
        params: QmcParamsBase,
    ) -> HubbardCpmcCtx:
        return _build_prop_ctx(ham_data, params.dt, getattr(params, "hs_channel", "spin"))

    return PropOps(
        init_prop_state=init_prop_state,
        build_prop_ctx=build_prop_ctx,
        step=step,
    )
