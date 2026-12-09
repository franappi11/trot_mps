"""Back-propagated (BP) spin correlations for trot's determinant CPMC (trot.prop.cpmc_slow: discrete spin HS fields,
unrestricted walkers, a GHF or UHF trial on the Hubbard model with a uniform U).

Why: the mixed estimator <T|O|W>/<T|W> of an observable that does not commute with H carries the trial's own error
(to first order half of it), so with a poor trial it says little about the walkers' state (the doped 8x8 error budget,
2026-12-07: rotated UHF trials all give mixed <S^z S^z> errors of -0.016..-0.018, unrotated ones +0.02..+0.07).
Back-propagation (Zhang, Carlson and Gubernatis, PRB 55, 7464 (1997); Purwanto and Zhang, PRE 70, 056702 (2004))
replaces the trial on the left by the trial propagated backwards along each walker's own path:

    <O>_BP = sum_k w_k(m+n) <T|B_n ... B_1 O|phi_k(m)> / <T|B_n ... B_1|phi_k(m)>  /  sum_k w_k(m+n),

phi_k(m) the walker's ancestor at the window start (time m), B_t = e^{-dt K/2} D(x_t) e^{-dt K/2} the propagators its
path applied (D(x_t) the HS factors of the fields it drew, recorded per step), w_k the weights at the window end. Each
term is a mixed estimate with a walker-specific trial <T|B_n ... B_1|, a determinant whose orbitals are
B_1^T ... B_n^T T (B_t is real symmetric: back_propagate). The population control (comb) moves each walker's ancestor
and field history with it (the comb's indices are applied to both). For a long window the left state approaches the
CP ground state and the estimate depends little on the trial (SAFIRE's 8x8 runs converged by tau_BP = 2-3).

Observables (spin_corr_from_green, Wick's theorem on the mixed Green's function G[a, b] = <c+_a c_b>,
trot.trial.ghf.calc_green_u): zz = <S^z_i S^z_j>, xy = <S^x_i S^x_j + S^y_i S^y_j> = (<S^+_i S^-_j> + <S^-_i S^+_j>) / 2,
so 1/3 <S_i . S_j> = (zz + xy) / 3, which no spin rotation changes (the quantity of DMRG's singlet reference, and of
SAFIRE's SpinCorr). The same is measured with the trial itself every block (the mixed estimate).

run_cpmc_bp runs the walk block by block exactly as trot.prop.blocks.block with cpmc_slow's step (same random
stream: the same seed gives the same block energies) and adds BP windows after the equilibration: a snapshot of the
walkers at a block boundary, the fields of the next blocks, and at the end of every block j of `bp_blocks` (in blocks
since the snapshot) the BP estimate of that length; the window restarts after the longest.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .. import walkers as wk
from ..core.ops import k_energy
from ..trial.ghf import GhfTrial, calc_green_u
from .cpmc_slow import cpmc_step_with_fields
from .hubbard_cpmc_ops import make_hubbard_cpmc_ops


def spin_corr_from_green(g: jax.Array, norb: int) -> tuple[jax.Array, jax.Array]:
    """(zz, xy) = (<S^z_i S^z_j>, <S^x_i S^x_j + S^y_i S^y_j>) from a (2 norb, 2 norb) mixed Green's function
    G[a, b] = <c+_a c_b> (up block first), by Wick: <c+_a c_b c+_c c_d> = G_ab G_cd + G_ad (delta_bc - G_cb)."""
    guu, gud = g[:norb, :norb], g[:norb, norb:]
    gdu, gdd = g[norb:, :norb], g[norb:, norb:]
    nu, nd = jnp.diagonal(guu), jnp.diagonal(gdd)
    eye = jnp.eye(norb, dtype=g.dtype)
    uu = nu[:, None] * nu[None, :] - guu * guu.T + jnp.diag(nu)
    dd = nd[:, None] * nd[None, :] - gdd * gdd.T + jnp.diag(nd)
    ud = nu[:, None] * nd[None, :] - gud * gdu.T
    zz = 0.25 * (uu - ud - ud.T + dd)
    pm = jnp.diagonal(gud)[:, None] * jnp.diagonal(gdu)[None, :] + guu * (eye - gdd.T)  # <S^+_i S^-_j>
    mp = jnp.diagonal(gdu)[:, None] * jnp.diagonal(gud)[None, :] + gdd * (eye - guu.T)  # <S^-_i S^+_j>
    return zz, 0.5 * (pm + mp)


def trial_dets(trial_data) -> tuple[jax.Array, jax.Array]:
    """(ci (ndets,), mos (ndets, 2 norb, N)) of a GhfTrial (one determinant, ci 1) or a MultiGhfTrial."""
    if hasattr(trial_data, "mo_coeffs"):
        return jnp.asarray(trial_data.ci_coeffs), jnp.asarray(trial_data.mo_coeffs)
    mo = jnp.asarray(trial_data.mo_coeff)
    return jnp.ones((1,), dtype=mo.dtype), mo[None]


def _slog_overlap(wu, wd, c):
    """(sign, log |det|) of <c|W> = det([c_up^+ w_up, c_dn^+ w_dn]) (trot.trial.ghf.overlap_u, as slogdet)."""
    norb = wu.shape[0]
    return jnp.linalg.slogdet(jnp.concatenate([c[:norb].conj().T @ wu, c[norb:].conj().T @ wd], axis=1))


def walker_spin_corr(walkers: tuple[jax.Array, jax.Array], ci: jax.Array, mos: jax.Array, scale=None,
                     n_chunks: int = 1):
    """Per walker (zz, xy) of the mixed estimate with a left state sum_d ci_d |D_d>: mos (ndets, 2 norb, N) shared by
    all walkers, or (ndets, nw, 2 norb, N) one set per walker (the back-propagated trials), with scale = (sign,
    log |s|) (ndets, nw) of the factor each back-propagated determinant lost to its orthonormalizations (None: 1).
    For several determinants <L|O|W>/<L|W> = sum_d ci_d <D_d|W> <O>_d / sum_d ci_d <D_d|W>, <O>_d the mixed estimate
    with D_d alone (spin_corr_from_green); one determinant is its own mixed estimate."""
    norb = walkers[0].shape[1]
    per_walker = mos.ndim == 4
    if scale is None:
        shape = mos.shape[:2] if per_walker else mos.shape[:1]
        scale = (jnp.ones(shape, dtype=mos.dtype), jnp.zeros(shape, dtype=jnp.result_type(float)))

    def one(wu, wd, cs, s_sign, s_log):  # cs (ndets, 2 norb, N); s_* (ndets,)
        def per_det(c):
            zz, xy = spin_corr_from_green(calc_green_u((wu, wd), GhfTrial(c)), norb)
            sign, logabs = _slog_overlap(wu, wd, c)
            return zz, xy, sign, logabs

        zz, xy, sign, logabs = jax.vmap(per_det)(cs)
        logw = logabs + s_log
        w = ci * sign * s_sign * jnp.exp(logw - jnp.max(logw))
        den = jnp.sum(w)
        return jnp.tensordot(w, zz, axes=1) / den, jnp.tensordot(w, xy, axes=1) / den

    if per_walker:
        mos_w, sign_w, log_w = (jnp.swapaxes(x, 0, 1) for x in (mos, scale[0], scale[1]))
        return wk.vmap_chunked(one, n_chunks, in_axes=(0, 0, 0, 0, 0))(walkers[0], walkers[1], mos_w, sign_w, log_w)
    return wk.vmap_chunked(one, n_chunks, in_axes=(0, 0, None, None, None))(walkers[0], walkers[1], mos, scale[0],
                                                                            scale[1])


def back_propagate(mo: jax.Array, fields: jax.Array, exp_h1_half: jax.Array, hs: jax.Array):
    """The determinant mo (2 norb, N) propagated backwards along every walker's path: (V (nw, 2 norb, N), sign (nw,),
    log |s| (nw,)), V s the orbitals of <D|B_n ... B_1| = (B_1^T ... B_n^T D)^T. fields (n_blocks, n_steps, nw,
    n_sites) are the field indices of each step in the order they were applied; B_t = E D_t E per spin (E = exp(-dt
    h1 / 2), D_t[i] = hs[field_i, spin]) is symmetric, so the backward pass applies E D_t E from the last step to the
    first. V is orthonormalized after each block (QR; the forward walk does the same) and s = prod det R collects
    what that removed: one determinant's estimate does not depend on it, several need it to keep their weights."""
    norb = exp_h1_half.shape[0]
    nw = fields.shape[2]
    V0 = jnp.broadcast_to(mo, (nw,) + mo.shape).astype(jnp.result_type(mo, exp_h1_half))

    def step(V, f):  # f (nw, n_sites)
        d = hs[f]  # (nw, n_sites, 2): the factors of each walker's fields, per spin
        up = exp_h1_half @ (d[..., 0][..., None] * (exp_h1_half @ V[:, :norb]))
        dn = exp_h1_half @ (d[..., 1][..., None] * (exp_h1_half @ V[:, norb:]))
        return jnp.concatenate([up, dn], axis=1), None

    def block(carry, fb):  # fb (n_steps, nw, n_sites)
        V, sign, logabs = carry
        V, _ = lax.scan(step, V, fb[::-1])
        Q, R = jnp.linalg.qr(V)
        diag = jnp.diagonal(R, axis1=-2, axis2=-1)
        return (Q, sign * jnp.prod(jnp.sign(diag), axis=-1), logabs + jnp.sum(jnp.log(jnp.abs(diag)), axis=-1)), None

    init = (V0, jnp.ones((nw,), dtype=V0.dtype), jnp.zeros((nw,), dtype=jnp.result_type(float)))
    (V, sign, logabs), _ = lax.scan(block, init, fields[::-1])
    return V, sign, logabs


def _weighted(values: jax.Array, weights: jax.Array) -> tuple[jax.Array, jax.Array]:
    """sum_k w_k v_k / sum_k w_k over the walkers whose values are finite (others weight 0), and that weight sum."""
    finite = jnp.all(jnp.isfinite(values.reshape(values.shape[0], -1)), axis=1)
    w = jnp.where(finite, weights, 0.0)
    total = jnp.sum(w)
    num = jnp.tensordot(w, jnp.where(finite[:, None, None], values, 0.0), axes=1)
    return num / jnp.where(total == 0, 1.0, total), total


def make_bp_functions(*, sys, params, ham_data, trial_data, meas_ops, meas_ctx, prop_ctx):
    """Jitted (block, comb, bp_estimate) for run_cpmc_bp."""
    if prop_ctx.exp_h1_half.ndim != 2 or prop_ctx.hs_constant.shape != (2, 2):
        raise NotImplementedError("BP needs a spin-independent h1 and a uniform U with the spin HS decomposition")
    if getattr(meas_ops, "block_energy", None) is not None:
        raise NotImplementedError("BP replicates the energy-kernel path of trot.prop.blocks.block only")
    cpmc_ops = make_hubbard_cpmc_ops(ham_data, sys.walker_kind)
    e_kernel = meas_ops.require_kernel(k_energy)
    ci, mos = trial_dets(trial_data)
    if jnp.iscomplexobj(mos) or jnp.iscomplexobj(prop_ctx.exp_h1_half):
        raise NotImplementedError("BP is written for real trials and h1 (cpmc_slow's real walk)")

    @jax.jit
    def block(state):
        """blocks.block without its comb: the steps (recording the fields), orthonormalization, the energy with its
        outlier rule and the estimate's update, the mixed spin correlations; and the comb's key."""

        def one(st, _):
            st, fields = cpmc_step_with_fields(st, params=params, trial_data=trial_data, meas_ops=meas_ops,
                                               cpmc_ops=cpmc_ops, prop_ctx=prop_ctx)
            return st, fields.astype(jnp.int8)

        state, fields = lax.scan(one, state, xs=None, length=params.n_prop_steps)
        walkers = wk.orthonormalize(state.walkers, sys.walker_kind)
        overlaps = wk.vmap_chunked(meas_ops.overlap, n_chunks=params.n_chunks, in_axes=(0, None))(
            walkers, trial_data)
        state = state._replace(walkers=walkers, overlaps=overlaps)
        thresh = jnp.sqrt(2.0 / jnp.asarray(params.dt))
        e_ref = state.e_estimate
        e_samples = jnp.real(wk.vmap_chunked(e_kernel, n_chunks=params.n_chunks, in_axes=(0, None, None, None))(
            state.walkers, ham_data, meas_ctx, trial_data))
        is_nan = ~jnp.isfinite(e_samples)
        e_samples = jnp.where(is_nan | (jnp.abs(e_samples - e_ref) > thresh), e_ref, e_samples)
        weights = jnp.where(is_nan, 0.0, state.weights)
        w_sum = jnp.sum(weights)
        w_safe = jnp.where(w_sum == 0, 1.0, w_sum)
        e_block = jnp.where(w_sum == 0, e_ref, jnp.sum(weights * e_samples) / w_safe)
        key_next, key_sr = jax.random.split(state.rng_key)
        alpha = jnp.asarray(params.shift_ema, dtype=jnp.result_type(e_block))
        state = state._replace(weights=weights, e_estimate=(1.0 - alpha) * state.e_estimate + alpha * e_block)
        zz, xy = walker_spin_corr(state.walkers, ci, mos, n_chunks=params.n_chunks)
        zz_mixed, _ = _weighted(jnp.real(zz), weights)
        xy_mixed, _ = _weighted(jnp.real(xy), weights)
        return state, fields, e_block, w_sum, zz_mixed, xy_mixed, key_sr, key_next

    @jax.jit
    def comb(state, key_sr, key_next):
        """trot.walkers.stochastic_reconfiguration with its indices returned (the same zeta, teeth and weights; the
        average as its cumsum's last entry, not a sum, which may round differently)."""
        nw = state.weights.shape[0]
        zeta = jax.random.uniform(key_sr)
        idx = wk._sr_indices(state.weights, zeta, nw)
        avg = jnp.cumsum(jnp.abs(state.weights))[-1] / nw
        walkers = wk.take_walkers(state.walkers, idx)
        overlaps = wk.vmap_chunked(meas_ops.overlap, n_chunks=params.n_chunks, in_axes=(0, None))(
            walkers, trial_data)
        return state._replace(walkers=walkers, weights=jnp.full((nw,), avg, dtype=state.weights.dtype),
                              overlaps=overlaps, rng_key=key_next), idx

    @jax.jit
    def bp_estimate(snapshot, fields, weights):
        """The BP (zz, xy) of one length: fields (n_blocks, n_steps, nw, n_sites) since the snapshot, weights now."""
        V, sign, logabs = jax.vmap(back_propagate, in_axes=(0, None, None, None))(
            mos, fields, prop_ctx.exp_h1_half, prop_ctx.hs_constant)  # (ndets, nw, 2 norb, N), (ndets, nw)
        zz, xy = walker_spin_corr(snapshot, ci, V, (sign, logabs), n_chunks=params.n_chunks)
        zz_bp, total = _weighted(jnp.real(zz), weights)
        xy_bp, _ = _weighted(jnp.real(xy), weights)
        return zz_bp, xy_bp, total

    return block, comb, bp_estimate


def run_cpmc_bp(*, sys, params, ham_data, trial_data, meas_ops, meas_ctx, prop_ctx, state, bp_blocks,
                log: Callable[[str], Any] = print, keep_windows: bool = False) -> dict:
    """The walk of trot.driver.run_qmc with cpmc_slow and blocks.block (n_eql_blocks + n_blocks blocks of n_prop_steps
    steps), with BP windows over the sampling blocks; bp_blocks: the BP lengths in blocks (window = the longest).
    Returns numpy arrays: block_energies, block_weights (every block), zz_mixed, xy_mixed (n_blocks_total, L, L),
    bp = {j: dict(zz, xy, weight, end_block)} per length j (one entry per window), and with keep_windows the windows'
    snapshots, fields, end walkers and end weights (tests: the snapshot propagated along the fields must give the end
    walkers, which checks that the comb moved ancestors and histories with their walkers)."""
    bp_blocks = tuple(sorted({int(j) for j in bp_blocks}))
    if not bp_blocks or bp_blocks[0] < 1:
        raise ValueError("bp_blocks: positive numbers of blocks")
    longest = bp_blocks[-1]
    block, comb, bp_estimate = make_bp_functions(sys=sys, params=params, ham_data=ham_data, trial_data=trial_data,
                                                 meas_ops=meas_ops, meas_ctx=meas_ctx, prop_ctx=prop_ctx)
    n_total = params.n_eql_blocks + params.n_blocks
    energies, weights, zz_mixed, xy_mixed = [], [], [], []
    bp = {j: dict(zz=[], xy=[], weight=[], end_block=[]) for j in bp_blocks}
    windows, current = [], None
    snapshot, history = (state.walkers, []) if params.n_eql_blocks == 0 else (None, [])
    for b in range(n_total):
        state, fields, e_block, w_sum, zz_m, xy_m, key_sr, key_next = block(state)
        energies.append(float(e_block))
        weights.append(float(w_sum))
        zz_mixed.append(np.asarray(zz_m))
        xy_mixed.append(np.asarray(xy_m))
        if snapshot is not None:
            history.append(fields)
            j = len(history)
            if j in bp:
                zz_bp, xy_bp, total = bp_estimate(snapshot, jnp.stack(history), state.weights)
                bp[j]["zz"].append(np.asarray(zz_bp))
                bp[j]["xy"].append(np.asarray(xy_bp))
                bp[j]["weight"].append(float(total))
                bp[j]["end_block"].append(b)
                if keep_windows:  # the ancestors as the comb has reordered them so far, with this length's data
                    current = current or dict(ends={})
                    current["ends"][j] = dict(snapshot=jax.tree_util.tree_map(np.asarray, snapshot),
                                              fields=np.asarray(jnp.stack(history)),
                                              walkers=jax.tree_util.tree_map(np.asarray, state.walkers),
                                              weights=np.asarray(state.weights), zz=bp[j]["zz"][-1],
                                              xy=bp[j]["xy"][-1])
        state, idx = comb(state, key_sr, key_next)
        if snapshot is not None:  # the ancestors and field histories follow the comb
            history = [f[:, idx, :] for f in history]
            snapshot = wk.take_walkers(snapshot, idx)
            if len(history) == longest:
                snapshot, history = None, []
                if keep_windows and current is not None:
                    windows.append(current)
                current = None
        if snapshot is None and params.n_eql_blocks - 1 <= b < n_total - 1:
            snapshot, history = state.walkers, []  # the next window starts after this block's comb
        if (b + 1) % max(1, n_total // 20) == 0 or b + 1 == n_total:
            phase = "eql" if b < params.n_eql_blocks else "blk"
            log(f"[{phase} {b + 1:5d}/{n_total}] E_blk {energies[-1]:.8f}  W {weights[-1]:.4e}  BP windows "
                f"{len(bp[longest]['weight'])}")
    out = dict(block_energies=np.asarray(energies), block_weights=np.asarray(weights),
               zz_mixed=np.stack(zz_mixed), xy_mixed=np.stack(xy_mixed), final_state=state,
               bp={j: {k: np.asarray(v) for k, v in d.items()} for j, d in bp.items()})
    if keep_windows:
        out["windows"] = windows
    return out
