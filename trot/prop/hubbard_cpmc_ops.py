from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import tree_util

from ..ham.hubbard import HamHubbard


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HubbardCpmcCtx:
    """
    Propagation context for (slow) CPMC.

    exp_h1_half: exp(-dt/2 * h1), (n, n), or (2, n, n) per spin for a spin-dependent h1 (HamHubbard.h1 (2, n, n));
      complex for a complex h1.
    hs_constant encodes the discrete HS factors including the overall constant exp(-dt*U/2).

      hs_constant has shape (2, 2), or (n, 2, 2) per site for a site-dependent U (HamHubbard.u of shape (n,)):
        hs_constant[..., 0, :] -> field 0 factors (up, dn)
        hs_constant[..., 1, :] -> field 1 factors (up, dn)
      The charge decomposition (_build_hs_constant channel "charge") adds a per-field scalar: (2, 3) or (n, 2, 3),
        hs_constant[..., f, 2] the factor of the whole determinant for field f (the walker carries it on its first
        orbital, trot.gmps.engine.apply_fields).
    """

    dt: jax.Array
    exp_h1_half: jax.Array  # (n,n) or (2,n,n)
    hs_constant: jax.Array  # (2,2) or (n,2,2)

    def tree_flatten(self):
        return (self.dt, self.exp_h1_half, self.hs_constant), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        dt, exp_h1_half, hs_constant = children
        return cls(dt=dt, exp_h1_half=exp_h1_half, hs_constant=hs_constant)


class HubbardCpmcOps(NamedTuple):
    """
    CPMC propagation ops.
    """

    n_sites: Callable[[], int]
    apply_one_body_half: Callable[[Any, HubbardCpmcCtx], Any]


def _build_exp_h1_half(h1: jax.Array, dt: jax.Array) -> jax.Array:
    """exp(-dt h1 / 2), per spin block for a (2, n, n) h1."""
    if h1.ndim == 3:
        return jnp.stack([jsp.linalg.expm(-0.5 * dt * h1[s]) for s in range(2)])
    return jsp.linalg.expm(-0.5 * dt * h1)


HS_CHANNELS = ("spin", "charge")


def sample_hs_field(ratio0, ratio1, uniform):
    """Draw one of two constrained HS proposals and return its field index and the walker weight multiplier."""
    mass0 = 0.5 * ratio0
    norm = mass0 + 0.5 * ratio1
    # If both fields are forbidden the index is immaterial. The multiplier must be exactly zero.
    p0 = mass0 / jnp.where(norm == 0, 1.0, norm)
    return jnp.where(uniform < p0, 0, 1), norm


def _charge_hs_constant(u: jax.Array, dt: jax.Array) -> jax.Array:
    """The charge (spin-symmetric) decomposition, (2, 3) [field, (up, dn, scalar)] or (n, 2, 3) for a per-site u:

        exp(-dt u n_up n_dn) = exp(-dt u (n - 1) / 2) (1/2) sum_{x = +-1} exp(i gamma x (n - 1)),  cos gamma = exp(-dt u / 2)

    (n = n_up + n_dn; on n = 0, 1, 2 the sum is cos gamma, 1, cos gamma = exp(-dt u (n - 1)^2 / 2)). Field x
    multiplies both spins' rows of the site by the same exp(i gamma x) and the determinant by exp(-i gamma x): every
    walker stays an SU(2) eigenstate (a restricted walker stays restricted for a spin-independent h1), where the spin
    decomposition's exp(+-gamma (n_up - n_dn)) breaks the symmetry at every site. The first factor's product over the
    sites, exp(-dt sum_i u_i (n_i - 1) / 2), is a constant on the fixed-N walkers for a uniform u and is dropped (all
    factors then have modulus 1); for a per-site u its site-dependent part exp(-dt (u_i - mean u) n_i / 2) stays on the
    rows. The fields are complex even for a real h1: the overlaps take the phaseless rule (constrain_ratio)."""
    u = jnp.asarray(u, dtype=dt.dtype)
    gamma = jnp.arccos(jnp.exp(-0.5 * dt * u))
    shift = u - jnp.mean(u) if jnp.ndim(u) == 1 else jnp.zeros_like(u)
    fields = []
    for x in (1.0, -1.0):
        row = jnp.exp(1j * x * gamma - 0.5 * dt * shift)
        fields.append(jnp.stack([row, row, jnp.exp(-1j * x * gamma)], axis=-1))
    return jnp.stack(fields, axis=-2)  # (2, 3) or (n, 2, 3)


def _build_hs_constant(u: jax.Array, dt: jax.Array, channel: str = "spin") -> jax.Array:
    """The (2, 2) HS factors [field, spin] of the spin decomposition, or (n, 2, 2) for a per-site u (n,); channel
    "charge": the spin-symmetric decomposition's (2, 3) / (n, 2, 3) with a per-field scalar (_charge_hs_constant)."""
    if channel not in HS_CHANNELS:
        raise ValueError(f"hs_channel must be one of {HS_CHANNELS}, got {channel!r}")
    if channel == "charge":
        return _charge_hs_constant(u, dt)
    if jnp.ndim(u) == 1:
        u = jnp.asarray(u, dtype=dt.dtype)
        gamma = jnp.arccosh(jnp.exp(0.5 * dt * u))
        plus, minus = jnp.exp(gamma), jnp.exp(-gamma)
        hs = jnp.stack([jnp.stack([plus, minus], axis=-1), jnp.stack([minus, plus], axis=-1)], axis=-2)
        return jnp.exp(-0.5 * dt * u)[:, None, None] * hs  # (n, 2, 2): [site, field, spin]
    gamma = jnp.arccosh(jnp.exp(0.5 * dt * u))
    const = jnp.exp(-0.5 * dt * u)
    hs = jnp.array(
        [[jnp.exp(gamma), jnp.exp(-gamma)], [jnp.exp(-gamma), jnp.exp(gamma)]],
        dtype=dt.dtype,
    )
    return const * hs  # (2,2)


def _apply_one_body_half_unrestricted(
    walker: tuple[jax.Array, jax.Array], prop_ctx: HubbardCpmcCtx
) -> tuple[jax.Array, jax.Array]:
    """
    Apply one body half step to a batch of unrestricted Hubbard walkers.

    walkers is expected to be a tuple/list (w_up, w_dn), each with shape (nw, n, ne_sigma).
    """
    w_up, w_dn = walker
    if prop_ctx.exp_h1_half.ndim == 3:  # a spin-dependent h1
        return (prop_ctx.exp_h1_half[0] @ w_up, prop_ctx.exp_h1_half[1] @ w_dn)
    w_up = prop_ctx.exp_h1_half @ w_up
    w_dn = prop_ctx.exp_h1_half @ w_dn
    return (w_up, w_dn)


def _build_prop_ctx(ham_data: HamHubbard, dt: float, hs_channel: str = "spin") -> HubbardCpmcCtx:
    dt_a = jnp.asarray(dt)
    u_a = jnp.asarray(ham_data.u)
    exp_h1_half = _build_exp_h1_half(ham_data.h1, dt_a)  # (n,n)
    hs_constant = _build_hs_constant(u_a, dt_a, hs_channel)  # (2,2), (2,3) for the charge channel
    return HubbardCpmcCtx(dt=dt_a, exp_h1_half=exp_h1_half, hs_constant=hs_constant)


def make_hubbard_cpmc_ops(ham_data: HamHubbard, walker_kind: str) -> HubbardCpmcOps:
    assert (
        walker_kind.lower() == "unrestricted"
    ), "only unrestricted walkers supported for hubbard_cpmc_ops"
    n = int(ham_data.h1.shape[-1])  # also for a per-spin (2, n, n) h1

    def n_sites() -> int:
        return n

    return HubbardCpmcOps(
        n_sites=n_sites,
        apply_one_body_half=_apply_one_body_half_unrestricted,
    )
