"""Hubbard measurements for MPS trials (trot.trial.mps).

The local energy is <trial|H|walker> / <trial|walker> with H|trial> built once on the host from the automaton MPO
of any Hermitian h1 (real symmetric or complex, one for both spins or one per spin) plus on-site U (a scalar or one
per site) (hubbard_mpo_from_h1). A complex trial or h1 enters as the bra blocks conj(T) and conj(H T)
(trot.trial.mps.conj_sites); the local energies are then complex and the MPS block averages their real parts. Two
kernels:

- "blocked": H|trial> keeps exact bond labels ((N_up, N_dn) or N, as the trial's; trial_times_h), is compressed
  sector by sector (compress_mps_qn) and contracted charge-blocked against the walker channels, without ever
  forming the d=4 walker MPS.
- "dense": the d=4 walker MPS is formed (combine_channels) and contracted with the densely compressed H|trial>
  (compress_mps); for validation.
- "mpo": no H|trial> at all. The MPO is applied on the fly in the contraction of a dense walker plan
  (trot.gmps.dense_engine.mpo_contract: its nonzero terms as gathers; mpo_numerator, a dense einsum, with
  TROT_MPO_KERNEL=einsum): the memory is the trial and a few MB of MPO instead of H|trial>'s blocks
  (18.9 GB at the doped 6x6's chi_T 512, ~76 GB at 1024). It needs a dense walker plan (QmcParamsMps.walker_conversion
  "dense" or the dense measurement plan make_mps_cpmc_ops builds for it) and offers no szsz.

All give the same number up to rounding (and the walker conversion's truncation). build_meas_ctx (make_mps_meas_ops_hubbard) gathers the padded trial and
H|trial> blocks of the plan's engine (trot.gmps.engine) once; the propagation step reads the trial blocks from the
same context. A precomputed H|trial> (trot.gmps.trials: block form for 6x6 and larger lattices) can be passed in.

The observable "szsz" is the mixed estimator <trial|S^z_i S^z_j|walker> / <trial|walker> as an (L, L) matrix, for a
trial with (N_up, N_dn) bond labels or with particle-number labels (a spin-rotated trial used as it is). It reuses
the trial blocks of the overlap layout, so it needs no extra context, and follows the energy kernel ("blocked" or
"dense"). The MPS block measures it for the whole walker batch at once (BATCHED_OBSERVABLES).

The observable "spin_density" is the mixed <n_i,up>, <n_i,dn> as a (2, L) array, on sector plans (the overlap
layout's blocks, engine.site_weights_contract) and on dense plans (trot.gmps.dense_engine.site_weights_gemm, fused with
the MPO energy and szsz by fused_measurement).

The observable "entanglement" (EntanglementSpec: cuts) is the mixed reduced density matrix of the sites left of each
cut, Tr_B |W><T| / <T|W>, in the trial's bond basis (trot.gmps.engine.cut_environments): the product of the overlap's
left and right environments at the cut, block diagonal in the (N_up, N_dn) of the left block. trot.gmps.entanglement
turns the run's means into the mixed and extrapolated entanglement spectra and entropies.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util

from trot.core.ops import MeasOps, k_energy, o_pairing, o_szsz
from trot.gmps import engine
from trot.gmps.utils import combine_channels
from trot.trial.mps import (
    MpsWalkerPlan,
    _hashable_charges,
    check_trial,
    check_walker,
    compress_mps_qn,
    conj_sites,
    label_array,
    mps_overlap_fn,
    needs_complex_walkers,
)
from trot.walkers import _qr as qr_with_det

ENERGY_KERNELS = ("blocked", "dense", "mpo", "two_point")
# observables of the MPS measurement block besides szsz and pairing (trot.core.ops has no names for them)
o_spin_density = "spin_density"  # (2, L): mixed <n_i,up>, <n_i,dn> (real parts)
o_one_body = "one_body"  # (2, 2, L, L): [spin, (Re, Im)] of the mixed G_s[i, j] = <c+_is c_js> (TwoPointSpec)
o_spsm = "spsm"  # (2, L, L): (Re, Im) of the mixed <S^+_i S^-_j> (TwoPointSpec)
o_entanglement = "entanglement"  # (2, K): (Re, Im) of the mixed reduced density matrices at the cuts (EntanglementSpec)


# ---------------------------------------------------------------------------------------------
# MPOs and H|trial>
# ---------------------------------------------------------------------------------------------


def hubbard_mpo(L, hopping, interaction):
    """Open-chain Hubbard MPO in the spatial local basis, virtual dimension six."""
    eye = np.eye(4)
    create_a = np.zeros((4, 4))
    create_a[1, 0] = create_a[3, 2] = 1.0
    create_b = np.zeros((4, 4))
    create_b[2, 0] = 1.0
    create_b[3, 1] = -1.0
    annihilate_a, annihilate_b = create_a.T, create_b.T
    parity_a = np.diag([1.0, -1.0, 1.0, -1.0])
    parity_b = np.diag([1.0, 1.0, -1.0, -1.0])
    double = np.diag([0.0, 0.0, 0.0, 1.0])

    W = np.zeros((L, 6, 4, 4, 6))
    for i in range(L):
        W[i, 0, :, :, 0] = eye
        W[i, 5, :, :, 5] = eye
        W[i, 0, :, :, 5] = interaction * double
        if i < L - 1:
            W[i, 0, :, :, 1] = create_a @ parity_b
            W[i, 0, :, :, 2] = annihilate_a @ parity_b
            W[i, 0, :, :, 3] = parity_a @ create_b
            W[i, 0, :, :, 4] = parity_a @ annihilate_b
        if i:
            W[i, 1, :, :, 5] = -hopping * annihilate_a
            W[i, 2, :, :, 5] = -hopping * create_a
            W[i, 3, :, :, 5] = -hopping * annihilate_b
            W[i, 4, :, :, 5] = -hopping * create_b
    return W


def hubbard_mpo_from_h1(h1, interaction):
    """Hubbard MPO for any Hermitian one-body matrix, in the spatial local basis.

    A finite-state automaton. Channel 0 has placed nothing and the last channel holds a
    finished term. A hopping opened on site i travels in four channels, one per opening
    operator, and carries the Jordan-Wigner string Pa Pb to its partner site. Bonds are
    padded to a common width. A nearest-neighbour chain gives hubbard_mpo exactly.

    h1: real symmetric or complex Hermitian (exactly), (L, L) for both spins or (2, L, L) per spin; h1_s[i, k] is the
    amplitude of c+_is c_ks. The four channels opened at i < k close as h1_up[i, k] c+_i c_k, h1_up[k, i] c+_k c_i
    and the same for down (a real symmetric h1: the same coefficient in all of them, as before). interaction: a
    scalar U or (L,) per site. The MPO is complex when h1 is.
    """
    h1 = np.asarray(h1)
    h_up, h_dn = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    for h in (h_up, h_dn):
        if h.ndim != 2 or h.shape[0] != h.shape[1] or not np.array_equal(h, np.conj(h.T)):
            raise ValueError("h1 must be exactly Hermitian (symmetric when real), of shape (L, L) or (2, L, L)")
    n = len(h_up)
    u = np.asarray(interaction, dtype=float)
    u = np.full(n, float(u)) if u.ndim == 0 else u
    if u.shape != (n,):
        raise ValueError(f"the interaction must be a scalar or have shape ({n},), got {u.shape}")
    dtype = complex if (np.iscomplexobj(h_up) or np.iscomplexobj(h_dn)) else float
    eye = np.eye(4)
    create_a = np.zeros((4, 4))
    create_a[1, 0] = create_a[3, 2] = 1.0
    create_b = np.zeros((4, 4))
    create_b[2, 0] = 1.0
    create_b[3, 1] = -1.0
    annihilate_a, annihilate_b = create_a.T, create_b.T
    parity_a = np.diag([1.0, -1.0, 1.0, -1.0])
    parity_b = np.diag([1.0, 1.0, -1.0, -1.0])
    double = np.diag([0.0, 0.0, 0.0, 1.0])
    number_a, number_b = np.diag([0.0, 1.0, 0.0, 1.0]), np.diag([0.0, 0.0, 1.0, 1.0])
    opening = (
        create_a @ parity_b,
        annihilate_a @ parity_b,
        parity_a @ create_b,
        parity_a @ annihilate_b,
    )
    closing = (annihilate_a, create_a, annihilate_b, create_b)
    # channel op of a hopping opened at i closes at k > i with: c+_i c_k (up), c+_k c_i (up), the same for down
    coefficient = lambda op, i, k: (h_up[i, k], h_up[k, i], h_dn[i, k], h_dn[k, i])[op]

    coupled = (h_up != 0) | (h_dn != 0)
    upper = np.triu(coupled | coupled.T, 1)
    reach = [np.flatnonzero(row).max(initial=i) for i, row in enumerate(upper)]
    slots = [
        {i: 1 + 4 * rank for rank, i in enumerate(i for i in range(b) if reach[i] >= b)}
        for b in range(n + 1)
    ]
    D = 2 + 4 * max(map(len, slots))

    W = np.zeros((n, D, 4, 4, D), dtype)
    for k in range(n):
        left, right = slots[k], slots[k + 1]
        W[k, 0, :, :, 0] = W[k, -1, :, :, -1] = eye
        W[k, 0, :, :, -1] = u[k] * double + h_up[k, k] * number_a + h_dn[k, k] * number_b
        for op in range(4):
            if k in right:
                W[k, 0, :, :, right[k] + op] = opening[op]
            for i, slot in left.items():
                value = coefficient(op, i, k)
                if value:
                    W[k, slot + op, :, :, -1] = value * closing[op]
                if i in right:
                    W[k, slot + op, :, :, right[i] + op] = parity_a @ parity_b
    return W


def hubbard_u(ham_data):
    """ham_data.u as a float, or a (L,) float array for a site-dependent U."""
    u = np.asarray(ham_data.u, dtype=float)
    return float(u) if u.ndim == 0 else u


def apply_mpo(W, tensors):
    """W|tensors>, uncompressed. The finished-term channel is the last one (5 for hubbard_mpo)."""
    out = []
    for i, (operator, A) in enumerate(zip(W, tensors)):
        if i == 0:
            operator = operator[:1]
        if i == len(tensors) - 1:
            operator = operator[..., -1:]
        T = np.einsum("apqb,cqd->acpbd", operator, np.asarray(A))
        dl, cl, d, dr, cr = T.shape
        out.append(T.reshape(dl * cl, d, dr * cr))
    return out


def compress_mps(tensors, relative_tolerance=1.0e-13):
    """Compress a fixed MPS by a host QR/SVD sweep."""
    tensors = [np.array(A, copy=True) for A in tensors]
    for i in range(len(tensors) - 1):
        Dl, d, Dr = tensors[i].shape
        q, r = np.linalg.qr(tensors[i].reshape(Dl * d, Dr))
        tensors[i] = q.reshape(Dl, d, -1)
        tensors[i + 1] = np.tensordot(r, tensors[i + 1], axes=1)
    for i in range(len(tensors) - 1, 0, -1):
        Dl, d, Dr = tensors[i].shape
        u, s, vh = np.linalg.svd(tensors[i].reshape(Dl, d * Dr), full_matrices=False)
        rank = max(1, int(np.sum(s > relative_tolerance * max(s[0], 1e-300))))
        tensors[i] = vh[:rank].reshape(rank, d, Dr)
        tensors[i - 1] = np.tensordot(tensors[i - 1], u[:, :rank] * s[:rank], axes=1)
    return tensors


CHANNEL_CHARGE = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])  # c†a, ca, c†b, cb left open


def trial_times_h(W, trial_np, trial_charges):
    """H|trial>, uncompressed, with exact (N_alpha, N_beta) bond labels, or exact particle-number
    labels N for a trial labelled by N alone (labels of width 1, e.g. a spin-rotated MPS).

    Bond index (channel, trial) is labelled with the trial's label plus the charge that
    the channel's open operator has put left of the cut (the opening order of
    hubbard_mpo_from_h1). That lets <H trial|walker> use the blocked overlap machinery.
    Padding channels that a bond never uses are dropped.
    """
    n, D = len(trial_np), W.shape[1]
    trial_charges = [label_array(q) for q in trial_charges]
    width = trial_charges[0].shape[1]
    delta = np.zeros((D, 2), int)
    delta[1:-1] = np.tile(CHANNEL_CHARGE, ((D - 2) // 4, 1))
    if width == 1:
        delta = delta.sum(axis=1, keepdims=True)
    active = (
        [np.zeros(1, int)]
        + [np.flatnonzero(np.any(W[b - 1] != 0, axis=(0, 1, 2))) for b in range(1, n)]
        + [np.full(1, D - 1)]
    )
    tensors = []
    for k in range(n):
        T = np.einsum(
            "apqb,cqd->acpbd", W[k][active[k]][..., active[k + 1]], np.asarray(trial_np[k])
        )
        dl, cl, d, dr, cr = T.shape
        tensors.append(T.reshape(dl * cl, d, dr * cr))
    charges = tuple(
        (delta[active[b]][:, None, :] + trial_charges[b][None]).reshape(-1, width)
        for b in range(n + 1)
    )
    return tensors, charges


def hubbard_h1(ham_data) -> np.ndarray:
    """ham_data.h1 as a NumPy array, Hermitised exactly after a 1e-12 check: real symmetric or complex Hermitian,
    (L, L) or (2, L, L) per spin (trot.ham.hubbard.check_h1)."""
    from trot.ham.hubbard import check_h1

    return check_h1(ham_data.h1)


# ---------------------------------------------------------------------------------------------
# Measurement context and the energy kernel
# ---------------------------------------------------------------------------------------------


@tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class MpsMeasCtx:
    """Per-run measurement data for MPS-CPMC, built once by build_meas_ctx.

    trial_blocks: padded charge blocks of the trial for the plan's overlap layout (also read by the propagation).
    h_blocks: padded blocks of the labelled, compressed H|trial> ("blocked"), or the densely compressed H|trial>
      tensors ("dense").
    dense_trial: "dense" kernel only, the trial tensors.
    key: static aux (plan, trial charges, H|trial> charges or None, kernel, trial energy, H|trial> bond
      dimensions, pairing (PairingSpec, pair-space labels) or None). Kernels and the step check plan and charges at
      trace time.
    pairing: trot.meas.mps_pairing.PairingData (the dense trial and the bra terms' maps) when the context was built
      with a pairing spec, else the empty tuple (no leaves).
    measure: None, or the context of a separate measurement plan (QmcParamsMps.measure_channel_chi): this context
      then serves the propagation only (the trial's blocks for its plan; no H|trial>, kernel None) and the energy and
      observables use `measurement`, which holds the trial and H|trial> blocks (and pairing data) of that plan.
    two_point: per kind of TwoPointSpec (key[7]), the bra trial's blocks of its two-point kernel
      (trot.gmps.engine.two_point_fixed_blocks): the one_body and spsm observables; the empty tuple without a spec.
    key[8], when present, is the EntanglementSpec of the "entanglement" observable (it needs no data of its own: the
    overlap layout's trial blocks).
    key[9], when present, holds the Hamiltonian's hopping range and pairs for a sparse one-body measurement.
    The trial and H|trial> blocks are the bra's: conj(T) and conj(H T) for a complex trial or h1.
    """

    trial_blocks: tuple
    h_blocks: tuple
    dense_trial: tuple
    key: tuple
    pairing: tuple = ()
    measure: Any = None
    two_point: tuple = ()

    @property
    def measurement(self) -> "MpsMeasCtx":
        """The context the local energy and the observables are measured with: measure, or this one."""
        return self if self.measure is None else self.measure

    @property
    def plan(self) -> MpsWalkerPlan:
        return self.key[0]

    @property
    def trial_charges(self) -> tuple:
        return self.key[1]

    @property
    def h_charges(self) -> tuple | None:
        return self.key[2]

    @property
    def kernel(self) -> str:
        return self.key[3]

    @property
    def trial_energy(self) -> float:
        """<trial|H|trial> / <trial|trial> (over every sector for a trial used as it is)."""
        return self.key[4]

    @property
    def h_bond_dims(self) -> tuple:
        return self.key[5]

    @property
    def pairing_key(self):
        """(PairingSpec, pair-space labels) of the pairing observable, None if the context has none."""
        return self.key[6] if len(self.key) > 6 else None

    @property
    def two_point_spec(self):
        """The TwoPointSpec of the one_body / spsm observables, None if the context has none."""
        return self.key[7] if len(self.key) > 7 else None

    @property
    def entanglement_spec(self):
        """The EntanglementSpec of the entanglement observable, None if the context has none."""
        return self.key[8] if len(self.key) > 8 else None

    @property
    def pair_support(self):
        """The hopping range and measured pairs of this Hamiltonian, or None for a range sweep."""
        return self.key[9] if len(self.key) > 9 else None

    @property
    def kernels(self) -> engine.Kernels:
        """The plan's engine for this trial and H|trial> (trot.gmps.engine.kernels_for, cached on the plan)."""
        return engine.kernels_for(self.plan, self.trial_charges, self.h_charges, self.kernel,
                                  pair_support=self.pair_support)

    def data(self, prop_ctx=None) -> engine.DeviceData:
        """The engine's DeviceData: these blocks, and exp(-dt K/2) and the HS factors of a HubbardCpmcCtx."""
        return engine.DeviceData(self.trial_blocks, self.h_blocks, self.dense_trial,
                              None if prop_ctx is None else prop_ctx.exp_h1_half,
                              None if prop_ctx is None else prop_ctx.hs_constant)

    def tree_flatten(self):
        return (self.trial_blocks, self.h_blocks, self.dense_trial, self.pairing, self.measure, self.two_point), self.key

    @classmethod
    def tree_unflatten(cls, key, children):
        trial_blocks, h_blocks, dense_trial, pairing, measure, two_point = children
        return cls(trial_blocks=trial_blocks, h_blocks=h_blocks, dense_trial=dense_trial, key=key, pairing=pairing,
                   measure=measure, two_point=two_point)


class TwoPointSpec(NamedTuple):
    """The two-point observables of a measurement context (hashable: it goes into the context's static key).

    kinds: "one_body", the mixed one-body Green's function G_s[i, j] = <c+_is c_js> (bond currents, densities), and/or
      "spsm", the mixed <S^+_i S^-_j> (with szsz: <S_i . S_j>, the dimerization of the spin liquid side).
    max_range: only |i - j| <= max_range (0: all pairs); in the ring-by-ring order of a triangular YC cylinder of
      circumference Ly the nearest-neighbour bonds need 2 Ly - 1 (the bond (x, 0) -> (x + 1, Ly - 1);
      trot.gmps.engine.hopping_range). The rest is zero.
    """

    kinds: tuple = ("one_body", "spsm")
    max_range: int = 0


class EntanglementSpec(NamedTuple):
    """The cuts of the "entanglement" observable (hashable: it goes into the context's static key): numbers of sites
    left of each cut, 0 < c < L (a YC cylinder's ring cut after r rings is r Ly; trot.gmps.entanglement.default_cuts
    gives arXiv:2510.19907's). Per walker the observable is the mixed reduced density matrix E / <T|W> of every cut in
    the trial's bond basis, charge block by charge block, as one real (2, K) array [Re, Im] (entanglement_layout says
    which entries belong where; trot.gmps.entanglement turns the run's means into spectra and entropies)."""

    cuts: tuple = ()


def _dense_overlap(a, b):
    """<a|b> on the host (a conjugated): a float for real MPS, a complex otherwise."""
    env = np.ones((1, 1))
    for x, y in zip(a, b):
        env = np.einsum("ab,apc,bpd->cd", env, np.conj(np.asarray(x)), np.asarray(y), optimize=True)
    value = env.reshape(())
    return complex(value) if np.iscomplexobj(value) else float(value)


def build_mps_meas_ctx(ham_data, trial_data, *, plan: MpsWalkerPlan, kernel: str, htrial=None,
                       pairing=None, measure_plan: MpsWalkerPlan | None = None,
                       measure_ctx: MpsMeasCtx | None = None, two_point: TwoPointSpec | None = None,
                       entanglement: EntanglementSpec | None = None) -> MpsMeasCtx:
    """Host-side precomputation (called eagerly by trot's drivers): H|trial> and the padded blocks.

    htrial: optional precomputed (tensors, labels, trial_energy) of the compressed, labelled H|trial> ("blocked"
    only); the tensors may be in block form (trot.gmps.trials, 6x6 and larger lattices).
    pairing: optional trot.meas.mps_pairing.PairingSpec: builds the data of the pairing observable.
    measure_plan: optional walker plan of the measurements (trot.trial.mps.measurement_plan). The context then holds
    the trial's blocks for `plan` only (what the propagation reads; no H|trial>, kernel None) and, as its measure, the
    full context of measure_plan (trial and H|trial> blocks, pairing data) for the energy and the observables.
    measure_ctx: an already built context of measure_plan to nest instead of building it again, e.g. when the walker
    plan changes during a run (trot.gmps.driver.make_retrain_hook) and the measurement plan does not: its device
    blocks (H|trial> at the measurement bond, tens of GB) are shared, not copied.
    two_point: optional TwoPointSpec: builds the data of the one_body / spsm observables (a sector plan; with a
    size-bucketed overlap plan, engine.bucket_settings, the families are cut into the same size classes).
    entanglement: optional EntanglementSpec: the cuts of the entanglement observable (a sector plan; no extra data).

    Every block is the bra's: conj(T) and conj(H T) (trot.trial.mps.conj_sites; the same arrays when real), so the
    engine's contractions are <T|walker> and <T|H|walker> for complex trials and h1 too.
    """
    if kernel not in ENERGY_KERNELS:
        raise ValueError(f"energy_kernel must be one of {ENERGY_KERNELS}, got {kernel!r}")
    check_trial(trial_data, plan)
    complex_run = needs_complex_walkers(ham_data, trial_data)
    if complex_run and (kernel == "mpo" or plan.dense is not None):
        raise NotImplementedError('the MPO energy and the dense walker plans (trot.gmps.dense_engine) are real-only: '
                                  'complex trials or h1 need energy_kernel="blocked" (or "dense") on a sector plan')
    if complex_run and pairing is not None:
        raise NotImplementedError("the pairing observable is real-only (trot.meas.mps_pairing)")
    trial_np = [np.asarray(A) for A in trial_data.tensors]
    bra_np = list(conj_sites(trial_np))
    # padded on the host and copied once (a device gather per site would compile one kernel per block shape), site by
    # site: the host never holds all the padded sites (38 GB for H|trial> at chi_T 512); per size class if the
    # overlap plan is bucketed (TROT_OVERLAP_BUCKET_RATIO)
    trial_blocks = engine.plan_blocks(bra_np, engine.overlap_plan_for(plan, trial_data.charges), xp=np, device=True)
    if kernel == "mpo" and plan.dense is None and (measure_plan is None or measure_plan is plan):
        raise ValueError('energy_kernel="mpo" needs a dense walker plan (walker_conversion="dense", or the dense '
                         "measurement plan of make_mps_cpmc_ops)")
    if measure_plan is not None and measure_plan is not plan:
        if measure_ctx is not None:
            if measure_ctx.plan is not measure_plan or measure_ctx.kernel != kernel:
                raise ValueError("measure_ctx was built for another measurement plan or kernel")
            measure = measure_ctx
        else:
            measure = build_mps_meas_ctx(ham_data, trial_data, plan=measure_plan, kernel=kernel, htrial=htrial,
                                         pairing=pairing, two_point=two_point, entanglement=entanglement)
        key = (plan, trial_data.charges, None, None, measure.trial_energy, ())
        return MpsMeasCtx(trial_blocks=trial_blocks, h_blocks=(), dense_trial=(), key=key, measure=measure)
    dense_trial: tuple = ()
    if kernel == "mpo":
        from trot.gmps import dense_engine

        mpo = dense_engine.mpo_site_tensors(hubbard_mpo_from_h1(hubbard_h1(ham_data), hubbard_u(ham_data)))
        h_blocks = dense_engine.mpo_device_blocks(mpo)  # the MPO's gathers (TROT_MPO_KERNEL=einsum: its tensors)
        energy = dense_engine.mpo_trial_energy(mpo, trial_np)
        bonds = tuple(int(W.shape[0]) for W in mpo) + (int(mpo[-1].shape[-1]),)
        key = (plan, trial_data.charges, None, kernel, float(energy), bonds)
        if pairing is not None or two_point is not None or entanglement is not None:
            raise ValueError('the pairing, two-point and entanglement observables need a sector plan '
                             '(energy_kernel="blocked")')
        return MpsMeasCtx(trial_blocks=trial_blocks, h_blocks=h_blocks, dense_trial=(), key=key)
    if htrial is not None and kernel != "blocked":
        raise ValueError('a precomputed H|trial> needs energy_kernel="blocked"')
    energy_families = None  # the two_point energy's one_body family blocks (shared with a one_body observable)
    pair_support = None
    if kernel == "two_point":
        h_charges, h_blocks, energy, energy_families, pair_support = _two_point_energy_data(
            ham_data, trial_data, trial_np, bra_np, plan)
        bonds = ()
    else:
        if htrial is not None:
            h_np, h_q, energy = htrial
        else:
            W = hubbard_mpo_from_h1(hubbard_h1(ham_data), hubbard_u(ham_data))
            if kernel == "blocked":
                h_np, h_q = compress_mps_qn(*trial_times_h(W, trial_np, trial_data.charge_arrays()))
            else:
                h_np, h_q = compress_mps(apply_mpo(W, trial_np)), None
            # <T|H|T> / <T|T>, real for a Hermitian H (_dense_overlap conjugates its first argument)
            energy = np.real(_dense_overlap(h_np, trial_np)) / np.real(_dense_overlap(trial_np, trial_np))
        h_bra = list(conj_sites(h_np))  # conj(H T): block-form sites too
        if kernel == "blocked":
            h_charges = _hashable_charges(h_q)
            # size-bucketed (engine.bucket_plan): every transition is padded to its own size class, not to the largest
            h_blocks = engine.bucketed_blocks(h_bra, engine.energy_plan_for(plan, h_charges), device=True)
            bonds = tuple(len(label_array(q)) for q in h_q)
        else:
            h_charges = None
            h_blocks = tuple(jnp.asarray(A) for A in h_bra)
            dense_trial = tuple(jnp.asarray(A) for A in bra_np)
            bonds = tuple(int(A.shape[0]) for A in h_np) + (int(h_np[-1].shape[-1]),)
    key = (plan, trial_data.charges, h_charges, kernel, float(energy), bonds)
    pairing_data = ()
    if pairing is not None:
        from trot.meas.mps_pairing import build_pairing_data

        if pairing.n_sites != trial_data.norb:
            raise ValueError(f"the pairing lattice has {pairing.n_sites} sites, the trial {trial_data.norb}")
        pairing_data, plabels = build_pairing_data(trial_np, trial_data.charge_arrays(), pairing)
        key = key + ((pairing, plabels),)
    two_point_data = ()
    if two_point is not None:
        two_point = TwoPointSpec(tuple(two_point.kinds), int(two_point.max_range))
        if plan.dense is not None:
            raise ValueError("the two-point observables need a sector plan (measure_channel_chi with dense walkers)")
        if key[6:] == ():
            key = key + (None,)  # no pairing
        if kernel == "two_point" and "one_body" in two_point.kinds and 0 < two_point.max_range < h_charges:
            # the energy's range (h_charges): one set of one_body family blocks serves both, a superset of the pairs
            two_point = TwoPointSpec(two_point.kinds, h_charges)
        two_point_data = tuple(
            energy_families if kernel == "two_point" and kind == "one_body" and two_point.max_range == h_charges
            else engine.two_point_fixed_blocks(bra_np, two_point_kernel_for(plan, trial_data.charges, two_point, kind,
                                                                            pair_support=pair_support), xp=np, device=True)
            for kind in two_point.kinds)
        key = key + (two_point,)
    if entanglement is not None:
        cuts = tuple(sorted({int(c) for c in entanglement.cuts}))
        if not cuts or cuts[0] <= 0 or cuts[-1] >= trial_data.norb:
            raise ValueError(f"entanglement cuts must lie in 1 .. {trial_data.norb - 1}, got {entanglement.cuts}")
        if plan.dense is not None:
            raise ValueError("the entanglement observable needs a sector plan (measure_channel_chi with dense walkers)")
        key = key + (None,) * (8 - len(key)) + (EntanglementSpec(cuts),)  # no pairing / two-point spec: None
    if pair_support is not None:
        key = key + (None,) * (9 - len(key)) + (pair_support,)
    return MpsMeasCtx(trial_blocks=trial_blocks, h_blocks=h_blocks, dense_trial=dense_trial, key=key,
                      pairing=pairing_data, two_point=two_point_data)


def _two_point_energy_data(ham_data, trial_data, trial_np, bra_np, plan: MpsWalkerPlan):
    """The two_point energy kernel's context data: (hopping range R, DeviceData.htrial = (h_up, h_dn, u, the bra trial's
    blocks of the one_body families within R), <T|H|T>/<T|T>, those family blocks, hopping pair support). The trial
    energy comes from the MPO sandwich on the device (trot.gmps.dense_engine.mpo_trial_energy)."""
    from trot.gmps import dense_engine

    if plan.dense is not None:
        raise ValueError('energy_kernel="two_point" needs a sector plan (measure_channel_chi with dense walkers)')
    h1, u = hubbard_h1(ham_data), hubbard_u(ham_data)
    h_up, h_dn = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    reach = engine.hopping_range(h1)
    support = engine.register_two_point_pairs(plan, h1, reach)
    kernel = engine.two_point_kernel_cached(plan, trial_data.charges, "one_body", reach, pair_support=support)
    families = engine.two_point_fixed_blocks(bra_np, kernel, xp=np, device=True)
    energy = dense_engine.mpo_trial_energy(dense_engine.mpo_site_tensors(hubbard_mpo_from_h1(h1, u)), trial_np)
    u_sites = np.broadcast_to(np.asarray(u, dtype=float), (len(h_up),))
    data = (jnp.asarray(h_up), jnp.asarray(h_dn), jnp.asarray(u_sites), families)
    return reach, data, energy, families, support


def two_point_kernel_for(plan: MpsWalkerPlan, charges, spec: TwoPointSpec, kind: str, *,
                         pair_support=engine.USE_PLAN_PAIRS) -> engine.TwoPointKernel:
    """The static two-point kernel of one kind ("one_body" or "spsm") for a plan and trial labelling, cached on the
    plan. Its plain layout is the uniform overlap layout (engine.layout_for); with a size-bucketed overlap plan its
    families are bucketed alike (engine.two_point_kernel_cached) and the plain sweep runs on the overlap plan."""
    return engine.two_point_kernel_cached(plan, charges, kind, spec.max_range, pair_support=pair_support)


def check_meas_ctx(meas_ctx, plan: MpsWalkerPlan, trial_data, kernel: str | None = None) -> None:
    if not isinstance(meas_ctx, MpsMeasCtx):
        raise ValueError(
            "MPS-CPMC needs meas_ctx = meas_ops.build_meas_ctx(ham_data, trial_data) "
            f"(got {type(meas_ctx).__name__})"
        )
    if meas_ctx.plan is not plan:
        raise ValueError("meas_ctx was built for a different walker plan")
    if meas_ctx.trial_charges != trial_data.charges:
        raise ValueError("meas_ctx was built for a different trial (bond labels differ)")
    if kernel is not None and meas_ctx.measurement.kernel != kernel:
        raise ValueError(f"meas_ctx holds the {meas_ctx.measurement.kernel!r} kernel, not {kernel!r}")


def mps_energy(walker, ham_data, meas_ctx: MpsMeasCtx, trial_data, plan: MpsWalkerPlan):
    """<H trial|walker> / <trial|walker> for one SD walker (with the measurement plan's conversion, if any)."""
    check_meas_ctx(meas_ctx, plan, trial_data)
    check_walker(walker)
    measure = meas_ctx.measurement
    return measure.kernels.energy_one(walker[0], walker[1], measure.data())


def mps_energy_fn(plan: MpsWalkerPlan):
    """The jitted local-energy kernel of a plan (cached on the plan)."""
    fn = plan.caches.get("energy")
    if fn is None:
        fn = jax.jit(lambda walker, ham, ctx, trial: mps_energy(walker, ham, ctx, trial, plan))
        plan.caches["energy"] = fn
    return fn


class SzszFns(NamedTuple):
    batch: Callable  # (ca, cb, data) -> (n, L, L) <S^z_i S^z_j> of a walker batch
    one: Callable  # (ca, cb, data) -> (L, L) of one walker


def szsz_fns(meas_ctx: MpsMeasCtx) -> SzszFns:
    """The <trial|S^z_i S^z_j|walker> / <trial|walker> kernels of a context, cached on the plan.

    Like the energy: the walker is QR-orthonormalised and converted, then contracted against the trial blocks
    ("blocked", engine.szsz_contract), as the d=4 MPS against the dense trial ("dense", engine.szsz_dense), or, for a
    dense walker plan (energy_kernel "mpo"), on its dense legs against the trial's sector blocks
    (trot.gmps.dense_engine.szsz_contract; it needs no H|trial> and no MPO, only the overlap layout's trial blocks).
    """
    plan, kernels = meas_ctx.plan, meas_ctx.kernels
    if plan.dense is not None:
        from trot.gmps import dense_engine
    key = ("szsz", meas_ctx.trial_charges, meas_ctx.kernel, None if plan.dense is None else dense_engine.SZSZ_KERNEL)
    fns = plan.caches.get(key)
    if fns is None and plan.dense is not None:
        layout = kernels.overlap_plan.layout
        if dense_engine.SZSZ_KERNEL == "einsum":
            convert = dense_engine.dense_converter(plan)

            def value(qa, qb, data):
                alpha, dressed, _ = convert(qa, qb)
                return dense_engine.szsz_contract(alpha, dressed, data.trial, layout)
        elif dense_engine.SZSZ_KERNEL == "gemm":
            convert = dense_engine.dense_converter(plan, labelled=True)

            def value(qa, qb, data):
                alpha, beta, signs, _, labels = convert(qa, qb)
                return dense_engine.szsz_gemm(alpha, beta, signs, data.trial, layout, labels=labels)
        else:
            raise ValueError(f"TROT_SZSZ_KERNEL must be 'gemm' or 'einsum', not {dense_engine.SZSZ_KERNEL!r}")

        def batch(ca, cb, data):
            qa, _ = kernels.batch_qr(ca)
            qb, _ = kernels.batch_qr(cb)
            return jax.vmap(lambda a, b: value(a, b, data))(qa, qb)

        def one(ca, cb, data):
            qa, _ = qr_with_det(ca)
            qb, _ = qr_with_det(cb)
            return value(qa, qb, data)

        fns = plan.caches[key] = SzszFns(batch, one)
    if fns is None:
        qa_labels, qb_labels = kernels.converter.charges

        def value(qa, qb, data):
            alpha, beta, _ = kernels.converter.convert(qa, qb)
            if kernels.energy_kind == "dense":
                tensors, _ = combine_channels(alpha, qa_labels, beta, qb_labels)
                return engine.szsz_dense(tensors, data.dense_trial)
            blocks = engine.walker_blocks(alpha, beta, kernels.overlap_plan)
            return engine.szsz_contract(blocks, data.trial, kernels.overlap_plan)

        def batch(ca, cb, data):
            qa, _ = kernels.batch_qr(ca)
            qb, _ = kernels.batch_qr(cb)
            return jax.vmap(lambda a, b: value(a, b, data))(qa, qb)

        def one(ca, cb, data):
            qa, _ = qr_with_det(ca)
            qb, _ = qr_with_det(cb)
            return value(qa, qb, data)

        fns = plan.caches[key] = SzszFns(batch, one)
    return fns


def mps_szsz(walker, ham_data, meas_ctx: MpsMeasCtx, trial_data, plan: MpsWalkerPlan):
    """<trial|S^z_i S^z_j|walker> / <trial|walker> (L, L) for one SD walker (measurement plan, if any)."""
    check_meas_ctx(meas_ctx, plan, trial_data)
    check_walker(walker)
    measure = meas_ctx.measurement
    return jnp.real(szsz_fns(measure).one(walker[0], walker[1], measure.data()))  # the real part for complex runs


def mps_szsz_fn(plan: MpsWalkerPlan):
    """The jitted per-walker szsz observable of a plan (cached on the plan)."""
    fn = plan.caches.get("szsz")
    if fn is None:
        fn = jax.jit(lambda walker, ham, ctx, trial: mps_szsz(walker, ham, ctx, trial, plan))
        plan.caches["szsz"] = fn
    return fn


def mps_pairing_fn(plan: MpsWalkerPlan):
    """The per-walker pairing observable of a plan: (2, n_rows, L), needs a context built with a pairing spec."""
    def pairing(walker, ham_data, meas_ctx: MpsMeasCtx, trial_data):
        check_meas_ctx(meas_ctx, plan, trial_data)
        check_walker(walker)
        measure = meas_ctx.measurement
        if measure.pairing_key is None:
            raise ValueError("the context has no pairing data: build the meas ops with pairing=PairingSpec(...)")
        from trot.meas.mps_pairing import pairing_fns

        return pairing_fns(measure).one(walker[0], walker[1], measure.data())

    return jax.jit(pairing)


def _pairing_batch(meas_ctx):
    from trot.meas.mps_pairing import pairing_fns

    if meas_ctx.pairing_key is None:
        raise ValueError("the context has no pairing data: build the meas ops with pairing=PairingSpec(...)")
    return pairing_fns(meas_ctx).batch


def _real_part(batch):
    """A batch observable's real part: the mixed estimator of a Hermitian observable in a complex run (phaseless
    estimators average Re <T|O|W> / <T|W>); a no-op for real runs."""
    return lambda ca, cb, data: jnp.real(batch(ca, cb, data))


def spin_density_fns(meas_ctx: MpsMeasCtx) -> SzszFns:
    """(Re of) the mixed <n_i,up>, <n_i,dn>: (2, L) per walker, from the trial blocks of the overlap layout: one more
    conversion and one left and right sweep per walker, on a sector plan's blocks (engine.site_weights_contract) or on
    a dense plan's legs (trot.gmps.dense_engine.site_weights_gemm, cached on the plan)."""
    plan, kernels = meas_ctx.plan, meas_ctx.kernels
    if plan.dense is not None:
        from trot.gmps import dense_engine

        key = ("spin_density", meas_ctx.trial_charges, "dense")
        fns = plan.caches.get(key)
        if fns is None:
            convert, layout = dense_engine.dense_converter(plan, labelled=True), kernels.overlap_plan.layout

            def value(qa, qb, data):
                alpha, beta, signs, _, labels = convert(qa, qb)
                return jnp.real(dense_engine.site_weights_gemm(alpha, beta, signs, data.trial, layout,
                                                               labels=labels))

            def batch(ca, cb, data):
                qa, _ = kernels.batch_qr(ca)
                qb, _ = kernels.batch_qr(cb)
                return jax.vmap(lambda a, b: value(a, b, data))(qa, qb)

            def one(ca, cb, data):
                qa, _ = qr_with_det(ca)
                qb, _ = qr_with_det(cb)
                return value(qa, qb, data)

            fns = plan.caches[key] = SzszFns(batch, one)
        return fns
    weights = np.stack([engine.N_UP_LOCAL, engine.N_DN_LOCAL])

    def value(qa, qb, data):
        alpha, beta, _ = kernels.converter.convert(qa, qb)
        blocks = engine.walker_blocks(alpha, beta, kernels.overlap_plan)
        return jnp.real(engine.site_weights_contract(blocks, data.trial, kernels.overlap_plan, weights))

    def batch(ca, cb, data):
        qa, _ = kernels.batch_qr(ca)
        qb, _ = kernels.batch_qr(cb)
        return jax.vmap(lambda a, b: value(a, b, data))(qa, qb)

    def one(ca, cb, data):
        qa, _ = qr_with_det(ca)
        qb, _ = qr_with_det(cb)
        return value(qa, qb, data)

    return SzszFns(batch, one)


def two_point_fns(meas_ctx: MpsMeasCtx, kind: str) -> SzszFns:
    """The mixed two-point matrices of one kind of the context's TwoPointSpec, as real arrays: "one_body"
    (2, 2, L, L) = [spin, (Re, Im)] of G_s[i, j] = <c+_is c_js>, "spsm" (2, L, L) = (Re, Im) of <S^+_i S^-_j>; per
    walker (engine.two_point_contract). The closures read the context's device data (traced inside the MPS block)."""
    spec = meas_ctx.two_point_spec
    if spec is None or kind not in spec.kinds:
        raise ValueError(f"the context has no {kind} data: build the meas ops with two_point=TwoPointSpec(kinds=...)")
    plan, kernels = meas_ctx.plan, meas_ctx.kernels
    kernel = two_point_kernel_for(plan, meas_ctx.trial_charges, spec, kind, pair_support=meas_ctx.pair_support)
    fixed = meas_ctx.two_point[spec.kinds.index(kind)]

    def value(qa, qb, data):
        alpha, beta, _ = kernels.converter.convert(qa, qb)
        plain = engine.walker_blocks(alpha, beta, kernels.overlap_plan)  # data.trial: the overlap plan's blocks
        families = engine.two_point_walker_blocks(alpha, beta, kernel)
        M = engine.two_point_contract(plain, data.trial, families, fixed, kernel, kernels.overlap_plan)  # (n, L, L)
        M = jnp.stack([jnp.real(M), jnp.imag(M)], axis=1)
        return M if kind == "one_body" else M[0]

    def batch(ca, cb, data):
        qa, _ = kernels.batch_qr(ca)
        qb, _ = kernels.batch_qr(cb)
        return jax.vmap(lambda a, b: value(a, b, data))(qa, qb)

    def one(ca, cb, data):
        qa, _ = qr_with_det(ca)
        qb, _ = qr_with_det(cb)
        return value(qa, qb, data)

    return SzszFns(batch, one)


def entanglement_layout(meas_ctx: MpsMeasCtx) -> tuple:
    """Per cut of the context's EntanglementSpec, engine.cut_sector_layout's (keys, sizes, gather) on its overlap
    layout, cached on the plan: the trial label and size of each block of the entanglement observable's vector, in the
    vector's order (trot.gmps.entanglement.split_cuts reads the (keys, sizes) pairs)."""
    spec = meas_ctx.entanglement_spec
    if spec is None:
        raise ValueError("the context has no entanglement cuts: build the meas ops with entanglement=EntanglementSpec(...)")
    plan, charges = meas_ctx.plan, meas_ctx.trial_charges
    key = ("entanglement", charges, spec)
    layout = plan.caches.get(key)
    if layout is None:
        qa, qb = engine.converter_for(plan).charges
        uniform = engine.layout_for(plan, charges)
        layout = tuple(engine.cut_sector_layout(qa, qb, charges, uniform, c) for c in spec.cuts)
        plan.caches[key] = layout
    return layout


def entanglement_fns(meas_ctx: MpsMeasCtx) -> SzszFns:
    """The mixed reduced density matrices E / <T|W> at the context's cuts (engine.cut_environments) as one real
    (2, K) array per walker [Re, Im], the n_s x n_s blocks of every cut one after the other (entanglement_layout).
    One conversion, a right sweep and a left sweep up to the last cut per walker. Sector plans only."""
    plan, kernels = meas_ctx.plan, meas_ctx.kernels
    if plan.dense is not None:
        raise ValueError("entanglement needs a sector plan (measure_channel_chi with dense walkers)")
    cuts = meas_ctx.entanglement_spec.cuts
    gathers = [jnp.asarray(gather) for _, _, gather in entanglement_layout(meas_ctx)]

    def value(qa, qb, data):
        alpha, beta, _ = kernels.converter.convert(qa, qb)
        blocks = engine.walker_blocks(alpha, beta, kernels.overlap_plan)
        mats = engine.cut_environments(blocks, data.trial, kernels.overlap_plan, cuts)
        flat = jnp.concatenate([M.reshape(-1)[g] for M, g in zip(mats, gathers)])
        return jnp.stack([jnp.real(flat), jnp.imag(flat)])

    def batch(ca, cb, data):
        qa, _ = kernels.batch_qr(ca)
        qb, _ = kernels.batch_qr(cb)
        return jax.vmap(lambda a, b: value(a, b, data))(qa, qb)

    def one(ca, cb, data):
        qa, _ = qr_with_det(ca)
        qb, _ = qr_with_det(cb)
        return value(qa, qb, data)

    return SzszFns(batch, one)


def _observable_fn(plan: MpsWalkerPlan, name: str, fns):
    """The jitted per-walker observable of a plan: fns(measure context) -> SzszFns, its .one on the walker."""
    def observable(walker, ham_data, meas_ctx: MpsMeasCtx, trial_data):
        check_meas_ctx(meas_ctx, plan, trial_data)
        check_walker(walker)
        measure = meas_ctx.measurement
        return fns(measure).one(walker[0], walker[1], measure.data())

    return jax.jit(observable)


# observables the MPS block (trot.prop.mps_cpmc) measures for the whole walker batch: name -> meas_ctx -> batch fn;
# all real (the real parts of a complex run's mixed estimators; one_body and spsm carry Re and Im)
BATCHED_OBSERVABLES = {
    o_szsz: lambda meas_ctx: _real_part(szsz_fns(meas_ctx).batch),
    o_pairing: _pairing_batch,
    o_spin_density: lambda meas_ctx: spin_density_fns(meas_ctx).batch,
    o_one_body: lambda meas_ctx: two_point_fns(meas_ctx, "one_body").batch,
    o_spsm: lambda meas_ctx: two_point_fns(meas_ctx, "spsm").batch,
    o_entanglement: lambda meas_ctx: entanglement_fns(meas_ctx).batch,
}


@dataclass(frozen=True, eq=False)
class FusedMeasurement:
    """The energy and observables of walkers converted once for all of them (fused_measurement). convert(ca, cb) ->
    (alpha, beta, signs, labels): the measurement plan's tensors of a batch of walkers and their bond labels
    (dense_converter(plan, labelled=True); the labels feed the grouped trial GEMMs, TROT_TRIAL_GEMM=grouped),
    measure(alpha, beta, signs, labels, data) -> (local energies, *observables) of converted walkers (built with
    overlaps=True: convert also returns the overlaps' prefactor, measure takes it before data and returns (local
    energies, overlaps, *observables)); fused(ca, cb, data) does both on one batch, chunked(...) on all walkers in
    measurement chunks. Not a NamedTuple:
    jax.jit(fused) keeps a weak reference to the function, which a tuple does not allow (the 8 test failures of job
    7364921). prepare (optional): data -> what measure reads instead, made once per call outside the measurement
    chunks (TROT_MEASURE_PRECISION's float32 copy of the trial)."""
    convert: Callable
    measure: Callable
    prepare: Callable | None = None

    def _data(self, data):
        return data if self.prepare is None else self.prepare(data)

    def __call__(self, ca, cb, data):
        """With engine.MEASURE_BARRIER (the default; TROT_MEASURE_BARRIER=0 removes it) an optimization barrier between
        the conversion and the measurement: it stops XLA's dot merger from joining a conversion GEMM and the energy's
        alpha GEMM, which read the same alpha tensor, into one Triton GEMM plus a slice copy of its output (job
        7363725, 8x8 chi_T 2048 bond 64: ~100 s of a 2400 s block)."""
        return self._fused(ca, cb, self._data(data))

    def _fused(self, ca, cb, data):  # __call__ on prepared data
        converted = self.convert(ca, cb)
        if engine.MEASURE_BARRIER:
            converted = jax.lax.optimization_barrier(converted)
        return self.measure(*converted, data)

    def chunked(self, ca, cb, data, n_chunks):
        """(local energies, *observables) of all walkers in n_chunks measurement chunks (engine.chunked). With
        engine.MEASURE_CONVERT_CHUNK = K > 0 (200 by default, TROT_MEASURE_CONVERT_CHUNK; 0 converts in each
        measurement chunk) the walkers are first converted in chunks of up to K (engine.convert_chunks) and then
        measured: every factorisation of the conversion is then one batched eigh of K matrices instead of a chunk's
        few (8x8 chi_T 2048, 200 walkers in chunks of 2: 929 -> 764 s, jobs 7364940-41). cuSOLVER's batched syevd costs about the same per call up to hundreds of matrices: 238 us for
        2 128 x 128 matrices in job 7363725, 4.0 ms for 400 in bench_eigh_blocks.py (7284570). The converted tensors
        of all walkers stay on the device meanwhile (~8 MB per walker at bond 64 on the 8x8)."""
        data = self._data(data)
        if engine.MEASURE_CONVERT_CHUNK <= 0:
            n_groups = engine.convert_groups(ca.shape[0], n_chunks) if engine.MEASURE_CONVERT_GROUP > 0 else n_chunks
            if n_groups < n_chunks:  # TROT_MEASURE_CONVERT_GROUP: convert a group at once, measure it in its chunks
                per_group = n_chunks // n_groups

                def group(a, b):
                    converted = self.convert(a, b)
                    if engine.MEASURE_BARRIER:
                        converted = jax.lax.optimization_barrier(converted)
                    return engine.chunked(lambda *walkers: self.measure(*walkers, data), per_group, *converted)

                return engine.chunked(group, n_groups, ca, cb)
            return engine.chunked(lambda a, b: self._fused(a, b, data), n_chunks, ca, cb)
        converted = engine.chunked(self.convert, engine.convert_chunks(ca.shape[0]), ca, cb)
        return engine.chunked(lambda *walkers: self.measure(*walkers, data), n_chunks, *converted)


SECTOR_FUSED = (o_szsz, o_spin_density, o_one_body, o_spsm, o_entanglement)  # what sector_fused_measurement measures
DENSE_FUSED = (o_szsz, o_spin_density)  # what fused_measurement measures on a dense plan with the MPO energy
FUSE_SECTOR = os.environ.get("TROT_FUSE_SECTOR", "1") == "1"  # 0: every observable converts the walkers again


def sector_fused_measurement(meas_ctx: MpsMeasCtx, observable_names, overlaps=False) -> FusedMeasurement:
    """The local energy ("blocked" or "two_point") and the observables of a sector plan from ONE conversion per walker
    (BATCHED_OBSERVABLES convert every walker again for every quantity, and the spin_density, one_body, spsm and
    entanglement observables each repeat the right environments). Per walker: the conversion at the plan's bond, the
    overlap layout's right environments once, and one left sweep (engine.sector_sweep) that gives the site marginals
    (spin_density, the double occupancy), the cut matrices (entanglement) and every two-point family (one_body, spsm,
    and the two_point energy's one_body families, shared with the one_body observable at the same range); szsz reuses
    the right environments; the blocked energy contracts the same converted walker with H|trial>. The values are those
    of kernels.energies and BATCHED_OBSERVABLES (tests/test_mps_entanglement.py). overlaps: also the walkers' overlaps
    (fused_measurement)."""
    plan, kernels, charges = meas_ctx.plan, meas_ctx.kernels, meas_ctx.trial_charges
    plain = kernels.overlap_plan
    names = tuple(observable_names)
    energy_kind = meas_ctx.kernel
    spec = meas_ctx.two_point_spec
    pairs = {kind: two_point_kernel_for(plan, charges, spec, kind, pair_support=meas_ctx.pair_support)
             for kind in (o_one_body, o_spsm) if kind in names}
    energy_pairs = None
    if energy_kind == "two_point":
        energy_pairs = engine.two_point_kernel_cached(plan, charges, "one_body", int(meas_ctx.h_charges),
                                                     pair_support=meas_ctx.pair_support)
    shared = energy_pairs is not None and pairs.get(o_one_body) is energy_pairs
    cuts = meas_ctx.entanglement_spec.cuts if o_entanglement in names else ()
    gathers = [jnp.asarray(g) for _, _, g in entanglement_layout(meas_ctx)] if cuts else []
    weights = jnp.asarray(np.stack([engine.N_UP_LOCAL, engine.N_DN_LOCAL]))

    def convert(ca, cb):
        qa, da = kernels.batch_qr(ca)
        qb, db = kernels.batch_qr(cb)
        alpha, beta, (ga, gb) = jax.vmap(kernels.converter.convert)(qa, qb)
        if overlaps:  # the overlaps' prefactor: det R and the conversion's gauges (kernels.overlaps)
            return alpha, beta, da * db * ga * gb
        return alpha, beta

    def one(alpha, beta, data):
        wplain = engine.walker_blocks(alpha, beta, plain)
        right = engine.right_environments(wplain, data.trial, plain)
        overlap = right[0][0, 0, 0, 0]
        jobs = []  # (name, two-point kernel, the bra trial's family blocks)
        if energy_pairs is not None:
            jobs.append(("energy", energy_pairs, data.htrial[3]))
        for kind, kernel in pairs.items():
            if not (kind == o_one_body and shared):
                jobs.append((kind, kernel, meas_ctx.two_point[spec.kinds.index(kind)]))
        families, spans = [], {}
        for name, kernel, fixed in jobs:
            start = len(families)
            families += [(f, wb, fb, engine.family_reach(kernel)) for f, wb, fb in
                         zip(kernel.families, engine.two_point_walker_blocks(alpha, beta, kernel), fixed)]
            spans[name] = (kernel, start, len(families))
        marginals, cut_matrices, results = engine.sector_sweep(wplain, data.trial, plain, right, families, cuts)
        dtype = jnp.result_type(marginals, overlap)
        matrices = {name: engine.two_point_matrices(kernel, marginals, results[a:b], dtype)
                    for name, (kernel, a, b) in spans.items()}
        if shared:
            matrices[o_one_body] = matrices["energy"]
        if energy_kind == "two_point":
            h_up, h_dn, u, _ = data.htrial
            energy = engine.two_point_energy(matrices["energy"], marginals, h_up, h_dn, u, overlap)
        else:
            energy = engine.energy_numerator(alpha, beta, data.htrial, kernels.energy_plan) / overlap
        out = [energy, overlap] if overlaps else [energy]
        for name in names:
            if name == o_szsz:
                out.append(jnp.real(engine.szsz_contract(wplain, data.trial, plain, right=right)))
            elif name == o_spin_density:
                out.append(jnp.real(weights @ marginals.T / overlap))
            elif name in (o_one_body, o_spsm):
                M = matrices[name] / overlap
                M = jnp.stack([jnp.real(M), jnp.imag(M)], axis=1)
                out.append(M if name == o_one_body else M[0])
            elif name == o_entanglement:
                flat = jnp.concatenate([(C / overlap).reshape(-1)[g] for C, g in zip(cut_matrices, gathers)])
                out.append(jnp.stack([jnp.real(flat), jnp.imag(flat)]))
            else:
                raise ValueError(f"the fused sector measurement has no {name!r}")
        return tuple(out)

    def measure(alpha, beta, *rest):  # rest: (prefactor, data) with overlaps, else (data,)
        *prefactor, data = rest
        out = jax.vmap(lambda a, b: one(a, b, data))(alpha, beta)
        if overlaps:
            return (out[0], prefactor[0] * out[1]) + tuple(out[2:])
        return out

    return FusedMeasurement(convert, measure)


def fused_measurement(meas_ctx: MpsMeasCtx, observable_names, data, overlaps=False) -> FusedMeasurement | None:
    """The FusedMeasurement of (local energies, *observables) that converts each walker once for all of them, or None
    where that is not available. overlaps=True: (local energies, overlaps, *observables), the overlaps <trial|walker>
    of the same conversion, as kernels.overlaps gives them at the plan's bond (the local energy's denominator times
    det R and the gauges: no extra work; trot.prop.mps_cpmc's reweighted estimator). Available:
    - sector plans (sector_fused_measurement): the "blocked" or "two_point" energy with any of SECTOR_FUSED, on the
      overlap layout, uniform or size-bucketed (TROT_FUSE_SECTOR=0 turns it off);
    - a dense walker plan whose energy runs through the MPO's gathers (DeviceData.htrial of MpoGather or
      WalkerMpoGather) and observables among {szsz, spin_density}, szsz measured with szsz_gemm
      (TROT_SZSZ_KERNEL=gemm) and spin_density with site_weights_gemm.
    Without observables the energy alone keeps kernels.energies. The values are those of kernels.energies and
    BATCHED_OBSERVABLES, which convert the walkers again for every quantity. Dense plans: an optimization barrier starts
    szsz once the chunk's energies are done, and szsz runs one walker at a time (lax.map): its environments stored per
    walker (szsz_gemm's Rsz, Lsz and the two stacks, ~15 GB at the 8x8's chi_T 2048 and bond 64) for two walkers at
    once took the block from 57 to 82 GB (job 7339347), while one walker gains nothing from batching."""
    plan = meas_ctx.plan
    names = tuple(observable_names)
    if plan.dense is None:
        if (FUSE_SECTOR and names and meas_ctx.kernel in ("blocked", "two_point") and set(names) <= set(SECTOR_FUSED)
                and not getattr(meas_ctx.kernels.overlap_plan, "dedup", False)):
            return sector_fused_measurement(meas_ctx, names, overlaps)
        return None
    if meas_ctx.kernel != "mpo" or not names or not set(names) <= set(DENSE_FUSED):
        return None
    from trot.gmps import dense_engine

    if not (data.htrial and dense_engine.is_mpo_gather(data.htrial[0])) or dense_engine.SZSZ_KERNEL != "gemm":
        return None
    kernels = meas_ctx.kernels
    convert_one, layout = dense_engine.dense_converter(plan, labelled=True), kernels.overlap_plan.layout

    def energy(alpha, beta, signs, labels, data):
        overlap, numerator = dense_engine.mpo_contract(alpha, beta, signs, data.trial, data.htrial, layout, labels)
        return numerator / overlap, overlap

    def convert(ca, cb):
        qa, da = kernels.batch_qr(ca)
        qb, db = kernels.batch_qr(cb)
        alpha, beta, signs, gauge, labels = jax.vmap(convert_one)(qa, qb)
        if overlaps:  # the overlaps' prefactor: det R and the conversion's gauge (kernels.overlaps)
            return alpha, beta, signs, labels, da * db * gauge
        return alpha, beta, signs, labels

    def measure(alpha, beta, signs, labels, *rest):  # rest: (prefactor, data) with overlaps, else (data,)
        *prefactor, data = rest
        energies, overlap = jax.vmap(lambda a, b, s, n: energy(a, b, s, n, data))(alpha, beta, signs, labels)
        values = (energies, prefactor[0] * overlap) if overlaps else (energies,)
        values, alpha, beta, signs, labels = jax.lax.optimization_barrier((values, alpha, beta, signs, labels))
        measured = []
        for name in names:  # one walker at a time (lax.map), each observable after the one before
            if name == o_szsz:
                kernel = lambda w: dense_engine.szsz_gemm(*w[:3], data.trial, layout, labels=w[3])
            else:  # o_spin_density
                kernel = lambda w: jnp.real(dense_engine.site_weights_gemm(*w[:3], data.trial, layout, labels=w[3]))
            if measured:
                measured, alpha, beta, signs, labels = jax.lax.optimization_barrier(
                    (measured, alpha, beta, signs, labels))
            measured.append(jax.lax.map(kernel, (alpha, beta, signs, labels)))
        return (*values, *measured)

    precision, check = measure_precision()
    if precision == "f64" and not check:
        return FusedMeasurement(convert, measure)

    def in_mode(mode, converted, prepared):  # measure in a precision mode; float64 out
        if mode == "f64":
            return measure(*converted, prepared[0])
        alpha, beta, signs, labels, *prefactor = converted
        with _precision_mode(mode):
            out = measure(*_to_float32((alpha, beta, signs)), labels, *prefactor, prepared[1])
        return tuple(x.astype(jnp.float64) for x in out)

    # the observable the precision check reports next to the energies: szsz if measured, else the last one
    reported = names.index(o_szsz) - len(names) if o_szsz in names else -1

    def measure_modes(*args):  # args: the converted walkers (convert's output), then prepare's output
        *converted, prepared = args
        out = in_mode(precision, converted, prepared)  # (energies, [overlaps,] *observables)
        last = ()
        for mode in check:  # each mode after the one before (the barrier holds its values), on the same walkers
            out, converted, _ = jax.lax.optimization_barrier((out, converted, last))
            last = in_mode(mode, converted, prepared)
            jax.debug.callback(partial(_precision_report, mode), out[0], out[reported], last[0], last[reported])
        return out

    def prepare(data):  # (data, its trial blocks and MPO gathers in float32): once per measurement, not per chunk
        return data, data._replace(trial=_to_float32(data.trial), htrial=_to_float32(data.htrial))

    return FusedMeasurement(convert, measure_modes, prepare)


# TROT_MEASURE_PRECISION (2026-11-23, experimental): the dense plans' fused measurement (the MPO energy and szsz,
# fused_measurement) with the trial contractions in float32. "f64" (the default): as before. "f32": float32 operands,
# IEEE float32 products; "tf32x3": each product as three TF32 tensor-core products (about float32's accuracy); "tf32":
# one TF32 product (a 10-bit mantissa). The conversion stays float64; the converted walker tensors, the trial blocks
# and the MPO's gathers go to float32 (the trial's copy made once per measurement, next to the float64 one), the
# energies and szsz come back as float64. The trial GEMMs then run in the Triton kernels whatever TROT_TRIAL_GEMM says
# (the cuBLAS custom calls are float64 only; grouped_gemm.dot_precision sets their dots), XLA's dots at "float32"
# ("tensorfloat32" for tf32). Real runs only.
# TROT_MEASURE_PRECISION_CHECK=f32+tf32x3+tf32 (a diagnostic; separators +, comma or space; TROT_MEASURE_PRECISION
# must be f64): the run measures in float64 as usual (its values are the run's) and, on the same converted walkers
# after it, in each listed mode; per TROT_MEASURE_PRECISION_EVERY walkers (default 400, one measurement of a
# 400-walker run) one "[precision MODE]" line with the local energies' and szsz's deviations from float64.
PRECISION_MODES = ("f64", "f32", "tf32x3", "tf32")


def measure_precision():
    """(TROT_MEASURE_PRECISION, the modes of TROT_MEASURE_PRECISION_CHECK), read when a measurement is built."""
    mode = os.environ.get("TROT_MEASURE_PRECISION", "f64").strip() or "f64"
    check = tuple(os.environ.get("TROT_MEASURE_PRECISION_CHECK", "").replace(",", " ").replace("+", " ").split())
    for m in (mode,) + check:
        if m not in PRECISION_MODES:
            raise ValueError(f"TROT_MEASURE_PRECISION(_CHECK): {m!r} is not one of {PRECISION_MODES}")
    if check and mode != "f64":
        raise ValueError("TROT_MEASURE_PRECISION_CHECK compares with float64: leave TROT_MEASURE_PRECISION at f64")
    return mode, tuple(m for m in check if m != "f64")


def _to_float32(tree):
    """tree with its float64 leaves in float32 (complex ones refused: the reduced precisions are for real runs)."""
    def cast(x):
        if not hasattr(x, "dtype"):
            return x
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            raise ValueError("TROT_MEASURE_PRECISION supports real runs only (a complex array in the measurement)")
        return x.astype(jnp.float32) if x.dtype == jnp.float64 else x
    return jax.tree_util.tree_map(cast, tree)


@contextlib.contextmanager
def _precision_mode(mode):
    """While tracing a measurement in a reduced mode: the Triton kernels' float32 dots and XLA's in that mode."""
    from trot.gmps import grouped_gemm

    with grouped_gemm.dot_precision_mode(mode), jax.default_matmul_precision(
            "tensorfloat32" if mode == "tf32" else "float32"):
        yield


PRECISION_EVERY = int(os.environ.get("TROT_MEASURE_PRECISION_EVERY", 400))
_PRECISION_SEEN: dict = {}  # mode -> the deviations collected since its last line


def _precision_report(mode, e64, s64, e_mode, s_mode):
    """TROT_MEASURE_PRECISION_CHECK's host side: collects one chunk's deviations of mode from float64 (local energies
    e, szsz s) and prints a line per PRECISION_EVERY walkers."""
    e64, s64, e_mode, s_mode = (np.asarray(x, np.float64) for x in (e64, s64, e_mode, s_mode))
    seen = _PRECISION_SEEN.setdefault(mode, {"dE": [], "rel": [], "dS": []})
    dE = e_mode - e64
    seen["dE"].extend(dE.tolist())
    seen["rel"].extend((np.abs(dE) / np.maximum(np.abs(e64), np.finfo(np.float64).tiny)).tolist())
    seen["dS"].extend(np.abs(s_mode - s64).reshape(len(e64), -1).max(axis=1).tolist())
    if len(seen["dE"]) < PRECISION_EVERY:
        return
    del _PRECISION_SEEN[mode]
    dE, rel, dS = (np.asarray(seen[k]) for k in ("dE", "rel", "dS"))
    ok = np.isfinite(dE) & np.isfinite(dS)
    dE, rel, dS = dE[ok], rel[ok], dS[ok]
    if not dE.size:
        print(f"[precision {mode}] {ok.size} walkers: no finite deviation", flush=True)
        return
    sem = dE.std(ddof=1) / np.sqrt(dE.size) if dE.size > 1 else float("nan")
    print(f"[precision {mode}] {dE.size} walkers vs float64 ({ok.size - dE.size} not finite): local energy |dE| max "
          f"{np.abs(dE).max():.3e} median {np.median(np.abs(dE)):.3e}, mean dE {dE.mean():+.3e} +- {sem:.1e}, "
          f"relative max {rel.max():.3e} median {np.median(rel):.3e}; szsz |d| max {dS.max():.3e} median "
          f"{np.median(dS):.3e}", flush=True)


def make_mps_meas_ops_hubbard(plan: MpsWalkerPlan, *, energy_kernel: str = "blocked", htrial=None,
                              pairing=None, measure_plan: MpsWalkerPlan | None = None,
                              two_point: TwoPointSpec | None = None,
                              entanglement: EntanglementSpec | None = None) -> MeasOps:
    """MeasOps for an MpsTrial and a HamHubbard: overlap, build_meas_ctx, the energy kernel and the szsz and
    spin_density observables.

    htrial: optional precomputed H|trial> for build_meas_ctx (see build_mps_meas_ctx).
    pairing: optional PairingSpec: build_meas_ctx then holds the data of the "pairing" observable, the mixed pair
    correlations of trot.meas.mps_pairing, (2, n_rows, L).
    measure_plan: optional walker plan of the energy and observables (trot.trial.mps.measurement_plan); the overlap
    and the propagation keep plan.
    two_point: optional TwoPointSpec: adds its kinds, the "one_body" and / or "spsm" observables.
    entanglement: optional EntanglementSpec: adds the "entanglement" observable (mixed reduced density matrices).
    """
    if energy_kernel not in ENERGY_KERNELS:
        raise ValueError(f"energy_kernel must be one of {ENERGY_KERNELS}, got {energy_kernel!r}")
    observables = {o_szsz: mps_szsz_fn(plan),
                   o_spin_density: _observable_fn(plan, o_spin_density, spin_density_fns)}  # sector or dense plans
    if pairing is not None:
        observables[o_pairing] = mps_pairing_fn(plan)
    if two_point is not None:
        for kind in two_point.kinds:
            observables[kind] = _observable_fn(plan, kind, partial(two_point_fns, kind=kind))
    if entanglement is not None:
        observables[o_entanglement] = _observable_fn(plan, o_entanglement, entanglement_fns)
    return MeasOps(
        overlap=mps_overlap_fn(plan),
        build_meas_ctx=partial(build_mps_meas_ctx, plan=plan, kernel=energy_kernel, htrial=htrial, pairing=pairing,
                               measure_plan=measure_plan, two_point=two_point, entanglement=entanglement),
        kernels={k_energy: mps_energy_fn(plan)},
        observables=observables,
    )
