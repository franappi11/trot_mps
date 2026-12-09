"""Pair keys of the dense engine (trot.gmps.dense_engine, TROT_DENSE_LABELS=pair, 2026-11-19) and the dense
convert-once half step (TROT_CONVERT_ONCE=1 through the dense kernels' convert_batch / sweep_batch).

A trial with (N_up, N_dn) bond labels (an unrotated SZ trial, or an SU(2) singlet converted to SZ:
trot/gmps/dmrg_trial_su2_block2.py) is blocked on both labels: sector keys N_up stride + N_dn, the walker rows' keys
n_a stride + n_b (dense_engine.keyed_labels). The products are those of the number keys (N = N_up + N_dn) without the
exact zeros, so:
- sector_layout: a pair sector holds one (N_up, N_dn), a physical state p goes to (N_up + n_up(p), N_dn + n_dn(p)), the
  blocks reassemble the trial, with fewer multiply-adds than number keys; a spin-rotated trial (N labels) keeps number
  keys; the MPO channels' offsets in pair keys split the number ones into dN_up stride + dN_dn;
- the dense kernels give the same overlaps, CPMC steps (fields on and off), MPO local energies, szsz and fused
  measurement with either keys, for the TROT_TRIAL_GEMM / TROT_PROP_GEMM / TROT_CONTRACT kernels (cublas: the custom
  call on a GPU, skipped without its library; XLA's GEMMs elsewhere), and with pair keys the exact conversion's
  overlaps and energies are the enumerated ones;
- convert-once: dense half steps in two walker chunks give the per-chunk half steps' states.
The models, walkers and helpers are test_mps_engine.py's (an L=8 chain and 2x4 lattices, (N_up, N_dn) = (4, 4)).

    python -m pytest tests/test_dense_pair_labels.py
"""

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_mps_engine import (  # noqa: F401  (model: the module-scoped fixture of the lattices)
    CHI_TRUNC,
    L,
    U,
    _assert_states_close,
    _assert_trees_close,
    _batch,
    _dense_kernels,
    _half_steps,
    _qmc_params,
    _random_labelled_mps,
    _reference_values,
    _require_cublas_on_gpu,
    _signed_walker,
    _state,
    model,
)
from trot.gmps import dense_engine, engine, grouped_gemm
from trot.meas.mps import fused_measurement, hubbard_mpo_from_h1, szsz_fns


def test_pair_layout_blocks_on_both_labels():
    """sector_layout with pair keys: the stride is the largest N_dn + PAIR_MARGIN and the walker keys' bound
    (max N_up + 1) stride; every sector holds the states of one (N_up, N_dn), keyed N_up stride + N_dn; a physical
    state p goes from the left sector's key to the key plus physical_keys(stride)[p]; the forward blocks of both
    layouts put every entry of the trial back in its place; pair keys need fewer multiply-adds than number keys."""
    tensors, labels = _random_labelled_mps(np.random.default_rng(11), max_multiplicity=3)
    pair = dense_engine.sector_layout(labels, "pair")
    number = dense_engine.sector_layout(labels, "number")
    stride = max(int(q[:, 1].max()) for q in labels) + dense_engine.PAIR_MARGIN
    assert pair.stride == stride and number.stride == 1 and number.groups == 0
    assert pair.groups == (max(int(q[:, 0].max()) for q in labels) + 1) * stride
    assert pair.stats["labels"] == "pair" and number.stats["labels"] == "number"
    np.testing.assert_array_equal(dense_engine.physical_keys(1), dense_engine.N_PHYSICAL)
    assert dense_engine.label_bound(number, L) == 2 * L + 1 and dense_engine.label_bound(pair, L) == pair.groups
    shift = dense_engine.physical_keys(stride)
    for q, order, sectors in zip(labels, pair.orders, pair.sectors):
        assert sorted(order.tolist()) == list(range(len(q)))  # every state is reached
        for key, start, stop in sectors:
            states = q[order[start:stop]]
            assert np.all(states[:, 0] * stride + states[:, 1] == key)
    for i, site in enumerate(pair.sites):
        left, right = pair.sectors[i], pair.sectors[i + 1]
        for start, _, cols in site.forward:
            key = next(k for k, first, _ in left if first == start)
            assert all(right[k][0] == key + shift[p] for p, k, _, _ in cols)
    for layout in (pair, number):
        blocks = dense_engine.sector_trial_blocks(tensors, layout, xp=np)
        for i, (A, (forward, _)) in enumerate(zip(tensors, blocks)):
            want = np.asarray(A)[np.ix_(layout.orders[i], np.arange(4), layout.orders[i + 1])]
            got = np.zeros_like(want)
            right = layout.sectors[i + 1]
            for (start, stop, cols), W in zip(layout.sites[i].forward, forward):
                for p, k, offset, width in cols:
                    got[start:stop, p, right[k][1]:right[k][2]] = np.asarray(W)[:, offset:offset + width]
            np.testing.assert_array_equal(got, want)
    assert pair.stats["trial_mac_sector"] < number.stats["trial_mac_sector"]


def test_particle_number_labels_keep_number_keys():
    """A trial labelled by N alone (spin-rotated, used as it is) has number keys in pair mode too, as has any trial in
    number mode; another mode is refused."""
    _, labels = _random_labelled_mps(np.random.default_rng(5))
    number_labels = tuple(q.sum(axis=1, keepdims=True) for q in labels)
    assert dense_engine.label_stride(number_labels, "pair") == 1
    assert dense_engine.label_stride(labels, "number") == 1
    assert dense_engine.label_stride(labels, "pair") > 1
    with pytest.raises(ValueError, match="TROT_DENSE_LABELS"):
        dense_engine.label_stride(labels, "both")


def test_pair_channel_offsets_split_the_number_ones(model):
    """mpo_channel_offsets(gathers, stride): each channel's offset is dN_up stride + dN_dn with dN_up + dN_dn its
    electron-number offset, each spin changed by at most one (a hopping term's operator), and the traced
    channel_offsets give the same, bond by bond."""
    gathers = dense_engine.mpo_gathers(dense_engine.mpo_site_tensors(hubbard_mpo_from_h1(model.h1, U)))
    stride = 11
    number = grouped_gemm.mpo_channel_offsets(gathers)
    pair = grouped_gemm.mpo_channel_offsets(gathers, stride)
    for n_off, p_off in zip(number, pair):
        dn = np.mod(p_off + 1, stride) - 1
        up = (p_off - dn) // stride
        np.testing.assert_array_equal(up + dn, n_off)
        assert np.all(np.abs(up) <= 1) and np.all(np.abs(dn) <= 1)
    assert any(np.any(p != n) for n, p in zip(number, pair))  # some channel carries an up electron
    traced = [jnp.zeros(1, jnp.int32)]
    for gather in gathers:
        traced.append(grouped_gemm.channel_offsets(gather, traced[-1], stride))
    assert [np.asarray(x).tolist() for x in traced] == [x.tolist() for x in pair]


# (TROT_TRIAL_GEMM, TROT_PROP_GEMM, TROT_CONTRACT): every measurement and propagation kernel with labels at least once
KERNEL_CASES = [("dense", "dense", "split"), ("grouped", "grouped", "split"), ("fused", "envs", "split"),
                ("blocked", "blocked", "split"), ("blocked", "grouped", "kron"), ("cublas", "cublas", "split")]
KERNEL_IDS = ["-".join(case) for case in KERNEL_CASES]


def _dense_values(model, trial_kind, ca, cb, randoms):
    """What the dense path computes for these walkers with the current flags, each on fresh plans (nothing traced
    with other flags is reused): the overlaps, the CPMC step with and without the HS sweep (weight floor 1e-8), the
    MPO local energies, szsz and the fused measurement (energies and szsz from one conversion); and the overlap
    layout's stride."""
    _, kernels, data = _dense_kernels(model, CHI_TRUNC, trial_kind)
    step = jax.jit(kernels.step_batch, static_argnums=(3,))
    values = dict(overlaps=jax.jit(kernels.overlaps)(ca, cb, data),
                  steps=[step(ca, cb, randoms, sweep, data, 1e-8) for sweep in (True, False)])
    _, ctx, _, _ = _signed_walker(model, "sector", trial_kind)
    data = ctx.data()
    values.update(energies=jax.jit(ctx.kernels.energies)(ca, cb, data),
                  szsz=jax.jit(szsz_fns(ctx).batch)(ca, cb, data),
                  fused=jax.jit(fused_measurement(ctx, ("szsz",), data))(ca, cb, data))
    return values, kernels.overlap_plan.layout.stride


@pytest.mark.parametrize("trial_kind, case", [("sz", c) for c in KERNEL_CASES] + [("sd", KERNEL_CASES[3])],
                         ids=[f"sz-{i}" for i in KERNEL_IDS] + [f"sd-{KERNEL_IDS[3]}"])
def test_dense_kernels_agree_with_number_and_pair_keys(model, monkeypatch, trial_kind, case):
    """With the trial's (N_up, N_dn) labels the dense path gives the same overlaps, steps (walkers, overlaps before and
    after the fields, weight factors, nodes), local energies, szsz and fused measurement with pair keys as with number
    keys, for each kernel combination (the products summed in other orders: rounding only)."""
    trial_gemm, prop_gemm, contract = case
    if "cublas" in (trial_gemm, prop_gemm):
        _require_cublas_on_gpu()
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", trial_gemm)
    monkeypatch.setattr(dense_engine, "PROP_GEMM", prop_gemm)
    monkeypatch.setattr(grouped_gemm, "CONTRACT", contract)
    ca, cb = _batch(model)
    randoms = jax.random.uniform(jax.random.PRNGKey(3), (len(ca), L))
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "number")
    want, stride = _dense_values(model, trial_kind, ca, cb, randoms)
    assert stride == 1
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    got, stride = _dense_values(model, trial_kind, ca, cb, randoms)
    assert stride > 1
    for key in want:
        _assert_trees_close(got[key], want[key], rtol=1e-10)


@pytest.mark.parametrize("trial_gemm", ["dense", "blocked"])
@pytest.mark.parametrize("trial_kind", ["sz", "sd"])
def test_pair_keys_give_the_exact_overlaps_and_energies(model, monkeypatch, trial_kind, trial_gemm):
    """A dense bond far above what 8 sites need converts exactly: with pair keys the overlaps and the MPO local
    energies (the trial GEMMs dense, or on label blocks: blocked) are the enumerated amplitudes' (non-orthonormal
    walkers included)."""
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", trial_gemm)
    ca, cb = _batch(model)
    want_overlaps, want_energies = _reference_values(model, "exact", trial_kind, ca, cb)
    _, kernels, data = _dense_kernels(model, 64, trial_kind)
    assert kernels.overlap_plan.layout.stride > 1
    np.testing.assert_allclose(np.asarray(jax.jit(kernels.overlaps)(ca, cb, data)), want_overlaps, rtol=1e-8, atol=0)
    _, ctx, _, _ = _signed_walker(model, "sector", trial_kind, chi=64)
    np.testing.assert_allclose(np.asarray(jax.jit(ctx.kernels.energies)(ca, cb, ctx.data())), want_energies,
                               rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("prop_gemm", ["dense", "cublas"])
@pytest.mark.parametrize("trial_kind", ["sz", "number"])
def test_dense_convert_once_gives_the_per_chunk_half_steps(model, monkeypatch, trial_kind, prop_gemm):
    """TROT_CONVERT_ONCE=1 with the dense kernels (convert_batch: every walker converted in one batch; sweep_batch: the
    right environments and the field sweep per chunk) gives the per-chunk half steps' states (walkers, weights,
    overlaps, shift, nodes, RNG) in two walker chunks over four half steps, pair keys (sz) or number keys (the rotated
    trial); the converted walkers do not depend on the batch."""
    if prop_gemm == "cublas":
        _require_cublas_on_gpu()
    monkeypatch.setattr(dense_engine, "PROP_GEMM", prop_gemm)
    _, kernels, data = _dense_kernels(model, CHI_TRUNC, trial_kind)
    assert kernels.convert_batch is not None and kernels.sweep_batch is not None
    ca, cb = _batch(model)
    state = _state(ca, cb, jax.jit(kernels.overlaps)(ca, cb, data))
    params = _qmc_params(n_walkers=len(ca))
    monkeypatch.setattr(engine, "CONVERT_ONCE", False)
    want = _half_steps(kernels, params, 2, 4)(state, data)
    monkeypatch.setattr(engine, "CONVERT_ONCE", True)
    got = _half_steps(kernels, params, 2, 4)(state, data)
    _assert_states_close(got, want, rtol=1e-10)
