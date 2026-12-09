"""The dense engine's opt-in speed-ups of 2026-11-19 (trot.gmps.dense_engine, trot.gmps.grouped_gemm), each against
the path it replaces on converted walkers of test_mps_engine.py's lattices (an L=8 chain and 2x4 lattices, (N_up,
N_dn) = (4, 4)):

- TROT_FIELD_COMPACT=1 (with TROT_PROP_GEMM=cublas): the HS field sweep on sector-relative environments
  (_field_sweep_compact) gives the dense sweep's walkers, overlaps, weight factors and nodes, with pair keys and number
  keys and for the rotated (N-labelled) trial; compact_tables describe the layout;
- TROT_SZSZ_FILL=0 (with TROT_TRIAL_GEMM blocked or cublas): szsz_gemm without the transfers' zero fills, the
  environments and stacks it reads whole masked to their rows' sectors, gives the filled szsz and fused measurement.
  Off the GPU the Pallas interpreter fills unwritten memory with NaN, so a missed mask shows as NaN;
- TROT_CUBLAS_GROUPED=1: the custom calls' grouped handlers give the per-sector handlers' overlaps, steps, energies and
  szsz (GPU with the library rebuilt on or after 2026-11-19 only; elsewhere the products are XLA's either way);
- all three together against all three off;
- TROT_SZSZ_BARRIER=1 (2026-11-20, a memory fix): szsz_gemm with an optimization barrier after every site step gives
  the szsz and fused measurement without it (with and without the fills, the stacks moved in groups or not), and
  _map_from_data, its stack moves' map, gives lax.map's result.
With TROT_PROP_GEMM / TROT_TRIAL_GEMM cublas the products come from the custom calls on a GPU (the library needed) and
from XLA's GEMMs elsewhere.

    python -m pytest tests/test_dense_speedups.py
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
    _assert_trees_close,
    _batch,
    _dense_kernels,
    _require_cublas_on_gpu,
    _signed_walker,
    model,
)
from trot.gmps import dense_engine, grouped_gemm
from trot.meas.mps import fused_measurement, szsz_fns
from trot.walkers import _qr as qr_with_det


def _steps(model, trial_kind, ca, cb, randoms):
    """The dense CPMC step of these walkers with the HS sweep and without (weight floor 1e-8) on a fresh plan (nothing
    traced with other flags is reused), and the overlaps."""
    _, kernels, data = _dense_kernels(model, CHI_TRUNC, trial_kind)
    step = jax.jit(kernels.step_batch, static_argnums=(3,))
    return dict(overlaps=jax.jit(kernels.overlaps)(ca, cb, data),
                steps=[step(ca, cb, randoms, sweep, data, 1e-8) for sweep in (True, False)])


def _measurement(model, trial_kind, ca, cb):
    """The MPO local energies, szsz and the fused measurement (energies and szsz from one conversion) of these
    walkers on a fresh plan."""
    _, ctx, _, _ = _signed_walker(model, "sector", trial_kind)
    data = ctx.data()
    return dict(energies=jax.jit(ctx.kernels.energies)(ca, cb, data), szsz=jax.jit(szsz_fns(ctx).batch)(ca, cb, data),
                fused=jax.jit(fused_measurement(ctx, ("szsz",), data))(ca, cb, data))


def _walkers(model):
    ca, cb = _batch(model)
    return ca, cb, jax.random.uniform(jax.random.PRNGKey(5), (len(ca), L))


def _require_grouped():
    """The grouped handlers run only on a GPU with the library built on or after 2026-11-19."""
    if jax.default_backend() != "gpu" or not grouped_gemm.cublas_available():
        pytest.skip("the grouped cuBLAS handlers need a GPU and the library (sbatch trot/gmps/cublas_ext/build.sh)")
    grouped_gemm._register_ffi()
    if "grouped" not in grouped_gemm._FFI:
        pytest.skip(f"{grouped_gemm.CUBLAS_LIB} has no grouped handlers: rebuild it (cublas_ext/build.sh)")


# ============================================================================
# TROT_FIELD_COMPACT: the field sweep on sector-relative environments
# ============================================================================

COMPACT_CASES = [("sz", "pair"), ("sz", "number"), ("number", "pair"), ("sd", "pair")]


def test_compact_tables_describe_the_layout(model, monkeypatch):
    """compact_tables: per site the forward TrialSpec with every sector's input from column 0 and the bond's widest
    sector as its columns, the compact columns of every (sector, state) within its target's width; per bond each key's
    start and width as the layout's sectors give them."""
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    _, kernels, _ = _dense_kernels(model, CHI_TRUNC, "sz")
    layout = kernels.overlap_plan.layout
    sites, bonds = dense_engine.compact_tables(layout)
    assert dense_engine.compact_tables(layout)[0] is sites  # made once per layout
    specs = grouped_gemm.layout_specs(layout, "forward")
    widest = [max(stop - start for _, start, stop in sectors) for sectors in layout.sectors]
    for i, (cs, spec, site) in enumerate(zip(sites, specs, layout.sites)):
        assert cs.w_in == widest[i] and cs.w_out == widest[i + 1]
        assert cs.spec.start == (0,) * len(spec.N) and cs.spec.in_cols == widest[i]
        assert cs.spec._replace(start=spec.start, in_cols=spec.in_cols) == spec
        assert cs.columns.shape == (len(spec.N) + 1, 4 * widest[i + 1]) and np.all(cs.columns[-1] == -1)
        for s, (_, _, cols) in enumerate(site.forward):
            for p, _, offset, width in cols:
                np.testing.assert_array_equal(cs.columns[s, p * cs.w_out:p * cs.w_out + width],
                                              offset + np.arange(width))
                assert np.all(cs.columns[s, p * cs.w_out + width:(p + 1) * cs.w_out] == -1)
    for (lo, start, width), sectors in zip(bonds, layout.sectors):
        for key, first, stop in sectors:
            assert start[key - lo] == first and width[key - lo] == stop - first
        assert int(width.sum()) == sum(stop - first for _, first, stop in sectors)


@pytest.mark.parametrize("trial_kind, labels", COMPACT_CASES, ids=[f"{t}-{k}" for t, k in COMPACT_CASES])
def test_compact_field_sweep_gives_the_dense_steps(model, monkeypatch, trial_kind, labels):
    """With TROT_PROP_GEMM=cublas the compact field sweep gives the dense sweep's step: walkers after the fields,
    overlaps before and after, weight factors and nodes (the same products and sums without the zeros: rounding
    only), with pair keys and number keys, for the rotated trial (N labels) and a determinant trial."""
    _require_cublas_on_gpu()
    monkeypatch.setattr(dense_engine, "PROP_GEMM", "cublas")
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", labels)
    ca, cb, randoms = _walkers(model)
    monkeypatch.setattr(dense_engine, "FIELD_COMPACT", False)
    want = _steps(model, trial_kind, ca, cb, randoms)
    monkeypatch.setattr(dense_engine, "FIELD_COMPACT", True)
    got = _steps(model, trial_kind, ca, cb, randoms)
    _assert_trees_close(got, want, rtol=1e-10)
    assert np.all(np.isfinite(np.asarray(got["steps"][0][3])))  # the overlaps after the fields


def test_compact_field_sweep_needs_the_cublas_products(model, monkeypatch):
    """TROT_FIELD_COMPACT applies to TROT_PROP_GEMM=cublas only: with grouped the sweep is the grouped one, whatever
    the flag (the same steps with it on and off)."""
    monkeypatch.setattr(dense_engine, "PROP_GEMM", "grouped")
    ca, cb, randoms = _walkers(model)
    monkeypatch.setattr(dense_engine, "FIELD_COMPACT", False)
    want = _steps(model, "sz", ca, cb, randoms)
    monkeypatch.setattr(dense_engine, "FIELD_COMPACT", True)
    _assert_trees_close(_steps(model, "sz", ca, cb, randoms), want, rtol=1e-14)


# ============================================================================
# TROT_SZSZ_FILL=0: szsz without the transfers' zero fills
# ============================================================================

FILL_CASES = [("sz", "blocked", "split"), ("sz", "blocked", "kron"), ("sz", "cublas", "split"),
              ("sd", "blocked", "split")]


@pytest.mark.parametrize("trial_kind, trial_gemm, contract", FILL_CASES, ids=["-".join(c) for c in FILL_CASES])
def test_szsz_without_the_fills_gives_the_filled_values(model, monkeypatch, trial_kind, trial_gemm, contract):
    """With the walker GEMMs on label blocks, szsz_gemm without the zero fills (its reads masked to the rows' sectors)
    gives the filled szsz and the fused measurement; the energies are unchanged (the energy sweep does not use the
    flag). Off the GPU an unmasked unwritten entry is NaN."""
    if trial_gemm == "cublas":
        _require_cublas_on_gpu()
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", trial_gemm)
    monkeypatch.setattr(grouped_gemm, "CONTRACT", contract)
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    ca, cb, _ = _walkers(model)
    monkeypatch.setattr(dense_engine, "SZSZ_FILL", True)
    want = _measurement(model, trial_kind, ca, cb)
    monkeypatch.setattr(dense_engine, "SZSZ_FILL", False)
    got = _measurement(model, trial_kind, ca, cb)
    for key in want:
        assert np.all(np.isfinite(np.asarray(jax.tree_util.tree_leaves(got[key])[0])))
    _assert_trees_close(got, want, rtol=1e-12)


def test_sector_mask_keeps_each_rows_sector(model, monkeypatch):
    """_sector_mask keeps row (a, b)'s entries in the trial sector of its key n_a stride + n_b and zeroes the rest, rows
    (a, b) or (b, a), with or without a member axis; NaN outside the sectors does not get through."""
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    plan, _, _, layout = _signed_walker(model, "sector", "sz")
    labelled = dense_engine.dense_converter(plan, labelled=True)
    ca, cb = _batch(model)
    *_, labels = labelled(qr_with_det(jnp.asarray(ca[0]))[0], qr_with_det(jnp.asarray(cb[0]))[0])
    labels = dense_engine.keyed_labels(labels, layout)
    bond = L // 2
    keys = np.asarray(dense_engine.row_keys(labels, bond))
    columns = dense_engine.column_keys(layout, bond)
    Da, Db = keys.shape
    x = np.full((Da, Db, 3, len(columns)), np.nan)
    inside = keys[:, :, None] == columns[None, None, :]
    x[np.broadcast_to(inside[:, :, None, :], x.shape)] = 1.0
    got = np.asarray(dense_engine._sector_mask(jnp.asarray(x), labels, layout, bond))
    np.testing.assert_array_equal(got, np.broadcast_to(np.where(inside[:, :, None, :], 1.0, 0.0), x.shape))
    got = np.asarray(dense_engine._sector_mask(jnp.asarray(x[:, :, 0].transpose(1, 0, 2)), labels, layout, bond,
                                               transposed=True))
    np.testing.assert_array_equal(got, np.where(inside, 1.0, 0.0).transpose(1, 0, 2))
    assert inside.any() and not inside.all()


# ============================================================================
# TROT_CUBLAS_GROUPED: the grouped handlers in the dense kernels
# ============================================================================

def test_grouped_cublas_gives_the_per_sector_values(model, monkeypatch):
    """With TROT_TRIAL_GEMM=cublas and TROT_PROP_GEMM=cublas the grouped handlers give the per-sector handlers'
    overlaps, steps (fields on and off), energies, szsz and fused measurement (cuBLAS's rounding only)."""
    _require_grouped()
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", "cublas")
    monkeypatch.setattr(dense_engine, "PROP_GEMM", "cublas")
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    ca, cb, randoms = _walkers(model)
    monkeypatch.setattr(grouped_gemm, "CUBLAS_GROUPED", False)
    want = _steps(model, "sz", ca, cb, randoms) | _measurement(model, "sz", ca, cb)
    monkeypatch.setattr(grouped_gemm, "CUBLAS_GROUPED", True)
    got = _steps(model, "sz", ca, cb, randoms) | _measurement(model, "sz", ca, cb)
    _assert_trees_close(got, want, rtol=1e-10)


# ============================================================================
# All three together
# ============================================================================

def test_all_speedups_together_give_the_plain_values(model, monkeypatch):
    """TROT_FIELD_COMPACT=1, TROT_SZSZ_FILL=0 and (on a GPU with the rebuilt library) TROT_CUBLAS_GROUPED=1 at once,
    with TROT_TRIAL_GEMM=cublas, TROT_PROP_GEMM=cublas and pair keys, give the values with all three off."""
    _require_cublas_on_gpu()
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", "cublas")
    monkeypatch.setattr(dense_engine, "PROP_GEMM", "cublas")
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    grouped = jax.default_backend() == "gpu"
    if grouped:
        grouped_gemm._register_ffi()
        grouped = "grouped" in grouped_gemm._FFI
    ca, cb, randoms = _walkers(model)
    values = {}
    for on in (False, True):
        monkeypatch.setattr(dense_engine, "FIELD_COMPACT", on)
        monkeypatch.setattr(dense_engine, "SZSZ_FILL", not on)
        monkeypatch.setattr(grouped_gemm, "CUBLAS_GROUPED", on and grouped)
        values[on] = _steps(model, "sz", ca, cb, randoms) | _measurement(model, "sz", ca, cb)
    _assert_trees_close(values[True], values[False], rtol=1e-10)


# ============================================================================
# TROT_SZSZ_BARRIER: szsz_gemm with a barrier after every site step
# ============================================================================

BARRIER_CASES = [("sz", "blocked", False), ("sz", "blocked", True), ("number", "blocked", False),
                 ("sd", "blocked", False), ("number", "cublas", False)]


@pytest.mark.parametrize("trial_kind, trial_gemm, fill", BARRIER_CASES,
                         ids=[f"{k}-{g}-{'fill' if f else 'nofill'}" for k, g, f in BARRIER_CASES])
def test_szsz_barrier_gives_the_same_measurement(model, monkeypatch, trial_kind, trial_gemm, fill):
    """TROT_SZSZ_BARRIER=1 (szsz_gemm's site steps each ending in an optimization barrier, only the right sweep's Rsz
    through the middle barrier) gives the szsz and the fused measurement without it: the same contractions in the same
    order, for (N_up, N_dn), N (the rotated trial's labels) and determinant trials, without the zero fills (the default)
    and with them. The energies do not use the flag."""
    if trial_gemm == "cublas":
        _require_cublas_on_gpu()
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", trial_gemm)
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    monkeypatch.setattr(dense_engine, "SZSZ_FILL", fill)
    ca, cb, _ = _walkers(model)
    monkeypatch.setattr(dense_engine, "SZSZ_BARRIER", False)
    want = _measurement(model, trial_kind, ca, cb)
    monkeypatch.setattr(dense_engine, "SZSZ_BARRIER", True)
    got = _measurement(model, trial_kind, ca, cb)
    szsz = np.asarray(jax.tree_util.tree_leaves(want["szsz"])[0])
    assert np.abs(szsz).max() > 1e-3  # not a vacuous comparison
    for key in got:
        assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree_util.tree_leaves(got[key]))
    _assert_trees_close(got, want, rtol=1e-12)


@pytest.mark.parametrize("layout", ["sector", "dense"])
@pytest.mark.parametrize("group", [1, 2, L])
def test_szsz_barrier_with_the_stacks_in_groups(model, monkeypatch, layout, group):
    """With the barrier, szsz_gemm moving its stacks in groups (_move_members: group 1 all lax.map, 2 a remainder alone,
    a group and a group with a remainder; L all at once) gives the values without it, the trial in sector blocks or as
    full matrices."""
    _, ctx, convert, trial_layout = _signed_walker(model, layout, "sz")
    ca, cb = _batch(model)
    qa, _ = ctx.kernels.batch_qr(jnp.asarray(ca))
    qb, _ = ctx.kernels.batch_qr(jnp.asarray(cb))
    trial = ctx.data().trial

    def matrices(on):
        monkeypatch.setattr(dense_engine, "SZSZ_BARRIER", on)

        def one(a, b):  # a new function each time: traced with this flag
            alpha, beta, signs, _ = convert(a, b)
            return dense_engine.szsz_gemm(alpha, beta, signs, trial, trial_layout, group=group)
        return np.asarray(jax.jit(jax.vmap(one))(qa, qb))

    want = matrices(False)
    assert np.abs(want).max() > 1e-3
    np.testing.assert_allclose(matrices(True), want, rtol=1e-12, atol=1e-14 * np.abs(want).max())


@pytest.mark.parametrize("n", [1, 2, 3])
def test_barrier_map_from_data_equals_lax_map(n):
    """_map_from_data (TROT_SZSZ_BARRIER's map in _move_members: the first item outside the loop, broadcast into the
    output buffer) gives lax.map's result for 1, 2 and 3 items, plain and under vmap."""
    rng = np.random.default_rng(3)
    xs = jnp.asarray(rng.standard_normal((n, 3, 4, 2, 5)))
    M = jnp.asarray(rng.standard_normal((5, 6)))

    def f(x):  # a shape-changing transfer, as the stack moves are
        return jnp.tanh(x[:2]) @ M

    np.testing.assert_allclose(np.asarray(jax.jit(lambda x: dense_engine._map_from_data(f, x))(xs)),
                               np.asarray(jax.lax.map(f, xs)), rtol=1e-13, atol=1e-15)
    batch = jnp.stack([xs, 2 * xs])
    np.testing.assert_allclose(np.asarray(jax.jit(jax.vmap(lambda x: dense_engine._map_from_data(f, x)))(batch)),
                               np.asarray(jax.vmap(lambda x: jax.lax.map(f, x))(batch)), rtol=1e-13, atol=1e-15)
