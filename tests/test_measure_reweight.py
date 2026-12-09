"""The reweighted mixed estimator of the MPS block (trot.prop.mps_cpmc, TROT_MEASURE_REWEIGHT, 2026-11-30).

The walk samples with its own overlaps (the walker plan's bond) as importance function; the trial's mixed estimator
needs the trial's overlaps, so the block also gives E_rw = sum w r E_L / sum w r, r = <T|W>_m / <T|W>_w, with <T|W>_m
the measurement's own denominator (no extra conversion). Checked here:

- the measurements return those overlaps, equal to kernels.overlaps at the measurement plan's bond, without changing
  the energies or observables: the fused sector measurement (blocked / two_point, real / complex), the fused dense one
  (MPO energy + szsz, also in the TROT_MEASURE_PRECISION modes) and Kernels.energies_overlaps (sector and dense);
- reweighted_scalars' formula (outliers, NaN energies, dead walkers, a sign flip, a complex run);
- one block with a truncating walker bond and an exact measurement bond against enumeration: the reweighted values
  are sum w r E_L / sum w r with the exact overlaps and energies, the plain energy, weights, walkers and szsz are those
  of TROT_MEASURE_REWEIGHT=0 (whose block has no reweighted scalars);
- a run: run_qmc's block_diagnostics, its printed lines, trot.driver.reweighted_energy_analysis and the JSONL block log
  (trot.gmps.driver.make_block_logger);
- reweighting = the walk at the measurement's bond (trot/gmps/check_reweight_equivalence.py): every HS path of one
  step through the engine's kernels; without the constraint the reweighted chi_w walk is the bond-m walk path by path
  (and the exact Trotter projection at an exact m), with it only the killed paths differ.

    python -m pytest tests/test_measure_reweight.py
"""

from trot import config

config.configure_once()

import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.helpers import hubbard_fock as hf
from tests.test_mps_cpmc import U, _determinant, _noisy_trial, _params, lattice_model  # noqa: F401  (fixture)
from tests.test_mps_engine import _batch, _signed_walker, model  # noqa: F401  (model: the lattices' fixture)
from tests.test_mps_fused import NAMES, _ham, _model, _plan, _trial, _walkers
from trot import driver as trot_driver
from trot.gmps import dense_engine, engine
from trot.gmps.driver import make_block_logger, make_mps_cpmc_ops, prepare_mps_cpmc, run_prepared
from trot.meas import mps as meas_mps
from trot.meas.mps import EntanglementSpec, TwoPointSpec, fused_measurement, make_mps_meas_ops_hubbard
from trot.prop import mps_cpmc


def _stack(walkers):
    return tuple(jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))


# ============================================================================
# The measurements' overlaps
# ============================================================================

@pytest.mark.parametrize("kernel", ["blocked", "two_point"])
@pytest.mark.parametrize("kind", ["complex", "real"])
def test_fused_sector_measurement_gives_the_kernels_overlaps(kernel, kind):
    """overlaps=True: (energies, overlaps, *observables), the overlaps those of kernels.overlaps (det R and the gauges
    included: half the walkers are not orthonormal), everything else as without them; also in chunks and through
    Kernels.energies_overlaps."""
    h1, u = _model(kind)
    ham = _ham(h1, u)
    trial = _trial(kind, 4)
    ops = make_mps_meas_ops_hubbard(_plan(trial), energy_kernel=kernel,
                                    two_point=TwoPointSpec(("one_body", "spsm"), 0), entanglement=EntanglementSpec((2, 3)))
    ctx = ops.build_meas_ctx(ham, trial).measurement
    data = ctx.data()
    ca, cb = _stack(_walkers(kind, np.random.default_rng(5), n=4))
    want = np.asarray(ctx.kernels.overlaps(ca, cb, data))
    assert np.abs(want).min() > 1e-8

    plain = meas_mps.fused_measurement(ctx, NAMES, data)(ca, cb, data)
    fused = meas_mps.fused_measurement(ctx, NAMES, data, overlaps=True)
    got = fused(ca, cb, data)
    assert len(got) == len(plain) + 1
    np.testing.assert_allclose(np.asarray(got[1]), want, rtol=1e-10)
    for value, expected in zip((got[0],) + tuple(got[2:]), plain):
        np.testing.assert_allclose(np.asarray(value), np.asarray(expected), rtol=0, atol=1e-12)
    for a, b in zip(fused.chunked(ca, cb, data, 2), got):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-12)

    energies, overlaps = ctx.kernels.energies_overlaps(ca, cb, data)
    np.testing.assert_allclose(np.asarray(energies), np.asarray(ctx.kernels.energies(ca, cb, data)), rtol=0,
                               atol=1e-12)
    np.testing.assert_allclose(np.asarray(overlaps), want, rtol=1e-10)


@pytest.mark.parametrize("layout", ["sector", "dense"])
@pytest.mark.parametrize("trial_kind", ["sz", "number", "sd"])
def test_dense_measurement_gives_the_kernels_overlaps(model, layout, trial_kind):
    """A dense plan with the MPO energy: Kernels.energies_overlaps, and the fused measurement (MPO energy + szsz) with
    overlaps=True, give kernels.overlaps' values next to the unchanged energies and szsz (non-orthonormal walkers among
    them: det R and the conversion's gauge)."""
    _, ctx, _, _ = _signed_walker(model, layout, trial_kind)
    data = ctx.data()
    ca, cb = (jnp.asarray(x) for x in _batch(model, n=4))
    want = np.asarray(ctx.kernels.overlaps(ca, cb, data))
    assert np.abs(want).min() > 1e-10

    energies, overlaps = ctx.kernels.energies_overlaps(ca, cb, data)
    np.testing.assert_allclose(np.asarray(energies), np.asarray(ctx.kernels.energies(ca, cb, data)), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(overlaps), want, rtol=1e-10)

    plain = fused_measurement(ctx, ("szsz",), data)
    fused = fused_measurement(ctx, ("szsz",), data, overlaps=True)
    if layout == "sector":
        assert fused is not None and plain is not None
    if fused is None:
        return
    e0, s0 = plain(ca, cb, data)
    e, ov, s = fused(ca, cb, data)
    np.testing.assert_allclose(np.asarray(ov), want, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(e), np.asarray(e0), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(s), np.asarray(s0), rtol=0, atol=1e-13)
    for a, b in zip(jax.jit(lambda x, y, d: fused.chunked(x, y, d, 2))(ca, cb, data), (e, ov, s)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("precision, check", [("f32", ""), ("f64", "f32")], ids=["f32", "check-f32"])
def test_dense_measurement_overlaps_in_the_precision_modes(model, monkeypatch, precision, check):
    """TROT_MEASURE_PRECISION=f32: the overlaps (float32 contraction, float64 prefactor) to float32's accuracy;
    TROT_MEASURE_PRECISION_CHECK=f32: the float64 values, overlaps included, and the report still runs."""
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", "blocked")
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    monkeypatch.setattr(meas_mps, "_PRECISION_SEEN", {})
    monkeypatch.setenv("TROT_MEASURE_PRECISION", "f64")
    monkeypatch.setenv("TROT_MEASURE_PRECISION_CHECK", "")
    _, ctx, _, _ = _signed_walker(model, "sector", "number")
    data = ctx.data()
    ca, cb = (jnp.asarray(x) for x in _batch(model, n=4))
    want = np.asarray(ctx.kernels.overlaps(ca, cb, data))
    e64, s64 = (np.asarray(x) for x in fused_measurement(ctx, ("szsz",), data)(ca, cb, data))

    monkeypatch.setenv("TROT_MEASURE_PRECISION", precision)
    monkeypatch.setenv("TROT_MEASURE_PRECISION_CHECK", check)
    monkeypatch.setattr(meas_mps, "PRECISION_EVERY", 4)
    fused = fused_measurement(ctx, ("szsz",), data, overlaps=True)
    assert fused.prepare is not None
    e, ov, s = (np.asarray(x) for x in jax.jit(fused)(ca, cb, data))
    jax.effects_barrier()
    rtol = 1e-4 if precision == "f32" else 1e-12
    assert e.dtype == ov.dtype == s.dtype == np.float64
    np.testing.assert_allclose(ov, want, rtol=rtol)
    np.testing.assert_allclose(e, e64, rtol=rtol)
    np.testing.assert_allclose(s, s64, rtol=0, atol=rtol * np.abs(s64).max())


# ============================================================================
# The estimator
# ============================================================================

def test_reweighted_scalars_formula():
    """Walker 2: a NaN energy (weight 0, not finite r); 3: an outlier (counts with e_ref); 4: r < 0 (a flip);
    5: dead (weight 0, walk overlap 0)."""
    e = jnp.asarray([-1.0, -2.0, np.nan, -40.0, -5.0, -6.0])
    replaced = jnp.asarray([False, False, True, True, False, False])
    weights = jnp.asarray([1.0, 0.5, 0.0, 2.0, 1.5, 0.0])
    walk = jnp.asarray([1.0, 2.0, 1.0, 0.5, 1.0, 0.0])
    measured = jnp.asarray([2.0, 3.0, np.nan, 1.5, -0.5, 1.0])
    e_ref, e_block = -3.0, -2.5
    out = {k: float(v) for k, v in mps_cpmc.reweighted_scalars(e, replaced, weights, e_ref, e_block, measured,
                                                                  walk).items()}
    assert set(out) == set(mps_cpmc.REWEIGHT_KEYS)
    wr = np.array([1.0 * 2.0, 0.5 * 1.5, 2.0 * 3.0, 1.5 * -0.5])  # the live walkers 0, 1, 3, 4
    E = np.array([-1.0, -2.0, e_ref, -5.0])
    assert out["energy_rw"] == pytest.approx(np.sum(wr * E) / np.sum(wr), rel=1e-14)
    assert out["weight_rw"] == pytest.approx(np.sum(wr), rel=1e-14)
    assert out["energy_rw_shift"] == pytest.approx(out["energy_rw"] - e_block, rel=1e-14)
    assert out["rw_mean"] == pytest.approx(np.sum(wr) / 5.0, rel=1e-14)
    assert out["rw_ess"] == pytest.approx(np.sum(np.abs(wr)) ** 2 / np.sum(wr ** 2), rel=1e-14)
    assert out["rw_flips"] == 1.0

    # a complex run: Re sum w r E_L / Re sum w r
    e = jnp.asarray([-1.0 + 0.2j, -2.0 - 0.1j, -3.0 + 0.3j])
    walk = jnp.asarray([1.0 + 0.0j, 1.0 + 0.5j, 0.5 - 0.2j])
    measured = jnp.asarray([1.0 + 0.1j, 2.0 - 0.3j, 0.7 + 0.1j])
    weights = jnp.asarray([1.0, 0.7, 1.3])
    replaced = jnp.asarray([False, False, False])
    out = mps_cpmc.reweighted_scalars(e, replaced, weights, -2.0, -1.9, measured, walk)
    wr = np.asarray(weights) * np.asarray(measured) / np.asarray(walk)
    assert float(out["energy_rw"]) == pytest.approx(np.real(np.sum(wr * np.asarray(e))) / np.real(np.sum(wr)),
                                                    rel=1e-14)
    assert float(out["weight_rw"]) == pytest.approx(np.real(np.sum(wr)), rel=1e-14)
    assert float(out["rw_flips"]) == 0.0


VARIANTS = {
    "sector": dict(walker_channel_chi=2),
    "dense-mpo": dict(walker_channel_chi=4, energy_kernel="mpo", walker_conversion="dense"),
}


def test_reweighted_nonfinite_imaginary_energy():
    # Walker 1 has a finite real energy. Walker 2 is an explicit outlier replacement.
    energy = jnp.array([-2 + 1j, complex(-3, np.nan), complex(-100, np.inf), 11 + 0j])
    overlaps = jnp.array([1., 1., 1., 0.])
    out = mps_cpmc.reweighted_scalars(energy, jnp.array([False, False, True, False]),
                                      jnp.ones(4), -4., -3., jnp.array([1 + 1j, 2., 3., 1.]), overlaps)
    assert float(out["energy_rw_numerator"]) == -15.  # Re[(1+i)(-2+i)] + 3*(-4)
    assert float(out["weight_rw"]) == 4.
    assert float(out["energy_rw"]) == -3.75
    assert float(out["rw_invalid"]) == 2.


def test_reweighted_signed_block_sums():
    def block(e, r):
        return mps_cpmc.reweighted_scalars(jnp.array(e), jnp.zeros(2, bool), jnp.ones(2),
                                          -5., -3., jnp.array(r), jnp.ones(2))

    cancelled = block([-2., -4.], [1., -1.])  # numerator +2 with signed denominator zero
    regular = block([-3., -3.], [1., 1.])     # numerator -6 with denominator 2
    assert float(cancelled["energy_rw_numerator"]) == 2. and float(cancelled["weight_rw"]) == 0.
    combined = {k: np.array([cancelled[k], regular[k], regular[k], regular[k]]) for k in cancelled}
    for method in ("gamma", "blocking"):
        out = trot_driver.reweighted_energy_analysis(combined, error_method=method)
        assert out["mean"] == pytest.approx(-16 / 6)
        assert out["shift"] == pytest.approx(2 / 6)

    # Legacy nonzero denominators reconstruct the estimate. A lost numerator or a zero total is explicit.
    legacy = {k: v for k, v in combined.items() if not k.endswith("_numerator")}
    unavailable = trot_driver.reweighted_energy_analysis(legacy, error_method="gamma")
    assert not unavailable["reliable"] and "legacy" in unavailable["warning"] and np.isnan(unavailable["mean"])
    out = trot_driver.reweighted_energy_analysis({k: v[1:] for k, v in legacy.items()}, error_method="gamma")
    assert out["mean"] == -3.
    unavailable = trot_driver.reweighted_energy_analysis({k: v[:1] for k, v in combined.items()}, error_method="gamma")
    assert np.isnan(unavailable["mean"]) and "denominator" in unavailable["warning"]


def test_tolerance_screen_runs_the_paired_block(lattice_model, tmp_path, monkeypatch):
    from trot.gmps.bench_mps_cpmc import check_occupation_tolerance

    m = lattice_model
    monkeypatch.setattr(mps_cpmc, "MEASURE_REWEIGHT", True)
    params = _params(orbital_plan="adaptive", occupation_tolerance=1e-10, n_walkers=2, dt=0.005,
                     walker_channel_chi=4, measure_channel_chi=16, energy_kernel="two_point")
    spec = TwoPointSpec(("one_body",), engine.hopping_range(m.h1))
    run = prepare_mps_cpmc(sys=m.sys, params=params, ham_data=m.ham, trial=m.trial, two_point=spec, verbose=False)
    # Adjacent cutoffs keep the same conversion circuit on this small lattice.
    args = SimpleNamespace(check_occupation_tolerance=np.nextafter(1e-10, 1.), steps=2, trial_file=None,
                           observables=("spin_density", "one_body"), out=tmp_path / "check.jsonl")
    assert check_occupation_tolerance(args, run, SimpleNamespace(htrial=None), spec, None)
    rows = [json.loads(line) for line in args.out.read_text().splitlines()]
    assert [r["check"] for r in rows] == ["occupation_tolerance", "propagation", "occupation_tolerance",
                                         "block_measurement"]
    assert rows[1]["half_steps"] == 2 * args.steps
    assert all(r["passed"] for r in rows)
    assert set(rows[-1]["max_abs_error"]) == {"energy", "energy_rw", "spin_density", "one_body"}


@pytest.mark.parametrize("names", [(), ("szsz",)], ids=["energy", "szsz"])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_block_reweights_with_the_exact_overlaps(lattice_model, monkeypatch, variant, names):
    """A walk at a truncating bond (sector 2 / dense 4), measured at bond 64 (exact on 6 sites): the block's
    reweighted values are those of the enumerated overlaps and local energies of its walkers, r varies between
    walkers, and the plain energy, weight, szsz and the next walkers are TROT_MEASURE_REWEIGHT=0's, whose block has
    only energy and weight. The sector variant measures through the fused sector measurement (szsz) or
    energies_overlaps (energy only), the dense one through the fused dense measurement or the dense kernels'."""
    m = lattice_model
    trial = _noisy_trial(m.trial, m.nelec, seed=5)
    params = _params(measure_channel_chi=64, n_prop_steps=2, **VARIANTS[variant])
    ops = make_mps_cpmc_ops(m.ham, trial, m.sys, params)
    ctx = ops.meas_ops.build_meas_ctx(m.ham, trial)
    measure = ctx.measurement
    assert measure is not ctx
    rng = np.random.default_rng(3)
    walkers = [
        (hf.nonorthonormal(a, rng), hf.nonorthonormal(b, rng))
        for a, b in hf.random_field_walkers(
            m.h1, U, 0.1, *_determinant("uhf", m.h1, m.nelec), n=params.n_walkers, steps=40, seed=3
        )
    ]
    state = ops.prop_ops.init_prop_state(sys=m.sys, ham_data=m.ham, trial_ops=ops.trial_ops, trial_data=trial,
                                         meas_ops=ops.meas_ops, params=params, meas_ctx=ctx,
                                         initial_walkers=_stack(walkers))
    prop_ctx = ops.prop_ops.build_prop_ctx(m.ham, None, params)
    kwargs = dict(sys=m.sys, params=params, ham_data=m.ham, trial_data=trial, trial_ops=ops.trial_ops,
                  meas_ops=ops.meas_ops, meas_ctx=ctx, prop_ops=ops.prop_ops, prop_ctx=prop_ctx)

    def block(reweight):  # a fresh trace: MEASURE_REWEIGHT is read when the block is traced
        monkeypatch.setattr(mps_cpmc, "MEASURE_REWEIGHT", reweight)
        new, obs = jax.jit(lambda s: mps_cpmc.block(s, observable_names=names, **kwargs))(state)
        return jax.block_until_ready(new), obs

    plain_state, plain = block(False)
    new, obs = block(True)
    assert set(plain.scalars) == {"energy", "weight"}
    assert set(obs.scalars) == {"energy", "weight", *mps_cpmc.REWEIGHT_KEYS}
    for key in ("energy", "weight"):
        np.testing.assert_allclose(float(obs.scalars[key]), float(plain.scalars[key]), rtol=1e-12)
    for name in names:
        np.testing.assert_allclose(np.asarray(obs.observables[name]), np.asarray(plain.observables[name]),
                                   rtol=1e-12, atol=1e-14)
    for a, b in zip((*new.walkers, new.weights, new.overlaps),
                    (*plain_state.walkers, plain_state.weights, plain_state.overlaps)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-14)

    # the walkers as the block measured them, measured by enumeration
    half, data = engine.make_half_step(ctx.kernels, params, 1), ctx.data(prop_ctx)
    moved = jax.lax.scan(lambda s, i: (half(s, i, data), None), state, jnp.arange(2 * params.n_prop_steps))[0]
    amplitudes = hf.mps_sector_amplitudes(trial.tensors, *m.nelec)
    H = hf.hubbard_sector_hamiltonian(m.h1, U, *m.nelec)
    pairs = [(np.asarray(a), np.asarray(b)) for a, b in zip(*moved.walkers)]
    w, walk = np.asarray(moved.weights), np.asarray(moved.overlaps)
    exact = np.array([hf.overlap_with_sd(amplitudes, a, b) for a, b in pairs])
    # bond 64 is exact here, up to the dense conversion's Gram-matrix polar factors (~1e-8): rtol 1e-7 below
    np.testing.assert_allclose(np.asarray(measure.kernels.overlaps(*moved.walkers, measure.data())), exact, rtol=1e-7)
    r = exact / walk
    assert np.ptp(r) > 1e-5 * np.abs(r).max(), "the walk's bond must truncate, walker by walker"
    e = np.array([hf.local_energy(amplitudes, H, a, b) for a, b in pairs])
    e_ref = float(state.e_estimate)
    e = np.where(np.abs(e - e_ref) > np.sqrt(2.0 / params.dt), e_ref, e)  # the block's outlier rule
    wr = w * r
    got = {key: float(obs.scalars[key]) for key in mps_cpmc.REWEIGHT_KEYS}
    assert got["energy_rw"] == pytest.approx(np.sum(wr * e) / np.sum(wr), rel=1e-7)
    assert got["weight_rw"] == pytest.approx(np.sum(wr), rel=1e-7)
    assert got["energy_rw_shift"] == pytest.approx(got["energy_rw"] - float(obs.scalars["energy"]), abs=1e-12)
    assert abs(got["energy_rw_shift"]) > 1e-9
    assert got["rw_mean"] == pytest.approx(np.sum(wr) / np.sum(w), rel=1e-7)
    assert got["rw_ess"] == pytest.approx(np.sum(np.abs(wr)) ** 2 / np.sum(wr ** 2), rel=1e-7)
    assert got["rw_flips"] == float(np.sum((w != 0) & (r <= 0)))


# ============================================================================
# A run
# ============================================================================

def test_run_reports_and_logs_the_reweighted_estimator(lattice_model, monkeypatch, tmp_path, capsys):
    """run_qmc keeps every sampling block's reweighted scalars in block_diagnostics, prints their running mean on each
    sampling line and the analysis at the end; reweighted_energy_analysis's mean is their weight_rw-weighted mean; the
    JSONL log has them for every block; with TROT_MEASURE_REWEIGHT=0 the same plain blocks and no reweighted values."""
    m = lattice_model
    trial = _noisy_trial(m.trial, m.nelec, seed=5)
    params = _params(walker_channel_chi=2, measure_channel_chi=64, n_prop_steps=2)
    run = prepare_mps_cpmc(sys=m.sys, params=params, ham_data=m.ham, trial=trial, verbose=False)
    log = tmp_path / "blocks.jsonl"
    capsys.readouterr()
    result = run_prepared(run, block_fn=make_block_logger(log, params.n_eql_blocks, "rw",
                                                          base_block_fn=mps_cpmc.block))
    out = capsys.readouterr().out
    diagnostics = {key: np.asarray(result.block_diagnostics[key]) for key in mps_cpmc.REWEIGHT_KEYS}
    assert all(v.shape == (params.n_blocks,) for v in diagnostics.values())
    analysis = trot_driver.reweighted_energy_analysis(result.block_diagnostics, error_method=result.error_method)
    e_rw, w_rw = diagnostics["energy_rw"], diagnostics["weight_rw"]
    assert analysis["n_blocks"] == params.n_blocks
    assert analysis["mean"] == pytest.approx(np.sum(w_rw * e_rw) / np.sum(w_rw), rel=1e-12)
    assert analysis["r_mean"] == pytest.approx(np.mean(diagnostics["rw_mean"]), rel=1e-12)
    assert abs(analysis["shift"]) > 1e-9
    assert "Reweighted estimator" in out and out.count("E_rw=") == params.n_blocks
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == params.n_eql_blocks + params.n_blocks
    assert all(set(mps_cpmc.REWEIGHT_KEYS) <= set(line) for line in lines)
    sampling = [line for line in lines if line["phase"] == "sampling"]
    np.testing.assert_allclose([line["energy_rw"] for line in sampling], e_rw, rtol=1e-12)

    monkeypatch.setattr(mps_cpmc, "MEASURE_REWEIGHT", False)
    off = run_prepared(prepare_mps_cpmc(sys=m.sys, params=params, ham_data=m.ham, trial=trial, verbose=False))
    assert trot_driver.reweighted_energy_analysis(off.block_diagnostics, error_method=off.error_method) is None
    assert "Reweighted estimator" not in capsys.readouterr().out
    np.testing.assert_allclose(np.asarray(off.block_energies), np.asarray(result.block_energies), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(off.block_weights), np.asarray(result.block_weights), rtol=1e-10)


# ============================================================================
# Reweighting = the walk at the measurement's bond (trot/gmps/check_reweight_equivalence.py)
# ============================================================================

@pytest.mark.parametrize("variant", ["sector", "dense-mpo"])
def test_reweighting_equals_the_walk_at_the_measurement_bond(variant):
    """Every HS path of one step of one walker (64 paths) through the engine's kernels, walk A at a truncating bond
    measured at m, walk B at bond m. The replica of make_half_step / field_sweep is the engine's (weight factor,
    stored overlap, a step with the engine's own random numbers); P w telescopes to alive 2^-L psi(phi_X) /
    psi(phi_0) (sector: also with the floor and cap); A's measurement at m is B's importance function and energy.
    Free projection: the reweighted A estimator is B's path by path, and at the exact m the exact Trotter projection,
    while the plain A estimator is not. Constrained (sector): A's free walk with B's kills is B."""
    from trot.gmps import check_reweight_equivalence as cre

    model = cre.build_model(U)
    trial = cre.build_trial(model, "noisy", 0.2, seed=5)
    phi0 = cre.start_walker(model, seed=3)
    rng = np.random.default_rng(4)
    walkers = [(hf.nonorthonormal(a, rng), hf.nonorthonormal(b, rng))
               for a, b in hf.random_field_walkers(model.h1, U, 0.1, *phi0, n=6, steps=10, seed=5)]
    sector = variant == "sector"
    chi_w, chis = (2, (4, 64)) if sector else (4, (64,))
    sides = cre.build_sides(model, trial, variant, chi_w, chis)
    res = cre.compare(sides, model, trial, dt=0.5, n_steps=1, floor=1e-8, cap=100.0, phi0=phi0,
                      check_walkers=walkers, log=lambda *_: None)
    assert res["paths"] == 64
    c = res["checks"]
    assert c["fock_enumeration_vs_trotter"] < 1e-12
    assert c["fields_vs_forced_A"] < 1e-14, "the forced randoms must pick the enumerated fields"
    assert c["exact_overlap_vs_A_walk_rel_spread"] > 1e-6, "the walk's bond must truncate"
    if sector:
        assert c["prefix_last_vs_after_A"] < 1e-12
    for case, d in c["half_step_A"].items():
        assert d["weights"] < 1e-12 and d["overlaps"] < 1e-12 and d["walkers"] < 1e-13, (case, d)
        assert d["live"] > 0
    tol = 1e-10 if sector else 1e-7  # dense conversions: Gram-matrix polar factors
    rows = {(r["m"], r["case"]): r for r in res["rows"]}
    for m in chis:
        free = rows[(m, "free")]
        k = free["checks"]
        assert k["walkers_A_vs_B"] < 1e-14
        assert k["A_measure_psi_vs_B_walk_psi"] < tol and k["A_measure_E_vs_B_measure_E"] < tol, k
        assert free["closed_form_A"] < 1e-9 and free["closed_form_B"] < 1e-9
        assert free["per_path_rw_vs_B"] < tol
        assert abs(free["diff_rw_minus_B"]) < tol
        if sector:  # bond 2: the plain estimator weighs the paths with the wrong overlaps
            assert abs(free["diff_plain_minus_B"]) > 1e-8
        if m == 64:  # exact measurement: the Trotter projection itself
            assert abs(free["E_B_minus_E_proj"]) < 10 * tol
            assert free["norm_A"] == pytest.approx(1.0, rel=10 * tol)
            assert k["A_measure_psi_vs_exact"] < tol
        if not sector:
            assert (m, "constrained") not in rows
            continue
        assert free["sumP_A"] == pytest.approx(1.0, abs=1e-9) and free["sumP_B"] == pytest.approx(1.0, abs=1e-9)
        assert free["factor_vs_engine_A"] < 1e-10 and free["factor_vs_engine_B"] < 1e-10
        con = rows[(m, "constrained")]
        assert con["closed_form_A"] < 1e-9 and con["closed_form_B"] < 1e-9
        assert con["factor_vs_engine_A"] < 1e-10 and con["factor_vs_engine_B"] < 1e-10
        assert abs(con["hybrid_minus_B"]) < tol
        if con["kept_paths_differ"] == 0:
            assert abs(con["diff_rw_minus_B"]) < tol
    assert "half_step_B" in rows[(chis[-1], "free")]["checks"]
    for case, d in rows[(chis[-1], "free")]["checks"]["half_step_B"].items():
        assert d["weights"] < 1e-12 and d["overlaps"] < 1e-12 and d["walkers"] < 1e-13, (case, d)
