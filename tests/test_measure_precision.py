"""TROT_MEASURE_PRECISION (2026-11-23, experimental): the dense plans' fused measurement (MPO energy and szsz) with
the trial contractions in float32 (trot.meas.mps.fused_measurement), on test_mps_engine.py's lattices (an L=8 chain
and 2x4 lattices, (N_up, N_dn) = (4, 4)):

- the modes and their parsing (measure_precision), the Triton kernels' dot precision per dtype and mode
  (grouped_gemm.dot_precision, dot_precision_mode);
- "f32" gives the float64 values to float32's accuracy, and not exactly (it ran in float32), with the XLA path and
  the Triton kernels (TROT_TRIAL_GEMM dense / blocked; cublas falls back to Triton for float32), for (N_up, N_dn) and N
  labels; every GEMM and kernel of the float32 measurement has float32 operands (no silent float64 promotion);
- TROT_MEASURE_PRECISION_CHECK returns the float64 values and prints a "[precision MODE]" line;
- on a GPU also "tf32x3" (about float32's accuracy) and "tf32" (TF32: ~1e-3 relative).
Off the GPU the Triton kernels run in the Pallas interpreter (float32 IEEE dots).

    python -m pytest tests/test_measure_precision.py
"""

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from tests.test_mps_engine import (  # noqa: F401  (model: the module-scoped fixture of the lattices)
    _batch,
    _require_cublas_on_gpu,
    _signed_walker,
    model,
)
from trot.gmps import dense_engine, grouped_gemm
from trot.meas import mps as meas_mps
from trot.meas.mps import fused_measurement


def _measure(model, monkeypatch, trial_kind, precision="f64", check=""):
    """(energies, szsz) of the fused measurement on a fresh plan with these environment settings."""
    monkeypatch.setenv("TROT_MEASURE_PRECISION", precision)
    monkeypatch.setenv("TROT_MEASURE_PRECISION_CHECK", check)
    _, ctx, _, _ = _signed_walker(model, "sector", trial_kind)
    data = ctx.data()
    ca, cb = _batch(model)
    fused = fused_measurement(ctx, ("szsz",), data)
    out = jax.jit(fused)(ca, cb, data)
    jax.effects_barrier()  # TROT_MEASURE_PRECISION_CHECK's callbacks done
    return tuple(np.asarray(x) for x in out), fused, ctx, (ca, cb, data)


def _gpu_only():
    if jax.default_backend() != "gpu":
        pytest.skip("TF32 dots need a GPU (XLA's CPU backend has no TF32)")


# ============================================================================
# The settings
# ============================================================================

def test_measure_precision_reads_and_checks_the_environment(monkeypatch):
    monkeypatch.delenv("TROT_MEASURE_PRECISION", raising=False)
    monkeypatch.delenv("TROT_MEASURE_PRECISION_CHECK", raising=False)
    assert meas_mps.measure_precision() == ("f64", ())
    monkeypatch.setenv("TROT_MEASURE_PRECISION", "tf32x3")
    assert meas_mps.measure_precision() == ("tf32x3", ())
    monkeypatch.setenv("TROT_MEASURE_PRECISION", "f64")
    monkeypatch.setenv("TROT_MEASURE_PRECISION_CHECK", "f32+tf32x3 tf32,f64")
    assert meas_mps.measure_precision() == ("f64", ("f32", "tf32x3", "tf32"))
    monkeypatch.setenv("TROT_MEASURE_PRECISION", "f32")
    with pytest.raises(ValueError, match="compares with float64"):
        meas_mps.measure_precision()
    monkeypatch.setenv("TROT_MEASURE_PRECISION_CHECK", "")
    monkeypatch.setenv("TROT_MEASURE_PRECISION", "bf16")
    with pytest.raises(ValueError, match="not one of"):
        meas_mps.measure_precision()


def test_dot_precision_by_dtype_and_mode():
    """float64 dots take no precision (the kernels' lowering as before); float32 ones the mode's."""
    assert grouped_gemm.dot_precision(jnp.float64) is None
    assert grouped_gemm.dot_precision(jnp.float32) == lax.Precision.HIGHEST
    with grouped_gemm.dot_precision_mode("tf32x3"):
        assert grouped_gemm.dot_precision(jnp.float32) == lax.DotAlgorithmPreset.TF32_TF32_F32_X3
        with grouped_gemm.dot_precision_mode("tf32"):
            assert grouped_gemm.dot_precision(jnp.float32) == lax.DotAlgorithmPreset.TF32_TF32_F32
        assert grouped_gemm.dot_precision(jnp.float64) is None
    assert grouped_gemm.dot_precision(jnp.float32) == lax.Precision.HIGHEST
    with pytest.raises(ValueError):
        with grouped_gemm.dot_precision_mode("bf16"):
            pass


# ============================================================================
# float32
# ============================================================================

def _operand_dtypes(jaxpr, found):
    """The floating operand dtypes of every dot_general and pallas_call in a jaxpr, its sub-jaxprs included."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name in ("dot_general", "pallas_call"):
            found.update(str(v.aval.dtype) for v in eqn.invars
                         if hasattr(v.aval, "dtype") and jnp.issubdtype(v.aval.dtype, jnp.floating))
        for value in eqn.params.values():
            for sub in (value if isinstance(value, (tuple, list)) else (value,)):
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    _operand_dtypes(inner, found)
    return found


CASES = [("sz", "blocked"), ("number", "blocked"), ("number", "dense"), ("number", "cublas")]


@pytest.mark.parametrize("trial_kind, trial_gemm", CASES, ids=["-".join(c) for c in CASES])
def test_float32_measurement_is_float32_and_close(model, monkeypatch, trial_kind, trial_gemm):
    """TROT_MEASURE_PRECISION=f32: the energies and szsz to float32's accuracy of the float64 ones, but not equal to
    them (so float32 ran); the measurement's GEMMs and kernels all on float32 operands. TROT_TRIAL_GEMM cublas uses
    the Triton kernels for float32 (the custom calls are float64 only)."""
    if trial_gemm == "cublas":
        _require_cublas_on_gpu()
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", trial_gemm)
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    (e64, s64), *_ = _measure(model, monkeypatch, trial_kind)
    (e32, s32), fused, _, (ca, cb, data) = _measure(model, monkeypatch, trial_kind, "f32")
    assert fused.prepare is not None
    assert np.abs(s64).max() > 1e-3
    np.testing.assert_allclose(e32, e64, rtol=1e-4)
    np.testing.assert_allclose(s32, s64, rtol=0, atol=1e-4 * np.abs(s64).max())
    assert np.abs(e32 - e64).max() > 1e-12 * np.abs(e64).max()  # not float64 under another name
    converted = fused.convert(ca, cb)
    jaxpr = jax.make_jaxpr(lambda c, d: fused.measure(*c, fused.prepare(d)))(converted, data)
    dtypes = _operand_dtypes(jaxpr.jaxpr, set())
    assert "float32" in dtypes and "float64" not in dtypes, dtypes


def test_precision_check_keeps_the_float64_values_and_reports(model, monkeypatch, capsys):
    """TROT_MEASURE_PRECISION_CHECK=f32: the measurement's values are the float64 ones (to rounding); one
    "[precision f32]" line per PRECISION_EVERY walkers, with deviations of float32's size."""
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", "blocked")
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    (e64, s64), *_ = _measure(model, monkeypatch, "number")
    n = len(e64)
    monkeypatch.setattr(meas_mps, "PRECISION_EVERY", n)
    monkeypatch.setattr(meas_mps, "_PRECISION_SEEN", {})
    capsys.readouterr()
    (e, s), *_ = _measure(model, monkeypatch, "number", check="f32")
    np.testing.assert_allclose(e, e64, rtol=1e-13)
    np.testing.assert_allclose(s, s64, rtol=0, atol=1e-13 * np.abs(s64).max())
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[precision f32]")]
    assert len(lines) == 1 and f"{n} walkers vs float64" in lines[0], lines
    worst = float(lines[0].split("|dE| max ")[1].split()[0])
    assert 0 < worst < 1e-4 * np.abs(e64).max()


# ============================================================================
# TF32 (GPU)
# ============================================================================

@pytest.mark.parametrize("mode, rtol", [("tf32x3", 1e-4), ("tf32", 3e-2)])
def test_tf32_modes_on_the_gpu(model, monkeypatch, mode, rtol):
    """tf32x3 to about float32's accuracy, tf32 to TF32's (a 10-bit mantissa; the bound is loose), both not equal to
    float64; the check mode reports them. The bound is relative to the largest local energy: the rounding errors are
    those of terms of that size, and a local energy near 0 is a cancellation of them (7577577: tf32 off by 0.012 on
    0.197 and 0.057 on -1.79, with |E_L| up to 16)."""
    _gpu_only()
    monkeypatch.setattr(dense_engine, "TRIAL_GEMM", "blocked")
    monkeypatch.setattr(dense_engine, "DENSE_LABELS", "pair")
    (e64, s64), *_ = _measure(model, monkeypatch, "number")
    (e, s), *_ = _measure(model, monkeypatch, "number", mode)
    np.testing.assert_allclose(e, e64, rtol=0, atol=rtol * np.abs(e64).max())
    np.testing.assert_allclose(s, s64, rtol=0, atol=rtol * np.abs(s64).max())
    assert np.abs(e - e64).max() > 1e-12 * np.abs(e64).max()
