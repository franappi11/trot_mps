"""Size-bucketed measurement plans (TROT_MEASURE_BUCKET_RATIO, engine.MEASURE_BUCKET_RATIO): a plan marked
MEASUREMENT_ONLY (trot.gmps.driver marks the measurement plan of measure_channel_chi) cuts its overlap layout AND the
two-point families' insertions and shifted layouts into size classes (TROT_BUCKET_WALKER: keyed by the walker's block
sizes too). The environments keep the bond's uniform shape, so every measurement is the uniform one to rounding: the
fused sector measurement (energy, szsz, spin_density, one_body, spsm, entanglement), the per-observable kernels
(BATCHED_OBSERVABLES) and kernels.energies, for the blocked and two_point energies, complex and real.

Oracles: the same quantities on the uniform layout (tests/test_mps_fused.py checks those against Fock space).
"""

from trot import config

config.configure_once()

import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_mps_fused import L, NAMES, NELEC, _ham, _model, _params, _plan, _trial, _walkers
from trot.core.system import System
from trot.gmps import engine
from trot.gmps.driver import prepare_mps_cpmc, run_prepared
from trot.meas import mps as meas_mps
from trot.meas.mps import BATCHED_OBSERVABLES, EntanglementSpec, TwoPointSpec, make_mps_meas_ops_hubbard


def _bucketed(patch, walker):
    """Measurement buckets from size 1 (the default minimum 8 is one class per site at this size)."""
    patch.setattr(engine, "MEASURE_BUCKET_RATIO", 1.5)
    patch.setattr(engine, "BUCKET_MINIMUM", 1)
    patch.setattr(engine, "BUCKET_WALKER", walker)


def _is_classes(spec):
    return spec is not None and not isinstance(spec, engine.SitePlan)


@pytest.mark.parametrize("walker", [False, True])
@pytest.mark.parametrize("kernel", ["blocked", "two_point"])
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("max_range", [0, 2])
def test_bucketed_measurement_equals_the_uniform_one(kernel, kind, max_range, walker):
    """Fused and per-observable measurements and kernels.energies on a bucketed measurement plan (fresh plan marked
    MEASUREMENT_ONLY): the values of the uniform plan; the overlap plan and the families are really cut into classes,
    with less padding."""
    h1, u = _model(kind)
    ham = _ham(h1, u)
    trial = _trial(kind, 4)
    spec, cuts = TwoPointSpec(("one_body", "spsm"), max_range), EntanglementSpec((2, 3, 4))
    walkers = _walkers(kind, np.random.default_rng(5), n=4)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))

    def measure(plan):
        ctx = make_mps_meas_ops_hubbard(plan, energy_kernel=kernel, two_point=spec,
                                        entanglement=cuts).build_meas_ctx(ham, trial).measurement
        data = ctx.data()
        fused = meas_mps.fused_measurement(ctx, NAMES, data)
        assert fused is not None
        separate = [np.asarray(ctx.kernels.energies(ca, cb, data))]
        separate += [np.asarray(BATCHED_OBSERVABLES[name](ctx)(ca, cb, data)) for name in NAMES]
        return ctx, [np.asarray(x) for x in fused(ca, cb, data)], separate

    _, want, want_separate = measure(_plan(trial))
    with pytest.MonkeyPatch.context() as patch:
        _bucketed(patch, walker)
        plan = _plan(trial)
        plan.caches[engine.MEASUREMENT_ONLY] = True
        ctx, got, got_separate = measure(plan)
        overlap_plan = ctx.kernels.overlap_plan
        families = [f for k in ("one_body", "spsm") for f in
                    meas_mps.two_point_kernel_for(plan, ctx.trial_charges, ctx.two_point_spec, k).families]
    assert isinstance(overlap_plan, engine.BucketedPlan)
    assert overlap_plan.stats["classes"] > len(overlap_plan.sites), "the test needs several classes per site"
    assert overlap_plan.stats["fixed_bucketed_entries"] < overlap_plan.stats["fixed_uniform_entries"]
    assert all(f.shifted_classes is not None for f in families)
    assert any(_is_classes(spec) and len(spec) > 1 for f in families for spec in f.opening + f.closing)
    for name, a, b in zip(("energy",) + NAMES, got, want):
        assert a.shape == b.shape, name
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10, err_msg=f"fused {name}")
    for name, a, b in zip(("energy",) + NAMES, got_separate, want_separate):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10, err_msg=f"separate {name}")


def test_only_the_measurement_plan_is_bucketed():
    """MEASURE_BUCKET_RATIO alone: the driver marks the measurement plan, which takes size classes, while the walker
    plan (PROPAGATION_ONLY) keeps the uniform layout (the reverse, PROP_BUCKET_RATIO alone: test_mps_prop_bucket.py)."""
    h1, u = _model("complex")
    with pytest.MonkeyPatch.context() as patch:
        _bucketed(patch, True)
        prepared = prepare_mps_cpmc(sys=System(norb=L, nelec=NELEC, walker_kind="unrestricted"),
                                    params=_params("two_point", walker_channel_chi=2, measure_channel_chi=64,
                                                   orbital_plan="adaptive", n_blocks=1),
                                    ham_data=_ham(h1, u), trial=_trial("complex", 13), verbose=False)
        assert prepared.meas_ctx.measurement.plan.caches.get(engine.MEASUREMENT_ONLY)
        assert isinstance(prepared.meas_ctx.measurement.kernels.overlap_plan, engine.BucketedPlan)
        assert isinstance(prepared.meas_ctx.kernels.overlap_plan, engine.ContractionPlan)


def test_bucketed_measurement_gives_the_same_run():
    """A complex run with the two_point energy and every fused observable: the measurement plan bucketed (walker keys
    included) gives the uniform run's blocks to rounding (the energies steer the population control)."""
    h1, u = _model("complex")
    ham = _ham(h1, u)
    trial = _trial("complex", 14)
    names = NAMES

    def run(bucketed):
        with pytest.MonkeyPatch.context() as patch:
            if bucketed:
                _bucketed(patch, True)
            prepared = prepare_mps_cpmc(sys=System(norb=L, nelec=NELEC, walker_kind="unrestricted"),
                                        params=_params("two_point", walker_channel_chi=2, measure_channel_chi=64,
                                                       orbital_plan="adaptive"),
                                        ham_data=ham, trial=trial, verbose=False,
                                        two_point=TwoPointSpec(("one_body", "spsm"), 0),
                                        entanglement=EntanglementSpec((3,)))
            measure_plan = prepared.meas_ctx.measurement.kernels.overlap_plan
            return measure_plan, run_prepared(prepared, observable_names=names)

    plan0, reference = run(False)
    plan1, result = run(True)
    assert isinstance(plan0, engine.ContractionPlan) and isinstance(plan1, engine.BucketedPlan)
    assert np.ptp(np.asarray(reference.block_energies)[1:]) > 1e-4, "the comparison needs a stochastic run"
    np.testing.assert_allclose(np.asarray(result.block_energies), np.asarray(reference.block_energies), rtol=1e-8)
    np.testing.assert_allclose(np.asarray(result.block_weights), np.asarray(reference.block_weights), rtol=1e-8)
    for name in names:
        np.testing.assert_allclose(np.asarray(result.block_observables[name]),
                                   np.asarray(reference.block_observables[name]), atol=1e-8, err_msg=name)
