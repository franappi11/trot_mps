"""Size-bucketed propagation plans (TROT_PROP_BUCKET_RATIO, engine.PROP_BUCKET_RATIO): a walker plan that only
propagates (the energy and observables have their own measurement plan, QmcParamsMps.measure_channel_chi) takes the
size-bucketed overlap plan, while the measurement plan keeps the uniform layout of the two-point, entanglement and
fused measurements.

Kept out of test_mps_fused.py so the queued jobs that run that file (2026-11-12) see it unchanged. The contractions
through any class split are checked against the uniform ones in test_mps_engine.py (-k bucket); this checks the
plumbing through a whole complex run.
"""

from trot import config

config.configure_once()

import numpy as np
import pytest

from tests.test_mps_fused import L, NELEC, _ham, _model, _params, _trial
from trot.core.system import System
from trot.gmps import engine
from trot.gmps.driver import prepare_mps_cpmc, run_prepared
from trot.meas.mps import EntanglementSpec, TwoPointSpec


def test_bucketed_propagation_plan_gives_the_same_run():
    """With a separate measurement plan the walker plan is marked PROPAGATION_ONLY and, at PROP_BUCKET_RATIO > 0,
    propagates on the size-bucketed overlap plan (padded less than the uniform one), while the measurement plan keeps
    the uniform layout (two_point energy, one_body, entanglement); the run's blocks are those of the uniform run to
    rounding (the energies steer the population control, so the trajectories agree only if they do)."""
    h1, u = _model("complex")
    ham = _ham(h1, u)
    trial = _trial("complex", 12)
    names = ("one_body", "entanglement")

    def run(ratio):
        """The run's blocks and (walker plan, propagation overlap plan, measurement overlap plan). The plans are read
        inside the patch: MpsMeasCtx.kernels looks the kernels up when accessed (engine.kernels_for, keyed on the
        ratio), so after the patch it would give the uniform plan's kernels whatever the run used."""
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(engine, "PROP_BUCKET_RATIO", ratio)
            # size classes from 1 (the default minimum 8 is one class per site at this size): several classes per site
            patch.setattr(engine, "BUCKET_MINIMUM", 1)
            params = _params("two_point", walker_channel_chi=2, measure_channel_chi=64, orbital_plan="adaptive")
            prepared = prepare_mps_cpmc(sys=System(norb=L, nelec=NELEC, walker_kind="unrestricted"), params=params,
                                        ham_data=ham, trial=trial, verbose=False,
                                        two_point=TwoPointSpec(("one_body",), 0), entanglement=EntanglementSpec((3,)))
            plans = (prepared.ops.plan, prepared.meas_ctx.kernels.overlap_plan,
                     prepared.meas_ctx.measurement.kernels.overlap_plan)
            return plans, run_prepared(prepared, observable_names=names)

    (plan0, prop0, measure0), reference = run(0.0)
    (plan1, prop1, measure1), result = run(1.5)
    assert plan0.caches.get(engine.PROPAGATION_ONLY) and plan1.caches.get(engine.PROPAGATION_ONLY)
    assert isinstance(prop0, engine.ContractionPlan)
    assert isinstance(prop1, engine.BucketedPlan)
    assert prop1.stats["fixed_bucketed_entries"] < prop1.stats["fixed_uniform_entries"]
    assert isinstance(measure0, engine.ContractionPlan) and isinstance(measure1, engine.ContractionPlan)
    assert np.ptp(np.asarray(reference.block_energies)[1:]) > 1e-4, "the comparison needs a stochastic run"
    np.testing.assert_allclose(np.asarray(result.block_energies), np.asarray(reference.block_energies), rtol=1e-8)
    np.testing.assert_allclose(np.asarray(result.block_weights), np.asarray(reference.block_weights), rtol=1e-8)
    for name in names:
        np.testing.assert_allclose(np.asarray(result.block_observables[name]),
                                   np.asarray(reference.block_observables[name]), atol=1e-8, err_msg=name)


def test_no_propagation_only_flag_without_a_measurement_plan():
    """Without measure_channel_chi the walker plan also measures: it is not marked and keeps the uniform layout at any
    PROP_BUCKET_RATIO."""
    h1, u = _model("complex")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "PROP_BUCKET_RATIO", 1.5)
        prepared = prepare_mps_cpmc(sys=System(norb=L, nelec=NELEC, walker_kind="unrestricted"),
                                    params=_params("two_point", walker_channel_chi=2, orbital_plan="adaptive",
                                                   n_blocks=1),
                                    ham_data=_ham(h1, u), trial=_trial("complex", 13), verbose=False)
        assert not prepared.ops.plan.caches.get(engine.PROPAGATION_ONLY)
        assert prepared.meas_ctx.measure is None
        assert isinstance(prepared.meas_ctx.kernels.overlap_plan, engine.ContractionPlan)
