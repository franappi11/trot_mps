"""Diagnostic for job 7463135, not part of the suites (run it by name): with the production defaults (2026-11-13),
test_mps_cpmc.py::test_measurement_plan_measures_with_its_own_bond failed on the GPU. The walker plan's overlaps of
the same ten walkers from the start (init_prop_state: batch_qr, the batched conversion) and from trial_ops.overlap
(qr_with_det per walker, vmapped) differed by up to 20%. The two paths orthonormalise the walkers differently (Cholesky
QR against Householder), which changes the conversion's inputs only by column phases and rounding, so their overlaps
can differ only if a truncation (walker bond 2 here) is ambiguous: a tie between the last kept and the first dropped
eigenvalue of a sector's Gram matrix.

Prints (pytest -s):
- for each kernel setting, the largest relative difference between the two paths, and of each path against the earlier
  path (both kernels off);
- on the host (trot.gmps.utils, numpy's eigh), for the conversion of every walker, the smallest relative gap between the
  last kept and the first dropped eigenvalue over the truncating factorisations, and how many are below 1e-8.
FINDING (job 7463304): the two paths differ by 19.9% with both kernels off too, and every kernel setting gives the
both-off values to 1e-15: the kernels are not the cause. The same test failed with the same numbers on 11-11 (job
7446216), before any of these changes, on the GPU only (CPU passes): a pre-existing GPU difference between the two
walker orthonormalisations at walker bond 2, still to explain. The host gap recording found no truncating block (inf).
"""

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.helpers import hubbard_fock as hf
from tests.test_mps_cpmc import U, _determinant, _exact_trial, _lattice23, _noisy_trial, _params, _system
from trot.gmps import engine
from trot.gmps import utils as gmps_utils
from trot.gmps.driver import make_mps_cpmc_ops
from trot.ham.hubbard import HamHubbard

SETTINGS = {
    "both off": dict(SECTOR_KERNEL=False, FACTOR_KERNEL=False),
    "factor kernel": dict(SECTOR_KERNEL=False, FACTOR_KERNEL=True),
    "sector kernel": dict(SECTOR_KERNEL=True, FACTOR_KERNEL=False),
    "both on": dict(SECTOR_KERNEL=True, FACTOR_KERNEL=True),
}


def _setup():
    h1, nelec = _lattice23(), (3, 2)
    _, trial = _exact_trial(h1, nelec)
    trial = _noisy_trial(trial, nelec, seed=5)
    rng = np.random.default_rng(3)
    walkers = [(hf.nonorthonormal(a, rng), hf.nonorthonormal(b, rng))
               for a, b in hf.random_field_walkers(h1, U, 0.1, *_determinant("uhf", h1, nelec), n=10, steps=40,
                                                   seed=3)]
    return h1, nelec, trial, walkers


def _paths(flags):
    """(overlaps from init_prop_state, overlaps from trial_ops.overlap) of the ten walkers under these settings."""
    h1, nelec, trial, walkers = _setup()
    stack = tuple(jnp.asarray(np.stack([w[s] for w in walkers])) for s in range(2))
    with pytest.MonkeyPatch.context() as patch:
        for name, value in flags.items():
            patch.setattr(engine, name, value)
        params = _params(walker_channel_chi=2, measure_channel_chi=64, n_prop_steps=1)
        ham = HamHubbard(h1=jnp.asarray(h1), u=U)
        ops = make_mps_cpmc_ops(ham, trial, _system(6, nelec), params)
        ctx = ops.meas_ops.build_meas_ctx(ham, trial)
        single = np.asarray(jax.vmap(ops.trial_ops.overlap, in_axes=(0, None))(stack, trial))
        state = ops.prop_ops.init_prop_state(sys=_system(6, nelec), ham_data=ham, trial_ops=ops.trial_ops,
                                             trial_data=trial, meas_ops=ops.meas_ops, params=params, meas_ctx=ctx,
                                             initial_walkers=stack)
        return np.asarray(state.overlaps), single, ops.plan


def _rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def test_overlap_paths_and_truncation_gaps(monkeypatch):
    results = {name: _paths(flags) for name, flags in SETTINGS.items()}
    ref_batched, ref_single, plan = results["both off"]
    print("\nlargest relative differences of the ten walkers' overlaps:")
    for name, (batched, single, _) in results.items():
        print(f"  {name:14s} batched vs single {_rel(batched, single):.2e}; against both off: batched "
              f"{_rel(batched, ref_batched):.2e}, single {_rel(single, ref_single):.2e}")

    # the host conversion of each walker, recording the Gram eigenvalues of every truncating factorisation
    gaps = []
    factor_block = gmps_utils._factor_block

    def recording(block, rank, truncate, xp=jnp):
        rows, cols = block.shape
        if truncate and min(rows, cols) > 1:
            B = np.asarray(block)
            G = B @ B.conj().T if rows <= cols else B.conj().T @ B
            w = np.sort(np.linalg.eigvalsh(G))[::-1]
            if rank < len(w) and w[0] > 0:
                gaps.append((w[rank - 1] - w[rank]) / w[0])
        return factor_block(block, rank, truncate, xp)

    monkeypatch.setattr(gmps_utils, "_factor_block", recording)
    _, _, _, walkers = _setup()
    per_walker = []
    for a, b in walkers:
        start = len(gaps)
        for C, orbital, bond in zip((a, b), plan.orbital_plans, plan.bond_plans):
            Q = np.linalg.qr(np.asarray(C))[0]
            engine.channel_mps_host(Q, orbital, bond)
        mine = np.asarray(gaps[start:])
        per_walker.append((float(mine.min()) if mine.size else np.inf, int(np.sum(mine < 1e-8))))
    print("host conversions, per walker: smallest relative gap at a cut (kept - dropped) / largest, and cuts under "
          "1e-8:")
    for i, (gap, ties) in enumerate(per_walker):
        print(f"  walker {i}: {gap:.2e}, {ties} near-ties")
    for name, (batched, single, _) in results.items():  # the kernels change neither path
        np.testing.assert_allclose(batched, ref_batched, rtol=1e-12, err_msg=name)
        np.testing.assert_allclose(single, ref_single, rtol=1e-12, err_msg=name)
