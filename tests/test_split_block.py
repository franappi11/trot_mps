"""TROT_SPLIT_BLOCK=1 (trot.driver.SplitRunBlocks, 2026-11-20): the MPS block as two jitted programs per block, the
propagation (trot.prop.mps_cpmc.make_block's `propagate`) and the measurement (`measure`), instead of one scan of whole
blocks, so that each program is compiled and cached on its own (the 10x10 block as one program was past the
persistent cache's 2 GB limit). Here, on test_mps_cpmc.py's 2x3 lattice:

- the parts compose to the block: measure(propagate(state)) is mps_block(state), for the sector and the dense MPO
  measurement, with an observable (szsz);
- make_run_blocks with the flag gives the scan's blocks (final state, energies, weights, observables) over several
  blocks; without the parts (trot.prop.blocks.block) it keeps the scan; a functools.partial of the block (the sharded
  comb's sr_fn) keeps its parts, as does gmps.driver.make_block_logger (one log line per block);
- lower(...).compile() gives both programs: the memory analysis of the larger one and both HLO modules;
- run_qmc (through gmps.driver.run_prepared) gives the same block energies and weights with and without the flag.

    python -m pytest tests/test_split_block.py
"""

from trot import config

config.configure_once()

import json
from functools import partial

import jax
import numpy as np
import pytest

from tests.test_mps_cpmc import _noisy_trial, _params, lattice_model  # noqa: F401  (lattice_model: the fixture)
from trot import driver as trot_driver
from trot import walkers as wk
from trot.gmps.driver import make_block_logger, make_mps_cpmc_ops, prepare_mps_cpmc, run_prepared
from trot.prop import blocks, mps_cpmc

VARIANTS = {
    "sector": dict(walker_channel_chi=4),
    "dense-mpo": dict(walker_channel_chi=4, measure_channel_chi=16, energy_kernel="mpo", walker_conversion="dense"),
}


def _setup(m, variant, observable_names=("szsz",)):
    """(kwargs of a block call, the initial state, run_blocks' builder arguments) for a variant on a noisy trial."""
    trial = _noisy_trial(m.trial, m.nelec, seed=5)
    params = _params(n_prop_steps=2, **VARIANTS[variant])
    ops = make_mps_cpmc_ops(m.ham, trial, m.sys, params)
    meas_ctx = ops.meas_ops.build_meas_ctx(m.ham, trial)
    prop_ctx = ops.prop_ops.build_prop_ctx(m.ham, None, params)
    state = ops.prop_ops.init_prop_state(sys=m.sys, ham_data=m.ham, trial_ops=ops.trial_ops, trial_data=trial,
                                         meas_ops=ops.meas_ops, params=params, meas_ctx=meas_ctx)
    call = dict(sys=m.sys, params=params, ham_data=m.ham, trial_data=trial, trial_ops=ops.trial_ops,
                meas_ops=ops.meas_ops, meas_ctx=meas_ctx, prop_ops=ops.prop_ops, prop_ctx=prop_ctx,
                observable_names=observable_names)
    build = dict(sys=m.sys, params=params, trial_ops=ops.trial_ops, meas_ops=ops.meas_ops, prop_ops=ops.prop_ops,
                 observable_names=observable_names)
    return call, state, build


def _assert_close(got, want, rtol=1e-10):
    got, want = jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want)
    assert len(got) == len(want)
    for x, y in zip(got, want):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape
        if x.dtype.kind in "iub" or str(x.dtype).startswith("key"):
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_allclose(x, y, rtol=rtol, atol=rtol * np.max(np.abs(y), initial=0.0))


def _run_blocks(monkeypatch, split, block_fn, build, call, state, n_blocks):
    monkeypatch.setattr(trot_driver, "SPLIT_BLOCK", split)
    run_blocks = trot_driver.make_run_blocks(block_fn=block_fn, **build)
    assert isinstance(run_blocks, trot_driver.SplitRunBlocks) == (split and block_fn is not blocks.block)
    data = {k: call[k] for k in ("ham_data", "trial_data", "meas_ctx", "prop_ctx")}
    return run_blocks, run_blocks(state, n_blocks=n_blocks, **data)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_parts_compose_to_the_block(lattice_model, variant):
    """measure(propagate(state)) is mps_block(state): the new state and the block's scalars and observables."""
    call, state, _ = _setup(lattice_model, variant)
    block = mps_cpmc.make_block()
    whole = jax.jit(lambda s: block(s, **call))(state)
    parts = jax.jit(lambda s: block.measure(block.propagate(s, **call), **call))(state)
    _assert_close(parts, whole)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_split_run_blocks_give_the_scans_blocks(lattice_model, monkeypatch, variant):
    """With TROT_SPLIT_BLOCK the run_blocks of the MPS block runs the same three blocks as the scan: final state,
    energies, weights and szsz stacked over the blocks."""
    call, state, build = _setup(lattice_model, variant)
    _, want = _run_blocks(monkeypatch, False, mps_cpmc.block, build, call, state, 3)
    _, got = _run_blocks(monkeypatch, True, mps_cpmc.block, build, call, state, 3)
    assert got[1]["energy"].shape == (3,) and got[2][0].shape[0] == 3
    _assert_close(got, want)


def test_blocks_without_parts_keep_the_scan_and_partials_keep_their_parts(lattice_model, monkeypatch, tmp_path):
    """trot.prop.blocks.block has no parts: the scan, whatever the flag. A partial of the MPS block (as run_qmc's
    sharded comb makes it) and make_block_logger's wrapper keep the parts; the logger writes one line per block."""
    call, state, build = _setup(lattice_model, "sector", observable_names=())
    run_blocks, _ = _run_blocks(monkeypatch, True, blocks.block, build, call, state, 1)
    assert not isinstance(run_blocks, trot_driver.SplitRunBlocks)
    parts = trot_driver._block_parts(partial(mps_cpmc.block, sr_fn=wk.stochastic_reconfiguration))
    assert parts is not None and all(p.keywords == {"sr_fn": wk.stochastic_reconfiguration} for p in parts)
    path = tmp_path / "blocks.jsonl"
    logged = make_block_logger(path, 1, base_block_fn=mps_cpmc.block)
    assert trot_driver._block_parts(logged) is not None
    _, (_, scalars, _) = _run_blocks(monkeypatch, True, logged, build, call, state, 2)
    jax.effects_barrier()  # the ordered callbacks have run
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["block"] for line in lines] == [0, 1]
    np.testing.assert_allclose([line["energy"] for line in lines], np.asarray(scalars["energy"]), rtol=1e-12)


def test_split_run_blocks_lower_both_programs(lattice_model, monkeypatch):
    """lower(...).compile() of the split run_blocks: both programs, the memory analysis of the larger (with the
    generated code of both) and both HLO modules in as_text."""
    call, state, build = _setup(lattice_model, "dense-mpo")
    monkeypatch.setattr(trot_driver, "SPLIT_BLOCK", True)
    run_blocks = trot_driver.make_run_blocks(block_fn=mps_cpmc.block, **build)
    data = {k: call[k] for k in ("ham_data", "trial_data", "meas_ctx", "prop_ctx")}
    compiled = run_blocks.lower(state, n_blocks=1, **data).compile()
    assert len(compiled.parts) == 2
    text = compiled.as_text()
    assert "run_propagation" in text and "run_measurement" in text
    stats = [part.memory_analysis() for part in compiled.parts]
    if any(s is None for s in stats):
        assert compiled.memory_analysis() is None
        return
    combined = compiled.memory_analysis()
    assert trot_driver._compiled_memory_bytes(compiled) == max(trot_driver._compiled_memory_bytes(p)
                                                               for p in compiled.parts)
    assert combined.generated_code_size_in_bytes == sum(int(s.generated_code_size_in_bytes or 0) for s in stats)


def test_run_qmc_with_the_split_block_runs_the_same_blocks(lattice_model, monkeypatch):
    """run_qmc through gmps.driver.run_prepared (equilibration and sampling, one block per call): the block energies
    and weights with TROT_SPLIT_BLOCK equal the scan's."""
    m = lattice_model
    trial = _noisy_trial(m.trial, m.nelec, seed=5)
    params = _params(walker_channel_chi=4, n_eql_blocks=2, n_blocks=3, n_prop_steps=2)
    prepare = partial(prepare_mps_cpmc, sys=m.sys, ham_data=m.ham, trial=trial, verbose=False)
    monkeypatch.setattr(trot_driver, "BLOCKS_PER_CALL", 1)
    monkeypatch.setattr(trot_driver, "SPLIT_BLOCK", False)
    want = run_prepared(prepare(params=params))
    monkeypatch.setattr(trot_driver, "SPLIT_BLOCK", True)
    got = run_prepared(prepare(params=params))
    np.testing.assert_allclose(np.asarray(got.block_energies), np.asarray(want.block_energies), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(got.block_weights), np.asarray(want.block_weights), rtol=1e-10)
