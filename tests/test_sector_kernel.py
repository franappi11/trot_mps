"""The sector engine's site kernel (TROT_SECTOR_KERNEL, trot.gmps.sector_kernel, cublas_ext/sector_apply.cu) and the two
exact rewrites around the site steps: TROT_FAMILY_CLOSE=right (the two-point families close against the right
environment moved back through the closing insertion, once per site) and TROT_GATHER_FILL (the gathers' zero sentinels
without a copy of the gathered array).

CPU (always): the kernel's algorithm (sector_kernel.reference_apply: tiles, exact-size reads, slot order, dot mode) and
its SiteMeta against engine._gathered / engine._local on every site of the plain layout and of the one_body families'
insertions, forward and backward, both trial kinds; the two rewrites against the default paths (fused measurements and a
whole complex run). GPU (with the library built): the kernel itself, per site (batched like the engine: vmap with
expand_dims, nested for the family stacks) and through the engine (overlaps, energies, the field-sweep step, the fused
measurement, a whole run), for both variants of the kernel (VARIANTS: 1, and 2 with several tile settings; 2 also
against 1 entry by entry: it sums in the same order).

Oracles: the default XLA paths (engine._gathered over engine._local), tested against Fock space elsewhere
(tests/test_mps_fused.py, tests/test_mps_engine.py).
"""

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_mps_fused import L, NAMES, NELEC, _ham, _model, _params, _plan, _trial, _walkers
from trot.core.system import System
from trot.gmps import engine, sector_kernel
from trot.gmps.driver import prepare_mps_cpmc, run_prepared
from trot.meas import mps as meas_mps
from trot.meas.mps import EntanglementSpec, TwoPointSpec, make_mps_meas_ops_hubbard

GPU = pytest.mark.skipif(not sector_kernel.available(),
                         reason="needs a GPU and cublas_ext/libtrot_sector_apply.so (sbatch cublas_ext/build.sh)")

# Since 2026-11-13 the engine's defaults are the production settings (PRODUCTION); every reference below is the earlier
# path, set explicitly (LEGACY), so each check still compares a change against the code it replaced.
LEGACY = dict(SECTOR_KERNEL=False, FACTOR_KERNEL=False, FAMILY_CLOSE="move", GATHER_FILL=False)
PRODUCTION = dict(SECTOR_KERNEL=True, FACTOR_KERNEL=True, FAMILY_CLOSE="right", GATHER_FILL=True, FIELD_FUSED=True,
                  SWEEP_BARRIER=True)

# The site kernel's variants (sector_kernel attributes): variant 1; variant 2 with its own tiles; variant 2 forced into
# tiles of at most 3 columns (several per site, partly filled quads) and one quad per thread; variant 2 with four quads
# per thread; variant 2 compiled for three blocks per SM (80 registers).
VARIANTS = {
    "v1": dict(VARIANT=1),
    "v2": dict(VARIANT=2),
    "v2-tiles": dict(VARIANT=2, MAX_TILE=3, QMAX_CAP=1),
    "v2-q4": dict(VARIANT=2, QMAX_CAP=4, SMEM_BUDGET2=200 * 1024),
    "v2-m3": dict(VARIANT=2, MIN_BLOCKS=3),
    "v3": dict(VARIANT=3),
    "v3-tiles": dict(VARIANT=3, MAX_TILE=3, QMAX_CAP=1),
    # variant 4 (2026-11-17): variant 2 with the trial leg on the FP64 tensor cores; its own tiles, and tiles of at most
    # 3 columns (8 x 8 MMA tiles mostly beyond the tile's columns: the guards)
    "v4": dict(VARIANT=4),
    "v4-tiles": dict(VARIANT=4, MAX_TILE=3, QMAX_CAP=1),
    # variant 4 for three blocks per SM (80 registers; the occupancy Nsight Compute asked for, job 7491107)
    "v4-m3": dict(VARIANT=4, MIN_BLOCKS=3),
    # variant 5 (2026-11-17): all three legs on the tensor cores, the tile in MMA units per warp; its own tiles (4 units
    # per warp), tiles of at most 3 columns with one unit per warp (the guards), and 8 units per warp (wider tiles)
    "v5": dict(VARIANT=5),
    "v5-tiles": dict(VARIANT=5, MAX_TILE=3, UMAX_CAP=1),
    "v5-u8": dict(VARIANT=5, UMAX_CAP=8),
}


def _set_variant(patch, variant):
    for name, value in VARIANTS[variant].items():
        patch.setattr(sector_kernel, name, value)


def test_production_defaults():
    """Without the environment variables the engine runs the production settings (the kernels where available)."""
    import os

    from trot.gmps import factor_kernel

    names = [f"TROT_{name}" for name in PRODUCTION] + ["TROT_SECTOR_KERNEL_VARIANT", "TROT_FACTOR_KERNEL_VARIANT"]
    if any(name in os.environ for name in names):
        pytest.skip("a TROT_* setting of the engine is in this process's environment")
    assert {name: getattr(engine, name) for name in PRODUCTION} == PRODUCTION
    assert (sector_kernel.VARIANT, factor_kernel.VARIANT) == (2, 2)  # both kernels' variant 2 since 2026-11-13 eve


def _close(got, want, rtol=1e-12, name=""):
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, (name, got.shape, want.shape)
    np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * max(np.max(np.abs(want), initial=0.0), 1e-300),
                               err_msg=name)


class _Setup:
    """One walker's plain layout steps (default path) and the one_body families of a model."""

    def __init__(self, kind, seed=1, max_range=0):
        self.trial = _trial(kind, seed)
        self.plan = _plan(self.trial)
        charges = self.trial.charges
        self.layout = engine.layout_for(self.plan, charges)
        rng = np.random.default_rng(seed + 10)
        wa, wb = _walkers(kind, rng, n=1)[0]
        qa, qb = (jnp.asarray(np.linalg.qr(w)[0]) for w in (wa, wb))
        self.alpha, self.beta, _ = engine.converter_for(self.plan).convert(qa, qb)
        self.fixed = engine.plan_blocks(self.trial.tensors, self.layout)
        self.wb = engine.walker_blocks(self.alpha, self.beta, self.layout)
        self.parts = engine._parts(self.wb, self.fixed, self.layout)
        pads = self.layout.pads
        with pytest.MonkeyPatch.context() as patch:  # the XLA path (the kernel is the default since 2026-11-13)
            patch.setattr(engine, "SECTOR_KERNEL", False)
            self.right = engine.right_environments(self.wb, self.fixed, self.layout)
        self.lefts = [jnp.ones((1, 1, 1, 1))]
        for site, parts in enumerate(self.parts):
            self.lefts.append(engine._gathered([engine._local(self.lefts[-1], parts[0])], parts, "into",
                                               pads[site + 1]))
        self.kernel = engine.two_point_kernel_cached(self.plan, charges, "one_body", max_range)
        self.family_walker = engine.two_point_walker_blocks(self.alpha, self.beta, self.kernel)
        self.family_fixed = engine.two_point_fixed_blocks([np.asarray(A) for A in self.trial.tensors], self.kernel)

    def family_steps(self):
        """(name, site plan, blocks, input environment, forward, output pads, the default path's output) of every
        opening, closing (backward, from the right environment) and shifted step (from the opening one site before)."""
        out = []
        for f, (family, wbf, fbf) in enumerate(zip(self.kernel.families, self.family_walker, self.family_fixed)):
            pads = family.shifted.pads
            opened = {}
            for site in range(len(self.parts)):
                sp = family.opening[site]
                if sp is not None:
                    blocks = (*wbf.opening[site], fbf.opening[site])
                    want = engine._gathered([engine._local(self.lefts[site], (sp, blocks))], [(sp, blocks)], "into",
                                            pads[site + 1])
                    out.append((f"family {f} opening {site}", sp, blocks, self.lefts[site], True, pads[site + 1],
                                want))
                    opened[site] = want
                sp = family.closing[site]
                if sp is not None:
                    blocks = (*wbf.closing[site], fbf.closing[site])
                    want = engine._gathered([engine._local(self.right[site + 1], (sp, blocks), forward=False)],
                                            [(sp, blocks)], "outof", pads[site])
                    out.append((f"family {f} closing {site}", sp, blocks, self.right[site + 1], False, pads[site],
                                want))
                sp = family.shifted.sites[site]
                if sp is not None and site - 1 in opened:
                    blocks = (*wbf.shifted[site], fbf.shifted[site])
                    E = opened[site - 1]
                    want = engine._gathered([engine._local(E, (sp, blocks))], [(sp, blocks)], "into", pads[site + 1])
                    out.append((f"family {f} shifted {site}", sp, blocks, E, True, pads[site + 1], want))
        return out


def _sign(sp):
    return np.asarray(sp.sign, np.float64).reshape(-1)


@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("kt", [1, 2, 16])
def test_reference_algorithm_is_the_site_step(kind, kt):
    """reference_apply (the kernel's algorithm on SiteMeta) gives every left and right environment of the plain
    layout, the field sweep's marginal (dot mode, slots keyed by label and physical index) and the scaled left step,
    for any trial-column tile."""
    s = _Setup(kind)
    pads = s.layout.pads
    scale = np.array([1.0, -0.7, 0.3, 2.0])
    for site, parts in enumerate(s.parts):
        sp, blocks = parts[0]
        E, R = s.lefts[site], s.right[site + 1]
        out_pads = pads[site + 1]
        got = sector_kernel.reference_apply(E, blocks, _sign(sp), sector_kernel.site_meta(sp, True), True,
                                            out_pads, kt)
        _close(got, s.lefts[site + 1], name=f"left {site}")
        got = sector_kernel.reference_apply(R, blocks, _sign(sp), sector_kernel.site_meta(sp, False), False,
                                            pads[site], kt)
        _close(got, s.right[site], name=f"right {site}")

        Y = np.asarray(engine._local(E, parts[0]))
        want = np.sum(Y * np.asarray(R)[sp.dst], axis=(1, 2, 3)) @ sp.onehot
        meta = sector_kernel.site_meta(sp, True, physical=True)
        dots = sector_kernel.reference_apply(E, blocks, _sign(sp), meta, True, out_pads, kt, R=R)
        _close(dots.reshape(meta.n_slots // 4, 4, -1).sum(axis=(0, 2)), want, name=f"marginal {site}")

        weights = _sign(sp) * scale[sp.physical]
        got = sector_kernel.reference_apply(E, blocks, weights, sector_kernel.site_meta(sp, True), True, out_pads, kt)
        want = engine._gathered([scale[sp.physical][:, None, None, None] * Y], parts, "into", out_pads)
        _close(got, want, name=f"scaled {site}")


@pytest.mark.parametrize("kind", ["complex", "real"])
def test_reference_algorithm_is_the_family_steps(kind):
    """The same for the insertions of the one_body families (shifted walker labels, Jordan-Wigner signs): openings
    from the plain left environments, closings backward from the plain right ones, and the shifted layout's steps."""
    s = _Setup(kind, max_range=0)
    steps = s.family_steps()
    assert any("closing" in n for n, *_ in steps) and any("shifted" in n for n, *_ in steps)
    for name, sp, blocks, E, forward, out_pads, want in steps:
        got = sector_kernel.reference_apply(E, blocks, _sign(sp), sector_kernel.site_meta(sp, forward), forward,
                                            out_pads, 4)
        _close(got, want, name=name)


def test_site_meta_and_tiles():
    """SiteMeta: the slots' transitions are a permutation in increasing order within each slot, a plain site has at
    most one transition per (label, physical index), and the sizes are the blocks' exact ones; k_tile shrinks to fit."""
    s = _Setup("complex")
    for parts in s.parts:
        sp, (Wa, Wb, F) = parts[0]
        T = len(sp.src)
        for forward in (True, False):
            for physical in (False, True):
                meta = sector_kernel.site_meta(sp, forward, physical)
                assert sorted(meta.ids.tolist()) == list(range(T))
                assert meta.offsets[0] == 0 and meta.offsets[-1] == T and np.all(np.diff(meta.offsets) >= 0)
                for slot in range(meta.n_slots):
                    ids = meta.ids[meta.offsets[slot]:meta.offsets[slot + 1]]
                    assert np.all(np.diff(ids) > 0)
                    if physical:
                        assert len(ids) <= 1
                assert sector_kernel.site_meta(sp, forward, physical) is meta  # cached
            meta = sector_kernel.site_meta(sp, forward)
            rows = np.asarray(sp.walker_shapes)
            assert np.all(meta.sizes[:, 0] <= (Wa.shape[1] if forward else Wa.shape[2]))
            assert np.all(meta.sizes[:, [0, 1, 2, 3]] == (rows if forward else rows[:, [1, 0, 3, 2]]))
    assert sector_kernel.k_tile((20, 20, 37), (20, 20, 37), 16) == 4
    assert sector_kernel.k_tile((6, 6, 37), (6, 6, 37), 16) == 16
    assert sector_kernel.k_tile((1, 1, 1), (1, 1, 1), 16) == 1
    assert sector_kernel.k_tile((200, 200, 40), (200, 200, 40), 16) is None
    # variant 2: one tile of all 37 columns at walker bond 16, ten of 4 at the measurement's 64 (YC3x40, trial 256)
    budget = 75 * 1024
    assert sector_kernel.k_tile2((6, 6, 37), (6, 6, 37), 16, budget, 2) == (37, 2)
    assert sector_kernel.k_tile2((20, 20, 37), (20, 20, 37), 16, budget, 2) == (4, 2)
    assert sector_kernel.k_tile2((20, 20, 37), (20, 20, 37), 16, 200 * 1024, 4) == (8, 4)
    assert sector_kernel.k_tile2((1, 1, 1), (1, 1, 1), 16, budget, 2) == (1, 1)
    assert sector_kernel.k_tile2((200, 200, 40), (200, 200, 40), 16, budget, 2) is None
    # variant 3 (odd row strides, the output stage) within its 110 KB: the same tiles at both bonds
    assert sector_kernel.k_tile3((6, 6, 37), (6, 6, 37), 16, 110 * 1024, 2) == (37, 2)
    assert sector_kernel.k_tile3((20, 20, 37), (20, 20, 37), 16, 110 * 1024, 2) == (4, 2)
    assert sector_kernel._entries3(20, 20, 37, 20, 20, 4) == 5368
    # variant 4: variant 2's shared memory, or its output stage (Poa Pob rows of kp + 1) where that is larger
    assert sector_kernel._entries4(20, 20, 37, 20, 20, 4) == sector_kernel._entries2(20, 20, 37, 20, 20, 4) == 4548
    assert sector_kernel._entries4(1, 1, 1, 20, 20, 64) == 20 * 20 * 65
    assert sector_kernel.k_tile4((6, 6, 37), (6, 6, 37), 16, 110 * 1024, 2) == (37, 2)
    # variant 5 (8 x 8 MMA units per warp, spread shared strides): one tile of 37 at bond 16 (28 units: 4 per warp),
    # ten of 4 at bond 64 with 4 units per warp, seven of 6 with 8 (8 of 7 columns would need 137 KB)
    assert sector_kernel.k_tile5((6, 6, 37), (6, 6, 37), 16, 110 * 1024, 4) == (37, 4)
    assert sector_kernel.k_tile5((20, 20, 37), (20, 20, 37), 16, 110 * 1024, 4) == (4, 4)
    assert sector_kernel.k_tile5((20, 20, 37), (20, 20, 37), 16, 110 * 1024, 8) == (6, 8)
    assert sector_kernel._entries5(20, 20, 37, 20, 20, 4, 16) == 20 * 82 + 20 * 122 + 37 * 6 + 20 * 22 + 2 * 20 * 22
    assert sector_kernel._entries5(20, 20, 37, 20, 20, 4, 8) == 20 * 84 + 20 * 84 + 37 * 4 + 20 * 20 + 2 * 20 * 20
    assert sector_kernel._entries5(1, 1, 1, 20, 20, 64, 16) == 20 * 20 * 65
    for s in range(1, 200):
        assert sector_kernel._spread5(s, 16) - s < 4 and sector_kernel._spread5(s, 16) % 8 in (2, 6)
        assert sector_kernel._spread5(s, 8) - s < 8 and sector_kernel._spread5(s, 8) % 16 in (4, 12)
    for pads in [(6, 6, 37), (20, 20, 37), (3, 5, 9), (6, 6, 64), (20, 20, 64)]:
        for itemsize in (8, 16):
            for cap in (1, 2, 4, 8):
                tile = sector_kernel.k_tile5(pads, pads, itemsize, 110 * 1024, cap)
                if tile is None:
                    continue
                kt, umax = tile
                units = -(-pads[1] // 8) * -(-(pads[0] * kt) // 8)
                assert units <= umax * sector_kernel.WARPS and umax <= cap and kt <= sector_kernel.MAX_TILE
                assert sector_kernel._entries5(*pads, *pads[:2], kt, itemsize) * itemsize <= 110 * 1024
    for pads in [(6, 6, 37), (20, 20, 37), (3, 5, 9)]:
        kt, qmax = sector_kernel.k_tile2(pads, pads, 16, budget, 4)
        nq = -(-kt // 4)
        assert pads[0] * pads[1] * nq <= qmax * sector_kernel.THREADS and kt <= sector_kernel.MAX_TILE
        entries = (pads[0] * pads[1] * 2 + pads[2]) * 4 * nq + pads[0] ** 2 + 2 * pads[1] ** 2
        assert entries * 16 <= budget


# ---------------------------------------------------------------------------------------------------------------------
# The two exact rewrites (CPU and GPU)
# ---------------------------------------------------------------------------------------------------------------------

def _measure(kind, kernel, max_range, patches, bucket=False):
    """The fused measurement (energy and all its observables) and kernels.energies of four walkers, jitted, on a fresh
    plan with the patches applied (engine attribute -> value) while it is built and traced."""
    h1, u = _model(kind)
    ham = _ham(h1, u)
    trial = _trial(kind, 4)
    walkers = _walkers(kind, np.random.default_rng(5), n=4)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))
    with pytest.MonkeyPatch.context() as patch:
        for name, value in patches.items():
            patch.setattr(engine, name, value)
        if bucket:
            patch.setattr(engine, "MEASURE_BUCKET_RATIO", 1.5)
            patch.setattr(engine, "BUCKET_MINIMUM", 1)
        plan = _plan(trial)
        if bucket:
            plan.caches[engine.MEASUREMENT_ONLY] = True
        ctx = make_mps_meas_ops_hubbard(plan, energy_kernel=kernel, two_point=TwoPointSpec(("one_body", "spsm"),
                                                                                            max_range),
                                        entanglement=EntanglementSpec((2, 3, 4))).build_meas_ctx(ham, trial)
        ctx = ctx.measurement
        data = ctx.data()
        fused = meas_mps.fused_measurement(ctx, NAMES, data)
        assert fused is not None
        values = jax.jit(lambda a, b, d: fused(a, b, d))(ca, cb, data)
        energies = jax.jit(ctx.kernels.energies)(ca, cb, data)
        return [np.asarray(energies)] + [np.asarray(x) for x in values]


@pytest.mark.parametrize("bucket", [False, True])
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("max_range", [0, 2])
def test_family_close_right_is_the_moved_close(kind, max_range, bucket):
    """TROT_FAMILY_CLOSE=right: the fused measurement's two-point families (energy, one_body, spsm), uniform and
    size-bucketed, give the values of the default closing."""
    want = _measure(kind, "two_point", max_range, LEGACY, bucket)
    got = _measure(kind, "two_point", max_range, {**LEGACY, "FAMILY_CLOSE": "right"}, bucket)
    for name, a, b in zip(("energies", "energy") + NAMES, got, want):
        _close(a, b, rtol=1e-11, name=name)


@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("kernel", ["blocked", "two_point"])
def test_gather_fill_is_the_concatenated_sentinel(kind, kernel):
    """TROT_GATHER_FILL=1: the conversion (factor_sectors), the walker gathers and the label sums give the default
    values: the fused measurement and the energies."""
    want = _measure(kind, kernel, 2, LEGACY)
    got = _measure(kind, kernel, 2, {**LEGACY, "GATHER_FILL": True})
    for name, a, b in zip(("energies", "energy") + NAMES, got, want):
        _close(a, b, rtol=1e-12, name=name)


@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("group", [4, 8])
def test_grouped_measurement_conversion(kind, group, monkeypatch):
    """TROT_MEASURE_CONVERT_GROUP (with TROT_MEASURE_CONVERT_CHUNK=0): the fused measurement of 8 walkers in 4 chunks,
    converted in groups of `group` walkers (2 groups / 1), gives the per-chunk conversion's values (each walker's
    conversion does not depend on the batch)."""
    h1, u = _model(kind)
    ham = _ham(h1, u)
    trial = _trial(kind, 4)
    walkers = _walkers(kind, np.random.default_rng(5), n=8)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))
    ctx = make_mps_meas_ops_hubbard(_plan(trial), energy_kernel="two_point",
                                    two_point=TwoPointSpec(("one_body",), 2),
                                    entanglement=EntanglementSpec((2, 3))).build_meas_ctx(ham, trial).measurement
    data = ctx.data()
    names = ("one_body", "entanglement", "spin_density")
    fused = meas_mps.fused_measurement(ctx, names, data)
    monkeypatch.setattr(engine, "MEASURE_CONVERT_CHUNK", 0)
    assert engine.convert_groups(8, 4) == 4  # grouping off (MEASURE_CONVERT_GROUP 0): one conversion per chunk

    def measure(g):  # a new function object per setting: the setting is read while tracing
        monkeypatch.setattr(engine, "MEASURE_CONVERT_GROUP", g)
        return [np.asarray(x) for x in jax.jit(lambda a, b, d: fused.chunked(a, b, d, 4))(ca, cb, data)]

    want = measure(0)
    got = measure(group)
    assert engine.convert_groups(8, 4) == 8 // group
    for name, a, b in zip(("energies",) + names, got, want):
        _close(a, b, rtol=1e-12, name=name)


def _run(patches, names=("one_body", "entanglement", "spin_density")):
    """A short complex run with the two_point energy and a separate measurement plan, the patches applied."""
    h1, u = _model("complex")
    with pytest.MonkeyPatch.context() as patch:
        for name, value in patches.items():
            patch.setattr(engine, name, value)
        prepared = prepare_mps_cpmc(sys=System(norb=L, nelec=NELEC, walker_kind="unrestricted"),
                                    params=_params("two_point", walker_channel_chi=2, measure_channel_chi=64,
                                                   orbital_plan="adaptive"),
                                    ham_data=_ham(h1, u), trial=_trial("complex", 14), verbose=False,
                                    two_point=TwoPointSpec(("one_body",), 0), entanglement=EntanglementSpec((3,)))
        return run_prepared(prepared, observable_names=names), names


def _assert_runs_close(result, reference, names):
    assert np.ptp(np.asarray(reference.block_energies)[1:]) > 1e-4, "the comparison needs a stochastic run"
    np.testing.assert_allclose(np.asarray(result.block_energies), np.asarray(reference.block_energies), rtol=1e-8)
    np.testing.assert_allclose(np.asarray(result.block_weights), np.asarray(reference.block_weights), rtol=1e-8)
    for name in names:
        np.testing.assert_allclose(np.asarray(result.block_observables[name]),
                                   np.asarray(reference.block_observables[name]), atol=1e-8, err_msg=name)


def test_rewrites_give_the_same_run():
    """Both rewrites together: a whole complex run (propagation, population control on the energies, observables)
    gives the default run's blocks to rounding."""
    reference, names = _run(LEGACY)
    result, _ = _run({**LEGACY, "FAMILY_CLOSE": "right", "GATHER_FILL": True})
    _assert_runs_close(result, reference, names)


# ---------------------------------------------------------------------------------------------------------------------
# The CUDA kernel (GPU)
# ---------------------------------------------------------------------------------------------------------------------

@GPU
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_kernel_site_steps(kind, variant, monkeypatch):
    """site_apply and site_marginal on every plain site and every family step, one walker and batched over walkers
    (vmap with the trial blocks unbatched) and over a stack of environments inside the walkers' vmap (the families'
    nesting), against the default path; for every variant setting (VARIANTS), each of which must take some site."""
    _set_variant(monkeypatch, variant)
    s = _Setup(kind)
    pads = s.layout.pads
    itemsize = 16 if kind == "complex" else 8
    tiles = []

    def apply(E, sp, blocks, forward):  # site plans are host data: closed over, not traced
        return jax.jit(lambda e, b: sector_kernel.site_apply(e, sp, b, forward))(E, blocks)

    for site, parts in enumerate(s.parts):
        sp, blocks = parts[0]
        E, R = s.lefts[site], s.right[site + 1]
        tiles.append(sector_kernel._tile(*sector_kernel._shapes(E, blocks, True), itemsize))
        _close(apply(E, sp, blocks, True), s.lefts[site + 1], name=f"left {site}")
        _close(apply(R, sp, blocks, False), s.right[site], name=f"right {site}")
        Y = engine._local(E, parts[0])
        marginal = np.sum(np.asarray(Y) * np.asarray(R)[sp.dst], axis=(1, 2, 3)) @ sp.onehot
        got = jax.jit(lambda e, b, r: sector_kernel.site_marginal(e, sp, b, r))(E, blocks, R)
        _close(got, marginal, name=f"marginal {site}")
        scale = jnp.asarray([1.0, -0.7, 0.3, 2.0])
        want = engine._gathered([scale[sp.physical][:, None, None, None] * Y], parts, "into", pads[site + 1])
        _close(jax.jit(lambda e, b, d: sector_kernel.site_apply(e, sp, b, True, d))(E, blocks, scale), want,
               name=f"scaled {site}")

        # batched: two walkers (the second's E, Wa and Wb halved), the trial blocks shared; then a stack of three
        # environments per walker inside the walkers' vmap
        Wa, Wb, F = blocks
        Es, Was, Wbs = (jnp.stack([x, 0.5 * x]) for x in (E, Wa, Wb))
        Rs = jnp.stack([R, 2.0 * R])
        got = jax.jit(jax.vmap(lambda e, a, b: sector_kernel.site_apply(e, sp, (a, b, F), True)))(Es, Was, Wbs)
        _close(got[0], s.lefts[site + 1], name=f"batched left {site}")
        _close(got[1], 0.125 * np.asarray(s.lefts[site + 1]), name=f"batched left {site}, walker 2")
        got = jax.jit(jax.vmap(lambda r, a, b: sector_kernel.site_marginal(E, sp, (a, b, F), r)))(Rs, Was, Wbs)
        _close(got[0], marginal, name=f"batched marginal {site}")
        _close(got[1], 0.5 * marginal, name=f"batched marginal {site}, walker 2")

        def stacked(stack, a, b):
            return jax.vmap(lambda e: sector_kernel.site_apply(e, sp, (a, b, F), True))(stack)
        stacks = jnp.stack([jnp.stack([E, 2.0 * E, -E]), jnp.stack([E, E, E])])
        got = jax.jit(jax.vmap(stacked))(stacks, Was, Wbs)
        _close(got[0, 1], 2.0 * np.asarray(s.lefts[site + 1]), name=f"stacked left {site}")
        _close(got[0, 2], -np.asarray(s.lefts[site + 1]), name=f"stacked left {site}, member 3")
        _close(got[1, 2], 0.25 * np.asarray(s.lefts[site + 1]), name=f"stacked left {site}, walker 2")

    for name, sp, blocks, E, forward, out_pads, want in s.family_steps():
        _close(apply(E, sp, blocks, forward), want, name=name)

    print(f"{variant}: (Kt, qmax) per site {tiles}")
    assert all(t is not None for t in tiles)
    wanted = VARIANTS[variant]["VARIANT"]
    if wanted >= 2:
        assert any(t[2] == wanted for t in tiles), f"variant {wanted} took no site"
        # job 7465331: a 4 KB budget still left one tile per site
        if variant in ("v2-tiles", "v3-tiles", "v4-tiles", "v5-tiles"):
            assert any(-(-int(pads[site + 1][2]) // t[0]) > 1 for site, t in enumerate(tiles) if t[1] is not None)


@GPU
@pytest.mark.parametrize("kind,variant", [("real", "v2"), ("complex", "v3"), ("complex", "v4-tiles"),
                                         ("complex", "v5")])
def test_kernel_stack_writes_survivors_and_opening(kind, variant, monkeypatch):
    _set_variant(monkeypatch, variant)
    setup = _Setup(kind)
    sp, blocks = setup.parts[2][0]
    E = setup.lefts[2]
    stacks = jnp.stack([jnp.stack([E, 2 * E, 3 * E]), jnp.stack([-E, 4 * E, -2 * E])])
    lefts = jnp.stack([E, -3 * E])

    def update(stack, left, first, fused):
        part = (sp, blocks)
        if fused:
            out = sector_kernel.site_apply_stack(stack, first, part, left, part)
            assert out is not None, "rebuild the CUDA library with TrotSectorApplyStack"
            return out
        moved = jax.vmap(lambda e: sector_kernel.site_apply(e, sp, blocks))(stack[first:])
        opened = sector_kernel.site_apply(left, sp, blocks)
        return jnp.concatenate((moved, opened[None]))

    for first in (0, 1, 2):
        want = jax.jit(jax.vmap(lambda s, e: update(s, e, first, False)))(stacks, lefts)
        got = jax.jit(jax.vmap(lambda s, e: update(s, e, first, True)))(stacks, lefts)
        np.testing.assert_array_equal(got, want)


@GPU
@pytest.mark.parametrize("kind,pairs,variant", [("real", "range", "v2"), ("complex", "hopping", "v4")])
def test_kernel_stack_matches_two_point_measurement(kind, pairs, variant, monkeypatch):
    _set_variant(monkeypatch, variant)
    patches = {**PRODUCTION, "TWO_POINT_PAIRS": pairs}
    want = _measure(kind, "two_point", 2, {**patches, "SECTOR_STACK": False})
    apply_stack = sector_kernel.site_apply_stack
    used = []

    def record(*args):
        result = apply_stack(*args)
        used.append(result is not None)
        return result

    monkeypatch.setattr(sector_kernel, "site_apply_stack", record)
    got = _measure(kind, "two_point", 2, {**patches, "SECTOR_STACK": True})
    assert any(used), "the fused measurement must exercise the new CUDA handler"
    for name, actual, expected in zip(("energies", "energy") + NAMES, got, want):
        _close(actual, expected, rtol=1e-12, name=name)


@GPU
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("variant", ["v2", "v2-tiles", "v2-q4", "v2-m3", "v3", "v3-tiles", "v4", "v4-tiles", "v4-m3",
                                     "v5", "v5-tiles", "v5-u8"])
def test_kernel_variant2_is_variant1(kind, variant):
    """Variant 2 sums every entry in variant 1's order: the written environments (left, right, scaled, the family steps)
    equal variant 1's to rounding of the last bit, the marginals (dot products in another order) to 1e-12. Variant 3
    adds y1's sums over k in interleaved parts (another order): its environments to 1e-12."""
    exact = 1e-14 if variant.startswith("v2") else 1e-12
    s = _Setup(kind)

    def both(fn, *args):
        out = []
        for v in ("v1", variant):
            with pytest.MonkeyPatch.context() as patch:
                _set_variant(patch, v)
                # a new function object per variant: jit's trace caches are keyed on it, and the variant is read while
                # tracing
                out.append(np.asarray(jax.jit(lambda *a: fn(*a))(*args)))
        return out

    scale = jnp.asarray([1.0, -0.7, 0.3, 2.0])
    for site, parts in enumerate(s.parts):
        sp, blocks = parts[0]
        E, R = s.lefts[site], s.right[site + 1]
        for name, fn, args, rtol in (
                ("left", lambda e, b: sector_kernel.site_apply(e, sp, b, True), (E, blocks), exact),
                ("right", lambda r, b: sector_kernel.site_apply(r, sp, b, False), (R, blocks), exact),
                ("scaled", lambda e, b, d: sector_kernel.site_apply(e, sp, b, True, d), (E, blocks, scale), exact),
                ("marginal", lambda e, b, r: sector_kernel.site_marginal(e, sp, b, r), (E, blocks, R), 1e-12)):
            want, got = both(fn, *args)
            _close(got, want, rtol=rtol, name=f"{name} {site}")
    for name, sp, blocks, E, forward, out_pads, _ in s.family_steps():
        want, got = both(lambda e, b: sector_kernel.site_apply(e, sp, b, forward), E, blocks)
        _close(got, want, rtol=exact, name=name)


@GPU
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("kernel", ["blocked", "two_point"])
@pytest.mark.parametrize("variant", ["v1", "v2", "v3", "v4", "v5"])
def test_kernel_measurement(kind, kernel, variant, monkeypatch):
    """TROT_SECTOR_KERNEL=1 (with either closing): the fused measurement and kernels.energies equal the default."""
    _set_variant(monkeypatch, variant)
    want = _measure(kind, kernel, 2, LEGACY)
    for close in ("move", "right"):
        got = _measure(kind, kernel, 2, {**LEGACY, "SECTOR_KERNEL": True, "FAMILY_CLOSE": close})
        for name, a, b in zip(("energies", "energy") + NAMES, got, want):
            _close(a, b, rtol=1e-10, name=f"{close} {name}")


@GPU
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("variant", ["v1", "v2", "v2-fused", "v3-fused", "v4", "v4-fused", "v5", "v5-fused"])
def test_kernel_overlaps_and_steps(kind, variant, monkeypatch):
    """TROT_SECTOR_KERNEL=1: overlaps (left_contract), the right environments and the step with its field sweep
    (site_marginal and the scaled site_apply) equal the default."""
    _set_variant(monkeypatch, variant.removesuffix("-fused"))  # v2-fused: TROT_FIELD_FUSED in the kernel run
    h1, u = _model(kind)
    trial = _trial(kind, 6)
    walkers = _walkers(kind, np.random.default_rng(7), n=5)
    ca, cb = (jnp.asarray(np.stack([w[s] for w in walkers])) for s in (0, 1))
    randoms = jnp.asarray(np.random.default_rng(8).random((len(walkers), L)))

    def run(flag):
        with pytest.MonkeyPatch.context() as patch:
            for name, value in LEGACY.items():
                patch.setattr(engine, name, value)
            patch.setattr(engine, "SECTOR_KERNEL", flag)
            patch.setattr(engine, "FIELD_FUSED", flag and variant.endswith("-fused"))
            plan = _plan(trial)
            ctx = make_mps_meas_ops_hubbard(plan, energy_kernel="two_point").build_meas_ctx(_ham(h1, u), trial)
            kernels = ctx.kernels
            hs = jnp.asarray(np.array([[1.3, 0.8], [0.7, 1.25]]))
            data = engine.DeviceData(ctx.data().trial, ctx.data().htrial, (), None, hs)
            overlaps = jax.jit(kernels.overlaps)(ca, cb, data)
            step = jax.jit(lambda a, b, r, d: kernels.step_batch(a, b, r, True, d, 1e-8))(ca, cb, randoms, data)
            return [np.asarray(overlaps)] + [np.asarray(x) for x in step]

    want, got = run(False), run(True)
    for name, a, b in zip(("overlaps", "ca", "cb", "now", "after", "factor", "nodes"), got, want):
        _close(a, b, rtol=1e-10, name=name)


@GPU
def test_kernel_gives_the_same_run():
    """The kernel with both rewrites: a whole complex run gives the default run's blocks to rounding."""
    reference, names = _run(LEGACY)
    result, _ = _run(PRODUCTION)
    _assert_runs_close(result, reference, names)


@GPU
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("variant", ["v2", "v3", "v4", "v5"])
def test_kernel_variant2_gives_the_same_run(fused, variant, monkeypatch):
    """The production settings with both kernels' variant 2 (TROT_SECTOR_KERNEL_VARIANT=2,
    TROT_FACTOR_KERNEL_VARIANT=2), and with the fused field-sweep step (TROT_FIELD_FUSED): a whole complex run gives
    the default run's blocks to rounding."""
    from trot.gmps import factor_kernel

    reference, names = _run(LEGACY)
    _set_variant(monkeypatch, variant)
    monkeypatch.setattr(factor_kernel, "VARIANT", 2)
    result, _ = _run({**PRODUCTION, "FIELD_FUSED": fused})
    _assert_runs_close(result, reference, names)


@GPU
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("qmax_cap", [1, 2])
@pytest.mark.parametrize("variant", ["v2", "v3", "v4", "v5"])
def test_kernel_field_pair(kind, qmax_cap, variant, monkeypatch):
    """site_apply_dual (the fused field-sweep step) on every plain site, one walker and two (vmap): both candidate
    environments equal site_apply with each field's diagonal (the same sums: to the last bits), and the proposals
    equal diagonal @ site_marginal (dot products in another order: 1e-12)."""
    _set_variant(monkeypatch, variant)
    monkeypatch.setattr(sector_kernel, "DUAL_QMAX_CAP", qmax_cap)
    monkeypatch.setattr(sector_kernel, "DUAL_UMAX_CAP", qmax_cap)  # variant 5: units per warp
    s = _Setup(kind)
    diagonal = jnp.asarray(np.array([[1.0, 1.3, 0.8, 1.04], [1.0, 0.7, 1.25, 0.875]]))
    taken = 0
    for site, parts in enumerate(s.parts):
        sp, blocks = parts[0]
        E, R = s.lefts[site], s.right[site + 1]
        got = jax.jit(lambda e, b, r, d: sector_kernel.site_apply_dual(e, sp, b, r, d))(E, blocks, R, diagonal)
        if got is None:
            continue
        taken += 1
        for f in range(2):
            want = jax.jit(lambda e, b, d: sector_kernel.site_apply(e, sp, b, True, d))(E, blocks, diagonal[f])
            _close(got[f], want, rtol=1e-13, name=f"field {f} environment {site}")
        marginal = jax.jit(lambda e, b, r: sector_kernel.site_marginal(e, sp, b, r))(E, blocks, R)
        _close(got[2], np.asarray(diagonal) @ np.asarray(marginal), rtol=1e-12, name=f"proposals {site}")

        Wa, Wb, F = blocks  # two walkers, the second's E, Wa and Wb halved; R the same
        Es, Was, Wbs = (jnp.stack([x, 0.5 * x]) for x in (E, Wa, Wb))
        both = jax.jit(jax.vmap(lambda e, a, b: sector_kernel.site_apply_dual(e, sp, (a, b, F), R, diagonal)))(
            Es, Was, Wbs)
        for f in range(2):
            _close(both[f][0], got[f], rtol=1e-13, name=f"batched field {f} {site}")
            _close(both[f][1], 0.125 * np.asarray(got[f]), rtol=1e-13, name=f"batched field {f} {site}, walker 2")
        _close(both[2][1], 0.125 * np.asarray(got[2]), rtol=1e-12, name=f"batched proposals {site}, walker 2")
    assert taken == len(s.parts), "the fused step took no site (library without TrotSectorApply2Dual?)"
