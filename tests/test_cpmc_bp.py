"""Back-propagated spin correlations of trot's determinant CPMC (trot/prop/cpmc_bp.py), against explicit Fock-space
operators (tests/helpers/complex_fock.py: Jordan-Wigner signs, no Wick, no orbitals):

- spin_corr_from_green: the mixed <S^z S^z> and <S^x S^x + S^y S^y> of a GHF trial and a UHF walker, and the overlap
  sign convention of _slog_overlap;
- back_propagate + walker_spin_corr: the left state <T|B_n ... B_1| of one and of two determinants (relative weights
  through the orthonormalizations' det R) and the per-walker BP estimates;
- run_cpmc_bp: the same walk as trot.prop.blocks.block (block energies, weights, final walkers, the mixed <S^z S^z>
  of trot's GHF density correlations), every BP window's estimate recomputed in Fock space from its stored ancestors,
  fields and end weights, and the ancestors propagated along the fields give the end walkers (the comb moved
  ancestors and histories with their walkers).

    python -m pytest tests/test_cpmc_bp.py
"""

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from tests.helpers import complex_fock as cf
from trot.core.ops import o_density_corr
from trot.core.system import System
from trot.driver import make_run_blocks
from trot.gmps import det_cpmc_8x8 as det
from trot.ham.hubbard import HamHubbard
from trot.meas.ghf import make_ghf_meas_ops_hubbard
from trot.prop import blocks, cpmc_bp, cpmc_slow
from trot.prop.types import QmcParams
from trot.trial.ghf import GhfTrial, calc_green_u, make_ghf_trial_ops


# ---------------------------------------------------------------- Fock-space oracles

def ghf_vector(C, L):
    assert C.shape[0] == 2 * L
    return cf.ghf_vector(C)


def spin_ops(L):
    sz = [0.5 * (cf.number(L, i, 0) - cf.number(L, i, 1)) for i in range(L)]
    sp = [cf.cdag(L, i, 0) @ cf.c(L, i, 1) for i in range(L)]  # S^+_i
    sm = [cf.cdag(L, i, 1) @ cf.c(L, i, 0) for i in range(L)]  # S^-_i
    return sz, sp, sm


def fock_spin_corr(left, right, L, ops=None):
    """(zz, xy) = <left|S^z_i S^z_j|right> / <left|right>, (<S^+_i S^-_j> + <S^-_i S^+_j>) / 2 likewise, as
    <A^+_i left|B_j right> (S^z Hermitian, (S^+)^+ = S^-)."""
    sz, sp, sm = ops or spin_ops(L)
    overlap = np.vdot(left, right)

    def pair(A_dag_left, B_right):
        return np.array([[np.vdot(a, b) for b in B_right] for a in A_dag_left]) / overlap

    zz = pair([o @ left for o in sz], [o @ right for o in sz])
    pm = pair([o @ left for o in sm], [o @ right for o in sm])  # <S^+_i S^-_j>: (S^+_i)^+ = S^-_i
    mp = pair([o @ left for o in sp], [o @ right for o in sp])
    return np.real(zz), np.real(0.5 * (pm + mp))


def fock_propagators(h1, dt, hs, L, idx=None):
    """(E, D): E = exp(-dt K / 2) (K = sum_ij h1_ij c+_i c_j, both spins) as a dense matrix on the basis states idx
    (default all), and D(f) the diagonal of prod_i hs[f_i, up]^n_i,up hs[f_i, dn]^n_i,dn."""
    occ = cf.occupations(L)
    idx = np.arange(4**L) if idx is None else idx
    K = cf.hamiltonian(h1, 0.0)[idx][:, idx].toarray().real
    E = scipy.linalg.expm(-0.5 * dt * K)
    occ = occ[idx]
    hs = np.asarray(hs)

    def D(f):
        f = np.asarray(f, dtype=int)
        return np.prod(hs[f, 0][None, :] ** occ[:, 0::2] * hs[f, 1][None, :] ** occ[:, 1::2], axis=1)

    return E, D


def back_propagate_fock(T, fields, E, D):
    """B_1 ... B_n T for one walker's fields (n_blocks, n_steps, n_sites), B = E D(f) E (real symmetric)."""
    for fb in fields[::-1]:
        for f in fb[::-1]:
            T = E @ (D(f) * (E @ T))
    return T


def forward_fock(phi, fields, E, D):
    for fb in fields:
        for f in fb:
            phi = E @ (D(f) * (E @ phi))
    return phi


def random_orthonormal(rng, rows, cols):
    return np.linalg.qr(rng.standard_normal((rows, cols)))[0]


# ---------------------------------------------------------------- spin_corr_from_green, back_propagate

def test_spin_corr_from_green_and_the_overlap_match_the_fock_space():
    """A GHF trial (2 L x 3, no S_z symmetry) and a UHF walker (2 + 1 electrons) on 4 sites: the mixed zz and xy,
    diagonals included, and the overlap's sign and size."""
    L, rng = 4, np.random.default_rng(5)
    C = random_orthonormal(rng, 2 * L, 3)
    wu, wd = rng.standard_normal((L, 2)), rng.standard_normal((L, 1))
    trial, walker = ghf_vector(C, L), cf.sd_vector(wu, wd)
    zz, xy = cpmc_bp.spin_corr_from_green(calc_green_u((jnp.asarray(wu), jnp.asarray(wd)), GhfTrial(jnp.asarray(C))),
                                          L)
    zz_ref, xy_ref = fock_spin_corr(trial, walker, L)
    np.testing.assert_allclose(np.asarray(zz), zz_ref, atol=1e-11)
    np.testing.assert_allclose(np.asarray(xy), xy_ref, atol=1e-11)
    sign, logabs = cpmc_bp._slog_overlap(jnp.asarray(wu), jnp.asarray(wd), jnp.asarray(C))
    assert float(sign) * np.exp(float(logabs)) == pytest.approx(np.vdot(trial, walker).real, rel=1e-11)


def test_back_propagate_and_walker_spin_corr_match_the_fock_space():
    """Two GHF determinants (ci 0.7, -0.4) propagated backwards along three walkers' random fields (2 blocks of 3
    steps, random positive HS factors) on 4 sites: each V_d s_d is the Fock-space B_1 ... B_n T_d (s_d = sign exp(log
    |s|) the orthonormalizations' det R), and the per-walker BP (zz, xy) of the sum equals Fock's; one determinant
    alone too (its own normalization drops out)."""
    L, nelec, dt, rng = 4, (2, 1), 0.1, np.random.default_rng(9)
    h1 = rng.standard_normal((L, L))
    h1 = h1 + h1.T
    hs = np.exp(0.3 * rng.standard_normal((2, 2)))
    n_blocks, n_steps, nw = 2, 3, 3
    fields = rng.integers(0, 2, size=(n_blocks, n_steps, nw, L))
    mos = np.stack([random_orthonormal(rng, 2 * L, sum(nelec)) for _ in range(2)])
    ci = np.array([0.7, -0.4])
    wu, wd = rng.standard_normal((nw, L, nelec[0])), rng.standard_normal((nw, L, nelec[1]))
    E1 = scipy.linalg.expm(-0.5 * dt * h1)
    V, sign, logabs = jax.vmap(cpmc_bp.back_propagate, in_axes=(0, None, None, None))(
        jnp.asarray(mos), jnp.asarray(fields, dtype=jnp.int8), jnp.asarray(E1), jnp.asarray(hs))
    V, sign, logabs = np.asarray(V), np.asarray(sign), np.asarray(logabs)
    np.testing.assert_allclose(np.swapaxes(V, -1, -2) @ V, np.broadcast_to(np.eye(3), V.shape[:2] + (3, 3)),
                               atol=1e-12)
    E, D = fock_propagators(h1, dt, hs, L)
    ops = spin_ops(L)
    zz, xy = cpmc_bp.walker_spin_corr((jnp.asarray(wu), jnp.asarray(wd)), jnp.asarray(ci), jnp.asarray(V),
                                      (jnp.asarray(sign), jnp.asarray(logabs)))
    zz1, xy1 = cpmc_bp.walker_spin_corr((jnp.asarray(wu), jnp.asarray(wd)), jnp.ones(1), jnp.asarray(V[:1]),
                                        (jnp.asarray(sign[:1]), jnp.asarray(logabs[:1])))
    for k in range(nw):
        lefts = [back_propagate_fock(ghf_vector(mos[d], L), fields[:, :, k], E, D) for d in range(2)]
        for d in range(2):
            got = sign[d, k] * np.exp(logabs[d, k]) * ghf_vector(V[d, k], L)
            np.testing.assert_allclose(got, lefts[d], atol=1e-10 * np.abs(lefts[d]).max())
        walker = cf.sd_vector(wu[k], wd[k])
        zz_ref, xy_ref = fock_spin_corr(ci[0] * lefts[0] + ci[1] * lefts[1], walker, L, ops)
        np.testing.assert_allclose(np.asarray(zz[k]), zz_ref, atol=1e-10)
        np.testing.assert_allclose(np.asarray(xy[k]), xy_ref, atol=1e-10)
        zz_ref, xy_ref = fock_spin_corr(lefts[0], walker, L, ops)
        np.testing.assert_allclose(np.asarray(zz1[k]), zz_ref, atol=1e-10)
        np.testing.assert_allclose(np.asarray(xy1[k]), xy_ref, atol=1e-10)


# ---------------------------------------------------------------- run_cpmc_bp

SIDE, NELEC, U, DT = 3, (2, 1), 4.0, 0.05


@pytest.fixture(scope="module")
def bp_run():
    """The open 3x3 with 2 + 1 electrons at U = 4: a perturbed free-electron determinant turned by 90 degrees (a GHF
    trial), 6 walkers, 1 + 6 blocks of 3 steps at dt 0.05, BP lengths 1 and 2 blocks; the same start through
    run_cpmc_bp and through trot's jitted blocks.block scan."""
    L = SIDE * SIDE
    h1 = det.square_h1(SIDE)
    rng = np.random.default_rng(3)
    levels, vectors = np.linalg.eigh(h1)
    Ca = np.linalg.qr(vectors[:, :2] + 0.3 * rng.standard_normal((L, 2)))[0]
    Cb = np.linalg.qr(vectors[:, :1] + 0.3 * rng.standard_normal((L, 1)))[0]
    mo = det.ghf_orbitals(Ca, Cb, 90)
    sys_ = System(norb=L, nelec=NELEC, walker_kind="unrestricted")
    ham = HamHubbard(h1=jnp.asarray(h1), u=U)
    trial = GhfTrial(mo_coeff=jnp.asarray(mo))
    trial_ops, meas_ops = make_ghf_trial_ops(sys_), make_ghf_meas_ops_hubbard(sys_)
    params = QmcParams(n_walkers=6, n_blocks=6, n_eql_blocks=1, dt=DT, n_prop_steps=3, seed=4, n_chunks=1,
                       weight_floor=1e-8)
    prop_ops = cpmc_slow.make_prop_ops(ham, "unrestricted")
    prop_ctx = prop_ops.build_prop_ctx(ham, None, params)
    meas_ctx = meas_ops.build_meas_ctx(ham, trial)
    state0 = prop_ops.init_prop_state(sys=sys_, ham_data=ham, trial_ops=trial_ops, trial_data=trial,
                                      meas_ops=meas_ops, params=params, meas_ctx=meas_ctx)
    res = cpmc_bp.run_cpmc_bp(sys=sys_, params=params, ham_data=ham, trial_data=trial, meas_ops=meas_ops,
                              meas_ctx=meas_ctx, prop_ctx=prop_ctx, state=state0, bp_blocks=(1, 2),
                              log=lambda s: None, keep_windows=True)
    run_blocks = make_run_blocks(block_fn=blocks.block, sys=sys_, params=params, trial_ops=trial_ops,
                                 meas_ops=meas_ops, prop_ops=prop_ops, observable_names=(o_density_corr,))
    final, scalars, obs = run_blocks(state0, ham_data=ham, trial_data=trial, meas_ctx=meas_ctx, prop_ctx=prop_ctx,
                                     n_blocks=params.n_eql_blocks + params.n_blocks)
    return dict(L=L, h1=h1, mo=mo, res=res, final=final, scalars=scalars, obs=obs, prop_ctx=prop_ctx)


def test_run_cpmc_bp_walks_as_trot_blocks(bp_run):
    res, scalars = bp_run["res"], bp_run["scalars"]
    e_ref, w_ref = np.asarray(scalars["energy"]), np.asarray(scalars["weight"])
    assert res["block_energies"].shape == e_ref.shape == (7,)
    assert np.ptp(e_ref) > 1e-4, "the comparison needs a genuinely stochastic run"
    np.testing.assert_allclose(res["block_energies"], e_ref, rtol=1e-10, atol=0)
    np.testing.assert_allclose(res["block_weights"], w_ref, rtol=1e-10, atol=0)
    for a, b in zip(res["final_state"].walkers, bp_run["final"].walkers):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-11)
    # the mixed <S^z S^z> from spin_corr_from_green = trot's GHF density correlations 1/4 (uu - ud - du + dd)
    np.testing.assert_allclose(res["zz_mixed"], det.szsz_from_density_corr(np.asarray(bp_run["obs"][0])),
                               atol=1e-11)


def test_bp_windows_match_the_fock_space(bp_run):
    """Windows restart after the longest length (6 sampling blocks, length 2: 3 windows, ends at blocks 2, 4, 6 for
    length 2 and 1, 3, 5 for length 1). For every window end: the ancestors propagated along their stored fields are
    the end walkers (up to normalization), and the stored BP (zz, xy) is the weighted Fock-space BP estimate."""
    L, res = bp_run["L"], bp_run["res"]
    assert list(res["bp"][2]["end_block"]) == [2, 4, 6] and list(res["bp"][1]["end_block"]) == [1, 3, 5]
    assert len(res["windows"]) == 3
    prop_ctx = bp_run["prop_ctx"]
    idx = cf.sector_indices(L, *NELEC)
    E, D = fock_propagators(bp_run["h1"], DT, np.asarray(prop_ctx.hs_constant), L, idx)
    T = ghf_vector(bp_run["mo"], L)[idx]
    ops = spin_ops(L)
    full = np.zeros(4**L, dtype=complex)

    def embed(v):
        out = full.copy()
        out[idx] = v
        return out

    checked = 0
    for w, window in enumerate(res["windows"]):
        for j, end in window["ends"].items():
            wu, wd = end["snapshot"]
            eu, ed = end["walkers"]
            fields = end["fields"]  # (j, n_steps, nw, L)
            assert fields.shape[0] == j
            num_zz, num_xy, total = 0.0, 0.0, 0.0
            for k in range(len(end["weights"])):
                phi = cf.sd_vector(wu[k], wd[k])[idx]
                moved = forward_fock(phi, fields[:, :, k], E, D)
                target = cf.sd_vector(eu[k], ed[k])[idx]
                cos = abs(np.vdot(moved, target)) / (np.linalg.norm(moved) * np.linalg.norm(target))
                assert cos == pytest.approx(1.0, abs=1e-10), (w, j, k)
                left = back_propagate_fock(T, fields[:, :, k], E, D)
                zz, xy = fock_spin_corr(embed(left), embed(phi), L, ops)
                num_zz, num_xy = num_zz + end["weights"][k] * zz, num_xy + end["weights"][k] * xy
                total += end["weights"][k]
            np.testing.assert_allclose(end["zz"], num_zz / total, atol=1e-9)
            np.testing.assert_allclose(end["xy"], num_xy / total, atol=1e-9)
            checked += 1
    assert checked == 6
    for j in (1, 2):
        assert res["bp"][j]["zz"].shape == (3, L, L) and np.all(res["bp"][j]["weight"] > 0)
