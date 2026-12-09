"""MPS-CPMC on the torus: a square lattice periodic along both sides.

The engine takes any h1: the local energy contracts the walkers with the automaton MPO of
trot.meas.mps.hubbard_mpo_from_h1 (on the fly, or as the stored H|trial> made with it), and the propagation multiplies
the walkers' orbitals by trot's exp(-dt K/2). The other tests wrap at most one side (an antiperiodic chain, a 2 x 4
ladder periodic along y). Here the 3 x 3 torus, every site with four distinct neighbours (in the chain order y * 3 + x
the x-wrap bonds are 2 sites apart and the y-wrap bonds 6, so several wrap channels are open across most cuts), at
2 + 2 electrons, and the lattice flag of the production script ex_6x6_doped_diag.py (--boundary):

- ex_6x6_doped_diag.hubbard_h1(side, boundary) is trot's square_hopping_matrix and the bonds of the block2 torus scripts
  (slurm/dmrg_trial_<L>x<L>_block2_pbc.py); load_trial takes a torus trial for the torus and names both lattices when
  the trial was made for another one;
- overlaps and local energies of diffused, non-orthonormal walkers for a non-eigenstate trial equal exact enumeration,
  with the stored H|trial> and with the production kernels (dense walker legs, the energy through the MPO);
- with the exact ground state as the trial every block energy is E_0 (zero variance) whatever the walker and
  measurement bonds: the kernels' Hamiltonian is the torus's, wrap bonds included;
- plain trot CPMC with a determinant trial and the same run with the determinant as an MPS (maximal plan, nothing
  truncated) agree block for block: overlaps, local energies and the propagation on the torus.
"""

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from tests.helpers import hubbard_fock as hf
from tests.test_mps_cpmc import (
    U,
    _assert_identical_runs,
    _determinant,
    _determinant_energy,
    _exact_trial,
    _mps_side,
    _noisy_trial,
    _params,
    _run,
    _sd_side,
    _system,
)
from trot.gmps import ex_6x6_doped_diag as ex
from trot.gmps import trials
from trot.gmps.driver import make_mps_cpmc_ops
from trot.gmps.trial_files import save_trial_file
from trot.ham.hubbard import HamHubbard, square_hopping_matrix
from trot.trial.mps import make_mps_trial, mps_trial_from_sd

SIDE, NELEC = 3, (2, 2)  # sector dimension 36^2 = 1296: dense enumeration, an eigh-exact ground state
N_SITES = SIDE * SIDE


def _block2_torus(L):
    """The torus of slurm/dmrg_trial_<L>x<L>_block2_pbc.py: row-major sites, the OBC bonds, then the x- and y-wraps."""
    bonds = [(y * L + x, y * L + x + 1) for y in range(L) for x in range(L - 1)]
    bonds += [(y * L + x, (y + 1) * L + x) for y in range(L - 1) for x in range(L)]
    bonds += [(y * L + L - 1, y * L) for y in range(L)]
    bonds += [((L - 1) * L + x, x) for x in range(L)]
    h1 = np.zeros((L * L, L * L))
    for i, j in bonds:
        h1[i, j] = h1[j, i] = -1.0
    return h1


@pytest.fixture(scope="module")
def torus():
    h1 = ex.hubbard_h1(SIDE, boundary="periodic")
    e0, trial = _exact_trial(h1, NELEC)
    return dict(h1=h1, e0=e0, trial=trial, ham=HamHubbard(h1=jnp.asarray(h1), u=U), sys=_system(N_SITES, NELEC))


# ---------------------------------------------------------------------------------------------
# The production script's lattice
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("boundary", ["open", "periodic", "antiperiodic"])
@pytest.mark.parametrize("side", [3, 4, 6, 8])
def test_production_lattice_is_trots_square_lattice(side, boundary):
    """hubbard_h1(side, boundary) is square_hopping_matrix(side, side, 1, boundary, boundary) entry for entry (the open
    one the default, as before), describe_h1 names it lattice_name(side, boundary), a torus gives every site four
    neighbours, and the periodic one is the block2 torus scripts' h1."""
    h1 = ex.hubbard_h1(side, boundary=boundary)
    np.testing.assert_array_equal(h1, square_hopping_matrix(side, side, 1.0, boundary, boundary))
    assert trials.describe_h1(h1).name == ex.lattice_name(side, boundary)
    degree = np.count_nonzero(h1, axis=1)
    assert degree.max() == 4 and (degree.min() == 2 if boundary == "open" else degree.min() == 4)
    if boundary == "open":
        np.testing.assert_array_equal(ex.hubbard_h1(side), h1)
    if boundary == "periodic":
        np.testing.assert_array_equal(h1, _block2_torus(side))
    if boundary == "antiperiodic":  # the wrap bonds change sign, nothing else
        np.testing.assert_array_equal(np.abs(h1), np.abs(ex.hubbard_h1(side, boundary="periodic")))
        assert np.count_nonzero(h1 > 0) == 4 * side
    with pytest.raises(ValueError):
        ex.hubbard_h1(2, boundary="periodic")  # a wrapped side of 2 would double its bonds
    with pytest.raises(ValueError):
        ex.hubbard_h1(side, boundary="twisted")


def test_load_trial_takes_a_torus_trial_only_for_the_torus(tmp_path, torus):
    """A trial file of the 3x3 torus loads with the torus h1 (rotated 90 as the production runs, or not) and is refused
    for the open lattice, with both lattices named."""
    trial = torus["trial"]
    psi = hf.mps_sector_amplitudes([np.asarray(A) for A in trial.tensors], *NELEC)
    path = tmp_path / "torus_trial.npz"
    save_trial_file(path, [np.asarray(A) for A in trial.tensors], trial.charge_arrays(), h1=torus["h1"], u=8.0,
                    nelec=NELEC, rdm1=hf.dense_rdm1(psi, N_SITES, *NELEC), energy=torus["e0"])
    for rotation in (90.0, 0.0):
        loaded, htrial, nelec = ex.load_trial(path, rotation, h1=ex.hubbard_h1(SIDE, boundary="periodic"), u=8.0,
                                              with_htrial=False)
        assert nelec == NELEC and htrial is None and len(loaded.tensors) == N_SITES
    with pytest.raises(SystemExit, match=r"sq3x3pp with U = 8, this run's sq3x3oo"):
        ex.load_trial(path, 90.0, h1=ex.hubbard_h1(SIDE), u=8.0, with_htrial=False)


# ---------------------------------------------------------------------------------------------
# The engine on the torus
# ---------------------------------------------------------------------------------------------

ENUMERATION = {
    "blocked": dict(),  # maximal plan, exact walkers, the stored H|trial>
    "dense-mpo": dict(walker_channel_chi=64, measure_channel_chi=64, energy_kernel="mpo", walker_conversion="dense"),
}


@pytest.mark.parametrize("variant", list(ENUMERATION))
def test_overlaps_and_energies_match_enumeration_on_the_torus(torus, variant):
    """Diffused, non-orthonormal walkers and a non-eigenstate trial: the engine's <T|W> and <T|H|W>/<T|W> equal exact
    enumeration with the torus Hamiltonian, for the stored H|trial> and for the production kernels (dense legs at a
    bond far above 9 sites' needs, the energy through the MPO)."""
    trial = _noisy_trial(torus["trial"], NELEC, seed=5)
    params = _params(**ENUMERATION[variant])
    ops = make_mps_cpmc_ops(torus["ham"], trial, torus["sys"], params)
    meas_ctx = ops.meas_ops.build_meas_ctx(torus["ham"], trial)
    rng = np.random.default_rng(3)
    walkers = [(hf.nonorthonormal(a, rng), hf.nonorthonormal(b, rng))
               for a, b in hf.random_field_walkers(torus["h1"], U, 0.1, *_determinant("uhf", torus["h1"], NELEC), n=8,
                                                   steps=40, seed=3)]
    amplitudes = hf.mps_sector_amplitudes(trial.tensors, *NELEC)
    H = hf.hubbard_sector_hamiltonian(torus["h1"], U, *NELEC)
    want_overlaps = [hf.overlap_with_sd(amplitudes, a, b) for a, b in walkers]
    want_energies = [hf.local_energy(amplitudes, H, a, b) for a, b in walkers]
    stack = tuple(jnp.asarray(np.stack([w[s] for w in walkers])) for s in range(2))
    kernels, data = meas_ctx.kernels, meas_ctx.data()
    overlaps, energies = jax.jit(kernels.overlaps)(*stack, data), jax.jit(kernels.energies)(*stack, data)
    rtol = 1e-9 if variant == "blocked" else 1e-8  # the dense conversion's eigh shift
    np.testing.assert_allclose(np.asarray(overlaps), want_overlaps, rtol=rtol)
    np.testing.assert_allclose(np.asarray(energies), want_energies, rtol=rtol)
    assert kernels.energy_kind == ("mpo" if variant == "dense-mpo" else "blocked")


ZERO_VARIANCE = {
    "blocked": dict(orbital_plan="adaptive", walker_channel_chi=2),
    "sector-mpo": dict(orbital_plan="adaptive", walker_channel_chi=2, measure_channel_chi=4, energy_kernel="mpo"),
    "dense-mpo": dict(walker_channel_chi=4, measure_channel_chi=4, energy_kernel="mpo", walker_conversion="dense"),
}


@pytest.mark.parametrize("variant", list(ZERO_VARIANCE))
def test_zero_variance_with_the_exact_torus_trial(torus, variant):
    """The exact ground state of the torus as the trial: E_L = E_0 for every walker, truncated or not, so every block
    of run_qmc equals E_0, for the stored H|trial>, the MPO energy on a nested dense measurement plan and the
    production combination (dense walker legs, MPO energy).

    The walkers start from the staggered UHF determinant (the trial's rdm1 is set to its projector: the start and the
    plan's reference), not from the natural determinant of the exact state: that state's up and down rdm1 are equal,
    so its natural determinant is closed-shell, a singlet, and in job 7533682 every walker had zero overlap with the
    2 + 2 ground state of the 3x3 torus (all weights 0, the blocks stuck at the start's junk energy; the ground state
    is not a singlet, as Hund's rule in the half-filled degenerate shell suggests). A spin-broken determinant overlaps
    every spin sector."""
    params = _params(n_walkers=6, n_prop_steps=3, n_eql_blocks=2, n_blocks=4, seed=3, **ZERO_VARIANCE[variant])
    Ca, Cb = _determinant("uhf", torus["h1"], NELEC)
    exact = torus["trial"]
    trial = make_mps_trial(exact.tensors, exact.charge_arrays(), nelec=NELEC, rdm1=np.stack([Ca @ Ca.T, Cb @ Cb.T]))
    result = _run(torus["sys"], params, torus["ham"], _mps_side(torus["ham"], torus["sys"], params, trial))
    assert np.all(np.asarray(result.block_weights) > 0), "the walkers died: the start has no overlap with the trial"
    np.testing.assert_allclose(np.asarray(result.block_energies), torus["e0"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(float(result.mean_energy), torus["e0"], rtol=0, atol=1e-8)


def test_sd_and_sd_as_mps_runs_are_identical_on_the_torus(torus):
    """Plain trot CPMC (GhfTrial, trot's fast step) and the MPS run with the same determinant as an MPS trial (maximal
    plan, nothing truncated) agree block for block on the torus, from the determinant's variational energy on."""
    h1, ham, sys_ = torus["h1"], torus["ham"], torus["sys"]
    params = _params(dt=0.05, weight_floor=1e-3)
    Ca, Cb = _determinant("uhf", h1, NELEC)
    sd = _sd_side(ham, sys_, params, scipy.linalg.block_diag(Ca, Cb))
    trial = mps_trial_from_sd(Ca, Cb, rdm1=sd[1].get_rdm1(sd[0]))
    mps = _mps_side(ham, sys_, params, trial)
    sd_run, mps_run = _run(sys_, params, ham, sd), _run(sys_, params, ham, mps)
    e_trial = _determinant_energy(h1, Ca, Cb)
    for name, run in (("SD", sd_run), ("MPS", mps_run)):
        e0 = float(np.asarray(run.block_energies)[0])
        assert e0 == pytest.approx(e_trial, rel=1e-10), f"{name} side starts at {e0}, not {e_trial}"
    _assert_identical_runs(sd_run, mps_run)
