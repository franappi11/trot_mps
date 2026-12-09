"""The complex Fishman-White seed (trot/gmps/hofstadter/gaussian_seed.py) against exact Slater determinants.

NumPy only (no block2): every amplitude is checked against det(C[rows]) from tests/helpers/hubbard_fock.py up to one
global constant, for complex orbitals that no real gauge can reach.
"""

import itertools

import numpy as np
import pytest

from tests.helpers import hubbard_fock as hf
from trot.gmps.hofstadter.gaussian_seed import (channel_mps, dense_tensors, densities, fill_orbitals,
                                                spinful_site_blocks)


def random_orbitals(L, N, seed):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(L, N)) + 1j * rng.normal(size=(L, N)))
    return Q


def channel_vector(mps):
    """Dense 2^L vector of a d=2 MPS, site 0 the most significant index."""
    v = np.ones((1, 1), complex)
    for A in mps.tensors:
        v = np.einsum("xa,apb->xpb", v, A).reshape(-1, A.shape[2])
    return v[:, 0]


def determinant_vector(C):
    """2^L vector of the determinant prod_k (sum_i C[i,k] c+_i)|0>: det(C[rows]) on each occupied-site set."""
    L, N = C.shape
    v = np.zeros(2 ** L, complex)
    for rows in itertools.combinations(range(L), N):
        v[sum(2 ** (L - 1 - i) for i in rows)] = np.linalg.det(C[list(rows)])
    return v


def assert_proportional(got, want, atol):
    scale = np.vdot(want, got) / np.vdot(want, want)
    assert abs(abs(scale) - np.linalg.norm(got) / np.linalg.norm(want)) < 1e-10
    np.testing.assert_allclose(got, scale * want, rtol=0, atol=atol)


@pytest.mark.parametrize("L,N", [(8, 3), (8, 4), (7, 5), (6, 1)])
def test_channel_mps_is_the_determinant(L, N):
    C = random_orbitals(L, N, seed=10 * L + N)
    mps = channel_mps(C)
    assert mps.discarded == 0.0
    v = channel_vector(mps)
    assert abs(np.vdot(v, v) - 1.0) < 1e-12
    assert_proportional(v, determinant_vector(C), 1e-12)
    assert mps.labels[0].tolist() == [0] and mps.labels[-1].tolist() == [N]
    for A, ql, qr in zip(mps.tensors, mps.labels[:-1], mps.labels[1:]):  # every entry respects the labels
        for n in (0, 1):
            off = (ql[:, None] + n) != qr[None, :]
            assert np.all(A[:, n, :][off] == 0)


def test_channel_mps_of_a_real_determinant_matches_utils():
    """For real orbitals the complex port reproduces trot's sd_to_gmps channel (up to a constant)."""
    jax = pytest.importorskip("jax")
    from trot.config import configure_once
    configure_once()
    from trot.gmps.utils import channel_to_gmps
    rng = np.random.default_rng(3)
    C, _ = np.linalg.qr(rng.normal(size=(8, 4)))
    ours = channel_vector(channel_mps(C))
    theirs = channel_vector(channel_to_gmps(C))  # its jax tensors convert in np.einsum
    assert_proportional(ours, theirs.astype(complex), 1e-12)


@pytest.mark.parametrize("nup,ndn", [(3, 3), (3, 2), (2, 4)])
def test_spinful_blocks_are_the_unrestricted_determinant(nup, ndn):
    L = 6
    Ca, Cb = random_orbitals(L, nup, 1), random_orbitals(L, ndn, 2)
    sites = spinful_site_blocks(channel_mps(Ca), channel_mps(Cb))
    tensors = dense_tensors(sites, nup, ndn)
    got = hf.mps_sector_amplitudes(tensors, nup, ndn)
    assert_proportional(got.ravel(), hf.sd_amplitudes(Ca, Cb).ravel(), 1e-12)


def test_truncation_reports_the_discarded_weight():
    L, N = 12, 6
    C = random_orbitals(L, N, 7)
    exact = determinant_vector(C)
    exact /= np.linalg.norm(exact)
    full = channel_mps(C, chi=None)
    assert full.discarded == 0.0 and abs(full.norm2 - 1.0) < 1e-12
    for chi in (4, 8):
        cut = channel_mps(C, chi=chi)
        assert 0.0 < cut.discarded < 1.0
        assert abs((1.0 - cut.norm2) - cut.discarded) < 1e-12  # the norm lost is exactly the discarded weight
        assert max(A.shape[2] for A in cut.tensors) <= chi
        v = channel_vector(cut)
        assert abs(np.vdot(v, v) - 1.0) < 1e-12
        assert abs(np.vdot(exact, v)) ** 2 < 1.0 - 1e-8


def test_fill_orbitals_localizes_a_degenerate_fermi_level():
    """Two zero modes (e0 +- e5)/sqrt2 at the Fermi level: 'left' fills the one on site 0, 'right' the one on 5."""
    L, m = 6, 3
    modes = np.zeros((L, L))
    modes[[0, 5], 2], modes[[0, 5], 3] = [1, 1], [1, -1]
    modes[:, [2, 3]] /= np.sqrt(2)
    modes[[1, 2, 3, 4], [0, 1, 4, 5]] = 1.0  # the other levels live on the middle sites
    h = modes @ np.diag([-2.0, -1.0, 0.0, 0.0, 1.0, 2.0]) @ modes.T
    for take, site in (("left", 0), ("right", 5)):
        C, report = fill_orbitals(h, m, np.arange(L), take=take)
        assert report["degenerate"] == 2 and report["filled"] == 1
        n = densities(C)
        assert abs(n[site] - 1.0) < 1e-12 and abs(n[5 - site]) < 1e-12
        assert abs(report["energy"] - (-3.0)) < 1e-12
    C, report = fill_orbitals(h + 1e-3 * np.diag(np.arange(L)), m, np.arange(L))
    assert report["degenerate"] == 0  # split by more than tol: plain lowest levels
