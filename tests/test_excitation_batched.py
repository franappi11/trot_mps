"""The batched excitation local energy, trot/gmps/fd_energy.py make_excitation_energy, on CPU or GPU.

E1 = sum over channels of tr(Q^T h1 Q) + sum_m sigma_m <T|Q_m> / <T|Q>, Q_m the walker with one natural transition
orbital replaced (excitation_terms), every Q_m converted on its own; E2 from the interaction-only MPO. The references are
never the code under test: Fock-space enumeration (the one-body action, the exact local energies of
tests/test_fd_energy.py) and, at a truncating bond, the host-loop prototype of tests/test_excitation_energy.py
(_independent_energy: each excited determinant from numpy's SVD, converted and overlapped one at a time). Same models
as tests/test_fd_energy.py: an L=8 open chain and a 2x4 lattice, U=4, (N_up, N_dn) = (3, 3).

    python -m pytest tests/test_excitation_batched.py
"""
from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_excitation_energy import _fock_one_body, _fock_vector, _independent_energy, _nto_terms
from tests.test_fd_energy import CHI, CHI_TRUNC, U, _context, _exact, model  # noqa: F401 (model: the fixture)
from trot.gmps import dense_engine, engine, fd_energy


def _excitation(model, trial_kind, converter="production", chi=CHI, n_chunks=1):
    """(E, E1, E2, ok) of the model's walkers by the excitation energy with a converter (fd_energy.CONVERTERS) at bond
    chi, in n_chunks chunks; the jitted function made once per setting."""
    plan, ctx = _context(model, trial_kind, chi)
    key = ("excitation", trial_kind, converter, chi, n_chunks, dense_engine.TRIAL_GEMM, engine.MEASURE_CONVERT_CHUNK,
           engine.MEASURE_BARRIER)
    if key not in model.contexts:
        energy = fd_energy.make_excitation_energy(fd_energy.fd_plan(plan, converter), ctx.kernels.overlap_plan.layout,
                                                  ctx.kernels.batch_qr, model.h1)
        model.contexts[key] = jax.jit(lambda a, b, t, g: energy.chunked(a, b, t, g, n_chunks))
    out = model.contexts[key](model.ca, model.cb, ctx.data().trial, fd_energy.interaction_gathers(model.h1, U))
    return tuple(np.asarray(x) for x in out)


def test_excitation_terms_reproduce_the_one_body_action():
    """tr(Q^T h1 Q) |Q> + sum_m sigma_m |Q_m> = H1 |Q> in Fock space (independent c+_i c_j signs), with Q_m orthonormal;
    X of full rank, rank deficient (5 of 6 orbitals occupied: rank 1) and zero (h1 leaves span Q invariant: every
    sigma 0 and Q_m = Q)."""
    rng = np.random.default_rng(11)
    cases = []
    for norb, nelec in ((6, 2), (8, 3), (8, 4), (6, 5)):
        h1 = rng.standard_normal((norb, norb))
        cases.append(((h1 + h1.T) / 2, np.linalg.qr(rng.standard_normal((norb, nelec)))[0]))
    cases.append((np.diag([-3.0, -2.0, -0.5, 0.25, 1.0, 2.0]), np.eye(6)[:, :3]))
    for h1, Q in cases:
        diagonal, sigma, excited = (np.asarray(x)[0] for x in fd_energy.excitation_terms(
            jnp.asarray(h1), jnp.asarray(Q)[None], 1.0e-12))
        reconstructed = diagonal * _fock_vector(Q)
        for s, C in zip(sigma, excited):
            np.testing.assert_allclose(C.T @ C, np.eye(Q.shape[1]), atol=2e-12)
            reconstructed = reconstructed + s * _fock_vector(C)
        np.testing.assert_allclose(reconstructed, _fock_one_body(h1, Q.shape[1]) @ _fock_vector(Q), rtol=2e-12,
                                   atol=2e-13)
        np.testing.assert_allclose(np.sort(sigma[sigma > 0]), np.sort([t[0] for t in _nto_terms(Q, h1)[1]]),
                                   rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("converter", ["production", "exact"])
@pytest.mark.parametrize("trial_kind", ["sz", "number"])
def test_excitation_energy_equals_the_exact_local_energy(model, trial_kind, converter):
    """Without truncation: E1, E2 and E of both trial symmetries, from non-orthonormal walkers (every other one)."""
    E, E1, E2, ok = _excitation(model, trial_kind, converter)
    assert ok.all()
    rtol, atol = (2e-7, 2e-8) if converter == "production" else (2e-9, 2e-10)
    for actual, which, factor in ((E1, "one", 1.0), (E2, "double", U), (E, "total", 1.0)):
        np.testing.assert_allclose(actual, factor * _exact(model, trial_kind, which), rtol=rtol, atol=atol)


@pytest.mark.parametrize("trial_kind", ["sz", "number"])
def test_excitation_energy_at_a_truncating_bond_equals_the_one_by_one_prototype(model, trial_kind):
    """At bond 4 (every walker truncated): the batched determinants, conversions and pairs give the prototype's
    energies. Walkers whose sigmas are nearly degenerate in either channel are skipped: the pairs (u_m, v_m) of a
    degenerate sigma are the SVD's choice (numpy's and XLA's may differ), and so are the truncated determinants."""
    E, E1, E2, ok = _excitation(model, trial_kind, "exact", CHI_TRUNC)
    want = _independent_energy(model, trial_kind, chi=CHI_TRUNC, converter="exact")
    assert ok.all()
    assert np.max(np.abs(E - _exact(model, trial_kind, "total"))) > 1e-6  # the bond does truncate
    _, ctx = _context(model, trial_kind, CHI_TRUNC)
    keep = []
    for a, b in zip(*(np.asarray(ctx.kernels.batch_qr(jnp.asarray(C))[0]) for C in (model.ca, model.cb))):
        gaps = []
        for Q in (a, b):
            sigma = np.sort([t[0] for t in _nto_terms(Q, np.asarray(model.h1))[1]])
            gaps.append(np.min(np.diff(sigma)) / sigma[-1] if len(sigma) > 1 else 1.0)
        keep.append(min(gaps) > 1e-6)
    keep = np.array(keep)
    assert keep.sum() >= len(keep) / 2
    for actual, expected in ((E1, want.e1), (E2, want.e2), (E, want.energy)):
        np.testing.assert_allclose(actual[keep], expected[keep], rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("n_chunks", [2, 3])
def test_excitation_energy_in_chunks_equals_one_batch(model, monkeypatch, n_chunks):
    """engine.chunked over walkers, converting first (MEASURE_CONVERT_CHUNK > 0) or in each chunk (0), with and without
    the barrier, at a truncating bond: the same energies as one batch."""
    want = _excitation(model, "sz", "production", CHI_TRUNC)
    for convert_chunk, barrier in ((2, True), (0, False)):
        monkeypatch.setattr(engine, "MEASURE_CONVERT_CHUNK", convert_chunk)
        monkeypatch.setattr(engine, "MEASURE_BARRIER", barrier)
        got = _excitation(model, "sz", "production", CHI_TRUNC, n_chunks=n_chunks)
        for x, y in zip(got[:3], want[:3]):
            np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-11)
