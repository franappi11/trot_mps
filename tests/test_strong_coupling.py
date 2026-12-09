"""trot/gmps/hofstadter/strong_coupling.py (test 4 of the trial study: the Schrieffer-Wolff dressed spin trial) against
Fock space (tests/helpers/complex_fock.py), NumPy only:

1. the canonical SW series of one cluster (cluster_series) reproduces the exact low-energy (spin-band) spectrum of the
   half-filled Hubbard cluster with complex hoppings, each order removing one more power of 1/U from the error;
2. the cluster expansion (effective_spin_terms -> spin_expressions, block2 SZ strings evaluated as Fock operators) is
   the series of the whole YC3 x 2 cylinder at orders 2, 3 and 4 (inclusion-exclusion and the string conventions);
3. the SW generator's strings are (T_-1 - T_+1) / U (doublon-number projectors), anti-Hermitian, with
   [H_U, S] = -(T_+1 + T_-1), and its first-order admixture has the sign of the exact ground state's;
4. e^S |M>, M the effective model's ground state, is closer to the exact ground state than M.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

from tests.helpers import complex_fock as cf
from trot.ham.flux_lattices import triangular_flux_cylinder

HOFSTADTER = Path(__file__).resolve().parent.parent / "trot" / "gmps" / "hofstadter"


def _module():
    spec = importlib.util.spec_from_file_location("strong_coupling", HOFSTADTER / "strong_coupling.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sc = _module()

OPS = {"c": (cf.cdag, 0), "d": (cf.c, 0), "C": (cf.cdag, 1), "D": (cf.c, 1)}


def _string(L, expr, sites):
    M = sp.identity(4**L, dtype=complex, format="csr")
    for ch, site in zip(expr, sites):
        f, spin = OPS[ch]
        M = M @ f(L, int(site), spin)
    return M


def _expressions_operator(L, expressions, constant=0.0):
    total = constant * sp.identity(4**L, dtype=complex, format="csr")
    for expr, (sites, coefficients) in expressions.items():
        rows = np.asarray(sites, dtype=int).reshape(-1, len(expr))
        for row, c in zip(rows, coefficients):
            total = total + c * _string(L, expr, row)
    return total


def _sector(L, singlet_sector=False):
    """The half-filled states (N = L; with singlet_sector only N_up = N_dn = L / 2) and their doublon numbers."""
    occ = cf.occupations(L)
    idx = cf.sector_indices(L, L // 2, L // 2) if singlet_sector else np.flatnonzero(occ.sum(axis=1) == L)
    doublons = (occ[idx, 0::2] * occ[idx, 1::2]).sum(axis=1)
    return idx, doublons


def _direct_series(h1, u, order, singlet_sector=False):
    """The SW series of the whole system (independent of the module): H2..H_order on the singly occupied states of
    the half-filled sector, in complex_fock's basis; returns (terms, idx, P mask)."""
    L = h1.shape[-1]
    idx, doublons = _sector(L, singlet_sector)
    T = cf.hamiltonian(h1, 0.0)[idx][:, idx].toarray()
    hu = u * doublons
    P = doublons == 0
    r = np.where(P, 0.0, -1.0 / np.where(P, 1.0, hu))
    TP = T[:, P]
    X1 = r[:, None] * TP
    H2 = T[P, :] @ X1
    X2 = r[:, None] * (T @ X1)
    H3 = T[P, :] @ X2
    X3 = r[:, None] * (T @ X2)
    A = T[P, :] @ ((r**2)[:, None] * TP)
    H4 = T[P, :] @ X3 - 0.5 * (A @ H2 + H2 @ A)
    return [H2, H3, H4][: order - 1], idx, P


def _cluster_hoppings(n, rng):
    """A cluster's Hermitian hoppings -exp(i theta) on a triangle (n = 3) or a rhombus of two triangles (n = 4), with
    random phases (flux through the triangles: odd orders do not vanish)."""
    bonds = [(0, 1), (1, 2), (2, 0)] if n == 3 else [(0, 1), (1, 2), (2, 0), (1, 3), (3, 2)]
    h = np.zeros((n, n), dtype=complex)
    for i, j in bonds:
        h[i, j] = -np.exp(1j * rng.uniform(0, 2 * np.pi))
        h[j, i] = np.conj(h[i, j])
    return h


@pytest.mark.parametrize("n", [3, 4])
def test_cluster_series_reproduces_the_exact_spin_band(n):
    h = _cluster_hoppings(n, np.random.default_rng(n))
    errors = {}
    for u in (50.0, 100.0):
        idx, _ = _sector(n)
        exact = np.linalg.eigvalsh(cf.hamiltonian(h, u)[idx][:, idx].toarray())[: 2**n]
        series = sc.cluster_series(h, h, u, 4)
        total = np.zeros_like(series[0])
        for k, H in enumerate(series, start=2):
            total = total + H
            np.testing.assert_allclose(H, H.conj().T, atol=1e-12)  # each order Hermitian
            errors[(k, u)] = np.abs(np.linalg.eigvalsh(total) - exact).max()
    for k in (2, 3, 4):  # the error after order k is O(U^-k): halving 1/U divides it by ~2^k
        ratio = errors[(k, 50.0)] / errors[(k, 100.0)]
        assert ratio > 0.75 * 2**k, (k, errors[(k, 50.0)], errors[(k, 100.0)])
    assert errors[(4, 100.0)] < errors[(3, 100.0)] < errors[(2, 100.0)]


def test_second_order_is_the_heisenberg_exchange():
    """On one bond: H2 = (4 |h|^2 / U) (S_1 . S_2 - 1/4), whatever the hopping's phase."""
    h = np.array([[0.0, -0.7 * np.exp(0.3j)], [-0.7 * np.exp(-0.3j), 0.0]])
    (H2,) = sc.cluster_series(h, h, 9.0, 2)
    terms = sc.spin_expansion(H2, (0, 1))
    J = 4 * 0.49 / 9.0
    assert terms[((0, 1), (1, 1))] == pytest.approx(J)  # S^z S^z
    assert terms[((0, 2), (1, 3))] == pytest.approx(J / 2)  # S^+ S^-
    assert terms[((0, 3), (1, 2))] == pytest.approx(J / 2)
    assert terms[()] == pytest.approx(-J / 4)
    assert set(terms) == {((0, 1), (1, 1)), ((0, 2), (1, 3)), ((0, 3), (1, 2)), ()}


@pytest.mark.parametrize("order", [2, 3, 4])
def test_cluster_expansion_is_the_series_of_the_whole_cylinder(order):
    Lx, Ly, u = 2, 3, 10.0
    L = Lx * Ly
    h1 = triangular_flux_cylinder(Lx, Ly, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    direct, idx, P = _direct_series(h1, u, order)
    terms, clusters = sc.effective_spin_terms(h1, u, order)
    assert set(clusters) == set(range(2, order + 1))
    constant, expressions = sc.spin_expressions(terms)
    op = _expressions_operator(L, expressions, constant)[idx][:, idx].toarray()
    rows = np.flatnonzero(P)
    np.testing.assert_allclose(op[np.ix_(rows, rows)], sum(direct), atol=1e-10)
    np.testing.assert_allclose(op[np.ix_(rows, np.flatnonzero(~P))], 0.0, atol=1e-12)  # conserves every n_i
    summary = sc.term_summary(terms, h1)
    if order == 2:
        assert summary["J_nn"] == pytest.approx(4 / u, rel=1e-12)  # 4 |t|^2 / U on every bond
        assert summary["chiral_max"] == 0.0
    if order == 3:  # the triangles' chirality appears at third order, as t^3 / U^2
        other, _ = sc.effective_spin_terms(h1, 2 * u, order)
        k_u, k_2u = summary["chiral_max"], sc.term_summary(other, h1)["chiral_max"]
        assert k_u > 1e-3 and k_u / k_2u == pytest.approx(4.0, rel=1e-9)


def test_sw_generator_strings():
    Lx, Ly, u = 2, 3, 7.0
    L = Lx * Ly
    h1 = triangular_flux_cylinder(Lx, Ly, t=1.0, flux=np.pi / 2, phi_up=0.3, phi_dn=-0.3, gauge="divic")  # per spin
    idx, doublons = _sector(L)
    T = cf.hamiltonian(h1, 0.0)[idx][:, idx].toarray()
    up = doublons[:, None] == doublons[None, :] + 1  # T_+1: one doublon more
    T_plus, T_minus = np.where(up, T, 0.0), np.where(up.T, T, 0.0)
    S = _expressions_operator(L, sc.sw_generator_terms(h1, u))[idx][:, idx].toarray()
    np.testing.assert_allclose(S, (T_minus - T_plus) / u, atol=1e-12)
    np.testing.assert_allclose(S, -S.conj().T, atol=1e-12)
    HU = np.diag(u * doublons.astype(float))
    np.testing.assert_allclose(HU @ S - S @ HU, -(T_plus + T_minus), atol=1e-12)


def test_sw_dressing_moves_the_spin_state_toward_the_ground_state():
    Lx, Ly = 2, 3
    L = Lx * Ly
    h1 = triangular_flux_cylinder(Lx, Ly, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    idx, doublons = _sector(L, singlet_sector=True)  # N_up = N_dn = 3 (S conserves both)
    P = doublons == 0
    for u in (20.0, 40.0):
        S = _expressions_operator(L, sc.sw_generator_terms(h1, u))[idx][:, idx].toarray()
        H = cf.hamiltonian(h1, u)[idx][:, idx].toarray()
        w, V = np.linalg.eigh(H)
        assert w[1] - w[0] > 1e-8  # a unique ground state in the sector
        psi = V[:, 0]
        # first order: the doublon-holon part of the ground state is S acting on its spin part
        Ppsi = np.where(P, psi, 0.0)
        Qpsi = np.where(P, 0.0, psi)
        assert np.linalg.norm(Qpsi - S @ Ppsi) < 0.4 * np.linalg.norm(Qpsi)
        # M: the effective model's ground state (third order); e^S M is closer to psi than M
        (H2, H3), _, _ = _direct_series(h1, u, 3, singlet_sector=True)
        e, W = np.linalg.eigh(H2 + H3)
        if e[1] - e[0] < 1e-3 * abs(e[0]):  # a degenerate spin ground state: no unique M
            continue
        M = np.zeros(len(idx), dtype=complex)
        M[P] = W[:, 0]
        dressed = scipy.linalg.expm(S) @ M
        f_m, f_d = abs(np.vdot(psi, M)), abs(np.vdot(psi, dressed)) / np.linalg.norm(dressed)
        assert np.linalg.norm(dressed) == pytest.approx(1.0, abs=1e-10)  # unitary
        assert 1 - f_d < 0.5 * (1 - f_m), (u, f_m, f_d)
