"""The XC cylinder of the triangular Hofstadter model (trot.ham.flux_lattices.triangular_flux_xc_cylinder): the
sqrt(3)L x sqrt(3)L torus of arXiv:2608.02753 (App. A) opened along T2, built here independently from the paper's
construction. NumPy only."""

import numpy as np
import pytest

from trot.gmps.engine import hopping_range
from trot.ham.flux_lattices import (
    SQRT3,
    check_h1,
    cylinder_index,
    triangle_fluxes,
    triangular_flux_xc_cylinder,
    triangular_xc_bonds,
    triangular_xc_triangles,
)


def _xc_positions(Lx, Ly):
    return np.array([(c / 2, SQRT3 * (k + (c % 2) / 2)) for c in range(Lx) for k in range(Ly)])


def _paper_torus(L):
    """The paper's sqrt(3)L x sqrt(3)L torus: L x L cells of the lattice (3/2, sqrt3/2), (0, sqrt3), three sites per
    cell at (0, 0), (1/2, sqrt3/2), (1, sqrt3); periods T1 = L (0, sqrt3), T2 = L (3/2, sqrt3/2)."""
    a1, a2 = np.array([1.5, SQRT3 / 2]), np.array([0.0, SQRT3])
    basis = [np.zeros(2), np.array([0.5, SQRT3 / 2]), np.array([1.0, SQRT3])]
    sites = np.array([n1 * a1 + n2 * a2 + d for n1 in range(L) for n2 in range(L) for d in basis])
    return sites, L * a2, L * a1


def _fold(points, T1, T2):
    """Points brought into x in [0, T2_x) with multiples of T2, then y into [0, |T1|) with multiples of T1."""
    points = np.array(points, dtype=float)
    shift = np.floor(points[:, 0] / T2[0] + 1e-9)
    points -= shift[:, None] * T2[None]
    points[:, 1] = np.mod(points[:, 1] + 1e-9, T1[1]) - 1e-9
    return np.round(points, 9)


@pytest.mark.parametrize("Lx, Ly", [(12, 4), (6, 3), (9, 5), (4, 2)])
def test_xc_bonds_are_the_nearest_neighbours(Lx, Ly):
    bonds = triangular_xc_bonds(Lx, Ly)
    pos = _xc_positions(Lx, Ly)
    period = Ly * SQRT3
    for i, j, dy, x_mid in bonds:
        d = pos[j] - pos[i]
        d[1] = (d[1] + period / 2) % period - period / 2  # the minimal image around the cylinder
        assert np.hypot(*d) == pytest.approx(1.0) and d[1] == pytest.approx(dy)
        assert x_mid == pytest.approx((pos[i][0] + pos[j][0]) / 2)
    # two bonds to the next column per site, one along the axis: Ly (2 (Lx - 1) + (Lx - 2)); none twice; bulk sites
    # have the triangular lattice's 6 neighbours
    assert len(bonds) == Ly * (3 * Lx - 4)
    assert len({frozenset(b[:2]) for b in bonds}) == len(bonds)
    degree = np.bincount([b[0] for b in bonds] + [b[1] for b in bonds], minlength=Lx * Ly)
    assert degree.max() == 6 and np.all(degree[2 * Ly:(Lx - 2) * Ly] == 6)


@pytest.mark.parametrize("Lx, Ly", [(12, 4), (6, 3), (9, 5)])
@pytest.mark.parametrize("flux", [np.pi / 2, 0.37])
def test_xc_flux_cylinder(Lx, Ly, flux):
    """Hermitian, `flux` through every (counterclockwise) triangle, invariant under k -> k + 1, the threaded flux
    is the phase around the cylinder, and the hopping range in the column order is 2 Ly."""
    h1 = triangular_flux_xc_cylinder(Lx, Ly, flux=flux)
    np.testing.assert_allclose(check_h1(h1), h1)
    triangles = triangular_xc_triangles(Lx, Ly)
    assert len(triangles) == 2 * (Lx - 2) * Ly
    pos = _xc_positions(Lx, Ly)
    for i, j, k in triangles:  # counterclockwise in the unrolled plane (y differences taken modulo the circumference)
        period = Ly * SQRT3
        d1, d2 = pos[j] - pos[i], pos[k] - pos[i]
        d1[1], d2[1] = ((d1[1] + period / 2) % period - period / 2), ((d2[1] + period / 2) % period - period / 2)
        assert d1[0] * d2[1] - d1[1] * d2[0] > 0
    np.testing.assert_allclose(np.exp(1j * triangle_fluxes(h1, triangles)), np.exp(1j * flux), atol=1e-12)
    P = np.zeros((Lx * Ly,) * 2)
    for c in range(Lx):
        for k in range(Ly):
            P[cylinder_index(c, k + 1, Ly), cylinder_index(c, k, Ly)] = 1.0
    np.testing.assert_allclose(P @ h1 @ P.T, h1, atol=1e-12)
    assert hopping_range(h1) == 2 * Ly
    # the threaded flux: the zig-zag loop between columns 0 and 1 picks up phi (on top of the Landau part)
    phi = 0.8
    spin = triangular_flux_xc_cylinder(Lx, Ly, flux=flux, phi_up=phi, phi_dn=-phi)

    def loop(h):
        product = 1.0 + 0.0j
        for k in range(Ly):
            a, b, c = cylinder_index(0, k, Ly), cylinder_index(1, k, Ly), cylinder_index(0, k + 1, Ly)
            product *= -h[b, a] * -h[c, b]
        return product

    np.testing.assert_allclose(loop(spin[0]) / loop(h1), np.exp(1j * phi), atol=1e-12)
    np.testing.assert_allclose(loop(spin[1]) / loop(h1), np.exp(-1j * phi), atol=1e-12)


@pytest.mark.parametrize("L", [2, 4])
def test_xc_cylinder_is_the_papers_torus_opened(L):
    """Lx = 3L columns of Ly = L sites are the sites of the paper's 3L^2-site torus, and the cylinder's bonds are the
    torus's nearest-neighbour bonds that do not cross the boundary along T2."""
    torus, T1, T2 = _paper_torus(L)
    assert T2[0] == pytest.approx(1.5 * L) and T1[1] == pytest.approx(SQRT3 * L)
    Lx, Ly = 3 * L, L
    xc = _xc_positions(Lx, Ly)
    folded = _fold(torus, T1, T2)
    assert sorted(map(tuple, folded)) == sorted(map(tuple, np.round(xc, 9)))
    # the torus's nearest neighbours with both ends in one T2 period (no wrap along T2), as cylinder site pairs
    index = {tuple(p): n for n, p in enumerate(np.round(xc, 9))}
    expected = set()
    for p in xc:
        for d in ((1.0, 0.0), (0.5, SQRT3 / 2), (0.5, -SQRT3 / 2)):
            q = p + np.array(d)
            if q[0] < Lx / 2 - 1e-9:
                q[1] = np.mod(q[1] + 1e-9, T1[1]) - 1e-9
                expected.add(frozenset((index[tuple(np.round(p, 9))], index[tuple(np.round(q, 9))])))
    assert {frozenset(b[:2]) for b in triangular_xc_bonds(Lx, Ly)} == expected


def test_ring_dimerized_scales_the_inter_ring_bonds():
    """ring_dimerized: the hops between rings x and x + 1 times 1 + delta (-1)^x, both directions and both spins, the
    ring bonds and the diagonal untouched; Hermitian, the flux through every triangle and the ring holonomies
    unchanged; delta = 0 is h1, |delta| >= 1 refused."""
    from trot.ham.flux_lattices import (
        ring_dimerized,
        ring_holonomy,
        triangular_cylinder_triangles,
        triangular_flux_cylinder,
    )

    Lx, Ly, delta = 4, 3, 0.2
    for h1 in (triangular_flux_cylinder(Lx, Ly, gauge="divic"),
               triangular_flux_cylinder(Lx, Ly, phi_up=0.3, phi_dn=-0.3, gauge="divic")):
        d = ring_dimerized(h1, Lx, Ly, delta)
        np.testing.assert_array_equal(ring_dimerized(h1, Lx, Ly, 0.0), h1)
        for a, b in ((h1, d),) if np.ndim(h1) == 2 else zip(h1, d):
            np.testing.assert_allclose(b, b.conj().T, atol=1e-14)
            ring = np.arange(Lx * Ly) // Ly
            for i, j in zip(*np.nonzero(a)):
                if ring[i] == ring[j]:
                    assert b[i, j] == a[i, j]
                else:
                    x = min(ring[i], ring[j])
                    assert b[i, j] == pytest.approx(a[i, j] * (1.0 + delta * (-1) ** x), abs=1e-14)
            triangles = triangular_cylinder_triangles(Lx, Ly)
            np.testing.assert_allclose(triangle_fluxes(b, triangles), triangle_fluxes(a, triangles), atol=1e-12)
            for x in range(Lx):
                assert ring_holonomy(b, Lx, Ly, x) == pytest.approx(ring_holonomy(a, Lx, Ly, x), abs=1e-12)
    with pytest.raises(ValueError):
        ring_dimerized(h1, Lx, Ly, 1.0)


def test_ring_scaled_scales_the_ring_bonds():
    """ring_scaled: the hops within a ring times 1 - epsilon, both directions and both spins, the inter-ring hops and
    the diagonal untouched; Hermitian, the flux through every triangle and the ring holonomies unchanged; epsilon = 0
    is h1, |epsilon| >= 1 refused; it commutes with ring_dimerized (the two fields act on disjoint bonds)."""
    from trot.ham.flux_lattices import (
        ring_dimerized,
        ring_holonomy,
        ring_scaled,
        triangular_cylinder_triangles,
        triangular_flux_cylinder,
    )

    Lx, Ly, epsilon = 4, 3, 0.15
    for h1 in (triangular_flux_cylinder(Lx, Ly, gauge="divic"),
               triangular_flux_cylinder(Lx, Ly, phi_up=0.3, phi_dn=-0.3, gauge="divic")):
        s = ring_scaled(h1, Lx, Ly, epsilon)
        np.testing.assert_array_equal(ring_scaled(h1, Lx, Ly, 0.0), h1)
        np.testing.assert_allclose(ring_scaled(ring_dimerized(h1, Lx, Ly, 0.2), Lx, Ly, epsilon),
                                   ring_dimerized(s, Lx, Ly, 0.2), atol=1e-15)
        for a, b in ((h1, s),) if np.ndim(h1) == 2 else zip(h1, s):
            np.testing.assert_allclose(b, b.conj().T, atol=1e-14)
            ring = np.arange(Lx * Ly) // Ly
            changed = 0
            for i, j in zip(*np.nonzero(a)):
                if ring[i] == ring[j] and i != j:
                    assert b[i, j] == pytest.approx(a[i, j] * (1.0 - epsilon), abs=1e-14)
                    changed += 1
                else:
                    assert b[i, j] == a[i, j]
            assert changed == 2 * Lx * Ly  # Ly ring bonds per ring (Ly = 3), both directions
            triangles = triangular_cylinder_triangles(Lx, Ly)
            np.testing.assert_allclose(triangle_fluxes(b, triangles), triangle_fluxes(a, triangles), atol=1e-12)
            for x in range(Lx):
                assert ring_holonomy(b, Lx, Ly, x) == pytest.approx(ring_holonomy(a, Lx, Ly, x), abs=1e-12)
    with pytest.raises(ValueError):
        ring_scaled(h1, Lx, Ly, -1.0)


def test_ring_pairs_are_the_ring_spin_correlation_terms():
    """ring_pairs: every (site of ring x, site of ring x + r) pair once for r_min <= r <= r_max, i < j, Ly^2 pairs
    per ring pair; r_max defaults to Lx - 1 and is capped there; r_min 0 counts as 1 (no on-ring pairs)."""
    from trot.ham.flux_lattices import ring_pairs

    Lx, Ly = 6, 3
    i, j, r = ring_pairs(Lx, Ly, 2, 4)
    assert len(i) == sum((Lx - d) * Ly**2 for d in (2, 3, 4))
    assert np.all(i < j) and np.all(j // Ly - i // Ly == r) and set(r.tolist()) == {2, 3, 4}
    assert len(set(zip(i.tolist(), j.tolist()))) == len(i)
    full = ring_pairs(Lx, Ly)
    assert len(full[0]) == sum((Lx - d) * Ly**2 for d in range(1, Lx))
    assert len(ring_pairs(Lx, Ly, 0, 99)[0]) == len(full[0])
    assert len(ring_pairs(Lx, Ly, Lx, None)[0]) == 0


def test_ring_modulated_breaks_only_the_ring_translation():
    """ring_modulated: the ring hop (x, y) - (x, y + 1 mod Ly) times 1 + epsilon cos(2 pi (y + 1/2) / Ly), both
    directions, every ring; every other entry untouched; Hermitian, the flux through every triangle and the ring
    holonomies unchanged; epsilon = 0 is h1, |epsilon| >= 1 refused. The ring translation y -> y + 1, a symmetry of h1
    in the Divic gauge, is not one of the modulated h1."""
    from trot.ham.flux_lattices import (
        ring_holonomy,
        ring_modulated,
        triangle_fluxes,
        triangular_cylinder_triangles,
        triangular_flux_cylinder,
    )

    Lx, Ly, epsilon = 4, 5, 0.2
    h1 = triangular_flux_cylinder(Lx, Ly, gauge="divic")
    m = ring_modulated(h1, Lx, Ly, epsilon)
    np.testing.assert_array_equal(ring_modulated(h1, Lx, Ly, 0.0), h1)
    np.testing.assert_allclose(m, m.conj().T, atol=1e-14)
    shift = np.array([(s // Ly) * Ly + (s % Ly + 1) % Ly for s in range(Lx * Ly)])
    np.testing.assert_allclose(h1[np.ix_(shift, shift)], h1, atol=1e-12)  # h1 is ring-translation invariant
    assert np.abs(m[np.ix_(shift, shift)] - m).max() > 1e-2  # the modulated one is not
    changed = 0
    for i, j in zip(*np.nonzero(h1)):
        xi, yi, xj, yj = i // Ly, i % Ly, j // Ly, j % Ly
        if xi == xj and (yj - yi) % Ly == 1:
            factor = 1 + epsilon * np.cos(2 * np.pi * (yi + 0.5) / Ly)
        elif xi == xj and (yi - yj) % Ly == 1:
            factor = 1 + epsilon * np.cos(2 * np.pi * (yj + 0.5) / Ly)
        else:
            assert m[i, j] == h1[i, j]
            continue
        assert m[i, j] == pytest.approx(h1[i, j] * factor, abs=1e-14)
        changed += 1
    assert changed == 2 * Lx * Ly  # Ly ring bonds per ring, both directions
    triangles = triangular_cylinder_triangles(Lx, Ly)
    np.testing.assert_allclose(triangle_fluxes(m, triangles), triangle_fluxes(h1, triangles), atol=1e-12)
    for x in range(Lx):
        assert ring_holonomy(m, Lx, Ly, x) == pytest.approx(ring_holonomy(h1, Lx, Ly, x), abs=1e-12)
    with pytest.raises(ValueError):
        ring_modulated(h1, Lx, Ly, 1.0)
