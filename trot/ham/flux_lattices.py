"""Hubbard one-body matrices with Peierls phases, NumPy only (importable without JAX, e.g. in block2's venv).

trot.ham.hubbard re-exports everything here. HamHubbard's convention: h1[j, i] is the amplitude of c+_j c_i, so
H0 = sum_ij h1[i, j] c+_i c_j; per spin, h1 may be (2, L, L) (h1[0] up, h1[1] down).

* check_h1: shape ((L, L) or (2, L, L)) and Hermiticity, exactly Hermitised.
* site_u: a scalar or per-site U as a (L,) array.
* The triangular lattice on a YC cylinder (open along x, Ly sites around y, one ring after the other) with a uniform
  flux per triangle in a Landau gauge invariant under y -> y + 1, and a flux threaded through the cylinder per spin
  (charge or spin pumping): triangular_flux_cylinder, its bonds and triangles, triangle_fluxes and ring_translation
  for checks. The model of arXiv:2510.19907 (Gallegos, Magaldi, Millis, White) is flux = pi/2, one electron per
  site, YC3/5/7.
"""

from __future__ import annotations

import numpy as np

SQRT3 = float(np.sqrt(3.0))


def check_h1(h1, atol=1.0e-12) -> np.ndarray:
    """h1 as a NumPy array after checking its shape ((L, L) or (2, L, L)) and that every spin block is Hermitian
    (symmetric when real); returns it exactly Hermitised, float64 when real, complex128 otherwise."""
    h1 = np.asarray(h1)
    if not (h1.ndim == 2 or (h1.ndim == 3 and h1.shape[0] == 2)) or h1.shape[-1] != h1.shape[-2]:
        raise ValueError(f"h1 must have shape (L, L) or (2, L, L), got {h1.shape}")
    h1 = h1.astype(complex) if np.iscomplexobj(h1) else h1.astype(float)
    adjoint = np.conj(np.swapaxes(h1, -1, -2))
    if not np.allclose(h1, adjoint, atol=atol, rtol=0.0):
        raise ValueError("h1 must be Hermitian (symmetric when real) in every spin block")
    return 0.5 * (h1 + adjoint)


def site_u(u, norb) -> np.ndarray:
    """The on-site interaction as a (norb,) float array (a scalar u repeated)."""
    u = np.asarray(u, dtype=float)
    if u.ndim == 0:
        return np.full(norb, float(u))
    if u.shape != (norb,):
        raise ValueError(f"u must be a scalar or have shape ({norb},), got {u.shape}")
    return u.copy()


def cylinder_u_ramp(Lx, Ly, u_first, u_last) -> np.ndarray:
    """A U that grows linearly ring by ring from u_first (ring 0) to u_last (ring Lx-1), constant on every ring:
    the scans of arXiv:2510.19907 (delta U = (U_f - U_i) / (Lx - 1)), as a (Lx Ly,) array in the ring order."""
    rings = np.linspace(float(u_first), float(u_last), Lx) if Lx > 1 else np.array([float(u_first)])
    return np.repeat(rings, Ly)


# ---------------------------------------------------------------------------------------------
# Triangular lattice with a uniform flux per triangle on a YC cylinder (Hofstadter-Hubbard)
# ---------------------------------------------------------------------------------------------


def cylinder_index(x, y, Ly) -> int:
    """Site index of (x, y): one ring of Ly sites after the other, y periodic."""
    return x * Ly + (y % Ly)


def triangular_cylinder_bonds(Lx, Ly):
    """The nearest-neighbour bonds of the triangular lattice on the YC cylinder of Lx rings of Ly sites.

    Site (x, y) sits at x a1 + y a2 with a1 = (sqrt(3)/2, 1/2), a2 = (0, 1); y is periodic (the circumference is
    Ly a2), x is open. Index x * Ly + y: one ring after the other (the MPS order of arXiv:2510.19907). Every bond
    (i, j, d_y, x_mid) goes from site i to site j; d_y is its y component, x_mid the x coordinate of its middle:
    a2 inside every ring (the last one closes the ring), a1 = (x, y) -> (x+1, y) and a1 - a2 = (x, y) -> (x+1, y-1).
    """
    if Lx < 1 or Ly < 2:
        raise ValueError("the YC cylinder needs Lx >= 1 rings of Ly >= 2 sites")
    bonds = []
    for x in range(Lx):
        for y in range(Ly):
            bonds.append((cylinder_index(x, y, Ly), cylinder_index(x, y + 1, Ly), 1.0, SQRT3 / 2 * x))
            if x + 1 < Lx:
                bonds.append((cylinder_index(x, y, Ly), cylinder_index(x + 1, y, Ly), 0.5, SQRT3 / 2 * (x + 0.5)))
                bonds.append((cylinder_index(x, y, Ly), cylinder_index(x + 1, y - 1, Ly), -0.5,
                              SQRT3 / 2 * (x + 0.5)))
    return bonds


def triangular_cylinder_triangles(Lx, Ly):
    """Every elementary triangle of the cylinder as (i, j, k), counterclockwise: (x, y), (x+1, y), (x, y+1) and
    (x, y), (x+1, y-1), (x+1, y), for x = 0 .. Lx-2."""
    triangles = []
    for x in range(Lx - 1):
        for y in range(Ly):
            triangles.append((cylinder_index(x, y, Ly), cylinder_index(x + 1, y, Ly), cylinder_index(x, y + 1, Ly)))
            triangles.append((cylinder_index(x, y, Ly), cylinder_index(x + 1, y - 1, Ly),
                              cylinder_index(x + 1, y, Ly)))
    return triangles


CYLINDER_GAUGES = ("midpoint", "divic")


def triangular_flux_cylinder(Lx, Ly, *, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=None, gauge="midpoint"):
    """h1 of the triangular-lattice Hofstadter model on the YC cylinder (triangular_cylinder_bonds):
    H0 = -t sum_<ij>,s exp(i A^s_ij) c+_is c_js with `flux` through every triangle (counterclockwise) and the flux
    phi_s threaded through the cylinder for spin s.

    Two gauges. Both depend on the ring alone, so the cylinder is invariant under y -> y + 1 (as the gauge of
    arXiv:2510.19907 and Divic et al.), and they carry the same ring holonomies: they differ by a diagonal gauge
    transformation, i.e. the same physics with other phases on the sites.
    - "midpoint" (default): Landau, A = (0, B x) with B sqrt(3)/4 = flux, evaluated at each bond's middle. A bond from
      i to j gets A_ji = B x_mid d_y: 2 flux x on the a2 bonds of ring x, +-flux (x + 1/2) on the a1 and a1 - a2
      bonds from ring x.
    - "divic": the gauge of Divic et al. (arXiv:2406.15348, App. A) that hofstadter/cylinder_pumping.py's block2
      DMRG uses (its states need this h1): 2 flux x on the a2 bonds of ring x (pi x at flux pi/2), 0 on the a1 bonds
      (x, y) -> (x+1, y), -2 flux (x + 1/2) on the a1 - a2 bonds (x, y) -> (x+1, y-1).
    The threaded flux adds phi/Ly per unit of d_y (phi/Ly on a2 bonds, +-phi/(2 Ly) on the diagonal ones, the
    paper's Phi_ext) in both: the phase around ring 0 is phi (around ring x, 2 Ly flux x + phi). Charge pumping
    threads phi_up = phi_dn, spin pumping phi_dn = -phi_up.

    h1[j, i] = -t exp(i A_ji) is the amplitude of c+_j c_i (HamHubbard's convention), h1[i, j] its conjugate. Returns
    (L, L), or (2, L, L) when phi_dn (default phi_up) differs from phi_up; complex128.
    """
    if gauge not in CYLINDER_GAUGES:
        raise ValueError(f"gauge must be one of {CYLINDER_GAUGES}, got {gauge!r}")
    phi_dn = phi_up if phi_dn is None else phi_dn
    bonds = triangular_cylinder_bonds(Lx, Ly)
    B = flux / (SQRT3 / 4)
    L = Lx * Ly

    def gauge_phase(dy, x_mid):
        if gauge == "midpoint":
            return B * x_mid * dy
        x = x_mid / (SQRT3 / 2)  # the ring of an a2 bond, x + 1/2 for the bonds between rings x and x + 1
        if dy == 1.0:
            return 2.0 * flux * x
        return 0.0 if dy > 0 else -2.0 * flux * x

    def one_spin(phi):
        h1 = np.zeros((L, L), dtype=complex)
        for i, j, dy, x_mid in bonds:
            amplitude = -t * np.exp(1j * (gauge_phase(dy, x_mid) + phi * dy / Ly))
            h1[j, i] += amplitude  # bonds accumulate (Ly = 2 closes a ring with two bonds)
            h1[i, j] += np.conj(amplitude)
        return h1

    up = one_spin(phi_up)
    if phi_dn == phi_up:
        return up
    return np.stack([up, one_spin(phi_dn)])


# ---------------------------------------------------------------------------------------------
# The XC cylinder: circumference along a next-nearest-neighbour direction (arXiv:2608.02753's clusters, opened)
# ---------------------------------------------------------------------------------------------
#
# The sqrt(3)L x sqrt(3)L tori of Roth, Millis and Soejima (arXiv:2608.02753, App. A; 3L^2 sites) are periodic along
# T1 = L (0, sqrt3), a next-nearest-neighbour direction, and T2 = L (3/2, sqrt3/2). Opening T2 leaves an XC cylinder:
# periodic along y with circumference L sqrt3, i.e. columns of Ly = L sites at x = c/2 (c = 0 .. Lx-1, Lx = 3L), so
# 3L^2 sites in all (L = 4: 12 columns of 4, 48 sites). One bond direction lies along the cylinder's axis.


def triangular_xc_bonds(Lx, Ly):
    """The nearest-neighbour bonds of the triangular lattice on the XC cylinder of Lx columns of Ly sites.

    Site (c, k) sits at x = c/2, y = sqrt3 (k + (c mod 2)/2), index c * Ly + k (column after column); y is periodic
    with period Ly sqrt3, x is open. Every bond (i, j, d_y, x_mid) goes from site i to site j: (c, k) -> (c+1, k +
    (c mod 2)) (d_y = +sqrt3/2), (c, k) -> (c+1, k - 1 + (c mod 2)) (d_y = -sqrt3/2) and (c, k) -> (c+2, k) (d_y = 0,
    along the axis); x_mid is the x coordinate of the bond's middle."""
    if Lx < 1 or Ly < 2:
        raise ValueError("the XC cylinder needs Lx >= 1 columns of Ly >= 2 sites")
    bonds = []
    for c in range(Lx):
        odd = c % 2
        for k in range(Ly):
            i = cylinder_index(c, k, Ly)
            if c + 1 < Lx:
                bonds.append((i, cylinder_index(c + 1, k + odd, Ly), SQRT3 / 2, (c + 0.5) / 2))
                bonds.append((i, cylinder_index(c + 1, k - 1 + odd, Ly), -SQRT3 / 2, (c + 0.5) / 2))
            if c + 2 < Lx:
                bonds.append((i, cylinder_index(c + 2, k, Ly), 0.0, (c + 1) / 2))
    return bonds


def triangular_xc_triangles(Lx, Ly):
    """Every elementary triangle of the XC cylinder as (i, j, k), counterclockwise: each has one bond along the axis,
    (c, k) -> (c+2, k), with the site of column c+1 above it ((c, k), (c+2, k), (c+1, k + (c mod 2))) or below it
    ((c, k), (c+1, k - 1 + (c mod 2)), (c+2, k)), for c = 0 .. Lx-3."""
    triangles = []
    for c in range(Lx - 2):
        odd = c % 2
        for k in range(Ly):
            i, j = cylinder_index(c, k, Ly), cylinder_index(c + 2, k, Ly)
            triangles.append((i, j, cylinder_index(c + 1, k + odd, Ly)))
            triangles.append((i, cylinder_index(c + 1, k - 1 + odd, Ly), j))
    return triangles


def triangular_flux_xc_cylinder(Lx, Ly, *, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=None):
    """h1 of the triangular-lattice Hofstadter model on the XC cylinder (triangular_xc_bonds), with `flux` through
    every triangle (counterclockwise) and the flux phi_s threaded through the cylinder for spin s, in the Landau gauge
    A = (0, B x), B sqrt(3)/4 = flux, evaluated at each bond's middle (triangular_flux_cylinder's "midpoint" gauge on
    this lattice): A_ji = B x_mid d_y, plus phi d_y / (Ly sqrt3) (the phase around a column is phi plus the Landau
    part). The phases depend on x alone, so the cylinder is invariant under y -> y + sqrt3 (k -> k + 1).
    h1[j, i] = -t exp(i A_ji); (L, L), or (2, L, L) when phi_dn (default phi_up) differs; complex128."""
    phi_dn = phi_up if phi_dn is None else phi_dn
    bonds = triangular_xc_bonds(Lx, Ly)
    B = flux / (SQRT3 / 4)
    L = Lx * Ly
    circumference = Ly * SQRT3

    def one_spin(phi):
        h1 = np.zeros((L, L), dtype=complex)
        for i, j, dy, x_mid in bonds:
            amplitude = -t * np.exp(1j * (B * x_mid * dy + phi * dy / circumference))
            h1[j, i] += amplitude  # bonds accumulate (Ly = 2 gives two bonds between the same sites)
            h1[i, j] += np.conj(amplitude)
        return h1

    up = one_spin(phi_up)
    if phi_dn == phi_up:
        return up
    return np.stack([up, one_spin(phi_dn)])


def triangle_fluxes(h1, triangles):
    """The flux through every triangle (i, j, k) of a hopping matrix h1 (amplitude of c+_j c_i at h1[j, i]), in
    (-pi, pi]: the phase of the hops i -> j -> k -> i, -h1[j, i] (-h1[k, j]) (-h1[i, k]) (each hop's -t removed)."""
    h1 = np.asarray(h1)
    return np.array([np.angle(-h1[j, i] * -h1[k, j] * -h1[i, k]) for i, j, k in triangles])


def ring_translation(Lx, Ly) -> np.ndarray:
    """The permutation matrix of y -> y + 1 on the YC cylinder (index x * Ly + y): P h1 P^T = h1 for a
    y-invariant gauge."""
    L = Lx * Ly
    P = np.zeros((L, L))
    for x in range(Lx):
        for y in range(Ly):
            P[cylinder_index(x, y + 1, Ly), cylinder_index(x, y, Ly)] = 1.0
    return P


def ring_dimerized(h1, Lx, Ly, delta) -> np.ndarray:
    """h1 (L, L) or (2, L, L) of the YC cylinder (index x * Ly + y) with every hop between rings x and x + 1 (both
    directions, both spins) scaled by 1 + delta (-1)^x: a column dimerization of the inter-ring bonds, the pattern of
    the chiral spin liquid on odd cylinders (arXiv:2406.15348, 2510.19907). The factors are real and positive for
    |delta| < 1, so every phase, the flux through every triangle and every ring holonomy are unchanged; delta = 0 is h1.
    A field for DMRG trials (hofstadter_cylinder_trial.py --dimer-field): the trial is optimised in it, the CPMC run
    uses h1."""
    h1 = np.array(h1, dtype=complex if np.iscomplexobj(h1) else float, copy=True)
    if abs(delta) >= 1.0:
        raise ValueError(f"|delta| must be < 1 (a positive factor on every bond), got {delta}")
    ring = np.arange(Lx * Ly) // Ly
    factor = np.ones((Lx * Ly, Lx * Ly))
    neighbours = np.abs(ring[:, None] - ring[None, :]) == 1
    lower = np.minimum(ring[:, None], ring[None, :])
    factor[neighbours] = 1.0 + delta * (-1.0) ** lower[neighbours]
    return h1 * factor


def ring_scaled(h1, Lx, Ly, epsilon) -> np.ndarray:
    """h1 (L, L) or (2, L, L) of the YC cylinder (index x * Ly + y) with every hop within a ring (both directions,
    both spins) scaled by 1 - epsilon, the hops between rings unchanged: an anisotropy field that weakens the rings
    against the inter-ring bonds. The factors are real and positive for |epsilon| < 1, so every phase and the flux
    through every triangle are unchanged; epsilon = 0 is h1. A field for DMRG trials (hofstadter_cylinder_trial.py
    --ring-field): energy-optimised DMRG at a small bond over-binds the rings and under-binds the inter-ring bonds
    (YC3x40 U15 bond 256: ring kinetic energy 0.060 too low, a1 and a1 - a2 0.070 too high each), which the field
    counteracts; the trial is optimised in it, its <H> and the CPMC run use h1."""
    h1 = np.array(h1, dtype=complex if np.iscomplexobj(h1) else float, copy=True)
    if abs(epsilon) >= 1.0:
        raise ValueError(f"|epsilon| must be < 1 (a positive factor on every ring bond), got {epsilon}")
    ring = np.arange(Lx * Ly) // Ly
    same = (ring[:, None] == ring[None, :]) & ~np.eye(Lx * Ly, dtype=bool)
    return h1 * np.where(same, 1.0 - epsilon, 1.0)


def ring_modulated(h1, Lx, Ly, epsilon, harmonic=1) -> np.ndarray:
    """h1 (L, L) or (2, L, L) of the YC cylinder (index x * Ly + y) with the hop between (x, y) and (x, y + 1 mod Ly)
    of every ring (both directions, both spins) scaled by 1 + epsilon cos(2 pi harmonic (y + 1/2) / Ly), the same on
    every ring; the hops between rings unchanged. It breaks the ring translation y -> y + 1 (the bond energies vary
    around the ring, momentum +-harmonic) and nothing else: the factors are real and positive for |epsilon| < 1, so
    every phase, the flux through every triangle and the ring holonomies are unchanged; epsilon = 0 is h1. A field
    for DMRG trials (hofstadter_cylinder_trial.py --ring-modulation): a trial with the ring translation broken on
    purpose, for the causal test of whether a broken ring symmetry biases MPS-CPMC; the trial is optimised in it,
    its <H> and the CPMC run use h1."""
    h1 = np.array(h1, dtype=complex if np.iscomplexobj(h1) else float, copy=True)
    if abs(epsilon) >= 1.0:
        raise ValueError(f"|epsilon| must be < 1 (a positive factor on every ring bond), got {epsilon}")
    if Ly < 3:
        raise ValueError(f"the ring modulation needs Ly >= 3 (one bond per neighbouring pair), got Ly = {Ly}")
    factor = np.ones((Lx * Ly, Lx * Ly))
    for x in range(Lx):
        for y in range(Ly):
            i, j = x * Ly + y, x * Ly + (y + 1) % Ly
            f = 1.0 + epsilon * np.cos(2 * np.pi * harmonic * (y + 0.5) / Ly)
            factor[i, j] = factor[j, i] = f
    return h1 * factor


def ring_pairs(Lx, Ly, r_min=1, r_max=None):
    """(i, j, r) int arrays: every site pair (i in ring x, j in ring x + r; index x * Ly + y) with r_min <= r <= r_max
    (default Lx - 1), each pair once, i < j: the terms of the ring spin correlations S_ring(x) . S_ring(x + r) =
    sum_{y, y'} S_(x,y) . S_(x+r,y') (hofstadter_cylinder_trial.py --spin-reward)."""
    r_max = Lx - 1 if r_max is None else min(int(r_max), Lx - 1)
    rows = [(x * Ly + y, (x + r) * Ly + yy, r) for r in range(max(int(r_min), 1), r_max + 1) for x in range(Lx - r)
            for y in range(Ly) for yy in range(Ly)]
    if not rows:
        return tuple(np.zeros(0, dtype=int) for _ in range(3))
    return tuple(np.array(column, dtype=int) for column in zip(*rows))


def ring_holonomy(h1, Lx, Ly, x=0) -> float:
    """The phase of the hops once around ring x (y -> y + 1, Ly times), in (-pi, pi]: phi plus 2 Ly flux x for
    triangular_flux_cylinder."""
    h1 = np.asarray(h1)
    product = 1.0 + 0.0j
    for y in range(Ly):
        i, j = cylinder_index(x, y, Ly), cylinder_index(x, y + 1, Ly)
        product *= -h1[j, i]
    return float(np.angle(product))
