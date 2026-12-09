from __future__ import annotations

from dataclasses import dataclass

import jax
import numpy as np
from jax import tree_util


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HamHubbard:
    """
    Hubbard Hamiltonian data: H = sum_s sum_ij h1_s[i, j] c+_is c_js + sum_i u_i n_i,up n_i,dn.

    h1: one body term, (norb, norb) for both spins or (2, norb, norb) per spin (h1[0] up, h1[1] down, e.g. a
      threaded spin flux); real symmetric or complex Hermitian (Peierls phases: h1[i, j] is the amplitude of
      c+_i c_j, see triangular_flux_cylinder)
    u: on site interaction, a scalar or (norb,) per site (e.g. the U ramp of a DMRG-style scan)

    CPMC and MPS-CPMC (trot.prop.cpmc, trot.prop.mps_cpmc) support all of these; the spin (magnetic) HS decomposition
    keeps the auxiliary fields real, and a complex h1 turns the sign problem into a phase problem, handled by the
    phaseless constraint (trot.gmps.engine.constrain_ratio).
    """

    h1: jax.Array
    u: float

    def tree_flatten(self):
        return (self.h1, self.u), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        h1, u = children
        return cls(h1=h1, u=u)


def hopping_matrix(n: int, hopping: float) -> np.ndarray:
    """Open-chain nearest-neighbour hopping, h1[i, i+1] = h1[i+1, i] = -hopping."""
    h1 = np.zeros((n, n))
    i = np.arange(n - 1)
    h1[i, i + 1] = h1[i + 1, i] = -hopping
    return h1


def square_hopping_matrix(Lx, Ly, hopping, boundary_x="open", boundary_y="open"):
    """Nearest-neighbour hopping on an Lx x Ly lattice, site x*Ly + y.

    Boundaries are "open", "periodic" or "antiperiodic" (the wrap bonds change sign, which keeps
    h1 real and lifts the free-fermion shell degeneracy of the torus). Bonds accumulate, so a
    periodic side of length 2 carries a doubled bond.
    """
    signs = {"open": 0.0, "periodic": 1.0, "antiperiodic": -1.0}
    if boundary_x not in signs or boundary_y not in signs:
        raise ValueError("boundaries must be 'open', 'periodic', or 'antiperiodic'")
    bonds = []
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            if x + 1 < Lx:
                bonds.append((i, i + Ly, 1.0))
            elif Lx > 1 and signs[boundary_x]:
                bonds.append((i, y, signs[boundary_x]))
            if y + 1 < Ly:
                bonds.append((i, i + 1, 1.0))
            elif Ly > 1 and signs[boundary_y]:
                bonds.append((i, x * Ly, signs[boundary_y]))
    h1 = np.zeros((Lx * Ly, Lx * Ly))
    for i, j, sign in bonds:
        h1[i, j] -= sign * hopping
        h1[j, i] -= sign * hopping
    return h1



# ---------------------------------------------------------------------------------------------
# Spin-dependent one-body matrices, site-dependent U, Peierls phases (trot.ham.flux_lattices, NumPy only)
# ---------------------------------------------------------------------------------------------

from trot.ham.flux_lattices import (  # noqa: E402,F401  (re-exported)
    SQRT3,
    check_h1,
    cylinder_index,
    cylinder_u_ramp,
    ring_holonomy,
    ring_translation,
    site_u,
    triangle_fluxes,
    triangular_cylinder_bonds,
    triangular_cylinder_triangles,
    triangular_flux_cylinder,
)


def spin_h1(h1):
    """(h1_up, h1_dn) of a (norb, norb) or (2, norb, norb) one-body matrix (NumPy or JAX arrays, not copied)."""
    if h1.ndim == 3:
        return h1[0], h1[1]
    return h1, h1


def is_complex_hamiltonian(ham_data) -> bool:
    return bool(np.iscomplexobj(ham_data.h1))
