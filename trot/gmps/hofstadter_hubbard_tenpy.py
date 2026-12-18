"""Pair binding in the triangular-lattice Hofstadter-Hubbard model with TeNPy: iDMRG + segment DMRG, as in the paper.

Model (Divic, Crepel, Soejima, Song, Millis, Zaletel, Vishwanath, arXiv:2410.18175; the paper used TeNPy too):

    H = sum_<ij>,s h_ij c+_is c_js + U sum_i (n_i,up - 1/2)(n_i,dn - 1/2),      t = 1,

on the triangular lattice r = n1 a1 + n2 a2 with flux pi/2 through every triangle, in the paper's C6 gauge: the
amplitude of c+_{r+d} c_r is -i t times (-1)^n1 for d = a1, (-1)^(n1+n2) for d = a2, (-1)^n2 for d = a3 = a2 - a1.
Same model, gauge and conventions as hofstadter_hubbard_dmrg.py (block2); see its docstring for the checks of the
gauge. TeNPy's own HofstadterFermions is a different model (spinless fermions on the square lattice).

Method (the paper's, Sec. IV):
  1. iDMRG for the half-filled ground state on an infinite cylinder (GroundStateSearch, conserving N and Sz).
  2. Charged excitations with "infinite boundary conditions": cut a segment of n_rings rings out of the infinite
     ground state, keep the converged infinite environments left and right, switch the segment to N + Q electrons
     and run DMRG on the segment only (TeNPy's OrthogonalExcitations with switch_charge_sector). The excitation
     energy E_Q = E_segment(N + Q) - E_segment(N) has no edges and no finite-length shift of the bulk.
  3. Pair binding E_2e / 2 - E_1e, negative when two added electrons bind. The U term is written particle-hole
     symmetrically, so half filling is at chemical potential 0 and no mu Q term is needed.
  Charges in TeNPy's SpinHalfFermionSite are (N, 2 Sz): 1e is [1, 1]; 2e is [2, 0], which is the lowest state with
  Sz = 0, singlet or triplet.

Geometries: XC (circumference perpendicular to a bond; the paper's XC4 is --Ly 4; Ly a multiple of 4) and YC
(circumference along a2; Ly even). The MPS unit cell is --Lx rings (even, the period of the gauge). --twist is the
flux through the cylinder in units of pi; 0 is the paper's "zero flux" convention (the magnetic translation around
the cylinder is 1). For XC4 the paper does not say which one it used; 0 and 1 both keep the SO(4) symmetry.

Paper's numbers for XC4 (segment DMRG, chi 1024; its pair wavefunction uses 120 rings): E_2e/2 - E_1e < 0 from
U = 0 to at least 15, deepest about -0.12 near U = 9; IQH -> chiral spin liquid at U about 11.5-12.

Checks:
  * The model (both geometries, twist 0 and 1, U = 0 and 6) agrees with exact diagonalization to 1e-11 on 8-site tori
    (bc_MPS='finite' with both directions periodic), and to 1e-6 (truncation) on a 12-site YC2 torus.
  * Exact U = 0 values on the infinite XC4 cylinder (free fermions, from a 1200-site torus): energy per site
    -2.3708448314 (twist 0) and -2.4320134468 (twist 1); E_1e = sqrt(3) (twist 0) and 2 (twist 1); E_2e/2 - E_1e = 0.
    iDMRG at U = 0 is off by 2.4e-2, 4.9e-3, 8.9e-4 per site at chi = 64, 128, 256: the state is quite entangled,
    so use chi >= 1024 as the paper did.
  * Whole pipeline at U = 0, chi = 128, 8 rings: E_1e = 1.8726 (sqrt(3) plus confinement in 8 rings and truncation),
    E_2e/2 - E_1e = +0.008 instead of 0, a truncation error at chi = 128. So converge in chi (and rings) before
    reading pair bindings of order 0.01-0.1.

Usage (in the TeNPy venv ~/.tenpy):

    ~/.tenpy/bin/python hofstadter_hubbard_tenpy.py --U 9 --chi 1024 --rings 40
    ~/.tenpy/bin/python hofstadter_hubbard_tenpy.py --U 3 6 9 12 15 --chi 512 1024 2048 --rings 40 --out-dir runs_xc4

For each U and chi it writes the ground state and the excitations as .h5 files in --out-dir (the ground-state file
is reused if it is there) and appends the energies to --out-dir/summary.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tenpy
from tenpy.models.lattice import Lattice, Triangular
from tenpy.models.model import CouplingMPOModel
from tenpy.networks.site import SpinHalfFermionSite
from tenpy.tools import hdf5_io

# ---------------------------------------------------------------------------------------------------------------------
# Lattices and model
# ---------------------------------------------------------------------------------------------------------------------


def c6_gauge_amplitude(direction, n1, n2, t=1.0):
    """Amplitude of c+_{r+d} c_r in the paper's C6 gauge, for the bond from r = (n1, n2) along direction d."""
    sign = lambda n: -1 if n % 2 else 1  # (-1)^n
    return -1j * t * {(1, 0): sign(n1), (0, 1): sign(n1 + n2), (-1, 1): sign(n2)}[direction]


class TriangularXC(Lattice):
    """XC cylinder. Unit cell of two sites, u = 0 at the origin and u = 1 at a2; Bravais vectors a1 (along the
    cylinder) and 2 a2 - a1 (around it, perpendicular to a1). Unit cell (x, y) site u is r = n1 a1 + n2 a2 with
    n1 = x - y, n2 = 2 y + u, so a ring (fixed x) is a zigzag column of Ly sites."""

    # nearest-neighbour bonds: (u1, u2, dx between the unit cells, bond direction d in (n1, n2))
    bonds = [(0, 0, (1, 0), (1, 0)), (1, 1, (1, 0), (1, 0)),  # a1
             (0, 1, (0, 0), (0, 1)), (1, 0, (1, 1), (0, 1)),  # a2
             (0, 1, (-1, 0), (-1, 1)), (1, 0, (0, 1), (-1, 1))]  # a3 = a2 - a1

    def __init__(self, Lx, Ly, site, **kwargs):
        if Ly % 4:
            raise ValueError("XC needs Ly a multiple of 4 for the C6 gauge")
        kwargs.setdefault("basis", np.array([[1.0, 0.0], [0.0, np.sqrt(3)]]))
        kwargs.setdefault("positions", np.array([[0.0, 0.0], [0.5, np.sqrt(3) / 2]]))
        super().__init__([Lx, Ly // 2], [site, site], **kwargs)

    @staticmethod
    def n1n2(x, y, u):
        return x - y, 2 * y + u


class TriangularYC(Triangular):
    """YC cylinder: TeNPy's Triangular lattice (basis a1, a2) with the circumference along a2, so (n1, n2) = (x, y)."""

    bonds = [(0, 0, (1, 0), (1, 0)), (0, 0, (0, 1), (0, 1)), (0, 0, (-1, 1), (-1, 1))]  # a1, a2, a3

    def __init__(self, Lx, Ly, site, **kwargs):
        if Ly % 2:
            raise ValueError("YC needs Ly even for the C6 gauge")
        super().__init__(Lx, Ly, site, **kwargs)

    @staticmethod
    def n1n2(x, y, u):
        return x, y


class TriangularHofstadterHubbard(CouplingMPOModel):
    """Spinful fermions on the triangular lattice, flux pi/2 per triangle (C6 gauge), particle-hole symmetric Hubbard U.

    Model parameters: geometry ('XC' or 'YC'), Lx (rings in the MPS unit cell, even), Ly (sites around), t, U,
    twist (flux through the cylinder, units of pi), bc_MPS ('infinite', or 'finite' for a torus, used in tests)."""

    def init_sites(self, model_params):
        return SpinHalfFermionSite(cons_N="N", cons_Sz="Sz")

    def init_lattice(self, model_params):
        geometry = model_params.get("geometry", "XC", str)
        Lx = model_params.get("Lx", 2, int)
        Ly = model_params.get("Ly", 4, int)
        bc_MPS = model_params.get("bc_MPS", "infinite", str)
        if Lx % 2:
            raise ValueError("Lx must be even (the C6 gauge has period 2 along the cylinder)")
        lattice_class = {"XC": TriangularXC, "YC": TriangularYC}[geometry]
        # periodic in both directions: an infinite cylinder for bc_MPS='infinite', a torus for 'finite'
        return lattice_class(Lx, Ly, self.init_sites(model_params), bc="periodic", bc_MPS=bc_MPS)

    def init_terms(self, model_params):
        t = model_params.get("t", 1.0, "real")
        U = model_params.get("U", 0.0, "real")
        twist = model_params.get("twist", 0.0, "real")

        # hopping: conj(A) c+_r c_{r+d} + h.c., with A the C6-gauge amplitude of c+_{r+d} c_r
        for u1, u2, dx, direction in self.lat.bonds:
            shape, shift = self.lat.coupling_shape(dx)
            strength = np.zeros(shape, dtype=complex)
            for cell in np.ndindex(shape):
                x, y = np.array(cell) - shift  # TeNPy's convention: strength[cell] is for the first operator at cell - shift
                strength[cell] = np.conj(c6_gauge_amplitude(direction, *self.lat.n1n2(x, y, u1), t))
            strength = self.coupling_strength_add_ext_flux(strength, dx, [0.0, np.pi * twist])
            for spin in ("u", "d"):
                self.add_coupling(strength, u1, "Cd" + spin, u2, "C" + spin, dx, plus_hc=True)

        # U (n_up - 1/2)(n_dn - 1/2) = U n_up n_dn - (U/2) n + U/4
        for u in range(len(self.lat.unit_cell)):
            self.add_onsite(U, u, "NuNd")
            self.add_onsite(-U / 2, u, "Ntot")
            self.add_onsite(U / 4, u, "Id")


# ---------------------------------------------------------------------------------------------------------------------
# iDMRG ground state and segment-DMRG charged excitations
# ---------------------------------------------------------------------------------------------------------------------

# half-filled product states with Sz = 0 on every ring, tiled over the lattice (shape: x, y, unit cell)
HALF_FILLED_PRODUCT_STATE = {"XC": [[["up", "down"]]], "YC": [[["up"], ["down"]]]}


def idmrg_params(chi, svd_min):
    """iDMRG from a product state: double the bond dimension every 10 sweeps from 64 up to chi, then sweep until the
    energy per site changes by less than 1e-9. max_trunc_err=None: TeNPy would otherwise stop at a truncation error
    above 1e-4, which the U = 0 state on XC4 has below chi ~ 128."""
    ramp = [m for m in (64, 128, 256, 512, 1024, 2048, 4096) if m < chi] + [chi]
    return {"mixer": True,
            "trunc_params": {"chi_max": chi, "svd_min": svd_min},
            "chi_list": {10 * k: m for k, m in enumerate(ramp)},
            "max_E_err": 1e-9, "max_S_err": 1e-5, "min_sweeps": 10 * len(ramp), "max_sweeps": 10 * len(ramp) + 200,
            "max_trunc_err": None}


def segment_dmrg_params(chi, svd_min):
    """DMRG on the segment, which starts from the converged ground state (so no ramp of the bond dimension). The
    energy is that of the whole segment (hundreds of t), so the relative tolerance 1e-8 is about 1e-6 t."""
    return {"mixer": True,
            "trunc_params": {"chi_max": chi, "svd_min": svd_min},
            "max_E_err": 1e-8, "max_S_err": 1e-5, "min_sweeps": 6, "max_sweeps": 50,
            "max_trunc_err": None}


def ground_state(model_params, chi, svd_min, filename):
    """iDMRG for the half-filled ground state, saved to filename. Reuses the file if it already exists."""
    if not filename.exists():
        tenpy.run_simulation("GroundStateSearch",
                             model_class="TriangularHofstadterHubbard", model_params=model_params,
                             initial_state_params={"method": "lat_product_state",
                                                   "product_state": HALF_FILLED_PRODUCT_STATE[model_params["geometry"]]},
                             algorithm_params=idmrg_params(chi, svd_min),
                             output_filename=str(filename), save_psi=True)
    return hdf5_io.load(filename)


def charged_excitation(gs_filename, charge, n_rings, Lx, chi, svd_min, filename):
    """Energy of the lowest state with charge [N, 2 Sz] added to the ground state, by DMRG on a segment of n_rings rings
    with the infinite ground state's environments on both sides. Saved to filename; reuses the file if it exists."""
    if not filename.exists():
        tenpy.run_simulation("OrthogonalExcitations",
                             ground_state_filename=str(gs_filename),
                             segment_enlarge=n_rings // Lx,  # number of MPS unit cells in the segment
                             switch_charge_sector=charge,
                             N_excitations=1,
                             algorithm_params=segment_dmrg_params(chi, svd_min),
                             output_filename=str(filename), save_psi=True)
    return float(np.real(hdf5_io.load(filename)["excitation_energies"][0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--geometry", choices=["XC", "YC"], default="XC")
    parser.add_argument("--Ly", type=int, default=4, help="sites around the cylinder (XC4: 4)")
    parser.add_argument("--Lx", type=int, default=2, help="rings in the iMPS unit cell (even)")
    parser.add_argument("--U", type=float, nargs="+", required=True)
    parser.add_argument("--chi", type=int, nargs="+", default=[1024], help="bond dimensions, one run each")
    parser.add_argument("--rings", type=int, default=40,
                        help="segment length in rings (a multiple of Lx); check that E_1e, E_2e have converged in it")
    parser.add_argument("--twist", type=float, default=0.0, help="flux through the cylinder, units of pi")
    parser.add_argument("--svd-min", type=float, default=1e-5,
                        help="discard singular values below this (the paper's Lambda = 1e-5)")
    parser.add_argument("--out-dir", type=Path, default=Path("hofstadter_hubbard_tenpy"))
    args = parser.parse_args()
    if args.rings % args.Lx:
        raise SystemExit("--rings must be a multiple of --Lx")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = args.out_dir / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.exists() else []

    for U in args.U:
        for chi in args.chi:
            model_params = {"geometry": args.geometry, "Lx": args.Lx, "Ly": args.Ly, "t": 1.0, "U": U,
                            "twist": args.twist, "bc_MPS": "infinite"}
            tag = f"{args.geometry}{args.Ly}_U{U:g}_twist{args.twist:g}_chi{chi}"
            gs_file = args.out_dir / f"gs_{tag}.h5"
            gs = ground_state(model_params, chi, args.svd_min, gs_file)

            excitation_file = lambda q: args.out_dir / f"exc_{tag}_rings{args.rings}_{q}e.h5"
            e_1e = charged_excitation(gs_file, [1, 1], args.rings, args.Lx, chi, args.svd_min, excitation_file(1))
            e_2e = charged_excitation(gs_file, [2, 0], args.rings, args.Lx, chi, args.svd_min, excitation_file(2))

            record = {"geometry": args.geometry, "Ly": args.Ly, "Lx": args.Lx, "U": U, "chi": chi, "twist": args.twist,
                      "rings": args.rings, "svd_min": args.svd_min,
                      "energy_per_site": float(np.real(gs["energy"])),
                      "chi_reached": int(max(gs["psi"].chi)),
                      "E_1e": e_1e, "E_2e": e_2e, "pair_binding": e_2e / 2 - e_1e}
            summary.append(record)
            summary_file.write_text(json.dumps(summary, indent=1))
            print(f"\n{tag}: energy per site {record['energy_per_site']:.10f}, E_1e = {e_1e:.6f}, E_2e = {e_2e:.6f}, "
                  f"E_2e/2 - E_1e = {e_2e / 2 - e_1e:+.6f}\n", flush=True)


if __name__ == "__main__":
    main()
