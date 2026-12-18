"""Pair binding in the triangular-lattice Hofstadter-Hubbard model with block2 DMRG (complex, spin-adapted).

Model (Divic, Crepel, Soejima, Song, Millis, Zaletel, Vishwanath, arXiv:2410.18175):

    H = sum_<ij>,s h_ij c+_is c_js + U sum_i (n_i,up - 1/2)(n_i,dn - 1/2),      t = 1,

on the triangular lattice r = n1 a1 + n2 a2 (a1 = x, a2 = x/2 + y sqrt(3)/2), with flux pi/2 (a quarter flux quantum)
through every triangle. Gauge: the paper's C6 gauge (its Fig. 1b and Eq. 5), purely imaginary hoppings on a 4-site
magnetic cell. The amplitude of c+_{r+d} c_r is -i t times

    d = a1:          (-1)^n1
    d = a2:          (-1)^(n1 + n2)
    d = a3 = a2-a1:  (-1)^n2

Purely imaginary hoppings keep the SO(4) symmetry, so the spectrum is particle-hole symmetric and half filling
(N = number of sites) sits at chemical potential 0. Checked: every triangle encloses +pi/2 (the script asserts it on
the cluster it builds); the free bands are +-2t sqrt(cos^2 k1 + cos^2 k2 + cos^2(k1 + k2)) and 4 |<eps_->| = 9.6081 t,
the paper's mean-field U* (its Eq. 41).

block2 handles the complex hoppings with SymmetryTypes.SU2 | SymmetryTypes.CPX (complex numbers, U(1) charge,
SU(2) spin). Checked against exact diagonalization to 1e-11 on an 8-site XC4 cylinder (U = 0 and 6, N = 8, 9, 10,
S = 0, 1/2, 1) and on the 12-site 6x2 torus.

What it computes, for every U: ground-state energies with N0 = number of sites (half filling), N0 + 1 (S = 1/2) and
N0 + 2 (S = 0 and S = 1), then

    E_1e = E(N0 + 1) - E(N0),   E_2e = min_S E(N0 + 2) - E(N0),   pair binding = E_2e / 2 - E_1e,

negative when two added electrons bind (the paper's measure). Adding holes gives the same numbers (particle-hole
symmetry).

Geometries (--geometry), sites ordered ring by ring for the MPS:
    torus  identifications Lx a1 and Ly a2 + shift a1. The paper's ED clusters:
               4x4 torus: --Lx 4 --Ly 4 --shift 0
               6x2 torus: --Lx 6 --Ly 2 --shift -4
           (other choices, e.g. "an alternative 6x2 identification", gave no pairing in the paper).
           An XC4 cylinder closed into a torus (no edges): --Ly 4 --shift -2 --Lx 6
    XC     cylinder, circumference Ly a2 - (Ly/2) a1 (perpendicular to a bond), rings = zigzag columns, open along a1.
           The paper's DMRG geometry is XC4 (Ly = 4), infinite. Ly must be a multiple of 4 for the C6 gauge.
    YC     cylinder, circumference Ly a2 (along a bond), open along a1. Ly even.

Reference numbers from the paper (pair binding E_2e/2 - E_1e, read from its text):
    6x2 torus ED:            negative for 0 < U <= 7.5, deepest about -0.06 near U = 5
    4x4 torus ED:            negative for 0 < U <= 10,  deepest about -0.13 near U = 6
    XC4 infinite cylinder:   negative from U = 0 to at least 15, deepest about -0.12 near U = 9 (segment DMRG, chi 1024)
    IQH -> chiral spin liquid transition at U* about 11.5-12 (iDMRG)
Exact diagonalization of the 6x2 torus with this gauge (twist 0) reproduces the paper's 6x2 numbers: at U = 5
E(N0) = -30.11510021, E_1e = 1.631770, E_2e/2 - E_1e = -0.063818 (deepest), and the sign turns between U = 7.5
(-0.0107) and U = 8 (+0.0095).

Things to keep in mind:
  * Open cylinders: for U < U* the state is an integer quantum Hall state with charged chiral modes at the open ends,
    and the added electrons can sit there instead of the bulk. The paper avoids this with infinite / segment DMRG.
    The output keeps <n_i> for every sector: look at where the added charge goes (density(N0+Q) - density(N0)),
    or use a torus.
  * Flux through the cylinder (--twist-y, in units of pi). Twist 0 is the paper's "zero flux" convention (magnetic
    translation around the circumference = 1, as for its even-Ly YC cylinders and tori). Twists 0 and 1 both keep
    SO(4). The paper's text does not say which one it used for XC4; twist 1 is the other natural choice (the
    two-sublattice gauge with real a2 hoppings).
  * Energies are from the last sweep at the largest bond dimension; the per-stage energies and discarded weights are
    saved for an extrapolation in the discarded weight. Pair binding is a difference of numbers of order N, so
    converge the energies well below the binding you want to resolve (0.01 t).

Usage (environment variables as in the other block2 scripts here: OMP_NUM_THREADS, STACK_GB, B2_SCRATCH or TMPDIR):

    python hofstadter_hubbard_dmrg.py --geometry torus --Lx 6 --Ly 2 --shift -4 --U 1 2 3 4 5 6 7 8 --bond-dims 500 1000 2000
    python hofstadter_hubbard_dmrg.py --geometry torus --Lx 4 --Ly 4 --U 2 4 6 8 10 --bond-dims 1000 2000 4000 6000
    python hofstadter_hubbard_dmrg.py --geometry XC --Ly 4 --Lx 12 --U 6 9 12 --bond-dims 1000 2000 4000

Results go to a JSON file (--out), written after every finished sector; a rerun with the same --out skips the
sectors already there, so a killed job can be resubmitted as is.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

# ---------------------------------------------------------------------------------------------------------------------
# Lattice and gauge
# ---------------------------------------------------------------------------------------------------------------------

# the three bond directions in (n1, n2) coordinates: a1, a2, a3 = a2 - a1
BOND_DIRECTIONS = [(1, 0), (0, 1), (-1, 1)]


def c6_gauge_amplitude(direction, n1, n2, t=1.0):
    """Amplitude of c+_{r+d} c_r in the paper's C6 gauge, for the bond from r = (n1, n2) along direction d."""
    sign = {(1, 0): (-1) ** n1, (0, 1): (-1) ** (n1 + n2), (-1, 1): (-1) ** n2}[direction]
    return -1j * t * sign


def build_lattice(geometry, Lx, Ly, shift=0):
    """Sites (n1, n2) in MPS order (ring by ring along a1, then by row n2), and wrap(m1, m2), which maps any lattice
    point onto (index of the site it is identified with, (windings along x, windings around y)), or None when the
    point lies beyond an open end."""
    if geometry == "YC":
        shift, periodic_x = 0, False
        ring = lambda n1, n2: n1
    elif geometry == "XC":
        shift, periodic_x = -Ly // 2, False
        ring = lambda n1, n2: n1 + n2 // 2  # zigzag column perpendicular to a1
    elif geometry == "torus":
        periodic_x = True
        ring = lambda n1, n2: n1
    else:
        raise ValueError(geometry)
    # the C6 gauge has period 2 in n1 and n2, so every identification vector needs even components
    if Ly % 2 or shift % 2 or (periodic_x and Lx % 2):
        raise ValueError(f"the C6 gauge is not periodic on {geometry} Lx={Lx} Ly={Ly} shift={shift}")

    # the site in ring k and row n2 has n1 = k - ring(0, n2)
    sites = [(k - ring(0, n2), n2) for k in range(Lx) for n2 in range(Ly)]
    index = {site: i for i, site in enumerate(sites)}

    def wrap(m1, m2):
        wy, m2 = divmod(m2, Ly)  # around the circumference: subtract wy (Ly a2 + shift a1)
        m1 -= wy * shift
        wx, k = divmod(ring(m1, m2), Lx)
        if wx and not periodic_x:
            return None  # beyond an open end
        m1 -= wx * Lx
        return index[(m1, m2)], (wx, wy)

    return sites, wrap


def hopping_matrix(sites, wrap, t=1.0, twist=(0.0, 0.0)):
    """h with H_hop = sum_ij,s h_ij c+_is c_js. A hop that winds around the cylinder (torus) picks up exp(i twist)."""
    h = np.zeros((len(sites), len(sites)), dtype=complex)
    for i, (n1, n2) in enumerate(sites):
        for d in BOND_DIRECTIONS:
            target = wrap(n1 + d[0], n2 + d[1])
            if target is None:
                continue
            j, windings = target
            amplitude = c6_gauge_amplitude(d, n1, n2, t) * np.exp(1j * np.dot(windings, twist))
            h[j, i] += amplitude
            h[i, j] += np.conj(amplitude)
    return h


def triangle_fluxes(sites, wrap, h, t=1.0):
    """Flux through every triangle of the cluster, counterclockwise: the product of the Peierls phases
    exp(i theta_{i->j}) = -h_ji / t around the up triangle (r, r+a1, r+a2) and the down triangle (r, r+a2, r+a3) of
    every site r. Should all be +pi/2."""
    fluxes = []
    for n1, n2 in sites:
        for corners in ([(0, 0), (1, 0), (0, 1)], [(0, 0), (0, 1), (-1, 1)]):
            points = [wrap(n1 + a, n2 + b) for a, b in corners]
            if None in points:
                continue
            i, j, k = (p[0] for p in points)
            fluxes.append(np.angle((-h[j, i] / t) * (-h[k, j] / t) * (-h[i, k] / t)))
    return np.array(fluxes)


# ---------------------------------------------------------------------------------------------------------------------
# DMRG
# ---------------------------------------------------------------------------------------------------------------------


def dmrg_ground_state(h, U, n_elec, twice_spin, bond_dims, sweeps_per_bond_dim, final_sweeps, scratch, n_threads,
                      stack_gb):
    """Lowest energy of H (with the particle-hole symmetric U term) at fixed N and S, by two-site DMRG from a random
    MPS, growing the bond dimension through bond_dims. Returns the energies and discarded weights of each stage,
    and the site densities <n_i> of the final MPS."""
    n_sites = h.shape[0]
    scratch.mkdir(parents=True, exist_ok=True)
    driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SU2 | SymmetryTypes.CPX, n_threads=n_threads,
                        stack_mem=stack_gb << 30)
    driver.initialize_system(n_sites=n_sites, n_elec=n_elec, spin=twice_spin)

    # spin-adapted operators: (C+D)0 on sites (i, j) is (c+_i,up c_j,up + c+_i,dn c_j,dn) / sqrt(2), and
    # ((C+(C+D)0)1+D)0 on (i, i, i, i) is n_i,up n_i,dn
    b = driver.expr_builder()
    i, j = np.nonzero(h)
    b.add_term("(C+D)0", np.column_stack([i, j]).ravel(), np.sqrt(2) * h[i, j])
    b.add_term("((C+(C+D)0)1+D)0", np.repeat(np.arange(n_sites), 4), U)
    # U (n_up - 1/2)(n_dn - 1/2) = U n_up n_dn - (U/2) n + U/4: at fixed N the last two are a constant
    b.add_const(U * (n_sites / 4 - n_elec / 2))
    mpo = driver.get_mpo(b.finalize(), iprint=0)

    # schedule: sweeps_per_bond_dim sweeps with noise at every bond dimension, then final_sweeps without noise
    schedule_m, schedule_noise = [], []
    for stage, m in enumerate(bond_dims):
        schedule_m += [m] * sweeps_per_bond_dim
        schedule_noise += [1e-4 if stage == 0 else 1e-5] * sweeps_per_bond_dim
    schedule_m += [bond_dims[-1]] * final_sweeps
    schedule_noise += [0.0] * final_sweeps
    n_sweeps = len(schedule_m)

    ket = driver.get_random_mps(tag="KET", bond_dim=bond_dims[0], nroots=1)
    driver.dmrg(mpo, ket, n_sweeps=n_sweeps, bond_dims=schedule_m, noises=schedule_noise,
                thrds=[1e-9] * n_sweeps, tol=0, iprint=1)  # tol=0: run every sweep of the schedule
    sweep_m, sweep_discarded, sweep_energies = driver.get_dmrg_results()
    sweep_energies = np.array([float(np.real(np.ravel(e)[0])) for e in sweep_energies])
    sweep_discarded = np.array(sweep_discarded, dtype=float)

    # one number per bond dimension, for extrapolation: the last sweep's energy and the largest discarded weight
    stages = []
    for m in bond_dims:
        last = max(s for s in range(n_sweeps) if schedule_m[s] == m)
        in_stage = [s for s in range(n_sweeps) if schedule_m[s] == m]
        stages.append({"bond_dim": m, "energy": sweep_energies[last],
                       "discarded_weight": float(sweep_discarded[in_stage].max())})

    density = np.real(np.diag(driver.get_1pdm(ket)))  # spin-summed <n_i>
    return {"energy": sweep_energies[-1], "stages": stages, "density": density.tolist(),
            "sweep_energies": sweep_energies.tolist(), "sweep_discarded_weights": sweep_discarded.tolist()}


# ---------------------------------------------------------------------------------------------------------------------
# Main: pair binding for every U
# ---------------------------------------------------------------------------------------------------------------------

# (label, electrons added to half filling, 2S)
SECTORS = [("0e", 0, 0), ("1e", 1, 1), ("2e_singlet", 2, 0), ("2e_triplet", 2, 2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--geometry", choices=["torus", "XC", "YC"], required=True)
    parser.add_argument("--Lx", type=int, required=True, help="rings along a1")
    parser.add_argument("--Ly", type=int, required=True, help="sites around the circumference")
    parser.add_argument("--shift", type=int, default=0, help="torus only: second identification Ly a2 + shift a1")
    parser.add_argument("--U", type=float, nargs="+", required=True)
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--twist-x", type=float, default=0.0, help="flux threaded along a1 (torus), units of pi")
    parser.add_argument("--twist-y", type=float, default=0.0, help="flux threaded around the circumference, units of pi")
    parser.add_argument("--bond-dims", type=int, nargs="+", default=[500, 1000, 2000])
    parser.add_argument("--sweeps-per-bond-dim", type=int, default=4)
    parser.add_argument("--final-sweeps", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    n_threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    stack_gb = int(os.environ.get("STACK_GB", 16))
    scratch_root = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch_root /= f"block2_hh_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    name = f"{args.geometry}{args.Ly}x{args.Lx}" + (f"_shift{args.shift}" if args.geometry == "torus" else "")
    out = args.out or Path(f"hofstadter_hubbard_{name}_twist{args.twist_x:g}_{args.twist_y:g}.json")

    # lattice, hoppings, and the flux check
    sites, wrap = build_lattice(args.geometry, args.Lx, args.Ly, args.shift)
    twist = (np.pi * args.twist_x, np.pi * args.twist_y)
    h = hopping_matrix(sites, wrap, args.t, twist)
    fluxes = triangle_fluxes(sites, wrap, h, args.t)
    assert np.allclose(h, h.conj().T)
    assert np.allclose(fluxes, np.pi / 2), "a triangle does not enclose flux pi/2"
    n_sites = len(sites)
    n0 = n_sites  # half filling
    print(f"{name}: {n_sites} sites, {len(fluxes)} triangles all with flux pi/2, {np.count_nonzero(h) // 2} bonds, "
          f"twist {args.twist_x:g} pi, {args.twist_y:g} pi; block2 SU2|CPX, {n_threads} threads", flush=True)

    # results file: {"settings": ..., "sites": ..., "runs": {U: {sector: result}}}, reused if it exists
    settings = {k: v for k, v in vars(args).items() if k not in ("U", "out")}
    if out.exists():
        data = json.loads(out.read_text())
        if data["settings"] != settings:
            raise SystemExit(f"{out} was made with other settings: {data['settings']}")
    else:
        data = {"settings": settings, "sites": sites, "hopping_real": h.real.tolist(), "hopping_imag": h.imag.tolist(),
                "runs": {}}

    for U in args.U:
        runs = data["runs"].setdefault(f"{U:g}", {})
        for label, added, twice_spin in SECTORS:
            if label in runs:
                print(f"U = {U:g} {label}: already in {out}, E = {runs[label]['energy']:.10f}", flush=True)
                continue
            scratch = scratch_root / f"U{U:g}_{label}"
            start = time.perf_counter()
            result = dmrg_ground_state(h, U, n0 + added, twice_spin, args.bond_dims, args.sweeps_per_bond_dim,
                                       args.final_sweeps, scratch, n_threads, stack_gb)
            shutil.rmtree(scratch, ignore_errors=True)
            result.update(n_elec=n0 + added, twice_spin=twice_spin, seconds=time.perf_counter() - start)
            runs[label] = result
            out.write_text(json.dumps(data))
            print(f"U = {U:g} {label} (N = {n0 + added}, 2S = {twice_spin}): E = {result['energy']:.10f}, "
                  f"discarded weight {result['stages'][-1]['discarded_weight']:.1e}, {result['seconds']:.0f} s",
                  flush=True)

        e = {label: runs[label]["energy"] for label, _, _ in SECTORS}
        e_1e = e["1e"] - e["0e"]
        e_2e = min(e["2e_singlet"], e["2e_triplet"]) - e["0e"]
        runs["pair_binding"] = e_2e / 2 - e_1e
        out.write_text(json.dumps(data))
        print(f"U = {U:g}: E_1e = {e_1e:.6f}, E_2e = {e_2e:.6f} "
              f"({'singlet' if e['2e_singlet'] <= e['2e_triplet'] else 'triplet'}), "
              f"E_2e/2 - E_1e = {e_2e / 2 - e_1e:+.6f}", flush=True)

    print(f"\n{'U':>6} {'E_2e/2 - E_1e':>15}")
    for U in args.U:
        print(f"{U:6g} {data['runs'][f'{U:g}']['pair_binding']:+15.6f}")
    print(f"saved to {out}")
    shutil.rmtree(scratch_root, ignore_errors=True)


if __name__ == "__main__":
    main()
