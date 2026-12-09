"""Charge and spin pumping on a triangular-lattice Hofstadter-Hubbard YC cylinder (pi/2 flux per triangle, one electron
per site) with block2 SZ|CPX DMRG, as in arXiv:2510.19907 (Gallegos, Magaldi, Millis, White), Fig. 7.

Model and geometry:
- H = -t sum <ij> e^{i A_ij} c+_i c_j + U sum_i n_i,up n_i,dn on an Lx x Ly YC cylinder.
- y is periodic (circumference Ly) and x is open. Site (x, y) is MPS site x Ly + y, ring after ring.
- The gauge is the one of Divic et al. (arXiv:2406.15348, App. A), as in 2510.19907:
  - A = pi x on the vertical bond (x, y+1) <- (x, y);
  - A = 0 on (x+1, y) <- (x, y);
  - A = -pi (x + 1/2) on (x+1, y-1) <- (x, y).
  Every triangle then carries pi/2 (checked at start), and the hoppings do not depend on y.
- Inserted flux: a uniform vector potential along y, the bond phase plus phi dy / Ly. With site positions
  (x sqrt3/2, y + x/2), dy = +1, +1/2 and -1/2 on the three bonds.
- Charge flux: both spins see +phi. Spin flux: the down spins see -phi.

Stages (one per job):
- free: the exact U = 0 pumping, numpy only. At each flux it gives the instantaneous ground state, and the adiabatic
  one (the N/2 eigenvectors with most weight in the previous occupied space, what DMRG continuing from the previous
  state follows). Expected over 2 pi in the quantum Hall phase: charge Delta Q_L = 2, spin Delta S^z_L = 1.
- gs: the zero-flux ground state at U. The paper's start:
  1. The exact U = 0 state as a complex Fishman-White MPS (gaussian_seed.py). Its block2 energy is checked against
     the free-fermion energy.
  2. Sweeps while U is raised in u_steps steps.
  3. The bond ramp at the final U, then sweeps without noise until the energy changes by less than gs_tol.
  The run is checkpointed after every step and resumes from the last one.
- flux: from the gs state, phi = 2 pi k / flux_steps (k = 1..flux_steps; steps of pi/8 by default). Each step does
  flux_sweeps half-sweeps (4 = the paper's two sweeps) at the last bond dimension, without noise, from the previous
  state. After each step it saves the energy, the discarded weight, the site densities, Q_L and S^z_L (left half,
  rings x < Lx/2) and the MPS, so a stopped job resumes after the last step done.
  - --flux-start s first threads from 0 to s x 2pi (backwards for s < 0), then runs the 2pi cycle from there.
    Why: the pumped charge piles up at the edges, and its charging energy grows until a branch where one electron has
    gone back to the other edge (leaving spin-1/2 moments there) is lower. DMRG then jumps (IQH charge pump: at
    1.75pi on YC3, from edge charge -1/2 to about +1.2).
  - Centring the cycle keeps the edge charge within ±1: s = (-1 - q0)/2 for a zero-flux edge charge q0 (YC3 U8:
    q0 = -1/2, s = -0.25; YC5 U8: q0 = +1/2, s = -0.75); s = -0.5 for a spin pump.
  - The pumped amount per 2pi is the same; the outputs carry cycle0 (the cycle's first point) and end in _s<s>.
  - --follow keeps DMRG on the adiabatic branch where it is only metastable. Flux pi is a translation by one ring, so
    the branches are E_m(phi) = E_0(phi - m pi). The CSL spin pump must carry a spinon pair at pi, so it lies above
    the pi-shifted spinon-free branch for |phi| > pi/2, and plain DMRG falls off it (YC3 U15: at 0.875pi).
    - A step that jumped (the OVERLAP or JUMP test) is redone from the previous state with the state it jumped to
      projected out (block2 excited-state DMRG: H + w |low><low|, w = --follow-weight). At most --follow-max redos.
    - Each projected lower branch is carried along: at every later flux it is updated first (from its own state),
      then projected out of the followed state. It is dropped once it lies above the followed state, or once it
      has fallen onto it (overlap with the previous followed state > 1/2).
    - The npz gets n_proj, e_low (the lowest projected energy), redo, and flag 32 (FOLLOW) on redone steps. Lower
      branches are saved next to the MPS (_mps_low<i>/), so a stopped run resumes with them. Files end in _follow.
- es: the entanglement spectrum of the converged gs state (paper Fig. 4).
  - Cuts are between rings, after Lx/4 and Lx/4+1 rings by default (the paper's even/odd cuts).
  - Levels are eps = -ln lambda^2, labelled by N_L and S^z_L, and by K_y in --ky mode. SZ or --ky only.
  - Output: es_<name>[_ky].npz; plot with plot_entanglement_spectrum.py.

    python cylinder_pumping.py --Ly 3 --Lx 40 --stage free
    python cylinder_pumping.py --Ly 3 --Lx 40 --U 8 --stage gs
    python cylinder_pumping.py --Ly 3 --Lx 40 --U 8 --stage flux --kind charge
    python cylinder_pumping.py --Ly 3 --Lx 40 --U 8 --stage gs --su2                  # SU(2) ground state
    python cylinder_pumping.py --Ly 3 --Lx 40 --U 8 --stage flux --kind charge --su2  # SU(2) charge pump

--su2: SU(2)-adapted DMRG (block2 SU2|CPX; bond dims then count multiplets, files end in _su2). Only the charge flux
keeps SU(2), so --kind spin always runs in SZ. The Fishman-White seed is an SZ MPS and pyblock2's SZ -> SU(2)
converter is real-only, so in SU(2) the U = 0 state comes from seed_sweeps of U = 0 DMRG from a random MPS instead.
That is the same exact U = 0 state, and its energy is checked against the free-fermion one.

--ky: hybrid real/momentum space. Every ring is Fourier transformed (the gauge and the inserted flux do not depend on
y), so the total y-momentum K_y (mod Ly) is a conserved quantum number: block2 SAny|CPX with N_up x N_dn x Z_Ly,
files end in _ky.
- Blocks split by K_y as well, which should make the linear algebra cheaper.
- A K_y-conserving flux insertion cannot jump to a branch of different momentum. The level crossings seen in
  real space had |<previous|this>| = 0, which is what such jumps look like.
- The seed is U = 0 DMRG in the target sector (default: the U = 0 ground state's K_y).
- --stage kscan gives the lowest energy in every K_y sector, as a check against the real-space ground state.

--flux-dav-max-iter / --flux-dav-tol cap the Davidson iterations and set the Davidson threshold of the flux steps.
Each step starts next to the answer, and ITensor's default is 2 iterations. The defaults (4000, 1e-8) are block2's,
i.e. no cap.

Environment variables: OMP_NUM_THREADS (threads), STACK_GB (block2 memory in GB), B2_SCRATCH or TMPDIR (scratch).

Output in the working directory:
- free_YC<Ly>x<Lx>.npz
- gs_YC<Ly>x<Lx>_U<U>.npz and gs_YC<Ly>x<Lx>_U<U>_mps/
- flux_YC<Ly>x<Lx>_U<U>_<kind>.npz and its _mps/
Plot with plot_cylinder_pumping.py.
"""

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np

from trot.gmps.hofstadter.gaussian_seed import channel_mps, densities, fill_orbitals, spinful_site_blocks

parser = argparse.ArgumentParser(description="Charge/spin pumping on a pi/2-flux Hofstadter-Hubbard YC cylinder.")
parser.add_argument("--Ly", type=int, default=3, help="circumference (sites per ring), >= 3")
parser.add_argument("--Lx", type=int, default=40, help="number of rings; even, so the half cylinder is Lx/2 rings")
parser.add_argument("--U", type=float, default=None, help="required for the gs and flux stages")
parser.add_argument("--stage", choices=["free", "gs", "flux", "kscan", "es"], required=True,
                    help="kscan (with --ky): the lowest energy in every K_y sector at U, no checkpoints; "
                         "es: the entanglement spectrum of the converged gs state between rings")
parser.add_argument("--cuts", type=int, nargs="+", default=None,
                    help="es: number of rings left of each cut (default Lx/4 and Lx/4+1, the paper's even/odd cuts)")
parser.add_argument("--es-levels", type=int, default=50, help="es: lowest levels printed per cut (the paper shows 50)")
parser.add_argument("--tag", default="", help="appended to the run name (gs/flux/es/kscan files), e.g. _chi to "
                                              "rerun a gs with another bond schedule without touching the first")
parser.add_argument("--kind", choices=["charge", "spin"], default=None, help="flux stage: which flux is inserted")
parser.add_argument("--bond-dims", type=int, nargs="+", default=None,
                    help="bond ramp at the final U; the last one is the flux stage's too. "
                         "Default 250 500 1000 (Ly 3), 600 1200 2400 (Ly 5), 500 1000 2000 otherwise")
parser.add_argument("--seed-chi", type=int, default=None,
                    help="bond of each spin channel of the U=0 seed (the d=4 seed bond is at most its square). "
                         "Default 32 (Ly 3), 48 otherwise")
parser.add_argument("--seed-eps", type=float, default=1e-10, help="mode purity of the Fishman-White plan")
parser.add_argument("--zero-modes", choices=["split", "left", "right", "lowest"], default="split",
                    help="degenerate Fermi level (edge zero modes): up fills the left mode and down the right one "
                         "(split), both the left or both the right one, or eigh's order")
parser.add_argument("--u-steps", type=int, default=4, help="U is raised as U k/u_steps, k = 1..u_steps")
parser.add_argument("--ramp-sweeps", type=int, default=4, help="half-sweeps at each intermediate U (first bond dim)")
parser.add_argument("--bond-sweeps", type=int, default=4, help="half-sweeps at each bond dim of the final-U ramp")
parser.add_argument("--last-bond-sweeps", type=int, default=None,
                    help="half-sweeps (with noise) at the last bond dim of the ramp, before the noise-free sweeps to "
                         "convergence (default: --bond-sweeps)")
parser.add_argument("--gs-max-sweeps", type=int, default=30, help="noise-free half-sweeps at most, after the ramp")
parser.add_argument("--gs-tol", type=float, default=1e-6, help="stop the noise-free sweeps once |DE| < gs_tol")
parser.add_argument("--flux-steps", type=int, default=16, help="flux steps from 0 to 2 pi (16 = pi/8)")
parser.add_argument("--flux-sweeps", type=int, default=4, help="half-sweeps per flux step (the paper's 2 sweeps)")
parser.add_argument("--flux-start", type=float, default=0.0,
                    help="flux stage: first thread from 0 to this flux (units of 2pi, a multiple of 1/flux_steps; "
                         "negative = backwards), then the 2pi cycle from there. A centred cycle keeps the pumped "
                         "edge charge (spin) small: from the zero-flux edge charge -1/2, -0.25 makes the IQH charge "
                         "pump run -1 .. +1 instead of -1/2 .. +3/2. Files then end in _s<start>")
parser.add_argument("--follow", action="store_true",
                    help="flux stage: follow the adiabatic branch where it is metastable. A step that jumped is "
                         "redone with the state it jumped to projected out, and that lower branch is carried along "
                         "and projected out while it stays below. Files end in _follow")
parser.add_argument("--follow-weight", type=float, default=5.0,
                    help="--follow: the penalty w |low><low| per projected branch; must exceed the gap to it (YC3: "
                         "0.1-0.3 in the CSL, up to about 3 in the IQH)")
parser.add_argument("--follow-max", type=int, default=3, help="--follow: redos of one step at most")
parser.add_argument("--flux-dav-max-iter", type=int, default=4000,
                    help="Davidson iterations per local update in the flux steps at most (4000 = block2's default)")
parser.add_argument("--flux-dav-tol", type=float, default=1e-8, help="Davidson threshold in the flux steps")
parser.add_argument("--su2", action="store_true",
                    help="SU(2)-adapted DMRG for the gs stage and the charge flux (bond dims count multiplets)")
parser.add_argument("--seed-sweeps", type=int, default=10,
                    help="--su2/--ky: U=0 half-sweeps from a random MPS at the first bond dim, the seed")
parser.add_argument("--seed-u-mix", type=float, default=2.0,
                    help="--ky: the random MPS first relaxes at this U (it moves particles between momentum channels, "
                         "which U = 0 DMRG cannot), then the U=0 seed sweeps")
parser.add_argument("--seed-tol", type=float, default=3e-3,
                    help="--su2/--ky: warn if the U=0 DMRG seed is more than this x |E_free| above the free fermions "
                         "(it stops above 0.05; --ky also stops if the momentum-channel occupations are wrong)")
parser.add_argument("--ky", action="store_true",
                    help="hybrid real/momentum space: each ring Fourier transformed, total K_y (mod Ly) conserved "
                         "(block2 SAny|CPX, N_up x N_dn x Z_Ly); files end in _ky")
parser.add_argument("--ky-target", type=int, default=None,
                    help="--ky: the K_y sector (0..Ly-1, units of 2pi/Ly). Default: the U=0 ground state's")
parser.add_argument("--drop-tol", type=float, default=1e-3,
                    help="flux stage: flag an energy drop when E_k - 2 E_k-1 + E_k-2 < -max(drop_tol, 5 x the median "
                         "|second difference| so far)")
parser.add_argument("--relax-tol", type=float, default=1e-4,
                    help="flux stage: flag a step whose energy still falls by more than this in its last half-sweep")
parser.add_argument("--overlap-tol", type=float, default=0.5,
                    help="flux stage: flag |<previous step|this step>| below this fraction of the U=0 overlap")
parser.add_argument("--jump-tol", type=float, default=0.3,
                    help="flux stage: flag a change of Q_L or S^z_L in one step larger than this (a spinon is 1/2)")
parser.add_argument("--spinon-tol", type=float, default=0.3,
                    help="flag an edge region (the outer 8 rings) with |S^z| above this: an edge spinon, which the "
                         "paper finds metastable (gs stage and charge flux; the spin flux puts S^z at the edges)")
args = parser.parse_args()

Lx, Ly, t = args.Lx, args.Ly, 1.0
assert Ly >= 3, "Ly >= 3: smaller rings double the bonds"
assert Lx >= 2 and Lx % 2 == 0, "Lx even: the measured half cylinder is rings 0 .. Lx/2-1"
if args.stage != "free":
    assert args.U is not None, "--U is required for the gs and flux stages"
if args.stage == "flux":
    assert args.kind is not None, "--kind is required for the flux stage"
    assert not (args.su2 and args.kind == "spin"), "the spin flux breaks SU(2): run --kind spin without --su2"
assert not (args.su2 and args.ky), "--su2 and --ky are separate modes"
assert args.stage != "kscan" or args.ky, "--stage kscan needs --ky"
U = args.U
N = Lx * Ly
m = N // 2  # electrons per spin, S_z = 0
if args.su2:  # multiplets: about 3-4 SZ states each for a singlet
    M = args.bond_dims or {3: [100, 200, 400], 5: [250, 500, 1000]}.get(Ly, [250, 500, 1000])
else:
    M = args.bond_dims or {3: [250, 500, 1000], 5: [600, 1200, 2400]}.get(Ly, [500, 1000, 2000])
seed_chi = args.seed_chi or (32 if Ly == 3 else 48)
label = f"YC{Ly}x{Lx}"
ring = np.repeat(np.arange(Lx), Ly)  # ring x of every site
left_half = ring < Lx // 2
# The flux path: from 0 (the gs) first to flux_start (backwards for a negative start), then the 2pi cycle from there.
# phis[cycle0] is the start of the cycle. With flux_start = 0 this is 0, 2pi/flux_steps, ..., 2pi.
n_pre = int(round(abs(args.flux_start) * args.flux_steps))
assert abs(n_pre - abs(args.flux_start) * args.flux_steps) < 1e-9, "--flux-start must be a multiple of 1/flux_steps"
cycle0 = n_pre
phis = 2 * np.pi * np.concatenate([np.sign(args.flux_start) * np.arange(n_pre + 1) / args.flux_steps,
                                   args.flux_start + np.arange(1, args.flux_steps + 1) / args.flux_steps])
path_tag = (f"_s{args.flux_start:g}" if args.flux_start else "") + \
    (f"_n{args.flux_steps}x{args.flux_sweeps}" if (args.flux_steps, args.flux_sweeps) != (16, 4) else "") + \
    ("_follow" if args.follow else "")


def site(x, y):
    return x * Ly + y % Ly


# ------------------------------------------------------------------ lattice
# (source, target, gauge phase, dy) of every bond; h[target, source] is the amplitude of c+_target c_source
BONDS = []
for x in range(Lx):
    for y in range(Ly):
        BONDS.append((site(x, y), site(x, y + 1), np.pi * x, 1.0))
        if x + 1 < Lx:
            BONDS.append((site(x, y), site(x + 1, y), 0.0, 0.5))
            BONDS.append((site(x, y), site(x + 1, y - 1), -np.pi * (x + 0.5), -0.5))


def hopping(phi):
    """N x N hopping matrix with flux phi through the cylinder: H0 = sum_ij h[i, j] c+_i c_j."""
    h = np.zeros((N, N), complex)
    for i, j, a, dy in BONDS:
        amp = -t * np.exp(1j * (a + phi * dy / Ly))
        h[j, i] += amp
        h[i, j] += np.conj(amp)
    return h


# ------------------------------------------------------------------ hybrid real/momentum space (--ky)
# The gauge and the inserted flux do not depend on y, so the total y-momentum is conserved. Each ring is Fourier
# transformed, c_{x,y} = sum_n e^{2 pi i n y / Ly} c_{x,n} / sqrt(Ly). Mode (x, n) becomes MPS site x Ly + n, and K_y
# = sum of n (mod Ly) is a quantum number. The hopping stays diagonal in n. U n_up n_dn becomes
# (U / Ly) sum c+_{n1 up} c_{n2 up} c+_{n3 dn} c_{n4 dn} with n1 - n2 + n3 - n4 = 0 mod Ly, within each ring.
mode_n = np.tile(np.arange(Ly), Lx)  # momentum index n of MPS site x Ly + n (--ky)
FOURIER = np.zeros((N, N), complex)  # FOURIER[x Ly + y, x Ly + n] = e^{2 pi i n y / Ly} / sqrt(Ly)
for x in range(Lx):
    yy, nn = np.meshgrid(np.arange(Ly), np.arange(Ly), indexing="ij")
    FOURIER[x * Ly:(x + 1) * Ly, x * Ly:(x + 1) * Ly] = np.exp(2j * np.pi * nn * yy / Ly) / np.sqrt(Ly)


def hopping_k(phi):
    """hopping(phi) in the momentum modes: F^H h F, checked to be diagonal in n (exact zeros elsewhere)."""
    hk = FOURIER.conj().T @ hopping(phi) @ FOURIER
    off = mode_n[:, None] != mode_n[None, :]
    assert np.abs(hk[off]).max() < 1e-10, "the hopping mixes momenta: the gauge is not y-invariant"
    hk[off] = 0.0
    hk[np.abs(hk) < 1e-13] = 0.0
    return hk


def u_terms_k():
    """(indices, values) of the U term in the momentum modes, 4 site indices per 'cdCD' term."""
    idx = []
    for x in range(Lx):
        for n1 in range(Ly):
            for n2 in range(Ly):
                for n3 in range(Ly):
                    n4 = (n1 - n2 + n3) % Ly
                    idx += [x * Ly + n1, x * Ly + n2, x * Ly + n3, x * Ly + n4]
    return np.array(idx), np.full(len(idx) // 4, 1.0 / Ly)


def free_momentum():
    """K_y (mod Ly) of the U=0 ground state at zero flux (both spins), from the momentum blocks of the hopping, and
    the gap between the last filled and the first empty level (a degenerate Fermi level makes K_y ambiguous)."""
    hk = hopping_k(0.0)
    levels = []
    for n in range(Ly):
        sel = np.flatnonzero(mode_n == n)
        levels += [(e, n) for e in np.linalg.eigvalsh(hk[np.ix_(sel, sel)])]
    levels.sort()
    K = 2 * sum(n for _, n in levels[:m]) % Ly
    free_momentum.channels = np.bincount([n for _, n in levels[:m]], minlength=Ly)  # particles per spin and channel
    return K, levels[m][0] - levels[m - 1][0]


def check_lattice():
    """No bond twice, Hermitian, pi/2 on every triangle, and the ring fluxes (0 / pi alternating for odd Ly)."""
    assert len({frozenset((i, j)) for i, j, _, _ in BONDS}) == len(BONDS), "a bond appears twice"
    h = hopping(0.0)
    assert np.allclose(h, h.conj().T)
    pos = lambda x, y: (x * np.sqrt(3) / 2, y + x / 2)
    fluxes = []
    for x in range(Lx - 1):
        for y in range(Ly):
            for tri in (((x, y), (x + 1, y), (x, y + 1)), ((x, y), (x + 1, y - 1), (x + 1, y))):
                (x0, y0), (x1, y1), (x2, y2) = (pos(*v) for v in tri)
                if (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) < 0:
                    tri = tri[::-1]  # counterclockwise
                a, b, c = (site(*v) for v in tri)
                fluxes.append(np.angle((-h[b, a]) * (-h[c, b]) * (-h[a, c])))
    fluxes = np.array(fluxes)
    assert np.allclose(fluxes, fluxes[0]) and np.isclose(abs(fluxes[0]), np.pi / 2), \
        f"triangle fluxes {np.unique(np.round(fluxes, 6))}, not a uniform pi/2"
    rings = [np.angle(np.prod([-h[site(x, y + 1), site(x, y)] for y in range(Ly)])) for x in range(Lx)]
    print(f"{label}: {N} sites, {len(BONDS)} bonds, all {len(fluxes)} triangles carry {fluxes[0] / np.pi:+.6f} pi "
          f"(counterclockwise); ring fluxes / pi: {np.round(np.array(rings[:6]) / np.pi, 6).tolist()} ...",
          flush=True)


def spin_phases(kind):
    return (1.0, 1.0) if kind == "charge" else (1.0, -1.0)  # what (up, down) see, times phi


def half_cylinder(n_up, n_dn):
    """Q_L and S^z_L of the left half."""
    return float(np.sum((n_up + n_dn)[left_half])), float(0.5 * np.sum((n_up - n_dn)[left_half]))


EDGE = max(1, min(8, Lx // 4))  # rings counted as an edge region (the paper: edge effects within ~8 rings)


def edges(n_up, n_dn):
    """(charge excess, S^z) of the left and of the right edge region (EDGE rings each)."""
    q = (n_up + n_dn).reshape(Lx, Ly).sum(axis=1) - Ly  # one electron per site is neutral
    s = 0.5 * (n_up - n_dn).reshape(Lx, Ly).sum(axis=1)
    return float(q[:EDGE].sum()), float(s[:EDGE].sum()), float(q[-EDGE:].sum()), float(s[-EDGE:].sum())


def edge_text(n_up, n_dn):
    qa, sa, qb, sb = edges(n_up, n_dn)
    return (f"edges ({EDGE} rings): left charge {qa:+.3f} S^z {sa:+.3f}, right charge {qb:+.3f} S^z {sb:+.3f}")


def write_npz(path, **data):
    with open(f"{path}.new", "wb") as f:  # write, then rename: a killed job never leaves half a file
        np.savez(f, **data)
    os.replace(f"{path}.new", path)


def free_pumping(kind):
    """Exact U = 0 pumping at every flux, for the instantaneous and the adiabatic ground state.

    Returns Q_L and S^z_L of both, the adiabatic energies, the tracking margin, and the many-body overlap
    |<Phi_{k-1}|Phi_k>| = prod_spin |det(C_{k-1}^H C_k)| of consecutive adiabatic states. That overlap is the scale
    against which the DMRG overlaps of the flux stage are judged.
    """
    takes = {"split": ("left", "right"), "left": ("left", "left"), "right": ("right", "right"),
             "lowest": ("lowest", "lowest")}[args.zero_modes]
    signs = spin_phases(kind)
    inst, adiab, energy, weight, overlap = [], [], [], [], []
    previous = None
    for phi in phis:
        hs = [hopping(sign * phi) for sign in signs]
        C_inst = [fill_orbitals(h, m, ring, take)[0] for h, take in zip(hs, takes)]
        if previous is None:
            C_adiab = C_inst
            worst, ov = 1.0, 1.0
        else:
            C_adiab, worst = [], 1.0
            for h, C_prev in zip(hs, previous):
                _, vecs = np.linalg.eigh(h)
                w = np.sum(np.abs(vecs.conj().T @ C_prev) ** 2, axis=1)  # weight of each level in the previous state
                order = np.argsort(-w)
                C_adiab.append(vecs[:, order[:m]])
                worst = min(worst, w[order[m - 1]] - w[order[m]])  # margin between the last kept and first dropped
            ov = float(np.prod([abs(np.linalg.det(Cp.conj().T @ C)) for Cp, C in zip(previous, C_adiab)]))
        previous = C_adiab
        inst.append(half_cylinder(*(densities(C) for C in C_inst)))
        adiab.append(half_cylinder(*(densities(C) for C in C_adiab)))
        energy.append(sum(float(np.real(np.trace(C.conj().T @ h @ C))) for C, h in zip(C_adiab, hs)))
        weight.append(worst)
        overlap.append(ov)
    return np.array(inst), np.array(adiab), np.array(energy), np.array(weight), np.array(overlap)


check_lattice()

if args.stage == "free":
    out = {}
    # exact U=0 entanglement entropy at the centre cuts (zero flux): S = sum over spins of
    # -sum nu ln nu + (1 - nu) ln(1 - nu), nu the eigenvalues of the left block's correlation matrix
    takes = {"split": ("left", "right"), "left": ("left", "left"), "right": ("right", "right"),
             "lowest": ("lowest", "lowest")}[args.zero_modes]
    C0s = [fill_orbitals(hopping(0.0), m, ring, take)[0] for take in takes]
    for parity, ell in (("even", Lx // 2), ("odd", Lx // 2 + 1)):
        s_tot = 0.0
        for C in C0s:
            CA = C[:ell * Ly]
            nu = np.clip(np.linalg.eigvalsh(CA @ CA.conj().T), 1e-15, 1 - 1e-15)
            s_tot += float(-np.sum(nu * np.log(nu) + (1 - nu) * np.log(1 - nu)))
        out[f"S_{parity}"] = s_tot
        print(f"U=0 entanglement entropy after {ell} rings ({parity} cut): S = {s_tot:.8f}", flush=True)
    for kind in ("charge", "spin"):
        inst, adiab, energy, margin, overlap = free_pumping(kind)
        out.update({f"{kind}_instantaneous": inst, f"{kind}_adiabatic": adiab, f"{kind}_energy": energy,
                    f"{kind}_margin": margin, f"{kind}_overlap": overlap})
        print(f"U=0 {kind} flux, left half (rings 0..{Lx // 2 - 1}): phi/2pi, adiabatic Q_L - Q_L(0), "
              f"S^z_L - S^z_L(0), instantaneous Q_L - Q_L(0), S^z_L - S^z_L(0), E, adiabatic margin, "
              f"|<previous|this>|", flush=True)
        for k, phi in enumerate(phis):
            print(f"  {phi / (2 * np.pi):.4f}  {adiab[k, 0] - adiab[0, 0]:+.6f}  {adiab[k, 1] - adiab[0, 1]:+.6f}  "
                  f"{inst[k, 0] - inst[0, 0]:+.6f}  {inst[k, 1] - inst[0, 1]:+.6f}  {energy[k]:.8f}  {margin[k]:.3f}  "
                  f"{overlap[k]:.4f}", flush=True)
        print(f"  pumped over the 2 pi cycle (adiabatic): Delta Q_L = {adiab[-1, 0] - adiab[cycle0, 0]:+.4f}, "
              f"Delta S^z_L = {adiab[-1, 1] - adiab[cycle0, 1]:+.4f}", flush=True)
    write_npz(f"free_{label}.npz", phis=phis, Lx=Lx, Ly=Ly, zero_modes=args.zero_modes, **out)
    raise SystemExit(0)

# ------------------------------------------------------------------ block2
from pyblock2.driver.core import DMRGDriver, SymmetryTypes  # noqa: E402

from trot.gmps.block2_tools import prune_sectors, right_canonicalize  # noqa: E402
from trot.gmps.hofstadter.gaussian_seed import to_block2_mps_cpx  # noqa: E402

name = f"{label}_U{U:g}{args.tag}"
su2 = "_su2" if args.su2 else "_ky" if args.ky else ""  # in every file name of an SU(2) or K_y run
symm = "SU2" if args.su2 else "SAny" if args.ky else "SZ"
scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
run_tag = f"{args.stage}_{name}" + (f"_{args.kind}" if args.stage == "flux" else "") + su2
scratch /= f"block2_{run_tag}_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
scratch.mkdir(parents=True, exist_ok=True)
n_threads = int(os.environ.get("OMP_NUM_THREADS", 4))
driver = DMRGDriver(scratch=str(scratch), symm_type=getattr(SymmetryTypes, symm) | SymmetryTypes.CPX,
                    n_threads=n_threads, stack_mem=int(os.environ.get("STACK_GB", 16)) << 30)
if args.ky:
    # (N_up, N_dn, K_y mod Ly); site x Ly + n is the momentum mode n of ring x. Local states |0>, |up>, |dn>,
    # |up dn> = c+_up c+_dn |0>, with the site operators of block2's custom-Hamiltonian Hubbard example.
    K_free, gap_free = free_momentum()
    K_target = K_free if args.ky_target is None else args.ky_target % Ly
    driver.set_symmetry_groups("U1Fermi", "U1Fermi", f"Z{Ly}")
    Q = driver.bw.SX
    driver.initialize_system(n_sites=N, vacuum=Q(0, 0, 0), target=Q(m, m, K_target), hamil_init=False)
    # The operators of mode n are named c_n, d_n, C_n, D_n. block2 takes an operator name's quantum number from the
    # first site that has it and ignores per-site momenta, so the momentum must be in the name.
    assert Ly <= 10, "one-digit operator suffixes"
    c_up = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]], float)  # |0>->|up>, |dn>->|up dn>
    c_dn = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, -1, 0, 0]], float)  # |0>->|dn>, |up>->-|up dn>
    site_ops = [{"": np.identity(4), f"c_{n}": c_up, f"d_{n}": c_up.T, f"C_{n}": c_dn, f"D_{n}": c_dn.T}
                for n in mode_n]
    site_basis = [[(Q(0, 0, 0), 1), (Q(1, 0, int(n)), 1), (Q(0, 1, int(n)), 1), (Q(1, 1, int(2 * n) % Ly), 1)]
                  for n in mode_n]
    FERMI_OPS = "".join(f"{op}_{n}" for n in range(Ly) for op in "cdCD")
    MODE_SITES = [np.flatnonzero(mode_n == n).tolist() for n in range(Ly)]
    driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)
    print(f"K_y conserved: the U=0 ground state has K_y = {K_free} (x 2pi/{Ly}; gap at the Fermi level "
          f"{gap_free:.3e}); target K_y = {K_target}", flush=True)
else:
    driver.initialize_system(n_sites=N, n_elec=N, spin=0)  # one electron per site, S_z = 0 (a singlet in SU(2))
print(f"{name}: block2 {symm}|CPX on {n_threads} threads, bond dims {M}, scratch {scratch}", flush=True)


def hamiltonian(phi_up, phi_dn, U, iprint=0):
    """MPO of sum_ij (h_up[i,j] c+_i,up c_j,up + h_dn[i,j] c+_i,dn c_j,dn) + U sum_i n_i,up n_i,dn."""
    b = driver.expr_builder()
    if args.su2:  # as hofstadter_excitations.py: (C+D)0 on (i, j) is sum_s c+_is c_js / sqrt2
        assert phi_up == phi_dn, "SU(2) needs the same flux for both spins"
        h = hopping(phi_up)
        i, j = np.nonzero(h)
        b.add_term("(C+D)0", np.column_stack([i, j]).ravel(), np.sqrt(2) * h[i, j])
        if U:
            b.add_term("((C+(C+D)0)1+D)0", np.repeat(np.arange(N), 4), U)  # U n_up n_dn
        return driver.get_mpo(b.finalize(), iprint=iprint)
    if args.ky:  # momentum modes: the hopping is diagonal in n, U couples the modes of one ring
        for (cre, ann), phi in ((("c", "d"), phi_up), (("C", "D"), phi_dn)):
            hk = hopping_k(phi)
            i, j = np.nonzero(hk)
            for n in range(Ly):
                sel = mode_n[i] == n
                if sel.any():
                    b.add_term(f"{cre}_{n}{ann}_{n}", np.column_stack([i[sel], j[sel]]).ravel(), hk[i[sel], j[sel]])
        if U:
            idx, val = u_terms_k()
            quads = idx.reshape(-1, 4)
            names = mode_n[quads]  # (n1, n2, n3, n4) of every term
            for key in sorted(set(map(tuple, names))):
                sel = (names == key).all(axis=1)
                n1, n2, n3, n4 = key
                b.add_term(f"c_{n1}d_{n2}C_{n3}D_{n4}", quads[sel].ravel(), U * val[sel])
        return driver.get_mpo(b.finalize(adjust_order=True, fermionic_ops=FERMI_OPS), iprint=iprint)
    for expr, phi in (("cd", phi_up), ("CD", phi_dn)):
        h = hopping(phi)
        i, j = np.nonzero(h)
        b.add_term(expr, np.column_stack([i, j]).ravel(), h[i, j])
    if U:
        b.add_term("cdCD", np.repeat(np.arange(N), 4), U)
    return driver.get_mpo(b.finalize(), iprint=iprint)


def sweep(ket, mpo, bond_dims, noises, thrds, tol, what, dav_max_iter=4000, proj=()):
    """driver.dmrg with a timing line: energy, half-sweeps done, seconds per half-sweep, discarded weight.
    proj: MPSs projected out with the penalty follow_weight each (the returned energy then includes the penalty)."""
    start = time.perf_counter()
    extra = dict(proj_mpss=list(proj), proj_weights=[args.follow_weight] * len(proj)) if len(proj) else {}
    energy = float(driver.dmrg(mpo, ket, n_sweeps=len(bond_dims), bond_dims=bond_dims, noises=noises, thrds=thrds,
                               tol=tol, iprint=1, dav_max_iter=dav_max_iter, **extra))
    _, dws, energies = driver.get_dmrg_results()
    sweep.energies = [float(np.real(np.ravel(x)[0])) for x in energies]  # every half-sweep's energy, for the flags
    done, seconds = len(energies), time.perf_counter() - start
    print(f"{what}: E = {energy:.10f} after {done} half-sweeps, {seconds / done:.0f} s per half-sweep "
          f"(bond {bond_dims[done - 1]}), discarded weight {float(dws[-1]):.1e}", flush=True)
    return energy, float(dws[-1]), seconds / done, done


def measure(ket):
    """Site densities n_up, n_dn (npdm of c+_i c_i, one repeated index; block2 copies the ket for it). In SU(2) the
    npdm is spin-traced and the state a singlet, so n_up = n_dn = n / 2."""
    if args.su2:
        n = np.real(np.asarray(driver.get_npdm(ket, pdm_type=1, mask=[0, 0]))).reshape(-1)
        n_up = n_dn = n / 2
    elif args.ky:  # mode occupations, summed per ring; a translation-invariant ring has one density on all its sites
        exprs = [f"c_{n}d_{n}" for n in range(Ly)] + [f"C_{n}D_{n}" for n in range(Ly)]
        masks = [[MODE_SITES[n], MODE_SITES[n]] for n in range(Ly)] * 2
        dens = driver.get_npdm(ket, npdm_expr=exprs, mask=[0, 0], index_masks=masks, fermionic_ops=FERMI_OPS)
        occ = np.zeros((2, N))
        for k, d in enumerate(dens):
            sites, d = MODE_SITES[k % Ly], np.real(np.asarray(d)).reshape(-1)
            occ[k // Ly, sites] = d[sites] if d.size == N else d  # full-length or restricted to the mode's sites
        measure.channels = np.array([[o[s].sum() for s in MODE_SITES] for o in occ])  # (spin, n): particles per channel
        n_up, n_dn = (np.repeat(o.reshape(Lx, Ly).sum(axis=1) / Ly, Ly) for o in occ)
    else:
        dens = driver.get_npdm(ket, npdm_expr=["cd", "CD"], mask=[0, 0])
        n_up, n_dn = (np.real(np.asarray(d)).reshape(-1) for d in dens)
    assert n_up.shape == (N,) and n_dn.shape == (N,), f"npdm shapes {n_up.shape}, {n_dn.shape}, expected ({N},)"
    for n_s in (n_up, n_dn):
        assert abs(n_s.sum() - m) < 1e-6, f"sum of one spin's densities {n_s.sum()} != {m}"
    return n_up, n_dn


# The scratch is deleted when the job ends, so the MPS is also copied out (to the working directory) after each step.
def mps_files(tag):
    return [f for f in scratch.iterdir()
            if f.name.startswith((f"F.MPS.{tag}.", f"F.MPS.INFO.{tag}.")) or f.name == f"{tag}-mps_info.bin"]


def save_mps(ket, mps_dir):
    driver.copy_mps(ket, tag="SAVED")
    new = mps_dir.with_name(mps_dir.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir()
    for f in mps_files("SAVED"):
        shutil.copy(f, new / f.name)
    shutil.rmtree(mps_dir, ignore_errors=True)
    new.rename(mps_dir)


def load_mps(mps_dir, tag="KET"):
    for f in mps_dir.iterdir():
        shutil.copy(f, scratch / f.name)
    return driver.copy_mps(driver.load_mps("SAVED"), tag=tag)


gs_npz, gs_dir = Path(f"gs_{name}{su2}.npz"), Path(f"gs_{name}{su2}_mps")

# ------------------------------------------------------------------ entanglement spectrum (arXiv:2510.19907 Fig. 4)
if args.stage == "es":
    # The Schmidt values lambda across a cut between rings, from an SVD of the orthogonality centre placed on the last
    # site of the left block, one block per quantum number of the left block. eps = -ln lambda^2. Each level is
    # labelled by the left block's particle number N_L and 2 S^z_L. In --ky mode it also gets its momentum K_L
    # (mod Ly), so the paper's translation operator built from SWAP gates is not needed. Real-space SZ runs have no
    # momentum labels.
    from pyblock2.algebra.io import MPSTools

    assert not args.su2, "es needs SZ or --ky states (SU(2) reduced Schmidt values need multiplet factors)"
    gs = np.load(gs_npz)
    assert "converged" in list(gs["done"]), f"{gs_npz} is not converged: run --stage gs first"
    one, _ = driver.adjust_mps(driver.copy_mps(load_mps(gs_dir), tag="ES"), dot=1)  # one-site form
    pmps = MPSTools.from_block2(one)

    def labels(q):  # (N_L, 2 S^z_L, K_L) of the left block
        if args.ky:
            n_up, n_dn, K = (int(q.values[i]) for i in range(3))
            return n_up + n_dn, n_up - n_dn, K
        return int(q.n), int(q.twos), -1

    cuts = args.cuts or [Lx // 4, Lx // 4 + 1]
    out = dict(U=U, Lx=Lx, Ly=Ly, symm=symm, cuts=np.array(cuts), energy=float(gs["energy"][-1]))
    for ell in cuts:
        assert 0 < ell < Lx, f"cut after {ell} rings is not inside the cylinder"
        centre = ell * Ly - 1  # last site of the left block
        pmps.canonicalize(centre)
        groups = {}
        for block in pmps.tensors[centre].blocks:
            groups.setdefault(block.q_labels[-1], []).append(block.reduced.reshape(-1, block.reduced.shape[-1]))
        eps, n_l, twos_l, k_l = [], [], [], []
        for q, mats in groups.items():
            s = np.linalg.svd(np.concatenate(mats, axis=0), compute_uv=False)
            s = s[s > 1e-12]
            n, tw, K = labels(q)
            eps += list(-np.log(s ** 2))
            n_l += [n] * len(s)
            twos_l += [tw] * len(s)
            k_l += [K] * len(s)
        eps, n_l, twos_l, k_l = (np.array(a) for a in (eps, n_l, twos_l, k_l))
        p = np.exp(-eps)
        weight = p.sum()
        eps, p = eps + np.log(weight), p / weight  # normalized Schmidt probabilities
        order = np.argsort(eps)
        eps, n_l, twos_l, k_l, p = (a[order] for a in (eps, n_l, twos_l, k_l, p))
        entropy = float(-(p * np.log(p)).sum())
        dn = n_l - ell * Ly  # charge relative to one electron per site
        out.update({f"eps_{ell}": eps, f"N_{ell}": n_l, f"dN_{ell}": dn, f"twoS_{ell}": twos_l, f"K_{ell}": k_l})
        spin = "2Sz"
        print(f"cut after {ell} rings ({'even' if ell % 2 == 0 else 'odd'}; {ell * Ly} sites left): "
              f"S_vN = {entropy:.6f}, {len(eps)} Schmidt values (weight before normalization {weight:.8f}); "
              f"lowest {args.es_levels}: eps, dN, {spin}" + (", K_y (x 2pi/Ly)" if args.ky else ""), flush=True)
        for i in range(min(args.es_levels, len(eps))):
            print(f"  {eps[i]:9.4f}  {dn[i]:+d}  {twos_l[i]:+d}" + (f"  {k_l[i]}" if args.ky else ""), flush=True)
        out[f"entropy_{ell}"] = entropy
    write_npz(f"es_{name}{su2}.npz", **out)
    shutil.rmtree(scratch, ignore_errors=True)
    raise SystemExit(0)

# ------------------------------------------------------------------ K_y scan (validation)
if args.stage == "kscan":
    # The lowest energy in every K_y sector at U and zero flux, each from a random MPS (bond ramp, then noise-free
    # sweeps). The minimum over K_y must equal the real-space (SZ) ground-state energy; the gs stage's default
    # sector is the U=0 ground state's K_y.
    mpo = hamiltonian(0.0, 0.0, U, iprint=1)
    n = args.bond_sweeps
    bonds = [b for b in M for _ in range(n)] + [M[-1]] * args.gs_max_sweeps
    noises = [1e-4] * n + [1e-5] * (n * (len(M) - 1)) + [0.0] * args.gs_max_sweeps
    energies = []
    for K in range(Ly):
        ket = driver.get_random_mps(tag=f"K{K}", bond_dim=M[0], nroots=1, target=Q(m, m, K))
        e, dw, sec, sw = sweep(ket, mpo, bonds, noises, [1e-10] * len(bonds), args.gs_tol, f"K_y = {K}")
        energies.append(e)
    best = int(np.argmin(energies))
    print("K_y scan at U = {:g}: ".format(U) + ", ".join(f"K_y={K}: {e:.10f}" for K, e in enumerate(energies))
          + f"; lowest K_y = {best}, U=0 ground state's K_y = {K_free}", flush=True)
    write_npz(f"kscan_{name}.npz", K=np.arange(Ly), energies=np.array(energies), K_free=K_free, U=U, Lx=Lx, Ly=Ly,
              bond_dims=np.array(M))
    shutil.rmtree(scratch, ignore_errors=True)
    raise SystemExit(0)

# ------------------------------------------------------------------ zero-flux ground state
if args.stage == "gs":
    record = dict(np.load(gs_npz, allow_pickle=False)) if gs_npz.exists() else {}
    done = list(record.get("done", []))
    history = {k: list(record.get(k, [])) for k in ("step", "energy", "discarded", "sec_per_half_sweep", "sweeps",
                                                     "S_even", "S_odd")}
    for k in ("S_even", "S_odd"):  # checkpoints written before the entropies were recorded
        history[k] += [np.nan] * (len(history["step"]) - len(history[k]))

    def centre_entropies():
        """von Neumann entropy at the centre cuts, after Lx/2 rings (even cut) and Lx/2+1 rings (odd cut), from the
        Schmidt spectra block2 stored in the last sweep, and the whole profile (one value per bond). Not in SU(2):
        its spectra are per multiplet."""
        if args.su2:
            return np.full(N - 1, np.nan), (np.nan, np.nan)
        try:
            profile = np.asarray(driver.get_bipartite_entanglement(), float)
        except Exception as err:  # no spectra stored: never stop the gs for a diagnostic
            print(f"no entanglement profile ({err})", flush=True)
            return np.full(N - 1, np.nan), (np.nan, np.nan)
        # bond b is the cut after site b; the odd cut does not exist on Lx = 2 (it would be after the last ring)
        cuts = tuple(float(profile[r * Ly - 1]) if r * Ly - 1 < len(profile) else np.nan
                     for r in (Lx // 2, Lx // 2 + 1))
        print(f"entanglement entropy at the centre cuts: S(after {Lx // 2} rings, even) = {cuts[0]:.6f}, "
              f"S(after {Lx // 2 + 1} rings, odd) = {cuts[1]:.6f}", flush=True)
        return profile, cuts

    def checkpoint(ket, step, energy, dw, sec, sweeps, s_cuts=(np.nan, np.nan), **extra):
        done.append(step)
        for k, v in zip(history, (step, energy, dw, sec, sweeps, s_cuts[0], s_cuts[1])):
            history[k].append(v)
        save_mps(ket, gs_dir)
        record.update(extra)
        write_npz(gs_npz, done=np.array(done), **{k: np.array(v) for k, v in history.items()},
                  **{k: v for k, v in record.items() if k not in history and k != "done"})
        print(f"checkpoint after {step}", flush=True)

    if "converged" in done:
        print(f"{gs_npz} is complete (E = {history['energy'][-1]:.10f}); nothing to do", flush=True)
        raise SystemExit(0)

    if "seed" not in done and (args.su2 or args.ky):
        # SU(2) or K_y: the exact U = 0 state by U = 0 DMRG from a random MPS (in the target sector), checked against
        # the free fermions. The Fishman-White seed carries no SU(2) or K_y labels.
        h0 = hopping(0.0)
        C0, rep = fill_orbitals(h0, m, ring, "lowest")
        e_free = 2 * rep["energy"]
        mpo0 = hamiltonian(0.0, 0.0, 0.0, iprint=1)
        ket = driver.get_random_mps(tag="KET", bond_dim=M[0], nroots=1)
        n = args.seed_sweeps
        if args.ky:
            # At U = 0 the hopping is diagonal in the ring momentum n, so the particle number of every momentum channel
            # is conserved: U = 0 DMRG from a random MPS keeps the channel occupations it starts with (YC5x40, 7447323:
            # 4.96 above the free fermions, densities off by 0.2). The U term moves particles between channels, so the
            # random MPS first relaxes at U = seed_u_mix, then the U = 0 sweeps below converge in the sector it found.
            noises_mix = [1e-3] * (n // 2) + [1e-4] * (n - n // 2)
            sweep(ket, hamiltonian(0.0, 0.0, args.seed_u_mix), [M[0]] * n, noises_mix, [1e-8] * n, 0.0,
                  f"seed, channel mixing at U = {args.seed_u_mix:g} (random start), bond {M[0]}")
        noises = [1e-4] * (n // 3) + [1e-5] * (n // 3) + [0.0] * (n - 2 * (n // 3))
        e_seed, dw, sec, sw = sweep(ket, mpo0, [M[0]] * n, noises, [1e-8] * n, 0.0,
                                    f"U = 0 seed ({symm}, random start), bond {M[0]}")
        print(f"U=0 seed: block2 E = {e_seed:.10f}, free fermions {e_free:.10f}, difference {e_seed - e_free:.2e} "
              f"(gap at the Fermi level {rep['gap']:.3e}, degenerate levels {rep['degenerate']})", flush=True)
        scale = max(1.0, abs(e_free))
        assert e_seed > e_free - 1e-8 * scale, "the seed is below the free-fermion ground state: a convention is wrong"
        n_up, n_dn = measure(ket)
        print(f"seed densities against the free fermions': max |dn| = {np.abs(n_up - densities(C0)).max():.1e}",
              flush=True)
        if args.ky:
            print(f"seed particles per momentum channel n = 0..{Ly - 1}: up {np.round(measure.channels[0], 3).tolist()}"
                  f", down {np.round(measure.channels[1], 3).tolist()}; free fermions (K_y = {K_free}) "
                  f"{free_momentum.channels.tolist()} per spin", flush=True)
        if not args.ky or K_target == K_free:  # another K_y sector has no free-fermion energy to compare with
            if args.ky:  # the channel trap (YC5x40 7447323: 4.96 above) shows directly in the channel occupations
                wrong = np.abs(measure.channels - free_momentum.channels[None, :]).max()
                assert wrong < 0.1, f"the U=0 seed is in the wrong momentum-channel occupations (off by up to " \
                                    f"{wrong:.2f}): raise --seed-u-mix or --seed-sweeps"
            # good seeds: YC3 2e-5 (SU2, K_y), YC5 1.4e-3 (SU2 at 250); 4x3 smoke at bond 32: 7e-4 (SU2), 7.4e-3
            # (K_y, right channels, truncation-limited). Too high only warns: the U and bond ramps continue from it.
            rel = (e_seed - e_free) / scale
            if rel > args.seed_tol:
                print(f"WARNING: the U=0 seed is {rel:.1e} x |E| above the free fermions (> seed_tol "
                      f"{args.seed_tol:g}): truncated or not converged; the ramps continue from it", flush=True)
            assert rel < 0.05, "the U=0 DMRG is far above the free fermions: not converged"
        checkpoint(ket, "seed", e_seed, dw, sec, sw, e_free=e_free, seed_chi=0, zero_modes="U=0 DMRG",
                   ky_target=K_target if args.ky else -1,
                   U=U, Lx=Lx, Ly=Ly, bond_dims=np.array(M), symm=symm)
    elif "seed" not in done:
        takes = {"split": ("left", "right"), "left": ("left", "left"), "right": ("right", "right"),
                 "lowest": ("lowest", "lowest")}[args.zero_modes]
        h0 = hopping(0.0)
        start = time.perf_counter()
        (C_up, rep_up), (C_dn, rep_dn) = (fill_orbitals(h0, m, ring, take) for take in takes)
        print(f"U=0 orbitals: gap at the Fermi level {rep_up['gap']:.3e}; degenerate levels {rep_up['degenerate']} "
              f"(filled {rep_up['filled']} per spin, mode rings {np.round(rep_up['mode_x'], 2).tolist()}), "
              f"zero modes '{args.zero_modes}'", flush=True)
        up = channel_mps(C_up, chi=seed_chi, eps=args.seed_eps)
        dn = channel_mps(C_dn, chi=seed_chi, eps=args.seed_eps)
        sites = spinful_site_blocks(up, dn)
        prune_sectors(sites)
        right_canonicalize(sites)
        ket = to_block2_mps_cpx(sites, m, m, driver, tag="KET")
        del sites
        e_free = rep_up["energy"] + rep_dn["energy"]
        mpo0 = hamiltonian(0.0, 0.0, 0.0, iprint=1)
        identity = driver.get_identity_mpo()
        e_seed = float(np.real(driver.expectation(ket, mpo0, ket) / driver.expectation(ket, identity, ket)))
        discarded = 1.0 - (1.0 - up.discarded) * (1.0 - dn.discarded)
        print(f"U=0 seed (Fishman-White, chi {seed_chi} per spin, d=4 bond {ket.info.bond_dim}, discarded "
              f"{discarded:.1e}, {time.perf_counter() - start:.0f} s): block2 E = {e_seed:.10f}, "
              f"free fermions {e_free:.10f}, difference {e_seed - e_free:.2e}", flush=True)
        scale = max(1.0, abs(e_free))
        assert e_seed > e_free - 1e-8 * scale, "the seed is below the free-fermion ground state: a convention is wrong"
        if discarded < 1e-10:  # an exact seed (the smoke test): it must be the free-fermion state itself
            assert abs(e_seed - e_free) < 1e-7 * scale, "the exact seed's energy is not the free-fermion energy"
        else:
            assert e_seed - e_free < 0.05 * scale, "the seed is far above the free-fermion state: a convention is wrong"
        n_up, n_dn = measure(ket)
        dn_err = max(np.abs(n_up - densities(C_up)).max(), np.abs(n_dn - densities(C_dn)).max())
        print(f"seed densities against the orbitals': max |dn| = {dn_err:.1e}", flush=True)
        assert dn_err < 1e-8 + 4 * np.sqrt(discarded), "the seed's densities are not the orbitals'"
        checkpoint(ket, "seed", e_seed, discarded, 0.0, 0, e_free=e_free, seed_chi=seed_chi,
                   zero_modes=args.zero_modes, U=U, Lx=Lx, Ly=Ly, bond_dims=np.array(M))
    else:
        ket = load_mps(gs_dir)
        print(f"continuing {gs_npz} after {done[-1]}", flush=True)

    # U raised in steps at the first bond dimension, from the U=0 seed
    for k in range(1, args.u_steps):
        step = f"U{k}"
        if step in done:
            continue
        Uk = U * k / args.u_steps
        n = args.ramp_sweeps
        e, dw, sec, sw = sweep(ket, hamiltonian(0.0, 0.0, Uk), [M[0]] * n, [1e-5] * n, [1e-8] * n, 0.0,
                               f"U ramp {k}/{args.u_steps}: U = {Uk:g}")
        checkpoint(ket, step, e, dw, sec, sw, s_cuts=centre_entropies()[1])

    mpo = hamiltonian(0.0, 0.0, U)
    for i, bond in enumerate(M):  # bond ramp at the final U, with noise
        step = f"M{bond}"
        if step in done:
            continue
        last = i == len(M) - 1
        n = args.last_bond_sweeps if last and args.last_bond_sweeps is not None else args.bond_sweeps
        noise = 1e-6 if last else 1e-5
        e, dw, sec, sw = sweep(ket, mpo, [bond] * n, [noise] * n, [1e-8] * n, 0.0, f"U = {U:g}, bond {bond}")
        checkpoint(ket, step, e, dw, sec, sw, s_cuts=centre_entropies()[1])
        print(f"projected flux stage at bond {bond}: {args.flux_steps * args.flux_sweeps * sec / 3600:.1f} h per kind "
              f"({args.flux_steps} steps x {args.flux_sweeps} half-sweeps x {sec:.0f} s)", flush=True)

    n = args.gs_max_sweeps
    e, dw, sec, sw = sweep(ket, mpo, [M[-1]] * n, [0.0] * n, [1e-10] * n, args.gs_tol,
                           f"U = {U:g}, bond {M[-1]}, noise 0, until |DE| < {args.gs_tol:g}")
    profile, s_cuts = centre_entropies()  # right after the sweep: its stored spectra
    n_up, n_dn = measure(ket)
    q, sz = half_cylinder(n_up, n_dn)
    print(f"zero-flux ground state: E = {e:.10f}, Q_L = {q:.6f}, S^z_L = {sz:+.6f}; {edge_text(n_up, n_dn)}",
          flush=True)
    if max(abs(edges(n_up, n_dn)[1]), abs(edges(n_up, n_dn)[3])) > args.spinon_tol:
        print("WARNING: an edge region carries S^z of about 1/2: an edge spinon, which the paper finds metastable. "
              "Compare the energy with another start (SZ / SU(2) / K_y runs) and keep the lowest.", flush=True)
    checkpoint(ket, "converged", e, dw, sec, sw, s_cuts=s_cuts, n_up=n_up, n_dn=n_dn, S_profile=profile)
    shutil.rmtree(scratch, ignore_errors=True)
    raise SystemExit(0)

# ------------------------------------------------------------------ flux insertion
gs = np.load(gs_npz)
assert "converged" in list(gs["done"]), f"{gs_npz} is not converged: run --stage gs first"
assert float(gs["U"]) == U and int(gs["Lx"]) == Lx and int(gs["Ly"]) == Ly
chi = M[-1]
s_up, s_dn = spin_phases(args.kind)
flux_npz = Path(f"flux_{name}_{args.kind}{su2}{path_tag}.npz")
flux_dir = Path(f"flux_{name}_{args.kind}{su2}{path_tag}_mps")
_, adiabatic, e_free, _, ov_free = free_pumping(args.kind)  # the U = 0 reference curve and overlaps

# Level-crossing checks (arXiv:2510.19907: "a level crossing transition may occur, signified by a sudden drop in the
# energy"). Per step, as a bit mask in `flags`:
#   1 DROP     E_k - 2 E_k-1 + E_k-2 < -max(drop_tol, 5 x median |second difference| of the earlier steps, 5 x that
#              of the U=0 curve): the energy fell below its trend, the jump to a lower branch the paper watches for;
#   2 RELAX    the energy still fell by more than relax_tol in the step's last half-sweep: the step is not converged,
#              or the state is still sliding somewhere;
#   4 JUMP     Q_L or S^z_L changed by more than jump_tol in one step (a pi/8 step moves about 2/16);
#   8 OVERLAP  |<previous step|this step>| < overlap_tol x the U=0 adiabatic overlap of the same step: the state
#              changed character, which a level crossing does.
#  16 SPINON   charge flux only: an edge region (EDGE rings) carries |S^z| > spinon_tol, an edge spinon (the paper:
#              metastable, not in the ground state). The spin flux puts S^z at the edges by design.
#  32 FOLLOW   --follow redid this step with the state it first jumped to projected out. The flags above are those
#              of the redone step, so FOLLOW alone means the redo stayed on the branch.
FLAG_NAMES = {1: "DROP", 2: "RELAX", 4: "JUMP", 8: "OVERLAP", 16: "SPINON", 32: "FOLLOW"}


def step_flags(k, energies, Q, overlap, last_change):
    flags = 0
    if k >= 2:
        d2 = np.diff(np.asarray(energies[:k + 1]), n=2)  # second differences up to this step
        scale = 5 * np.median(np.abs(d2[:-1])) if len(d2) > 1 else 0.0
        # the first one has no history: the U=0 curve's curvature is the floor (no false DROP at the third point)
        scale = max(scale, 5 * np.median(np.abs(np.diff(e_free, n=2))))
        if d2[-1] < -max(args.drop_tol, scale):
            flags |= 1
    if last_change < -args.relax_tol:
        flags |= 2
    if np.max(np.abs(Q[k] - Q[k - 1])) > args.jump_tol:
        flags |= 4
    if overlap < args.overlap_tol * ov_free[k]:
        flags |= 8
    if args.kind == "charge":
        _, sa, _, sb = edges(n_ups[k], n_dns[k])
        if max(abs(sa), abs(sb)) > args.spinon_tol:
            flags |= 16
    return flags


def flag_text(flags):
    return "+".join(name for bit, name in FLAG_NAMES.items() if flags & bit) or "ok"


def low_dir(serial):
    """Where a projected lower branch (--follow) is kept between steps and jobs."""
    return flux_dir.with_name(f"{flux_dir.name}_low{serial}") 


lows, next_serial = [], 0  # --follow: the projected lower branches, in order: {"serial", "mps", "energy"}
if flux_npz.exists():
    rec = np.load(flux_npz)
    assert np.allclose(rec["phis"], phis[:len(rec["energies"])]), f"{flux_npz} has a different flux grid"
    energies, dws, n_ups, n_dns = (list(rec[k]) for k in ("energies", "discarded", "n_up", "n_dn"))
    K = len(energies)
    overlaps = list(rec["overlap"]) if "overlap" in rec else [1.0] + [np.nan] * (K - 1)
    last_changes = list(rec["last_change"]) if "last_change" in rec else [0.0] * K
    flag_bits = list(rec["flags"]) if "flags" in rec else [0] * K
    n_projs = list(rec["n_proj"]) if "n_proj" in rec else [0] * K
    e_lows = list(rec["e_low"]) if "e_low" in rec else [np.nan] * K
    redos = list(rec["redo"]) if "redo" in rec else [0] * K
    if "low_serials" in rec:
        next_serial = int(rec["next_serial"])
        for s in map(int, rec["low_serials"]):
            lows.append({"serial": s, "mps": load_mps(low_dir(s), tag=f"LOW{s}"), "energy": np.nan})
    ket = load_mps(flux_dir)
    print(f"continuing {flux_npz} after {len(energies)} of {len(phis)} flux values"
          + (f", with lower branches {[b['serial'] for b in lows]} projected out" if lows else ""), flush=True)
else:
    ket = load_mps(gs_dir)
    energies, dws, n_ups, n_dns = [float(gs["energy"][-1])], [float(gs["discarded"][-1])], [gs["n_up"]], [gs["n_dn"]]
    overlaps, last_changes, flag_bits = [1.0], [0.0], [0]
    n_projs, e_lows, redos = [0], [np.nan], [0]
identity = driver.get_identity_mpo()
print(f"{args.kind} flux on {name} ({symm}): {args.flux_steps} steps of 2pi/{args.flux_steps}, {args.flux_sweeps} "
      f"half-sweeps each at bond {chi}, no noise, Davidson threshold {args.flux_dav_tol:g}, at most "
      f"{args.flux_dav_max_iter} iterations; level-crossing flags: drop < -{args.drop_tol:g}, last half-sweep "
      f"< -{args.relax_tol:g}, step in Q_L/S^z_L > {args.jump_tol:g}, overlap < {args.overlap_tol:g} x U=0"
      + (f"; --follow: a jumped step is redone with the jumped-to state projected out (weight "
         f"{args.follow_weight:g}, at most {args.follow_max} redos)" if args.follow else ""), flush=True)


def true_energy(state, mpo):
    """<state|H|state>: with projected branches, block2's DMRG energy also holds the penalty w |<low|state>|^2."""
    return float(np.real(driver.expectation(state, mpo, state) / driver.expectation(state, identity, state)))


def flux_update(state, mpo, proj, what):
    """flux_sweeps half-sweeps of state at bond chi, no noise, with the MPSs proj projected out. (energy, dw)."""
    n = args.flux_sweeps
    e, dw, _, _ = sweep(state, mpo, [chi] * n, [0.0] * n, [args.flux_dav_tol] * n, 0.0, what,
                        dav_max_iter=args.flux_dav_max_iter, proj=proj)
    return (true_energy(state, mpo) if len(proj) else e), dw


def jumped(k, overlap, n_up, n_dn):
    """The --follow trigger: the OVERLAP or the JUMP test of step k failed."""
    change = np.abs(np.subtract(half_cylinder(n_up, n_dn), half_cylinder(n_ups[k - 1], n_dns[k - 1])))
    return overlap < args.overlap_tol * ov_free[k] or change.max() > args.jump_tol


times = []
for k in range(len(energies), len(phis)):
    phi = phis[k]
    start = time.perf_counter()
    what = f"{args.kind} flux {phi / (2 * np.pi):.4f} x 2pi"
    mpo = hamiltonian(s_up * phi, s_dn * phi, U)
    previous = driver.copy_mps(ket, tag="PREV")  # the state of the step before: the overlap, and a --follow redo

    # --follow: first every lower branch moves to this flux, from its own state at the previous one
    kept = []
    for low in lows:
        low["energy"], _ = flux_update(low["mps"], mpo, [b["mps"] for b in kept], f"{what}, lower branch "
                                                                                  f"{low['serial']}")
        ov_low = float(abs(driver.expectation(previous, identity, low["mps"])))
        if ov_low > 0.5:  # it fell onto the followed branch: projecting it out would push the followed state off
            print(f"lower branch {low['serial']} fell onto the followed state (overlap {ov_low:.3f}): dropped",
                  flush=True)
            shutil.rmtree(low_dir(low["serial"]), ignore_errors=True)
            continue
        kept.append(low)
    lows = kept

    e, dw = flux_update(ket, mpo, [b["mps"] for b in lows],
                        what + (f" ({len(lows)} lower branches projected out)" if lows else ""))
    half = sweep.energies
    overlap = float(abs(driver.expectation(previous, identity, ket)))  # both normalized
    n_up, n_dn = measure(ket)
    redo = 0
    while args.follow and redo < args.follow_max and jumped(k, overlap, n_up, n_dn):
        redo += 1
        low = {"serial": next_serial, "mps": driver.copy_mps(ket, tag=f"LOW{next_serial}")}
        next_serial += 1
        q, sz = half_cylinder(n_up, n_dn)
        print(f"FOLLOW: the state jumped at {what} (|<previous|this>| {overlap:.4f}, E {e:.8f}, Q_L {q:.4f}, "
              f"S^z_L {sz:+.4f}; {edge_text(n_up, n_dn)}). It becomes lower branch {low['serial']}: converged "
              f"further, then the step is redone from the previous state with it projected out (redo {redo} of at "
              f"most {args.follow_max})", flush=True)
        low["energy"], _ = flux_update(low["mps"], mpo, [b["mps"] for b in lows],
                                       f"{what}, new lower branch {low['serial']}")
        lows.append(low)
        ket = driver.copy_mps(previous, tag="KET")
        e, dw = flux_update(ket, mpo, [b["mps"] for b in lows],
                            f"{what}, redo {redo} ({len(lows)} lower branches projected out)")
        half = sweep.energies
        overlap = float(abs(driver.expectation(previous, identity, ket)))
        n_up, n_dn = measure(ket)
    n_proj = len(lows)
    e_low = min((b["energy"] for b in lows), default=np.nan)
    for b in lows:  # a branch above the followed state is no longer a lower branch
        if b["energy"] > e:
            print(f"lower branch {b['serial']} (E {b['energy']:.8f}) is above the followed state (E {e:.8f}): "
                  f"dropped", flush=True)
            shutil.rmtree(low_dir(b["serial"]), ignore_errors=True)
    lows = [b for b in lows if b["energy"] <= e]

    last_change = half[-1] - half[-2] if len(half) > 1 else 0.0
    energies.append(e)
    dws.append(dw)
    n_ups.append(n_up)
    n_dns.append(n_dn)
    overlaps.append(overlap)
    last_changes.append(last_change)
    n_projs.append(n_proj)
    e_lows.append(e_low)
    redos.append(redo)
    Q = np.array([half_cylinder(a, b) for a, b in zip(n_ups, n_dns)])
    flag_bits.append(step_flags(k, energies, Q, overlap, last_change) | (32 if redo else 0))
    save_mps(ket, flux_dir)
    for b in lows:
        save_mps(b["mps"], low_dir(b["serial"]))
    write_npz(flux_npz, phis=phis[:len(energies)], energies=np.array(energies), discarded=np.array(dws),
              n_up=np.array(n_ups), n_dn=np.array(n_dns), Q_L=Q[:, 0], Sz_L=Q[:, 1], U=U, Lx=Lx, Ly=Ly,
              kind=args.kind, bond=chi, free_adiabatic=adiabatic, free_energy=e_free, all_phis=phis, symm=symm,
              cycle0=cycle0,
              dav_max_iter=args.flux_dav_max_iter, dav_tol=args.flux_dav_tol, overlap=np.array(overlaps),
              free_overlap=ov_free, last_change=np.array(last_changes), flags=np.array(flag_bits, int),
              follow=args.follow, follow_weight=args.follow_weight, n_proj=np.array(n_projs, int),
              e_low=np.array(e_lows), redo=np.array(redos, int),
              low_serials=np.array([b["serial"] for b in lows], int), next_serial=next_serial)
    times.append(time.perf_counter() - start)
    left = (len(phis) - 1 - k) * np.mean(times) / 3600
    d2 = energies[-1] - 2 * energies[-2] + energies[-3] if k >= 2 else float("nan")
    followed = (f"; follow: {n_proj} lower branches projected, E - E_low = {e - e_low:+.2e}, {redo} redos"
                if args.follow else "")
    print(f"{args.kind} flux {phi / (2 * np.pi):.4f} x 2pi: E = {e:.8f} (step {e - energies[-2]:+.2e}, second "
          f"difference {d2:+.2e}, last half-sweep {last_change:+.1e}), Q_L - Q_L(0) = {Q[-1, 0] - Q[0, 0]:+.4f}, "
          f"S^z_L - S^z_L(0) = {Q[-1, 1] - Q[0, 1]:+.4f} (U=0: {adiabatic[k, 0] - adiabatic[0, 0]:+.4f}, "
          f"{adiabatic[k, 1] - adiabatic[0, 1]:+.4f}), |<previous|this>| = {overlap:.4f} (U=0: {ov_free[k]:.4f}), "
          f"discarded {dw:.1e}; {edge_text(n_up, n_dn)}; flags: {flag_text(flag_bits[-1])}{followed}; "
          f"{times[-1] / 60:.1f} min this step, about {left:.1f} h left", flush=True)
    if flag_bits[-1] & ~32:
        print(f"WARNING: flux {phi / (2 * np.pi):.4f} x 2pi flagged {flag_text(flag_bits[-1])}: possible level "
              f"crossing or unconverged step (see the flag notes in cylinder_pumping.py)", flush=True)

Q = np.array([half_cylinder(a, b) for a, b in zip(n_ups, n_dns)])
flagged = [(phis[k] / (2 * np.pi), flag_text(f)) for k, f in enumerate(flag_bits) if f]
print(f"done: pumped over the 2 pi cycle from {phis[cycle0] / (2 * np.pi):+.4f} x 2pi, "
      f"Delta Q_L = {Q[-1, 0] - Q[cycle0, 0]:+.4f}, Delta S^z_L = {Q[-1, 1] - Q[cycle0, 1]:+.4f}; "
      f"min |<previous|this>| = {np.nanmin(overlaps[1:]):.4f}; "
      + ("no step flagged: an adiabatic path was followed" if not flagged else
         "flagged steps: " + ", ".join(f"{x:.4f} x 2pi ({t})" for x, t in flagged)), flush=True)
shutil.rmtree(scratch, ignore_errors=True)
