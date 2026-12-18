"""Charge and spin flux threading on the sqrt(3)L x sqrt(3)L torus with block2 DMRG, for the cluster.

The same calculation as hofstadter_hubbard_dmrg.ipynb (torus, flux and Z cells, block2 cell, threading cell), for one
U and one kind of flux per job. It threads the flux phi = 0 -> 2 pi, follows the ground state (the DMRG at each flux
starts from the state at the previous one) and measures <Z_x> (arXiv:2607.14221, supplement Sec. B and Fig. 7, whose
cluster is L = 8, 192 sites):

    charge flux: both spins see +phi,  Z_x      = exp(i G2 . X)
    spin flux:   down spins see -phi,  Z_x^spin = exp(i G2 . (X_up - X_dn))

Im ln<Z_x> winds W times while phi goes 0 -> 2 pi. Expected: W = W_s = 2 in the IQH (U = 10); in the CSL (U = 16)
the charge does not wind and the spin does.

Usage, one job per U and kind (submit_flux_threading.sh submits the four runs of Fig. 7):

    python hofstadter_flux_threading.py --L 8 --U 10 --kind charge

Environment variables: OMP_NUM_THREADS (threads), STACK_GB (block2 memory in GB), B2_SCRATCH or TMPDIR (scratch).

Output, written after every flux, in the working directory:
    flux_L8_U10_charge.npz    phis, energies, z (= <Z_x>), discarded weight of the last sweep
    flux_L8_U10_charge_mps/   the MPS at the last flux done
Running the same command again continues from the last flux done, so a job that hits the time limit can be resubmitted
as it is. Load the npz in the notebook and plot np.angle(z) against phis / (2 pi).
"""

import argparse
import os
import shutil
from pathlib import Path

import block2.cpx.sz
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

parser = argparse.ArgumentParser(description="Charge or spin flux threading on the sqrt(3)L x sqrt(3)L torus.")
parser.add_argument("--L", type=int, default=8, help="L x L cells of 3 sites; L even. The paper uses L = 8")
parser.add_argument("--U", type=float, required=True)
parser.add_argument("--kind", choices=["charge", "spin"], required=True)
parser.add_argument("--n-flux", type=int, default=25, help="flux values from 0 to 2 pi, both ends included")
parser.add_argument("--bond-dims", type=int, nargs="+", default=[500, 1000, 2000, 3000],
                    help="first flux: 4 sweeps at each bond dimension from a random MPS, then 4 more at the last one")
parser.add_argument("--follow-sweeps", type=int, default=4, help="sweeps at every later flux, at the last bond dim")
args = parser.parse_args()

L, U, t = args.L, args.U, 1.0
assert L % 2 == 0, "the flux pi/2 per triangle fits on the torus only for even L"
sign = +1 if args.kind == "charge" else -1  # what the down spins see: +phi (charge flux) or -phi (spin flux)
name = f"flux_L{L}_U{U:g}_{args.kind}"

# ------------------------------------------------------------------ torus
# L x L cells with cell vectors b1 = (3/2, sqrt(3)/2) = a1 + a2 and b2 = (0, sqrt(3)) = 2 a2 - a1, three sites per cell
# at 0, a2 and 2 a2. Site (m1, m2, s) is the lattice point n1 a1 + n2 a2 with n1 = m1 - m2, n2 = m1 + 2 m2 + s.
# MPS order: one column of cells (fixed m1, 3L sites) after another.
sites = [(m1, m2, s) for m1 in range(L) for m2 in range(L) for s in range(3)]
index = {site: i for i, site in enumerate(sites)}
N = len(sites)


def site_at(n1, n2):
    """Index of the site at lattice point (n1, n2), folded back onto the torus."""
    s = (n2 - n1) % 3
    m2 = (n2 - n1 - s) // 3
    m1 = n1 + m2
    return index[m1 % L, m2 % L, s]


# ------------------------------------------------------------------ hopping with the threaded flux
# Paper's C6 gauge: the amplitude of c+_{r+d} c_r is -i t times (-1)^n1 (d = a1), (-1)^(n1+n2) (d = a2), (-1)^n2
# (d = a2 - a1), times the Peierls phase exp(i eA . d). eA = phi (-1/(3L), 1/(sqrt(3)L)) threads phi through the
# torus cycle L b2 and nothing through L b1, so H(2 pi) is H(0) up to a gauge transformation.
a1, a2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])


def hopping(phi):
    eA = phi * np.array([-1 / (3 * L), 1 / (np.sqrt(3) * L)])
    h = np.zeros((N, N), dtype=complex)
    for m1, m2, s in sites:
        n1, n2 = m1 - m2, m1 + 2 * m2 + s
        neighbours = [((n1 + 1, n2), (-1) ** n1, a1),
                      ((n1, n2 + 1), (-1) ** (n1 + n2), a2),
                      ((n1 - 1, n2 + 1), (-1) ** n2, a2 - a1)]
        for (p1, p2), bond_sign, d in neighbours:
            i, j = index[m1, m2, s], site_at(p1, p2)
            amp = -1j * t * bond_sign * np.exp(1j * eA @ d)
            h[j, i] += amp
            h[i, j] += np.conj(amp)
    return h


# Z_x = exp(i G2 . X) with G2 = 4 pi / (3L) (1, 0) (Eq. B4): an electron on site j contributes the phase theta_j.
# Site (m1, m2, s) sits at m1 b1 + m2 b2 + s a2, so its x coordinate is 3/2 m1 + 1/2 s.
r_x = np.array([1.5 * m1 + 0.5 * s for m1, m2, s in sites])
theta = 4 * np.pi / (3 * L) * r_x

# ------------------------------------------------------------------ block2
scratch = Path(os.environ.get("B2_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
scratch /= f"block2_{name}_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
scratch.mkdir(parents=True, exist_ok=True)
driver =DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ | SymmetryTypes.CPX,
                    n_threads=int(os.environ.get("OMP_NUM_THREADS", 4)),
                    stack_mem=int(os.environ.get("STACK_GB", 16)) << 30)
driver.initialize_system(n_sites=N, n_elec=N, spin=0)  # half filling, S_z = 0


def hamiltonian(h_up, h_dn, U):
    """MPO of sum_ij (h_up[i,j] c+_i,up c_j,up + h_dn[i,j] c+_i,dn c_j,dn) + U sum_i n_i,up n_i,dn.
    At fixed N this differs from U (n_up - 1/2)(n_dn - 1/2) only by a constant."""
    b = driver.expr_builder()
    i, j = np.nonzero(h_up)
    b.add_term("cd", np.column_stack([i, j]).ravel(), h_up[i, j])  # c, d: spin up
    i, j = np.nonzero(h_dn)
    b.add_term("CD", np.column_stack([i, j]).ravel(), h_dn[i, j])  # C, D: spin down
    b.add_term("cdCD", np.repeat(np.arange(N), 4), U)
    return driver.get_mpo(b.finalize(), iprint=0)


def expect_phases(ket, theta_up, theta_dn):
    """<ket| prod_j exp(i theta_up[j] n_j,up + i theta_dn[j] n_j,dn) |ket>.
    The operator is diagonal and acts on every site separately, so applying it only multiplies the MPS blocks of each
    local state |0>, |up>, |dn>, |updn> by that state's phase."""
    bra, _ = driver.adjust_mps(driver.copy_mps(ket, tag="BRA"), dot=1)  # one-site form: every tensor is one site
    zket, _ = driver.adjust_mps(driver.copy_mps(ket, tag="ZKET"), dot=1)
    zket.load_data()
    unfused = block2.cpx.sz.UnfusedMPS(zket)  # site tensors split by local state
    for j in range(N):
        basis = unfused.info.basis[j]
        for k in range(basis.n):
            q = basis.quanta[k]  # local state with q.n electrons and 2 S_z = q.twos
            n_up, n_dn = (q.n + q.twos) // 2, (q.n - q.twos) // 2
            for _, block in unfused.tensors[j].data[k]:
                np.array(block, copy=False)[:] *= np.exp(1j * (theta_up[j] * n_up + theta_dn[j] * n_dn))
    return complex(driver.expectation(bra, driver.get_identity_mpo(), unfused.finalize()))


# The scratch is deleted when the job ends, so after every flux the MPS is also copied to mps_dir.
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


def load_mps(mps_dir):
    for f in mps_dir.iterdir():
        shutil.copy(f, scratch / f.name)
    return driver.copy_mps(driver.load_mps("SAVED"), tag="KET")


# ------------------------------------------------------------------ threading
phis = np.linspace(0, 2 * np.pi, args.n_flux)
out, mps_dir = Path(f"{name}.npz"), Path(f"{name}_mps")
M = args.bond_dims
first = dict(bond_dims=[m for m in M for _ in range(4)] + [M[-1]] * 4,  # first flux, from a random MPS
             noises=[1e-4] * 4 + [1e-5] * (4 * len(M) - 4) + [0] * 4, thrds=[1e-8] * (4 * len(M) + 4))
first["n_sweeps"] = len(first["bond_dims"])
follow = dict(n_sweeps=args.follow_sweeps, bond_dims=[M[-1]] * args.follow_sweeps,  # from the previous flux
              noises=[1e-5] + [0] * (args.follow_sweeps - 1), thrds=[1e-8] * args.follow_sweeps)

if out.exists():  # continue a run that stopped
    done = np.load(out)
    assert np.allclose(done["phis"], phis), f"{out} has a different flux grid"
    energies, z, discarded = list(done["energies"]), list(done["z"]), list(done["discarded_weight"])
    ket = load_mps(mps_dir)
    print(f"continuing {name} after {len(energies)} of {len(phis)} fluxes", flush=True)
else:
    energies, z, discarded = [], [], []
    ket = driver.get_random_mps(tag="KET", bond_dim=M[0])
print(f"{name}: {N} sites, block2 SZ|CPX on {os.environ.get('OMP_NUM_THREADS', 4)} threads, bond dims {M}, "
      f"{len(phis)} fluxes", flush=True)

for k in range(len(energies), len(phis)):
    phi = phis[k]
    mpo = hamiltonian(hopping(phi), hopping(sign * phi), U)
    energies.append(driver.dmrg(mpo, ket, iprint=1, **(first if k == 0 else follow)))  # a line per sweep
    discarded.append(driver.get_dmrg_results()[1][-1])
    z.append(expect_phases(ket, theta, sign * theta))
    print(f"{args.kind} flux {phi / (2 * np.pi):.4f} x 2pi: E = {energies[-1]:.8f}, <Z> = {z[-1]:.6f}, "
          f"Im ln<Z> = {np.angle(z[-1]):+.4f}, discarded weight {discarded[-1]:.1e}", flush=True)
    save_mps(ket, mps_dir)
    with open(f"{out}.new", "wb") as f:  # write, then rename, so a killed job never leaves half a file
        np.savez(f, phis=phis, energies=energies, z=z, discarded_weight=discarded, L=L, U=U, kind=args.kind,
                 bond_dims=M)
    os.replace(f"{out}.new", out)

shutil.rmtree(scratch, ignore_errors=True)
W = (np.unwrap(np.angle(z))[-1] - np.angle(z)[0]) / (2 * np.pi)
print(f"done: winding W = {W:.2f}", flush=True)
