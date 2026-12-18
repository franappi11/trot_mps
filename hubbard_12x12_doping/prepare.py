# SAFIRE CP-AFQMC: 12x12 Hubbard model, periodic boundaries, UHF trial, one doping.
# Same settings as ../hubbard_12x12/prepare.py; the number of electrons per spin comes from
# the command line and the files are written to the current folder:
#     python ../prepare.py 63        (63 + 63 electrons on 144 sites = doping 1/8)
import os
import sys
os.environ["JAX_PLATFORMS"] = "cpu"          # AutoHF (JAX) runs on the CPU
import jax
jax.config.update("jax_enable_x64", True)    # double precision for Hartree-Fock
import matplotlib.pyplot as plt
import numpy as np
from autohf import AutoHFHamiltonian, solve_hf
from safiretools import Lattice, LatticeHamiltonian, Wavefunction, write_jobfile

L = 12                    # L x L square lattice
t = 1.0                   # nearest-neighbour hopping
U = 8.0                   # on-site interaction

N_SITES = L * L
N_UP = N_DN = int(sys.argv[1])            # electrons per spin, from the command line
DOPING = 1 - (N_UP + N_DN) / N_SITES      # hole doping delta = 1 - n

TIMESTEP = 0.01           # paper: 0.01 in the ground-state runs
NUM_WALKERS = 5120        # paper: ~5000 (5120 = 128 MPI tasks x 40 walkers)
EQUIL_STEPS = 1000        # steps without measurements (imaginary time 10)
STEPS = 9000              # total steps, equilibration included (imaginary time 90)
BP_STEPS = [100, 200, 300]   # back-propagation lengths, to check convergence

# ---------------------------------------------------------------- 1. Hamiltonian
lattice = Lattice.from_type(
    "square", (L, L), boundaries=("periodic", "periodic"), twists=(0.0, 0.0)
)
hamiltonian = LatticeHamiltonian.from_lattice(lattice, t=t, U=U)

# ---------------------------------------------------------------- 2. UHF trial
hf_settings = dict(
    ansatz="SD_ROT",
    noncollinear=False,
    nelec=(N_UP, N_DN),
    opt_method="lbfgs",
    steps=2000,
    batch_size=100,
    seed=1,
)
hf = solve_hf(hamiltonian=AutoHFHamiltonian(hamiltonian), settings=hf_settings)

E_uhf = float(np.real(hf[0]["E"]))
orb_up, orb_dn = (np.asarray(o) for o in hf[0]["orbitals"])   # (sites, electrons)
trial = Wavefunction.from_single_determinant((orb_up, orb_dn))

# check the trial: electron density and spin on every site
n_up = np.sum(np.abs(orb_up) ** 2, axis=1)
n_dn = np.sum(np.abs(orb_dn) ** 2, axis=1)
sz = 0.5 * (n_up - n_dn)
x, y = np.unravel_index(np.arange(N_SITES), (L, L))   # site index = x*L + y
staggered_sz = (-1.0) ** (x + y) * sz

print(f"electrons            {N_UP} up + {N_DN} down on {N_SITES} sites (doping {DOPING:.4f})")
print(f"E_UHF                {E_uhf:.6f}   per site {E_uhf / N_SITES:.6f}")
print(f"mean density         {np.mean(n_up + n_dn):.4f}   (target {1 - DOPING:.4f})")
print(f"staggered magnet.    {np.mean(staggered_sz):.4f}")

# staggered S^z: uniform color = Neel order, sign changes = domain walls (stripes)
plt.imshow(staggered_sz.reshape(L, L).T, origin="lower", cmap="RdBu_r", vmin=-0.5, vmax=0.5)
plt.colorbar(label=r"UHF $(-1)^{x+y} S^z$")
plt.title(f"{N_UP}+{N_DN} electrons, doping {DOPING:.3f}")
plt.xlabel("x")
plt.ylabel("y")
plt.savefig("uhf_spin_density.png", dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------- 3. SAFIRE job file
write_jobfile("afqmc.json", {
    "seed": 42,
    "execute": {
        "hamiltonian": hamiltonian,
        "wavefunction": trial,
        "timestep": TIMESTEP,
        "num_walkers": NUM_WALKERS,
        "steps": STEPS,
        "equilibration_steps": EQUIL_STEPS,
        "measure_interval": 10,
        "population_control_interval": 10,
        "walker_ortho_interval": 10,
        "propagator": {"use_cp_constraint": True, "project_force_bias": True},
        "estimators": {
            "backprop": {                   # energy is measured by default
                "propagation_steps": BP_STEPS,
                "spincorr": {},             # <Sz_i Sz_j>
                "onerdm": {},               # densities, for <Sz_i>
            },
        },
    },
})
print("wrote afqmc.json and uhf_spin_density.png")
