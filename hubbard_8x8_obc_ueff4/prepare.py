# SAFIRE CP-AFQMC: 8x8 Hubbard model, open boundaries, 28 + 28 electrons, U = 8.
# Same as ../hubbard_8x8_obc/prepare.py, except that the UHF trial is solved with U_TRIAL = 4
# (the AFQMC itself keeps U = 8) and the run is 3x longer.
import os
os.environ["JAX_PLATFORMS"] = "cpu"          # AutoHF (JAX) runs on the CPU
import jax
jax.config.update("jax_enable_x64", True)    # double precision for Hartree-Fock
import matplotlib.pyplot as plt
import numpy as np
from autohf import AutoHFHamiltonian, solve_hf
from safiretools import Lattice, LatticeHamiltonian, Wavefunction, write_jobfile

L = 8                     # L x L square lattice
t = 1.0                   # nearest-neighbour hopping
U = 8.0                   # on-site interaction of the AFQMC
U_TRIAL = 4.0             # on-site interaction used only to build the UHF trial
N_SITES = L * L
N_UP = N_DN = 28          # 56 electrons on 64 sites: density 0.875

TIMESTEP = 0.01
NUM_WALKERS = 5120        # 64 MPI tasks x 80 walkers
EQUIL_STEPS = 1000        # steps without measurements (imaginary time 10)
STEPS = 27000             # total steps, equilibration included (imaginary time 270)
BP_STEPS = [100, 200, 300]   # back-propagation lengths, to check convergence

# ---------------------------------------------------------------- 1. Hamiltonians
lattice = Lattice.from_type(
    "square", (L, L), boundaries=("open", "open"), twists=(0.0, 0.0)
)
hamiltonian = LatticeHamiltonian.from_lattice(lattice, t=t, U=U)                     # AFQMC
trial_hamiltonian = LatticeHamiltonian.from_lattice(lattice, t=t, U=U_TRIAL)         # UHF trial

# ---------------------------------------------------------------- 2. UHF trial (U = U_TRIAL)
hf_settings = dict(
    ansatz="SD_ROT",
    noncollinear=False,
    nelec=(N_UP, N_DN),
    opt_method="lbfgs",
    steps=2000,
    batch_size=100,
    seed=1,
)
hf = solve_hf(hamiltonian=AutoHFHamiltonian(trial_hamiltonian), settings=hf_settings)

E_uhf = float(np.real(hf[0]["E"]))
orb_up, orb_dn = (np.asarray(o) for o in hf[0]["orbitals"])   # (sites, electrons)
trial = Wavefunction.from_single_determinant((orb_up, orb_dn))

# check the trial: electron density and spin on every site
n_up = np.sum(np.abs(orb_up) ** 2, axis=1)
n_dn = np.sum(np.abs(orb_dn) ** 2, axis=1)
sz = 0.5 * (n_up - n_dn)
x, y = np.unravel_index(np.arange(N_SITES), (L, L))   # site index = x*L + y
staggered_sz = (-1.0) ** (x + y) * sz

print(f"electrons            {N_UP} up + {N_DN} down on {N_SITES} sites")
print(f"E_UHF (U={U_TRIAL:g})        {E_uhf:.6f}   per site {E_uhf / N_SITES:.6f}"
      f"   (its U={U:g} energy is the 'Total energy' in the AFQMC log)")
print(f"mean density         {np.mean(n_up + n_dn):.4f}")
print(f"staggered magnet.    {np.mean(staggered_sz):.4f}")

# staggered S^z: uniform color = Neel order, sign changes = domain walls (stripes)
plt.imshow(staggered_sz.reshape(L, L).T, origin="lower", cmap="RdBu_r", vmin=-0.5, vmax=0.5)
plt.colorbar(label=rf"UHF ($U={U_TRIAL:g}$) $(-1)^{{x+y}} S^z$")
plt.xlabel("x")
plt.ylabel("y")
plt.savefig("uhf_spin_density.png", dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------- 3. SAFIRE job file (U = 8)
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
