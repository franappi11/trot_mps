"""Parton trials (the Gutzwiller-projected Chern insulator) for the triangular Hofstadter-Hubbard cylinders.

At pi/2 flux per triangle and half filling the U = 0 ground state is a Chern insulator with C = 1 per spin, the
adiabatic parent of the IQH phase. Its Gutzwiller projection P_g = prod_i (1 - (1 - g) n_i,up n_i,dn) gives:
- at g = 0, the parton (Kalmeyer-Laughlin / SU(2)_1) chiral spin liquid, whose spinons fill the same Chern bands;
- at 0 < g < 1, a partially projected (Gutzwiller) wave function;
- at g = 1, the determinant itself.

This script builds these states as MPS trials:
- the determinant (trot.trial.mps.rhf_orbitals) is converted with trot.gmps.utils.sd_to_gmps (--channel-chi per spin);
- the doublon component (local index 3, up and down) of every site tensor is scaled by g;
- the result is compressed to --chi with trot.trial.mps.compress_mps_qn.

For each state it prints the energy <T|H|T> / <T|T> (one_rdm and the double occupancy), the double occupancy and the
normalised overlap with --reference, a DMRG trial of the same cylinder. With --out-dir it also writes trial files
(trot.gmps.trial_files.save_trial_file, with rdm1, one_body and spin_density) that run_mps_cpmc.py --trial-file runs.

h1, u and nelec (so also the gauge) come from --reference: the parton trials and the reference describe one
Hamiltonian.

This is test T3 of the IQH/CSL study: does a trial with the CSL's parton phase structure leave a smaller CPMC bias at
U = 15 than a DMRG trial with a better energy?

    python parton_trial.py --reference trials/yc3x40_U15_su2D100.npz --g 0 0.2 0.5 1 --channel-chi 32 --chi 512 \\
        --out-dir trials/parton
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root

from trot.gmps.trial_files import read_trial_file, save_trial_file  # noqa: E402
from trot.gmps.utils import sd_to_gmps  # noqa: E402
from trot.trial.mps import compress_mps_qn, one_rdm, rdm1_from_gamma, rhf_orbitals  # noqa: E402

# the meta keys of a cylinder trial that describe the Hamiltonian (the rest describes the reference's own DMRG)
HAMILTONIAN_META = ("model", "paper", "geometry", "Lx", "Ly", "t", "flux", "phi", "kind", "gauge", "U", "u_steps",
                    "u_ramp", "n_up", "n_down")


def determinant_mps(h1, nelec, channel_chi=None):
    """The U = 0 ground state (each spin's lowest orbitals of h1) as a d=4 MPS: (tensors, charges, discarded weight of
    the per-channel truncation at channel_chi; 0 when exact)."""
    Ca, Cb = rhf_orbitals(SimpleNamespace(h1=np.asarray(h1)), nelec)
    gmps = sd_to_gmps(Ca, Cb, chi=channel_chi)
    return [np.asarray(A) for A in gmps.tensors], tuple(np.asarray(q) for q in gmps.charges), float(gmps.discarded)


def project(tensors, g):
    """prod_i (1 - (1 - g) n_i,up n_i,dn) on an MPS: the doublon component (local index 3) of every site times g."""
    out = []
    for A in tensors:
        A = np.array(A, copy=True)
        A[:, 3, :] *= g
        out.append(A)
    return out


def overlap(bra, ket):
    """<bra|ket> = sum conj(bra) * ket of two MPS in the same local basis (any bond dimensions)."""
    env = np.ones((1, 1), dtype=complex)
    for A, B in zip(bra, ket):
        env = np.einsum("ab,apc,bpd->cd", env, np.conj(A), B, optimize=True)
    return complex(env[0, 0])


def site_densities(tensors):
    """(3, L): <n_i,up>, <n_i,dn>, <n_i,up n_i,dn> of the normalised MPS (any gauge). Every contraction is a matrix
    product (BLAS threads), the bra is conjugated one site at a time and only the right environments are kept: a
    bond-2048 YC3x40 state takes minutes in ~1.3x its own memory. (The four-tensor einsum this replaces kept a batched
    index, ran single-threaded and needed 3x the memory: the densities job 7496663 timed out on one such state.)"""
    A = [np.asarray(t) for t in tensors]
    L = len(A)
    dtype = np.result_type(A[0].dtype, np.float64)
    right = [None] * L + [np.ones((1, 1), dtype=dtype)]
    for x in range(L - 1, 0, -1):  # right[x][a, b] = sum_{p,c,d} conj(A[x])[a, p, c] A[x][b, p, d] right[x + 1][c, d]
        Dl, d, Dr = A[x].shape
        M = A[x].reshape(Dl * d, Dr) @ right[x + 1].T  # M[(b, p), c]
        right[x] = np.conj(A[x]).reshape(Dl, d * Dr) @ M.reshape(Dl, d * Dr).T
    diagonals = np.array([[0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1]], dtype=float)  # n_up, n_dn, n_up n_dn
    out = np.zeros((3, L))
    left = np.ones((1, 1), dtype=dtype)  # left[c, d] = <bra|ket> of sites < x, open at bond (c, d)
    for x in range(L):
        Dl, d, Dr = A[x].shape
        N = (left @ A[x].reshape(Dl, d * Dr)).reshape(Dl * d, Dr)  # N[(a, p), d] = sum_b left[a, b] A[x][b, p, d]
        bra = np.conj(A[x]).reshape(Dl * d, Dr)
        K = N @ right[x + 1].T  # K[(a, p), c] = sum_d N[(a, p), d] right[c, d]
        local = np.einsum("apc,apc->p", bra.reshape(Dl, d, Dr), K.reshape(Dl, d, Dr))  # <n_p projector at x>
        out[:, x] = np.real(diagonals @ local) / np.real(local.sum())  # sum_p local[p] = <psi|psi>
        left = bra.T @ N
        right[x + 1] = None
    return out


def hubbard_energy(h1, u, gammas, double):
    """<H> = sum_s sum_ij h_s[i, j] <c+_is c_js> + sum_i u_i <n_i,up n_i,dn> (h1[i, j] the amplitude of c+_i c_j,
    gammas[s][i, j] = <c+_is c_js>): (energy, kinetic part)."""
    h1 = np.asarray(h1)
    hs = (h1[0], h1[1]) if h1.ndim == 3 else (h1, h1)
    kinetic = float(sum(np.real(np.sum(h * np.asarray(G))) for h, G in zip(hs, gammas)))
    u = np.broadcast_to(np.asarray(u, dtype=float), (len(double),))
    return kinetic + float(np.sum(u * np.asarray(double))), kinetic


def parton_state(h1, u, nelec, g, *, determinant=None, channel_chi=None, chi=None):
    """The projected determinant at g, compressed to chi: dict(tensors, charges, gammas, densities, energy, kinetic,
    double_occupancy); determinant: determinant_mps's (tensors, charges, discarded) to reuse."""
    tensors0, charges0, discarded = determinant or determinant_mps(h1, nelec, channel_chi)
    tensors, charges = compress_mps_qn(project(tensors0, g), charges0, max_bond=chi)
    tensors = [np.asarray(A) for A in tensors]
    gammas = one_rdm(tensors)
    densities = site_densities(tensors)
    energy, kinetic = hubbard_energy(h1, u, gammas, densities[2])
    return dict(tensors=tensors, charges=tuple(np.asarray(q) for q in charges), gammas=gammas, densities=densities,
                energy=energy, kinetic=kinetic, double_occupancy=float(np.mean(densities[2])),
                determinant_discarded=discarded)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", type=Path, required=True,
                        help="a trial file of the cylinder (h1, u, nelec, meta; its MPS for the overlaps)")
    parser.add_argument("--g", type=float, nargs="+", default=[0.0, 0.2, 0.5, 1.0],
                        help="doublon amplitudes: 0 the Gutzwiller-projected Chern insulator, 1 the determinant")
    parser.add_argument("--channel-chi", type=int, default=32,
                        help="bond of each spin channel of the determinant (sd_to_gmps; 0: exact)")
    parser.add_argument("--chi", type=int, default=512, help="bond of the trials (compress_mps_qn)")
    parser.add_argument("--out-dir", type=Path, default=None, help="write one trial file per g here")
    args = parser.parse_args(argv)

    clock = time.perf_counter
    start = clock()
    ref = read_trial_file(args.reference)
    h1, u, nelec = ref["h1"], ref["u"], ref["nelec"]
    print(f"reference {args.reference}: {h1.shape[-1]} sites, nelec {nelec}, U {np.mean(u):g}, bonds max "
          f"{max(A.shape[2] for A in ref['tensors'])}, energy {ref['energy']}", flush=True)
    determinant = determinant_mps(h1, nelec, args.channel_chi or None)
    print(f"U = 0 determinant: channel bond {args.channel_chi or 'exact'}, discarded weight {determinant[2]:.3e}, "
          f"bonds max {max(A.shape[2] for A in determinant[0])} ({clock() - start:.1f} s)", flush=True)
    ref_norm = abs(overlap(ref["tensors"], ref["tensors"]))
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    for g in args.g:
        state = parton_state(h1, u, nelec, g, determinant=determinant, chi=args.chi)
        norm = abs(overlap(state["tensors"], state["tensors"]))
        fidelity = abs(overlap(ref["tensors"], state["tensors"])) / np.sqrt(norm * ref_norm)
        print(f"g {g:g}: bonds max {max(A.shape[2] for A in state['tensors'])}, <T|H|T> {state['energy']:.8f} "
              f"(kinetic {state['kinetic']:.6f}), double occupancy per site {state['double_occupancy']:.5f}, "
              f"|<reference|T>| {fidelity:.6e} ({clock() - start:.1f} s)", flush=True)
        if args.out_dir:
            meta = {k: ref["meta"][k] for k in HAMILTONIAN_META if k in ref["meta"]}
            meta.update(trial_kind="parton", parton_g=float(g), channel_chi=args.channel_chi, chi=args.chi,
                        determinant_discarded=state["determinant_discarded"], reference=str(args.reference),
                        reference_overlap=float(fidelity), double_occupancy=state["double_occupancy"],
                        code="hofstadter/parton_trial.py")
            path = args.out_dir / f"{args.reference.stem}_parton_g{g:g}_chi{args.chi}.npz"
            save_trial_file(path, state["tensors"], state["charges"], h1=h1, u=u, nelec=nelec,
                            rdm1=rdm1_from_gamma(*state["gammas"]), energy=state["energy"], meta=meta,
                            expectations=dict(one_body=np.stack(state["gammas"]), spin_density=state["densities"][:2]))
            print(f"  wrote {path}", flush=True)


if __name__ == "__main__":
    main()
