"""MPS trial wave functions for CPMC with Slater-determinant walkers (Hubbard model).

The trial (MpsTrial, trial_data) is a dense, charge-labelled d=4 MPS in the local basis |0>, |up>, |dn>, |up dn>,
indexed n_up + 2*n_dn, with |up dn> = c+_up c+_dn |0> and fermion operators ordered site by site with up before
down. Its bond labels, counted from the left, are (N_up, N_dn) pairs when it has the walkers' definite (N_up, N_dn),
and particle numbers N when it has not (a spin-rotated MPS used as it is): the walkers are S_z eigenstates and the
Hubbard Hamiltonian conserves S_z, so <T|W> and <T|H|W> pick the walkers' sector by themselves, and the CPMC
trajectory is that of the trial projected onto it. make_mps_trial reads the labels off the tensors when none are
given; it never projects. rotate_mps_trial (trot.trial.mps_rotation) rotates a trial straight into one sector.

Walkers stay Slater determinants. The walker plan (make_walker_plan) freezes the gate circuit that converts each
spin channel to a charge-labelled Gaussian MPS (Fishman-White, trot.gmps.utils) on one reference determinant; the
batched engine of the plan (trot.gmps.engine, cached on the plan) does the conversions and the charge-blocked
contractions. make_mps_trial_ops gives trot's TrialOps; trot.meas.mps and trot.prop.mps_cpmc give the measurement
and propagation ops on the same plan.

Complex trials and Hamiltonians (Peierls phases, e.g. the pi/2-flux triangular Hofstadter-Hubbard model, where no
gauge makes h1 real) are supported: the trial enters every contraction as its bra conj(T) (conj_sites), the walkers
are complex (needs_complex_walkers) and converted with complex Givens gates (trot.gmps.utils), and the propagation
constrains the phase instead of the sign (trot.gmps.engine.constrain_ratio). Real inputs take the real code's
arithmetic unchanged.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util

from trot.core.ops import TrialOps
from trot.gmps import engine
from trot.gmps.dense_conversion import DenseSpec
from trot.gmps.utils import (
    PHYSICAL_CHARGE,
    combined_charges,
    contract_real,
    label_array,
    make_orbital_plan,
    number_labels,
    plan_bonds,
    sd_to_gmps,
    sz_labels,
)


def _require_x64() -> None:
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "MPS-CPMC needs float64: enable jax_enable_x64 (trot.config.configure_once() does)."
        )

def one_rdm(tensors):

    """Spin-resolved one-body density matrices gamma_s[i, j] = <c^dag_i,s c_j,s> of a real or complex
    d=4 MPS in the interleaved (alpha before beta on each site) ordering. Hermitian; real and symmetric for a real
    MPS. trot's rdm1 of a trial (MpsTrial.rdm1, UhfTrial's C C^dagger, whose leading eigenvectors are the walkers'
    natural orbitals) is its transpose, the same matrix when real (rdm1_from_gamma)."""

    create_a = np.zeros((4, 4))
    create_a[1, 0] = create_a[3, 2] = 1.0
    create_b = np.zeros((4, 4))
    create_b[2, 0] = 1.0
    create_b[3, 1] = -1.0
    parity_a, parity_b = np.diag([1.0, -1.0, 1.0, -1.0]), np.diag([1.0, 1.0, -1.0, -1.0])
    operators = {
        "a": (create_a @ parity_b, create_a.T, np.diag([0.0, 1.0, 0.0, 1.0])),
        "b": (parity_a @ create_b, create_b.T, np.diag([0.0, 0.0, 1.0, 1.0])),
    }
    A = [np.asarray(t) for t in tensors]
    bra = [np.conj(t) if np.iscomplexobj(t) else t for t in A]  # the bra of <A|O|A> (no copy when real)
    L = len(A)
    site = lambda E, x, O: np.einsum("ab,apc,pq,bqd->cd", E, bra[x], O, A[x], optimize=True)
    left = [np.ones((1, 1))]
    for x in range(L):
        left.append(site(left[-1], x, np.eye(4)))
    right = [np.ones((1, 1))]
    for x in range(L - 1, -1, -1):
        right.insert(0, np.einsum("apc,bpd,cd->ab", bra[x], A[x], right[0], optimize=True))
    complex_mps = any(np.iscomplexobj(t) for t in A)
    gammas = []
    for create_i, annihilate_j, number in operators.values():
        gamma = np.zeros((L, L), dtype=complex if complex_mps else float)
        for i in range(L):
            gamma[i, i] = np.real(np.sum(site(left[i], i, number) * right[i + 1]))
            E = site(left[i], i, create_i)
            for j in range(i + 1, L):
                value = np.sum(site(E, j, annihilate_j) * right[j + 1])
                gamma[i, j], gamma[j, i] = value, np.conj(value)  # <c+_j c_i> = conj <c+_i c_j>
                E = site(E, j, parity_a @ parity_b)  # Jordan-Wigner string between i and j
        gammas.append(gamma / np.real(left[-1][0, 0]))

    return tuple(gammas)


def rdm1_from_gamma(gamma_a, gamma_b) -> np.ndarray:
    """trot's (2, L, L) rdm1 [P_up, P_dn] from one_rdm's gamma_s[i, j] = <c+_i c_j>: P_s = gamma_s^T (C C^dagger for a
    determinant, so its leading eigenvectors are orbitals: trot.walkers.init_walkers, natural_orbitals)."""
    return np.stack([np.asarray(gamma_a).T, np.asarray(gamma_b).T])


def natural_orbitals(gamma, n):
    """The n most occupied natural orbitals and all occupations, descending."""
    occupations, vectors = np.linalg.eigh(gamma)
    return vectors[:, ::-1][:, :n].copy(), occupations[::-1]


def natural_occupation_stats(gamma, n, fractional=(0.1, 0.9)) -> dict:
    """How far one spin's one-body density matrix gamma (or its transpose, trot's rdm1) is from a determinant's, whose
    natural occupations are 0 and 1 only: the number of occupations inside `fractional`, their entropy
    sum -x ln x - (1 - x) ln(1 - x) (0 for a determinant), and the gap between the n-th and (n + 1)-th largest
    (1 for a determinant). A Mott insulator has occupations near 1/2 everywhere: many fractional, a large entropy, a
    small gap."""
    occupations = np.clip(np.linalg.eigvalsh(np.asarray(gamma))[::-1].real, 0.0, 1.0)
    inner = occupations[(occupations > 0.0) & (occupations < 1.0)]
    low, high = fractional
    return dict(n_orbitals=int(len(occupations)),
                fractional=int(np.sum((occupations >= low) & (occupations <= high))),
                entropy=float(-np.sum(inner * np.log(inner) + (1.0 - inner) * np.log1p(-inner))),
                gap=float(occupations[n - 1] - occupations[n]) if 0 < n < len(occupations) else 1.0)


def _charge_index(labels):
    grouped = {}
    for i, charge in enumerate(map(tuple, np.asarray(labels).tolist())):
        grouped.setdefault(charge, []).append(i)
    return {charge: np.asarray(indices, int) for charge, indices in grouped.items()}



def _label_sectors(row_labels, column_labels):
    rows, columns = _charge_index(row_labels), _charge_index(column_labels)
    return [(c, rows[c], columns[c]) for c in sorted(set(rows) & set(columns))]



def physical_charge(width: int) -> np.ndarray:
    """What each local state |0>, |up>, |dn>, |up dn> adds to a bond label of the given width:
    (n_up, n_dn) for (N_up, N_dn) labels, n_up + n_dn for N labels."""
    if width == 2:
        return PHYSICAL_CHARGE
    if width == 1:
        return PHYSICAL_CHARGE.sum(axis=1, keepdims=True)
    raise ValueError(f"bond labels must be (N_up, N_dn) pairs or particle numbers N, got width {width}")


def compress_mps_qn(tensors, charges, relative_tolerance=1.0e-13, max_bond=None):
    """compress_mps that keeps the bond labels: (N_alpha, N_beta) pairs, or particle numbers N
    (labels of width 1, as for a spin-rotated MPS without definite S_z).

    max_bond: optional cap on every bond. The largest singular values above the relative tolerance are kept across
    all of a bond's sectors together (as plan_bonds does), in the one SVD sweep after the QR sweep, so the cut is the
    usual single-sweep truncation, not a variational optimum.

    The QR sweep and the SVD sweep factor each charge sector separately and the
    rank cut is one relative tolerance per bond applied per sector, so no
    factorisation mixes charges (the dense compress can, at degenerate singular
    values) and the result can be contracted charge-blocked like the trial.

    The R factors (QR sweep) and U S factors (SVD sweep) are block diagonal in the
    charge, so each is multiplied into the neighbouring tensor one sector at a time,
    on that sector's rows or columns only. A dense product (the earlier code) gives
    the same numbers up to summation order and costs about one factor of the number
    of sectors more: minutes on the host at bond 18 x 256 (4x4 lattice).
    """
    dtype = complex if any(np.iscomplexobj(t) for t in tensors) else float  # a complex MPS (complex trial or h1)
    A = [np.array(t, dtype=dtype, copy=True) for t in tensors]
    Q = [label_array(q) for q in charges]
    width = Q[0].shape[1]
    physical = physical_charge(width)
    for i in range(len(A) - 1):
        Dl, d, Dr = A[i].shape
        M = A[i].reshape(Dl * d, Dr)
        rows = (Q[i][:, None, :] + physical[None]).reshape(-1, width)
        factors = [(c, r, k, *np.linalg.qr(M[np.ix_(r, k)])) for c, r, k in _label_sectors(rows, Q[i + 1])]
        new = sum(q.shape[1] for *_, q, _ in factors)
        following = A[i + 1].reshape(Dr, -1)
        left, right, labels, start = np.zeros((Dl * d, new), dtype), np.zeros((new, following.shape[1]), dtype), [], 0
        for c, r, k, q, rr in factors:
            m = q.shape[1]
            left[r, start:start + m] = q
            right[start:start + m] = rr @ following[k]
            labels += [c] * m
            start += m
        A[i] = left.reshape(Dl, d, new)
        A[i + 1] = right.reshape((new,) + A[i + 1].shape[1:])
        Q[i + 1] = np.asarray(labels, int).reshape(-1, width)
    for i in range(len(A) - 1, 0, -1):
        Dl, d, Dr = A[i].shape
        M = A[i].reshape(Dl, d * Dr)
        columns = (Q[i + 1][None, :, :] - physical[:, None, :]).reshape(-1, width)
        factors = []
        for c, r, k in _label_sectors(Q[i], columns):
            u, s, vh = np.linalg.svd(M[np.ix_(r, k)], full_matrices=False)
            factors.append((c, r, k, u, s, vh))
        cut = relative_tolerance * max(max(f[4][0] for f in factors), 1e-300)
        counts = [int(np.sum(f[4] > cut)) for f in factors]
        if max_bond is not None and sum(counts) > max_bond:  # the largest over the sectors; each keeps a prefix
            flat = np.concatenate([f[4][:n] for f, n in zip(factors, counts)])
            owner = np.repeat(np.arange(len(factors)), counts)
            top = np.argsort(-flat, kind="stable")[:int(max_bond)]
            counts = np.bincount(owner[top], minlength=len(factors)).tolist()
        kept = [(c, r, k, u, s, vh, n) for (c, r, k, u, s, vh), n in zip(factors, counts)]
        kept = [f for f in kept if f[-1] > 0]
        new = sum(f[-1] for f in kept)
        preceding = A[i - 1].reshape(-1, Dl)
        left, right, labels, start = np.zeros((preceding.shape[0], new), dtype), np.zeros((new, d * Dr), dtype), [], 0
        for c, r, k, u, s, vh, n in kept:
            right[start:start + n, k] = vh[:n]
            left[:, start:start + n] = preceding[:, r] @ (u[:, :n] * s[:n])
            labels += [c] * n
            start += n
        A[i] = right.reshape(new, d, Dr)
        A[i - 1] = left.reshape(A[i - 1].shape[:2] + (new,))
        Q[i] = np.asarray(labels, int).reshape(-1, width)
    return A, tuple(Q)

# ---------------------------------------------------------------------------------------------
# Labels and spin rotations
# ---------------------------------------------------------------------------------------------


def _norm2(tensors) -> float:
    """<MPS|MPS>, contracted on JAX's default device. In the GPU jobs the host numpy's BLAS is FlexiBLAS's reference
    NETLIB (~8 GFLOP/s), where this O(D^3) sweep took most of the ~15 min trial load at bond 2048 and more than 1.5 h
    at bond 4096 (jobs 7392598-600 timed out in it). Complex tensors: the bra is conjugated."""
    if any(np.iscomplexobj(A) for A in tensors):
        return float(jnp.real(contract_real([np.conj(A) for A in tensors], tensors)))
    return float(contract_real(tensors, tensors))


def _valid_sz_labels(tensors, charges, nelec) -> bool:
    """True if charges are (N_up, N_dn) bond labels that every nonzero entry respects."""
    try:
        Q = [np.asarray(q, int) for q in charges]
    except (TypeError, ValueError):
        return False
    L = len(tensors)
    if len(Q) != L + 1 or any(q.ndim != 2 or q.shape[1] != 2 for q in Q):
        return False
    if any(len(Q[b]) != tensors[b].shape[0] for b in range(L)) or len(Q[L]) != 1:
        return False
    if not (np.all(Q[0] == 0) and np.array_equal(Q[L][0], np.asarray(nelec, int))):
        return False
    for s, A in enumerate(tensors):
        for p, delta in enumerate(PHYSICAL_CHARGE):
            consistent = np.all(Q[s][:, None, :] + delta == Q[s + 1][None, :, :], axis=-1)
            if np.any((A[:, p, :] != 0) & ~consistent):
                return False
    return True



def spin_rotation_unitary(R) -> np.ndarray:
    """Site operator of a real orthogonal spin rotation R in the local basis |0>,|up>,|dn>,|up dn>.

    Column sigma of R is the image of |sigma>: M[1:3, 1:3] = R. The doubly occupied state
    c+_up c+_dn|0> picks up det(R). The many-body rotation of a determinant with spin
    orbitals C (rows 0..L-1 spin up, L..2L-1 spin down) is the determinant of kron(R, I_L) @ C,
    i.e. GhfTrial(kron(R, I_L) @ block_diag(Ca, Cb)) for an unrestricted one.
    """
    R = np.asarray(R, dtype=float)
    if R.shape != (2, 2) or not np.allclose(R @ R.T, np.eye(2), atol=1.0e-12, rtol=0.0):
        raise ValueError("R must be a real orthogonal 2x2 matrix")
    M = np.zeros((4, 4))
    M[0, 0] = 1.0
    M[1:3, 1:3] = R
    M[3, 3] = np.linalg.det(R)
    return M


def rotate_spin(tensors, R):
    """Apply the spin rotation R on every site: A'[a, p, b] = sum_s M[p, s] A[a, s, b].

    The result conserves the total particle number but in general not N_up and N_dn: make_mps_trial uses it as it
    is, with particle-number labels, and trot.trial.mps_rotation.rotate_mps_trial rotates a trial straight into
    one (N_up, N_dn) sector. Note that
    np.einsum('ijk,jl', A, M) applies M^T instead (wrong unless M is symmetric), and that a
    4x4 matrix without the det(R) entry on |up dn> is not a fermionic spin rotation.
    """
    M = spin_rotation_unitary(R)
    as_array = lambda A: np.asarray(A) if np.iscomplexobj(A) else np.asarray(A, dtype=float)  # complex trials stay so
    return [np.einsum("ps,asb->apb", M, as_array(A)) for A in tensors]


def spin_rotation_y(beta_deg) -> np.ndarray:
    """R for rotate_spin of exp(-i beta S^y): |up> -> cos(beta/2)|up> + sin(beta/2)|dn> (beta in degrees).

    Projected onto an S_z sector, a rotation by beta multiplies the spin-S part of an S_z = 0 state by
    P_S(cos beta): beta = 90 removes every odd total spin (trot/gmps/notes/spin_projection.tex).
    """
    b = np.deg2rad(float(beta_deg)) / 2.0
    return np.array([[np.cos(b), -np.sin(b)], [np.sin(b), np.cos(b)]])



# ---------------------------------------------------------------------------------------------
# The trial
# ---------------------------------------------------------------------------------------------


def _hashable_charges(charges) -> tuple:
    return tuple(tuple(tuple(row) for row in label_array(q).tolist()) for q in charges)


@tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class MpsTrial:
    """Charge-labelled d=4 MPS trial (trial_data for MPS-CPMC).

    tensors: L site tensors (D_left, 4, D_right), local index n_up + 2*n_dn, normalised (all sectors together); host
      numpy arrays from make_mps_trial (the contexts gather their device blocks from them). Real, or complex (all
      sites complex128): a complex trial (e.g. of a Hamiltonian with Peierls phases) enters every contraction as its
      bra conj(T) (conj_sites), and the walkers are then complex (trot.prop.mps_cpmc).
    rdm1: (2, L, L) spin-diagonal blocks of the trial's 1-RDM (before any projection for a rotated trial) in trot's
      convention P_s[i, j] = <c+_j,s c_i,s> (C C^dagger for a determinant; = <c+_i,s c_j,s> when real); trot starts
      walkers from its natural orbitals.
    charges: static aux, L+1 bond labels: tuples of (N_up, N_dn) pairs for a trial in the walkers' sector, of
      particle numbers (N,) for a trial without a definite (N_up, N_dn), used as it is.
    nelec: static aux, the walkers' (N_up, N_dn).
    sector_weight: static aux, <P T|P T>/<T|T> of the walkers' sector when known: 1.0 for (N_up, N_dn) input, the
      kept weight for rotate_mps_trial, None for a trial used as it is (overlaps are then sqrt(sector_weight) times
      those of the projected trial, local energies the same).
    """

    tensors: tuple
    rdm1: Any
    charges: tuple
    nelec: tuple
    sector_weight: float | None = 1.0

    @property
    def norb(self) -> int:
        return len(self.tensors)

    @property
    def is_complex(self) -> bool:
        """True for complex tensors (read off the dtype, so also on traced trial data)."""
        return bool(any(jnp.iscomplexobj(A) for A in self.tensors))

    @property
    def bond_dims(self) -> tuple[int, ...]:
        return tuple(len(q) for q in self.charges)

    @property
    def label_width(self) -> int:
        """2 for (N_up, N_dn) labels, 1 for particle-number labels."""
        return len(self.charges[0][0])

    def charge_arrays(self) -> tuple[np.ndarray, ...]:
        return tuple(np.asarray(q, int).reshape(-1, self.label_width) for q in self.charges)

    def tree_flatten(self):
        return (tuple(self.tensors), self.rdm1), (self.charges, self.nelec, self.sector_weight)

    @classmethod
    def tree_unflatten(cls, aux, children):
        tensors, rdm1 = children
        charges, nelec, sector_weight = aux
        return cls(tensors=tuple(tensors), rdm1=rdm1, charges=charges, nelec=nelec, sector_weight=sector_weight)


def conj_sites(sites) -> tuple:
    """The bra of MPS sites: their complex conjugates (dense arrays, NumPy or JAX also traced, or block-form dicts
    {(left label, p, right label): block}); real sites are returned as they are, not copied. The engine contracts
    bilinearly (sum fixed * walker), so the trial and H|trial> enter it as conj(T) and conj(H T)."""
    out = []
    for A in sites:
        if isinstance(A, dict):
            out.append({k: np.conj(v) for k, v in A.items()} if any(np.iscomplexobj(v) for v in A.values()) else A)
        elif jnp.iscomplexobj(A):
            out.append(jnp.conj(A) if isinstance(A, jax.Array) else np.conj(A))
        else:
            out.append(A)
    return tuple(out)


def _real_tensors(tensors) -> list[np.ndarray]:
    """The trial's site tensors as float64 arrays, or complex128 for all of them when any is complex (the name is
    historical: complex trials are allowed)."""
    complex_trial = any(np.iscomplexobj(A) for A in tensors)
    out = []
    for i, A in enumerate(tensors):
        A = np.asarray(A, dtype=complex if complex_trial else float)
        if A.ndim != 3 or A.shape[1] != 4:
            raise ValueError(f"site {i}: expected a (D_left, 4, D_right) tensor, got {A.shape}")
        out.append(A)
    if not out:
        raise ValueError("an MPS trial needs at least one site")
    if out[0].shape[0] != 1 or out[-1].shape[2] != 1:
        raise ValueError("the boundary bonds of an MPS trial must have dimension 1")
    for i in range(len(out) - 1):
        if out[i].shape[2] != out[i + 1].shape[0]:
            raise ValueError(
                f"bond {i + 1}: site {i} and site {i + 1} disagree on the bond dimension"
            )
    return out



def make_mps_trial(tensors, charges=None, *, nelec, rdm1=None) -> MpsTrial:
    """Build trial_data from a real or complex d=4 MPS; nothing is projected or truncated.

    tensors: L arrays (D_left, 4, D_right) in the local basis described in the module docstring; complex tensors
      (any site complex makes them all complex128) give a complex trial.
    charges: optional L+1 bond labels. (N_up, N_dn) labels that the tensors respect and that end at nelec are used
      as they are; otherwise (N_up, N_dn) labels are read off the nonzero entries, and when the MPS has no definite
      (N_up, N_dn) (a spin-rotated MPS), particle-number labels: the trial is then used as it is.
    nelec: (N_up, N_dn) of the walkers.
    rdm1: optional (2, L, L) in trot's convention (MpsTrial.rdm1; Hermitian, complex allowed); defaults to the
      transposed one_rdm of the tensors (rdm1_from_gamma).
    """
    _require_x64()
    if isinstance(charges, (tuple, list)) and len(charges) == 2:
        if all(isinstance(x, (int, np.integer)) for x in charges):
            raise TypeError(
                "make_mps_trial(tensors, charges=None, *, nelec, rdm1=None): pass nelec by keyword"
            )
    A = _real_tensors(tensors)
    nup, ndn = (int(x) for x in nelec)
    L = len(A)
    if not (0 <= nup <= L and 0 <= ndn <= L):
        raise ValueError(f"{(nup, ndn)} is not a sector of {L} sites")
    if rdm1 is None:
        rdm1 = rdm1_from_gamma(*one_rdm(A))
    else:
        rdm1 = np.asarray(rdm1)
        rdm1 = rdm1 if np.iscomplexobj(rdm1) else rdm1.astype(float)
        if rdm1.shape != (2, L, L):
            raise ValueError(f"rdm1 must have shape (2, {L}, {L}), got {rdm1.shape}")
        if np.iscomplexobj(rdm1) and not np.allclose(rdm1, np.conj(np.swapaxes(rdm1, 1, 2)), atol=1.0e-10):
            raise ValueError("rdm1 must be Hermitian")
    norm2 = _norm2(A)
    if not norm2 > 0.0:
        raise ValueError("the trial MPS has zero norm")
    if abs(norm2 - 1.0) > 1.0e-12:
        A = [A[0] / np.sqrt(norm2)] + A[1:]
    if charges is not None and _valid_sz_labels(A, charges, (nup, ndn)):
        labels, weight = tuple(label_array(q) for q in charges), 1.0
    else:
        labels, weight = sz_labels(A), 1.0
        if labels is not None and tuple(labels[-1][0]) != (nup, ndn):
            raise ValueError(
                f"the trial has (N_up, N_dn) = {tuple(int(x) for x in labels[-1][0])} and the walkers {(nup, ndn)}: "
                "their overlaps vanish (rotate it with trot.trial.mps_rotation.rotate_mps_trial)"
            )
        if labels is None:
            labels, weight = number_labels(A), None
            if labels is None:
                raise ValueError("the MPS mixes particle numbers at some bond, so it has no labels to block on")
            if int(labels[-1][0, 0]) != nup + ndn:
                raise ValueError(f"the trial has N = {int(labels[-1][0, 0])} and the walkers {nup + ndn}")
    return MpsTrial(  # the tensors stay on the host: no kernel reads them on the device (7.7 GB at chi_T 2048 there)
        tensors=tuple(A),
        rdm1=jnp.asarray(rdm1),
        charges=_hashable_charges(labels),
        nelec=(nup, ndn),
        sector_weight=weight,
    )


def mps_trial_from_sd(Ca, Cb, *, rdm1=None, mode="maximal") -> MpsTrial:
    """Unrestricted Slater determinant SD(Ca, Cb) as an MPS trial, converted exactly.

    The default rdm1 is the pair of projectors onto the column spaces (after QR), which is what
    trot's UhfTrial/GhfTrial report for orthonormal orbitals (Q Q^dagger). Pass rdm1 explicitly (e.g.
    ghf_trial_ops.get_rdm1(ghf_trial)) to reproduce another trial's walker start bit for bit. Complex orbitals give a
    complex trial (the MPS of SD(Ca, Cb) up to its normalisation; the phase of the prefactor is dropped).
    """
    complex_sd = np.iscomplexobj(Ca) or np.iscomplexobj(Cb)
    dtype = complex if complex_sd else float
    Ca, Cb = np.asarray(Ca, dtype=dtype), np.asarray(Cb, dtype=dtype)
    gmps = sd_to_gmps(Ca, Cb, chi=None, cutoff=0.0, mode=mode)
    if rdm1 is None:
        Qa, Qb = np.linalg.qr(Ca)[0], np.linalg.qr(Cb)[0]
        rdm1 = np.stack([Qa @ Qa.conj().T, Qb @ Qb.conj().T])
    return make_mps_trial(
        [np.asarray(t) for t in gmps.tensors],
        gmps.charges,
        nelec=(Ca.shape[1], Cb.shape[1]),
        rdm1=rdm1,
    )


def mps_trial_from_pyblock3(mps, *, nelec=None, rdm1=None) -> MpsTrial:
    """A pyblock3 SZ MPS (e.g. a DMRG ground state) as an MPS trial."""
    from trot.gmps.utils import densify

    dense = densify(mps)
    if nelec is None:
        nelec = tuple(int(x) for x in np.asarray(dense.charges[-1])[0])
    return make_mps_trial(dense.tensors, dense.charges, nelec=nelec, rdm1=rdm1)


def as_mps_trial(x, *, nelec=None) -> MpsTrial:
    """Accept an MpsTrial, a pyblock3 MPS, a Gmps/DenseMps-like object or (tensors, charges).

    Only MpsTrial is checked with isinstance. The rest is duck-typed, so objects created by a
    second (bare-imported) copy of trot/gmps/utils.py are accepted too.
    """
    if isinstance(x, MpsTrial):
        if nelec is not None and tuple(int(v) for v in nelec) != x.nelec:
            raise ValueError(f"trial has nelec {x.nelec}, the walkers have {tuple(nelec)}")
        return x
    pyblock3_mps = sys.modules.get("pyblock3.algebra.mps")
    if pyblock3_mps is not None and isinstance(x, pyblock3_mps.MPS):
        return mps_trial_from_pyblock3(x, nelec=nelec)
    if hasattr(x, "tensors") and hasattr(x, "charges"):
        tensors, charges = x.tensors, x.charges
    elif isinstance(x, (tuple, list)) and len(x) == 2:
        tensors, charges = x
    else:
        raise TypeError(
            "trial must be an MpsTrial, a pyblock3 MPS, a Gmps/DenseMps or (tensors, charges)"
        )
    if nelec is None:
        last = np.asarray(charges[-1])
        if last.shape != (1, 2):
            raise ValueError("nelec is needed when the bond labels are not (N_up, N_dn) labels")
        nelec = tuple(int(v) for v in last[0])
    return make_mps_trial([np.asarray(t) for t in tensors], charges, nelec=nelec)


def get_rdm1(trial_data: MpsTrial) -> jax.Array:
    return trial_data.rdm1


# ---------------------------------------------------------------------------------------------
# Walker plan: the static layout shared by every walker
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class MpsWalkerPlan:
    """Static walker-to-MPS layout, frozen on one reference determinant.

    orbital_plans and bond_plans fix the gate circuit and the kept count of every charge block
    for each spin channel (trot.gmps.utils.make_orbital_plan / plan_bonds). channel_charges and
    walker_charges are the resulting static bond labels. sector_buckets and walker_qr set how the
    batched engine factors the sector blocks and orthonormalises the walkers (QmcParamsMps). Lives
    in the ops closures (never a jit argument). caches holds the plan's engine (trot.gmps.engine:
    converter, layouts, kernels, jitted functions); it is freed with the plan.
    """

    orbital_plans: tuple
    bond_plans: tuple
    channel_charges: tuple
    walker_charges: tuple
    reference: tuple
    nelec: tuple
    norb: int
    sector_buckets: tuple = ()
    walker_qr: str = "auto"
    caches: dict = field(default_factory=dict, compare=False, repr=False)
    dense: Any = None  # a trot.gmps.dense_conversion.DenseSpec: walkers at fixed bond, no sectors (make_dense_walker_plan)


def rhf_orbitals(ham_data, nelec):
    """Lowest eigenvectors of h1 for each spin: the free-fermion determinant (complex for a complex h1; per spin for
    a (2, L, L) h1)."""
    h1 = np.asarray(ham_data.h1)
    h1 = h1 if np.iscomplexobj(h1) else h1.astype(float)
    if h1.ndim == 3:
        return np.linalg.eigh(h1[0])[1][:, : nelec[0]].copy(), np.linalg.eigh(h1[1])[1][:, : nelec[1]].copy()
    _, orbitals = np.linalg.eigh(h1)
    return orbitals[:, : nelec[0]].copy(), orbitals[:, : nelec[1]].copy()


def _reference_arrays(Ra, Rb):
    """The reference determinant as float64 arrays, or complex128 when either is complex."""
    dtype = complex if (np.iscomplexobj(Ra) or np.iscomplexobj(Rb)) else float
    return np.asarray(Ra, dtype=dtype), np.asarray(Rb, dtype=dtype)


def make_walker_plan_from_reference(
    Ra,
    Rb,
    *,
    orbital_plan="adaptive",
    occupation_tolerance=1.0e-10,
    walker_channel_chi=None,
    walker_cutoff=0.0,
    sector_buckets=(),
    walker_qr="auto",
) -> MpsWalkerPlan:
    """Freeze the gate circuit and the per-sector kept counts on the determinant (Ra, Rb)."""
    Ra, Rb = _reference_arrays(Ra, Rb)
    if Ra.shape[1] == 0 or Rb.shape[1] == 0:
        raise ValueError("MPS walkers need at least one electron of each spin")
    plan_a = make_orbital_plan(Ra, orbital_plan, occupation_tolerance)
    plan_b = make_orbital_plan(Rb, orbital_plan, occupation_tolerance)
    bond_a = bond_b = None
    if walker_channel_chi is not None or walker_cutoff:
        bond_a = plan_bonds(Ra, plan_a, walker_channel_chi, walker_cutoff)
        bond_b = plan_bonds(Rb, plan_b, walker_channel_chi, walker_cutoff)
    return make_walker_plan_from_plans(Ra, Rb, (plan_a, plan_b), (bond_a, bond_b), sector_buckets=sector_buckets,
                                       walker_qr=walker_qr)


def make_walker_plan_from_plans(Ra, Rb, orbital_plans, bond_plans, *, sector_buckets=(), walker_qr="auto"
                                ) -> MpsWalkerPlan:
    """A walker plan from given orbital plans and bond plans (per spin; bond plans None for no truncation), e.g. bond
    plans whose kept counts were trained on walkers (trot.gmps.utils.plan_bonds(..., counts=...)) rather than taken
    from the reference's own top chi. (Ra, Rb) is the reference the orbital plans were frozen on."""
    engine.resolve_walker_qr(walker_qr)  # validates
    buckets = tuple(int(b) for b in sector_buckets)
    if any(b < 1 for b in buckets) or list(buckets) != sorted(set(buckets)):
        raise ValueError(f"sector_buckets must be increasing positive sizes, got {sector_buckets!r}")
    Ra, Rb = _reference_arrays(Ra, Rb)
    (plan_a, plan_b), (bond_a, bond_b) = orbital_plans, bond_plans
    # the walker labels are those of the compiled conversion circuit (host bookkeeping, no numerics); the circuit is
    # what the plan's engine runs, so it goes into the plan's cache
    converter = engine.make_converter(plan_a, plan_b, bond_a, bond_b, spin_batch=True, buckets=buckets or None)
    qa_charge, qb_charge = converter.charges
    plan = MpsWalkerPlan(
        orbital_plans=(plan_a, plan_b),
        bond_plans=(bond_a, bond_b),
        channel_charges=(tuple(qa_charge), tuple(qb_charge)),
        walker_charges=combined_charges(qa_charge, qb_charge),
        reference=(Ra, Rb),
        nelec=(Ra.shape[1], Rb.shape[1]),
        norb=Ra.shape[0],
        sector_buckets=buckets,
        walker_qr=walker_qr,
    )
    plan.caches["converter"] = converter
    return plan


def make_dense_walker_plan(Ra, Rb, orbital_plans, spec, *, sector_buckets=(), walker_qr="auto") -> MpsWalkerPlan:
    """A walker plan with dense walker legs (trot.gmps.dense_engine): only the gate circuit is frozen, on the reference
    (Ra, Rb); the walkers' bonds have the fixed size spec.chi (a DenseSpec) and no frozen sectors, so there are no bond
    plans and no static labels. It propagates only: measure with a sector plan (measurement_plan, which takes this
    plan's sector_buckets)."""
    engine.resolve_walker_qr(walker_qr)  # validates
    Ra, Rb = _reference_arrays(Ra, Rb)
    if spec.chi < 1:
        raise ValueError("the dense bond must be positive")
    return MpsWalkerPlan(
        orbital_plans=tuple(orbital_plans),
        bond_plans=(None, None),
        channel_charges=(),
        walker_charges=(),
        reference=(Ra, Rb),
        nelec=(Ra.shape[1], Rb.shape[1]),
        norb=Ra.shape[0],
        sector_buckets=tuple(int(b) for b in sector_buckets),
        walker_qr=walker_qr,
        dense=spec,
    )


def measurement_plan(plan: MpsWalkerPlan, chi) -> MpsWalkerPlan:
    """The walker plan of the measurements (QmcParamsMps.measure_channel_chi): plan's reference and orbital plans (the
    same gates, so the same angles for every walker) with the kept counts frozen on the reference at bond chi, cached
    on plan."""
    key = ("measurement_plan", int(chi))
    measure = plan.caches.get(key)
    if measure is None:
        (Ra, Rb), orbital_plans = plan.reference, plan.orbital_plans
        bonds = tuple(plan_bonds(R, p, int(chi)) for R, p in zip((Ra, Rb), orbital_plans))
        measure = make_walker_plan_from_plans(Ra, Rb, orbital_plans, bonds, sector_buckets=plan.sector_buckets,
                                              walker_qr=plan.walker_qr)
        plan.caches[key] = measure
    return measure


def dense_measurement_plan(plan: MpsWalkerPlan, chi, params) -> MpsWalkerPlan:
    """The walker plan of an MPO energy (QmcParamsMps.energy_kernel "mpo"): plan's reference and orbital plans with dense
    walker legs of bond chi (each walker keeping its own states), settings from params (dense_move, dense_charge_gap,
    dense_snap, dense_eigh), cached on plan. The MPO kernel contracts H on the fly, so no H|trial> exists for it."""
    eigh = getattr(params, "dense_eigh", "default")
    key = ("dense_measurement_plan", int(chi), params.dense_move, params.dense_charge_gap, params.dense_snap, eigh)
    measure = plan.caches.get(key)
    if measure is None:
        (Ra, Rb), orbital_plans = plan.reference, plan.orbital_plans
        spec = DenseSpec(int(chi), params.dense_move, params.dense_charge_gap, snap=bool(params.dense_snap),
                         eigh=eigh)
        measure = make_dense_walker_plan(Ra, Rb, orbital_plans, spec, sector_buckets=plan.sector_buckets,
                                         walker_qr=plan.walker_qr)
        plan.caches[key] = measure
    return measure


def make_walker_plan(ham_data, trial: MpsTrial, sys_, params) -> MpsWalkerPlan:
    """The walker plan for a run: reference determinant chosen by params.plan_reference.

    "natural": the most occupied natural orbitals of trial.rdm1;
    "rhf": the lowest eigenvectors of ham_data.h1.
    Settings come from QmcParamsMps (orbital_plan, occupation_tolerance, walker_channel_chi,
    walker_cutoff, sector_buckets, walker_qr).
    """
    _require_x64()
    if not isinstance(trial, MpsTrial):
        raise TypeError("trial must be an MpsTrial (see make_mps_trial / as_mps_trial)")
    if sys_.walker_kind != "unrestricted":
        raise ValueError("MPS-CPMC needs walker_kind='unrestricted'")
    nelec = (int(sys_.nelec[0]), int(sys_.nelec[1]))
    if trial.nelec != nelec or trial.norb != sys_.norb:
        raise ValueError(
            f"trial (norb={trial.norb}, nelec={trial.nelec}) does not match the system "
            f"(norb={sys_.norb}, nelec={nelec})"
        )
    if params.plan_reference == "natural":
        rdm1 = np.asarray(trial.rdm1)
        Ra = natural_orbitals(rdm1[0], nelec[0])[0]
        Rb = natural_orbitals(rdm1[1], nelec[1])[0]
    elif params.plan_reference == "rhf":
        Ra, Rb = rhf_orbitals(ham_data, nelec)
    else:
        raise ValueError(
            f"plan_reference must be 'natural' or 'rhf', got {params.plan_reference!r}"
        )
    if getattr(params, "walker_conversion", "sector") == "dense":
        if needs_complex_walkers(ham_data, trial):
            raise NotImplementedError("the dense walker conversion (trot.gmps.dense_engine, its cuBLAS/Triton kernels "
                                      "and sector_svd) is real-only: complex trials or h1 need walker_conversion="
                                      "'sector'")
        if params.walker_channel_chi is None:
            raise ValueError("a dense walker plan needs walker_channel_chi (its bond)")
        plans = tuple(make_orbital_plan(R, params.orbital_plan, params.occupation_tolerance) for R in (Ra, Rb))
        spec = DenseSpec(int(params.walker_channel_chi), params.dense_move, params.dense_charge_gap,
                         snap=bool(getattr(params, "dense_snap", True)), eigh=getattr(params, "dense_eigh", "default"))
        return make_dense_walker_plan(Ra, Rb, plans, spec, sector_buckets=getattr(params, "sector_buckets", ()),
                                      walker_qr=getattr(params, "walker_qr", "auto"))
    return make_walker_plan_from_reference(
        Ra,
        Rb,
        orbital_plan=params.orbital_plan,
        occupation_tolerance=params.occupation_tolerance,
        walker_channel_chi=params.walker_channel_chi,
        walker_cutoff=params.walker_cutoff,
        sector_buckets=getattr(params, "sector_buckets", ()),
        walker_qr=getattr(params, "walker_qr", "auto"),
    )


# ---------------------------------------------------------------------------------------------
# The overlap and the trial ops
# ---------------------------------------------------------------------------------------------


def check_trial(trial, plan: MpsWalkerPlan) -> None:
    if not isinstance(trial, MpsTrial):
        raise TypeError(f"MPS-CPMC trial_data must be an MpsTrial, got {type(trial).__name__}")
    if tuple(trial.nelec) != tuple(plan.nelec) or trial.norb != plan.norb:
        raise ValueError(
            f"trial (norb={trial.norb}, nelec={trial.nelec}) does not match the walker plan "
            f"(norb={plan.norb}, nelec={tuple(plan.nelec)})"
        )


def check_walker(walker) -> None:
    for c in walker:
        dtype = jnp.result_type(c)
        if not (jnp.issubdtype(dtype, jnp.floating) or jnp.issubdtype(dtype, jnp.complexfloating)):
            raise TypeError(
                "MPS-CPMC walkers must be floating-point arrays: real (init_prop_state applies jnp.real for a real "
                "h1 and trial) or complex (complex h1 or trial)"
            )


def needs_complex_walkers(ham_data, trial) -> bool:
    """Complex walkers and overlaps for a complex h1 or a complex trial (the phaseless constraint of
    trot.gmps.engine.constrain_ratio); real ones otherwise, as before."""
    return bool(jnp.iscomplexobj(ham_data.h1)) or bool(getattr(trial, "is_complex", False))


def mps_overlap(walker, trial: MpsTrial, plan: MpsWalkerPlan):
    """<trial|walker> for one SD walker, a float64 scalar (complex128 for a complex trial or walker): the plan's
    engine with the trial's bra blocks gathered from conj(trial.tensors)."""
    # check_trial(trial, plan)
    # check_walker(walker)
    kernels = engine.kernels_for(plan, trial.charges, energy=None)
    data = engine.DeviceData(engine.plan_blocks(conj_sites(trial.tensors), kernels.overlap_plan), (), (), None, None)
    return kernels.overlap_one(walker[0], walker[1], data)


def mps_overlap_fn(plan: MpsWalkerPlan):
    """The jitted overlap of a plan, shared by its trial and measurement ops."""
    fn = plan.caches.get("overlap")
    if fn is None:
        fn = jax.jit(lambda walker, trial_data: mps_overlap(walker, trial_data, plan))
        plan.caches["overlap"] = fn
    return fn


def make_mps_trial_ops(plan: MpsWalkerPlan) -> TrialOps:
    """TrialOps for an MpsTrial: overlap and rdm1. CPMC updates live in the prop step (trot.prop.mps_cpmc)."""
    return TrialOps(overlap=mps_overlap_fn(plan), get_rdm1=get_rdm1)
