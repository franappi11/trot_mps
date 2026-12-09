"""NumPy tools of the trial study (notes/trial_fidelity_and_symmetry.md Section 11) against Fock space
(tests/helpers/complex_fock.py):

1. hofstadter/ring_translation.py: the block-sparse ring transfer gives <psi|T_y^m|psi> / <psi|psi> of a random state
   on YC3 x 2 and YC4 x 2 cylinders (T_y the fermionic translation of every ring), and the K_y weights;
2. hofstadter/population_refit.py: the refit of a small-bond trial to a "population" state Psi at a cut (from the
   mixed cut matrix M = <TL TR|Psi> / <T|Psi> of trot.gmps.entanglement) is the projection of Psi onto the trial's
   left and right states there, P_c Psi / <T|Psi>, with the Schmidt spectrum of that state; Psi = T changes nothing;
3. population_refit.py's command line on a run file made of such an M: its tables, es files and refit trial.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import complex_fock as cf
from trot.gmps import entanglement as ent
from trot.gmps.trial_files import read_trial_file, save_trial_file
from trot.ham.flux_lattices import triangular_flux_cylinder

HOFSTADTER = Path(__file__).resolve().parent.parent / "trot" / "gmps" / "hofstadter"
PHYSICAL = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HOFSTADTER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rt = _load("ring_translation")
pr = _load("population_refit")
ess = _load("es_symmetry")


def _translate(vector, L, site_map):
    """c+_{i,s} -> c+_{site_map(i),s} on a Fock vector (as tests/test_complex_mps.py's _translate)."""
    out = np.zeros_like(vector)
    occupation = cf.occupations(L)
    for index in np.flatnonzero(np.abs(vector) > 0):
        v = cf.vacuum(L)
        for m in reversed(np.flatnonzero(occupation[index])):
            site, s = divmod(int(m), 2)
            v = cf.cdag(L, site_map(site), s) @ v
        out += vector[index] * v
    return out


@pytest.mark.parametrize("Lx, Ly", [(2, 3), (2, 4)])
def test_ring_translation_overlaps_match_the_fock_space(Lx, Ly):
    L = Lx * Ly
    nelec = (L // 2, L // 2)
    vector = cf.random_sector_state(L, *nelec, np.random.default_rng(Ly))
    tensors, charges = cf.exact_mps(vector, L, *nelec)
    tensors[0] = 1.7 * tensors[0]  # an unnormalised MPS: the overlaps are divided by <psi|psi>
    c, norm = rt.translation_overlaps_blocks(rt.dense_to_blocks(tensors, charges), Lx, Ly)
    assert norm == pytest.approx(1.7**2, rel=1e-10)
    shift = lambda site: (site // Ly) * Ly + (site % Ly + 1) % Ly  # noqa: E731
    powers = [vector]
    for _ in range(Ly - 1):
        powers.append(_translate(powers[-1], L, shift))
    np.testing.assert_allclose(c, [np.vdot(vector, p) for p in powers], atol=1e-10)
    w = rt.momentum_weights(c)
    assert w.sum() == pytest.approx(1.0, abs=1e-12) and w.min() > -1e-12
    for K in range(Ly):
        P = sum(np.exp(-2j * np.pi * K * m / Ly) * powers[m] for m in range(Ly)) / Ly
        assert w[K] == pytest.approx(np.real(np.vdot(vector, P)), abs=1e-10)
    assert rt.translation_overlap_text(c, Ly).startswith("translation overlaps")
    # a K = 1 eigenstate: every overlap on the unit circle
    symmetric = sum(np.exp(-2j * np.pi * m / Ly) * powers[m] for m in range(Ly))
    symmetric /= np.linalg.norm(symmetric)
    c_sym, _ = rt.translation_overlaps_blocks(rt.dense_to_blocks(*cf.exact_mps(symmetric, L, *nelec)), Lx, Ly)
    np.testing.assert_allclose(c_sym, np.exp(2j * np.pi * np.arange(Ly) / Ly), atol=1e-10)


def _small_mps(vector, L, nup, ndn, keep):
    """A charge-labelled MPS of bond <= keep per (N_up, N_dn) label: complex_fock.exact_mps's sweep keeping only the
    `keep` largest singular values of every sector (a state close to, not equal to, vector)."""
    M = np.asarray(vector, dtype=complex).reshape(1, -1)
    left_labels = np.zeros((1, 2), dtype=int)
    tensors, charges = [], [left_labels]
    for _ in range(L - 1):
        D = M.shape[0]
        R = M.reshape(D * 4, -1)
        row_labels = (left_labels[:, None, :] + PHYSICAL[None]).reshape(-1, 2)
        columns, labels, remainder = [], [], []
        for label in sorted(set(map(tuple, row_labels.tolist()))):
            rows = np.flatnonzero(np.all(row_labels == label, axis=1))
            u, sv, vh = np.linalg.svd(R[rows], full_matrices=False)
            for k in np.flatnonzero(sv > 1e-12)[:keep]:
                column = np.zeros(D * 4, dtype=complex)
                column[rows] = u[:, k]
                columns.append(column)
                labels.append(label)
                remainder.append(sv[k] * vh[k])
        tensors.append(np.stack(columns, axis=1).reshape(D, 4, -1))
        left_labels = np.asarray(labels, dtype=int)
        charges.append(left_labels)
        M = np.stack(remainder)
    last = M.reshape(M.shape[0], 4, 1).copy()
    allowed = np.all(left_labels[:, None, :] + PHYSICAL[None] == np.array([nup, ndn]), axis=-1)
    last[~allowed] = 0.0
    tensors.append(last)
    charges.append(np.array([[nup, ndn]]))
    return tensors, tuple(charges)


def _half_vectors(tensors, c):
    """TL_t (4^c each) and TR_t (4^(L-c) each) of an MPS across bond c, as (D, 4^c) and (D, 4^(L-c)) arrays."""
    left = np.ones((1, 1), dtype=complex)
    for A in tensors[:c]:
        left = np.einsum("xa,apb->xpb", left, A).reshape(-1, A.shape[2])
    right = np.ones((1, 1), dtype=complex)
    for A in reversed(tensors[c:]):
        right = np.einsum("apb,by->apy", A, right).reshape(A.shape[0], -1)
    return left.T, right


def _setup(seed=3):
    Lx, Ly = 2, 3
    L, nelec, c = Lx * Ly, (3, 3), 3
    rng = np.random.default_rng(seed)
    trial_tensors, charges = _small_mps(cf.random_sector_state(L, *nelec, rng), L, *nelec, keep=2)
    T = cf.mps_vector(trial_tensors)
    trial_tensors[0] = trial_tensors[0] / np.linalg.norm(T)  # <T|T> = 1, as the run's trial
    T = T / np.linalg.norm(T)
    psi = 0.8 * T + 0.6 * cf.random_sector_state(L, *nelec, rng)  # a "population" near the trial
    psi_tensors, _ = cf.exact_mps(psi, L, *nelec)
    M = ent.mixed_cut_matrix_dense(psi_tensors, trial_tensors, c)
    index = ent.sector_index(charges[c])
    mixed = {label: M[np.ix_(idx, idx)] for label, idx in index.items()}
    off = M.copy()
    for idx in index.values():
        off[np.ix_(idx, idx)] = 0.0
    assert np.abs(off).max() < 1e-12  # block diagonal in the bond label
    TL, TR = _half_vectors(trial_tensors, c)
    B = np.stack([np.kron(TL[a], TR[b]) for a in range(len(TL)) for b in range(len(TR))], axis=1)
    projected = B @ np.linalg.lstsq(B, psi, rcond=None)[0]
    return dict(L=L, Lx=Lx, Ly=Ly, nelec=nelec, c=c, tensors=trial_tensors, charges=charges, T=T, psi=psi,
                mixed=mixed, M=M, target=projected / np.vdot(T, psi))


def test_refit_is_the_projection_of_the_population():
    s = _setup()
    c = s["c"]
    grams, norm = ent.cut_grams(s["tensors"], s["charges"], [c])
    assert norm == pytest.approx(1.0, abs=1e-12)
    pieces = pr.refit_cut(grams[c], s["mixed"], norm)
    new = pr.insert_bond_matrices(s["tensors"], s["charges"], {c: {k: pr.bond_matrix(p) for k, p in pieces.items()}})
    got = cf.mps_vector(new)
    np.testing.assert_allclose(got, s["target"], atol=1e-10)  # P_c Psi / <T|Psi>
    assert abs(np.vdot(s["T"], got)) == pytest.approx(1.0, abs=1e-10)
    target = s["target"]
    assert pr.move(pieces, norm) == pytest.approx(1.0 / np.linalg.norm(target), abs=1e-10)
    occ = cf.occupations(s["L"])
    left_up, left_dn = occ[:, 0:2 * c:2].sum(axis=1), occ[:, 1:2 * c:2].sum(axis=1)
    for kind, vector in (("refit", target), ("trial", s["T"])):
        labels, values = pr.spectrum(pieces, kind)
        values = values / values.sum()
        psi_mat = (vector / np.linalg.norm(vector)).reshape(4**c, -1)
        rows_of = {}
        for i in range(4**c):
            rows_of.setdefault((int(left_up[i * 4 ** (s["L"] - c)]), int(left_dn[i * 4 ** (s["L"] - c)])), []).append(i)
        for label, rows in rows_of.items():
            sv2 = np.linalg.svd(psi_mat[rows], compute_uv=False) ** 2
            have = values[(labels[:, 0] == label[0]) & (labels[:, 1] == label[1])]
            np.testing.assert_allclose(np.sort(have[have > 1e-12]), np.sort(sv2[sv2 > 1e-12]), atol=1e-10)
    # the population equal to the trial: the bond matrix 1 / <T|T>, no move
    same = {label: GL @ GR.T / norm for label, (_, GL, GR) in grams[c].items()}
    pieces_t = pr.refit_cut(grams[c], same, norm)
    np.testing.assert_allclose(cf.mps_vector(pr.insert_bond_matrices(
        s["tensors"], s["charges"], {c: {k: pr.bond_matrix(p) for k, p in pieces_t.items()}})), s["T"], atol=1e-10)
    assert pr.move(pieces_t, norm) == pytest.approx(1.0, abs=1e-10)
    q = pr.quantities(*pr.spectrum(pieces, "refit"), n_left=c)
    assert 0 < q["top"] <= 1 and q["negative"] == 0.0


def test_population_refit_command_line(tmp_path):
    s = _setup(seed=5)
    c, L, Ly = s["c"], s["L"], s["Ly"]
    h1 = triangular_flux_cylinder(s["Lx"], Ly, t=1.0, flux=np.pi / 2, phi_up=0.0, phi_dn=0.0, gauge="divic")
    trial_path = save_trial_file(tmp_path / "trial.npz", s["tensors"], s["charges"], h1=h1, u=8.0, nelec=s["nelec"],
                                 meta=dict(Lx=s["Lx"], Ly=Ly))
    grams, norm = ent.cut_grams(s["tensors"], s["charges"], [c])
    labels = sorted(ent.sector_index(s["charges"][c]))
    sizes = [len(ent.sector_index(s["charges"][c])[k]) for k in labels]
    layouts = [(np.asarray(labels, int), np.asarray(sizes, int))]
    vector = np.concatenate([s["mixed"][k].ravel() for k in labels])
    n_blocks = 6
    blocks = np.stack([np.stack([vector.real, vector.imag])] * n_blocks)
    arrays = dict(names=np.asarray(["entanglement"]), n_equilibration=0, h1=h1, u=np.asarray(8.0), nelec=np.asarray(
        s["nelec"]), two_point_range=0, block_energies=np.zeros(n_blocks + 1), block_weights=np.ones(n_blocks + 1),
        block_entanglement=blocks, trial_file=str(trial_path))
    arrays.update(ent.pack([c], layouts, grams, norm))
    np.savez(tmp_path / "run_observables.npz", **arrays)
    # the reference: the exact spectrum of P_c Psi
    target = s["target"] / np.linalg.norm(s["target"])
    t_tensors, t_charges = cf.exact_mps(target, L, *s["nelec"])
    t_grams, t_norm = ent.cut_grams(t_tensors, t_charges, [c])
    np.savez(tmp_path / "es_ref.npz", **ent.es_arrays({c: ent.cut_spectra(t_grams[c], t_norm)}, "trial", Ly=Ly,
                                                      n_total=sum(s["nelec"]), n_sites=L, U=8.0, energy=0.0,
                                                      symm="ref"))
    out = tmp_path / "refit"
    new_trial = tmp_path / "trial_refit.npz"
    pr.main(["--observables", str(tmp_path / "run_observables.npz"), "--label", "fake", "--bin-size", "2",
             "--reference-es", str(tmp_path / "es_ref.npz"), "--out-dir", str(out), "--trial-out", str(new_trial)])
    data = read_trial_file(new_trial)
    got = cf.mps_vector(data["tensors"])
    assert abs(np.vdot(got, target)) / np.linalg.norm(got) == pytest.approx(1.0, abs=1e-10)
    assert data["meta"]["population_refit"]["cuts"] == [c] and data["rdm1"] is None
    rows = list(csv.DictReader(open(out / "refit_fake.csv")))
    refit = next(r for r in rows if r["kind"] == "refit")
    split = next(r for r in rows if r["kind"] == "refit_split")
    reference = next(r for r in rows if r["kind"] == "reference")
    assert float(refit["tv"]) == pytest.approx(0.0, abs=1e-10)
    assert float(refit["S"]) == pytest.approx(float(reference["S"]), abs=1e-10)
    assert float(split["S"]) == pytest.approx(float(refit["S"]), abs=1e-10)  # identical halves
    assert float(refit["dS"]) == pytest.approx(0.0, abs=1e-10)  # identical blocks: no jackknife spread
    summary = json.loads((out / "refit_fake.json").read_text())
    assert summary["cuts"][str(c)]["move"] == pytest.approx(1.0 / np.linalg.norm(s["target"]), abs=1e-10)
    es = ess.load_es(out / "es_fake_refit.npz")
    assert set(es["cuts"]) == {c // Ly}
