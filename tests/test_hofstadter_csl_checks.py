"""Independent algebra, estimator and workflow checks for all six CSL diagnostics.

Physics hypotheses are measured, not asserted. Tests assert conventions,
normalization, exact limits and fair comparison of simulation parameters.
"""
from itertools import product
import json

import numpy as np
import pytest
from scipy import linalg, sparse

from trot.gmps.hofstadter import csl_benchmark as cb
from trot.gmps.hofstadter import csl_audit as audit
from trot.ham.flux_lattices import triangular_flux_cylinder


@pytest.fixture
def model():
    space = cb.Sector(4)
    h1 = triangular_flux_cylinder(2, 2, phi_up=.27, gauge="divic")
    h = space.hamiltonian(h1, 8.)
    e0, ground = cb.ground_state(h)
    return space, h1, h, e0, ground


def test_sector_oracle_agrees_with_explicit_fermion_operators(model):
    # Different implementation: full-space creation operators and products.
    from tests.helpers import complex_fock as cf
    space, h1, h, _, _ = model
    idx = space.full_indices
    np.testing.assert_allclose(h.toarray(), cf.hamiltonian(h1, 8.)[idx][:, idx].toarray(), atol=1e-13)
    rng = np.random.default_rng(9)
    a, b = (np.linalg.qr(rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2)))[0] for _ in (0, 1))
    np.testing.assert_allclose(space.determinant(a, b), cf.sd_vector(a, b)[idx], atol=1e-13)
    np.testing.assert_allclose(space.determinant(np.stack([a, a]), np.stack([b, b])),
                               np.stack([cf.sd_vector(a, b)[idx]] * 2), atol=1e-13)
    z = .5 * (cf.number(4, 0, 0) - cf.number(4, 0, 1))
    zz = .5 * (cf.number(4, 1, 0) - cf.number(4, 1, 1))
    plus = cf.cdag(4, 0, 0) @ cf.c(4, 0, 1)
    minus = cf.cdag(4, 1, 1) @ cf.c(4, 1, 0)
    bond = z @ zz + .5 * (plus @ minus + (plus @ minus).conj().T)
    np.testing.assert_allclose(space.bond(0, 1).toarray(), bond[idx][:, idx].toarray(), atol=1e-13)


def test_1_mps_conversion_and_paired_phase_metrics(model):
    space, _, _, _, ground = model
    exact = cb.mps_vector(space, cb.sector_mps(space, ground)[0])
    np.testing.assert_allclose(exact, ground, atol=1e-12)
    cheap = cb.compress_vector(space, ground, 2)
    assert abs(np.vdot(ground, cheap)) < .999
    reference = np.array([[1, 1j], [1, -1], [0, 1]], complex)
    candidate = np.array([[2, 2j * np.exp(.1j)], [2, 2], [1, 1]], complex)
    metrics = cb.ratio_metrics(reference, candidate)
    assert metrics["valid"] == 2 and metrics["excluded"] == 1
    assert metrics["constraint_disagreements"] == 1
    assert metrics["phase_rms"] == pytest.approx(np.sqrt((.1 ** 2 + np.pi ** 2) / 2))
    # Constant trial normalization/gauge must cancel from ratio comparisons.
    assert cb.ratio_metrics(reference[:2], reference[:2] * (3 + 7j))["phase_rms"] < 1e-14
    assert cb.ratio_metrics(np.zeros((2, 2)), np.ones((2, 2)))["phase_rms"] is None


@pytest.mark.parametrize("channel", ["spin", "charge"])
def test_2_hs_identity_and_single_occupancy_cancellation(channel):
    rows = cb.hs_rows(15., .005, channel)
    diag = cb.local_diagonal(rows)
    # The charge decomposition's remaining density factor cancels only at fixed N=L.
    density_factor = np.exp(-.005 * 15 / 2 * (np.array([0, 1, 1, 2]) - 1)) if channel == "charge" else 1.
    np.testing.assert_allclose(diag.mean(axis=0) * density_factor, [1, 1, 1, np.exp(-.005 * 15)], atol=1e-14)
    if channel == "charge":
        np.testing.assert_allclose(diag[:, 1:3], 1., atol=1e-14)
    else:
        assert np.max(abs(diag[:, 1:3] - 1)) > .1


def test_2_singlet_walker_symmetry_and_exact_trial_energy(model):
    space, h1, h, e0, ground = model
    ops = dict(energy=h, **space.observables(2, 2))
    contaminated = {}
    for channel in ("spin", "charge"):
        result, pop, _ = cb.cp_run(space, h1, 8., ground, dict(ops, _channel=channel),
                                   dt=.01, walkers=8, steps=4, equil=0, block=2, seed=91)
        assert result["means"]["energy"] == pytest.approx(e0, abs=1e-11)
        contaminated[channel] = np.max(cb.restricted_s2(pop.up, pop.dn))
        assert result["counters"]["hs_events"] > 0
        assert result["counters"]["kinetic_events"] > 0
    assert contaminated["charge"] < 1e-12
    assert contaminated["spin"] > 1e-3


def test_3_internal_twist_projection_and_sw_dressing(model):
    space, h1, _, _, ground = model
    physical = h1.copy()
    result = cb.parton_checks(space, h1, 8., ground, 2, 2, [0., .3, np.pi / 2], 1.)
    np.testing.assert_array_equal(physical, h1)
    assert 0 < result["ground_single_occupancy_weight"] < 1
    for row in result["twists"]:
        if row["status"] != "ok":
            continue
        assert row["projected"]["energy"] == pytest.approx(0., abs=1e-12)
        assert row["projected"]["double"] == pytest.approx(0., abs=1e-12)
        assert 0 <= row["projected_spin_fidelity"] <= 1 + 1e-12
        assert row["sw_first_order"]["double"] > 0
        assert row["sw_first_order"]["energy"] < 0
    assert any(row["status"] == "ok" for row in result["twists"])


@pytest.mark.parametrize("ly,phi,symmetric", [(3, 0., False), (3, np.pi / 2, True),
                                              (4, 0., True), (4, np.pi / 2, False),
                                              (5, 0., False), (5, np.pi / 2, True)])
def test_4_boundary_flux_changes_eta_symmetry(ly, phi, symmetric):
    h1 = triangular_flux_cylinder(4, ly, phi_up=phi, gauge="divic")
    assert (cb.eta_residual(h1) < 1e-10) == symmetric


def test_5_release_interface_and_enumerated_free_step(model, monkeypatch):
    space, h1, h, _, ground = model
    trial = cb.compress_vector(space, ground, 4)
    _, pop, _ = cb.cp_run(space, h1, 8., trial, dict(energy=h), dt=.01,
                          walkers=1, steps=2, equil=0, block=1, seed=19)
    v = space.determinant(pop.up, pop.dn)
    # Importance sampling must be undone, including its complex phase.
    np.testing.assert_allclose(np.vdot(trial, cb.population_vector(space, trial, pop)), 1., atol=1e-12)
    fields = np.array(list(product((0, 1), repeat=space.n)))
    pop = cb.Population(np.repeat(pop.up, len(fields), axis=0), np.repeat(pop.dn, len(fields), axis=0),
                        np.ones(len(fields)))

    class EnumerateFields:
        def integers(self, low, high, size):
            assert size == fields.shape
            return fields

    monkeypatch.setattr(np.random, "default_rng", lambda seed: EnumerateFields())
    k = linalg.expm(-.01 * space.kinetic(h1).toarray() / 2)
    trotter = k @ np.diag(np.exp(-.01 * 8 * space.doublons)) @ k
    expected = trotter @ v[0]
    expected_e = np.vdot(trial, h @ expected) / np.vdot(trial, expected)
    for channel in ("spin", "charge"):
        rows = cb.release(space, h1, 8., trial, pop, [0., .01], .01, 7, channel)
        initial_e = np.vdot(trial, h @ v[0]) / np.vdot(trial, v[0])
        assert rows[0]["energy_real"] == pytest.approx(initial_e.real, abs=1e-11)
        assert rows[-1]["energy_real"] == pytest.approx(expected_e.real, abs=1e-11)
        assert rows[-1]["energy_imag"] == pytest.approx(expected_e.imag, abs=1e-11)
        assert 0 <= rows[-1]["average_phase"] <= 1 + 1e-12


def test_6_observable_hermiticity_chirality_and_fair_projection_times(model):
    space, h1, h, _, ground = model
    ops = dict(energy=h, **space.observables(2, 2))
    for operator in ops.values():
        np.testing.assert_allclose(operator.toarray(), operator.conj().T.toarray(), atol=1e-12)
    # SU(2) spin-1/2 algebra gives chi = i [Si.Sj,Sj.Sk].
    # Explicit Pauli tensors are an independent check of sign/orientation.
    from tests.helpers import complex_fock as cf
    spins = []
    for i in range(3):
        plus = cf.cdag(4, i, 0) @ cf.c(4, i, 1)
        minus = plus.conj().T
        spins.append([(plus + minus) / 2, (plus - minus) / (2j),
                      (cf.number(4, i, 0) - cf.number(4, i, 1)) / 2])
    chi = sparse.csr_matrix((4 ** 4, 4 ** 4), dtype=complex)
    for a, b, c, sign in ((0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1),
                           (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)):
        chi += sign * spins[0][a] @ spins[1][b] @ spins[2][c]
    a, b = space.bond(0, 1), space.bond(1, 2)
    np.testing.assert_allclose((1j * (a @ b - b @ a)).toarray(),
                               chi[space.full_indices][:, space.full_indices].toarray(), atol=1e-12)
    args = cb.parse_args(["--out", "/tmp/not-written", "--dt", ".01", "--steps", "4", "--equil", "2",
                          "--block", "2", "--walkers", "2", "--seeds", "1"])
    exact = {name: float(np.vdot(ground, op @ ground).real) for name, op in ops.items()}
    result = cb.controls(space, h1, 8., ground, ops, exact, args)
    assert result["equal_projection_times"]
    assert len(result["grid"]) == 4
    assert {(r["dt"], r["walkers"]) for r in result["grid"]} == {(.01, 2), (.01, 4), (.005, 2), (.005, 4)}
    for row in result["deterministic_estimator_bias"].values():
        assert row["pure_projected"] == pytest.approx(row["exact"], abs=1e-10)
        assert row["mixed"] == pytest.approx(row["exact"], abs=1e-10)


def test_production_checkpoint_preserves_complex_subspaces_and_checks_model(tmp_path, model):
    space, h1, _, _, _ = model
    rng = np.random.default_rng(7)
    a = np.linalg.qr(rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2)))[0]
    path = tmp_path / "walkers.npz"
    np.savez(path, up=a[None, None], dn=a[None, None], h1=h1, u=8., nelec=space.nelec)
    (up, dn), metadata = audit.load_walkers(path)
    assert np.iscomplexobj(up)
    np.testing.assert_allclose(up[0] @ up[0].conj().T, a @ a.conj().T, atol=1e-12)
    trial = dict(h1=h1, u=8., nelec=space.nelec)
    audit.validate_model(trial, (up, dn), metadata)
    with pytest.raises(ValueError, match="different u"):
        audit.validate_model(dict(trial, u=15.), (up, dn), metadata)
    endpoints, pairs, kinds = audit.proposal_endpoints((up, dn), h1, 8., .01, "charge", [0, 1])
    assert len(pairs) == 5 and list(kinds).count("hs") == 4
    assert np.iscomplexobj(endpoints[0])


def test_all_six_cli_smoke_and_json(tmp_path):
    out = tmp_path / "all_six"
    assert cb.main(["--out", str(out), "--u", "8", "--walkers", "2", "--equil", "2", "--steps", "2",
                    "--block", "2", "--seeds", "17", "--audit-chis", "2", "8",
                    "--release-times", "0", ".01"]) == 0
    report = json.loads((out / "report.json").read_text())
    assert len(report["cases"]) == 3
    for case in report["cases"].values():
        for key in ("1_overlap_ratios", "2_hs_and_4_geometry", "3_parton", "5_release", "6_controls"):
            assert key in case
        assert case["ed_residual"] < 1e-8
    with pytest.raises(FileExistsError):
        cb.main(["--out", str(out)])


def test_inputs_are_bounded_and_invalid_comparisons_refused(tmp_path):
    with pytest.raises(ValueError, match="2..8"):
        cb.Sector(120)
    for argv in (["--lx", "4", "--ly", "3"], ["--dt", "nan"], ["--seeds", "1", "1"],
                 ["--release-times", ".015"], ["--steps", "11"]):
        with pytest.raises(SystemExit):
            cb.parse_args(["--out", str(tmp_path), *argv])


@pytest.mark.integration
def test_production_overlap_kernel_against_exact_sector(model):
    from trot import config
    config.configure_once(single_precision=False, matmul_precision="highest")
    # evaluator consumes the same dict as read_trial_file; no filesystem required.
    space, h1, _, _, ground = model
    tensors, charges = cb.sector_mps(space, ground)
    trial = dict(tensors=tensors, charges=charges, nelec=space.nelec, rdm1=None)
    orbitals = linalg.eigh(h1)[1][:, :2]
    evaluate = audit.evaluator(trial, (orbitals, orbitals), None, "maximal")
    rng = np.random.default_rng(141)
    a, b = (np.linalg.qr(rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2)))[0] for _ in (0, 1))
    got = evaluate(a[None], b[None])[0]
    want = np.vdot(ground, space.determinant(a, b))
    np.testing.assert_allclose(got, want, atol=1e-11)


@pytest.mark.integration
def test_production_sampling_and_audit_roundtrip(tmp_path, model):
    from trot import config
    config.configure_once(single_precision=False, matmul_precision="highest")
    from trot.gmps.hofstadter import csl_sample
    from trot.gmps.trial_files import save_trial_file
    space, h1, _, e0, ground = model
    tensors, charges = cb.sector_mps(space, ground)
    trial = tmp_path / "trial.npz"
    save_trial_file(trial, tensors, charges, h1=h1, u=8., nelec=space.nelec, energy=e0)
    sample_out = tmp_path / "sample"
    assert csl_sample.main(["--trial", str(trial), "--out", str(sample_out), "--hs-channel", "charge",
                            "--walkers", "4", "--equil", "0", "--blocks", "2", "--steps", "1",
                            "--chi-w", "2", "--measure-chi", "4", "--n-chunks", "1", "--save-every", "1"]) == 0
    snapshot = sample_out / "walkers_block00002.npz"
    walkers, metadata = audit.load_walkers(snapshot, limit=1)
    assert cb.restricted_s2(*walkers)[0] < 1e-11
    assert "reference_up" in metadata
    audit_out = tmp_path / "audit"
    assert audit.main(["--trial", str(trial), "--reference-trial", str(trial), "--walkers", str(snapshot),
                       "--out", str(audit_out), "--chis", "1", "2", "--exact", "--sites", "0",
                       "--limit", "1", "--batch", "1"]) == 0
    report = json.loads((audit_out / "report.json").read_text())
    assert report["reference_is_exact"]
    assert report["trial_comparison"]["phase_rms"] < 1e-12
    assert set(report["comparisons"]) == {"chi1", "chi2"}
