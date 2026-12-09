"""The tools of the doped 8x8 error budget (trot/gmps/notes/error_budget_8x8.md): det_cpmc_8x8.py's trial helpers and
a tiny run, prepare_sd_trial.py on a 4x4 determinant that fits its bond (fidelity 1, <T|H|T> = the determinant's
energy, loadable by the production script), error_budget_8x8.py's lattice, fits and subcommands on synthetic data,
and dmrg_continue.py --measure-only where block2 is installed.

    python -m pytest tests/test_error_budget_tools.py
"""

from trot import config

config.configure_once()

import json
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import complex_fock as cf
from trot.gmps import det_cpmc_8x8 as det
from trot.gmps import error_budget_8x8 as budget


# ============================================================================
# det_cpmc_8x8.py
# ============================================================================

def _hartree_energy(h1, Ca, Cb, u):
    """The determinant's energy from its orbitals directly: sum of one-body expectations + U sum n_up n_dn."""
    Pa, Pb = Ca @ np.linalg.inv(Ca.T @ Ca) @ Ca.T, Cb @ np.linalg.inv(Cb.T @ Cb) @ Cb.T
    return np.trace(h1 @ Pa) + np.trace(h1 @ Pb) + u * np.sum(np.diag(Pa) * np.diag(Pb))


def test_free_electron_orbitals_refuse_an_open_shell():
    """On the open 4x4 the shells close at 1, 3, 4, 6 and 10 electrons; 7 per spin fills part of the 4-fold e=0
    shell. The 8x8's 28 per spin is closed (uhf_8x8_doped.py's trial)."""
    h1 = det.square_h1(4)
    for n in (3, 6):
        Ca, Cb = det.free_electron_orbitals(h1, (n, n))
        assert Ca.shape == (16, n) and np.allclose(Ca, Cb)
    with pytest.raises(SystemExit):
        det.free_electron_orbitals(h1, (7, 7))
    Ca, _ = det.free_electron_orbitals(det.square_h1(8), (28, 28))
    assert Ca.shape == (64, 28)


def test_determinant_energy_spin_square_and_rotation():
    rng = np.random.default_rng(3)
    h1 = det.square_h1(4)
    Ca, Cb = rng.standard_normal((16, 5)), rng.standard_normal((16, 4))
    assert det.determinant_energy(h1, Ca, Cb, 8.0) == pytest.approx(_hartree_energy(h1, Ca, Cb, 8.0), abs=1e-10)
    free = det.free_electron_orbitals(h1, (6, 6))
    assert det.spin_square(*free) == pytest.approx(0.0, abs=1e-12)
    assert det.spin_square(Ca[:, :4], Cb) > 0.0
    for rotation in (0, 90):
        mo = det.ghf_orbitals(Ca, Cb, rotation)
        assert mo.shape == (32, 9)
        np.testing.assert_allclose(mo.T @ mo, np.eye(9), atol=1e-12)  # orthonormal spin orbitals
    mo = det.ghf_orbitals(Ca, Cb, 0)
    assert np.all(mo[16:, :5] == 0) and np.all(mo[:16, 5:] == 0)


def test_uhf_orbitals_at_u_eff():
    """U_eff = 0 is the free-electron determinant (the 4x4 closed shell at 3 + 3: same projectors); at U_eff = 8 on
    the half-filled 4x4 the Neel guess gives an ordered, internally stable UHF whose pyscf energy is the determinant
    energy at that U."""
    h1 = det.square_h1(4)
    Ca, Cb, _, _ = det.uhf_orbitals(h1, 0.0, (3, 3))
    Fa, Fb = det.free_electron_orbitals(h1, (3, 3))
    for C, F in ((Ca, Fa), (Cb, Fb)):
        assert C.shape == (16, 3)
        np.testing.assert_allclose(C @ C.T, F @ F.T, atol=1e-8)
    Ca, Cb, e_uhf, stable = det.uhf_orbitals(h1, 8.0, (8, 8))
    assert stable and Ca.shape == (16, 8) and Cb.shape == (16, 8)
    assert e_uhf == pytest.approx(det.determinant_energy(h1, Ca, Cb, 8.0), abs=1e-8)
    moments = 0.5 * (np.sum(Ca ** 2, axis=1) - np.sum(Cb ** 2, axis=1))
    assert np.abs(moments).max() > 0.2  # ordered


def test_szsz_from_density_corr_of_a_product_state():
    """Sites with fixed occupations: <S^z_i S^z_j> = s_i s_j for i != j and s_i^2 on the diagonal of the moments
    s = (n_up - n_dn) / 2, from uu, ud, dd as trot.meas.ghf builds them."""
    nu, nd = np.array([1.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0])
    uu = np.outer(nu, nu) - np.diag(nu ** 2) + np.diag(nu)
    dd = np.outer(nd, nd) - np.diag(nd ** 2) + np.diag(nd)
    ud = np.outer(nu, nd)
    got = det.szsz_from_density_corr(np.stack([uu, ud, dd]))
    s = 0.5 * (nu - nd)
    want = np.outer(s, s)
    want[np.diag_indices(3)] = [0.25, 0.25, 0.0]  # a singly occupied site: (S^z)^2 = 1/4; a doublon: 0
    np.testing.assert_allclose(got, want, atol=1e-14)


def test_a_tiny_determinant_run_writes_its_results(tmp_path):
    """The 4x4 at 3 + 3 (a closed shell), 8 walkers, a few short blocks: result.npz, szsz_blocks.npz and the manifest."""
    out = tmp_path / "run"
    det.main(["--side", "4", "--nelec", "3", "3", "--trial", "free", "--walkers", "8", "--steps", "2", "--eql", "1",
              "--blocks", "6", "--out", str(out)])
    with np.load(out / "result.npz") as z:
        assert np.isfinite(float(z["energy"]))
        assert z["szsz"].shape == (16, 16) and z["szsz_blocks"].shape[1:] == (16, 16)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["trial"] == "free" and manifest["rotation"] == 0.0
    with pytest.raises(SystemExit):  # a folder with a result is not overwritten
        det.main(["--side", "4", "--nelec", "3", "3", "--walkers", "8", "--steps", "2", "--eql", "1", "--blocks",
                  "1", "--out", str(out)])


def test_symmetrized_trial_is_the_fock_space_projection():
    """A generic UHF determinant on the open 3x3 (4 + 4 random orthonormal orbitals: 8 distinct images, U = 8):
    symmetrized_trial's weights of all five irreps (= its characters' class sums) and the 1D irreps' projected
    energies equal the Fock-space ones (images by explicit mode permutation, _fock_site_permute); its determinant sum
    is exactly the projection (1/8) sum_g chi(g) R_g |D> unrotated, and turned by 90 degrees it keeps the norm <D|P|D>
    and the energy (spin-rotation invariant H: wrong relative signs of the determinants would change both);
    multi_det_correlations gives the projection's C, C_x and energy. A free-electron closed shell (3 + 3) is
    invariant: one determinant, all weight in A1."""
    from trot.gmps import trial_point_group as tpg

    side, nelec, u = 3, (4, 4), 8.0
    L = side * side
    h1 = det.square_h1(side)
    rng = np.random.default_rng(11)
    Ca, Cb = (np.linalg.qr(rng.standard_normal((L, n)))[0] for n in nelec)
    v = cf.sd_vector(Ca, Cb)
    H = cf.hamiltonian(h1, u)
    perms = tpg.point_group(side)
    copies = {g: _fock_site_permute(v, perms[g], L) for g in tpg.OPERATIONS}
    projections = {k: tpg.dimension(k) / 8.0 * sum(tpg.chi(k, g) * copies[g] for g in tpg.OPERATIONS)
                   for k in tpg.CHARACTERS}
    quiet = lambda s: None  # noqa: E731
    ci, mos, irrep, table, dets = det.symmetrized_trial(h1, u, Ca, Cb, side, "auto", 0, log=quiet)
    for name, P in projections.items():
        w = np.vdot(v, P).real
        assert table[name][0] == pytest.approx(w, abs=1e-10), name
        if name != "E" and w > 1e-8:
            assert table[name][1] == pytest.approx(np.vdot(P, H @ P).real / np.vdot(P, P).real, abs=1e-8), name
    candidates = [k for k in ("A1", "A2", "B1", "B2") if table[k][0] > 1e-6]
    assert irrep == min(candidates, key=lambda k: table[k][1])
    assert len(ci) == 8 and mos.shape == (8, 2 * L, 8)
    P = projections[irrep]
    state = sum(ci[k] * cf.ghf_vector(mos[k]) for k in range(len(ci)))
    np.testing.assert_allclose(state, P, atol=1e-10)
    ci90, mos90, irrep90, _, _ = det.symmetrized_trial(h1, u, Ca, Cb, side, irrep, 90, log=quiet)
    assert irrep90 == irrep and np.allclose(ci90, ci)
    turned = sum(ci90[k] * cf.ghf_vector(mos90[k]) for k in range(len(ci90)))
    norm = np.vdot(turned, turned).real
    assert norm == pytest.approx(table[irrep][0], rel=1e-9)
    assert np.vdot(turned, H @ turned).real / norm == pytest.approx(table[irrep][1], abs=1e-8)
    C, C_x, energy = det.multi_det_correlations(h1, u, dets, ci, log=quiet)
    C_ref, spsm, smsp = _fock_vector_spin_correlations(P, L)
    np.testing.assert_allclose(C, C_ref, atol=1e-10)
    np.testing.assert_allclose(C_x, 0.25 * np.real(spsm + smsp), atol=1e-10)
    assert energy == pytest.approx(table[irrep][1], abs=1e-8)
    free = det.free_electron_orbitals(h1, (3, 3))
    ci, _, irrep, table, _ = det.symmetrized_trial(h1, u, *free, side, "auto", 0, log=quiet)
    assert len(ci) == 1 and abs(ci[0]) == pytest.approx(1.0, abs=1e-12)
    assert irrep == "A1" and table["A1"][0] == pytest.approx(1.0, abs=1e-10)


def test_a_tiny_symmetrized_run_with_back_propagation(tmp_path):
    """det_cpmc_8x8.py --symmetrize --bp-tau on the 3x3 (the random 4 + 4 determinant of the test above, turned by 90
    degrees): the manifest records the projection (8 determinants, the projected e_det), mixed_ss3/ and bp/tau*/ are
    run folders with the trial's own correlations (trial_szsz.npz) that error_budget_8x8.run_trial reads, and the walk
    is the one without --bp-tau (the same energy)."""
    L, rng = 9, np.random.default_rng(11)
    Ca, Cb = (np.linalg.qr(rng.standard_normal((L, 4)))[0] for _ in range(2))
    orbitals = tmp_path / "orbitals_in.npz"
    np.savez(orbitals, Ca=Ca, Cb=Cb)
    common = ["--side", "3", "--nelec", "4", "4", "--trial", "uhf", "--orbitals", str(orbitals), "--rotation", "90",
              "--symmetrize", "--walkers", "6", "--dt", "0.01", "--steps", "2", "--eql", "1", "--blocks", "4"]
    bp, plain = tmp_path / "bp_run", tmp_path / "plain_run"
    det.main(common + ["--bp-tau", "0.02", "0.04", "--out", str(bp)])
    det.main(common + ["--out", str(plain)])
    manifest = json.loads((bp / "manifest.json").read_text())
    assert manifest["symmetrize"] == "C4v" and manifest["ndets"] == 8
    assert manifest["e_det"] == pytest.approx(manifest["irrep_table"][manifest["irrep"]][1])
    assert manifest["e_det_sum"] == pytest.approx(manifest["e_det"], abs=1e-8)
    with np.load(bp / "result.npz") as a, np.load(plain / "result.npz") as b:
        assert float(a["energy"]) == pytest.approx(float(b["energy"]), rel=1e-9)
        np.testing.assert_allclose(a["szsz_blocks"][:1], b["szsz_blocks"][:1], atol=1e-10)  # the eql block's mixed zz
    for folder, estimator, n in ((bp / "mixed_ss3", "mixed", 5), (bp / "bp" / "tau0.02", "back-propagated", 2),
                                 (bp / "bp" / "tau0.04", "back-propagated", 2)):
        with np.load(folder / "szsz_blocks.npz") as z:
            assert z["szsz_blocks"].shape == (n, L, L) and np.all(np.isfinite(z["szsz_blocks"]))
        trial = budget.run_trial(folder)
        assert trial["estimator"] == estimator and trial["observable"] == "S.S/3"
        assert str(trial["source"]).endswith("trial_szsz.npz")
        assert trial["e_trial"] == pytest.approx(manifest["e_det"])
        C, C_x, _ = budget.trial_correlations(trial["source"])
        assert C.shape == C_x.shape == (L, L)


# ============================================================================
# prepare_sd_trial.py
# ============================================================================

def test_prepare_sd_trial_on_a_determinant_that_fits(tmp_path):
    """3 + 3 electrons on the 4x4: at most 3 active modes per channel, so channel bond 8 and bond 64 are exact
    (fidelity 1, <T|H|T> = the determinant's energy); bond 4 truncates. The file loads with the production script's
    load_trial and runs unrotated by default (<S^2> = 0)."""
    from trot.gmps import ex_6x6_doped_diag as ex
    from trot.gmps import prepare_sd_trial

    prepare_sd_trial.main(["--side", "4", "--nelec", "3", "3", "--orbitals", "free", "--chi", "64", "4",
                           "--channel-chi", "8", "--caps", "4", "64", "--min-fidelity", "0", "--out-dir", str(tmp_path)])
    h1 = det.square_h1(4)
    e_det = det.determinant_energy(h1, *det.free_electron_orbitals(h1, (3, 3)), 8.0)
    exact, small = tmp_path / "sd_free_chi64.npz", tmp_path / "sd_free_chi4.npz"
    with np.load(exact) as z:
        meta = json.loads(str(z["meta"]))
        assert float(z["energy"]) == pytest.approx(e_det, abs=1e-9)
    assert meta["fidelity_uncompressed"] == pytest.approx(1.0, abs=1e-10)
    assert meta["spin_square"] == pytest.approx(0.0, abs=1e-10)
    with np.load(small) as z:
        assert json.loads(str(z["meta"]))["fidelity_uncompressed"] < 1.0 - 1e-6
    assert ex.default_rotation(exact) == 0.0
    trial, htrial, nelec = ex.load_trial(exact, 0.0, h1=ex.hubbard_h1(4), with_htrial=False)
    assert nelec == (3, 3) and htrial is None


def test_prepare_sd_trial_names_an_orbitals_file(tmp_path):
    """det_cpmc_8x8.py --u-eff saves each scan point as <out>/orbitals.npz: --name gives the trial file its name
    (sd_<name>_chi<chi>.npz, meta orbitals), the meta keeps the source path, and the determinant's energy is the
    orbitals' own (here U_eff-like UHF orbitals of the 4x4 at 3 + 3, written as det_cpmc_8x8.py writes them)."""
    from trot.gmps import prepare_sd_trial

    h1 = det.square_h1(4)
    Ca, Cb, _, _ = det.uhf_orbitals(h1, 3.0, (3, 3))
    source = tmp_path / "ueff3" / "orbitals.npz"
    source.parent.mkdir()
    np.savez(source, Ca=Ca, Cb=Cb, nelec=np.asarray((3, 3)), u_eff=3.0)
    prepare_sd_trial.main(["--side", "4", "--nelec", "3", "3", "--orbitals", str(source), "--name", "uhf_ueff3",
                           "--chi", "64", "--channel-chi", "8", "--caps", "64", "--min-fidelity", "0",
                           "--out-dir", str(tmp_path)])
    assert not (tmp_path / "sd_orbitals_chi64.npz").exists()
    with np.load(tmp_path / "sd_uhf_ueff3_chi64.npz") as z:
        meta = json.loads(str(z["meta"]))
        e_det = det.determinant_energy(h1, np.linalg.qr(Ca)[0], np.linalg.qr(Cb)[0], 8.0)
        assert float(z["energy"]) == pytest.approx(e_det, abs=1e-9)
    assert meta["orbitals"] == "uhf_ueff3" and meta["orbitals_source"] == str(source)
    assert meta["fidelity_uncompressed"] == pytest.approx(1.0, abs=1e-10)


def test_prepare_sd_trial_refuses_a_bond_the_determinant_does_not_fit(tmp_path):
    """At bond 2 the 4x4 Fermi sea loses far more than 1 % at its middle cut: refused before the conversion, exit
    status non-zero (jobs waiting with afterok never start), nothing written."""
    from trot.gmps import prepare_sd_trial

    with pytest.raises(SystemExit, match="not representable"):
        prepare_sd_trial.main(["--side", "4", "--nelec", "3", "3", "--orbitals", "free", "--chi", "2",
                               "--channel-chi", "8", "--caps", "2", "--min-fidelity", "0.99",
                               "--out-dir", str(tmp_path)])
    assert not list(tmp_path.glob("sd_*.npz"))


# ============================================================================
# error_budget_8x8.py
# ============================================================================

def test_point_group_and_shells_of_the_8x8():
    perms = budget.point_group(8)
    assert len({tuple(p) for p in perms}) == 8
    rng = np.random.default_rng(1)
    C = rng.standard_normal((64, 64))
    S = budget.symmetrize(C, 8)
    np.testing.assert_allclose(budget.symmetrize(S, 8), S, atol=1e-14)  # a projection
    for p in perms:
        np.testing.assert_allclose(S[p][:, p], S, atol=1e-14)
    counts = {s: len(i) for s, (i, _) in budget.shell_pairs(8).items()}
    assert counts == {1: 112, 2: 98, 4: 96, 5: 168}  # compare_8x8_safire_results.md


def test_fits_recover_synthetic_values(tmp_path, capsys):
    a, b, _ = budget.linear_fit([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])
    assert (a, b) == (pytest.approx(1.0), pytest.approx(2.0))
    table = tmp_path / "dmrg.csv"
    dw = np.array([4e-4, 2e-4, 1e-4, 5e-5])
    table.write_text("bond,energy,discarded\n" + "\n".join(f"{d},{-44.8 + 300 * w},{w}"
                                                          for d, w in zip((4000, 8000, 16000, 32000), dw)))
    budget.main(["dmrg", str(table)])
    assert "E_0 = -44.80000" in capsys.readouterr().out
    e0, frac = -10.0, 0.3
    runs = [f"T{k}:{t}:{e0 + frac * (t - e0)}:0.001" for k, t in enumerate((-9.0, -9.5, -9.8))]
    budget.main(["fraction", *runs])
    out = capsys.readouterr().out
    assert "b = 0.300" in out and "E_0 = -10.00000" in out


def test_the_dmrg_summary_and_correlation_text_formats(tmp_path, capsys):
    """00-energies.txt's 'D = ... E = ... DW = ...' lines (and its D = infinity line) and
    03-spin-correlation-D32k.txt's 'X1 Y1 X2 Y2 <S.S>' table (divided by 3, site Y * L + X)."""
    energies = tmp_path / "energies.txt"
    energies.write_text("8x8 U=8 SU(2) DMRG\n\n"
                        + "".join(f"D =    {d} E =  {-44.8 + 300 * w:.8f} (total)  -0.7 (per-site) DW = {w:.2e}\n"
                                  for d, w in ((32000, 1e-4), (24000, 2e-4), (16000, 3e-4), (8000, 4e-4)))
                        + "D = infinity E =  -44.80000000 (+/- 0.01000000, total)\n")
    table, extrapolated = budget.read_dmrg_lines(energies)
    assert list(table["bond"]) == [32000, 24000, 16000, 8000] and extrapolated == (-44.8, 0.01)
    budget.main(["dmrg", str(energies)])
    assert "E_0 = -44.80000" in capsys.readouterr().out
    side = 3
    rng = np.random.default_rng(4)
    S = rng.standard_normal((side * side, side * side))
    lines = ["    X1     Y1     X2     Y2 <S(X1,Y1).S(X2,Y2)> (D=32k)"]
    for x1 in range(side):
        for y1 in range(side):
            for x2 in range(side):
                for y2 in range(side):
                    lines.append(f"{x1:6d} {y1:6d} {x2:6d} {y2:6d} {S[y1 * side + x1, y2 * side + x2]:12.8f}")
    path = tmp_path / "corr.txt"
    path.write_text("\n".join(lines) + "\n")
    np.testing.assert_allclose(budget.load_reference(path), S / 3.0, atol=1e-8)


def test_shells_and_remeasure_on_synthetic_files(tmp_path, capsys):
    """A run whose every block equals the reference has zero error; the extrapolated estimator of a mixed estimator
    (ref + trial) / 2 is the reference. remeasure prints the paired shifts."""
    rng = np.random.default_rng(2)
    ref = budget.symmetrize(rng.standard_normal((64, 64)) * 0.01, 8)
    trial = budget.symmetrize(rng.standard_normal((64, 64)) * 0.01, 8)
    run = tmp_path / "run"
    run.mkdir()
    mixed = 0.5 * (ref + trial)
    np.savez(run / "szsz_blocks.npz", szsz_blocks=np.broadcast_to(mixed, (20, 64, 64)), block_weights=np.ones(20),
             sampling=np.arange(20) >= 10, n_eql=10)
    (run / "manifest.json").write_text(json.dumps({"rotation_degrees": 0.0}))
    np.save(tmp_path / "ref.npy", ref)
    np.savez(tmp_path / "trial_szsz.npz", C=trial, C_x=trial)
    rows = budget.shell_table(np.broadcast_to(2 * mixed - trial, (10, 64, 64)).copy(), np.ones(10), ref, 8, 5)
    assert all(row[0] < 1e-12 for row in rows.values())
    budget.main(["shells", str(run), "--reference", str(tmp_path / "ref.npy"), "--trial-szsz",
                 str(tmp_path / "trial_szsz.npz")])
    assert "extrapolated 2 mixed - trial" in capsys.readouterr().out
    e = rng.standard_normal(40)
    for m, shift in ((32, 0.3), (64, 0.01), (96, 0.0)):
        np.savez(tmp_path / f"m{m}_dense.npz", **{"fused_energies@1": e + shift,
                                                 "fused_szsz@1": np.zeros((40, 64, 64))})
    np.savez(tmp_path / "ref_dense.npz", reference_m128=e[:10] - 0.002, reference_m160=e[:10] - 0.002)
    budget.main(["remeasure", *(f"{m}={tmp_path / f'm{m}_dense.npz'}" for m in (32, 64, 96)), "--reference",
                 str(tmp_path / "ref_dense.npz")])
    out = capsys.readouterr().out
    assert "shift +0.30000" in out and "bond   96 - reference: mean +0.00200" in out


def test_limit_fits_recover_each_form_and_remeasure_prints_them(tmp_path, capsys):
    """limit_fits gives E_inf of exact 1/m, power-law and exponential sequences in the bond (and its p, xi), no
    power / exp fit when the steps grow or change sign; remeasure prints the limit with jackknife errors: walkers
    E_L = e_w + 8 / m (a 1/m sequence per walker) give E_inf = mean(e_w) and m64 - E_inf = +0.125 in every form that
    fits (power: p = 1)."""
    bonds = (32, 64, 96, 128)
    fits = budget.limit_fits(bonds, [-44.5 + 8.0 / m for m in bonds])
    assert fits["1/m"] == pytest.approx((-44.5, 1.0), abs=1e-12)
    assert fits["power"] == pytest.approx((-44.5, 1.0), abs=1e-8)
    fits = budget.limit_fits(bonds, [-44.5 - 30.0 * m ** -1.5 for m in bonds])
    assert fits["power"] == pytest.approx((-44.5, 1.5), abs=1e-8)
    assert fits["1/m"][0] > -44.5  # 1/m through the two largest overshoots a faster decay
    fits = budget.limit_fits(bonds, [-44.5 + 2.0 * np.exp(-m / 40.0) for m in bonds])
    assert fits["exp"] == pytest.approx((-44.5, 40.0), rel=1e-8)
    for levels in ([0.0, 1.0, 3.0, 7.0], [0.0, 1.0, 0.5, 0.7]):
        fits = budget.limit_fits(bonds, levels)
        assert fits["power"] is None and fits["exp"] is None and fits["1/m"] is not None
    assert budget.limit_fits((64,), [1.0]) == dict.fromkeys(budget.LIMIT_FORMS)
    e = np.random.default_rng(3).standard_normal(50) - 44.0
    for m in (64, 96, 128):
        np.savez(tmp_path / f"m{m}_dense.npz", **{"fused_energies@1": e + 8.0 / m})
    budget.main(["remeasure", *(f"{m}={tmp_path / f'm{m}_dense.npz'}" for m in (64, 96, 128))])
    out = capsys.readouterr().out
    assert f"1/m  : E_inf {e.mean():.5f} +- {e.std(ddof=1) / np.sqrt(50):.5f}" in out
    assert "power: " in out and ", p 1.00" in out
    assert out.count("m64 +0.1250(0.0000)") == 2 and "m64 +0.1250, m96" in out


def test_reweight_on_synthetic_overlaps(tmp_path, capsys):
    """E_L = 1 for half the walkers and 2 for the other half, the better overlaps 3x the propagation's on the first
    half: the reweighted mean is (3 + 2) / 4 = 1.25 against the plain 1.5 (the first file has 40 walkers, the
    overlaps 20: the first 20 are used)."""
    e = np.concatenate([np.ones(10), 2.0 * np.ones(10), np.zeros(20)])
    np.savez(tmp_path / "m64_dense.npz", **{"fused_energies@1": e})
    prop = np.linspace(1e-10, 2e-10, 20)
    better = prop * np.concatenate([3.0 * np.ones(10), np.ones(10)])
    np.savez(tmp_path / "ov16_dense.npz", overlaps=prop)
    np.savez(tmp_path / "ov32_dense.npz", overlaps=better)
    budget.main(["reweight", str(tmp_path / "m64_dense.npz"), "--prop", str(tmp_path / "ov16_dense.npz"), "--better",
                 str(tmp_path / "ov32_dense.npz")])
    out = capsys.readouterr().out
    assert "20 walkers" in out and "0 sign flips" in out
    assert "plain mean 1.50000" in out and "reweighted 1.25000" in out and "reweighted - plain -0.25000" in out


def test_moments_of_neel_and_domain_wall_trials(tmp_path, capsys):
    """A 4x4 Neel product determinant (orbitals file): staggered moment 1/2 everywhere, no antiphase bonds, no holes;
    the same with the top two rows flipped (an rdm1 file): m_s 0, the 4 vertical bonds across the wall antiphase; a
    _szsz.npz with n_up / n_dn and one hole. The maps are indexed [y, x], site y * 4 + x."""
    side, n = 4, 16
    x, y = np.arange(n) % side, np.arange(n) // side
    up = (x + y) % 2 == 0
    Ca, Cb = np.eye(n)[:, up], np.eye(n)[:, ~up]
    np.savez(tmp_path / "neel_orbitals.npz", Ca=Ca, Cb=Cb, nelec=np.array([8, 8]))
    flipped = np.where(y >= 2, ~up, up)
    rdm1 = np.stack([np.diag(flipped.astype(float)), np.diag((~flipped).astype(float))])
    np.savez(tmp_path / "wall_trial.npz", rdm1=rdm1, energy=0.0)
    n_up, n_dn = up.astype(float), (~up).astype(float)
    n_dn[1] = 0.0  # site (x 1, y 0): one hole
    np.savez(tmp_path / "hole_szsz.npz", n_up=n_up, n_dn=n_dn, C=np.zeros((n, n)))
    out_pdf = tmp_path / "moments.pdf"  # PDF: the cluster's matplotlib cannot rasterize text for PNG
    budget.main(["moments", f"Neel={tmp_path / 'neel_orbitals.npz'}", f"wall, U = 8={tmp_path / 'wall_trial.npz'}",
                 str(tmp_path / "hole_szsz.npz"), "--out", str(out_pdf), "--cols", "2"])
    out = capsys.readouterr().out
    assert (tmp_path / "moments_spin.pdf").exists() and (tmp_path / "moments_holes.pdf").exists()
    maps = np.load(out_pdf.with_suffix(".npz"))
    assert list(maps["labels"]) == ["Neel", "wall, U = 8", "hole_szsz"]
    np.testing.assert_allclose(maps["staggered_sz"][0], 0.5)
    np.testing.assert_allclose(maps["staggered_sz"][1][:2], 0.5)
    np.testing.assert_allclose(maps["staggered_sz"][1][2:], -0.5)
    np.testing.assert_allclose(maps["holes"][:2], 0.0)
    assert maps["holes"][2][0, 1] == 1.0 and maps["holes"][2].sum() == 1.0
    lines = {}
    for line in out.splitlines():  # the first table's rows (the occupations table repeats the labels)
        if line.split():
            lines.setdefault(line.split()[0], line)
    assert "Ca/Cb" in lines["Neel"] and "+0.500" in lines["Neel"] and " 0 " in lines["Neel"]
    wall = next(line for line in out.splitlines() if line.startswith("wall, U = 8"))
    assert "rdm1" in wall and "+0.000" in wall and wall.split()[-6] == "4"


def test_moments_double_occupancy_and_natural_occupations(tmp_path, capsys):
    """moments' occupations (2026-12-07). A 4x4 UHF determinant as orbitals has d_i = n_up,i n_dn,i (Wick: no up-down
    contraction), <S_i^2> = 3 (n_i - 2 d_i) / 4 and natural occupations 0 / 1; the same determinant as an MPS-style
    trial file (rdm1 only) takes its correlations from the _szsz.npz next to it; a correlated one-body matrix without
    correlations (rdm1 only) gets natural occupations but no double occupancy (nan); natural_stats is trot.trial.mps's
    natural_occupation_stats."""
    from trot.trial.mps import natural_occupation_stats

    n, nelec = 16, 6
    rng = np.random.default_rng(11)
    Ca, Cb = rng.standard_normal((n, nelec)), rng.standard_normal((n, nelec))
    P = np.stack([X @ np.linalg.solve(X.T @ X, X.T) for X in (Ca, Cb)])
    n_up, n_dn = np.diag(P[0]), np.diag(P[1])
    C, C_x = budget.determinant_correlations(Ca, Cb)
    np.savez(tmp_path / "det.npz", Ca=Ca, Cb=Cb)
    np.savez(tmp_path / "mps_trial.npz", rdm1=P, energy=0.0)
    np.savez(tmp_path / "mps_trial_szsz.npz", C=C, C_x=C_x)
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    occupations = np.sort(rng.uniform(0.02, 0.98, n))[::-1]  # a correlated (mixed) one-body matrix
    gamma = (U * occupations) @ U.T
    np.savez(tmp_path / "bare.npz", rdm1=np.stack([gamma, gamma]))

    for spin_gamma, count in ((gamma, nelec), (P[0], nelec)):
        values, stats = budget.natural_stats(spin_gamma, count)
        ref = natural_occupation_stats(spin_gamma, count)
        assert stats["fractional"] == ref["fractional"]
        assert stats["entropy"] == pytest.approx(ref["entropy"], abs=1e-10)
        assert stats["gap"] == pytest.approx(ref["gap"], abs=1e-12)
        assert np.all(np.diff(values) <= 1e-12)
    sz2, where = budget.trial_local_sz2(tmp_path / "mps_trial.npz")
    assert where == "mps_trial_szsz.npz"
    np.testing.assert_allclose(sz2, 0.25 * (n_up + n_dn - 2.0 * n_up * n_dn), atol=1e-12)
    assert budget.trial_local_sz2(tmp_path / "bare.npz") == (None, "-")

    out_pdf = tmp_path / "occ.pdf"
    budget.main(["moments", f"det={tmp_path / 'det.npz'}", f"mps={tmp_path / 'mps_trial.npz'}",
                 f"bare={tmp_path / 'bare.npz'}", "--out", str(out_pdf), "--cols", "3"])
    out = capsys.readouterr().out
    for name in ("spin", "holes", "double", "natural"):
        assert (tmp_path / f"occ_{name}.pdf").exists()
    maps = np.load(out_pdf.with_suffix(".npz"))
    for k in (0, 1):  # the determinant, as orbitals and as rdm1 + _szsz.npz
        np.testing.assert_allclose(maps["double"][k].ravel(), n_up * n_dn, atol=1e-12)
        np.testing.assert_allclose(maps["local_moment"][k].ravel(), 0.75 * (n_up + n_dn - 2.0 * n_up * n_dn),
                                   atol=1e-12)
        np.testing.assert_allclose(maps["natural"][k][:, :nelec], 1.0, atol=1e-10)
        np.testing.assert_allclose(maps["natural"][k][:, nelec:], 0.0, atol=1e-10)
    assert np.isnan(maps["double"][2]).all() and np.isnan(maps["local_moment"][2]).all()
    np.testing.assert_allclose(maps["natural"][2][0], occupations, atol=1e-12)
    np.testing.assert_allclose(maps["n_up"][0], n_up, atol=1e-12)
    table = out.split("\noccupations")[1].splitlines()
    rows = {line.split()[0]: line for line in table[1:] if line.split() and not line.startswith("wrote")}
    assert rows["det"].rstrip().endswith("determinant") and " 0   0.000 1.0000 |  0   0.000 1.0000" in rows["det"]
    assert rows["mps"].rstrip().endswith("mps_trial_szsz.npz")
    assert rows["bare"].split()[1:5] == ["-", "-", "-", "-"] and "OUT OF BOUNDS" not in out


def test_moments_of_a_rotated_trial(tmp_path, capsys):
    """FILE@DEG (2026-12-07): a 4x4 UHF determinant turned by beta about y is the GHF determinant
    kron(R, I_L) @ block_diag(Ca, Cb) (trot.trial.mps.spin_rotation_unitary); its 1-RDM gives the walkers'-frame
    densities n'_s (diagonal blocks), <S^x_i> = <c+_i,up c_i,dn> (off-diagonal block) and the spin-diagonal blocks
    whose natural occupations moments reports; R is trot's spin_rotation_y and the blocks trot's rotated_rdm1. At 90
    degrees no S^z is left, <S^x_i> is the unturned <S^z_i>, and n_i, d_i, <S_i^2> are unchanged."""
    from trot.trial.mps import spin_rotation_y
    from trot.trial.mps_rotation import rotated_rdm1

    L, nelec = 16, 6
    rng = np.random.default_rng(5)
    x, y = np.arange(L) % 4, np.arange(L) // 4
    field = 0.8 * (-1.0) ** (x + y)  # a Neel-like determinant with moments
    h = det.square_h1(4)
    Ca, Cb = (np.linalg.eigh(h + np.diag(s * field + 0.1 * rng.standard_normal(L)))[1][:, :nelec] for s in (1, -1))
    np.savez(tmp_path / "det.npz", Ca=Ca, Cb=Cb)
    Pa, Pb = Ca @ Ca.T, Cb @ Cb.T
    for beta in (90.0, 37.0):
        R = budget.spin_rotation_y(beta)
        np.testing.assert_allclose(R, spin_rotation_y(beta), atol=1e-15)
        G = np.kron(R, np.eye(L)) @ np.block([[Ca, np.zeros_like(Cb)], [np.zeros_like(Ca), Cb]])
        P = G @ G.T  # orthonormal spin orbitals: <c+_p c_q> = P[q, p], real symmetric
        n_up, n_dn, sx = budget.rotated_moments(np.diag(Pa), np.diag(Pb), beta)
        np.testing.assert_allclose(n_up, np.diag(P)[:L], atol=1e-12)
        np.testing.assert_allclose(n_dn, np.diag(P)[L:], atol=1e-12)
        np.testing.assert_allclose(sx, np.diag(P[L:, :L]), atol=1e-12)
        blocks = rotated_rdm1(np.stack([Pa, Pb]), R)
        np.testing.assert_allclose(blocks[0], P[:L, :L], atol=1e-12)
        np.testing.assert_allclose(blocks[1], P[L:, L:], atol=1e-12)

    out_pdf = tmp_path / "rot.pdf"
    budget.main(["moments", f"as is={tmp_path / 'det.npz'}", f"rot 90={tmp_path / 'det.npz'}@90", "--out",
                 str(out_pdf), "--cols", "2"])
    out = capsys.readouterr().out
    for name in ("spin", "spin_x", "holes", "double", "natural"):
        assert (tmp_path / f"rot_{name}.pdf").exists()
    maps = np.load(out_pdf.with_suffix(".npz"))
    assert list(maps["rotation"]) == [0.0, 90.0] and list(maps["files"]) == [str(tmp_path / "det.npz")] * 2
    assert np.abs(maps["staggered_sz"][0]).max() > 0.1 and np.abs(maps["staggered_sx"][0]).max() == 0.0
    np.testing.assert_allclose(maps["staggered_sz"][1], 0.0, atol=1e-12)
    np.testing.assert_allclose(maps["staggered_sx"][1], maps["staggered_sz"][0], atol=1e-12)
    for key in ("holes", "double", "local_moment"):
        np.testing.assert_allclose(maps[key][1], maps[key][0], atol=1e-12)
    averaged = np.sort(np.linalg.eigvalsh(0.5 * (Pa + Pb)))[::-1]
    np.testing.assert_allclose(maps["natural"][1], np.stack([averaged, averaged]), atol=1e-12)
    np.testing.assert_allclose(maps["natural"][0][:, :nelec], 1.0, atol=1e-10)
    rot = next(line for line in out.splitlines() if line.startswith("rot 90") and "@90" in line).split()
    assert rot[2] == "Ca/Cb@90" and abs(float(rot[5])) < 1e-3 and float(rot[6]) < 1e-3  # m_s, <|Sz|>: no S^z left
    plane = out.split("\nin-plane (S^x)")[1].splitlines()
    as_is = next(line for line in plane if line.startswith("as is"))
    turned = next(line for line in plane if line.startswith("rot 90"))
    assert "0d" in as_is and "90d" in turned and turned.split()[-4] != "+0.000"


# ---------------------------------------------------------------------------- trialcorr

def _fock_spin_correlations(Ca, Cb):
    """<S^z_i S^z_j>, <S^+_i S^-_j>, <S^-_i S^+_j> of SD(Ca, Cb) from explicit Fock-space operators
    (tests/helpers/complex_fock.py, independent of Wick's theorem)."""
    return _fock_vector_spin_correlations(cf.sd_vector(Ca, Cb), Ca.shape[0])


def _fock_vector_spin_correlations(v, L):
    """_fock_spin_correlations of any state vector v on L sites."""
    norm = np.vdot(v, v).real
    sz = [0.5 * (cf.number(L, i, 0) - cf.number(L, i, 1)) for i in range(L)]
    sp = [cf.cdag(L, i, 0) @ cf.c(L, i, 1) for i in range(L)]  # S^+_i = c+_i,up c_i,dn
    sm = [cf.cdag(L, i, 1) @ cf.c(L, i, 0) for i in range(L)]

    def expect(A, B):
        return np.array([[np.vdot(v, A[i] @ (B[j] @ v)) for j in range(L)] for i in range(L)]) / norm

    return np.real(expect(sz, sz)), expect(sp, sm), expect(sm, sp)


def test_determinant_correlations_match_the_fock_space():
    """Wick's C and C_x of a non-orthonormal UHF determinant (5 sites, 3 + 2 electrons) equal the explicit
    Fock-space expectations, diagonals included; C + 2 C_x sums to det_cpmc_8x8.spin_square; a closed shell has
    C = C_x and <S^2> = 0."""
    rng = np.random.default_rng(7)
    Ca, Cb = rng.standard_normal((5, 3)), rng.standard_normal((5, 2))
    C, C_x = budget.determinant_correlations(Ca, Cb)
    C_ref, spsm, smsp = _fock_spin_correlations(Ca, Cb)
    np.testing.assert_allclose(C, C_ref, atol=1e-12)
    np.testing.assert_allclose(C_x, 0.25 * np.real(spsm + smsp), atol=1e-12)
    assert C.sum() + 2.0 * C_x.sum() == pytest.approx(det.spin_square(Ca, Cb), abs=1e-10)
    C, C_x = budget.determinant_correlations(*det.free_electron_orbitals(det.square_h1(4), (6, 6)))
    np.testing.assert_allclose(C, C_x, atol=1e-12)
    assert C.sum() + 2.0 * C_x.sum() == pytest.approx(0.0, abs=1e-10)


def test_trial_correlations_read_every_source(tmp_path):
    """One 4x4 determinant as orbitals, as a dmrg_continue.py _szsz.npz and as an MPS trial file's npdm (expect_szsz,
    expect_spsm = <S^+_i S^-_j> = P_up[j, i] (delta_ij - P_dn[i, j])) gives one (C, C_x); 'free' is
    det_cpmc_8x8's free-electron determinant; a wrong electron count and a file without correlations are refused."""
    rng = np.random.default_rng(4)
    Ca, Cb = rng.standard_normal((16, 6)), rng.standard_normal((16, 6))
    C, C_x = budget.determinant_correlations(Ca, Cb)
    P = [X @ np.linalg.solve(X.T @ X, X.T) for X in (Ca, Cb)]
    spsm = np.diag(np.diag(P[0])) - P[0].T * P[1]
    np.savez(tmp_path / "det.npz", Ca=Ca, Cb=Cb)
    np.savez(tmp_path / "det_szsz.npz", C=C, C_x=C_x)
    np.savez(tmp_path / "trial.npz", rdm1=np.stack(P), expect_szsz=C, expect_spsm=spsm)
    for name, what in (("det.npz", "determinant"), ("det_szsz.npz", "_szsz.npz"), ("trial.npz", "trial npdm")):
        Cs, C_xs, kind = budget.trial_correlations(tmp_path / name, (6, 6), 4)
        assert kind == what
        np.testing.assert_allclose(Cs, C, atol=1e-12)
        np.testing.assert_allclose(C_xs, C_x, atol=1e-12)
    with pytest.raises(SystemExit):
        budget.trial_correlations(tmp_path / "det.npz", (5, 6), 4)
    free = budget.determinant_correlations(*det.free_electron_orbitals(det.square_h1(4), (6, 6)))
    Cf, C_xf, _ = budget.trial_correlations("free", [6, 6], 4)
    np.testing.assert_allclose(Cf, free[0])
    np.testing.assert_allclose(C_xf, free[1])
    np.savez(tmp_path / "bare_trial.npz", rdm1=np.stack(P))
    with pytest.raises(SystemExit):
        budget.trial_correlations(tmp_path / "bare_trial.npz")


def test_correlation_metrics_and_spearman():
    """A staggered shift eps (-1)^(i+j) of every pair is an L1 error eps everywhere and dS = eps (N - 1); Spearman's
    rho is +-1 for monotone data (permutation p small), NaN for 2 points; ties share their mean rank."""
    rng = np.random.default_rng(5)
    ref = rng.standard_normal((16, 16)) * 0.05
    ref = budget.symmetrize(ref + ref.T, 4)
    m = budget.correlation_metrics(ref, ref, 4)
    assert m["all"] == pytest.approx(0.0, abs=1e-15) and m["dS"] == pytest.approx(0.0, abs=1e-15)
    stag = (-1.0) ** (np.arange(16) % 4 + np.arange(16) // 4)
    m = budget.correlation_metrics(ref + 0.01 * np.outer(stag, stag), ref, 4)
    for key in ("nn", "short", "all", "shell_sqrt5"):
        assert m[key] == pytest.approx(0.01)
    assert m["dS"] == pytest.approx(0.15) and m["|dS|"] == pytest.approx(0.15)
    rho, p = budget.spearman([1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 50, 60])
    assert rho == pytest.approx(1.0) and p < 0.01
    assert budget.spearman([1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1])[0] == pytest.approx(-1.0)
    assert np.isnan(budget.spearman([1, 2], [1, 2])[0])
    np.testing.assert_allclose(budget.average_ranks([3.0, 1.0, 3.0, 2.0]), [2.5, 0.0, 2.5, 1.0])


def _neel_orbitals(field, nelec=(6, 6), side=4):
    """The determinant of h1 -+ field (-1)^(x+y) per spin: a Neel trial whose moments grow with field."""
    h1 = det.square_h1(side)
    stag = np.diag((-1.0) ** (np.arange(side * side) % side + np.arange(side * side) // side))
    return np.linalg.eigh(h1 - field * stag)[1][:, :nelec[0]], np.linalg.eigh(h1 + field * stag)[1][:, :nelec[1]]


def test_trialcorr_ranks_trials_and_reads_det_runs(tmp_path, capsys):
    """4x4, 6 + 6: Neel determinants of growing field against a weak-field reference, energies E_0 + dS (their seen
    staggered excess) so that the det ranking is exactly +1; one of them as a det_cpmc_8x8.py run folder (rotation 90:
    its seen correlations are C_x) whose mixed szsz (reference + trial) / 2 makes its extrapolated target the
    reference itself; MPS entries from _szsz.npz files; a run whose manifest <S^2> disagrees is refused."""
    side, e0 = 4, -10.0
    ref = budget.correlation_views(*budget.determinant_correlations(*_neel_orbitals(0.05)), 0)["full"]
    np.save(tmp_path / "ref.npy", ref)

    def seen_ds(C, C_x, rotation):
        return budget.correlation_metrics(budget.correlation_views(C, C_x, rotation)["seen"], ref, side)["dS"]

    trials = []
    for field, rotation in ((0.3, 0), (0.8, 0), (1.5, 0), (3.0, 90)):
        Ca, Cb = _neel_orbitals(field)
        path = tmp_path / f"neel{field}.npz"
        np.savez(path, Ca=Ca, Cb=Cb)
        trials.append(dict(label=f"neel {field}", family="det", trial=str(path), rotation=rotation,
                           energy=e0 + seen_ds(*budget.determinant_correlations(Ca, Cb), rotation), error=0.01))
    C, C_x = budget.trial_correlations("free", (6, 6), side)[:2]
    trials.append(dict(label="free", family="det", trial="free", nelec=[6, 6], side=side, energy=e0 + seen_ds(C, C_x, 0),
                       error=0.01))
    run = tmp_path / "ueff_run"
    run.mkdir()
    Ca, Cb = _neel_orbitals(0.6)
    C, C_x = budget.determinant_correlations(Ca, Cb)
    np.savez(run / "orbitals.npz", Ca=Ca, Cb=Cb)
    np.savez(run / "result.npz", energy=e0 + seen_ds(C, C_x, 90), energy_err=0.02)
    np.savez(run / "szsz_blocks.npz", szsz_blocks=np.broadcast_to(0.5 * (ref + C_x), (12, 16, 16)),
             block_weights=np.ones(12), sampling=np.arange(12) >= 4, n_eql=4)
    s2 = float(C.sum() + 2.0 * C_x.sum())
    run_manifest = dict(trial="uhf", orbitals="", rotation=90.0, side=side, nelec=[6, 6], spin_square=s2, job="1")
    (run / "manifest.json").write_text(json.dumps(run_manifest))
    trials.append(dict(label="det run", run=str(run)))
    for field, corrected in ((1.0, None), (2.0, -9.0)):
        C, C_x = budget.determinant_correlations(*_neel_orbitals(field))
        np.savez(tmp_path / f"mps{field}_szsz.npz", C=C, C_x=C_x)
        trials.append(dict(label=f"mps {field}", family="mps", trial=str(tmp_path / f"mps{field}_szsz.npz"),
                           rotation=90, energy=e0 + 0.5 * field, error=0.01, corrected=corrected))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(e0=e0, trials=trials)))
    out = tmp_path / "trialcorr.json"
    budget.main(["trialcorr", str(manifest), "--reference", str(tmp_path / "ref.npy"), "--target-run", str(run),
                 "--out", str(out)])
    printed = capsys.readouterr().out
    assert "Spearman" in printed and "extrap:ueff_run" in printed
    result = json.loads(out.read_text())
    rows = {r["label"]: r for r in result["trials"]}
    assert rows["det run"]["family"] == "det" and rows["det run"]["rotation"] == 90.0
    assert rows["det run"]["s2"] == pytest.approx(s2)
    assert rows["mps 2.0"]["best"] == pytest.approx(1.0) and rows["mps 1.0"]["best"] == pytest.approx(0.5)
    for r in result["trials"]:
        for view in ("seen", "full"):
            for key in ("nn", "short", "all", "dS"):
                assert r["metrics"]["extrap:ueff_run"][view][key] == pytest.approx(
                    r["metrics"]["reference"][view][key], abs=1e-12)
    ranking = {(x["target"], x["view"], x["metric"], x["group"]): x for x in result["rankings"]}
    det_ds = ranking[("reference", "seen", "dS", "det")]
    assert det_ds["n"] == 6 and det_ds["rho"] == pytest.approx(1.0)
    assert ranking[("reference", "seen", "dS", "all best")]["n"] == 8
    run_manifest["spin_square"] = s2 + 1.0
    (run / "manifest.json").write_text(json.dumps(run_manifest))
    with pytest.raises(SystemExit):
        budget.main(["trialcorr", str(manifest), "--reference", str(tmp_path / "ref.npy"), "--out", str(out)])


# ============================================================================
# basis_entanglement_8x8.py
# ============================================================================

def test_bases_are_orthogonal_and_the_fermi_sea_is_a_product_in_the_band_basis(tmp_path, capsys):
    """4x4, 3 + 3: every basis is orthogonal; the free-electron determinant has no active modes in the band basis
    and some in the site basis; in kx order the cut between the k_x blocks of a product over k_x chains is exact;
    the walkers path reads up / dn and writes the npz."""
    from trot.gmps import basis_entanglement_8x8 as be

    h1 = det.square_h1(4)
    rdm = np.eye(16) * 0.4
    for name in be.BASES:
        U = be.basis(name, 4, natural=rdm)
        np.testing.assert_allclose(U.T @ U, np.eye(16), atol=1e-12)
    Ca, Cb = det.free_electron_orbitals(h1, (3, 3))
    active, worst, summed = be.state_numbers(Ca, Cb, be.basis("band", 4), [1, 4])
    assert active == 0 and np.all(worst < 1e-12) and np.all(summed < 1e-12)
    active, worst, _ = be.state_numbers(Ca, Cb, be.basis("site", 4), [1, 4])
    assert active > 0 and worst[0] > 1e-3
    # a determinant made of k_x modes only (each orbital a sine along x times a function of y, per k_x): the cuts
    # between k_x blocks (after 4, 8, 12 modes) carry no entanglement in kx order
    S = be.sine_modes(4)
    rng = np.random.default_rng(0)
    cols = []
    for k in (0, 1, 2):
        f = rng.standard_normal(4)
        cols.append(np.kron(f / np.linalg.norm(f), S[:, k]))  # site y * 4 + x: kron(f_y, S_x)
    C = np.array(cols).T
    spectra = be.channel_entanglement(be.basis("kx", 4).T @ C, 16)
    for cut in (4, 8, 12):
        p, _ = spectra[cut - 1]
        assert abs(p[0] - 1.0) < 1e-10
    walkers = tmp_path / "walkers_block0001.npz"
    np.savez(walkers, up=np.stack([Ca, Ca]), dn=np.stack([Cb, Cb]))
    be.main(["--side", "4", "--nelec", "3", "3", "--dets", "free", "--walkers", str(walkers), "--n-walkers", "2",
             "--bases", "site", "band", "--bonds", "1", "4", "--out", str(tmp_path / "ent.npz")])
    out = capsys.readouterr().out
    assert "walkers" in out
    with np.load(tmp_path / "ent.npz") as z:
        assert z["walkers__band"].shape == (2, 5) and np.all(z["walkers__band"] < 1e-10)


# ============================================================================
# dmrg_continue.py --measure-only (block2 environment only)
# ============================================================================

def test_dmrg_continue_measure_only_writes_the_trial_correlations(tmp_path, monkeypatch):
    """The 4x4 smoke trial measured without sweeps: C, C_x, s2 and the densities, and no new trial file."""
    pytest.importorskip("pyblock2")
    import sys
    from pathlib import Path

    start = Path("/mnt/ceph/users/fnappi/trot_trials/sz_smoke_4x4/uhf_chi64.npz")
    if not start.exists():
        pytest.skip(f"{start} not found")
    from trot.gmps import dmrg_continue

    out = tmp_path / "smoke_szsz.npz"
    monkeypatch.setattr(sys, "argv", ["dmrg_continue.py", "--start", str(start), "--measure-only", "--out", str(out)])
    monkeypatch.setenv("STACK_GB", "2")
    dmrg_continue.main()
    with np.load(out) as z:
        C, C_x, s2 = z["C"], z["C_x"], float(z["s2"])
        assert C.shape == (16, 16) and C_x.shape == (16, 16)
        assert s2 == pytest.approx(C.sum() + 2 * C_x.sum())
        assert float(np.sum(z["n_up"])) == pytest.approx(7.0, abs=1e-8)
    assert not list(tmp_path.glob("dmrg_chi*"))


# ============================================================================
# gutzwiller_scan.py: P_g = prod_i (1 - (1 - g) n_i,up n_i,dn) on a trial (the scan needs block2; --collect does not)
# ============================================================================

GZ_SIDE, GZ_NELEC, GZ_G = 3, (4, 4), (1.0, 0.5, 0.0)


def _gutzwiller_state(v, g, L):
    """P_g v in the Fock space (each basis state times g^(its doublons)), normalised, and <v|P_g^2|v>."""
    occ = cf.occupations(L)
    w = v * np.power(float(g), (occ[:, 0::2] * occ[:, 1::2]).sum(axis=1))
    weight = float(np.vdot(w, w).real)
    return w / np.sqrt(weight), weight


def test_gutzwiller_scan_needs_g_and_out_dir():
    from trot.gmps import gutzwiller_scan as gs

    with pytest.raises(SystemExit):
        gs.parse_args(["--out-dir", "x"])
    with pytest.raises(SystemExit):
        gs.parse_args(["--g", "0.5"])
    assert gs.parse_args(["--collect", "x"]).collect is not None


@pytest.fixture(scope="module")
def gutzwiller_run(tmp_path_factory):
    """The open 3x3 square, (4, 4) electrons: the U = 4 ground state (Fock space) as an exact real MPS, saved as the
    trial of the U = 8 problem with meta dmrg_u = 4 (as dmrg_trial_su2_block2.py --U 4 --trial-u 8 does), its own
    <S^z S^z> as the reference; scanned at g = 1, 0.5, 0 in one call, with itself as a --compare file and
    --save-trial."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    import scipy.sparse.linalg as sla

    from trot.gmps import gutzwiller_scan as gs
    from trot.gmps.trial_files import save_trial_file

    tmp = tmp_path_factory.mktemp("gutzwiller")
    L = GZ_SIDE * GZ_SIDE
    h1 = det.square_h1(GZ_SIDE)
    idx = cf.sector_indices(L, *GZ_NELEC)
    H4 = cf.hamiltonian(h1, 4.0)[idx][:, idx].real.tocsr()
    _, vectors = sla.eigsh(H4, k=1, which="SA", v0=np.ones(len(idx)))
    v = np.zeros(4**L)
    v[idx] = vectors[:, 0] / np.linalg.norm(vectors[:, 0])
    tensors, charges = cf.exact_mps(v, L, *GZ_NELEC, dtype=float)
    assert all(np.isrealobj(A) for A in tensors)
    np.testing.assert_allclose(np.real(cf.mps_vector(tensors)), v, atol=1e-12)
    H8 = cf.hamiltonian(h1, 8.0)
    parent = tmp / "parent.npz"
    save_trial_file(parent, tensors, charges, h1=h1, u=8.0, nelec=GZ_NELEC, energy=float(np.vdot(v, H8 @ v).real),
                    meta=dict(dmrg_u=4.0, trial_u=8.0))
    reference = tmp / "reference.npy"
    np.save(reference, np.real(cf.szsz_mixed(v, v, L)))
    out, trials = tmp / "scan", tmp / "trials"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("B2_SCRATCH", str(tmp / "b2"))
        mp.setenv("STACK_GB", "1")
        mp.setenv("OMP_NUM_THREADS", "2")
        gs.main(["--trial", str(parent), "--g", *[f"{g:g}" for g in GZ_G], "--reference", str(reference),
                 "--out-dir", str(out), "--compare", f"itself={parent}", "--save-trial", "--trial-dir", str(trials)])
    return dict(gs=gs, v=v, h1=h1, L=L, H8=H8, H4=cf.hamiltonian(h1, 4.0), out=out, trials=trials, tmp=tmp)


def test_gutzwiller_scan_matches_the_fock_space(gutzwiller_run):
    """Every g: the weight, the overlaps, both energies, C, C_x, <c+ c>, d_i, <S^2>, the natural occupations and the
    energy check against P_g v built in the Fock space; the correlation errors vanish at g = 1 (the reference is the
    parent's own <S^z S^z>) and not below; g = 0 has no double occupancy."""
    run = gutzwiller_run
    v, L = run["v"], run["L"]
    for g in GZ_G:
        w, weight = _gutzwiller_state(v, g, L)
        r = run["gs"].load_record(run["out"] / f"gutzwiller_g{g:g}.npz")
        fidelity = abs(np.vdot(v, w))
        assert r["g"] == g
        assert r["weight"] == pytest.approx(weight, rel=1e-9)
        assert r["fidelity"] == pytest.approx(fidelity, abs=1e-10)
        assert r["compare"]["itself"] == pytest.approx(fidelity, abs=1e-10)
        assert r["energy"] == pytest.approx(np.vdot(w, run["H8"] @ w).real, abs=1e-8)
        assert r["energy_dmrg"] == pytest.approx(np.vdot(w, run["H4"] @ w).real, abs=1e-8)
        assert abs(r["energy_check"]) < 1e-8
        C = np.real(cf.szsz_mixed(w, w, L))
        spsm = np.real(cf.spsm_mixed(w, w, L))
        C_x = 0.25 * (spsm + spsm.T)
        np.fill_diagonal(C_x, np.diag(C))
        gamma = np.real(cf.one_body_mixed(w, w, L))
        double = np.array([np.vdot(w, cf.number(L, i, 0) @ (cf.number(L, i, 1) @ w)).real for i in range(L)])
        np.testing.assert_allclose(r["C"], C, atol=1e-8)
        np.testing.assert_allclose(r["C_x"], C_x, atol=1e-8)
        np.testing.assert_allclose(r["one_body"], gamma, atol=1e-8)
        np.testing.assert_allclose(r["double"], double, atol=1e-8)
        np.testing.assert_allclose(r["local_moment"], 3.0 * np.diag(C), atol=1e-8)
        np.testing.assert_allclose(r["holes"], 1.0 - np.diag(gamma[0]) - np.diag(gamma[1]), atol=1e-8)
        assert r["s2"] == pytest.approx(C.sum() + 2.0 * C_x.sum(), abs=1e-8)
        for s in (0, 1):
            occupations = np.clip(np.linalg.eigvalsh(gamma[s])[::-1], 0.0, 1.0)
            np.testing.assert_allclose(r["natural"][s], occupations, atol=1e-8)
            assert r["natural_stats"][s]["gap"] == pytest.approx(occupations[3] - occupations[4], abs=1e-8)
        metrics = r["metrics"]
        assert metrics["short_pairs"] == sum(len(i) for i, _ in budget.shell_pairs(GZ_SIDE).values())
        if g == 1.0:
            assert metrics["all"] < 1e-8 and metrics["short"] < 1e-8 and metrics["relative_short"] < 1e-6
        else:
            assert metrics["all"] > 1e-4
        if g == 0.0:
            assert np.abs(r["double"]).max() < 1e-10


def test_gutzwiller_saved_trials_are_the_projected_states(gutzwiller_run):
    """--save-trial: <parent>_g<g>.npz holds P_g v (overlap 1), the energy at U = 8, rdm1 = gamma^T, the npdm and the
    meta that ex_8x8_doped.py reads (spin_square for the rotation, gutzwiller_g, energy_at_dmrg_u)."""
    from trot.gmps.trial_files import read_trial_file

    run = gutzwiller_run
    v, L = run["v"], run["L"]
    for g in GZ_G:
        w, _ = _gutzwiller_state(v, g, L)
        trial = read_trial_file(run["trials"] / f"parent_g{g:g}.npz")
        x = cf.mps_vector(trial["tensors"])
        assert abs(np.vdot(x, w)) / np.linalg.norm(x) == pytest.approx(1.0, abs=1e-10)
        assert trial["u"] == 8.0 and trial["nelec"] == GZ_NELEC
        assert trial["energy"] == pytest.approx(np.vdot(w, run["H8"] @ w).real, abs=1e-8)
        gamma = np.real(cf.one_body_mixed(w, w, L))
        np.testing.assert_allclose(trial["rdm1"], np.stack([gamma[0].T, gamma[1].T]), atol=1e-8)
        np.testing.assert_allclose(trial["expectations"]["szsz"], np.real(cf.szsz_mixed(w, w, L)), atol=1e-8)
        meta = trial["meta"]
        assert meta["gutzwiller_g"] == g and meta["dmrg_u"] == 4.0
        assert meta["energy_at_dmrg_u"] == pytest.approx(np.vdot(w, run["H4"] @ w).real, abs=1e-8)
        record = run["gs"].load_record(run["out"] / f"gutzwiller_g{g:g}.npz")
        assert meta["spin_square"] == pytest.approx(record["s2"], abs=1e-12)


def test_gutzwiller_collect_tables_and_figures(gutzwiller_run, capsys):
    run = gutzwiller_run
    figure = run["tmp"] / "scan.pdf"
    run["gs"].main(["--collect", str(run["out"]), "--out", str(figure)])
    text = capsys.readouterr().out
    summary = json.loads((run["out"] / "summary.json").read_text())
    assert [row["g"] for row in summary["rows"]] == list(GZ_G)
    assert [row["compare"]["itself"] for row in summary["rows"]] == pytest.approx(
        [row["fidelity"] for row in summary["rows"]])
    assert "rel %" in text and "itself" in text
    for name in ("scan.pdf", "scan_holes.pdf", "scan_double.pdf", "scan_natural.pdf"):
        assert (run["tmp"] / name).exists(), name


# ============================================================================
# trial_point_group.py: C4v copies, characters, projected trials (block2 environment for the analysis)
# ============================================================================

PG_SIDE, PG_NELEC = 3, (4, 4)


def _fock_mode_permute(v, mode_perm, L):
    """The Fock-space image of v under c+_m -> c+_{mode_perm[m]}: each basis state's occupied modes mapped, the sign
    the parity of sorting them (test-only, from tests/helpers/complex_fock.py's basis, not from the code under test)."""
    occ = cf.occupations(L)
    nz = np.flatnonzero(np.abs(v) > 0)
    o = occ[nz]
    new = np.zeros_like(o)
    new[:, np.asarray(mode_perm)] = o
    index = (new[:, 0::2] + 2 * new[:, 1::2]) @ (4 ** (L - 1 - np.arange(L)))
    m = np.arange(2 * L)
    mask = ((m[:, None] < m[None, :]) & (np.asarray(mode_perm)[:, None] > np.asarray(mode_perm)[None, :])).astype(int)
    inversions = np.einsum("km,mn,kn->k", o, mask, o)
    out = np.zeros_like(v)
    out[index] = v[nz] * (-1.0) ** inversions
    return out


def _fock_site_permute(v, perm, L):
    return _fock_mode_permute(v, [2 * int(perm[m // 2]) + m % 2 for m in range(2 * L)], L)


def _fock_flip(v, L, N):
    """F = exp(-i pi S^x) = (-i)^N (up <-> down)."""
    return (-1.0) ** (N // 2) * _fock_mode_permute(v, [2 * (m // 2) + 1 - m % 2 for m in range(2 * L)], L)


@pytest.fixture(scope="module")
def point_group_run(tmp_path_factory):
    """The open 3x3, (4, 4) electrons: the ground state of H(U = 4) + a random site potential + a staggered field
    (no spatial symmetry, no spin-flip symmetry; Fock space) as an exact real MPS, saved as the trial of the U = 8
    problem (meta dmrg_u = 4); analysed without truncation (every 1D irrep projected and saved), and again with
    small bonds (swaps at 6, the projected trial at 6)."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    import scipy.sparse.linalg as sla

    from trot.gmps import trial_point_group as tpg
    from trot.gmps.trial_files import save_trial_file

    tmp = tmp_path_factory.mktemp("point_group")
    L = PG_SIDE * PG_SIDE
    h1 = det.square_h1(PG_SIDE)
    rng = np.random.default_rng(7)
    x, y = np.arange(L) % PG_SIDE, np.arange(L) // PG_SIDE
    stag = (-1.0) ** (x + y)
    H = cf.hamiltonian(h1, 4.0)
    for i in range(L):
        H = H + 0.3 * rng.standard_normal() * (cf.number(L, i, 0) + cf.number(L, i, 1))
        H = H + 0.4 * stag[i] * (cf.number(L, i, 0) - cf.number(L, i, 1))
    idx = cf.sector_indices(L, *PG_NELEC)
    _, vectors = sla.eigsh(H[idx][:, idx].real.tocsr(), k=1, which="SA", v0=np.ones(len(idx)))
    v = np.zeros(4**L)
    v[idx] = vectors[:, 0] / np.linalg.norm(vectors[:, 0])
    tensors, charges = cf.exact_mps(v, L, *PG_NELEC, dtype=float)
    H8, H4 = cf.hamiltonian(h1, 8.0), cf.hamiltonian(h1, 4.0)
    parent = tmp / "parent.npz"
    save_trial_file(parent, tensors, charges, h1=h1, u=8.0, nelec=PG_NELEC, energy=float(np.vdot(v, H8 @ v).real),
                    meta=dict(dmrg_u=4.0, trial_u=8.0))
    reference = tmp / "reference.npy"
    np.save(reference, np.real(cf.szsz_mixed(v, v, L)))
    out = tmp / "out"
    exact = ["--swap-max-bond", "100000", "--swap-tol", "1e-14", "--chi", "100000", "--sum-max-bond", "100000",
             "--tol", "1e-14"]
    perms = tpg.point_group(PG_SIDE)
    copies = {g: _fock_site_permute(v, perms[g], L) for g in tpg.OPERATIONS}
    projections = {}
    for irrep in tpg.CHARACTERS:
        P = tpg.dimension(irrep) / 8.0 * sum(tpg.chi(irrep, g) * copies[g] for g in tpg.OPERATIONS)
        projections[irrep] = P
    weights = {k: float(np.vdot(v, P).real) for k, P in projections.items()}
    N = sum(PG_NELEC)
    norm_F = 0.5 * (1.0 + np.vdot(v, _fock_flip(v, L, N)).real)
    weights_effective = {k: float(0.5 * np.vdot(v, P + _fock_flip(P, L, N)).real / norm_F)
                         for k, P in projections.items()}
    small_irrep = max(("A1", "A2", "B1", "B2"), key=weights.get)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("B2_SCRATCH", str(tmp / "b2"))
        mp.setenv("STACK_GB", "1")
        mp.setenv("OMP_NUM_THREADS", "2")
        tpg.main(["--trial", str(parent), "--label", "exact", "--out-dir", str(out), *exact, "--min-weight", "0",
                  "--save", "all", "--trial-dir", str(tmp / "trials"), "--reference", str(reference)])
        tpg.main(["--trial", str(parent), "--label", "small", "--out-dir", str(out), "--swap-max-bond", "6",
                  "--chi", "6", "--sum-max-bond", "12", "--irreps", small_irrep, "--save", "best",
                  "--trial-dir", str(tmp / "trials_small"), "--reference", str(reference)])
    return dict(tpg=tpg, v=v, L=L, H8=H8, H4=H4, out=out, tmp=tmp, copies=copies, projections=projections,
                weights=weights, weights_effective=weights_effective, small_irrep=small_irrep)


def test_point_group_operations_and_their_table():
    from trot.gmps import trial_point_group as tpg

    perms = tpg.point_group(4)
    tpg.check_group(perms, det.square_h1(4))  # the identities and h1's symmetry
    assert sorted(tuple(p) for p in perms.values()) == sorted({tuple(p) for p in perms.values()})  # 8 distinct
    table, names = tpg.group_tables(perms)
    assert all(sorted(row) == list(range(8)) for row in table)  # a Latin square: a group
    for irrep in tpg.CHARACTERS:  # orthogonality of the characters
        for other in tpg.CHARACTERS:
            dot = sum(tpg.chi(irrep, g) * tpg.chi(other, g) for g in tpg.OPERATIONS)
            assert dot == (8 if irrep == other else 0)
    with pytest.raises(SystemExit):
        tpg.check_group(perms, det.square_h1(4) + np.diag(np.arange(16.0)))  # a potential that breaks them


def test_point_group_characters_weights_and_energies_match_the_fock_space(point_group_run):
    run = point_group_run
    tpg, v, L = run["tpg"], run["v"], run["L"]
    r = json.loads((run["out"] / "point_group_exact.json").read_text())
    N = sum(PG_NELEC)
    Fv = _fock_flip(v, L, N)
    assert r["gram_error"] < 1e-10
    assert r["copies"]["sigma_x"]["swaps"] == 9 and r["copies"]["sigma_d"]["swaps"] == 9
    assert r["copies"]["C4"]["swaps"] == 9 and r["copies"]["sigma_d"]["discarded"] < 1e-20
    e_T = np.vdot(v, run["H8"] @ v).real
    for g in tpg.OPERATIONS:  # exact copies have the trial's energy (H commutes with R_g)
        assert r["copies"][g]["energy"] == pytest.approx(e_T, abs=1e-8), g
        assert abs(r["copies"][g]["energy_error"]) < 1e-8, g
    assert not r["singlet"]
    for g in tpg.OPERATIONS:
        Rv = run["copies"][g]
        assert r["characters"][g] == pytest.approx(np.vdot(v, Rv).real, abs=1e-10), g
        assert r["characters_flip"][g] == pytest.approx(np.vdot(Fv, Rv).real, abs=1e-10), g
        assert r["h"][g] == pytest.approx(np.vdot(v, run["H8"] @ Rv).real, abs=1e-8), g
        assert r["h_flip"][g] == pytest.approx(np.vdot(Fv, run["H8"] @ Rv).real, abs=1e-8), g
    assert sum(r["weights"].values()) == pytest.approx(1.0, abs=1e-10)
    norm_F = 0.5 * (1.0 + np.vdot(v, Fv).real)
    for irrep, P in run["projections"].items():
        w = np.vdot(v, P).real
        PF = 0.5 * (P + _fock_flip(P, L, N))
        w_eff = np.vdot(v, PF).real / norm_F
        assert r["weights"][irrep] == pytest.approx(w, abs=1e-10), irrep
        assert r["weights_effective"][irrep] == pytest.approx(w_eff, abs=1e-10), irrep
        if w > 1e-6:
            assert r["energies"][irrep] == pytest.approx(np.vdot(v, run["H8"] @ P).real / w, abs=1e-7), irrep
        if w_eff > 1e-6:
            assert r["energies_effective"][irrep] == pytest.approx(
                np.vdot(v, run["H8"] @ PF).real / (w_eff * norm_F), abs=1e-7), irrep


def test_point_group_projected_trials_are_the_fock_projections(point_group_run):
    """Exact run: every 1D irrep with weight > 1e-8 projected; fidelity 1, <H> at U = 8 and 4, <S^2> and the symmetry
    of the densities and correlations as P v in the Fock space; the saved trial files hold P v."""
    from trot.gmps.trial_files import read_trial_file

    run = point_group_run
    v, L = run["v"], run["L"]
    r = json.loads((run["out"] / "point_group_exact.json").read_text())
    projected = r["projections"]
    assert set(projected) == {g for g in ("A1", "A2", "B1", "B2")
                              if run["weights"][g] > 1e-8 and run["weights_effective"][g] > 1e-8}
    assert projected  # the random parent has weight in some 1D irrep
    for irrep, p in projected.items():
        P = run["projections"][irrep]
        Pn = P / np.linalg.norm(P)
        assert p["fidelity"] == pytest.approx(1.0, abs=1e-9), irrep
        assert p["exact_norm2"] == pytest.approx(run["weights"][irrep], abs=1e-10)
        assert p["energy"] == pytest.approx(np.vdot(Pn, run["H8"] @ Pn).real, abs=1e-8), irrep
        assert p["energy_dmrg"] == pytest.approx(np.vdot(Pn, run["H4"] @ Pn).real, abs=1e-8), irrep
        C = np.real(cf.szsz_mixed(Pn, Pn, L))
        spsm = np.real(cf.spsm_mixed(Pn, Pn, L))
        C_x = 0.25 * (spsm + spsm.T)
        np.fill_diagonal(C_x, np.diag(C))
        assert p["s2"] == pytest.approx(C.sum() + 2.0 * C_x.sum(), abs=1e-8)
        assert max(max(a["density"], a["szsz"]) for a in p["asymmetry"].values()) < 1e-8, irrep
        trial = read_trial_file(run["tmp"] / "trials" / f"parent_pg{irrep}.npz")
        x = cf.mps_vector(trial["tensors"])
        assert abs(np.vdot(x, Pn)) / np.linalg.norm(x) == pytest.approx(1.0, abs=1e-9), irrep
        assert trial["energy"] == pytest.approx(p["energy"], abs=1e-10)
        assert trial["meta"]["point_group_irrep"] == irrep and trial["meta"]["dmrg_u"] == 4.0
    parent = r["parent_observables"]
    assert max(max(a["density"], a["szsz"]) for a in parent["asymmetry"].values()) > 1e-3  # the parent breaks them


def test_point_group_compressed_trial_reports_its_fidelity(point_group_run):
    """Small bonds: the swaps truncate (discarded > 0, bonds made by the swaps <= 6), the projected trial has bond
    <= 6, its printed fidelity lies in (0, 1] (overlap with the projection of the truncated copies), and the saved
    file holds the measured state: its Fock-space energy is the one recorded."""
    from trot.gmps.trial_files import read_trial_file

    run = point_group_run
    irrep = run["small_irrep"]
    r = json.loads((run["out"] / "point_group_small.json").read_text())
    assert r["copies"]["sigma_d"]["discarded"] > 0 and r["copies"]["sigma_d"]["largest_during"] <= 6
    # a truncated copy is another state: its own energy differs from the trial's, the partner (C2 of it) shares it
    assert abs(r["copies"]["sigma_d"]["energy_error"]) > 1e-8
    assert r["copies"]["sigma_d'"]["energy_error"] == r["copies"]["sigma_d"]["energy_error"]
    assert r["copies"]["E"]["energy_error"] == 0.0 and r["copies"]["C2"]["energy_error"] == 0.0
    p = r["projections"][irrep]
    assert p["bond"] <= 6 and 0.0 < p["fidelity"] <= 1.0 + 1e-12
    trial = read_trial_file(run["tmp"] / "trials_small" / f"parent_pg{irrep}.npz")
    assert max(A.shape[2] for A in trial["tensors"]) <= 6
    x = cf.mps_vector(trial["tensors"])
    xn = x / np.linalg.norm(x)
    assert trial["energy"] == pytest.approx(np.vdot(xn, run["H8"] @ xn).real, abs=1e-8)
    assert p["energy"] == pytest.approx(trial["energy"], abs=1e-10)


def test_point_group_collect_table(point_group_run, capsys):
    run = point_group_run
    run["tpg"].main(["--collect", str(run["out"])])
    text = capsys.readouterr().out
    rows = json.loads((run["out"] / "summary.json").read_text())
    assert sorted(row["label"] for row in rows) == ["exact", "small"]
    assert "exact" in text and "small" in text and "(T)" in text and "dE copy" in text


def test_point_group_of_a_determinant_matches_the_fock_space(tmp_path, capsys):
    """The NumPy path (2026-12-08, --trial an npz with Ca, Cb): a generic UHF determinant on the open 3x3 (4 + 4
    random, non-orthonormal orbitals, U = 8). Its <D|H|D>, the characters with and without the spin flip (F D =
    +SD(Cb, Ca) checked against F = exp(-i pi S^x) in the Fock space), <D|H R_g|D>, every irrep's plain and effective
    weight and energy, the exact copies (Gram error ~0) and each projection (fidelity 1, its <H>, <S^2>, one-body
    matrices and <S^z S^z>, no asymmetry left) equal the Fock-space ones; the parent's <S^2> is
    det_cpmc_8x8.spin_square. A closed shell is a singlet with all its weight in A1. --collect lists both."""
    from trot.gmps import trial_point_group as tpg

    side, nelec, u = PG_SIDE, PG_NELEC, 8.0
    L, N = side * side, sum(PG_NELEC)
    h1 = det.square_h1(side)
    rng = np.random.default_rng(12)
    Ca, Cb = (rng.standard_normal((L, k)) for k in nelec)
    np.savez(tmp_path / "det.npz", Ca=Ca, Cb=Cb)
    v = cf.sd_vector(*(np.linalg.qr(C)[0] for C in (Ca, Cb)))
    v = v / np.linalg.norm(v)
    H = cf.hamiltonian(h1, u)
    Fv = _fock_flip(v, L, N)
    perms = tpg.point_group(side)
    copies = {g: _fock_site_permute(v, perms[g], L) for g in tpg.OPERATIONS}
    reference = tmp_path / "reference.npy"
    np.save(reference, np.real(cf.szsz_mixed(v, v, L)))
    out = tmp_path / "out"
    tpg.main(["--trial", str(tmp_path / "det.npz"), "--label", "det", "--out-dir", str(out), "--min-weight", "0",
              "--reference", str(reference), "--u", str(u)])
    r = json.loads((out / "point_group_det.json").read_text())
    assert r["kind"] == "determinant" and r["gram_error"] < 1e-10 and not r["singlet"]
    assert r["parent_energy"] == pytest.approx(np.vdot(v, H @ v).real, abs=1e-8)
    assert r["parent_observables"]["s2"] == pytest.approx(det.spin_square(Ca, Cb), abs=1e-10)
    for g in tpg.OPERATIONS:
        Rv = copies[g]
        assert r["characters"][g] == pytest.approx(np.vdot(v, Rv).real, abs=1e-10), g
        assert r["characters_flip"][g] == pytest.approx(np.vdot(Fv, Rv).real, abs=1e-10), g
        assert r["h"][g] == pytest.approx(np.vdot(v, H @ Rv).real, abs=1e-8), g
        assert r["h_flip"][g] == pytest.approx(np.vdot(Fv, H @ Rv).real, abs=1e-8), g
    norm_F = 0.5 * (1.0 + np.vdot(v, Fv).real)
    expected, maps = set(), np.load(out / "point_group_det.npz")
    for irrep in tpg.CHARACTERS:
        P = tpg.dimension(irrep) / 8.0 * sum(tpg.chi(irrep, g) * copies[g] for g in tpg.OPERATIONS)
        w = np.vdot(v, P).real
        PF = 0.5 * (P + _fock_flip(P, L, N))
        w_eff = np.vdot(v, PF).real / norm_F
        assert r["weights"][irrep] == pytest.approx(w, abs=1e-10), irrep
        assert r["weights_effective"][irrep] == pytest.approx(w_eff, abs=1e-10), irrep
        if w > 1e-6:
            assert r["energies"][irrep] == pytest.approx(np.vdot(v, H @ P).real / w, abs=1e-7), irrep
        if w_eff > 1e-6:
            assert r["energies_effective"][irrep] == pytest.approx(np.vdot(v, H @ PF).real / (w_eff * norm_F),
                                                                   abs=1e-7), irrep
        if tpg.dimension(irrep) != 1 or w < 1e-8:
            continue
        expected.add(irrep)
        p = r["projections"][irrep]
        Pn = P / np.linalg.norm(P)
        assert p["fidelity"] == 1.0 and p["exact_norm2"] == pytest.approx(w, abs=1e-10)
        assert p["energy"] == pytest.approx(np.vdot(Pn, H @ Pn).real, abs=1e-8), irrep
        assert p["energy"] == pytest.approx(r["energies"][irrep], abs=1e-8), irrep
        C = np.real(cf.szsz_mixed(Pn, Pn, L))
        spsm = np.real(cf.spsm_mixed(Pn, Pn, L))
        C_x = 0.25 * (spsm + spsm.T)
        np.fill_diagonal(C_x, np.diag(C))
        assert p["s2"] == pytest.approx(C.sum() + 2.0 * C_x.sum(), abs=1e-8), irrep
        np.testing.assert_allclose(maps[f"proj_{irrep}_C"], C, atol=1e-10)
        np.testing.assert_allclose(maps[f"proj_{irrep}_C_x"], C_x, atol=1e-10)
        np.testing.assert_allclose(maps[f"proj_{irrep}_one_body"], np.real(cf.one_body_mixed(Pn, Pn, L)), atol=1e-10)
        assert max(max(a["density"], a["szsz"]) for a in p["asymmetry"].values()) < 1e-8, irrep
    assert set(r["projections"]) == expected and expected  # every 1D irrep with weight (--min-weight 0)

    free = det.free_electron_orbitals(h1, (3, 3))
    np.savez(tmp_path / "closed.npz", Ca=free[0], Cb=free[1])
    tpg.main(["--trial", str(tmp_path / "closed.npz"), "--label", "closed", "--out-dir", str(out), "--reference",
              str(reference)])
    closed = json.loads((out / "point_group_closed.json").read_text())
    assert closed["singlet"] and closed["weights"]["A1"] == pytest.approx(1.0, abs=1e-10)
    assert set(closed["projections"]) == {"A1"}
    capsys.readouterr()
    tpg.main(["--collect", str(out)])
    text = capsys.readouterr().out
    rows = json.loads((out / "summary.json").read_text())
    assert sorted(row["label"] for row in rows) == ["closed", "det"] and "closed" in text and "(T)" in text


# ============================================================================
# szszdiag and the szsz part of reweight (2026-12-07)
# ============================================================================

def _neel_like(side, amplitude=0.25, decay=0.6):
    """C_ij = s_ij a exp(-|d| / decay) with s_ij = (-1)^(x_i+y_i+x_j+y_j): antiferromagnetic, symmetric."""
    n = side * side
    x, y = np.arange(n) % side, np.arange(n) // side
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    return budget.af_sign(side) * amplitude * np.exp(-d / decay)


def _mps_run(folder, trial_file, blocks, energy=-10.0):
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({"trial_file": str(trial_file), "rotation_degrees": 0.0}))
    np.savez(folder / "result.npz", energy=energy, energy_err=0.01)
    np.savez(folder / "szsz_blocks.npz", szsz_blocks=blocks, block_weights=np.ones(len(blocks)), n_eql=0)


def test_szszdiag_separates_trial_and_walker_errors(tmp_path, capsys):
    """A singlet-like trial with half the reference's correlations and mixed blocks at 3/4 of them: the trial's signed
    error is -1/2 of the reference's AF strength, the mixed -1/4, the extrapolated 2 mixed - trial zero (the walkers'
    state exact). A second run equal to the reference except on the horizontal bonds between x = 1 and 2 (zero
    there): its bond profile shows that column only. The first run as --target-run gives the reference again."""
    side = 4
    ref = _neel_like(side)
    np.save(tmp_path / "ref.npy", ref)
    trial_file = tmp_path / "trial.npz"
    np.savez(trial_file, expect_szsz=0.5 * ref, expect_spsm=2.0 * (0.5 * ref), energy=-7.5)
    eps = 1e-3 * np.sign(_neel_like(side, decay=5.0))
    blocks = np.stack([0.75 * ref + (eps if k % 2 else -eps) for k in range(10)])
    _mps_run(tmp_path / "half", trial_file, blocks)
    walled = ref.copy()
    idx = np.arange(side * side).reshape(side, side)
    walled[idx[:, 1], idx[:, 2]] = walled[idx[:, 2], idx[:, 1]] = 0.0
    _mps_run(tmp_path / "wall", trial_file, np.broadcast_to(walled, (10, side * side, side * side)).copy())
    out = tmp_path / "diag.pdf"
    budget.main(["szszdiag", f"half={tmp_path / 'half'}", f"wall={tmp_path / 'wall'}", "--reference",
                 str(tmp_path / "ref.npy"), "--target-run", f"t={tmp_path / 'half'}", "--extrapolated", "--out",
                 str(out)])
    text = capsys.readouterr().out
    assert "<T|H|T> -7.5000" in text and "E -10.0000(0.0100)" in text
    with np.load(out.with_suffix(".npz")) as z:
        tables = json.loads(str(z["tables"]))
        h_mixed = z["wall__mixed_h"]
    strength = budget.walker_shell_means(ref[None])[0]  # AF strength of the reference per shell
    assert np.all(strength > 0)
    for target in ("D32k", "extrap:t"):
        assert tables[f"half|{target}|trial"]["signed"] == pytest.approx(-0.5 * strength, abs=1e-12)
        assert tables[f"half|{target}|mixed"]["signed"] == pytest.approx(-0.25 * strength, abs=1e-12)
        assert tables[f"half|{target}|extrapolated"]["signed"] == pytest.approx(np.zeros(5), abs=1e-12)
        assert tables[f"half|{target}|mixed"]["l1"] == pytest.approx(0.25 * np.abs(strength), abs=1e-12)
        assert tables[f"half|{target}|mixed"]["err"][0] > 0  # the alternating noise between bins
    nn = ref[0, 1]  # a nearest-neighbour reference value (negative)
    assert h_mixed[:, 1] == pytest.approx(np.full(side, -abs(nn)), abs=1e-12)  # AF weakened on that column only
    assert np.abs(np.delete(h_mixed, 1, axis=1)).max() < 1e-12
    assert out.exists()


def test_reweight_also_reweights_the_walkers_szsz(tmp_path, capsys):
    """Walkers' szsz c_k times the reference: the AF-signed shell means go from mean(c) to sum r c / sum r."""
    side = 4
    ref = _neel_like(side)
    c = np.array([0.5, 1.0, 1.5, 2.0])
    r = np.array([1.0, 2.0, 3.0, 4.0])
    np.savez(tmp_path / "m64_dense.npz", **{"fused_energies@1": np.zeros(4),
                                           "fused_szsz@1": c[:, None, None] * ref[None]})
    np.savez(tmp_path / "ov16.npz", overlaps=np.ones(4))
    np.savez(tmp_path / "ov32.npz", overlaps=r)
    budget.main(["reweight", str(tmp_path / "m64_dense.npz"), "--prop", str(tmp_path / "ov16.npz"), "--better",
                 str(tmp_path / "ov32.npz")])
    text = capsys.readouterr().out
    short = budget.walker_shell_means(ref[None])[0][-1]
    plain, weighted = c.mean() * short, (r * c).sum() / r.sum() * short
    assert f"short {plain:+.5f} -> {weighted:+.5f} ({weighted - plain:+.5f}" in text


def test_szszdiag_drops_outlier_blocks(tmp_path, capsys):
    """Ten blocks at 3/4 of the reference (tiny alternating noise) and one wild block: the outlier is named, the plain
    mixed mean is pulled away, 'mixed clean' and the per-pair median are the clean value."""
    side = 4
    ref = _neel_like(side)
    np.save(tmp_path / "ref.npy", ref)
    trial_file = tmp_path / "trial.npz"
    np.savez(trial_file, expect_szsz=0.5 * ref, expect_spsm=ref, energy=-7.5)
    eps = 1e-4 * np.sign(_neel_like(side, decay=5.0))
    blocks = [0.75 * ref + (eps if k % 2 else -eps) for k in range(10)]
    blocks.insert(4, 0.75 * ref + 3.0 * np.sign(ref))  # block 5: wildly antiferromagnetic
    _mps_run(tmp_path / "run", trial_file, np.stack(blocks))
    out = tmp_path / "diag.pdf"
    budget.main(["szszdiag", f"r={tmp_path / 'run'}", "--reference", str(tmp_path / "ref.npy"), "--out", str(out)])
    text = capsys.readouterr().out
    assert "1 blocks beyond 8 MAD (sampling blocks 5:" in text
    with np.load(out.with_suffix(".npz")) as z:
        tables = json.loads(str(z["tables"]))
    strength = budget.walker_shell_means(ref[None])[0]
    assert tables["r|D32k|mixed clean"]["signed"] == pytest.approx(-0.25 * strength, abs=1e-12)
    assert tables["r|D32k|mixed median"]["signed"] == pytest.approx(-0.25 * strength, abs=2e-4)
    assert tables["r|D32k|mixed"]["signed"][-1] > 0.1  # the plain mean is dominated by the wild block


# ============================================================================
# safire_run_to_npz.py (NumPy helpers; the export itself needs safiretools) and SAFIRE runs in szszdiag
# ============================================================================

def test_safire_export_helpers_match_the_fock_space_and_the_site_order():
    """pair_matrix reads SAFIRE's upper triangle (index iM - i(i-1)/2 + j - i); correlation_blocks gives 1/3 <S.S>,
    <S^z S^z> and <S^z_i> in trot's order (site (x, y): SAFIRE x L + y, trot y L + x); determinant_energy is the
    Fock-space <SD|H|SD> of a 3x3 determinant, with square_h1 the open square of det_cpmc_8x8."""
    from trot.gmps import safire_run_to_npz as sr

    n, M = 5, np.arange(25.0).reshape(5, 5)
    M = M + M.T
    flat = np.array([M[i, j] for i in range(n) for j in range(i, n)])  # row by row, i <= j
    assert sr.pair_matrix(flat, n) == pytest.approx(M)
    side = 3
    np.testing.assert_array_equal(sr.square_h1(side), det.square_h1(side))
    x, y = np.arange(9) % 3, np.arange(9) // 3
    saf = x * 3 + y  # SAFIRE's index of trot's site
    rng = np.random.default_rng(5)
    S_trot = rng.standard_normal((9, 9))
    S_trot = S_trot + S_trot.T
    S_saf = np.empty_like(S_trot)
    S_saf[np.ix_(saf, saf)] = S_trot
    assert sr.to_trot(S_saf, side) == pytest.approx(S_trot)
    tri = np.array([S_saf[i, j] for i in range(9) for j in range(i, 9)])
    spincorr = np.stack([np.stack([2.0 * tri, tri])])  # one bin: XY = 2 Z, so 1/3 <S.S> = Z
    rdm = np.zeros((1, 2, 9, 9))
    rdm[0, 0][np.diag_indices(9)] = np.linspace(0.1, 0.9, 9)  # n_up in SAFIRE's order
    ss3, zz, sz = sr.correlation_blocks(spincorr, rdm, side)
    assert ss3[0] == pytest.approx(S_trot) and zz[0] == pytest.approx(S_trot)
    assert sz[0] == pytest.approx(0.5 * np.linspace(0.1, 0.9, 9)[saf])
    full_rdm = np.stack([np.stack([S_saf, 2.0 * S_saf])]) + 1e-9j  # (1 bin, up / down, 9, 9), SAFIRE's order
    trot_rdm, imag = sr.onerdm_blocks(full_rdm, side)
    assert not np.iscomplexobj(trot_rdm) and imag == pytest.approx(1e-9)
    assert trot_rdm[0, 0] == pytest.approx(S_trot) and trot_rdm[0, 1] == pytest.approx(2.0 * S_trot)
    Ca, Cb = _neel_orbitals(0.7, nelec=(4, 4), side=3)
    v = cf.sd_vector(Ca, Cb)
    H = cf.hamiltonian(det.square_h1(3), 8.0)
    exact = np.vdot(v, H @ v).real / np.vdot(v, v).real
    assert sr.determinant_energy(Ca, Cb, sr.square_h1(3), 8.0) == pytest.approx(exact, abs=1e-10)
    assert sr.determinant_energy(2.0 * Ca, Cb @ np.array([[1.0, 0.5, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
                                 sr.square_h1(3), 8.0) == pytest.approx(exact, abs=1e-10)  # any normalisation


def test_szszdiag_reads_a_back_propagated_safire_run(tmp_path, capsys):
    """A SAFIRE-like folder (manifest estimator back-propagated, observable S.S/3, orbitals.npz, e_det): the rows are
    'BP', the trial's own correlations are its rotation-invariant (C + 2 C_x) / 3, e_det is the <T|H|T> printed, and no
    extrapolated rows appear without --extrapolated."""
    side, nelec = 4, (6, 6)
    ref = _neel_like(side)
    np.save(tmp_path / "ref.npy", ref)
    Ca, Cb = _neel_orbitals(0.5, nelec, side)
    run = tmp_path / "safire_u4"
    run.mkdir()
    np.savez(run / "orbitals.npz", Ca=Ca, Cb=Cb)
    np.savez(run / "result.npz", energy=-11.0, energy_err=0.02)
    np.savez(run / "szsz_blocks.npz", szsz_blocks=np.broadcast_to(ref, (8, 16, 16)).copy(), block_weights=np.ones(8),
             sampling=np.ones(8, bool), n_eql=0)
    (run / "manifest.json").write_text(json.dumps(dict(code="SAFIRE", estimator="back-propagated", observable="S.S/3",
                                                       rotation=0.0, trial="safire", nelec=list(nelec), side=side,
                                                       e_det=-6.25)))
    out = tmp_path / "diag.pdf"
    budget.main(["szszdiag", f"s={run}", "--reference", str(tmp_path / "ref.npy"), "--out", str(out)])
    text = capsys.readouterr().out
    assert "<T|H|T> -6.2500" in text and "estimator back-propagated (S.S/3)" in text
    with np.load(out.with_suffix(".npz")) as z:
        tables = json.loads(str(z["tables"]))
    C, C_x = budget.determinant_correlations(Ca, Cb)
    full = (C + 2.0 * C_x) / 3.0
    assert tables["s|D32k|trial"]["signed"] == pytest.approx(budget.walker_shell_means((full - ref)[None])[0],
                                                             abs=1e-12)
    assert tables["s|D32k|BP"]["signed"] == pytest.approx(np.zeros(5), abs=1e-12)
    assert not any(key.endswith("extrapolated") for key in tables)


def _anisotropic(side, amplitude=0.25, xi_x=0.5, xi_y=0.9):
    """C_ij = s_ij a exp(-sqrt((dx / xi_x)^2 + (dy / xi_y)^2)): antiferromagnetic, stronger along y (vertical bonds);
    symmetric under the axis mirrors and C2, not under C4 and the diagonal mirrors."""
    n = side * side
    x, y = np.arange(n) % side, np.arange(n) // side
    d = np.hypot((x[:, None] - x[None, :]) / xi_x, (y[:, None] - y[None, :]) / xi_y)
    return budget.af_sign(side) * amplitude * np.exp(-d)


def test_aniso_orientation_energies_and_walker_shifts(tmp_path, capsys):
    """A reference stronger on vertical bonds; a trial (_szsz.npz with a one-body matrix) at half of it transposed
    (stronger on horizontal bonds), and a run whose mixed blocks are 3/4 of the transposed reference (+- alternating
    noise). aniso: the reference's nn means, its breaking of C4 and the diagonal mirrors only; the trial matched to the
    transposed reference, with h and v swapped and half the breaking; the trial's kinetic energy per direction (-4 g
    per bond, 12 bonds each way), E_U = U sum (n/2 - 2 C_ii) and their sum = the saved energy; the walkers' shifts
    1/4 of the transposed reference's nn means, per direction, with a bin error."""
    side, n = 4, 16
    ref = _anisotropic(side)
    np.save(tmp_path / "ref.npy", ref)
    ref_t = budget.permuted(ref, budget.point_group(side)[budget.TRANSPOSE])
    (hi, hj), (vi, vj) = budget.nn_bonds(side)
    gamma = np.zeros((2, n, n))
    for s in (0, 1):
        gamma[s][np.diag_indices(n)] = 0.4
        gamma[s][hi, hj] = gamma[s][hj, hi] = 0.1
        gamma[s][vi, vj] = gamma[s][vj, vi] = 0.05
    trial_c = 0.5 * ref_t
    np.savez(tmp_path / "trial_szsz.npz", C=trial_c, C_x=trial_c, one_body=gamma, h1=det.square_h1(side), u=8.0,
             energy=12.0)
    eps = 1e-4 * np.sign(_neel_like(side, decay=5.0))
    blocks = np.stack([0.75 * ref_t + (eps if k % 2 else -eps) for k in range(10)])
    _mps_run(tmp_path / "run", tmp_path / "trial.npz", blocks, energy=-44.0)
    out = tmp_path / "aniso.pdf"
    budget.main(["aniso", f"run={tmp_path / 'run'}", f"file={tmp_path / 'trial_szsz.npz'}", "--reference",
                 str(tmp_path / "ref.npy"), "--out", str(out)])
    text = capsys.readouterr().out
    with np.load(out.with_suffix(".npz")) as z:
        tables = json.loads(str(z["tables"]))
    states = tables["states"]
    ref_h, ref_v = (float(a) for a in budget.af_nn(ref, side))
    assert ref_v > ref_h > 0
    r = states["reference ref"]
    assert r["af_h"] == pytest.approx(ref_h, abs=1e-12) and r["af_v"] == pytest.approx(ref_v, abs=1e-12)
    assert r["breaking"]["axis"] < 1e-12 and r["breaking"]["C2"] < 1e-12
    assert r["breaking"]["diag"] > 1e-3 and r["breaking"]["C4"] > 1e-3
    for label in ("run trial", "file"):
        s = states[label]
        assert s["orientation"] == "transposed" and s["d_transposed"] < s["d_given"]
        assert s["af_h"] == pytest.approx(0.5 * ref_v, abs=1e-12) and s["af_v"] == pytest.approx(0.5 * ref_h, abs=1e-12)
        assert s["breaking"]["diag"] == pytest.approx(0.5 * r["breaking"]["diag"], abs=1e-12)
        e = tables["energies"][label]
        assert e["kin_h"] == pytest.approx(-4.8) and e["kin_v"] == pytest.approx(-2.4)
        assert e["E_U"] == pytest.approx(8.0 * n * (0.4 - 2.0 * 0.5 * 0.25)) and e["total"] == pytest.approx(12.0)
    assert states["run mixed"]["af_h"] == pytest.approx(0.75 * ref_v, abs=1e-12)
    run = tables["runs"]["run"]
    assert run["shift_h"][0] == pytest.approx(0.25 * ref_v, abs=1e-12)
    assert run["shift_v"][0] == pytest.approx(0.25 * ref_h, abs=1e-12)
    assert run["anis"][0] == pytest.approx(0.75 * (ref_v - ref_h), abs=1e-12) and run["shift_h"][1] > 0
    assert "E - E_0" in text and "transposed" in text and out.exists()


def test_aniso_reads_a_determinant(tmp_path, capsys):
    """A determinant entry (2026-12-08, the SAFIRE UHF trials: Ca, Cb only): its state is 1/3 <S.S> of
    determinant_correlations, and table 3 splits its <D|H|D> at --u into the kinetic energy of the horizontal and
    vertical bonds (from its projectors) and E_U = U sum n_up n_dn, which add up to det_cpmc_8x8.determinant_energy."""
    side, n, u = 4, 16, 6.0
    rng = np.random.default_rng(13)
    Ca, Cb = rng.standard_normal((n, 7)), rng.standard_normal((n, 7))
    np.savez(tmp_path / "uhf.npz", Ca=Ca, Cb=Cb, rdm1=np.zeros((2, n, n)))  # pyscf's file also has rdm1
    np.save(tmp_path / "ref.npy", _anisotropic(side))
    out = tmp_path / "aniso.pdf"
    budget.main(["aniso", f"det={tmp_path / 'uhf.npz'}", "--reference", str(tmp_path / "ref.npy"), "--u", str(u),
                 "--out", str(out)])
    text = capsys.readouterr().out
    with np.load(out.with_suffix(".npz")) as z:
        tables = json.loads(str(z["tables"]))
        C, C_x = budget.determinant_correlations(Ca, Cb)
        np.testing.assert_allclose(z["det__C"], (C + 2.0 * C_x) / 3.0, atol=1e-12)
    P = [X @ np.linalg.solve(X.T @ X, X.T) for X in (Ca, Cb)]
    h1 = det.square_h1(side)
    (hi, hj), (vi, vj) = budget.nn_bonds(side)
    e = tables["energies"]["det"]
    assert e["kin_h"] == pytest.approx(sum(2.0 * np.sum(h1[hi, hj] * p[hi, hj]) for p in P), abs=1e-10)
    assert e["kin_v"] == pytest.approx(sum(2.0 * np.sum(h1[vi, vj] * p[vi, vj]) for p in P), abs=1e-10)
    assert e["E_U"] == pytest.approx(u * np.sum(np.diag(P[0]) * np.diag(P[1])), abs=1e-10)
    assert e["total"] == pytest.approx(det.determinant_energy(h1, Ca, Cb, u), abs=1e-10)
    assert "no one-body matrix" not in text and out.exists()
    s = tables["states"]["det"]  # the determinant's occupations: d = n_up n_dn, natural occupations 0 / 1
    assert s["double_mean"] == pytest.approx(np.mean(np.diag(P[0]) * np.diag(P[1])), abs=1e-12)
    assert s["natural"][0]["fractional"] == 0 and s["natural"][0]["gap"] == pytest.approx(1.0, abs=1e-10)


def test_aniso_reads_a_back_propagated_safire_run_with_its_one_body_matrix(tmp_path, capsys):
    """A SAFIRE-like run folder (safire_run_to_npz.py's files: back-propagated 1/3 <S.S> and OneRDM bins, orbitals.npz,
    e_det) next to an MPS-CPMC run: its estimate row is 'BP' (the MPS one 'mixed'); the BP holes, double occupancy
    (n/2 - 2 C_ii) and natural occupations come from the averaged OneRDM; table 3 gives the BP kinetic energy per
    bond direction and E_U with bin errors (the OneRDM bins carry a ramp of noise that averages out); the trial row is
    the determinant's."""
    side, n, nelec, u = 4, 16, (6, 6), 8.0
    ref = _neel_like(side)
    np.save(tmp_path / "ref.npy", ref)
    Ca, Cb = _neel_orbitals(0.5, nelec, side)
    P = np.stack([X @ np.linalg.solve(X.T @ X, X.T) for X in (Ca, Cb)])
    C, C_x = budget.determinant_correlations(Ca, Cb)
    full = (C + 2.0 * C_x) / 3.0
    h1 = det.square_h1(side)
    (hi, hj), (vi, vj) = budget.nn_bonds(side)
    noise = np.zeros((n, n))
    noise[hi, hj] = noise[hj, hi] = 1e-3  # on the horizontal bonds only: kin_h moves, kin_v does not
    ramp = np.arange(8) - 3.5  # zero mean over the 8 bins
    rdm = np.stack([P + r * noise for r in ramp])
    run = tmp_path / "safire_u4"
    run.mkdir()
    np.savez(run / "orbitals.npz", Ca=Ca, Cb=Cb)
    np.savez(run / "result.npz", energy=-11.0, energy_err=0.02)
    np.savez(run / "szsz_blocks.npz", szsz_blocks=np.broadcast_to(full, (8, n, n)).copy(), onerdm_blocks=rdm,
             block_weights=np.ones(8), sampling=np.ones(8, bool), n_eql=0)
    (run / "manifest.json").write_text(json.dumps(dict(code="SAFIRE", estimator="back-propagated", observable="S.S/3",
                                                       rotation=0.0, trial="safire", nelec=list(nelec), side=side,
                                                       e_det=-6.25)))
    trial_file = tmp_path / "trial.npz"
    np.savez(trial_file, expect_szsz=0.5 * ref, expect_spsm=ref, energy=-7.5)
    _mps_run(tmp_path / "mps", trial_file, np.broadcast_to(0.75 * ref, (10, n, n)).copy())
    out = tmp_path / "aniso.pdf"
    budget.main(["aniso", f"s={run}", f"m={tmp_path / 'mps'}", "--reference", str(tmp_path / "ref.npy"), "--bin", "2",
                 "--out", str(out)])
    text = capsys.readouterr().out
    with np.load(out.with_suffix(".npz")) as z:
        tables = json.loads(str(z["tables"]))
        np.testing.assert_allclose(z["s_BP__holes"], 1.0 - np.diag(P[0]) - np.diag(P[1]), atol=1e-12)
        np.testing.assert_allclose(z["s_BP__double"], np.diag(P[0]) * np.diag(P[1]), atol=1e-12)
        np.testing.assert_allclose(z["s_BP__one_body"], P, atol=1e-12)
        np.testing.assert_allclose(z["s_trial__one_body"], P, atol=1e-12)
        assert "m_mixed__C" in z.files and "m_mixed__one_body" not in z.files  # MPS-CPMC: no walker 1-RDM
    states, runs = tables["states"], tables["runs"]
    assert states["s BP"]["kind"] == "BP" and states["m mixed"]["kind"] == "mixed"
    assert runs["s"]["estimator"] == "BP" and runs["m"]["estimator"] == "mixed"
    # BP measures 1/3 <S.S>: the trial is compared in that observable (no <S^z S^z> 'seen' row), and here BP = trial
    assert "s trial seen" not in states
    for q in ("shift_h", "shift_v", "shift_hv"):
        assert runs["s"][q][0] == pytest.approx(0.0, abs=1e-12), q
    assert states["s BP"]["natural"][0]["fractional"] == 0
    e = tables["energies"]["s BP"]
    assert e["kin_h"] == pytest.approx(sum(2.0 * np.sum(h1[hi, hj] * p[hi, hj]) for p in P), abs=1e-10)
    assert e["kin_v"] == pytest.approx(sum(2.0 * np.sum(h1[vi, vj] * p[vi, vj]) for p in P), abs=1e-10)
    assert e["E_U"] == pytest.approx(u * np.sum(np.diag(P[0]) * np.diag(P[1])), abs=1e-10)
    assert e["kin_h_err"] > 0 and e["kin_v_err"] == pytest.approx(0.0, abs=1e-12)
    assert "the estimates with a one-body matrix" in text and "5. occupations" in text and "[BP," in text


# ============================================================================
# walker_symmetry_probe.py: the point group applied to the walkers
# ============================================================================

def test_walker_symmetry_probe_matches_the_fock_space(tmp_path, capsys):
    """walker_symmetry_probe.py on the open 3x3 at (4, 4): a trial without spatial symmetry (the ground state of H(U =
    4) + a random site potential + a staggered field, saved for U = 8 and used turned by 90 degrees as production) and
    four random walker determinants (one of them twice: measured once, counted twice), measured by two jobs (E; the
    other seven operations) at an exact walker bond (64) and a truncating one (4), then combined. At the exact bond
    every image's overlap and local energy are the Fock-space <T|R_g W> and <T|H R_g W> / <T|R_g W> (the walker moved
    by explicit mode permutation), the self overlaps are <W|R_g W>, and every 1D irrep's symmetric overlap and local
    energy are those of the projected trial sum_g chi(g) R_g T built from the trial's own images (not the walker's:
    checks the inverse and the characters). {E, sigma_d} gives the + and - combinations; a set that is not a group is
    refused."""
    import scipy.sparse.linalg as sla

    from trot.gmps import trial_point_group as tpg
    from trot.gmps import walker_symmetry_probe as probe
    from trot.gmps.ex_6x6_doped_diag import load_trial
    from trot.gmps.trial_files import save_trial_file

    side, nelec = PG_SIDE, PG_NELEC
    L = side * side
    h1 = det.square_h1(side)
    rng = np.random.default_rng(23)
    stag = (-1.0) ** (np.arange(L) % side + np.arange(L) // side)
    H4 = cf.hamiltonian(h1, 4.0)
    for i in range(L):
        H4 = H4 + 0.3 * rng.standard_normal() * (cf.number(L, i, 0) + cf.number(L, i, 1))
        H4 = H4 + 0.4 * stag[i] * (cf.number(L, i, 0) - cf.number(L, i, 1))
    idx = cf.sector_indices(L, *nelec)
    _, vectors = sla.eigsh(H4[idx][:, idx].real.tocsr(), k=1, which="SA", v0=np.ones(len(idx)))
    v = np.zeros(4**L)
    v[idx] = vectors[:, 0] / np.linalg.norm(vectors[:, 0])
    tensors, charges = cf.exact_mps(v, L, *nelec, dtype=float)
    H8 = cf.hamiltonian(h1, 8.0)
    rdm1 = np.swapaxes(np.real(np.asarray(cf.one_body_mixed(v, v, L))), 1, 2)
    trial_file = save_trial_file(tmp_path / "trial.npz", tensors, charges, h1=h1, u=8.0, nelec=nelec, rdm1=rdm1,
                                 energy=float(np.vdot(v, H8 @ v).real))
    walkers = [tuple(np.linalg.qr(rng.standard_normal((L, n)))[0] for n in nelec) for _ in range(4)]
    order = [0, 1, 2, 1, 3]
    up, dn = (np.stack([walkers[k][s] for k in order]) for s in (0, 1))
    walker_file = tmp_path / "walkers_block0007.npz"
    np.savez(walker_file, up=up, dn=dn, block=7, energy=-10.0)

    common = ["--walkers", str(walker_file), "--trial-file", str(trial_file), "--side", str(side), "--bonds", "4", "64",
              "--measure-bond", "64", "--plan-file", "none"]
    images = [g for g in tpg.OPERATIONS if g != "E"]
    probe.main(common + ["--operations", "E", "--out", str(tmp_path / "e")])
    probe.main(common + ["--operations", *images, "--out", str(tmp_path / "rest")])
    assert not (tmp_path / "e_report.json").exists() and not (tmp_path / "rest_report.json").exists()
    capsys.readouterr()
    probe.main(["--combine", str(tmp_path / "e_values.npz"), str(tmp_path / "rest_values.npz"),
                "--out", str(tmp_path / "both")])
    text = capsys.readouterr().out
    assert "O_S / O_E" in text and "local energy at bond 64" in text

    values = probe.load_values(tmp_path / "e_values.npz", tmp_path / "rest_values.npz")
    assert values["operations"] == list(tpg.OPERATIONS) and values["bonds"] == [4, 64]
    rec = values["block0007"]
    assert list(rec["index"]) == [0, 1, 2, 4] and list(rec["counts"]) == [1, 2, 1, 1]
    trial, _, _ = load_trial(trial_file, 90.0, h1=h1, with_htrial=False)
    T = cf.mps_vector(trial.tensors)
    perms = tpg.point_group(side)
    for k, i in enumerate(rec["index"]):
        W = cf.sd_vector(up[i], dn[i])
        for g in tpg.OPERATIONS:
            Wg = _fock_site_permute(W, perms[g], L)
            overlap = np.vdot(T, Wg).real
            assert rec["ov"][g][64][k] == pytest.approx(overlap, abs=1e-10), g
            assert rec["ovm"][g][k] == pytest.approx(overlap, abs=1e-10), g
            assert rec["E"][g][k] == pytest.approx(np.vdot(T, H8 @ Wg).real / overlap, rel=1e-7, abs=1e-8), g
            assert rec["self"][g][k] == pytest.approx(np.vdot(W, Wg).real, abs=1e-10), g
            assert np.isfinite(rec["ov"][g][4][k]), g
    trial_images = {g: _fock_site_permute(T, perms[g], L) for g in tpg.OPERATIONS}
    combos = probe.combinations(list(tpg.OPERATIONS))
    assert sorted(label for label, _ in combos) == ["A1", "A2", "B1", "B2"]
    for label, chars in combos:
        PT = sum(c * trial_images[g] for g, c in chars.items())
        o_s, _ = probe.symmetric(rec, chars, 64)
        e_s, o_m = probe.symmetric_energy(rec, chars)
        for k, i in enumerate(rec["index"]):
            W = cf.sd_vector(up[i], dn[i])
            want = np.vdot(PT, W).real
            assert o_s[k] == pytest.approx(want, abs=1e-9), label
            assert o_m[k] == pytest.approx(want, abs=1e-9), label
            assert e_s[k] == pytest.approx(np.vdot(PT, H8 @ W).real / want, rel=1e-7, abs=1e-8), label
    report = json.loads((tmp_path / "both_report.json").read_text())
    assert set(report["populations"]["block0007"]["combos"]) == {"A1", "A2", "B1", "B2"}
    assert report["populations"]["block0007"]["walkers"] == 5 and report["populations"]["block0007"]["distinct"] == 4
    pair = probe.combinations(["E", "sigma_d"])
    assert [(label, chars) for label, chars in pair] == [("A1/B2", {"E": 1, "sigma_d": 1}),
                                                         ("A2/B1", {"E": 1, "sigma_d": -1})]
    with pytest.raises(SystemExit):
        probe.combinations(["E", "sigma_x", "sigma_d"])  # sigma_x sigma_d = C4 is missing

    # every smaller subgroup with its own sign characters (chi(C2) = -1 included), against the Fock space
    names = [name for name, _ in probe.subgroups(list(tpg.OPERATIONS))]
    assert names == ["{E, C2}", "{E, sigma_x}", "{E, sigma_y}", "{E, sigma_d}", "{E, sigma_d'}",
                     "{E, C4, C2, C4^3}", "{E, C2, sigma_x, sigma_y}", "{E, C2, sigma_d, sigma_d'}"]
    assert probe.sign_characters(["E", "C4", "C2", "C4^3"]) == [
        ("C4+ C2+ C4^3+", {"E": 1, "C4": 1, "C2": 1, "C4^3": 1}),
        ("C4- C2+ C4^3-", {"E": 1, "C4": -1, "C2": 1, "C4^3": -1})]
    assert len(probe.sign_characters(["E", "C2", "sigma_x", "sigma_y"])) == 4
    assert len(probe.sign_characters(list(tpg.OPERATIONS))) == 4  # A1 A2 B1 B2
    pop = report["populations"]["block0007"]
    assert len(report["subgroups"]) == 20 and set(pop["subgroups"]) == set(report["subgroups"])
    for label, chars in report["subgroups"].items():
        PT = sum(c * trial_images[g] for g, c in chars.items())
        o_s, _ = probe.symmetric(rec, chars, 64)
        e_s, _ = probe.symmetric_energy(rec, chars)
        for k, i in enumerate(rec["index"]):
            W = cf.sd_vector(up[i], dn[i])
            want = np.vdot(PT, W).real
            assert o_s[k] == pytest.approx(want, abs=1e-9), label
            assert e_s[k] == pytest.approx(np.vdot(PT, H8 @ W).real / want, rel=1e-7, abs=1e-8), label
    # the shift split by image adds up to E_S - E_E over the walkers both energies keep
    for kind in ("combos", "subgroups"):
        for label, c in pop[kind].items():
            chars = c["chars"]
            assert set(c["by_image"]) == {g for g in chars if g != "E"}, label
            e_s, _ = probe.symmetric_energy(rec, chars)
            e_s, e_e = (np.repeat(x, rec["counts"]) for x in (e_s, rec["E"]["E"]))
            keep = probe._kept(e_s) & probe._kept(e_e)
            assert c["by_image_kept"] == int(keep.sum()), label
            if keep.any():
                assert c["by_image_sum"] == pytest.approx(float(np.mean((e_s - e_e)[keep])), rel=1e-8, abs=1e-9), label
    assert "== summary" in text


def test_walker_symmetry_probe_merges_partial_and_old_value_files(tmp_path):
    """--combine of a job stopped early (sigma_d with bonds 16, 64 and its energies, not 128; C2 without energies) and
    an old-format file (E, written before the per-stage checkpoints: no meta "measured", every bond): C2 is left out,
    the bonds are those of every operation kept (16, 64), and the report runs on them."""
    from trot.gmps import walker_symmetry_probe as probe

    rng = np.random.default_rng(4)
    n, tag = 6, "block0100"
    index, counts = np.arange(n), np.array([1, 2, 1, 1, 3, 1])
    common = dict(tags=[tag], bonds=[16, 64, 128], measure_bond=64, trial_file="t.npz", rotation=90.0,
                  meta={tag: dict(file="walkers_block0100.npz", walkers=9, distinct=n, block=100, energy=-44.3)})

    def series():
        return rng.standard_normal(n) + 3.0

    partial = dict(common, **{tag: dict(index=index, counts=counts, self={"sigma_d": series(), "C2": series()},
                                        ov={"sigma_d": {16: series(), 64: series()}, "C2": {16: series()}},
                                        E={"sigma_d": series() - 47.0}, ovm={"sigma_d": series()})})
    probe.save_values(tmp_path / "partial_values.npz", partial)
    old = {f"{tag}__index": index, f"{tag}__counts": counts, f"{tag}__self__E": np.ones(n),
           f"{tag}__E__E": series() - 47.0, f"{tag}__ovm__E": series(),
           **{f"{tag}__ov__E__{b}": series() for b in (16, 64, 128)}}
    np.savez(tmp_path / "old_values.npz", meta=json.dumps(dict(common, operations=["E"])), **old)
    notes = []
    values = probe.load_values(tmp_path / "old_values.npz", tmp_path / "partial_values.npz",
                               tmp_path / "never_written_values.npz", log=notes.append)
    assert any("never_written_values.npz" in line for line in notes)
    assert values["operations"] == ["E", "sigma_d"] and values["bonds"] == [16, 64]
    assert any("C2" in line for line in notes) and any("[16, 64]" in line for line in notes)
    np.testing.assert_array_equal(values[tag]["ov"]["E"][64], old[f"{tag}__ov__E__64"])
    out = probe.report(values, 16, log=lambda line: None)
    assert set(out["populations"][tag]["combos"]) == {"A1/B2", "A2/B1"}
    assert out["populations"][tag]["walkers"] == 9
    assert out["populations"][tag]["subgroups"] == {} and out["subgroups"] == {}
    for c in out["populations"][tag]["combos"].values():
        assert set(c["by_image"]) == {"sigma_d"} and c["by_image_sum"] == pytest.approx(c["by_image"]["sigma_d"]["shift"])


def test_walker_symmetry_probe_reports_the_subgroups_of_an_incomplete_set():
    """--combine of jobs that do not make a group (E, C2, sigma_x, sigma_d: sigma_x sigma_d = C4 missing): no C4v
    combinations, the subgroups {E, C2}, {E, sigma_x}, {E, sigma_d} with both signs; with sigma_y added {E, C2,
    sigma_x, sigma_y} and its four sign characters join. Each image's shift is the mean of chi O_g (E_g - E_E) / O_S
    (checked by hand on {E, sigma_x} -), and an operation set with no group but {E} is refused."""
    from trot.gmps import walker_symmetry_probe as probe

    rng = np.random.default_rng(9)
    n, tag = 7, "block0060"
    counts = np.array([1, 1, 2, 1, 1, 3, 1])

    def values_of(operations):
        rec = dict(index=np.arange(n), counts=counts, self={}, E={}, ovm={}, ov={})
        for g in operations:
            rec["self"][g] = rng.standard_normal(n) * 0.1
            rec["ovm"][g] = rng.standard_normal(n) * (0.2 if g != "E" else 0.1) + (1.0 if g == "E" else 0.0)
            rec["E"][g] = rng.standard_normal(n) * 0.5 - 44.0
            rec["ov"][g] = {16: rec["ovm"][g] * (1 + 0.01 * rng.standard_normal(n)), 64: rec["ovm"][g]}
        return dict(tags=[tag], operations=probe.ordered(operations), bonds=[16, 64], measure_bond=64,
                    trial_file="t.npz", rotation=90.0, meta={tag: dict(file="w.npz", walkers=int(counts.sum()),
                                                                       distinct=n, block=60, energy=-44.3)}, **{tag: rec})

    lines = []
    values = values_of(["E", "C2", "sigma_x", "sigma_d"])
    out = probe.report(values, 16, log=lines.append)
    assert out["combinations"] == {} and out["populations"][tag]["combos"] == {}
    assert sorted(out["subgroups"]) == sorted(f"{{E, {g}}} {g}{s}" for g in ("C2", "sigma_x", "sigma_d") for s in "+-")
    assert any("not a group" in line for line in lines) and any(line.startswith("== summary") for line in lines)
    rec = values[tag]
    c = out["populations"][tag]["subgroups"]["{E, sigma_x} sigma_x-"]
    o_s = rec["ovm"]["E"] - rec["ovm"]["sigma_x"]
    e_s = (rec["ovm"]["E"] * rec["E"]["E"] - rec["ovm"]["sigma_x"] * rec["E"]["sigma_x"]) / o_s
    term = np.repeat(-rec["ovm"]["sigma_x"] * (rec["E"]["sigma_x"] - rec["E"]["E"]) / o_s, counts)
    keep = probe._kept(np.repeat(e_s, counts)) & probe._kept(np.repeat(rec["E"]["E"], counts))
    assert c["by_image"]["sigma_x"]["shift"] == pytest.approx(float(np.mean(term[keep])))
    assert c["by_image_sum"] == pytest.approx(float(np.mean(np.repeat(e_s - rec["E"]["E"], counts)[keep])))

    out = probe.report(values_of(["E", "C2", "sigma_x", "sigma_y", "sigma_d"]), 16, log=lambda line: None)
    assert out["combinations"] == {}
    assert sum(label.startswith("{E, C2, sigma_x, sigma_y}") for label in out["subgroups"]) == 4
    assert len(out["subgroups"]) == 4 * 2 + 4
    with pytest.raises(SystemExit):
        probe.report(values_of(["E", "C4"]), 16, log=lambda line: None)  # {E, C4} is not a group, {E} has no image


# ============================================================================
# trial_sum.py
# ============================================================================

@pytest.fixture(scope="module")
def trial_sum_run(tmp_path_factory):
    """Two trials of the open 3x3 at (4, 4) electrons for the U = 8 problem: A the ground state of H(U = 4) + a random
    site potential + a staggered field (no symmetry), B its diagonal-mirror image plus a little of a random state (so
    not exactly the image), both exact real MPS trial files (Fock space); trial_sum at the exact bond and at bond 6,
    both signs, every trial file saved."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    import scipy.sparse.linalg as sla

    from trot.gmps import trial_point_group as tpg
    from trot.gmps import trial_sum
    from trot.gmps.trial_files import save_trial_file

    tmp = tmp_path_factory.mktemp("trial_sum")
    L = PG_SIDE * PG_SIDE
    h1 = det.square_h1(PG_SIDE)
    rng = np.random.default_rng(5)
    x, y = np.arange(L) % PG_SIDE, np.arange(L) // PG_SIDE
    H = cf.hamiltonian(h1, 4.0)
    for i in range(L):
        H = H + 0.3 * rng.standard_normal() * (cf.number(L, i, 0) + cf.number(L, i, 1))
        H = H + 0.4 * (-1.0) ** (x[i] + y[i]) * (cf.number(L, i, 0) - cf.number(L, i, 1))
    idx = cf.sector_indices(L, *PG_NELEC)
    _, vectors = sla.eigsh(H[idx][:, idx].real.tocsr(), k=1, which="SA", v0=np.ones(len(idx)))
    a = np.zeros(4**L)
    a[idx] = vectors[:, 0] / np.linalg.norm(vectors[:, 0])
    b = np.real(_fock_site_permute(a, tpg.point_group(PG_SIDE)["sigma_d"], L))
    noise = np.zeros(4**L)
    noise[idx] = rng.standard_normal(len(idx))
    b = b + 0.2 * noise / np.linalg.norm(noise)
    b /= np.linalg.norm(b)
    H8 = cf.hamiltonian(h1, 8.0)
    files = {}
    for name, v in (("A", a), ("B", b)):
        tensors, charges = cf.exact_mps(v, L, *PG_NELEC, dtype=float)
        files[name] = tmp / name.lower() / f"{name}.npz"
        files[name].parent.mkdir()
        save_trial_file(files[name], tensors, charges, h1=h1, u=8.0, nelec=PG_NELEC,
                        energy=float(np.vdot(v, H8 @ v).real))
    np.save(tmp / "ref.npy", np.real(cf.szsz_mixed(a, a, L)))
    out = tmp / "out"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("B2_SCRATCH", str(tmp / "b2"))
        mp.setenv("STACK_GB", "1")
        mp.setenv("OMP_NUM_THREADS", "2")
        result = trial_sum.main(["--trial", str(files["A"]), "--partner", str(files["B"]), "--chi", "exact", "6",
                                 "--save", "all", "--out-dir", str(out), "--reference", str(tmp / "ref.npy")])
    return dict(L=L, h1=h1, a=a, b=b, H8=H8, result=result, out=out, files=files, tmp=tmp)


def _fock_kinetic(v, h1, L, side):
    """(horizontal, vertical) kinetic energy of the state v: sum over the bonds of h1_ij <c+_i c_j + c+_j c_i>, spins
    summed (tests/helpers/complex_fock.one_body_mixed, Fock space)."""
    G = np.real(cf.one_body_mixed(v, v, L))
    (hi, hj), (vi, vj) = budget.nn_bonds(side)
    g = G[0] + G[1]
    return (float(np.sum(h1[hi, hj] * (g[hi, hj] + g[hj, hi]))), float(np.sum(h1[vi, vj] * (g[vi, vj] + g[vj, vi]))))


def test_trial_sum_matrix_elements_and_exact_sums_match_the_fock_space(trial_sum_run):
    """<A|B>, <F A|A>, <F A|B>, <A|H|B> and the 2 x 2 energies of A +- B (plain and with the spin flip, (1 + F) X)
    against the Fock space; the inputs' kinetic energies by direction too."""
    r, a, b, H, L = (trial_sum_run[k] for k in ("result", "a", "b", "H8", "L"))
    N = sum(PG_NELEC)
    Fa, Fb = (np.real(_fock_flip(v, L, N)) for v in (a, b))
    m = r["overlaps"]
    assert m["ab"] == pytest.approx(np.dot(a, b), abs=1e-10)
    assert m["faa"] == pytest.approx(np.dot(Fa, a), abs=1e-10)
    assert m["fab"] == pytest.approx(np.dot(Fa, b), abs=1e-10)
    assert m["fba"] == pytest.approx(m["fab"], abs=1e-10)
    assert m["hab"] == pytest.approx(np.dot(a, np.real(H @ b)), abs=1e-8)
    assert m["hfab"] == pytest.approx(np.dot(Fa, np.real(H @ b)), abs=1e-8)
    for s in (1.0, -1.0):
        x = a + s * b
        y = x + np.real(_fock_flip(x, L, N))
        e = r["exact_from_inputs"][f"{s:+g}"]
        assert e["energy"] == pytest.approx(np.dot(x, np.real(H @ x)) / np.dot(x, x), abs=1e-8)
        assert e["energy_effective"] == pytest.approx(np.dot(y, np.real(H @ y)) / np.dot(y, y), abs=1e-8)
    kin_h, kin_v = _fock_kinetic(a, trial_sum_run["h1"], L, PG_SIDE)
    assert r["inputs"]["A"]["kin_h"] == pytest.approx(kin_h, abs=1e-8)
    assert r["inputs"]["A"]["kin_v"] == pytest.approx(kin_v, abs=1e-8)
    assert r["inputs"]["A"]["energy"] == pytest.approx(np.dot(a, np.real(H @ a)), abs=1e-8)


def test_trial_sum_fits_and_saved_files_match_the_fock_space(trial_sum_run):
    """At the exact bond (bond A + bond B) block2's fit is the sum itself: fidelity 1, the 2 x 2 energies. At bond 6
    the saved trial file is the fitted state: its overlap with A +- B is the reported fidelity, its <H> the reported
    energy, and the fit keeps less (fidelity < 1). One file per sign and bond in B's folder."""
    r, a, b, H, tmp = (trial_sum_run[k] for k in ("result", "a", "b", "H8", "tmp"))
    from trot.gmps.trial_files import read_trial_file

    for s in (1.0, -1.0):
        key = f"{s:+g}"
        exact = r["sums"][key]["exact"]
        assert exact["fidelity"] == pytest.approx(1.0, abs=1e-8)
        assert exact["energy"] == pytest.approx(r["exact_from_inputs"][key]["energy"], abs=1e-7)
        assert exact["energy_effective"] == pytest.approx(r["exact_from_inputs"][key]["energy_effective"], abs=1e-7)
        small = r["sums"][key]["6"]
        assert small["bond"] <= 6 and small["fidelity"] < 1.0 - 1e-6
        x = a + s * b
        for chi in ("exact", "6"):
            record = r["sums"][key][chi]
            path = Path(record["trial_file"])
            assert path.parent == tmp / "b" and path.exists()
            v = np.real(cf.mps_vector(read_trial_file(path)["tensors"]))
            assert abs(np.dot(v, x)) / (np.linalg.norm(v) * np.linalg.norm(x)) == pytest.approx(record["fidelity"],
                                                                                                abs=1e-8)
            assert np.dot(v, np.real(H @ v)) / np.dot(v, v) == pytest.approx(record["energy"], abs=1e-8)
    assert (trial_sum_run["out"] / "trial_sum_A_plus_b.json").exists()
