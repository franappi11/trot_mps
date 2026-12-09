"""hofstadter/su2_ground_state_dmrg.py: the SU(2) ground state of the pi/2-flux triangular Hofstadter-Hubbard YC cylinder
from scratch at any even electron number (the YC5x40 U scan of hofstadter/submit_u_scan.sh, with 2 holes and at half
filling), and the trial and CPMC pipeline after it.

The small model is the YC3 x 2 cylinder (6 sites), U = 8, with 2 holes ((N_up, N_dn) = (2, 2)) and at half filling
((3, 3)); every reference comes from tests/helpers/complex_fock.py (the lowest singlet of the Fock-space sector), never
from the code under test.

1. the DMRG run (seed, U ramp, bond ramp, noiseless half-sweeps to tol) ends at the Fock lowest singlet, with the run
   npz hofstadter_cylinder_trial.py reads: densities, holes per ring, the extrapolation points (both fillings);
2. checkpoints: a run stopped at --max-sweeps ("not converged") continues with a larger one without redoing its earlier
   stages, a finished run does nothing, another system on the same --out is refused, an odd electron number too;
3. the pipeline: hofstadter_cylinder_trial.py --su2-mps on the state (--n-up / --n-down, the compression path of the
   cmp200 trials) writes the trial file with the run's nelec and the state's energy, and run_mps_cpmc.py --trial-file
   with that (converged, uncompressed) trial gives the singlet energy to 1e-6 (both fillings).
"""

from trot import config

config.configure_once()

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import complex_fock as cf

HOFSTADTER = Path(__file__).resolve().parents[1] / "trot" / "gmps" / "hofstadter"
LX, LY, U = 2, 3, 8.0


def _small(holes):
    return ["--Lx", str(LX), "--Ly", str(LY), "--U", str(U), "--holes", str(holes), "--bond-dims", "32", "64",
            "--seed-sweeps", "6", "--u-steps", "2", "--ramp-sweeps", "2", "--bond-sweeps", "2", "--point-sweeps", "2",
            "--chunk", "2"]


def _nelec(holes):
    return ((LX * LY - holes) // 2,) * 2


def _with(argv, flag, *values):
    """argv with the values after flag replaced (as many as given)."""
    argv = list(argv)
    i = argv.index(flag) + 1
    argv[i:i + len(values)] = values
    return argv


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _h():
    from trot.ham.flux_lattices import triangular_flux_cylinder

    h1 = triangular_flux_cylinder(LX, LY, t=1.0, flux=np.pi / 2, phi_up=0.0, gauge="divic")  # the script's
    return h1[0] if h1.ndim == 3 else h1


def _lowest_singlet(h, u, nup, ndn):
    """(lowest singlet energy, lowest energy of the sector) of the Fock-space H: H in the S^2 = 0 subspace of the
    (nup, ndn) sector, S^2 = S- S+ there (S^z = 0)."""
    L = h.shape[0]
    idx = cf.sector_indices(L, nup, ndn)
    H = cf.hamiltonian(h, u)[idx][:, idx].toarray()
    splus = sum(cf.cdag(L, i, 0) @ cf.c(L, i, 1) for i in range(L))
    s2 = (splus.conj().T @ splus)[idx][:, idx].toarray()
    values, vectors = np.linalg.eigh(s2)
    singlets = vectors[:, np.abs(values) < 1e-8]
    assert singlets.shape[1] > 0
    return float(np.linalg.eigvalsh(singlets.conj().T @ H @ singlets)[0]), float(np.linalg.eigvalsh(H)[0])


def _run(script, mp, tmp, argv):
    mp.setenv("B2_SCRATCH", str(tmp / "b2"))
    mp.setenv("STACK_GB", "1")
    mp.setenv("OMP_NUM_THREADS", "2")
    script.main(argv)


@pytest.fixture(scope="module", params=[2, 0], ids=["holes2", "half_filling"])
def state(request, tmp_path_factory):
    """One converged run per filling: (holes, its --out stem, the Fock lowest singlet energy)."""
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    holes = request.param
    tmp = tmp_path_factory.mktemp(f"h{holes}")
    script = _load_module("su2_ground_state_dmrg", HOFSTADTER / "su2_ground_state_dmrg.py")
    out = tmp / f"gs_YC3x2_U8_h{holes}_su2"
    with pytest.MonkeyPatch.context() as mp:
        _run(script, mp, tmp, _small(holes) + ["--max-sweeps", "10", "--tol", "1e-9", "--out", str(out)])
    singlet, _ = _lowest_singlet(_h(), U, *_nelec(holes))
    return holes, out, singlet


def test_ground_state_is_the_fock_lowest_singlet(state):
    holes, out, singlet = state
    nelec = _nelec(holes)
    _, lowest = _lowest_singlet(_h(), U, *nelec)
    with np.load(out.with_name(out.name + ".npz"), allow_pickle=False) as data:
        run = {k: data[k] for k in data.files}
    assert [str(x) for x in run["done"]][-1] == "converged" and bool(run["converged"])
    assert float(run["expectation"]) == pytest.approx(singlet, abs=1e-8)
    assert float(run["energy"][-1]) == pytest.approx(singlet, abs=1e-8)  # the last noiseless half-sweep's
    assert singlet >= lowest - 1e-10
    assert int(run["n_elec"]) == sum(nelec) and int(run["holes"]) == holes and float(run["U"]) == U
    # the run npz of cylinder_pumping.py's format: spin-traced densities of the singlet, n_up = n_dn
    np.testing.assert_allclose(run["n_up"], run["n_dn"], atol=0)
    assert run["n_up"].sum() == pytest.approx(nelec[0], abs=1e-8)
    holes_ring = np.asarray(run["holes_per_ring"])
    assert holes_ring.shape == (LX,) and holes_ring.sum() == pytest.approx(holes, abs=1e-8)
    np.testing.assert_allclose(holes_ring, LY - 2 * run["n_up"].reshape(LX, LY).sum(axis=1), atol=1e-12)
    # the stages ran in order, the seed against the free fermions with the same electron number
    stages = [str(s) for s in run["h_stage"]]
    assert stages[:6] == ["seed"] * 6 and stages[6:8] == ["U1"] * 2
    assert [str(x) for x in run["done"]] == ["seed", "U1", "M32", "P32", "M64", "converged"]
    assert float(run["seed_relative"]) < 1e-5
    # one extrapolation point per bond but the last, plus the last's (from its noiseless half-sweeps)
    assert run["points"].shape == (1, 2) and run["fit_points"].shape == (2, 2)
    assert run["fit_points"][-1][1] == pytest.approx(run["energy"][-1], abs=0)
    assert np.isfinite(float(run["extrapolated"]))


def test_run_resumes_and_refuses_another_system(tmp_path, monkeypatch, capsys):
    pytest.importorskip("block2")
    pytest.importorskip("pyblock2")
    script = _load_module("su2_ground_state_dmrg", HOFSTADTER / "su2_ground_state_dmrg.py")
    small = _small(2)
    out = tmp_path / "gs_resume"
    npz = out.with_name(out.name + ".npz")

    def stages():
        with np.load(npz, allow_pickle=False) as data:
            return [str(s) for s in data["h_stage"]], [str(x) for x in data["done"]]

    _run(script, monkeypatch, tmp_path, small + ["--max-sweeps", "2", "--tol", "0", "--out", str(out)])
    history, done = stages()
    assert done[-1] == "not converged" and history.count("final") == 2
    # a larger --max-sweeps continues the noiseless half-sweeps only
    _run(script, monkeypatch, tmp_path, small + ["--max-sweeps", "4", "--tol", "0", "--out", str(out)])
    resumed, done = stages()
    assert resumed[:len(history)] == history and resumed.count("final") == 4 and resumed.count("seed") == 6
    assert done == ["seed", "U1", "M32", "P32", "M64", "not converged"]
    # finished: nothing to do, nothing changed
    capsys.readouterr()
    _run(script, monkeypatch, tmp_path, small + ["--max-sweeps", "4", "--tol", "0", "--out", str(out)])
    assert "nothing to do" in capsys.readouterr().out and stages()[0] == resumed
    # the same --out with another U, another bond schedule, or an odd electron number: refused
    with pytest.raises(SystemExit):
        _run(script, monkeypatch, tmp_path, _with(small, "--U", "9.0") + ["--max-sweeps", "6", "--out", str(out)])
    with pytest.raises(SystemExit):
        _run(script, monkeypatch, tmp_path, _with(small, "--bond-dims", "32", "48") + ["--max-sweeps", "6", "--out",
                                                                                       str(out)])
    with pytest.raises(SystemExit):
        script.parse_args(_with(small, "--holes", "1") + ["--out", str(tmp_path / "odd")])
    assert stages()[0] == resumed


def test_trial_file_and_cpmc(state, tmp_path, monkeypatch):
    """The pipeline of hofstadter/submit_u_scan.sh: the state loaded by hofstadter_cylinder_trial.py --su2-mps with
    --n-up / --n-down and compressed (here at a bond above the state's: no loss) without sweeps, as the cmp200 trials;
    the trial file has the run's nelec and the singlet energy, and CPMC with it (an eigenstate to the DMRG's accuracy)
    gives that energy."""
    from trot.gmps import run_mps_cpmc

    holes, out, singlet = state
    nelec = _nelec(holes)
    trial_script = _load_module("hofstadter_cylinder_trial", HOFSTADTER / "hofstadter_cylinder_trial.py")
    monkeypatch.setenv("B2_SCRATCH", str(tmp_path / "b2"))
    monkeypatch.setenv("STACK_GB", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    trial = tmp_path / f"yc3x2_U8_h{holes}_su2cmp64.npz"
    trial_script.main(["--Lx", str(LX), "--Ly", str(LY), "--su2-mps", str(out.with_name(out.name + "_mps")),
                       "--n-up", str(nelec[0]), "--n-down", str(nelec[1]), "--su2-bond", "64",
                       "--su2-noisy-sweeps", "0", "--su2-max-sweeps", "0",
                       "--su2-save-mps", str(tmp_path / "cmp_mps"), "--expectations", "one_body",
                       "--out", str(trial)])
    with np.load(trial, allow_pickle=False) as data:
        assert tuple(int(x) for x in data["nelec"]) == nelec
        assert float(data["energy"]) == pytest.approx(singlet, abs=1e-8)
        assert float(data["u"]) == U
    with np.load(tmp_path / "cmp.npz", allow_pickle=False) as data:  # the saved SU(2) trial state's run npz
        assert float(data["energy"][-1]) == pytest.approx(singlet, abs=1e-8)
        assert (2 * data["n_up"]).sum() == pytest.approx(sum(nelec), abs=1e-8)
    record = run_mps_cpmc.main(["--trial-file", str(trial), "--trial-chi", "16", "--chi-w", "0", "--walkers", "8",
                                "--eql", "1", "--blocks", "4", "--steps", "3", "--dt", "0.05",
                                "--orbital-plan", "maximal", "--n-chunks", "1", "--observables", "spin_density",
                                "one_body", "--two-point-range", "4", "--compile-cache", "",
                                "--out", str(tmp_path / "run")])
    assert (record["n_up"], record["n_down"]) == nelec
    # the DMRG trial is an eigenstate only to its Davidson threshold: <T|H|T> (above) is second order in its error and
    # matches to 1e-8, the mixed estimate <T|H|phi> / <T|phi> first order (7632706: off by 6.5e-8 and 1.5e-7)
    assert record["cpmc_energy"] == pytest.approx(singlet, abs=1e-6)
    with np.load(record["observables_file"]) as data:
        density = np.asarray(data["block_spin_density"])
        np.testing.assert_allclose(density.sum(axis=-1), np.broadcast_to(nelec, density.shape[:-1]), atol=1e-9)
