"""Trial files: an MPS trial made elsewhere (e.g. block2 SZ|CPX DMRG for a complex h1) with its Hamiltonian, NumPy only
(block2's venv writes them, trot reads them: trot.gmps.trials.load_trial_file, run_mps_cpmc.py --trial-file).

The npz holds A{i} (d=4 site tensors (D_left, 4, D_right), local index n_up + 2 n_dn with |up dn> = c+_up c+_dn|0>,
fermions ordered site by site, up before down; real or complex), q{i} ((N_up, N_dn) bond labels counted from the left,
(D, 2) int), h1 ((L, L) or (2, L, L), amplitude of c+_i c_j at h1[i, j], real symmetric or complex Hermitian), u (a
scalar or (L,)), nelec, and optionally rdm1 (trot's convention P_s = gamma_s^T, trot.trial.mps.MpsTrial.rdm1),
energy (<T|H|T> / <T|T>), meta (a JSON string) and expect_<name> for the trial's own expectations
(TRIAL_FILE_EXPECTATIONS), the second term of the extrapolated estimators 2 <O>_mixed - <O>_trial.
slurm/dmrg_trial_8x8_block2.py writes the same keys for its real trials.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from trot.ham.flux_lattices import check_h1

# spin_density (2, L) <n_i,s>; one_body (2, L, L) gamma_s[i, j] = <c+_is c_js> (complex for a complex trial);
# szsz (L, L) <S^z_i S^z_j>; spsm (L, L) <S^+_i S^-_j>
TRIAL_FILE_EXPECTATIONS = ("spin_density", "one_body", "szsz", "spsm")


def save_trial_file(path, tensors, charges, *, h1, u, nelec, rdm1=None, energy=None, meta=None, expectations=None):
    """Write a trial file (the module docstring's format), atomically (np.savez, uncompressed: large trials)."""
    h1 = check_h1(h1)
    n = h1.shape[-1]
    if len(tensors) != n or len(charges) != n + 1:
        raise ValueError(f"{len(tensors)} tensors and {len(charges)} bond labels for {n} sites")
    extra = {}
    if rdm1 is not None:
        extra["rdm1"] = np.asarray(rdm1)
    if energy is not None:
        extra["energy"] = float(np.real(energy))
    if meta:
        extra["meta"] = json.dumps(meta)
    for name, value in (expectations or {}).items():
        if name not in TRIAL_FILE_EXPECTATIONS:
            raise ValueError(f"unknown expectation {name!r}: one of {TRIAL_FILE_EXPECTATIONS}")
        extra[f"expect_{name}"] = np.asarray(value)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, h1=h1, u=np.asarray(u, dtype=float), nelec=np.asarray(nelec, int), **extra,
             **{f"A{i}": np.asarray(A) for i, A in enumerate(tensors)},
             **{f"q{i}": np.asarray(q, int).reshape(-1, 2) for i, q in enumerate(charges)})
    os.replace(tmp, path)
    return path


def read_trial_file(path, tensors=True) -> dict:
    """The arrays of a trial file: h1 (checked), u (float or (L,)), nelec, tensors, charges, rdm1 (or None), energy
    (or None), meta (dict) and expectations (dict). tensors=False skips the MPS (tensors and charges None): the
    expectations of a large trial (bond 2048 on YC3x40: ~30 GB of tensors) without reading it."""
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        h1 = check_h1(data["h1"])
        u = np.asarray(data["u"], dtype=float)
        n = h1.shape[-1]
        return dict(
            h1=h1,
            u=float(u) if u.ndim == 0 else u,
            nelec=tuple(int(x) for x in data["nelec"]),
            tensors=[np.asarray(data[f"A{i}"]) for i in range(n)] if tensors else None,
            charges=tuple(np.asarray(data[f"q{i}"]) for i in range(n + 1)) if tensors else None,
            rdm1=np.asarray(data["rdm1"]) if "rdm1" in files else None,
            energy=float(data["energy"]) if "energy" in files else None,
            meta=json.loads(str(data["meta"])) if "meta" in files else {},
            expectations={name: np.asarray(data[f"expect_{name}"]) for name in TRIAL_FILE_EXPECTATIONS
                          if f"expect_{name}" in files},
        )
