"""Run an existing complex MPS trial and save compact populations for csl_audit.

This uses the production MPS-CPMC engine, not the small-sector reference sampler.
It does no DMRG and submits no jobs. Run in an existing CPU/GPU allocation.
Snapshots are complex NPZ files written after population reconfiguration; their
weights are equal. Each includes the fixed plan reference orbitals.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from trot.gmps.hofstadter.csl_benchmark import write_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--hs-channel", choices=("spin", "charge"), default="spin")
    p.add_argument("--chi-w", type=int, default=16, help="per-spin conversion cap; 0 exact, <=12 sites only")
    p.add_argument("--measure-chi", type=int, default=64)
    p.add_argument("--orbital-plan", choices=("adaptive", "rank_exact", "maximal"), default="adaptive")
    p.add_argument("--walkers", type=int, default=400)
    p.add_argument("--dt", type=float, default=.005)
    p.add_argument("--steps", type=int, default=50, help="steps per block")
    p.add_argument("--equil", type=int, default=50, help="equilibration blocks")
    p.add_argument("--blocks", type=int, default=100, help="measurement blocks")
    p.add_argument("--save-every", type=int, default=25, help="blocks; final population is always saved")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--n-chunks", type=int, default=0, help="0: one walker/chunk initially")
    args = p.parse_args(argv)
    if (min(args.walkers, args.steps, args.blocks, args.save_every, args.measure_chi) < 1
            or min(args.equil, args.chi_w, args.seed, args.n_chunks) < 0
            or not np.isfinite(args.dt) or args.dt <= 0):
        p.error("positive counts/bonds/dt and nonnegative equil/chi-w/seed/chunks are required")
    chunks = args.n_chunks or args.walkers
    if args.walkers % chunks:
        p.error("n-chunks must divide walkers")
    from trot.gmps.trial_files import read_trial_file
    source = read_trial_file(args.trial)
    n = source["h1"].shape[-1]
    if args.chi_w == 0 and n > 12:
        p.error("exact conversion is exponential; uncapped sampling is limited to <=12 sites")
    if source["h1"].ndim != 2 or source["nelec"][0] != source["nelec"][1]:
        p.error("singlet-start comparison requires spin-independent h1 and N_up=N_down")
    args.out.mkdir(parents=True, exist_ok=False)
    from trot import config
    config.configure_once(single_precision=False, matmul_precision="highest")
    import jax
    import jax.numpy as jnp
    from trot.core.system import System
    from trot.gmps import driver
    from trot.ham.hubbard import HamHubbard
    from trot.prop.types import QmcParamsMps
    from trot.trial.mps import make_mps_trial

    # Explicit restricted start; retaining identical occupied subspaces matters
    # for interpreting charge-HS preservation of S=0.
    occupied = np.linalg.eigh(source["h1"])[1][:, :source["nelec"][0]]
    initial = tuple(jnp.asarray(np.repeat(occupied[None], args.walkers, axis=0)) for _ in (0, 1))
    trial = make_mps_trial(source["tensors"], source["charges"], nelec=source["nelec"], rdm1=source["rdm1"])
    params = QmcParamsMps(dt=args.dt, n_walkers=args.walkers, n_prop_steps=args.steps,
        n_eql_blocks=args.equil, n_blocks=args.blocks, seed=args.seed, n_chunks=chunks,
        auto_n_chunks=False, hs_channel=args.hs_channel, weight_floor=1e-8,
        walker_channel_chi=args.chi_w or None, measure_channel_chi=args.measure_chi,
        orbital_plan=args.orbital_plan, plan_reference="natural", energy_kernel="two_point")
    run = driver.prepare_mps_cpmc(sys=System(n, source["nelec"], "unrestricted"), params=params,
        ham_data=HamHubbard(jnp.asarray(source["h1"]), source["u"]), trial=trial, initial_walkers=initial)
    if source["energy"] is not None:
        estimate = jnp.asarray(source["energy"], dtype=run.state.e_estimate.dtype)
        run = run._replace(state=run.state._replace(e_estimate=estimate, pop_control_ene_shift=estimate))
    reference = run.ops.plan.reference
    write_json(args.out / "manifest.json", dict(arguments=vars(args), params=asdict(params),
                                                diagnostics=run.info, device=str(jax.devices()[0])))
    count = [0]

    def record(up, dn, pre_comb_weights, comb_index, energy, weight, e_estimate, nodes):
        count[0] += 1
        block = count[0]
        if block % args.save_every == 0 or block == args.equil + args.blocks:
            np.savez(args.out / f"walkers_block{block:05d}.npz", up=np.asarray(up), dn=np.asarray(dn),
                     h1=source["h1"], u=source["u"], nelec=source["nelec"],
                     reference_up=reference[0], reference_dn=reference[1],
                     block=block, tau=block * args.dt * args.steps, energy=float(energy),
                     after_reconfiguration=True, weights_equal=True)
        return np.int32(0)

    block_fn = driver.make_block_logger(args.out / "blocks.jsonl", args.equil,
        base_block_fn=driver.make_mps_block(record=record))
    result = driver.run_prepared(run, block_fn=block_fn)
    np.savez(args.out / "energies.npz", energies=np.asarray(result.block_energies),
             weights=np.asarray(result.block_weights))
    write_json(args.out / "result.json", dict(energy=float(result.mean_energy),
        stderr=float(result.stderr_energy), error_reliable=bool(result.error_reliable),
        collapsed=bool(np.any(np.asarray(result.block_weights) == 0)),
        note="node_encounters is the existing aggregate counter; separate proposal/phase diagnostics are in csl_audit"))
    print(f"Saved production populations to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
