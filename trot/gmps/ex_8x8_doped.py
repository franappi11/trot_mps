"""MPS-CPMC of the doped 8x8 Hubbard model (U = 8, 28 up + 28 down, open boundaries) with a saved DMRG trial.

The same run as ex_6x6_doped_diag.py, whose main does the work (dense walker legs, the MPO energy, szsz, the per-walker
measurements, the chunking, the manifest and the saved walkers; its docstring describes every flag), on the 8x8
lattice with 8x8 defaults:
- the lattice: --side 8 (the trial's h1 must be this lattice's; its nelec is used); --boundary periodic with
  --trial-file <a torus trial> (slurm/dmrg_trial_8x8_block2_pbc.py) runs the 8x8 torus, by default into
  /mnt/ceph/users/fnappi/trot_walkers/sq8x8pp_doped/<tag>;
- the trial: the block2 DMRG trial at bond 1024 (slurm/dmrg_trial_8x8_block2.py, job 7315173; variational energy
  -42.6022, not converged: the last sweep still moved it by 2e-3), frozen as dmrg_chi1024_block2_7315173.npz so a
  later block2 run, which writes dmrg_chi1024_block2.npz, cannot change it under a queued job;
- the output: /mnt/ceph/users/fnappi/trot_walkers/sq8x8_doped/<tag> (tag: the trial file's name and the flags).
Any flag given on the command line overrides these. Through submit_ex_2d.sh the log is slurm/ex_8x8_doped-<jobid>.out:

    N_EQL=5 N_BLOCKS=10 ./submit_ex_2d.sh h100 ex_8x8_doped.py --chi-w 16 --measure-chi 16 --dense --mpo --no-szsz

The production run of job 7343266 (chi_T 2048, 30 + 70 blocks at 2393 s each; cancelled after 90 blocks) again with
the optimized kernels: the cuBLAS trial GEMM in the measurement and the propagation, szsz in groups of 16, one walker
per measurement chunk (job 7391782: 761.6 s per block with TROT_PROP_GEMM=grouped; cublas saves ~19 s more) and the
szsz saved after every block (szsz_blocks.npz, ex_6x6_doped_diag.save_szsz_blocks):

    TROT_TRIAL_GEMM=cublas TROT_PROP_GEMM=cublas TROT_SZSZ_GROUP=16 TROT_BLOCKS_PER_CALL=1 N_EQL=30 N_BLOCKS=70 \\
        TIME=44:00:00 CPUS=3 MEM=180G ./submit_ex_2d.sh h100 ex_8x8_doped.py \\
        --trial-file <trials>/dmrg_chi2048_block2.npz --chi-w 16 --measure-chi 64 --measure-chunk 1 --n-chunks 2 \\
        --dense --mpo --out <walkers>/dmrg_chi2048_block2_w16_mpo_dense_m64_rank_exact_szsz_cublas

An SU(2) trial (2026-11-19, as the Hofstadter-Hubbard trials): dmrg_trial_su2_block2.py runs block2 SU2 DMRG on this
lattice and converts the singlet exactly to SZ, a trial file whose meta says spin_square ~0. Such a trial runs
unrotated by default (ex_6x6_doped_diag.default_rotation: a singlet is rotation invariant, and the rotation would merge
its (N_up, N_dn) labels into N), and the dense engine blocks it on both labels (dense_engine.sector_layout's pair keys,
TROT_DENSE_LABELS=pair; number gives the earlier N blocks): every environment row (a, b) meets only the trial sector of
its own (n_a, n_b), not all with n_a + n_b = N. TROT_CONVERT_ONCE=1 converts all 400 walkers of a half step in one batch
and runs only the right environments and the field sweep in the --n-chunks chunks (the dense kernels' convert_batch /
sweep_batch). Any unrotated trial (--rotation 0, e.g. the SZ chi_T 2048 one) gets the pair keys too:

    TROT_TRIAL_GEMM=cublas TROT_PROP_GEMM=cublas TROT_SZSZ_GROUP=16 TROT_BLOCKS_PER_CALL=1 TROT_CONVERT_ONCE=1 \\
        TROT_MEMORY_REPORT=1 N_EQL=30 N_BLOCKS=70 TIME=... CPUS=3 MEM=180G ./submit_ex_2d.sh h100 ex_8x8_doped.py \\
        --trial-file <su2 trials>/ramp_S2048.npz --chi-w 16 --measure-chi 64 --measure-chunk 1 --n-chunks 2 --dense --mpo

A multiplet of the 8x8 singlet holds ~8 SZ states at the middle bonds (job 7502828: 400 multiplets -> SZ bond 3319), so
the SU(2) trials are asked for by SZ bond (dmrg_trial_su2_block2.py --trial-states 2048: ramp_S2048.npz), the bond the
GPU pays for. (The SU(2) DMRG from random states ended in spin domains, 2026-11-19: not used.)

Block times of the SZ chi_T 2048 trial, w16 m64 chunk 1, n-chunks 2, cuBLAS trial and propagation GEMMs, szsz group 16
(3-block timings, 2026-11-19/20; the energies identical in every run of the same rotation):
- rotated 90 (N labels, number keys; 7404087) and unrotated with number keys (7504338): 721 s;
- unrotated, pair keys (7504339): 481 s; + TROT_CONVERT_ONCE=1 (7504340): 455 s; with TROT_TRIAL_GEMM=blocked 437 s;
- + TROT_CUBLAS_GROUPED, TROT_FIELD_COMPACT, TROT_SZSZ_FILL=0 (7509621, 7509622 with blocked): 330 s, device peak
  49.9 GiB. These three are the defaults since 2026-11-20 (TROT_CUBLAS_GROUPED=0 TROT_FIELD_COMPACT=0
  TROT_SZSZ_FILL=1: the earlier kernels).
The rotated trial keeps number keys (its labels are N), so it gets these three and convert-once but not the pair keys'
3.5x fewer trial multiply-adds: rotated 90 with the three + convert-once (t8_rot90_fast 7510259): 657 s, device peak
54.8 GiB, energies identical to 7404087's; with TROT_SPLIT_BLOCK=1 (7510295) 658.5 s, the same energies.

Memory: every run prints "[memory]" lines (the allocator's real use and peak inside JAX's preallocation, which
nvidia-smi does not show, and the host's peak RSS) after the setup and at the end, and writes <out>/memory.json;
TROT_MEMORY_REPORT=1 also prints the compiler's estimate of the block program with a fixed --n-chunks; --memory-only
compiles the block and stops. submit_su2_pair.sh submits the tests, the SU(2) trials, the 3-block timings against job
7404087 (with TROT_MEMORY_REPORT=1) and the 10x10 memory probes as one chain with dependencies.

Where a production block's time goes (--profile, trot.gmps.block_profile): the flags and TROT_ variables of the
production run (here job 7343266, chi_T 2048), so its compiled block comes from the persistent cache, and two blocks:

    TROT_SZSZ_GROUP=16 TROT_BLOCKS_PER_CALL=1 N_EQL=1 N_BLOCKS=1 TIME=03:30:00 CPUS=3 MEM=128G \\
        ./submit_ex_2d.sh h100 ex_8x8_doped.py --trial-file <trials>/dmrg_chi2048_block2.npz \\
        --chi-w 16 --measure-chi 64 --measure-chunk 2 --n-chunks 2 --dense --mpo --profile
"""

import sys
from pathlib import Path

from trot.gmps import ex_6x6_doped_diag  # configures JAX (float64) on import, as when it runs as a script

TRIALS = Path("/mnt/ceph/users/fnappi/trot_trials/uhf_dmrg_8x8_U8/state_00")
TRIAL = TRIALS / "dmrg_chi1024_block2_7315173.npz"

if __name__ == "__main__":
    ex_6x6_doped_diag.main(["--side", "8", "--trial-file", str(TRIAL), *sys.argv[1:]])
