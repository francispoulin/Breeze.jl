# Weak scaling before the tiled transpose (Rondeau A100)

Status: **1 and 2 GPUs COMPLETE** (12/12 launches, 2026-12-11); **4 GPUs PENDING**. The 4-GPU
launches wait until all four GPUs are free: another user's job held GPUs 1 and 2 throughout.

This repeats the "before" half of [../tiled_transpose_2026-12-06](../tiled_transpose_2026-12-06/README.md)
with three repetitions: Oceananigans 0.117.2 from the registry, whose pressure solver calls
GPUArrays' `permutedims!` around every GPU y-FFT, for the Breeze anelastic CBL and the Oceananigans
nonhydrostatic case, on 1, 2 and 4 GPUs with NCCL. The one difference from 2026-12-06 is the
1-GPU baseline, which now runs the distributed solver ([Which 1-GPU path](#which-1-gpu-path)).

## Results

| Model | GPUs | Runs | Step ms | Spread | Efficiency | Solve ms | Spread | Efficiency | 2026-12-06 step ms | 2026-12-06 solve ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anelastic | 1 | 3 | 303.1 | 0.6% | 100% | 46.73 | 0.1% | 100% |  |  |
| Anelastic | 2 | 3 | 390.8 | 0.7% | 78% | 72.72 | 0.6% | 64% | 390.9 | 72.67 |
| Nonhydrostatic | 1 | 3 | 291.0 | 0.0% | 100% | 58.96 | 0.3% | 100% |  |  |
| Nonhydrostatic | 2 | 3 | 379.0 | 0.1% | 77% | 84.57 | 0.1% | 70% | 380.2 | 84.56 |

- Step and solve times are means of three runs; spread is (max − min) / mean over the runs.
  Efficiency is weak-scaling efficiency, the 1-GPU time over the N-GPU time.
- The 2-GPU runs reproduce 2026-12-06 within 0.3% (step) and 0.1% (solve), on GPUs 0 and 3
  instead of 1 and 2.
- With the distributed 1×1 solver as the baseline, weak-scaling efficiency at 2 GPUs is 78%
  (anelastic) and 77% (nonhydrostatic) per step. Against the serial solver it was 54% and 56% on
  2026-12-06: the serial solver is faster on one GPU (211.5 and 212.3 ms per step) because it never
  transposes.

![Time per step and pressure solve on 1 and 2 GPUs, before the tiled transpose](before_weak_scaling.png)

The table and figure are written by `python3 report.py` ([summary.md](summary.md),
[summary.csv](summary.csv)).

## Setup

- Oceananigans 0.117.2 from the registry (`environment_before` of the 2026-12-06 campaign,
  `/u/ajtse/Breeze.jl/.runtime/tiled_transpose_2026-12-06/environment_before`); `run_campaign.py`
  reads the version from its manifest before launching.
- Breeze scripts from the same frozen checkout as 2026-12-06, commit `edda626`
  (`/u/ajtse/Breeze.jl/.runtime/tiled_transpose_2026-12-06/breeze`), checked clean before launching.
- [`distributed_cbl_benchmark.jl`](../../../distributed/distributed_cbl_benchmark.jl): Float32,
  512³ cells per GPU, `--comm=NCCL`, `--random_perturbation=false`, 10 warm-up and 100 timed steps,
  then 50 timed pressure solves (`--pressure_solves=50`).
- Layouts: 1 GPU 512×512×512 (1×1, `--distributed=true`) on GPU 0; 2 GPUs 1024×512×512 (2×1) on
  GPUs 0 and 3; 4 GPUs 2048×512×512 (4×1) on all four.
- Δt: anelastic 0.01, 0.005 and 0.0025 s on 1, 2 and 4 GPUs; nonhydrostatic 10 s.
- Order: the 1- and 2-GPU launches interleaved by repetition, alternating the model order, then the
  4-GPU launches. Every launch records its GPUs and samples their memory once a second; a launch
  that finds another user's process on its GPUs is FAILED. None did.

## Which 1-GPU path

On one GPU, `distributed_cbl_benchmark.jl` builds the serial `GPU()` model unless
`--distributed=true`, which builds `NCCLDistributed` with a 1×1 partition. The two paths solve for
pressure differently:

- The serial solver transforms periodic x and y together in one 2D cuFFT plan and launches no
  transpose kernel.
- The distributed 1×1 solver transforms one dimension per pencil, so, like 2 and 4 GPUs, it
  transposes before and after each y-FFT: 4 transposes per solve. A 1×1 partition has no
  neighbours, so it launches no NCCL kernels.

The distributed path is the one 2 and 4 GPUs run, so the 1-GPU baseline uses it. Two Nsight
captures of 2 timed steps confirm it, one per model:

| Kernel | Anelastic launches | Mean ms | Nonhydrostatic launches | Mean ms |
|---|---:|---:|---:|---:|
| `gpu_permutedims_kernel_` | 24 | 6.697 | 24 | 6.698 |
| `vector_fft` | 24 | 1.576 | 24 | 1.575 |
| `regular_fft` | | | 12 | 1.886 |
| `gpu_permute_z_indices_` / `gpu_unpermute_z_indices_` | | | 6 / 6 | 1.597 / 1.603 |
| NCCL kernels | 0 | | 0 | |

24 transposes in 2 steps = 2 steps × 3 solves × 4 transposes. Captured with
`nsight_tiled_transpose_2026-12-08/profile_rank.sh` (`--warmup_steps=2 --time_steps=2
--profile=true`, Nsight Systems 2024.5.1); kernels counted with a SQL query over
`CUPTI_ACTIVITY_KIND_KERNEL`. Reports:

- `/u/ajtse/Breeze.jl/.runtime/before_weak_scaling_2026-12-11/path_check/anelastic/rank_0/profile.nsys-rep`
- `/u/ajtse/Breeze.jl/.runtime/before_weak_scaling_2026-12-11/path_check/oceananigans_nonhydrostatic/rank_0/profile.nsys-rep`

## Files

- [run_campaign.py](run_campaign.py): the campaign; reuses the launch, GPU-waiting and memory
  sampling code of [../tiled_transpose_2026-12-06/run_campaign.py](../tiled_transpose_2026-12-06/run_campaign.py).
  Rerunning it skips launches already COMPLETE in `runs.json`.
- [environment.sh](environment.sh): MPI, Julia and temporary-directory settings of every launch.
- [plan.json](plan.json), [runs.json](runs.json) (one entry per launch, with its GPUs, peak memory
  and problems), [measurements.csv](measurements.csv), [memory_samples.csv](memory_samples.csv).
- [logs/](logs/): the log and exact command of every launch, and `campaign.out`.
- [report.py](report.py): tables and figure.

The 1- and 2-GPU launches ran from 16:40 to 17:30 UTC. The campaign was then stopped while it
waited for GPUs, so that the cuTENSOR campaign
([../cutensor_transpose_2026-12-11](../cutensor_transpose_2026-12-11/)) could use GPUs 0 and 3
without overlapping a 4-GPU launch; it resumes after that campaign's 1- and 2-GPU launches.
