# Weak scaling with the tiled transpose (Rondeau A100)

Status: **COMPLETE**. 18/18 timing launches: 3 per model and GPU count, 1 and 2 GPUs on 2026-12-11,
4 GPUs on 2026-12-13/14. Validation on the 1×1 path: 2/2 launches, every field equal to the
`permutedims!` path.

This is the "after" half of [../before_weak_scaling_2026-12-11](../before_weak_scaling_2026-12-11/README.md):
the Breeze anelastic CBL and the Oceananigans nonhydrostatic case on 1, 2 and 4 GPUs with NCCL,
512³ cells per GPU, Float32, with the pressure solver's y-pencil transposes done by the tiled
`batched_transpose!` instead of GPUArrays' `permutedims!`. As in the before runs, one GPU runs the
distributed solver on a 1×1 partition, which transposes like 2 and 4 GPUs
([which 1-GPU path](../before_weak_scaling_2026-12-11/README.md#which-1-gpu-path)).

## Results

![Time per step before and after the tiled transpose on 1, 2 and 4 GPUs, split into the three pressure solves and the rest of the step, with the weak-scaling efficiency and the serial solver's 1-GPU time](tiled_weak_scaling.png)

Each bar is one step: in blue, 3 × the median pressure solve (timed on its own, one solve per RK3
stage); in grey, the rest of the step (step time minus those solves). The black line is the serial
solver on one GPU (2026-12-06), which never transposes.

| Model | GPUs | Runs (before/tiled) | Step ms: before | tiled | Saved | Solve ms: before | tiled | Saved × 3 solves | Step efficiency: before | tiled | Solve efficiency: before | tiled |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anelastic | 1 (1×1 distributed) | 3/3 | 303.1 | 247.4 | 55.7 | 46.68 | 28.36 | 54.9 | 100% | 100% | 100% | 100% |
| Anelastic | 2 | 3/3 | 390.8 | 335.0 | 55.8 | 72.56 | 54.21 | 55.0 | 78% | 74% | 64% | 52% |
| Anelastic | 4 | 3/3 | 364.4 | 309.8 | 54.6 | 65.51 | 47.29 | 54.7 | 83% | 80% | 71% | 60% |
| Nonhydrostatic | 1 (1×1 distributed) | 3/3 | 291.0 | 236.6 | 54.4 | 58.95 | 40.54 | 55.2 | 100% | 100% | 100% | 100% |
| Nonhydrostatic | 2 | 3/3 | 379.0 | 323.9 | 55.1 | 84.54 | 66.22 | 55.0 | 77% | 73% | 70% | 61% |
| Nonhydrostatic | 4 | 3/3 | 357.6 | 301.8 | 55.8 | 77.33 | 59.01 | 55.0 | 81% | 78% | 76% | 69% |

Step times are means of the runs; solve times are means of each run's median solve (50 solves per
run). Efficiency is the 1-GPU (1×1) time over the N-GPU time.

- **Every step is 54.4–55.8 ms faster**, on 1, 2 and 4 GPUs and for both models. Three times the
  saving per solve is 54.7–55.2 ms, so all of it is in the pressure solves: the rest of the step
  changes by less than 1 ms.
- **Step efficiency drops by 3–4 points** although every time improves: the same 55 ms is 18% of
  the anelastic 1-GPU step (303 → 247 ms) but 14% of the 2-GPU step (391 → 335 ms).
- **What is left of the efficiency loss is in the solves.** From 1 to 2 GPUs the tiled anelastic
  step grows by 87.6 ms, 77.6 ms of it in the three solves, and the nonhydrostatic step by 87.3 ms,
  77.0 ms of it in the solves. On 2 and 4 GPUs the solve also exchanges pencils between ranks over
  NCCL, which a 1×1 partition does not ([path check](#path-check)); this campaign does not break
  the solve down further.
- **On one GPU the serial solver is still faster**: 211.6 and 212.4 ms per step (2026-12-06,
  before and after alike, since it never transposes) against 247.4 and 236.6 ms for the tiled 1×1
  distributed solver. The difference is in the solve, 16.8 against 28.36 ms (anelastic) and 32.8
  against 40.54 ms (nonhydrostatic), of which the four transposes per solve take 4 × 1.54 = 6.2 ms;
  the rest of the gap is not broken down here. Single-GPU runs should use the serial solver; the
  1×1 rows are the weak-scaling baseline only.
- 4 GPUs are faster than 2 for both models, before and after.
- The tiled step times vary by at most 0.7% between runs ((max − min) / mean).
- On 2 and 4 GPUs these runs agree with the tiled runs of
  [../tiled_transpose_2026-12-06](../tiled_transpose_2026-12-06/README.md), built from the
  tiled-transpose commit itself: step times within 0.22%, median solves within 0.31%.

The tables and figure are written by `python3 report.py` ([summary.md](summary.md),
[summary.csv](summary.csv)); it reads the before runs from `../before_weak_scaling_2026-12-11` and the
serial runs from `../tiled_transpose_2026-12-06`.

## Validation

[`validate_tiled_transpose.jl`](../../../distributed/validate_tiled_transpose.jl) builds one model,
takes 3 time steps and saves that state; from it, it runs one pressure solve and 3 time steps with
`batched_transpose!`, again as a repeat control, and again after redefining the GPU method of
`permute_dimensions!` to call `permutedims!`, the code path of Oceananigans 0.117.2. It then compares
the pressure after the solve and every prognostic, velocity and pressure field after the steps.
The 2026-12-06 validation covered 2 and 4 GPUs, and on 1 GPU only the serial solver, which does
not transpose; [validate.sh](validate.sh) adds the 1×1 distributed path of these timings, with the
same build, on 2026-12-14 (GPU 1):

| Model | GPUs | Grid | Fields compared | Equal | Max abs. difference |
|---|---|---|---:|---:|---:|
| Anelastic CBL | 1 (1×1 distributed, NCCL) | 512×512×512 | 20 | 20/20 | 0 |
| Nonhydrostatic | 1 (1×1 distributed, NCCL) | 512×512×512 | 12 | 12/12 | 0 |

- Each count is 2 references (repeat control, `permutedims!`) × the fields. "Equal" is `==` on
  every element of every rank, so it treats −0.0 and 0.0 as equal; all fields are finite.
- Both launches print `y_transforms=permutation(2,1,3),permutation(2,1,3)`, and the GPU
  y-transforms dispatch to `batched_transpose.jl:93` before the redefinition and to
  `validate_tiled_transpose.jl:187` after it.
- Logs: [logs/validate_anelastic_1x1.log](logs/validate_anelastic_1x1.log),
  [logs/validate_oceananigans_nonhydrostatic_1x1.log](logs/validate_oceananigans_nonhydrostatic_1x1.log),
  [logs/validate.out](logs/validate.out).

## Path check

Two Nsight captures of 2 timed steps on one GPU (1×1 distributed, tiled build, cuTENSOR not
loaded), one per model, show which transpose kernel runs:

| Kernel | Anelastic launches | Mean ms | Nonhydrostatic launches | Mean ms |
|---|---:|---:|---:|---:|
| `gpu__batched_transpose_` | 24 | 1.542 | 24 | 1.542 |
| `gpu_permutedims_kernel_` | 0 | | 0 | |
| NCCL kernels | 0 | | 0 | |

24 transposes in 2 steps = 2 steps × 3 solves × 4 transposes; the before captures launch 24
`gpu_permutedims_kernel_` of 6.70 ms instead
([before path check](../before_weak_scaling_2026-12-11/README.md#which-1-gpu-path)). Captured with
`nsight_tiled_transpose_2026-12-08/profile_rank.sh` (`--warmup_steps=2 --time_steps=2
--profile=true --cutensor=false`, Nsight Systems 2024.5.1); kernels counted with a SQL query over
`CUPTI_ACTIVITY_KIND_KERNEL`. Logs: [logs/nsight_tiled_anelastic.log](logs/nsight_tiled_anelastic.log),
[logs/nsight_tiled_oceananigans_nonhydrostatic.log](logs/nsight_tiled_oceananigans_nonhydrostatic.log).
Reports:

- `/u/ajtse/Breeze.jl/.runtime/cutensor_transpose_2026-12-11/nsight_check/tiled_anelastic/rank_0/profile.nsys-rep`
  (SHA-256 `84c0d6a7a0893c4e93cd614fa64836cee8c8e456f34dc1ec982cbc756ffcf5c0`)
- `/u/ajtse/Breeze.jl/.runtime/cutensor_transpose_2026-12-11/nsight_check/tiled_oceananigans_nonhydrostatic/rank_0/profile.nsys-rep`
  (SHA-256 `fff368d6d057ffd51b9538deb0d158f6c818671f2aa315960cee6710d10b36bc`)

## Setup

- **Tiled build.** Oceananigans at
  [abc108a26](https://github.com/AndiJingzhiTse/Oceananigans.jl/commit/abc108a26d7e9a16b78fa7e3fbc9434e897bebbe)
  of the fork, checked out at `/u/ajtse/Oceananigans-cutensor-transpose`. That commit is the
  tiled-transpose commit
  [911dc7c](https://github.com/AndiJingzhiTse/Oceananigans.jl/commit/911dc7cc86118076b177f4df609190c4cf699844)
  plus an optional cuTENSOR extension, written for a comparison that is not part of these results.
  The environment, `/u/ajtse/Breeze.jl/.runtime/cutensor_transpose_2026-12-11/environment_cutensor`,
  has cuTENSOR installed, but these runs never load it, so the extension stays inactive and every
  y-transform transposes with `batched_transpose!`, as at 911dc7c. Every rank of every run printed
  `TRANSPOSE rank=… cutensor=false y_transforms=permutation(2,1,3),permutation(2,1,3)`, and the
  path check above shows only the tiled kernel.
- **Before build.** Oceananigans 0.117.2 from the registry; see the
  [before README](../before_weak_scaling_2026-12-11/README.md#setup).
- **Breeze.** Both environments load the same Breeze package, the 2026-12-06 worktree at edda626
  (`/u/ajtse/Breeze.jl/.runtime/tiled_transpose_2026-12-06/breeze`). The tiled runs ran the
  benchmark script of b123299 (`/u/ajtse/Breeze.jl/.runtime/cutensor_transpose_2026-12-11/breeze`),
  which differs from the before runs' edda626 script only by the `--cutensor` option (default
  false) and the `TRANSPOSE` line, both before the timed steps.
- **Arguments.** The same as the before runs, launch by launch, apart from `--project`:
  `--dynamics`, `--size` (512×512×512, 1024×512×512, 2048×512×512), `--partition` (1×1, 2×1, 4×1),
  `--time_step` (anelastic 0.01, 0.005 and 0.0025 s; nonhydrostatic 10 s), `--float_type=Float32
  --simplified=false --random_perturbation=false --comm=NCCL --warmup_steps=10 --time_steps=100
  --pressure_solves=50 --distributed=true`. The exact command of each launch is in `logs/`.
- **GPUs.** A100-SXM4-40GB; 1 GPU on GPU 0, 2 GPUs on GPUs 0 and 3, 4 GPUs on GPUs 0–3, as in the
  before runs. Peak memory per rank: anelastic 17064, 21300 and 21958 MiB on 1, 2 and 4 GPUs;
  nonhydrostatic 11516, 15388 and 16014 MiB ([runs.json](runs.json)).
- **When.** The 1-GPU launches ran on 2026-12-11 from 18:51 to 19:32 UTC, the 2-GPU launches from
  20:07 to 20:57 UTC, and the 4-GPU launches on 2026-12-13/14 from 23:36 to 00:26 UTC, after the
  before campaign's 4-GPU launches. They were interleaved with the runs of the cuTENSOR comparison
  and launched one at a time by
  `/u/ajtse/Breeze.jl/.runtime/cutensor_transpose_2026-12-11/run_chain.sh`; no two launches
  overlapped, and no launch found another user's process on its GPUs. The launcher and the
  cuTENSOR results are kept outside the repository, in
  `/u/ajtse/Breeze.jl/.runtime/cutensor_transpose_2026-12-11/results/`.

## Files

- [report.py](report.py): tables and figure; [summary.md](summary.md), [summary.csv](summary.csv),
  [tiled_weak_scaling.png](tiled_weak_scaling.png) and `.svg`.
- [measurements.csv](measurements.csv), [runs.json](runs.json) (one entry per launch, with its GPUs,
  peak memory and problems) and [memory_samples.csv](memory_samples.csv): the 18 tiled launches.
- [logs/](logs/): the log and exact command of every launch, the validation logs and the Nsight
  capture logs.
- [environment.sh](environment.sh): the MPI, Julia and temporary-directory settings every launch
  sourced (from the launcher's folder, now under `.runtime/`, with the same contents).
- [validate.sh](validate.sh): the validation above.
