# Breeze CBL with Float32 WENO instead of Float64 WENO: before/after on Rondeau

Status: **COMPLETE**: 24 of 24 launches validated (2026-12-06).

## What changed

Jonathan Dursi (NVIDIA) found FP64 work in our Float32 profiles. `convective_boundary_layer`
built its default `advection = WENO(order=5)` as a keyword default. Keyword defaults are evaluated
before the function body runs `Oceananigans.defaults.FloatType = float_type`, so the scheme took the
session's previous default, Float64. `materialize_advection` passes a WENO scheme through unchanged,
so every Float32 Breeze CBL model run by `distributed_cbl_benchmark.jl` computed its momentum, `ρθ`
and `ρqᵛ` reconstructions and WENO weights in Float64 and stored the results in Float32 fields.
Commit `5eb296f` builds the default as `WENO(float_type; order=5)`.

Affected runs: every Breeze CBL case (anelastic, compressible explicit, compressible split-explicit)
of `distributed_cbl_benchmark.jl` before `5eb296f`, on every machine, including the weak-scaling and
Nsight campaigns. Not affected: the `oceananigans_*` cases, which already built
`WENO(float_type; order=5)`, and `run_benchmarks.jl`, which passes `WENO(FT; order)`.

## Setup

Rondeau A100-SXM4-40GB. Both versions run from frozen checkouts with one Julia environment;
Breeze `src/` is identical in the two commits:

- before: `2225cea`, `/u/ajtse/Breeze.jl/.runtime/weno_float_type_2026-12-06/before`
- after: `5eb296f`, `/u/ajtse/Breeze.jl/.runtime/weno_float_type_2026-12-06/after`
- environment: `/u/ajtse/Breeze.jl/.runtime/weno_float_type_2026-12-06/environment` (Julia 1.12.7,
  the same package versions as `benchmarking/distributed/Manifest.toml`)

The workload is the full dry CBL on the fixed 12 km × 12 km × 3 km domain: Float32, WENO5, a
deterministic (sine) perturbation, 10 warmup steps and 100 timed steps. It runs at 512³ cells per
GPU: 512×512×512 at Δt = 0.01 s on one GPU (plain `GPU()`, no communication), and 1024×512×512
(2×1) at Δt = 0.005 s on two GPUs with NCCL. Split-explicit uses 12 acoustic substeps.
[environment.sh](environment.sh) sets `JULIA_CUDA_MEMORY_POOL=none`, one Julia thread and one GC
thread.

Each case ran twice: repetition 1 ran before → after, and repetition 2 ran after → before.
`run_campaign.py` samples `nvidia-smi` once a second for each rank's GPU memory and rejects a
launch if another user's process appears on its GPUs. Times are the slowest rank's elapsed time
over the 100 steps, divided by 100.

## Results

![Seconds per step and peak memory per rank, before and after](weno_float_type_before_after.png)

| Dynamics | GPUs | Before s/step | After s/step | Change | Speedup | Run-to-run spread (before / after) | Peak MiB per rank (before → after) | Weak efficiency 1→2 GPUs (before → after) |
|---|---|---|---|---|---|---|---|---|
| Anelastic | 1 | 0.2964 | 0.2124 | -28.3% | 1.395× | 0.4% / 0.1% | 16,072 → 16,072 |  |
| Anelastic | 2 | 0.4779 | 0.3920 | -18.0% | 1.219× | 1.4% / 1.0% | 21,300 → 21,300 | 62.0% → 54.2% |
| Compressible explicit | 1 | 0.2722 | 0.1888 | -30.6% | 1.442× | 0.0% / 0.1% | 16,790 → 16,790 |  |
| Compressible explicit | 2 | 0.2834 | 0.1999 | -29.5% | 1.418× | 0.1% / 0.0% | 17,820 → 17,820 | 96.0% → 94.4% |
| Compressible split-explicit | 1 | 1.0545 | 0.9698 | -8.0% | 1.087× | 0.0% / 0.1% | 26,006 → 26,006 |  |
| Compressible split-explicit | 2 | 1.1166 | 1.0345 | -7.4% | 1.079× | 0.0% / 0.2% | 27,422 → 27,422 | 94.4% → 93.7% |

Values are means of the two repetitions. CSV versions: [summary.csv](summary.csv) (summary) and
[measurements.csv](measurements.csv) (every launch).

- **Every case saves the same time, about 84 ms per step at 512³ per A100** (82–86 ms). Only the
  WENO tendency kernels changed, and they run once per RK3 stage whatever the dynamics, so this is
  about 28 ms per stage. Anelastic and explicit save 28–31% on one GPU. Split-explicit saves 8%,
  because most of its step is acoustic substepping, which does not use WENO.
- **The 2-GPU overhead did not change.** T₂ − T₁ is 181.5 → 179.6 ms (anelastic), 11.2 → 11.1 ms
  (explicit) and 62.1 → 64.7 ms (split-explicit). Weak efficiency falls only because the compute it
  is measured against got faster: the anelastic distributed pressure solve is now a larger share of
  the step.
- **Peak GPU memory per rank did not change** at all. On a uniform grid WENO stores no coefficient
  arrays: its float type sets only the arithmetic precision inside the kernels. Float64 WENO did
  need more registers (below), but registers are not device memory.
- Max |w| after 110 steps differs by 0.002% (anelastic, 1 GPU) to 2.4% (split-explicit, 1 GPU). At
  that point w is still only 0.2–6 mm/s, so this is what different rounding in the reconstructions
  produces, not a field-by-field accuracy comparison. Every launch of the same version and case
  gave the same max |w|.

## FP64 instructions in the compiled kernels

Rondeau restricts GPU performance counters to administrators (`RmProfilingAdminOnly: 1`), so Nsight
Compute cannot count executed FP64 instructions here. Instead, [dump_sass.jl](dump_sass.jl) dumped
the SASS of every kernel compiled while building a 32³ model and taking two steps, on GPU 2, and
[count_fp64_sass.py](count_fp64_sass.py) counted FP64 instructions per kernel. These are static
counts (instructions in the code, not instructions executed).

| Version | Dynamics | Kernels | Kernels with FP64 | FP64 instructions | DFMA | DMUL | DADD | F64↔F32 conversions | Other (DSETP, RCP64H) |
|---|---|---|---|---|---|---|---|---|---|
| before | anelastic | 63 | 11 | 2,567 | 1,141 | 810 | 230 | 221 | 165 |
| before | compressible explicit | 42 | 5 | 2,535 | 1,125 | 782 | 233 | 230 | 165 |
| before | compressible split-explicit | 60 | 5 | 2,528 | 1,125 | 782 | 230 | 226 | 165 |
| after | anelastic | 63 | 6 | 44 | 16 | 28 | 0 | 0 | 0 |
| after | compressible explicit | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| after | compressible split-explicit | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The FP64 instructions were all in five kernels: `compute_x/y/z_momentum_tendency`,
`compute_potential_temperature_tendency` and `compute_scalar_tendency`. Each had about 500
before the fix and has 0 after, and their register count fell from 60–76 to 40–48 per thread.
Per-kernel CSV: [fp64_sass_kernels.csv](fp64_sass_kernels.csv). The 44 instructions left in
anelastic are in cuBLAS's prebuilt `scal_kernel` variants, which appear only in the anelastic dump
(the case with the FFT pressure solver); they are identical before and after.

## Launches and GPUs

GPU 3 held another user's long job (fpoulin) throughout. Repetition 1 ran on GPU 0 and GPUs 0,1.
During repetition 2, another user's jobs (rmc2corm, `Simulation.jl`) twice started on GPU 0. From
then on the controller took the free GPUs and preferred GPU 1 and GPUs 1,2 (all pairs are
NVLink NV4). The GPUs of each launch are in [runs.json](runs.json). A before/after pair therefore
did not always share a GPU set. The run-to-run spread above, at most 1.4%, includes that.

Superseded launches ([superseded_runs.json](superseded_runs.json), logs in `logs/superseded/`), each
rerun:

- `before_anelastic_1g_r2` (0.29679 s/step): a false positive of the foreign-process check. The
  flagged PID was this launch's own julia rank, which had exited by the time `ps` looked it up.
  `run_campaign.py` now ignores exited processes.
- `before_compressible_splitexplicit_1g_r2` (1.0547 s/step) and `before_anelastic_2g_r2`
  (0.47492 s/step): another user's job started on GPU 0 during the launch.

One launch, `after_compressible_explicit_2g_r2`, was stopped 35 s in, during compilation, so it
could move to GPUs 1,2. It left no record and was run again in full.

## Reproduce

```sh
python3 run_campaign.py   # resumes: skips launches already COMPLETE in runs.json
python3 report.py         # summary.csv, summary.md, weno_float_type_before_after.{png,svg}
# FP64 SASS counts (one GPU):
CUDA_VISIBLE_DEVICES=2 bash -c '. ./environment.sh && for v in before after; do for d in anelastic compressible_explicit compressible_splitexplicit; do
  /u/ajtse/.local/opt/julia-1.12.7/bin/julia --project=/u/ajtse/Breeze.jl/.runtime/weno_float_type_2026-12-06/environment \
    dump_sass.jl /u/ajtse/Breeze.jl/.runtime/weno_float_type_2026-12-06/$v $d /u/ajtse/Breeze.jl/.runtime/weno_float_type_2026-12-06/sass/${v}_$d; done; done'
python3 count_fp64_sass.py /u/ajtse/Breeze.jl/.runtime/weno_float_type_2026-12-06/sass .
```

Launch commands are in `logs/<launch>.command.sh` and the controller log is
`/u/ajtse/Breeze.jl/.runtime/weno_float_type_2026-12-06/logs/controller.log`. These are Rondeau
A100 numbers: compare them only with other Rondeau results, not with the H100 clusters.
