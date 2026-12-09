# How to verify the tiled-transpose speedup (Rondeau A100)

Status: **COMPLETE**. 8/8 Nsight captures (2026-12-08).

This folder collects the evidence for one claim, so that a reader can check each step without
trusting our summaries:

> Replacing GPUArrays' `permutedims!` with a shared-memory tiled transpose in Oceananigans' GPU
> y-FFT path (commit `911dc7c` on our fork) saves 18.3–18.5 ms per distributed pressure solve and
> 55–56 ms per time step at 512³ cells per A100, on 2 and 4 GPUs. Every field stays
> bit-for-bit identical. On 1 GPU nothing changes.

| # | What to check | Evidence | Check it yourself |
|---|---|---|---|
| 1 | What was changed | The commit: one new kernel file, one call-site change, one test | `git show 911dc7c` |
| 2 | The new kernel replaces the old one in the real pressure solve, and nothing else changes | Nsight Systems captures, before and after | `nsys stats --report cuda_gpu_kern_sum` on the reports below |
| 3 | The new kernel is faster on its own | GPU time of each kernel on the solver's 512³ arrays | `cufft_passes.jl`, about 1 minute on one GPU |
| 4 | The results do not change | 192 bitwise comparisons over 12 launches, all identical | `COMPARE` lines in `../tiled_transpose_2026-12-06/logs/validate_*.log` |
| 5 | The time step gets faster by what the kernel predicts | 48 timed runs, raw logs | `bash recompute_timing_from_logs.sh` |
| 6 | Why 1 GPU is unchanged | Kernel lists of the 1-GPU solve, and cuFFT's own kernels | Sections 2 and 6 |

All numbers are from Rondeau's A100-SXM4-40GB GPUs, Float32, with 512³ cells per GPU. They are not
comparable with the H100 clusters.

## 1. The modification

Repository: <https://github.com/AndiJingzhiTse/Oceananigans.jl>, branch `tiled-transpose`, commit
[`911dc7c`](https://github.com/AndiJingzhiTse/Oceananigans.jl/commit/911dc7cc86118076b177f4df609190c4cf699844).
It is one commit on top of the v0.117.2 release tag (`52ff8e746`), 140 lines added and 8 changed,
in four files:

- `src/Solvers/batched_transpose.jl` (new, 100 lines): the kernel `_batched_transpose!` and
  `permute_dimensions!`, which picks it for the `(2, 1, 3)` permutation on a GPU.
- `src/Solvers/discrete_transforms.jl` (8 lines): the call site, below.
- `src/Solvers/Solvers.jl` (1 line): `include("batched_transpose.jl")`.
- `test/poisson_solvers/batched_transpose.jl` (new, 31 lines): compares with Base's `permutedims`.

The whole change to the solver is in `apply_transform!`, which runs before and after every GPU
y-FFT:

```diff
 function apply_transform!(A, B, plan, transpose_dims, arch)
     old_size = size(A)
     transposed_size = Tuple(old_size[d] for d in transpose_dims)

     if old_size == transposed_size
-        permutedims!(B, A, transpose_dims)
+        permute_dimensions!(B, A, transpose_dims, arch)
         plan * B
-        permutedims!(A, B, transpose_dims)
+        permute_dimensions!(A, B, transpose_dims, arch)
     else
```

The `else` branch for non-square slices gets the same two-line change. The other four changed
lines pass `arch` through: the two `DiscreteTransform` call sites now call
`apply_transform!(…, architecture(transform))`, and both `apply_transform!` methods take it. `permute_dimensions!` calls `batched_transpose!` on a `GPU` for
`(2, 1, 3)`, and `permutedims!` everywhere else.

The kernel works the way the classic CUDA transpose does. Each workgroup of 32×8 threads:

1. reads a 32×32 tile of `A` along `i`, the contiguous dimension, into shared memory;
2. synchronizes;
3. writes the tile to `B` along `j`, the contiguous dimension of `B`.

Both global reads and global writes are coalesced. The old kernel read contiguously but wrote
512 elements apart. The tile has one padding row against shared-memory bank conflicts.

## 2. Nsight: the new kernel replaces the old one, and nothing else changes

Eight Nsight Systems captures: before and after, anelastic and nonhydrostatic, on 1 and 2 GPUs.
Each uses the timing campaign's own environments, its frozen Breeze checkout (`edda626`), its
benchmark arguments and the same GPUs (1, or 1 and 2), with `--nvtx=true --profile=true`. Nsight
records the 10 measured steps after 10 warm-up steps, which is 30 pressure solves.
[run_captures.sh](run_captures.sh) refuses to start unless both checkouts are at their commits
and clean, and unless the GPUs are free.

Every kernel launched inside the pressure solve is listed below. Kernels are attributed to the
solve through NVTX ranges and CUDA launch correlation IDs, by
[`kernel_stage_table.py`](../../../distributed/kernel_stage_table.py). Times are GPU milliseconds
per RK3 stage (one solve per stage). Kernel rows are the slowest rank; the last rows of each table
add up every kernel of the whole stage on each rank, split into NCCL and other kernels:

### anelastic_1g

| Kernel | Launches before | Launches after | Before ms | After ms | Difference ms |
|---|---|---|---|---|---|
| `gpu_solve_batched_tridiagonal_system_kernel_` | 1 | 1 | 4.822 | 4.821 | -0.002 |
| `vector_fft` | 2 | 2 | 3.162 | 3.163 | +0.001 |
| `regular_fft` | 2 | 2 | 3.151 | 3.151 | -0.001 |
| `scal_kernel_ref` | 1 | 1 | 1.557 | 1.557 | -0.000 |
| `gpu_copy_real_component_` | 1 | 1 | 1.255 | 1.255 | +0.000 |
| `partial_mapreduce_grid` | 1 | 1 | 0.005 | 0.005 | +0.000 |
| `gpu_broadcast_kernel_linear` | 1 | 1 | 0.005 | 0.005 | -0.000 |
| **All pressure-solve kernels** | | | **13.957** | **13.956** | **-0.002** |
| Non-NCCL kernels in the whole stage, rank 0 | | | 71.459 | 71.181 | -0.278 |

### anelastic_2g

| Kernel | Launches before | Launches after | Before ms | After ms | Difference ms |
|---|---|---|---|---|---|
| `gpu_permutedims_kernel_` | 4 | 0 | 24.864 | 0.000 | -24.864 |
| `ncclDevKernel_SendRecv` | 2 | 2 | 14.797 | 14.622 | -0.175 |
| `vector_fft` | 4 | 4 | 6.309 | 6.321 | +0.012 |
| `gpu__batched_transpose_` | 0 | 4 | 0.000 | 6.175 | +6.175 |
| `gpu_solve_batched_tridiagonal_system_kernel_` | 1 | 1 | 4.804 | 4.800 | -0.004 |
| `gpu__pack_buffer_x_to_y_` | 1 | 1 | 4.554 | 4.499 | -0.055 |
| `scal_kernel_ref` | 2 | 2 | 3.113 | 3.112 | -0.001 |
| `gpu_broadcast_kernel_cartesian` | 2 | 2 | 1.827 | 1.805 | -0.021 |
| `gpu__unpack_buffer_y_from_x_` | 1 | 1 | 1.684 | 1.678 | -0.006 |
| `gpu__unpack_buffer_x_from_y_` | 1 | 1 | 1.660 | 1.653 | -0.006 |
| `gpu__pack_buffer_y_to_x_` | 1 | 1 | 1.610 | 1.614 | +0.005 |
| `partial_mapreduce_grid` | 2 | 2 | 1.425 | 1.419 | -0.006 |
| `gpu__copy_real_component_` | 1 | 1 | 1.243 | 1.252 | +0.009 |
| `gpu__broadcast_kernel_` | 1 | 1 | 0.898 | 0.895 | -0.003 |
| **All pressure-solve kernels** | | | **68.787** | **49.845** | **-18.941** |
| Non-NCCL kernels in the whole stage, rank 0 | | | 109.046 | 90.253 | -18.793 |
| NCCL kernels in the whole stage, rank 0 | | | 21.955 | 19.310 | -2.645 |
| Non-NCCL kernels in the whole stage, rank 1 | | | 109.383 | 90.202 | -19.181 |
| NCCL kernels in the whole stage, rank 1 | | | 19.147 | 20.386 | +1.238 |

### nonhydrostatic_1g

| Kernel | Launches before | Launches after | Before ms | After ms | Difference ms |
|---|---|---|---|---|---|
| `gpu_broadcast_kernel_cartesian` | 3 | 3 | 9.481 | 9.483 | +0.002 |
| `regular_fft` | 4 | 4 | 6.735 | 6.736 | +0.001 |
| `vector_fft` | 2 | 2 | 3.157 | 3.157 | -0.000 |
| `scal_kernel_ref` | 2 | 2 | 3.109 | 3.108 | -0.000 |
| `gpu__spectral_poisson_solve_` | 1 | 1 | 1.722 | 1.723 | +0.000 |
| `gpu_unpermute_z_indices_` | 1 | 1 | 1.603 | 1.603 | -0.000 |
| `gpu_permute_z_indices_` | 1 | 1 | 1.596 | 1.596 | +0.000 |
| `gpu_copy_real_component_` | 1 | 1 | 1.241 | 1.242 | +0.001 |
| **All pressure-solve kernels** | | | **28.645** | **28.649** | **+0.004** |
| Non-NCCL kernels in the whole stage, rank 0 | | | 69.093 | 69.252 | +0.159 |

### nonhydrostatic_2g

| Kernel | Launches before | Launches after | Before ms | After ms | Difference ms |
|---|---|---|---|---|---|
| `gpu_permutedims_kernel_` | 4 | 0 | 24.512 | 0.000 | -24.512 |
| `ncclDevKernel_SendRecv` | 2 | 2 | 14.640 | 14.656 | +0.016 |
| `gpu_broadcast_kernel_cartesian` | 3 | 3 | 9.335 | 9.454 | +0.119 |
| `vector_fft` | 4 | 4 | 6.319 | 6.325 | +0.007 |
| `gpu__batched_transpose_` | 0 | 4 | 0.000 | 6.198 | +6.198 |
| `scal_kernel_ref` | 3 | 3 | 4.666 | 4.668 | +0.002 |
| `gpu__pack_buffer_x_to_y_` | 1 | 1 | 4.478 | 4.565 | +0.087 |
| `regular_fft` | 2 | 2 | 3.488 | 3.546 | +0.058 |
| `gpu__spectral_poisson_solve_` | 1 | 1 | 1.692 | 1.712 | +0.019 |
| `gpu__unpack_buffer_y_from_x_` | 1 | 1 | 1.677 | 1.680 | +0.003 |
| `gpu__unpack_buffer_x_from_y_` | 1 | 1 | 1.656 | 1.653 | -0.003 |
| `gpu__pack_buffer_y_to_x_` | 1 | 1 | 1.616 | 1.623 | +0.006 |
| `gpu_unpermute_z_indices_` | 1 | 1 | 1.604 | 1.605 | +0.001 |
| `gpu_permute_z_indices_` | 1 | 1 | 1.595 | 1.595 | +0.000 |
| `gpu__copy_real_component_` | 1 | 1 | 1.242 | 1.242 | -0.000 |
| **All pressure-solve kernels** | | | **78.520** | **60.521** | **-17.999** |
| Non-NCCL kernels in the whole stage, rank 0 | | | 106.424 | 88.130 | -18.294 |
| NCCL kernels in the whole stage, rank 0 | | | 17.819 | 80.479 | +62.660 |
| Non-NCCL kernels in the whole stage, rank 1 | | | 106.813 | 89.199 | -17.614 |
| NCCL kernels in the whole stage, rank 1 | | | 21.932 | 22.542 | +0.610 |

What the tables show:

- On 2 GPUs, the four `gpu_permutedims_kernel_` launches per solve (24.5–24.9 ms) are gone, and
  four `gpu__batched_transpose_` launches (6.2 ms) take their place. Every other kernel keeps its
  launch count, and its time changes by at most 0.12 ms (0.18 ms for the solve's NCCL transfer).
- The solve's kernels take 18.9 ms (anelastic) and 18.0 ms (nonhydrostatic) less GPU time.
  Section 3 predicts 4 × (6.115 − 1.537) = 18.3 ms.
- Across the whole stage, the non-NCCL kernels of each rank take 17.6–19.2 ms less, so no kernel
  outside the solve got slower.
- On 1 GPU the solve launches the same kernels before and after, with no `permutedims` or
  transpose kernel among them, and the totals agree within 0.3 ms.

The NCCL rows need care. An NCCL kernel starts when its own rank launches it and finishes when
both ranks have arrived, so its duration includes waiting for the other rank. Each rank's Nsight
starts recording when that rank calls `cudaProfilerStart`, and the two ranks do not start
together. The rank that starts first reaches its first halo exchange about 40 ms into the capture
and waits there until the other rank begins (the "Capture windows" table at the end of
[`solve_kernels_before_after.md`](solve_kernels_before_after.md), read from the SQLite exports):

| Capture | Second rank starts recording | First rank's longest NCCL kernel | Second rank's longest NCCL kernel |
|---|---|---|---|
| `before_anelastic_2g` | 58.8 ms after the first | 65.0 ms, at 52.4 ms | 7.7 ms |
| `after_anelastic_2g` | 23.6 ms after the first | 24.6 ms, at 25.9 ms | 7.7 ms |
| `before_nonhydrostatic_2g` | 27.6 ms after the first | 22.1 ms, at 43.2 ms | 7.6 ms |
| `after_nonhydrostatic_2g` | **1887.0 ms** after the first | **1879.9 ms**, at 40.9 ms | 7.7 ms |

- In `after_nonhydrostatic_2g`, rank 0 sits in one `ncclDevKernel_SendRecv` from 40.9 to
  1920.8 ms; rank 1's first kernel runs at 1915.4 ms. Both ranks' last kernels end at 5199.5
  and 5199.9 ms.
- That kernel is the halo exchange in `compute_pressure_correction! › fill_halo_regions!`, outside
  the pressure solve. The tables average over the 30 captured stages, so the one wait shows up as
  1879.9 / 30 = 62.7 ms per stage: rank 0's NCCL row goes from 17.8 to 80.5 ms, and that
  exchange from 1.84 to 64.35 ms ([`kernels_per_stage.csv`](kernels_per_stage.csv)).
- The same start-up waits account for most of the small NCCL differences in the anelastic table:
  65.0 / 30 = 2.2 ms per stage on rank 0 before, and 24.6 / 30 = 0.8 ms per stage on rank 1 after.
- Apart from that first wait, the captures run at the speed of the runs without Nsight: 214–217 ms
  per step on 1 GPU (211.5–212.4 ms without Nsight), and 328 ms on rank 1 of
  `after_nonhydrostatic_2g` (324.4 ms without Nsight).

This is why the claim uses non-NCCL kernel times from the captures, and wall times only from the
runs without Nsight in section 5.

To check the swap with Nsight's own tool, without our scripts:

```sh
cd /u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08
nsys stats --report cuda_gpu_kern_sum --format csv raw/before_anelastic_2g/rank_0/profile.nsys-rep | grep -E 'permutedims|batched_transpose'
nsys stats --report cuda_gpu_kern_sum --format csv raw/after_anelastic_2g/rank_0/profile.nsys-rep  | grep -E 'permutedims|batched_transpose'
```

The first prints `gpu_permutedims_kernel_` with 120 instances and a 6,215,937 ns average; the
second prints `gpu__batched_transpose_` with 120 instances and a 1,543,396 ns average, and no
`permutedims`. 120 = 4 transposes × 3 stages × 10 steps.

## 3. The kernel on its own

[cufft_passes.jl](cufft_passes.jl) times each operation of the y-FFT on one 512×512×512
ComplexF32 array, the size each rank transposes. It measures GPU time with CUPTI: 20 calls after
100 untimed calls, so the GPU has reached its full clock. Output ([logs/cufft_passes.log](logs/cufft_passes.log)):

| Operation | cuFFT or GPU kernel | ms per call |
|---|---|---|
| `permutedims!(B, A, (2, 1, 3))` (before) | `gpu_permutedims_kernel_` | 6.115 |
| `batched_transpose!(B, A)` (after) | `gpu__batched_transpose_` | **1.537** |
| `copyto!(B, A)`, one read and one write of the array | device-to-device copy | 1.556 |
| FFT along dimension 1, one call | `vector_fft` | 1.581 |
| 2D FFT along dimensions 1 and 2 (the 1-GPU solver's plan) | `vector_fft` + `regular_fft` | 1.580 + 1.578 |

- The tiled transpose takes as long as a plain copy of the array, which is the least any
  transpose can cost. `permutedims!` takes four times as long.
- The distributed solver makes 4 transposes per solve, so the kernel predicts a saving of
  4 × (6.115 − 1.537) = 18.3 ms per solve. The 50-call benchmark of 2026-12-06 predicted
  4 × 4.63 = 18.5 ms.
- [`permutedims_benchmark.jl`](../../../distributed/permutedims_benchmark.jl) gives the same
  result with CUDA events and 100 calls: 6.184 → 1.555 ms
  ([../tiled_transpose_2026-12-06/kernel/](../tiled_transpose_2026-12-06/kernel/permutedims_summary.csv)).

## 4. The results do not change

A transpose only moves values, so every field must stay bitwise identical.
[`validate_tiled_transpose.jl`](../../../distributed/validate_tiled_transpose.jl) builds one
model, takes 3 steps and saves that state. From the saved state it runs one pressure solve and
3 more steps, three times:

1. with the tiled transpose;
2. with the tiled transpose again, a repeat control;
3. with `permutedims!` restored, by redefining the GPU method of `permute_dimensions!`.

It then compares the pressure and every prognostic, velocity and pressure field bitwise. Each
log first prints which method the GPU y-transform dispatches to
(`TRANSPOSE_METHODS tiled=…/batched_transpose.jl:93`), so the comparison is known to be between
the two kernels.

- 12 launches: both models; 1, 2 and 4 GPUs; 512³ cells per GPU and 100×72×32 per rank. The
  small grid is not square and not a multiple of the 32-cell tile, so partial tiles are tested.
- 192 comparisons, all `identical=true max_abs_difference=0.000e+00`. Count them with
  `grep -c identical=true ../tiled_transpose_2026-12-06/logs/validate_*.log`, and check that
  `grep identical=false` finds nothing.
- Oceananigans' own GPU Poisson solver tests pass with the branch (`Poisson solvers 1 | 208 208`,
  `Poisson solvers 2 | 288 288`), plus the new test (`Batched transpose | 41 41` on CPU and GPU);
  see [../tiled_transpose_2026-12-06](../tiled_transpose_2026-12-06/README.md#2-bit-for-bit-validation).

Example command (2 GPUs; the others are in `logs/validate_*.command.sh` there):

```sh
CUDA_VISIBLE_DEVICES=1,2 mpiexec -n 2 julia --project=$R/environment_after \
    $R/breeze/benchmarking/distributed/validate_tiled_transpose.jl --case=anelastic --size=1024x512x512 --steps=3
```

## 5. End-to-end timings, straight from the raw logs

Each of the 48 timing runs in `../tiled_transpose_2026-12-06/logs/` ends with two lines that hold
all the measurements:

```
PRESSURE_SOLVE communication=NCCL calls=50 mean_ms=72.6566 median_ms=72.6365 min_ms=72.1958 max_ms=73.6338
RESULT ... size=1024x512x512 partition=2x1 gpus=2 steps=100 seconds_per_step=3.8958e-01 ... max_abs_w=1.781170e-04 ...
```

(`before_anelastic_2g_r1.log`; the matching "after" run prints `mean_ms=54.1954` and
`seconds_per_step=3.3583e-01`.) [recompute_timing_from_logs.sh](recompute_timing_from_logs.sh)
reads these lines with `grep` and `awk` alone, not our report script. Its output:

```
case                                              step_r1    step_r2    step_ms    solve_r1  solve_r2  solve_ms   max_abs_w
before_anelastic_1g                                 211.4      211.6      211.5       16.77     16.81     16.79   3.552619e-04 3.552619e-04
after_anelastic_1g                                  211.7      211.5      211.6       16.77     16.77     16.77   3.552619e-04 3.552619e-04
before_anelastic_2g                                 389.6      392.2      390.9       72.66     72.67     72.67   1.781170e-04 1.781170e-04
after_anelastic_2g                                  335.8      334.4      335.1       54.20     54.14     54.17   1.781170e-04 1.781170e-04
before_anelastic_4g                                 364.8      363.9      364.4       68.47     67.33     67.90   9.912440e-05 9.912440e-05
after_anelastic_4g                                  309.0      309.2      309.1       49.15     49.94     49.54   9.912440e-05 9.912440e-05
before_oceananigans_nonhydrostatic_1g               212.4      212.3      212.3       32.81     33.06     32.93   2.108434e-05 2.108434e-05
after_oceananigans_nonhydrostatic_1g                212.5      212.3      212.4       32.81     32.80     32.81   2.108434e-05 2.108434e-05
before_oceananigans_nonhydrostatic_2g               380.8      379.5      380.2       84.56     84.55     84.56   2.108080e-05 2.108080e-05
after_oceananigans_nonhydrostatic_2g                324.4      324.5      324.4       66.22     66.27     66.24   2.108080e-05 2.108080e-05
before_oceananigans_nonhydrostatic_4g               358.7      356.9      357.8       77.36     77.29     77.32   2.108549e-05 2.108549e-05
after_oceananigans_nonhydrostatic_4g                302.0      301.7      301.8       59.00     58.98     58.99   2.108549e-05 2.108549e-05
```

- Every "after" row is faster on 2 and 4 GPUs: by 55.3–56.0 ms per step and 18.3–18.5 ms per
  solve, in both repetitions. The 1-GPU rows do not change.
- `max_abs_w` at the end of each run is identical before and after, to all 7 printed digits.
- The two repetitions ran in opposite order (before → after, then after → before), and they agree
  within 1.7% (the anelastic 4-GPU solves); 19 of the 24 pairs agree within 0.5%.

## 6. One GPU: the y-direction data movement is inside cuFFT

On 1 GPU the data also has to be reorganized for the y-direction FFT. It happens inside cuFFT,
not in a separate transpose kernel.

- For the CBL's (Periodic, Periodic, Bounded) grid, the single-GPU solvers plan one 2D cuFFT over
  x and y
  ([`plan_transforms.jl:116`](https://github.com/CliMA/Oceananigans.jl/blob/v0.117.2/src/Solvers/plan_transforms.jl#L116),
  `plan_forward_transform(storage, Periodic(), periodic_dims, …)` with `periodic_dims = [1, 2]`).
  Only a transform along y alone (`dims == [2]`) is wrapped in a transpose
  (`discrete_transforms.jl`, `transpose = … dims == [2] ? (2, 1, 3) : nothing`). Only the
  distributed solvers, which transform one pencil direction at a time, make that transform.
- cuFFT runs the 2D plan as two kernels (section 3). `vector_fft` is the same kernel with the
  same time as a dimension-1 FFT, so it is the contiguous x pass. `regular_fft` is the strided
  y pass. Each takes 1.58 ms, about one copy of the array. In other words, cuFFT does the strided
  y pass at full speed inside its own kernel.
- In the 1-GPU captures above, the solve launches only cuFFT and solver kernels, with no
  `permutedims` or transpose kernel, and the lists are identical before and after.
- On 2 GPUs, the y-FFT runs on a y-pencil and cannot use the 2D plan. Before the change it cost
  6.115 + 1.581 + 6.115 = 13.8 ms (transpose, dimension-1 FFT, transpose back), against 1.58 ms
  for the y pass on 1 GPU. After the change it costs 1.537 + 1.581 + 1.537 = 4.7 ms.

Topologies with a single periodic direction, such as (Periodic, Bounded, Bounded), have no 2D
plan. They transform one direction at a time and use the transpose on 1 GPU too; Oceananigans'
Poisson tests above cover them.

## What this does not show

- Only Rondeau A100s, Float32, 512³ cells per GPU, 2×1 and 4×1 partitions. The H100 clusters and
  other partitions (such as 2×2, where x and y are both split) have not been run with the change.
- The `RESULT` lines of the Nsight runs report 0.76–1.11 s per step, against 0.21–0.39 s without
  Nsight. The benchmark starts its timer before `CUDA.@profile` and stops it after
  ([`distributed_cbl_benchmark.jl`](../../../distributed/distributed_cbl_benchmark.jl), lines
  186–199), so that time includes Nsight starting and stopping its recording. Only the GPU kernel
  durations from the captures are used here. The timings in section 5 come from runs without
  Nsight.
- The change is on our fork only, not yet proposed to Oceananigans.

## Report files

Nsight Systems reports, one per rank (SQLite exports beside each):

| Case | Rank | Report | SHA-256 (start) |
|---|---|---|---|
| `before_anelastic_1g` | 0 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/before_anelastic_1g/rank_0/profile.nsys-rep` | `c5ac040500ef71b3…` |
| `after_anelastic_1g` | 0 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/after_anelastic_1g/rank_0/profile.nsys-rep` | `ec2f0158630942e4…` |
| `before_anelastic_2g` | 0 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/before_anelastic_2g/rank_0/profile.nsys-rep` | `6fe16f2604da1c5c…` |
| `before_anelastic_2g` | 1 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/before_anelastic_2g/rank_1/profile.nsys-rep` | `991316c22da6c8ef…` |
| `after_anelastic_2g` | 0 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/after_anelastic_2g/rank_0/profile.nsys-rep` | `3b288c0324417937…` |
| `after_anelastic_2g` | 1 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/after_anelastic_2g/rank_1/profile.nsys-rep` | `4ab61ba493c95415…` |
| `before_nonhydrostatic_1g` | 0 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/before_nonhydrostatic_1g/rank_0/profile.nsys-rep` | `05698efd159c63d0…` |
| `after_nonhydrostatic_1g` | 0 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/after_nonhydrostatic_1g/rank_0/profile.nsys-rep` | `ddbbafeb015e8039…` |
| `before_nonhydrostatic_2g` | 0 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/before_nonhydrostatic_2g/rank_0/profile.nsys-rep` | `c52e0bffb15de716…` |
| `before_nonhydrostatic_2g` | 1 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/before_nonhydrostatic_2g/rank_1/profile.nsys-rep` | `d97ac98e6316e17e…` |
| `after_nonhydrostatic_2g` | 0 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/after_nonhydrostatic_2g/rank_0/profile.nsys-rep` | `ded7b4463cf83e21…` |
| `after_nonhydrostatic_2g` | 1 | `/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw/after_nonhydrostatic_2g/rank_1/profile.nsys-rep` | `034e33703c8a5c49…` |

The full SHA-256 of each report is in [`captures.json`](captures.json); check one with `sha256sum`.

Download to the laptop (PowerShell):

```powershell
scp -r ajtse@rondeau.math.private.uwaterloo.ca:/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw "C:\Users\andix\Downloads\Nsight Results\nsight_tiled_transpose_2026-12-08"
```

## Files

| File | Contents |
|---|---|
| `run_captures.sh`, `profile_rank.sh`, `environment.sh` | The eight captures: commands, Nsight options, shell settings |
| `logs/<case>.command.sh`, `logs/<case>.log` | Exact command and full output of each capture |
| `captures.json` | Report and SQLite paths with SHA-256 of each report |
| `kernels_per_stage.md`, `.csv` | Every kernel per RK3 stage and call site, all eight captures |
| `solve_kernels_before_after.md`, `.csv` | The section 2 table |
| `compare_solve_kernels.py` | Writes `captures.json`, runs `kernel_stage_table.py`, writes the section 2 tables and the capture windows |
| `cufft_passes.jl`, `logs/cufft_passes.log` | Section 3: each kernel of the y-FFT on its own |
| `recompute_timing_from_logs.sh` | Section 5: timing tables from the raw logs, with `grep` and `awk` |
