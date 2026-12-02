# `permutedims!` alone on 512³ arrays (Rondeau A100)

Status: **COMPLETE**.

`gpu_permutedims_kernel_` is the slowest kernel in the 2-GPU nonhydrostatic and anelastic
captures: 4 launches per RK3 stage (12 per step), about 6.1 ms each in Float32, all inside
`solve_for_pressure!` (see
[../oceananigans_float32_nsight_2026-11-26/kernels_per_stage.md](../oceananigans_float32_nsight_2026-11-26/kernels_per_stage.md)).
This run times that call on its own.

## What is timed

Oceananigans 0.117.2's `DistributedFFTBasedPoissonSolver` runs each y-FFT along contiguous
dimension 1 on the GPU. `apply_transform!` in `src/Solvers/discrete_transforms.jl` calls

```julia
permutedims!(buffer.y, parent(storage.yfield), (2, 1, 3))
plan * buffer.y
permutedims!(parent(storage.yfield), buffer.y, (2, 1, 3))
```

for the forward and the backward y-FFT, so a pressure solve makes 4 `permutedims!` calls.
The kernel is GPUArrays' generic `permutedims!` (GPUArrays 11.5.16).

[`benchmarking/distributed/permutedims_benchmark.jl`](../../../distributed/permutedims_benchmark.jl)
builds the same two arrays on one GPU, without MPI:

- `A`, like `storage.yfield`: `parent` of a halo-free `Field` of `Complex{FT}` with
  `indices = (1:512, 1:512, 1:512)` on a 512³ `RectilinearGrid(GPU(), FT)`;
- `B`, like `buffer.y`: `on_architecture(GPU(), zeros(Complex{FT}, 512, 512, 512))`.

Both are `CuArray{Complex{FT}, 3}` of size 512×512×512: 1 GiB each for ComplexF32 and 2 GiB each for ComplexF64.

For each element type the script:

1. checks one round trip (`A → B → A`) against Base's CPU `permutedims`;
2. makes the untimed warm-up calls;
3. times 100 calls, each with CUDA events (`CUDA.@elapsed`), alternating `A → B` and `B → A` as the solver does.

The two directions take the same time: their means differ by under 0.001 ms in the 50-warm-up runs.

Effective bandwidth counts one read and one write of every element: 2 × bytes per array / mean time.

## Results

| Element type | Warm-up calls | Mean ms | Median ms | Min ms | Max ms | Std ms | Effective GB/s |
|---|---|---|---|---|---|---|---|
| ComplexF32 | 5 | 6.585 | 6.143 | 6.140 | 7.923 | 0.761 | 326.1 |
| ComplexF32 | 50 | **6.145** | 6.144 | 6.141 | 6.180 | 0.005 | 349.5 |
| ComplexF64 | 5 | 7.533 | 7.368 | 7.343 | 8.975 | 0.482 | 570.1 |
| ComplexF64 | 50 | **7.369** | 7.368 | 7.342 | 7.400 | 0.010 | 582.9 |

**Steady state** is the 50-warm-up runs: 6.145 ms per call in ComplexF32 and 7.369 ms per call in ComplexF64.

Per-call time of the same kernel in earlier Nsight captures on Rondeau (kernel time / launches, from `kernels.csv`):

| Precision | Isolated (50 warm-up) | In simulation |
|---|---|---|
| ComplexF32 | 6.145 ms | 6.112-6.128 ms (2-GPU nonhydrostatic 2026-11-26, anelastic 2026-11-17 and 2026-11-23); 6.172 ms (1-rank distributed nonhydrostatic 2026-11-26) |
| ComplexF64 | 7.369 ms | 7.296-7.300 ms (2-GPU Oceananigans nonhydrostatic 2026-11-17 and 2026-11-19) |

The isolated call is within 1% of the simulation. CUDA event timing includes the launch, which
Nsight's kernel duration does not.

![Per-call time](permutedims_per_call.png)

### Why the 5-warm-up runs have higher means

The 5-warm-up runs follow the agreed setup. Their first timed calls are slow:

- ComplexF32: calls 1-25 take 7.89 ms.
- ComplexF64: calls 1-10 take 8.95 ms.

Every call after that matches the 50-warm-up runs. The A100 drops its SM clock to 1095 MHz
whenever it idles, and returns to 1410 MHz only after about 0.15-0.25 s of continuous
kernels. The memory clock stays at 1215 MHz throughout. `warmup_50/clocks.csv` is an
`nvidia-smi` trace taken during the 50-warm-up run.

In ComplexF32 the slow/steady ratio, 7.89 / 6.14 = 1.285, matches the clock ratio,
1410 / 1095 = 1.288. This kernel's time therefore follows the SM clock, not DRAM bandwidth.
At steady state it moves 350 GB/s (ComplexF32) and 583 GB/s (ComplexF64), against the
A100-SXM4-40GB's 1555 GB/s peak.

These are Rondeau A100 numbers only; do not compare them with the H100 clusters.

## How it was run

On Rondeau GPU 0, 2026-12-02. GPU 1 was in use by another job; GPUs 2 and 3 were idle.
Julia 1.12.7, Oceananigans 0.117.2, CUDA.jl 6.4.2, GPUArrays 11.5.16, KernelAbstractions 0.9.45,
CUDA driver 13.5 and runtime 13.4. Each run's `metadata.toml` has the versions it used.

The Julia environment is the 2026-11-26 Float32 capture's environment with Breeze removed;
nothing else was re-resolved. Its copy is in [environment/](environment/).
`environment.sh` sets the same thread, memory-pool and temporary-directory settings as earlier Rondeau runs.

```sh
R=/u/ajtse/Breeze.jl/.runtime/permutedims_512_cubed_2026-12-02   # holds environment/ and environment.sh
OUT=/u/ajtse/Breeze.jl/benchmarking/results/rondeau/permutedims_512_cubed_2026-12-02
JULIA=/u/ajtse/.local/opt/julia-1.12.7/bin/julia
SCRIPT=/u/ajtse/Breeze.jl/benchmarking/distributed/permutedims_benchmark.jl
cd $R && export CUDA_VISIBLE_DEVICES=0 && source environment.sh

# arguments: output directory, N, timed calls, warm-up calls
$JULIA --startup-file=no --project=environment $SCRIPT $OUT/warmup_5  512 100 5
$JULIA --startup-file=no --project=environment $SCRIPT $OUT/warmup_50 512 100 50

# GPU 0 clock trace, taken during the warmup_50 run
nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,power.draw \
    --format=csv,nounits -lms 20 > $OUT/warmup_50/clocks.csv

cd $OUT && python3 /u/ajtse/Breeze.jl/benchmarking/distributed/plot_permutedims_benchmark.py \
    permutedims_per_call.png "5 warm-up calls=warmup_5" "50 warm-up calls=warmup_50"
```

## Files

| File | Contents |
|---|---|
| `warmup_5/`, `warmup_50/` | `permutedims_times.csv` (one row per timed call: element type, call, direction, ms), `permutedims_summary.csv` (the table above), `metadata.toml` (device and versions), `run.log` |
| `warmup_50/clocks.csv` | `nvidia-smi` trace of GPU 0 SM clock, memory clock, utilization and power during the 50-warm-up run |
| `permutedims_per_call.png` | Per-call time for both runs and both element types |
| `environment/`, `environment.sh` | Julia environment and shell settings used |
