# Tiled y-pencil transpose in the pressure solver (Rondeau A100)

Status: **transpose kernel microbenchmark COMPLETE**; bit-for-bit validation and pressure-solve
and time-step timing in progress.

## What changed

`gpu_permutedims_kernel_` is the slowest kernel in the 2-GPU nonhydrostatic and anelastic Nsight
captures: 4 launches per pressure solve, one solve per RK3 stage, about 6.1 ms each in Float32
([../permutedims_512_cubed_2026-12-02](../permutedims_512_cubed_2026-12-02/README.md)). It is
GPUArrays' generic `permutedims!`, which Oceananigans 0.117.2's `apply_transform!` calls before and
after every y-FFT so that cuFFT runs along the contiguous dimension 1. It reads its source
contiguously but writes its destination with a stride of 512 elements.

Jonathan Dursi (NVIDIA) replaced it with a shared-memory tiled transpose and reported that it
brought the permutation close to a plain GPU copy. We wrote our own version of that idea, in
KernelAbstractions so it also runs on CPUs and AMD GPUs: commit
[`911dc7c`](https://github.com/AndiJingzhiTse/Oceananigans.jl/commit/911dc7cc86118076b177f4df609190c4cf699844)
on the `tiled-transpose` branch of
[our Oceananigans fork](https://github.com/AndiJingzhiTse/Oceananigans.jl/tree/tiled-transpose),
one commit on top of the v0.117.2 tag (`52ff8e746`, the same tree as the registry's 0.117.2):

- `src/Solvers/batched_transpose.jl`: `batched_transpose!(B, A)` sets `B[j, i, k] = A[i, j, k]`.
  Each 32×8-thread workgroup reads a 32×32 tile of `A` along `i` into shared memory and writes it
  to `B` along `j`, so both global reads and global writes are coalesced. The tile has one padding
  row against shared-memory bank conflicts.
- `src/Solvers/discrete_transforms.jl`: `apply_transform!` calls
  `permute_dimensions!(B, A, permutation, arch)`, which uses `batched_transpose!` for the
  `(2, 1, 3)` permutation on a `GPU` and `permutedims!` otherwise (Reactant traces
  `permutedims!`; its arrays cannot take a KernelAbstractions launch).
- `test/poisson_solvers/batched_transpose.jl`: compares `batched_transpose!` with Base's
  `permutedims` for sizes below, at and above the tile, in four element types.

Nothing changes on CPUs, whose transforms never transpose.

## Does this change what the benchmark scripts run?

Only when a run's Julia environment points at the modified Oceananigans.
`benchmarking/distributed/Project.toml` and the tracked `Manifest.toml` take Oceananigans 0.117.2
from the registry (git tree `10751f2a…`), so `distributed_cbl_benchmark.jl` and every earlier
campaign keep running `permutedims!`. This study uses two environments that differ only in the
Oceananigans entry of the manifest:

- [environment_before/](environment_before/): Oceananigans 0.117.2 from the registry;
- [environment_after/](environment_after/): the same, with Oceananigans taken from
  `/u/ajtse/Oceananigans-tiled-transpose` (the `tiled-transpose` branch).

Both take Breeze from a frozen checkout of this repository.

## 1. The transpose alone

[`benchmarking/distributed/permutedims_benchmark.jl`](../../../distributed/permutedims_benchmark.jl)
now times three implementations on the solver's arrays (512³, `parent` of the y-pencil `Field`
and the solver's y-buffer), each with 50 warm-up calls and 100 timed calls (CUDA events),
alternating `A → B` and `B → A`:

- `permutedims!`: GPUArrays 11.5.16, the kernel the solver calls in Oceananigans 0.117.2;
- `batched_transpose!`: the tiled transpose;
- `copyto!`: a device-to-device copy of the same bytes without a transpose, the speed the
  transpose can approach.

Each transpose was checked against Base's CPU `permutedims` for one round trip before timing.

| Element type | `permutedims!` ms | `batched_transpose!` ms | `copyto!` ms | Speedup | Effective GB/s (tiled) |
|---|---|---|---|---|---|
| ComplexF32 | 6.184 | **1.555** | 1.562 | **3.98×** | 1381 |
| ComplexF64 | 7.404 | **3.170** | 3.121 | **2.34×** | 1355 |

Means of 100 calls; standard deviations are 0.005–0.038 ms
([kernel/permutedims_summary.csv](kernel/permutedims_summary.csv)). Effective bandwidth counts
one read and one write of every element; the A100-SXM4-40GB peak is 1555 GB/s.

- The tiled transpose takes as long as a plain copy: 0.4% less in ComplexF32 and 1.6% more in
  ComplexF64. The transpose no longer costs anything beyond moving the bytes.
- `permutedims!` takes 6.184 ms, within 0.6% of the 6.145 ms measured on GPU 0 on 2026-12-02.
- In the pressure solve, which makes 4 transposes of ComplexF32 512³ arrays per rank, this would
  save 4 × (6.184 − 1.555) = **18.5 ms per solve**, and 55.5 ms per RK3 time step.
- The SM clock stayed at 1410 MHz in all 137 busy samples of the `nvidia-smi` trace
  ([kernel/clocks.csv](kernel/clocks.csv)).

![Per-call time of the three implementations](kernel_per_call.png)

These are Rondeau A100 numbers only; do not compare them with the H100 clusters.

## How it was run

On Rondeau GPU 1, 2026-12-06. GPUs 0 and 3 held other users' processes. Julia 1.12.7,
CUDA.jl 6.4.2, GPUArrays 11.5.16, KernelAbstractions 0.9.45, CUDA driver 13.5 and runtime 13.4;
[kernel/metadata.toml](kernel/metadata.toml) records them. `environment.sh` sets the thread,
memory-pool and temporary-directory settings of the earlier Rondeau runs.

```sh
R=/u/ajtse/Breeze.jl/.runtime/tiled_transpose_2026-12-06   # environments and environment.sh
OUT=/u/ajtse/Breeze.jl/benchmarking/results/rondeau/tiled_transpose_2026-12-06
JULIA=/u/ajtse/.local/opt/julia-1.12.7/bin/julia
cd $R && export CUDA_VISIBLE_DEVICES=1 && source environment.sh

nvidia-smi -i 1 --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,power.draw \
    --format=csv,nounits -lms 20 > $OUT/kernel/clocks.csv &
$JULIA --startup-file=no --project=environment_after \
    /u/ajtse/Breeze.jl/benchmarking/distributed/permutedims_benchmark.jl $OUT/kernel 512 100 50
kill %1

cd $OUT && python3 /u/ajtse/Breeze.jl/benchmarking/distributed/plot_permutedims_benchmark.py \
    kernel_per_call.png "Rondeau GPU 1=kernel"
```

The Oceananigans test ran on CPU and on GPU 1 with a small environment
(`$R/environment_oceananigans_test`: Oceananigans from the branch plus the test setup's packages,
at the versions of `environment_after`): `Batched transpose | 41 41` on both.

## Files

| File | Contents |
|---|---|
| `kernel/` | `permutedims_times.csv` (one row per timed call), `permutedims_summary.csv` (the table above), `metadata.toml`, `clocks.csv` (`nvidia-smi` trace of GPU 1), `run.log` |
| `kernel_per_call.png` | Per-call time of the three implementations |
| `environment_before/`, `environment_after/`, `environment.sh` | Julia environments and shell settings |
