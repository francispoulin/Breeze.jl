# A tiled GPU transpose makes distributed pressure solves 1.3× faster

**TL;DR.** On 2 or more GPUs, Oceananigans' FFT pressure solvers transpose a whole 512³ array
4 times per solve, using GPUArrays' generic `permutedims!`, which reaches 22% of the GPU's memory
bandwidth. One Oceananigans commit replaces it with a shared-memory tiled transpose that runs as
fast as a plain copy. Measured on Rondeau's A100s with Float32 and 512³ cells per GPU:

- the transpose is **3.98× faster** (6.18 → 1.56 ms);
- each pressure solve is **18.4 ms shorter** (1.28–1.37×);
- each time step is **55 ms shorter** (1.17–1.19×) on 2 and 4 GPUs;
- every field is bit-for-bit identical, and 1 GPU is unchanged.

```mermaid
flowchart LR
    subgraph P["1 · Problem"]
        direction TB
        P1["Distributed FFT pressure solve<br/>2+ GPUs, x split across GPUs"]
        P2["Each y-FFT is wrapped in<br/>permutedims!(B, A, (2,1,3))<br/>4 per solve, 12 per time step"]
        P3["GPUArrays permutedims!<br/>writes land 512 elements apart<br/>6.18 ms per call, 22% of peak bandwidth"]
        P1 --> P2 --> P3
    end
    subgraph C["2 · Change: one Oceananigans commit"]
        direction TB
        C1["batched_transpose!<br/>32×32 tile through shared memory<br/>coalesced reads and writes"]
        C2["permute_dimensions! uses it<br/>on GPU for (2,1,3),<br/>permutedims! everywhere else"]
        C1 --> C2
    end
    subgraph R["3 · Result: A100, 512³ cells per GPU"]
        direction TB
        R1["Transpose 6.18 → 1.56 ms<br/>as fast as a plain copy"]
        R2["Pressure solve −18.4 ms<br/>1.28–1.37× faster"]
        R3["Time step −55 ms<br/>1.17–1.19× faster"]
        R4["Fields bit-for-bit identical<br/>1 GPU unchanged"]
        R1 --> R2 --> R3 --> R4
    end
    P --> C --> R
```

The change: [`911dc7c`](https://github.com/AndiJingzhiTse/Oceananigans.jl/commit/911dc7cc86118076b177f4df609190c4cf699844)
on the `tiled-transpose` branch of our fork, on top of Oceananigans v0.117.2
([diff against v0.117.2](https://github.com/CliMA/Oceananigans.jl/compare/v0.117.2...AndiJingzhiTse:Oceananigans.jl:tiled-transpose)).
It touches 4 files, +140 / −8 lines.

---

## 1. Where the transpose happens

The distributed solvers (`DistributedFFTBasedPoissonSolver`, `DistributedFourierTridiagonalPoissonSolver`)
transform one direction at a time. For a transform along y alone on a GPU, Oceananigans first
moves y to the front, because, in its own words, "cuFFT decomposes strided dim-2 FFTs into many small
kernels (one per z-level); permutedims + dim-1 is 3.4× faster" (`discrete_transforms.jl`):

```mermaid
flowchart LR
    A["A[i, j, k]<br/>x contiguous"] -->|"transpose (2,1,3)"| B["B[j, i, k]<br/>y contiguous"]
    B -->|"cuFFT along dimension 1"| Bh["B after the FFT<br/>y contiguous"]
    Bh -->|"transpose back"| Ah["A after the FFT<br/>x contiguous"]
```

That is 2 transposes per y-FFT. Each solve does a forward and an inverse y-FFT, which makes 4
transposes per solve, and each RK3 time step solves 3 times, which makes 12 per step. On a 512³
`ComplexF32` array each transpose reads and writes 1.07 GB.

## 2. Why `permutedims!` was slow

GPUArrays' `permutedims!` gives each thread one element. A warp of 32 threads reads 32 neighbouring
elements of `A`, one 256-byte segment, but writes them to `B` 512 elements (4 KiB) apart, so one warp
store touches 32 separate memory segments:

```text
BEFORE: GPUArrays permutedims!   (one thread per element)

  A, x contiguous                         B, y contiguous
  ┌──┬──┬──┬─────┬──┐                     ┌──┬───────┬──┬───────┬──┬───
  │a0│a1│a2│ ... │a31│  ── warp ──►       │b0│ 4 KiB │b1│ 4 KiB │b2│ ...   32 segments
  └──┴──┴──┴─────┴──┘                     └──┴───────┴──┴───────┴──┴───
  1 coalesced read                        32 scattered writes   →  347 GB/s, 22% of 1555 GB/s
```

## 3. The algorithm: a shared-memory tiled transpose

`batched_transpose!` is the classic CUDA tiled transpose, written in KernelAbstractions. A
workgroup of 32×8 threads moves one 32×32 tile of one z-level:

```text
AFTER: batched_transpose!   (32×8 threads move a 32×32 tile; each thread moves 4 elements)

  A, x contiguous            shared memory, 33 × 32           B, y contiguous
  ┌───────────────┐          ┌───────────────┬─┐              ┌───────────────┐
  │ rows along i  │ ──1──►   │     tile      │ │ ──3──►       │ rows along j  │
  │ (coalesced)   │  read    │               │ │  write       │ (coalesced)   │
  └───────────────┘          └───────────────┴─┘              └───────────────┘
                              2: @synchronize, then read the tile transposed
                              extra row: no shared-memory bank conflicts
```

1. **Read.** Consecutive threads take consecutive `i`, the contiguous dimension of `A`, so the reads
   are coalesced.
2. **Synchronize.** The whole tile is now in shared memory.
3. **Write.** Consecutive threads take consecutive `j`, the contiguous dimension of `B`, so the
   writes are coalesced too. The tile has one padding row, so reading it transposed does not make
   every thread of a warp hit the same shared-memory bank.

The kernel, simplified ([full source](https://github.com/AndiJingzhiTse/Oceananigans.jl/blob/911dc7cc86118076b177f4df609190c4cf699844/src/Solvers/batched_transpose.jl)):

```julia
@kernel function _batched_transpose!(B, A)
    tile = @localmem eltype(A) (33, 32)   # 32×32 tile plus one padding row
    # thread (t, r) of tile (tile_i, tile_j, k); each thread loops over 4 values of s
    i = (tile_i - 1) * 32 + t;  j = (tile_j - 1) * 32 + s
    tile[t, s] = A[i, j, k]               # consecutive t → consecutive i: coalesced read
    @synchronize
    j = (tile_j - 1) * 32 + t;  i = (tile_i - 1) * 32 + s
    B[j, i, k] = tile[s, t]               # consecutive t → consecutive j: coalesced write
end
```

The call site in `apply_transform!` changes from `permutedims!` to `permute_dimensions!`. On a GPU,
for `(2, 1, 3)`, that calls `batched_transpose!`; everywhere else, including `ReactantState`, it calls
`permutedims!` as before:

```diff
     if old_size == transposed_size
-        permutedims!(B, A, transpose_dims)
+        permute_dimensions!(B, A, transpose_dims, arch)
         plan * B
-        permutedims!(A, B, transpose_dims)
+        permute_dimensions!(A, B, transpose_dims, arch)
```

The `else` branch for non-square slices gets the same change. Edge tiles are bounds-checked, so any
size works.

## 4. Results

All runs on Rondeau: 4 × A100-SXM4-40GB connected by NVLink, Float32, 512³ cells per GPU, NCCL,
with x split across GPUs (2×1 and 4×1). The convective boundary layer is run with Breeze's
anelastic model and with Oceananigans' nonhydrostatic model. Each case ran twice, in opposite
order; the two runs agree within 1.7%.

**One transpose** (512³, mean of 100 calls after warm-up):

| | `permutedims!` | `batched_transpose!` | `copyto!` (no transpose) | Speedup |
|---|---|---|---|---|
| ComplexF32 | 6.184 ms | **1.555 ms** | 1.562 ms | **3.98×** |
| ComplexF64 | 7.404 ms | **3.170 ms** | 3.121 ms | **2.34×** |

The tiled transpose runs at 1381 GB/s, 89% of the A100's peak and the same as a plain copy, which is
the least any transpose can cost.

**Pressure solve and time step:**

| Model | GPUs | Solve before → after | Speedup | Step before → after | Speedup |
|---|---|---|---|---|---|
| Anelastic | 2 | 72.67 → 54.17 ms | 1.34× | 390.9 → 335.1 ms | 1.17× |
| Anelastic | 4 | 67.90 → 49.54 ms | 1.37× | 364.4 → 309.1 ms | 1.18× |
| Nonhydrostatic | 2 | 84.56 → 66.24 ms | 1.28× | 380.2 → 324.4 ms | 1.17× |
| Nonhydrostatic | 4 | 77.32 → 58.99 ms | 1.31× | 357.8 → 301.8 ms | 1.19× |
| Both | 1 | unchanged | 1.00× | unchanged | 1.00× |

The savings are what the kernel predicts: 4 transposes × 4.63 ms = 18.5 ms per solve, and 3 solves
make 55.5 ms per step. Measured: 18.3–18.5 ms per solve and 55.3–56.0 ms per step. Weak-scaling
efficiency at 4 GPUs rises from 58% to 68% (anelastic) and from 59% to 70% (nonhydrostatic).

![Transpose, pressure solve and time step before and after](https://raw.githubusercontent.com/francispoulin/Breeze.jl/bd4bfebc6ba0d9db301b2ddf5094dee568dddb17/benchmarking/results/rondeau/tiled_transpose_2026-12-06/tiled_transpose_speedups.png)

The rest of the time step does not change, so the whole saving is in the pressure solve:

![Time step split into pressure solves and the rest; weak-scaling efficiency; saving per solve against the prediction](https://raw.githubusercontent.com/francispoulin/Breeze.jl/bd4bfebc6ba0d9db301b2ddf5094dee568dddb17/benchmarking/results/rondeau/tiled_transpose_2026-12-06/tiled_transpose_breakdown.png)

## 5. Why 1 GPU is unchanged

A single GPU also has to reorganize the data for the y-FFT, but it does it inside cuFFT. For a
(Periodic, Periodic, Bounded) grid the single-GPU solver plans one 2D FFT over x and y, so it never
transforms y on its own and never calls the transpose:

```mermaid
flowchart TB
    subgraph G1["1 GPU: one 2D cuFFT plan over x and y"]
        direction LR
        X1["vector_fft<br/>x pass, 1.58 ms"] --> Y1["regular_fft<br/>strided y pass, 1.58 ms"]
    end
    subgraph G2["2+ GPUs: y-FFT on a y-pencil"]
        direction LR
        T1["transpose"] --> F2["vector_fft<br/>1.58 ms"] --> T2["transpose back"]
    end
```

| y-FFT on 512³ ComplexF32 | Before | After |
|---|---|---|
| 1 GPU, inside cuFFT's 2D plan (`regular_fft`) | 1.58 ms | 1.58 ms |
| 2+ GPUs: transpose + FFT + transpose back | 6.12 + 1.58 + 6.12 = **13.8 ms** | 1.54 + 1.58 + 1.54 = **4.7 ms** |

## 6. How we checked it

- **Same results.** A validation script runs the same model from the same saved state with the
  tiled transpose and with `permutedims!` restored, and compares pressure, velocities and every
  prognostic bitwise. That makes 192 comparisons over 12 launches: both models; 1, 2 and 4 GPUs;
  512³ per GPU and a 100×72×32 grid that is neither square nor a multiple of the tile. All 192 are
  identical.
- **Oceananigans' tests pass:** `Poisson solvers 1` 208/208 and `Poisson solvers 2` 288/288 on GPU,
  plus a new `batched_transpose!` test against Base's `permutedims` (41/41 on CPU and GPU).
- **Nsight Systems, before and after, on 2 GPUs.** In 10 time steps (30 solves), 120 launches of
  `gpu_permutedims_kernel_` (6.22 ms each) become 120 launches of `gpu__batched_transpose_`
  (1.54 ms each). Every other kernel keeps its launch count and its time to within 0.2 ms.
- **Every number can be recomputed** from the raw logs with `grep` and `awk`; commands, logs and
  report paths are in the
  [evidence README](https://github.com/francispoulin/Breeze.jl/blob/bd4bfebc6ba0d9db301b2ddf5094dee568dddb17/benchmarking/results/rondeau/nsight_tiled_transpose_2026-12-08/README.md)
  and the
  [benchmark README](https://github.com/francispoulin/Breeze.jl/blob/bd4bfebc6ba0d9db301b2ddf5094dee568dddb17/benchmarking/results/rondeau/tiled_transpose_2026-12-06/README.md).

## 7. Limits and next steps

- Measured only on Rondeau's A100s, in Float32, with x-only partitions (2×1 and 4×1). It has not
  been run on H100s or with 2×2 partitions, where x and y are both split.
- The change lives on our fork. Is there interest in opening it as a pull request to Oceananigans?
