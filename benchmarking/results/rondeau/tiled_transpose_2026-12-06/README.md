# Tiled y-pencil transpose in the pressure solver (Rondeau A100)

Status: **COMPLETE**. 12/12 validation launches bit-for-bit identical; 24/24 timing launches
complete (1 and 2 GPUs on 2026-12-06, 4 GPUs on 2026-12-07).

## Speedups, level by level

Float32, 512³ cells per GPU, A100-SXM4-40GB. "Before" is Oceananigans 0.117.2 (GPUArrays'
`permutedims!`), "after" is the tiled transpose (`batched_transpose!`).

| Level | Case | Before ms | After ms | Saved ms | Speedup |
|---|---|---|---|---|---|
| Transpose, one call | ComplexF32 512³ | 6.184 | 1.555 | 4.63 | **3.98×** |
| Pressure solve | Anelastic, 2 GPUs | 72.67 | 54.17 | 18.50 | **1.34×** |
| Pressure solve | Anelastic, 4 GPUs | 67.90 | 49.54 | 18.36 | **1.37×** |
| Pressure solve | Nonhydrostatic, 2 GPUs | 84.56 | 66.24 | 18.31 | **1.28×** |
| Pressure solve | Nonhydrostatic, 4 GPUs | 77.32 | 58.99 | 18.33 | **1.31×** |
| Time step | Anelastic, 2 GPUs | 390.9 | 335.1 | 55.8 | **1.17×** |
| Time step | Anelastic, 4 GPUs | 364.4 | 309.1 | 55.3 | **1.18×** |
| Time step | Nonhydrostatic, 2 GPUs | 380.2 | 324.4 | 55.7 | **1.17×** |
| Time step | Nonhydrostatic, 4 GPUs | 357.8 | 301.8 | 56.0 | **1.19×** |
| Pressure solve, time step | Both models, 1 GPU | | | 0 | 1.00× (no separate transpose kernel) |

- The savings are what the kernel predicts, on 2 and on 4 GPUs: 4 transposes per solve ×
  4.63 ms = 18.5 ms, and 3 solves per RK3 step make 55.5 ms. Each rank holds 512³ cells and
  transposes the same 512³ arrays whatever the GPU count, so the saving per step does not grow
  or shrink with the GPU count.
- On one GPU nothing changes. For this grid the single-GPU solvers move the data for the
  y-direction inside cuFFT's 2D (x, y) FFT, in its `regular_fft` kernel, and launch no separate
  transpose kernel, so the changed code never runs
  ([Where the solver transposes](#where-the-solver-transposes); Nsight check in [../nsight_tiled_transpose_2026-12-08](../nsight_tiled_transpose_2026-12-08/README.md)).
- Weak-scaling efficiency (1-GPU step time / N-GPU step time) rises from 54% to 63% at 2 GPUs
  and from 58% to 68% at 4 GPUs (anelastic), and from 56% to 65% and from 59% to 70%
  (nonhydrostatic).

![Transpose, pressure solve and time step, before and after](tiled_transpose_speedups.png)

![Time step split into pressure solves and the rest, weak-scaling efficiency, and the saving per solve of each run](tiled_transpose_breakdown.png)

- Left: the rest of the time step (step time minus 3 × the pressure solve, which was timed
  separately) is the same before and after, within 1 ms: 161, 173 and 161 → 160 ms (anelastic) and
  114, 126 and 126 → 125 ms (nonhydrostatic) on 1, 2 and 4 GPUs. All of the saving is in the
  pressure solve.
- Middle: weak-scaling efficiency, from the step times above.
- Right: each dot is one run's saving per solve (before minus after of the same repetition), and the
  dashed line is the prediction, 4 transposes × 4.63 ms. The two anelastic 4-GPU runs save 19.3
  and 17.4 ms because a few of their solves were slow (up to 121 ms, against a median of 65.5 ms);
  the medians save 18.4 ms.
- Both figures and the tables are written by `python3 report.py`.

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

Nothing changes on CPUs: only GPU (and Reactant) y-transforms take the transposed path
(`FFTBasedDCTArchitecture = Union{GPU, ReactantState}`).

### Where the solver transposes

Oceananigans transposes only for a GPU transform along y alone (`DiscreteTransform` with
`dims == [2]`):

- The distributed solvers (`DistributedFFTBasedPoissonSolver` for nonhydrostatic,
  `DistributedFourierTridiagonalPoissonSolver` for anelastic) transform one dimension per pencil
  (`plan_distributed_transforms.jl`). Each solve makes 2 transposes for the forward y-FFT and 2
  for the backward one.
- On one GPU, `plan_transforms` batches two adjacent periodic dimensions into one cuFFT plan. For
  the CBL's (Periodic, Periodic, Bounded) grid, both single-GPU solvers transform x and y together
  in one 2D cuFFT plan and never call `permutedims!` or `batched_transpose!`. The y-direction data
  movement still happens, inside cuFFT: the 2D plan runs a `vector_fft` kernel (the contiguous
  x pass, the same kernel and time as a dimension-1 FFT) and a `regular_fft` kernel (the strided y
  pass), 1.58 ms each on a 512³ ComplexF32 array, about one array copy ([../nsight_tiled_transpose_2026-12-08](../nsight_tiled_transpose_2026-12-08/README.md)).
  The wording here said "never transpose" until 2026-12-08. Every topology other than (P, P, P), (P, P, B) and (B, P, P), such as
  (Periodic, Bounded, Bounded), transforms one dimension at a time and transposes on one GPU too.
  The Oceananigans Poisson tests below cover these topologies.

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
- The distributed pressure solve makes 4 transposes of ComplexF32 512³ arrays per rank, so the
  kernel predicts a saving of 4 × (6.184 − 1.555) = **18.5 ms per solve** and 55.5 ms per RK3
  time step.
- The SM clock stayed at 1410 MHz in all 137 busy samples of the `nvidia-smi` trace
  ([kernel/clocks.csv](kernel/clocks.csv)).

![Per-call time of the three implementations](kernel_per_call.png)

## 2. Bit-for-bit validation

A transpose only moves values, so the tiled transpose must leave every field bitwise unchanged.
[`benchmarking/distributed/validate_tiled_transpose.jl`](../../../distributed/validate_tiled_transpose.jl)
builds one model, takes 3 time steps, and saves that state. From the saved state it runs one
pressure solve and then 3 time steps, three times:

1. with `batched_transpose!`;
2. again with `batched_transpose!`, a repeat control;
3. after redefining the GPU method of `permute_dimensions!` to call `permutedims!`, the code path
   of Oceananigans 0.117.2.

It compares the pressure after the solve and every prognostic, velocity and pressure field after
the steps, bitwise on every rank. All three runs use the same model, and so the same cuFFT plans,
because separately built plans need not give bitwise identical results. Each launch prints the
source location of the method that GPU y-transforms dispatch to before and after the
redefinition (`batched_transpose.jl:93`, then `validate_tiled_transpose.jl:130`).

| Model | GPUs | Grid | Fields compared | Identical | Max abs. difference |
|---|---|---|---|---|---|
| Anelastic CBL | 1 | 100×72×32 | 20 | 20/20 | 0 |
| Anelastic CBL | 1 | 512×512×512 | 20 | 20/20 | 0 |
| Anelastic CBL | 2 (2×1, NCCL) | 200×72×32 | 20 | 20/20 | 0 |
| Anelastic CBL | 2 (2×1, NCCL) | 1024×512×512 | 20 | 20/20 | 0 |
| Anelastic CBL | 4 (4×1, NCCL) | 400×72×32 | 20 | 20/20 | 0 |
| Anelastic CBL | 4 (4×1, NCCL) | 2048×512×512 | 20 | 20/20 | 0 |
| Nonhydrostatic | 1 | 100×72×32 | 12 | 12/12 | 0 |
| Nonhydrostatic | 1 | 512×512×512 | 12 | 12/12 | 0 |
| Nonhydrostatic | 2 (2×1, NCCL) | 200×72×32 | 12 | 12/12 | 0 |
| Nonhydrostatic | 2 (2×1, NCCL) | 1024×512×512 | 12 | 12/12 | 0 |
| Nonhydrostatic | 4 (4×1, NCCL) | 400×72×32 | 12 | 12/12 | 0 |
| Nonhydrostatic | 4 (4×1, NCCL) | 2048×512×512 | 12 | 12/12 | 0 |

- Each comparison count is 2 references (repeat control, `permutedims!`) × the fields: the
  pressure after the solve, plus after the steps `ρu, ρv, ρw, ρθ, ρqᵛ, u, v, w` and the pressure
  anomaly (anelastic) or `u, v, w, b` and the nonhydrostatic pressure (nonhydrostatic). All
  fields are finite.
- The 2- and 4-GPU launches are the real test, since only the distributed solvers transpose.
  The 200×72×32 and 400×72×32 grids give each rank 100×72×32 cells, which is not square and not
  a multiple of the 32-cell tile, so partial tiles are exercised. The 1-GPU launches only confirm that nothing
  changed where the solver makes no separate transpose.
- [validation.json](validation.json) has one entry per launch; the `COMPARE` lines are in
  [logs/](logs/).

Oceananigans' own tests also pass on GPU 1 with the branch, with
`$R/environment_oceananigans_test` (Oceananigans from the branch plus the test setup's packages,
at the versions of `environment_after`):

| Test file | Architecture | Result |
|---|---|---|
| `test/poisson_solvers/batched_transpose.jl` | CPU and GPU | `Batched transpose \| 41 41` on both |
| `test/poisson_solvers/regular_grids.jl` | GPU | `Poisson solvers 1 \| 208 208` (26 min) |
| `test/poisson_solvers/stretched_grids.jl` | GPU | `Poisson solvers 2 \| 288 288` (64 min) |

The Poisson tests check divergence-free solutions and convergence to analytic solutions on all
eight Periodic/Bounded topologies, including rectangular grids with prime sizes. On one GPU, five
of these topologies transpose ([Where the solver transposes](#where-the-solver-transposes)), so
the tests exercise `batched_transpose!` inside the solver.

## 3. Pressure solves and time steps

[`distributed_cbl_benchmark.jl`](../../../distributed/distributed_cbl_benchmark.jl) with
`--pressure_solves=50` times 50 pressure solves after its timed steps, following 5 untimed ones.
Each solve sits between an `MPI.Barrier` and a `CUDA.synchronize`, and its time is the maximum
over ranks. The solve is the model's own: `solve_for_anelastic_pressure!` or Oceananigans'
`solve_for_pressure!` ([pressure_solve.jl](../../../distributed/pressure_solve.jl)). Every case
ran twice, in alternating order, and the tables give the mean of the two runs.

Pressure solve, one call (mean of 50 per run):

| Model | GPUs | Transposes per solve | Before ms | After ms | Saved ms | Expected saving ms | Speedup | Run-to-run spread (before / after) |
|---|---|---|---|---|---|---|---|---|
| Anelastic | 1 | 0 | 16.79 | 16.77 | 0.02 | 0.00 | 1.001× | 0.2% / 0.0% |
| Anelastic | 2 | 4 | 72.67 | 54.17 | 18.50 | 18.51 | 1.341× | 0.0% / 0.1% |
| Anelastic | 4 | 4 | 67.90 | 49.54 | 18.36 | 18.51 | 1.371× | 1.7% / 1.6% |
| Nonhydrostatic | 1 | 0 | 32.93 | 32.81 | 0.13 | 0.00 | 1.004× | 0.7% / 0.0% |
| Nonhydrostatic | 2 | 4 | 84.56 | 66.24 | 18.31 | 18.51 | 1.276× | 0.0% / 0.1% |
| Nonhydrostatic | 4 | 4 | 77.32 | 58.99 | 18.33 | 18.51 | 1.311× | 0.1% / 0.0% |

Time step (100 timed steps per run, after 10 warm-up steps):

| Model | GPUs | Transposes per step | Before ms | After ms | Saved ms | Expected saving ms | Speedup | Run-to-run spread (before / after) |
|---|---|---|---|---|---|---|---|---|
| Anelastic | 1 | 0 | 211.5 | 211.6 | -0.1 | 0.0 | 1.000× | 0.1% / 0.1% |
| Anelastic | 2 | 12 | 390.9 | 335.1 | 55.8 | 55.5 | 1.166× | 0.7% / 0.4% |
| Anelastic | 4 | 12 | 364.4 | 309.1 | 55.3 | 55.5 | 1.179× | 0.2% / 0.1% |
| Nonhydrostatic | 1 | 0 | 212.3 | 212.4 | -0.1 | 0.0 | 0.999× | 0.0% / 0.1% |
| Nonhydrostatic | 2 | 12 | 380.2 | 324.4 | 55.7 | 55.5 | 1.172× | 0.3% / 0.0% |
| Nonhydrostatic | 4 | 12 | 357.8 | 301.8 | 56.0 | 55.5 | 1.185× | 0.5% / 0.1% |

- **2 and 4 GPUs**: the measured savings are within 1.1% of the kernel prediction for both
  models, in the pressure solve and in the full time step. The step saving is 3 times the solve
  saving (55.8 vs 3 × 18.50 for anelastic on 2 GPUs). The time step speeds up less than the solve
  because the pressure solves are 56% of the anelastic step before the change (3 × 72.67 of
  390.9 ms on 2 GPUs, 3 × 67.90 of 364.4 ms on 4) and 48% after.
- **4-GPU anelastic solves** include occasional slow ones, in both versions (slowest 122 ms
  after, 121 ms before), so their means sit 2–3 ms above their medians. By medians the
  saving is 18.39 ms (65.53 → 47.14 ms).
- The 4-GPU runs are faster than the 2-GPU runs in both versions (364.4 vs 390.9 ms per
  anelastic step before the change). This study does not look into why.
- **1 GPU**: no change, within the run-to-run spread. The single-GPU solvers launch no separate
  transpose kernel for this grid ([Where the solver transposes](#where-the-solver-transposes)). The 0.13 ms in the
  nonhydrostatic solve comes from the second "before" run: its mean is 0.24 ms above its median,
  and its slowest solve took 38.7 ms. The mean medians of the two versions differ by less than
  0.01 ms.
- Even after the change, the 2-GPU anelastic solve takes 3.2× as long as the 1-GPU one (54.2 vs
  16.8 ms), and the 4-GPU solve 3.0× (49.5 ms). The distributed solver also does work that this change does not touch: pencil
  transposes between ranks and separate one-dimensional FFTs.
- Both versions give the same `max|w|` at the end of every run, and the same peak GPU memory on
  the busiest rank (16 072 / 10 512 MiB on 1 GPU, 21 300 / 15 388 MiB on 2 GPUs, 21 958 /
  16 014 MiB on 4 GPUs, anelastic / nonhydrostatic): the tiled transpose needs no extra memory.
- The 4-GPU weak-scaling efficiencies divide by the 1-GPU step times of 2026-12-06 (GPU 1).

These are Rondeau A100 numbers only; do not compare them with the H100 clusters.

## How it was run

Rondeau, 2026-12-06 and 2026-12-07. On 2026-12-06 GPUs 0 and 3 held other users' processes, so
one-GPU runs used GPU 1 and two-GPU runs used GPUs 1 and 2. The 4-GPU runs (GPUs 0–3, all four
connected by NVLink) waited until GPU 3 was free on 2026-12-07. The campaign script checked before each launch that its GPUs held
no other process and logged any that appeared during the run; there were none. Julia 1.12.7,
CUDA.jl 6.4.2, GPUArrays 11.5.16, KernelAbstractions 0.9.45, CUDA driver 13.5 and runtime 13.4;
[kernel/metadata.toml](kernel/metadata.toml) records them. `environment.sh` sets the thread,
memory-pool and temporary-directory settings of the earlier Rondeau runs.

Every launch ran Breeze from a frozen, clean checkout of commit `edda626` (`$R/breeze`), and the
"after" environment took Oceananigans from the worktree at `911dc7c`.
[run_campaign.py](run_campaign.py) checks both commits before it starts.

```sh
R=/u/ajtse/Breeze.jl/.runtime/tiled_transpose_2026-12-06   # environments, Breeze checkout, status.json
OUT=/u/ajtse/Breeze.jl/benchmarking/results/rondeau/tiled_transpose_2026-12-06
JULIA=/u/ajtse/.local/opt/julia-1.12.7/bin/julia

# 1. The transpose alone
cd $R && export CUDA_VISIBLE_DEVICES=1 && source environment.sh
nvidia-smi -i 1 --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,power.draw \
    --format=csv,nounits -lms 20 > $OUT/kernel/clocks.csv &
$JULIA --startup-file=no --project=environment_after \
    /u/ajtse/Breeze.jl/benchmarking/distributed/permutedims_benchmark.jl $OUT/kernel 512 100 50
kill %1
cd $OUT && python3 /u/ajtse/Breeze.jl/benchmarking/distributed/plot_permutedims_benchmark.py \
    kernel_per_call.png "Rondeau GPU 1=kernel"

# 2 and 3. Validation, then timing; then the tables and figure. The script skips launches that
# are already COMPLETE: the 4-GPU layout was added to LAYOUTS on 2026-12-07 and the script rerun.
cd $OUT && python3 run_campaign.py && python3 report.py
```

`run_campaign.py` writes each launch's exact command to `logs/<name>.command.sh`. For example,
the first 2-GPU anelastic timing run was:

```sh
CUDA_VISIBLE_DEVICES=1,2 bash -c '. $OUT/environment.sh && exec timeout --foreground --kill-after=30s 2400s \
    mpiexec --bind-to none -n 2 $JULIA --project=$R/environment_before \
    $R/breeze/benchmarking/distributed/distributed_cbl_benchmark.jl --dynamics=anelastic \
    --size=1024x512x512 --partition=2x1 --time_step=0.005 --float_type=Float32 --simplified=false \
    --random_perturbation=false --comm=NCCL --warmup_steps=10 --time_steps=100 --pressure_solves=50'
```

- Grids: 512×512×512 on 1 GPU (plain `GPU()`), 1024×512×512 on 2 GPUs (2×1 partition) and
  2048×512×512 on 4 GPUs (4×1 partition); NCCL communication and MPI launch on several GPUs.
- Time steps: anelastic 0.01 s on 1 GPU, 0.005 s on 2 GPUs and 0.0025 s on 4 GPUs (the
  weak-scaling Δt of the compressible matrix), nonhydrostatic 10 s.
- Order: the first repetition ran before → after for each case, and the second ran after →
  before.

## Files

| File | Contents |
|---|---|
| `kernel/` | `permutedims_times.csv` (one row per timed call), `permutedims_summary.csv` (section 1 table), `metadata.toml`, `clocks.csv` (`nvidia-smi` trace of GPU 1), `run.log` |
| `kernel_per_call.png` | Per-call time of the three transpose implementations |
| `validation.json` | One entry per validation launch: comparisons identical, transpose methods, peak memory |
| `runs.json`, `measurements.csv` | One entry or row per timing launch: seconds per step, pressure-solve statistics, `max\|w\|`, peak memory |
| `memory_samples.csv` | `nvidia-smi` memory samples, once a second, for every launch |
| `plan.json` | Commits, environments, layouts, time steps and launch order of the campaign |
| `logs/` | Every launch's command and full output |
| `summary.csv`, `summary.md` | The section 1 and 3 tables, written by `report.py` |
| `tiled_transpose_speedups.png`, `.svg` | Transpose, pressure solve and time step, before and after |
| `run_campaign.py`, `report.py` | Campaign runner and report |
| `environment_before/`, `environment_after/`, `environment.sh` | Julia environments and shell settings |
