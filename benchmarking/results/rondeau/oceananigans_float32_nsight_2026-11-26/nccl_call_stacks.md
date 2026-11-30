# Where NCCL is called inside `compute_pressure_correction!` (NonhydrostaticModel, 2 GPUs)

`compute_pressure_correction!` makes no NCCL calls itself. In each call, all NCCL traffic comes
from three of its callees:

| Callee (NVTX range) | NCCL groups per call | Calls in each group | NCCL call site |
|---|---|---|---|
| `fill_halo_regions!(model.velocities, …)` (`call/fill_halo_regions!`) | 3 (one each for `u`, `v`, `w`) | 2 `ncclSend` + 2 `ncclRecv` | [`nccl_distributed.jl#L121-L123`][nd-group] |
| `solve_for_pressure!` → `solve!` (`call/solve!`) | 2 (forward `transpose_y_to_x!`, backward `transpose_x_to_y!`) | 1 `ncclSend` + 1 `ncclRecv` | [`nccl_transpose.jl#L64-L72`][nt-group] |
| `fill_halo_regions!(p_Δt)` (`call/fill_halo_regions!`) | 1 | 2 `ncclSend` + 2 `ncclRecv` | [`nccl_distributed.jl#L121-L123`][nd-group] |

Code links are permalinks to Oceananigans [`v0.117.2`][tag]
(commit `52ff8e74644c632b2ed18394265b104aa72932d6`), the version this run used. That commit's tree
hash, `10751f2a96272e0caa66b342c2990b9885f4a21b`, equals the `git-tree-sha1` recorded for
Oceananigans in the run's `Manifest.toml`, so the line numbers match the code that was profiled.

## Case

- Report: `/u/ajtse/Breeze.jl/.runtime/oceananigans_float32_nsight_2026-11-26/raw/nonhydrostatic_2g/rank_0/profile.nsys-rep`
  (rank 0; 10 captured time steps, 30 RK3 substeps).
- `nonhydrostatic_2g`: 1024×512×512 grid on 2 GPUs with `NCCLDistributed`. The partition is 2×1
  (`Rx = 2`, `Ry = 1`), so on 2 GPUs a rank's only neighbour in x is the other rank.
- The grid has uniform spacing, so the pressure solver is `DistributedFFTBasedPoissonSolver`
  ([`NonhydrostaticModels.jl#L28-L31`][solver-choice]).

## Evidence from the profile

Each NCCL NVTX event (domain `NCCL`) was assigned to the smallest `Oceananigans`-domain NVTX range
on the same thread that contains it. The queries were bounded SQL over `NVTX_EVENTS`, run with the
Nsight Systems agent skill. All 30 `compute_pressure_correction!` instances on rank 0 have the same
counts:

```
NonhydrostaticModels/compute_pressure_correction!     no NCCL calls of its own
├─ call/fill_halo_regions!   (velocities)             3 × [ncclGroupStart, 2 ncclSend, 2 ncclRecv, ncclGroupEnd]
├─ call/solve_for_pressure!
│  └─ NonhydrostaticModels/solve_for_pressure!
│     ├─ NonhydrostaticModels/compute_source_term!    no NCCL
│     └─ call/solve!                                  2 × [ncclGroupStart, ncclSend, ncclRecv, ncclGroupEnd]
│                                                     + 2 ncclCommUserRank, 2 ncclCommCount
└─ call/fill_halo_regions!   (pressure)               1 × [ncclGroupStart, 2 ncclSend, 2 ncclRecv, ncclGroupEnd]
```

Across all 10 captured steps, every `ncclSend`, `ncclRecv` and `ncclGroupEnd` falls inside a
`call/fill_halo_regions!` or `call/solve!` range.

The `call/…` ranges are not part of Oceananigans. The benchmark's NVTX instrumentation adds them
around call sites of `fill_halo_regions!`, `solve!` and `solve_for_pressure!`
([`nvtx_instrumentation.jl#L37-L38`](../../../distributed/nvtx_instrumentation.jl#L37-L38)).
No ranges cover the frames between `call/solve!` and the NCCL calls (FFTs, transposes, spectral solve).

### The CPU-side range durations do not measure GPU cost

| `compute_pressure_correction!` instances | Duration on the host timeline |
|---|---|
| 1–9 | 0.9–3.4 ms |
| 10–30 | 75–83 ms |

In the slowest instance, the 28 `cuLaunchKernelEx` calls inside the velocity halo fill take
26.5 ms, about 1 ms per launch. The 17 inside `call/solve!` take 29.6 ms. The likely cause is
that the host is waiting for space in a full GPU queue, while the GPU's kernel row is almost
continuously busy. The 6.1 ms `ncclGroupEnd` of the backward transpose in that instance is probably
the same wait. Host-side NVTX durations therefore show when the host finished queueing work, not how
long the GPU spent on it. GPU time per range needs the `nvtx_gpu_proj_trace` recipe, which is
available in the installed nsys 2024.5.1.

## Call stacks

### 1. Velocity halo fill: 3 NCCL groups

1. [`pressure_correction.jl#L12`][pc-L12]: `fill_halo_regions!(model.velocities, model.clock, fields(model))`.
   The NVTX range `call/fill_halo_regions!` starts here.
2. [`field_tuples.jl#L71-L72`][ft-nt]: the `NamedTuple` method passes `values(fields)` on.
3. [`field_tuples.jl#L76-L81`][ft-tuple]: the `Tuple` method. Distributed fields are not
   `tupled_fillable`: `TupledFillField` requires a `SerialGrid`
   ([`field_tuples.jl#L88-L94`][ft-fillable]). So [line 80][ft-L80] fills `u`, `v` and `w` one at a
   time, which gives one NCCL group per component.
4. [`halo_communication.jl#L47-L55`][hc-field]: `fill_halo_regions!(::DistributedField)` adds
   `field.communication_buffers`.
5. [`halo_communication.jl#L65-L67`][hc-grid]: the `grid::DistributedGrid` method calls
   `distributed_fill_halo_regions!`.
6. [`halo_communication.jl#L71-L79`][hc-regions]:
   - [Line 76][hc-L76]: `distributed_fill_halo_events!` loops over the sides.
   - [Line 77][hc-L77]: `fill_corners!`. The NCCL method returns without communicating, because a 2×1
     partition has no corner neighbours ([`nccl_distributed.jl#L171-L176`][nd-corners]).
7. [`halo_communication.jl#L83-L87`][hc-events]: `distributed_fill_halo_event!`, once per side. Only
   west/east communicates, since y has one rank. The profile shows one NCCL group per field.
8. [`nccl_distributed.jl#L105-L123`][nd-event]: the NCCL extension's method for
   `arch::NCCLDistributedArchitecture`:
   - [Line 116][nd-L116]: pack the send buffers.
   - [Line 121][nd-L121]: `NCCL.groupStart()` → `ncclGroupStart`
   - [Line 122][nd-L122]: `enqueue_nccl_send_recv!(kernel!, …)`
   - [Line 123][nd-L123]: `NCCL.groupEnd()` → `ncclGroupEnd`
9. [`nccl_distributed.jl#L237-L240`][nd-enqueue]: `enqueue_nccl_send_recv!(::DistributedFillHalo{<:WestAndEast})`
   calls `_nccl_send_recv_dual!(bufs.west, …, bufs.east, …)`.
10. [`nccl_distributed.jl#L227-L235`][nd-dual]: `_nccl_send_recv_dual!`:
    - [Lines 230-231][nd-send]: `NCCL.Send` to the west and east neighbours → 2 `ncclSend`
    - [Lines 232-233][nd-recv]: `NCCL.Recv!` from the east and west neighbours → 2 `ncclRecv`

### 2. Pressure halo fill: 1 NCCL group

1. [`pressure_correction.jl#L19`][pc-L19]: `fill_halo_regions!(p_Δt)`. The NVTX range
   `call/fill_halo_regions!` starts here.
2. Continues from step 4 of stack 1. It is a single `DistributedField`, so it skips the tuple steps
   and makes one NCCL group.

### 3. Pressure solve: 2 NCCL groups

1. [`pressure_correction.jl#L16`][pc-L16]: `solve_for_pressure!(p_Δt, model.pressure_solver, …)`.
   The NVTX range `call/solve_for_pressure!` starts here.
2. [`solve_for_pressure.jl#L120-L125`][sfp] (NVTX `NonhydrostaticModels/solve_for_pressure!`):
   - [Line 121][sfp-L121]: `compute_source_term!`, no NCCL.
   - [Line 123][sfp-L123]: `solve!(pressure, solver)`. The NVTX range `call/solve!` starts here.
3. [`distributed_fft_based_poisson_solver.jl#L139-L169`][fft-solve]: `solve!(x, ::DistributedFFTBasedPoissonSolver)`
   calls four transposes. Only two of them communicate:
   - [Line 146][fft-L146]: `transpose_z_to_y!`. No NCCL: dispatches to `transpose_z_to_y!(::SlabYFields) = nothing`
     ([`distributed_transpose.jl#L26`][dt-L26]).
   - [Line 148][fft-L148]: `transpose_y_to_x!` → **NCCL group 1** (steps 4-7).
   - [Line 156][fft-L156]: `_spectral_poisson_solve!` kernel.
   - [Line 160][fft-L160]: `transpose_x_to_y!` → **NCCL group 2** (steps 4-7).
   - [Line 162][fft-L162]: `transpose_y_to_z!`. No NCCL: dispatches to `transpose_y_to_z!(::SlabYFields) = nothing`
     ([`distributed_transpose.jl#L27`][dt-L27]).

   The z↔y transposes do nothing because, with `Ry == 1`, the z↔y communication buffer is `nothing`
   ([`transposable_field.jl#L76-L79`][tf-buffers]). That makes the storage a `SlabYFields`, whose method
   is chosen before the NCCL one.
4. [`distributed_transpose.jl#L199`][dt-L199]: the generic `transpose_y_to_x!(pf) = transpose_y_to_x!(architecture(pf.zfield), pf)`,
   generated by the loop at [line 121][dt-L121], dispatches on the architecture.
5. [`nccl_transpose.jl#L20-L24`][nt-yx] (`transpose_y_to_x!`) and [`#L26-L30`][nt-xy] (`transpose_x_to_y!`):
   the NCCL extension's methods for `arch::NCCLDistributedArchitecture`. They look up the NCCL
   subcommunicator for `pf.comms.xy`.
6. [`nccl_transpose.jl#L77-L82`][nt-yx-impl] (`nccl_transpose_y_to_x!`) and [`#L84-L89`][nt-xy-impl]
   (`nccl_transpose_x_to_y!`): pack kernel, `nccl_alltoall!`, unpack kernel.
7. [`nccl_transpose.jl#L47-L75`][nt-alltoall]: `nccl_alltoall!`:
   - [Line 48][nt-L48]: `NCCL.rank(nccl_comm)` → `ncclCommUserRank`
   - [Line 49][nt-L49]: `NCCL.size(nccl_comm)` → `ncclCommCount`
   - [Line 53][nt-L53]: local `copyto!` of this rank's own block (no NCCL)
   - [Line 64][nt-L64]: `NCCL.groupStart()` → `ncclGroupStart`
   - [Line 69][nt-L69]: `ncclSend` to the other rank
   - [Line 70][nt-L70]: `ncclRecv` from the other rank
   - [Line 72][nt-L72]: `NCCL.groupEnd()` → `ncclGroupEnd`

## Possible follow-ups

- Run `nvtx_gpu_proj_trace` on this report to get GPU time per NVTX range, for example the halo fills
  against the solve's transposes.
- Add NVTX ranges inside `solve!` around the FFTs, the two communicating transposes and the spectral
  solve, so the timeline separates them.

[tag]: https://github.com/CliMA/Oceananigans.jl/tree/52ff8e74644c632b2ed18394265b104aa72932d6
[solver-choice]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Models/NonhydrostaticModels/NonhydrostaticModels.jl#L28-L31
[pc-L12]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Models/NonhydrostaticModels/pressure_correction.jl#L12
[pc-L16]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Models/NonhydrostaticModels/pressure_correction.jl#L16
[pc-L19]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Models/NonhydrostaticModels/pressure_correction.jl#L19
[sfp]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Models/NonhydrostaticModels/solve_for_pressure.jl#L120-L125
[sfp-L121]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Models/NonhydrostaticModels/solve_for_pressure.jl#L121
[sfp-L123]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Models/NonhydrostaticModels/solve_for_pressure.jl#L123
[ft-nt]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Fields/field_tuples.jl#L71-L72
[ft-tuple]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Fields/field_tuples.jl#L76-L81
[ft-L80]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Fields/field_tuples.jl#L80
[ft-fillable]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/Fields/field_tuples.jl#L88-L94
[hc-field]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/halo_communication.jl#L47-L55
[hc-grid]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/halo_communication.jl#L65-L67
[hc-regions]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/halo_communication.jl#L71-L79
[hc-L76]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/halo_communication.jl#L76
[hc-L77]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/halo_communication.jl#L77
[hc-events]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/halo_communication.jl#L83-L87
[nd-event]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L105-L123
[nd-group]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L121-L123
[nd-L116]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L116
[nd-L121]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L121
[nd-L122]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L122
[nd-L123]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L123
[nd-corners]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L171-L176
[nd-dual]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L227-L235
[nd-send]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L230-L231
[nd-recv]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L232-L233
[nd-enqueue]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_distributed.jl#L237-L240
[fft-solve]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_fft_based_poisson_solver.jl#L139-L169
[fft-L146]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_fft_based_poisson_solver.jl#L146
[fft-L148]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_fft_based_poisson_solver.jl#L148
[fft-L156]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_fft_based_poisson_solver.jl#L156
[fft-L160]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_fft_based_poisson_solver.jl#L160
[fft-L162]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_fft_based_poisson_solver.jl#L162
[dt-L26]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_transpose.jl#L26
[dt-L27]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_transpose.jl#L27
[dt-L121]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_transpose.jl#L121
[dt-L199]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/distributed_transpose.jl#L199
[tf-buffers]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/src/DistributedComputations/transposable_field.jl#L76-L79
[nt-yx]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L20-L24
[nt-xy]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L26-L30
[nt-alltoall]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L47-L75
[nt-L48]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L48
[nt-L49]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L49
[nt-L53]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L53
[nt-group]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L64-L72
[nt-L64]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L64
[nt-L69]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L69
[nt-L70]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L70
[nt-L72]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L72
[nt-yx-impl]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L77-L82
[nt-xy-impl]: https://github.com/CliMA/Oceananigans.jl/blob/52ff8e74644c632b2ed18394265b104aa72932d6/ext/OceananigansNCCLExt/nccl_transpose.jl#L84-L89
