# GPU kernel time per RK3 stage

Mean over all captured stages (3 per step) of the summed GPU duration of every launch
of each kernel, in milliseconds. A row is a kernel short name and its call site: the
innermost Breeze/Oceananigans host-method NVTX range, then the innermost `call/` range
inside it. Every launch is counted once, so a column sums to the stage's kernel time.
Kernels on one GPU can overlap, so that sum can exceed the stage's GPU span (first
kernel start to last kernel end). NCCL kernels include time spent waiting for the
peer rank. Sorted by the slowest rank's time, greatest first.

## nonhydrostatic_2g

2 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % | Rank 1 ms/stage | Rank 1 % |
|---|---|---|---|---|---|---|---|
| 1 | `gpu_permutedims_kernel_` | solve_for_pressure! › solve! | 4 | 24.461 | 19.2 | 24.447 | 19.8 |
| 2 | `ncclDevKernel_SendRecv` | solve_for_pressure! › solve! | 2 | 14.616 | 11.4 | 14.410 | 11.7 |
| 3 | `gpu_broadcast_kernel_cartesian` | solve_for_pressure! › solve! | 3 | 9.297 | 7.3 | 9.294 | 7.5 |
| 4 | `vector_fft` | solve_for_pressure! › solve! | 4 | 6.319 | 4.9 | 6.319 | 5.1 |
| 5 | `gpu__rk3_substep_field_` | pressure_correction_rk3_substep! | 4 | 6.116 | 4.8 | 6.117 | 5.0 |
| 6 | `gpu_compute_Gu_` | compute_interior_tendency_contributions! | 3 | 5.882 | 4.6 | 5.751 | 4.7 |
| 7 | `gpu_compute_Gw_` | compute_interior_tendency_contributions! | 3 | 5.706 | 4.5 | 5.706 | 4.6 |
| 8 | `gpu_compute_Gv_` | compute_interior_tendency_contributions! | 3 | 5.683 | 4.5 | 5.690 | 4.6 |
| 9 | `gpu_compute_Gc_` | compute_interior_tendency_contributions! | 3 | 5.410 | 4.2 | 5.410 | 4.4 |
| 10 | `ncclDevKernel_SendRecv` | update_state! › fill_halo_regions! | 4 | 5.081 | 4.0 | 1.190 | 1.0 |
| 11 | `scal_kernel_ref` | solve_for_pressure! › solve! | 3 | 4.665 | 3.7 | 4.661 | 3.8 |
| 12 | `gpu__pack_buffer_x_to_y_` | solve_for_pressure! › solve! | 1 | 4.477 | 3.5 | 4.476 | 3.6 |
| 13 | `gpu__make_pressure_correction_` | make_pressure_correction! | 1 | 3.771 | 3.0 | 3.765 | 3.1 |
| 14 | `gpu__cache_field_tendencies_` | time_step! | 4 | 3.549 | 2.8 | 3.541 | 2.9 |
| 15 | `regular_fft` | solve_for_pressure! › solve! | 2 | 3.485 | 2.7 | 3.485 | 2.8 |
| 16 | `gpu__update_hydrostatic_pressure_` | compute_auxiliaries! | 3 | 2.353 | 1.8 | 2.330 | 1.9 |
| 17 | `gpu__compute_source_term_` | compute_source_term! | 1 | 2.027 | 1.6 | 2.025 | 1.6 |
| 18 | `gpu__spectral_poisson_solve_` | solve_for_pressure! › solve! | 1 | 1.691 | 1.3 | 1.690 | 1.4 |
| 19 | `gpu__unpack_buffer_y_from_x_` | solve_for_pressure! › solve! | 1 | 1.670 | 1.3 | 1.675 | 1.4 |
| 20 | `gpu__unpack_buffer_x_from_y_` | solve_for_pressure! › solve! | 1 | 1.656 | 1.3 | 1.647 | 1.3 |
| 21 | `gpu__pack_buffer_y_to_x_` | solve_for_pressure! › solve! | 1 | 1.616 | 1.3 | 1.614 | 1.3 |
| 22 | `gpu_unpermute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.604 | 1.3 | 1.602 | 1.3 |
| 23 | `gpu_permute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.595 | 1.2 | 1.593 | 1.3 |
| 24 | `ncclDevKernel_SendRecv` | compute_pressure_correction! › fill_halo_regions! | 4 | 1.272 | 1.0 | 1.317 | 1.1 |
| 25 | `gpu__copy_real_component_` | solve_for_pressure! › solve! | 1 | 1.242 | 1.0 | 1.241 | 1.0 |
| 26 | `gpu__divide_by_` | make_pressure_correction! | 1 | 0.895 | 0.7 | 0.896 | 0.7 |
| 27 | `gpu__copy_from_buffer_` | compute_tendencies! | 8 | 0.397 | 0.3 | 0.397 | 0.3 |
| 28 | `gpu__copy_from_buffer_` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.395 | 0.3 | 0.395 | 0.3 |
| 29 | `gpu_broadcast_kernel_cartesian` | update_state! › fill_halo_regions! | 8 | 0.270 | 0.2 | 0.270 | 0.2 |
| 30 | `gpu_broadcast_kernel_cartesian` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.249 | 0.2 | 0.250 | 0.2 |
| 31 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 5 | 0.096 | 0.1 | 0.090 | 0.1 |
| 32 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.067 | 0.1 | 0.067 | 0.1 |
| 33 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 4 | 0.035 | 0.0 | 0.036 | 0.0 |
| 34 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.029 | 0.0 | 0.030 | 0.0 |
| | **Total kernel time** | | | **127.677** | 100 | **123.428** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms | Rank 1 kernel ms | Rank 1 GPU span ms |
|---|---|---|---|---|
| 1 | 126.462 | 127.407 | 122.712 | 126.007 |
| 2 | 128.858 | 127.660 | 123.706 | 127.516 |
| 3 | 127.711 | 127.602 | 123.865 | 127.613 |
