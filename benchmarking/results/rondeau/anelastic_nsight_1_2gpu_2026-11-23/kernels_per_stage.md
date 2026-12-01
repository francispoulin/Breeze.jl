# GPU kernel time per RK3 stage

Mean over all captured stages (3 per step) of the summed GPU duration of every launch
of each kernel, in milliseconds. A row is a kernel short name and its call site: the
innermost Breeze/Oceananigans host-method NVTX range, then the innermost `call/` range
inside it. Every launch is counted once, so a column sums to the stage's kernel time.
Kernels on one GPU can overlap, so that sum can exceed the stage's GPU span (first
kernel start to last kernel end). NCCL kernels include time spent waiting for the
peer rank. Sorted by the slowest rank's time, greatest first.

## anelastic_2g

2 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % | Rank 1 ms/stage | Rank 1 % |
|---|---|---|---|---|---|---|---|
| 1 | `gpu_permutedims_kernel_` | solve_for_anelastic_pressure! › solve! | 4 | 24.461 | 15.6 | 24.455 | 15.7 |
| 2 | `ncclDevKernel_SendRecv` | solve_for_anelastic_pressure! › solve! | 2 | 14.550 | 9.3 | 14.484 | 9.3 |
| 3 | `gpu_compute_potential_temperature_tendency_` | compute_thermodynamic_tendency! | 1 | 12.340 | 7.9 | 12.362 | 7.9 |
| 4 | `gpu_compute_z_momentum_tendency_` | compute_momentum_tendencies! | 1 | 11.824 | 7.6 | 11.834 | 7.6 |
| 5 | `gpu_compute_y_momentum_tendency_` | compute_momentum_tendencies! | 1 | 10.951 | 7.0 | 10.956 | 7.0 |
| 6 | `gpu_compute_scalar_tendency_` | compute_tendencies! | 1 | 10.900 | 7.0 | 10.906 | 7.0 |
| 7 | `gpu_compute_x_momentum_tendency_` | compute_momentum_tendencies! | 1 | 10.870 | 6.9 | 10.870 | 7.0 |
| 8 | `gpu__ssp_rk3_substep_` | ssp_rk3_substep! | 5 | 8.396 | 5.4 | 8.402 | 5.4 |
| 9 | `vector_fft` | solve_for_anelastic_pressure! › solve! | 4 | 6.312 | 4.0 | 6.313 | 4.0 |
| 10 | `gpu_solve_batched_tridiagonal_system_kernel_` | solve_for_anelastic_pressure! › solve! | 1 | 4.801 | 3.1 | 4.797 | 3.1 |
| 11 | `gpu__pack_buffer_x_to_y_` | solve_for_anelastic_pressure! › solve! | 1 | 4.467 | 2.9 | 4.470 | 2.9 |
| 12 | `gpu__pressure_correct_momentum_` | make_pressure_correction! | 1 | 3.795 | 2.4 | 3.788 | 2.4 |
| 13 | `gpu_broadcast_kernel_cartesian` | store_initial_state! | 1.66667 | 3.157 | 2.0 | 3.156 | 2.0 |
| 14 | `scal_kernel_ref` | solve_for_anelastic_pressure! › solve! | 2 | 3.111 | 2.0 | 3.111 | 2.0 |
| 15 | `gpu__compute_auxiliary_thermodynamic_variables_` | compute_auxiliary_thermodynamic_variables! | 1 | 2.896 | 1.9 | 2.901 | 1.9 |
| 16 | `gpu__compute_velocities_` | compute_velocities! | 1 | 2.699 | 1.7 | 2.698 | 1.7 |
| 17 | `gpu__compute_anelastic_source_term_` | compute_anelastic_source_term! | 1 | 2.034 | 1.3 | 2.033 | 1.3 |
| 18 | `gpu_broadcast_kernel_cartesian` | solve_for_anelastic_pressure! › solve! | 2 | 1.794 | 1.1 | 1.794 | 1.1 |
| 19 | `gpu__unpack_buffer_y_from_x_` | solve_for_anelastic_pressure! › solve! | 1 | 1.673 | 1.1 | 1.675 | 1.1 |
| 20 | `gpu__unpack_buffer_x_from_y_` | solve_for_anelastic_pressure! › solve! | 1 | 1.654 | 1.1 | 1.653 | 1.1 |
| 21 | `gpu__pack_buffer_y_to_x_` | solve_for_anelastic_pressure! › solve! | 1 | 1.609 | 1.0 | 1.608 | 1.0 |
| 22 | `ncclDevKernel_SendRecv` | compute_velocities! › fill_halo_regions! | 6 | 1.482 | 0.9 | 1.573 | 1.0 |
| 23 | `ncclDevKernel_SendRecv` | update_state! › fill_halo_regions! | 5 | 1.468 | 0.9 | 1.543 | 1.0 |
| 24 | `ncclDevKernel_SendRecv` | compute_pressure_correction! › fill_halo_regions! | 4 | 1.435 | 0.9 | 1.055 | 0.7 |
| 25 | `partial_mapreduce_grid` | solve_for_anelastic_pressure! › solve! | 2 | 1.411 | 0.9 | 1.412 | 0.9 |
| 26 | `gpu__copy_real_component_` | solve_for_anelastic_pressure! › solve! | 1 | 1.243 | 0.8 | 1.243 | 0.8 |
| 27 | `gpu__broadcast_kernel_` | solve_for_anelastic_pressure! › solve! | 1 | 0.895 | 0.6 | 0.895 | 0.6 |
| 28 | `ncclDevKernel_SendRecv` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.752 | 0.5 | 0.772 | 0.5 |
| 29 | `gpu__copy_from_buffer_` | compute_velocities! › fill_halo_regions! | 12 | 0.680 | 0.4 | 0.678 | 0.4 |
| 30 | `gpu__copy_from_buffer_` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.453 | 0.3 | 0.452 | 0.3 |
| 31 | `gpu_broadcast_kernel_cartesian` | update_state! › fill_halo_regions! | 10 | 0.437 | 0.3 | 0.377 | 0.2 |
| 32 | `gpu_broadcast_kernel_cartesian` | compute_velocities! › fill_halo_regions! | 12 | 0.412 | 0.3 | 0.419 | 0.3 |
| 33 | `gpu__copy_from_buffer_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 6 | 0.340 | 0.2 | 0.339 | 0.2 |
| 34 | `gpu_broadcast_kernel_cartesian` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.263 | 0.2 | 0.264 | 0.2 |
| 35 | `gpu_broadcast_kernel_cartesian` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 6 | 0.197 | 0.1 | 0.197 | 0.1 |
| 36 | `gpu__fill_periodic_south_and_north_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.160 | 0.1 | 0.155 | 0.1 |
| 37 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 5 | 0.160 | 0.1 | 0.136 | 0.1 |
| 38 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.103 | 0.1 | 0.102 | 0.1 |
| 39 | `gpu__fill_periodic_south_and_north_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.076 | 0.0 | 0.076 | 0.0 |
| 40 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 5 | 0.062 | 0.0 | 0.050 | 0.0 |
| 41 | `gpu__fill_bottom_and_top_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.057 | 0.0 | 0.046 | 0.0 |
| 42 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.027 | 0.0 | 0.027 | 0.0 |
| 43 | `gpu__fill_bottom_and_top_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.022 | 0.0 | 0.023 | 0.0 |
| 44 | `gpu__compute_z_bcs_` | time_step! | 3 | 0.018 | 0.0 | 0.018 | 0.0 |
| | **Total kernel time** | | | **156.447** | 100 | **156.117** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms | Rank 1 kernel ms | Rank 1 GPU span ms |
|---|---|---|---|---|
| 1 | 163.583 | 167.621 | 162.570 | 166.510 |
| 2 | 152.890 | 156.729 | 152.893 | 156.714 |
| 3 | 152.869 | 156.907 | 152.887 | 156.921 |
