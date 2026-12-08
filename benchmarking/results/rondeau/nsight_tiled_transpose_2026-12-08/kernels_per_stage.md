# GPU kernel time per RK3 stage

Mean over all captured stages (3 per step) of the summed GPU duration of every launch
of each kernel, in milliseconds. A row is a kernel short name and its call site: the
innermost Breeze/Oceananigans host-method NVTX range, then the innermost `call/` range
inside it. Every launch is counted once, so a column sums to the stage's kernel time.
Kernels on one GPU can overlap, so that sum can exceed the stage's GPU span (first
kernel start to last kernel end). NCCL kernels include time spent waiting for the
peer rank. Sorted by the slowest rank's time, greatest first.

## before_anelastic_1g

1 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % |
|---|---|---|---|---|---|
| 1 | `gpu__ssp_rk3_substep_` | ssp_rk3_substep! | 5 | 8.392 | 11.7 |
| 2 | `gpu_compute_z_momentum_tendency_` | compute_momentum_tendencies! | 1 | 6.410 | 9.0 |
| 3 | `gpu_compute_potential_temperature_tendency_` | compute_thermodynamic_tendency! | 1 | 6.338 | 8.9 |
| 4 | `gpu_compute_x_momentum_tendency_` | compute_momentum_tendencies! | 1 | 5.666 | 7.9 |
| 5 | `gpu_compute_y_momentum_tendency_` | compute_momentum_tendencies! | 1 | 5.584 | 7.8 |
| 6 | `gpu_compute_scalar_tendency_` | compute_tendencies! | 1 | 5.448 | 7.6 |
| 7 | `gpu_solve_batched_tridiagonal_system_kernel_` | solve_for_anelastic_pressure! › solve! | 1 | 4.822 | 6.7 |
| 8 | `gpu__pressure_correct_momentum_` | make_pressure_correction! | 1 | 3.589 | 5.0 |
| 9 | `gpu_broadcast_kernel_cartesian` | store_initial_state! | 1.66667 | 3.332 | 4.7 |
| 10 | `vector_fft` | solve_for_anelastic_pressure! › solve! | 2 | 3.162 | 4.4 |
| 11 | `regular_fft` | solve_for_anelastic_pressure! › solve! | 2 | 3.151 | 4.4 |
| 12 | `gpu__compute_auxiliary_thermodynamic_variables_` | compute_auxiliary_thermodynamic_variables! | 1 | 2.998 | 4.2 |
| 13 | `gpu__compute_velocities_` | compute_velocities! | 1 | 2.712 | 3.8 |
| 14 | `gpu__compute_anelastic_source_term_` | compute_anelastic_source_term! | 1 | 2.048 | 2.9 |
| 15 | `scal_kernel_ref` | solve_for_anelastic_pressure! › solve! | 1 | 1.557 | 2.2 |
| 16 | `gpu_copy_real_component_` | solve_for_anelastic_pressure! › solve! | 1 | 1.255 | 1.8 |
| 17 | `gpu__fill_periodic_west_and_east_halo_` | compute_velocities! › fill_halo_regions! | 6 | 1.195 | 1.7 |
| 18 | `gpu__fill_periodic_west_and_east_halo_` | update_state! › fill_halo_regions! | 4 | 1.059 | 1.5 |
| 19 | `gpu__fill_periodic_west_and_east_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.788 | 1.1 |
| 20 | `gpu_fill_kernel_` | compute_anelastic_source_term! | 1 | 0.693 | 1.0 |
| 21 | `gpu__fill_periodic_west_and_east_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.601 | 0.8 |
| 22 | `gpu__fill_periodic_south_and_north_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.171 | 0.2 |
| 23 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 4 | 0.137 | 0.2 |
| 24 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.106 | 0.1 |
| 25 | `gpu__fill_periodic_south_and_north_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.085 | 0.1 |
| 26 | `gpu__fill_bottom_and_top_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.044 | 0.1 |
| 27 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 4 | 0.036 | 0.1 |
| 28 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.028 | 0.0 |
| 29 | `gpu__fill_bottom_and_top_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.025 | 0.0 |
| 30 | `gpu__compute_z_bcs_` | time_step! | 3 | 0.019 | 0.0 |
| 31 | `partial_mapreduce_grid` | solve_for_anelastic_pressure! › solve! | 1 | 0.005 | 0.0 |
| 32 | `gpu_broadcast_kernel_linear` | solve_for_anelastic_pressure! › solve! | 1 | 0.005 | 0.0 |
| | **Total kernel time** | | | **71.459** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms |
|---|---|---|
| 1 | 78.146 | 78.254 |
| 2 | 68.119 | 68.241 |
| 3 | 68.113 | 68.199 |

## after_anelastic_1g

1 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % |
|---|---|---|---|---|---|
| 1 | `gpu__ssp_rk3_substep_` | ssp_rk3_substep! | 5 | 8.389 | 11.8 |
| 2 | `gpu_compute_z_momentum_tendency_` | compute_momentum_tendencies! | 1 | 6.365 | 8.9 |
| 3 | `gpu_compute_potential_temperature_tendency_` | compute_thermodynamic_tendency! | 1 | 6.281 | 8.8 |
| 4 | `gpu_compute_x_momentum_tendency_` | compute_momentum_tendencies! | 1 | 5.666 | 8.0 |
| 5 | `gpu_compute_y_momentum_tendency_` | compute_momentum_tendencies! | 1 | 5.551 | 7.8 |
| 6 | `gpu_compute_scalar_tendency_` | compute_tendencies! | 1 | 5.397 | 7.6 |
| 7 | `gpu_solve_batched_tridiagonal_system_kernel_` | solve_for_anelastic_pressure! › solve! | 1 | 4.821 | 6.8 |
| 8 | `gpu__pressure_correct_momentum_` | make_pressure_correction! | 1 | 3.591 | 5.0 |
| 9 | `gpu_broadcast_kernel_cartesian` | store_initial_state! | 1.66667 | 3.244 | 4.6 |
| 10 | `vector_fft` | solve_for_anelastic_pressure! › solve! | 2 | 3.163 | 4.4 |
| 11 | `regular_fft` | solve_for_anelastic_pressure! › solve! | 2 | 3.151 | 4.4 |
| 12 | `gpu__compute_auxiliary_thermodynamic_variables_` | compute_auxiliary_thermodynamic_variables! | 1 | 2.996 | 4.2 |
| 13 | `gpu__compute_velocities_` | compute_velocities! | 1 | 2.712 | 3.8 |
| 14 | `gpu__compute_anelastic_source_term_` | compute_anelastic_source_term! | 1 | 2.048 | 2.9 |
| 15 | `scal_kernel_ref` | solve_for_anelastic_pressure! › solve! | 1 | 1.557 | 2.2 |
| 16 | `gpu_copy_real_component_` | solve_for_anelastic_pressure! › solve! | 1 | 1.255 | 1.8 |
| 17 | `gpu__fill_periodic_west_and_east_halo_` | compute_velocities! › fill_halo_regions! | 6 | 1.197 | 1.7 |
| 18 | `gpu__fill_periodic_west_and_east_halo_` | update_state! › fill_halo_regions! | 4 | 1.060 | 1.5 |
| 19 | `gpu__fill_periodic_west_and_east_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.789 | 1.1 |
| 20 | `gpu_fill_kernel_` | compute_anelastic_source_term! | 1 | 0.692 | 1.0 |
| 21 | `gpu__fill_periodic_west_and_east_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.600 | 0.8 |
| 22 | `gpu__fill_periodic_south_and_north_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.171 | 0.2 |
| 23 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 4 | 0.137 | 0.2 |
| 24 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.106 | 0.1 |
| 25 | `gpu__fill_periodic_south_and_north_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.085 | 0.1 |
| 26 | `gpu__fill_bottom_and_top_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.044 | 0.1 |
| 27 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 4 | 0.036 | 0.1 |
| 28 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.028 | 0.0 |
| 29 | `gpu__fill_bottom_and_top_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.025 | 0.0 |
| 30 | `gpu__compute_z_bcs_` | time_step! | 3 | 0.019 | 0.0 |
| 31 | `partial_mapreduce_grid` | solve_for_anelastic_pressure! › solve! | 1 | 0.005 | 0.0 |
| 32 | `gpu_broadcast_kernel_linear` | solve_for_anelastic_pressure! › solve! | 1 | 0.005 | 0.0 |
| | **Total kernel time** | | | **71.181** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms |
|---|---|---|
| 1 | 77.869 | 77.962 |
| 2 | 68.120 | 68.224 |
| 3 | 67.555 | 67.649 |

## before_anelastic_2g

2 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % | Rank 1 ms/stage | Rank 1 % |
|---|---|---|---|---|---|---|---|
| 1 | `gpu_permutedims_kernel_` | solve_for_anelastic_pressure! › solve! | 4 | 24.864 | 19.0 | 24.826 | 19.3 |
| 2 | `ncclDevKernel_SendRecv` | solve_for_anelastic_pressure! › solve! | 2 | 14.797 | 11.3 | 14.502 | 11.3 |
| 3 | `gpu__ssp_rk3_substep_` | ssp_rk3_substep! | 5 | 8.390 | 6.4 | 8.396 | 6.5 |
| 4 | `gpu_compute_z_momentum_tendency_` | compute_momentum_tendencies! | 1 | 6.325 | 4.8 | 6.339 | 4.9 |
| 5 | `vector_fft` | solve_for_anelastic_pressure! › solve! | 4 | 6.301 | 4.8 | 6.309 | 4.9 |
| 6 | `gpu_compute_potential_temperature_tendency_` | compute_thermodynamic_tendency! | 1 | 6.222 | 4.7 | 6.222 | 4.8 |
| 7 | `gpu_compute_x_momentum_tendency_` | compute_momentum_tendencies! | 1 | 5.565 | 4.2 | 5.565 | 4.3 |
| 8 | `gpu_compute_y_momentum_tendency_` | compute_momentum_tendencies! | 1 | 5.489 | 4.2 | 5.488 | 4.3 |
| 9 | `gpu_compute_scalar_tendency_` | compute_tendencies! | 1 | 5.350 | 4.1 | 5.349 | 4.2 |
| 10 | `gpu_solve_batched_tridiagonal_system_kernel_` | solve_for_anelastic_pressure! › solve! | 1 | 4.792 | 3.7 | 4.804 | 3.7 |
| 11 | `gpu__pack_buffer_x_to_y_` | solve_for_anelastic_pressure! › solve! | 1 | 4.516 | 3.4 | 4.554 | 3.5 |
| 12 | `gpu__pressure_correct_momentum_` | make_pressure_correction! | 1 | 3.576 | 2.7 | 3.801 | 3.0 |
| 13 | `ncclDevKernel_SendRecv` | compute_pressure_correction! › fill_halo_regions! | 4 | 3.315 | 2.5 | 1.051 | 0.8 |
| 14 | `gpu_broadcast_kernel_cartesian` | store_initial_state! | 1.66667 | 3.246 | 2.5 | 3.246 | 2.5 |
| 15 | `scal_kernel_ref` | solve_for_anelastic_pressure! › solve! | 2 | 3.112 | 2.4 | 3.113 | 2.4 |
| 16 | `gpu__compute_auxiliary_thermodynamic_variables_` | compute_auxiliary_thermodynamic_variables! | 1 | 2.921 | 2.2 | 2.924 | 2.3 |
| 17 | `gpu__compute_velocities_` | compute_velocities! | 1 | 2.708 | 2.1 | 2.707 | 2.1 |
| 18 | `gpu__compute_anelastic_source_term_` | compute_anelastic_source_term! | 1 | 2.035 | 1.6 | 2.035 | 1.6 |
| 19 | `gpu_broadcast_kernel_cartesian` | solve_for_anelastic_pressure! › solve! | 2 | 1.811 | 1.4 | 1.827 | 1.4 |
| 20 | `gpu__unpack_buffer_y_from_x_` | solve_for_anelastic_pressure! › solve! | 1 | 1.675 | 1.3 | 1.684 | 1.3 |
| 21 | `gpu__unpack_buffer_x_from_y_` | solve_for_anelastic_pressure! › solve! | 1 | 1.660 | 1.3 | 1.653 | 1.3 |
| 22 | `ncclDevKernel_SendRecv` | update_state! › fill_halo_regions! | 5 | 1.618 | 1.2 | 1.388 | 1.1 |
| 23 | `gpu__pack_buffer_y_to_x_` | solve_for_anelastic_pressure! › solve! | 1 | 1.610 | 1.2 | 1.609 | 1.3 |
| 24 | `ncclDevKernel_SendRecv` | compute_velocities! › fill_halo_regions! | 6 | 1.470 | 1.1 | 1.454 | 1.1 |
| 25 | `partial_mapreduce_grid` | solve_for_anelastic_pressure! › solve! | 2 | 1.423 | 1.1 | 1.425 | 1.1 |
| 26 | `gpu__copy_real_component_` | solve_for_anelastic_pressure! › solve! | 1 | 1.243 | 0.9 | 1.243 | 1.0 |
| 27 | `gpu__broadcast_kernel_` | solve_for_anelastic_pressure! › solve! | 1 | 0.897 | 0.7 | 0.898 | 0.7 |
| 28 | `ncclDevKernel_SendRecv` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.756 | 0.6 | 0.752 | 0.6 |
| 29 | `gpu__copy_from_buffer_` | compute_velocities! › fill_halo_regions! | 12 | 0.681 | 0.5 | 0.682 | 0.5 |
| 30 | `gpu__copy_from_buffer_` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.456 | 0.3 | 0.456 | 0.4 |
| 31 | `gpu_broadcast_kernel_cartesian` | compute_velocities! › fill_halo_regions! | 12 | 0.407 | 0.3 | 0.408 | 0.3 |
| 32 | `gpu_broadcast_kernel_cartesian` | update_state! › fill_halo_regions! | 10 | 0.357 | 0.3 | 0.375 | 0.3 |
| 33 | `gpu__copy_from_buffer_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 6 | 0.341 | 0.3 | 0.341 | 0.3 |
| 34 | `gpu_broadcast_kernel_cartesian` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.265 | 0.2 | 0.265 | 0.2 |
| 35 | `gpu_broadcast_kernel_cartesian` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 6 | 0.197 | 0.2 | 0.197 | 0.2 |
| 36 | `gpu__fill_periodic_south_and_north_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.156 | 0.1 | 0.156 | 0.1 |
| 37 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 5 | 0.125 | 0.1 | 0.142 | 0.1 |
| 38 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.102 | 0.1 | 0.103 | 0.1 |
| 39 | `gpu__fill_periodic_south_and_north_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.076 | 0.1 | 0.077 | 0.1 |
| 40 | `gpu__fill_bottom_and_top_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.048 | 0.0 | 0.047 | 0.0 |
| 41 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 5 | 0.035 | 0.0 | 0.047 | 0.0 |
| 42 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.027 | 0.0 | 0.027 | 0.0 |
| 43 | `gpu__fill_bottom_and_top_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.023 | 0.0 | 0.023 | 0.0 |
| 44 | `gpu__compute_z_bcs_` | time_step! | 3 | 0.018 | 0.0 | 0.018 | 0.0 |
| | **Total kernel time** | | | **131.001** | 100 | **128.530** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms | Rank 1 kernel ms | Rank 1 GPU span ms |
|---|---|---|---|---|
| 1 | 142.966 | 145.914 | 136.121 | 139.453 |
| 2 | 125.256 | 128.176 | 125.090 | 128.173 |
| 3 | 124.782 | 127.491 | 124.380 | 127.485 |

## after_anelastic_2g

2 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % | Rank 1 ms/stage | Rank 1 % |
|---|---|---|---|---|---|---|---|
| 1 | `ncclDevKernel_SendRecv` | solve_for_anelastic_pressure! › solve! | 2 | 14.437 | 13.2 | 14.622 | 13.2 |
| 2 | `gpu__ssp_rk3_substep_` | ssp_rk3_substep! | 5 | 8.392 | 7.7 | 8.400 | 7.6 |
| 3 | `vector_fft` | solve_for_anelastic_pressure! › solve! | 4 | 6.312 | 5.8 | 6.321 | 5.7 |
| 4 | `gpu_compute_z_momentum_tendency_` | compute_momentum_tendencies! | 1 | 6.320 | 5.8 | 6.293 | 5.7 |
| 5 | `gpu_compute_potential_temperature_tendency_` | compute_thermodynamic_tendency! | 1 | 6.218 | 5.7 | 6.164 | 5.6 |
| 6 | `gpu__batched_transpose_` | solve_for_anelastic_pressure! › solve! | 4 | 6.174 | 5.6 | 6.175 | 5.6 |
| 7 | `gpu_compute_x_momentum_tendency_` | compute_momentum_tendencies! | 1 | 5.563 | 5.1 | 5.514 | 5.0 |
| 8 | `gpu_compute_y_momentum_tendency_` | compute_momentum_tendencies! | 1 | 5.485 | 5.0 | 5.437 | 4.9 |
| 9 | `gpu_compute_scalar_tendency_` | compute_tendencies! | 1 | 5.347 | 4.9 | 5.299 | 4.8 |
| 10 | `gpu_solve_batched_tridiagonal_system_kernel_` | solve_for_anelastic_pressure! › solve! | 1 | 4.793 | 4.4 | 4.800 | 4.3 |
| 11 | `gpu__pack_buffer_x_to_y_` | solve_for_anelastic_pressure! › solve! | 1 | 4.499 | 4.1 | 4.465 | 4.0 |
| 12 | `gpu__pressure_correct_momentum_` | make_pressure_correction! | 1 | 3.571 | 3.3 | 3.785 | 3.4 |
| 13 | `gpu_broadcast_kernel_cartesian` | store_initial_state! | 1.66667 | 3.183 | 2.9 | 3.159 | 2.9 |
| 14 | `scal_kernel_ref` | solve_for_anelastic_pressure! › solve! | 2 | 3.112 | 2.8 | 3.112 | 2.8 |
| 15 | `gpu__compute_auxiliary_thermodynamic_variables_` | compute_auxiliary_thermodynamic_variables! | 1 | 2.917 | 2.7 | 2.905 | 2.6 |
| 16 | `gpu__compute_velocities_` | compute_velocities! | 1 | 2.706 | 2.5 | 2.700 | 2.4 |
| 17 | `ncclDevKernel_SendRecv` | compute_pressure_correction! › fill_halo_regions! | 4 | 1.085 | 1.0 | 2.159 | 2.0 |
| 18 | `gpu__compute_anelastic_source_term_` | compute_anelastic_source_term! | 1 | 2.034 | 1.9 | 2.034 | 1.8 |
| 19 | `gpu_broadcast_kernel_cartesian` | solve_for_anelastic_pressure! › solve! | 2 | 1.805 | 1.6 | 1.794 | 1.6 |
| 20 | `gpu__unpack_buffer_y_from_x_` | solve_for_anelastic_pressure! › solve! | 1 | 1.678 | 1.5 | 1.673 | 1.5 |
| 21 | `gpu__unpack_buffer_x_from_y_` | solve_for_anelastic_pressure! › solve! | 1 | 1.651 | 1.5 | 1.653 | 1.5 |
| 22 | `gpu__pack_buffer_y_to_x_` | solve_for_anelastic_pressure! › solve! | 1 | 1.614 | 1.5 | 1.614 | 1.5 |
| 23 | `ncclDevKernel_SendRecv` | update_state! › fill_halo_regions! | 5 | 1.588 | 1.4 | 1.384 | 1.3 |
| 24 | `ncclDevKernel_SendRecv` | compute_velocities! › fill_halo_regions! | 6 | 1.444 | 1.3 | 1.451 | 1.3 |
| 25 | `partial_mapreduce_grid` | solve_for_anelastic_pressure! › solve! | 2 | 1.419 | 1.3 | 1.412 | 1.3 |
| 26 | `gpu__copy_real_component_` | solve_for_anelastic_pressure! › solve! | 1 | 1.252 | 1.1 | 1.251 | 1.1 |
| 27 | `gpu__broadcast_kernel_` | solve_for_anelastic_pressure! › solve! | 1 | 0.895 | 0.8 | 0.892 | 0.8 |
| 28 | `ncclDevKernel_SendRecv` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.757 | 0.7 | 0.770 | 0.7 |
| 29 | `gpu__copy_from_buffer_` | compute_velocities! › fill_halo_regions! | 12 | 0.682 | 0.6 | 0.680 | 0.6 |
| 30 | `gpu__copy_from_buffer_` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.453 | 0.4 | 0.453 | 0.4 |
| 31 | `gpu_broadcast_kernel_cartesian` | compute_velocities! › fill_halo_regions! | 12 | 0.405 | 0.4 | 0.407 | 0.4 |
| 32 | `gpu_broadcast_kernel_cartesian` | update_state! › fill_halo_regions! | 10 | 0.358 | 0.3 | 0.374 | 0.3 |
| 33 | `gpu__copy_from_buffer_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 6 | 0.342 | 0.3 | 0.340 | 0.3 |
| 34 | `gpu_broadcast_kernel_cartesian` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.264 | 0.2 | 0.263 | 0.2 |
| 35 | `gpu_broadcast_kernel_cartesian` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 6 | 0.197 | 0.2 | 0.196 | 0.2 |
| 36 | `gpu__fill_periodic_south_and_north_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.155 | 0.1 | 0.155 | 0.1 |
| 37 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 5 | 0.127 | 0.1 | 0.141 | 0.1 |
| 38 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.102 | 0.1 | 0.103 | 0.1 |
| 39 | `gpu__fill_periodic_south_and_north_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.076 | 0.1 | 0.076 | 0.1 |
| 40 | `gpu__fill_bottom_and_top_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.049 | 0.0 | 0.047 | 0.0 |
| 41 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 5 | 0.036 | 0.0 | 0.044 | 0.0 |
| 42 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.027 | 0.0 | 0.027 | 0.0 |
| 43 | `gpu__fill_bottom_and_top_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.023 | 0.0 | 0.023 | 0.0 |
| 44 | `gpu__compute_z_bcs_` | time_step! | 3 | 0.018 | 0.0 | 0.018 | 0.0 |
| | **Total kernel time** | | | **109.563** | 100 | **110.588** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms | Rank 1 kernel ms | Rank 1 GPU span ms |
|---|---|---|---|---|
| 1 | 115.807 | 133.143 | 118.509 | 135.597 |
| 2 | 106.551 | 110.958 | 106.613 | 110.944 |
| 3 | 106.332 | 109.470 | 106.641 | 109.466 |

## before_nonhydrostatic_1g

1 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % |
|---|---|---|---|---|---|
| 1 | `gpu_broadcast_kernel_cartesian` | solve_for_pressure! › solve! | 3 | 9.481 | 13.7 |
| 2 | `regular_fft` | solve_for_pressure! › solve! | 4 | 6.735 | 9.7 |
| 3 | `gpu__rk3_substep_field_` | pressure_correction_rk3_substep! | 4 | 6.108 | 8.8 |
| 4 | `gpu_compute_Gu_` | compute_interior_tendency_contributions! | 1 | 5.537 | 8.0 |
| 5 | `gpu_compute_Gv_` | compute_interior_tendency_contributions! | 1 | 5.445 | 7.9 |
| 6 | `gpu_compute_Gw_` | compute_interior_tendency_contributions! | 1 | 5.421 | 7.8 |
| 7 | `gpu_compute_Gc_` | compute_interior_tendency_contributions! | 1 | 5.159 | 7.5 |
| 8 | `gpu__cache_field_tendencies_` | time_step! | 4 | 3.599 | 5.2 |
| 9 | `gpu__make_pressure_correction_` | make_pressure_correction! | 1 | 3.539 | 5.1 |
| 10 | `vector_fft` | solve_for_pressure! › solve! | 2 | 3.157 | 4.6 |
| 11 | `scal_kernel_ref` | solve_for_pressure! › solve! | 2 | 3.109 | 4.5 |
| 12 | `gpu__compute_source_term_` | compute_source_term! | 1 | 2.030 | 2.9 |
| 13 | `gpu__spectral_poisson_solve_` | solve_for_pressure! › solve! | 1 | 1.722 | 2.5 |
| 14 | `gpu__update_hydrostatic_pressure_` | compute_auxiliaries! | 1 | 1.604 | 2.3 |
| 15 | `gpu_unpermute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.603 | 2.3 |
| 16 | `gpu_permute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.596 | 2.3 |
| 17 | `gpu_copy_real_component_` | solve_for_pressure! › solve! | 1 | 1.241 | 1.8 |
| 18 | `gpu__divide_by_` | make_pressure_correction! | 1 | 0.914 | 1.3 |
| 19 | `gpu__fill_periodic_west_and_east_halo_` | update_state! › fill_halo_regions! | 5 | 0.488 | 0.7 |
| 20 | `gpu__fill_periodic_west_and_east_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.389 | 0.6 |
| 21 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 5 | 0.090 | 0.1 |
| 22 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.069 | 0.1 |
| 23 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 4 | 0.031 | 0.0 |
| 24 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.027 | 0.0 |
| | **Total kernel time** | | | **69.093** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms |
|---|---|---|
| 1 | 68.221 | 71.400 |
| 2 | 69.856 | 73.043 |
| 3 | 69.203 | 72.393 |

## after_nonhydrostatic_1g

1 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % |
|---|---|---|---|---|---|
| 1 | `gpu_broadcast_kernel_cartesian` | solve_for_pressure! › solve! | 3 | 9.483 | 13.7 |
| 2 | `regular_fft` | solve_for_pressure! › solve! | 4 | 6.736 | 9.7 |
| 3 | `gpu__rk3_substep_field_` | pressure_correction_rk3_substep! | 4 | 6.111 | 8.8 |
| 4 | `gpu_compute_Gu_` | compute_interior_tendency_contributions! | 1 | 5.589 | 8.1 |
| 5 | `gpu_compute_Gv_` | compute_interior_tendency_contributions! | 1 | 5.498 | 7.9 |
| 6 | `gpu_compute_Gw_` | compute_interior_tendency_contributions! | 1 | 5.437 | 7.9 |
| 7 | `gpu_compute_Gc_` | compute_interior_tendency_contributions! | 1 | 5.161 | 7.5 |
| 8 | `gpu__cache_field_tendencies_` | time_step! | 4 | 3.613 | 5.2 |
| 9 | `gpu__make_pressure_correction_` | make_pressure_correction! | 1 | 3.535 | 5.1 |
| 10 | `vector_fft` | solve_for_pressure! › solve! | 2 | 3.157 | 4.6 |
| 11 | `scal_kernel_ref` | solve_for_pressure! › solve! | 2 | 3.108 | 4.5 |
| 12 | `gpu__compute_source_term_` | compute_source_term! | 1 | 2.031 | 2.9 |
| 13 | `gpu__spectral_poisson_solve_` | solve_for_pressure! › solve! | 1 | 1.723 | 2.5 |
| 14 | `gpu__update_hydrostatic_pressure_` | compute_auxiliaries! | 1 | 1.620 | 2.3 |
| 15 | `gpu_unpermute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.603 | 2.3 |
| 16 | `gpu_permute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.596 | 2.3 |
| 17 | `gpu_copy_real_component_` | solve_for_pressure! › solve! | 1 | 1.242 | 1.8 |
| 18 | `gpu__divide_by_` | make_pressure_correction! | 1 | 0.914 | 1.3 |
| 19 | `gpu__fill_periodic_west_and_east_halo_` | update_state! › fill_halo_regions! | 5 | 0.489 | 0.7 |
| 20 | `gpu__fill_periodic_west_and_east_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.390 | 0.6 |
| 21 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 5 | 0.090 | 0.1 |
| 22 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.069 | 0.1 |
| 23 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 4 | 0.031 | 0.0 |
| 24 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.027 | 0.0 |
| | **Total kernel time** | | | **69.252** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms |
|---|---|---|
| 1 | 68.265 | 71.456 |
| 2 | 69.865 | 73.045 |
| 3 | 69.626 | 72.825 |

## before_nonhydrostatic_2g

2 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % | Rank 1 ms/stage | Rank 1 % |
|---|---|---|---|---|---|---|---|
| 1 | `gpu_permutedims_kernel_` | solve_for_pressure! › solve! | 4 | 24.512 | 19.7 | 24.444 | 19.0 |
| 2 | `ncclDevKernel_SendRecv` | solve_for_pressure! › solve! | 2 | 14.640 | 11.8 | 14.392 | 11.2 |
| 3 | `gpu_broadcast_kernel_cartesian` | solve_for_pressure! › solve! | 3 | 9.303 | 7.5 | 9.335 | 7.3 |
| 4 | `ncclDevKernel_SendRecv` | update_state! › fill_halo_regions! | 4 | 1.343 | 1.1 | 6.533 | 5.1 |
| 5 | `vector_fft` | solve_for_pressure! › solve! | 4 | 6.312 | 5.1 | 6.319 | 4.9 |
| 6 | `gpu__rk3_substep_field_` | pressure_correction_rk3_substep! | 4 | 6.120 | 4.9 | 6.126 | 4.8 |
| 7 | `gpu_compute_Gu_` | compute_interior_tendency_contributions! | 3 | 5.749 | 4.6 | 5.933 | 4.6 |
| 8 | `gpu_compute_Gw_` | compute_interior_tendency_contributions! | 3 | 5.707 | 4.6 | 5.706 | 4.4 |
| 9 | `gpu_compute_Gv_` | compute_interior_tendency_contributions! | 3 | 5.693 | 4.6 | 5.701 | 4.4 |
| 10 | `gpu_compute_Gc_` | compute_interior_tendency_contributions! | 3 | 5.411 | 4.4 | 5.409 | 4.2 |
| 11 | `scal_kernel_ref` | solve_for_pressure! › solve! | 3 | 4.666 | 3.8 | 4.666 | 3.6 |
| 12 | `gpu__pack_buffer_x_to_y_` | solve_for_pressure! › solve! | 1 | 4.478 | 3.6 | 4.476 | 3.5 |
| 13 | `gpu__make_pressure_correction_` | make_pressure_correction! | 1 | 3.518 | 2.8 | 3.761 | 2.9 |
| 14 | `gpu__cache_field_tendencies_` | time_step! | 4 | 3.548 | 2.9 | 3.550 | 2.8 |
| 15 | `regular_fft` | solve_for_pressure! › solve! | 2 | 3.488 | 2.8 | 3.485 | 2.7 |
| 16 | `gpu__update_hydrostatic_pressure_` | compute_auxiliaries! | 3 | 2.418 | 1.9 | 2.372 | 1.8 |
| 17 | `gpu__compute_source_term_` | compute_source_term! | 1 | 2.027 | 1.6 | 2.027 | 1.6 |
| 18 | `ncclDevKernel_SendRecv` | compute_pressure_correction! › fill_halo_regions! | 4 | 1.837 | 1.5 | 1.007 | 0.8 |
| 19 | `gpu__spectral_poisson_solve_` | solve_for_pressure! › solve! | 1 | 1.690 | 1.4 | 1.692 | 1.3 |
| 20 | `gpu__unpack_buffer_y_from_x_` | solve_for_pressure! › solve! | 1 | 1.671 | 1.3 | 1.677 | 1.3 |
| 21 | `gpu__unpack_buffer_x_from_y_` | solve_for_pressure! › solve! | 1 | 1.656 | 1.3 | 1.648 | 1.3 |
| 22 | `gpu__pack_buffer_y_to_x_` | solve_for_pressure! › solve! | 1 | 1.616 | 1.3 | 1.616 | 1.3 |
| 23 | `gpu_unpermute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.604 | 1.3 | 1.604 | 1.2 |
| 24 | `gpu_permute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.595 | 1.3 | 1.595 | 1.2 |
| 25 | `gpu__copy_real_component_` | solve_for_pressure! › solve! | 1 | 1.242 | 1.0 | 1.242 | 1.0 |
| 26 | `gpu__divide_by_` | make_pressure_correction! | 1 | 0.896 | 0.7 | 0.896 | 0.7 |
| 27 | `gpu__copy_from_buffer_` | compute_tendencies! | 8 | 0.398 | 0.3 | 0.397 | 0.3 |
| 28 | `gpu__copy_from_buffer_` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.395 | 0.3 | 0.395 | 0.3 |
| 29 | `gpu_broadcast_kernel_cartesian` | update_state! › fill_halo_regions! | 8 | 0.251 | 0.2 | 0.270 | 0.2 |
| 30 | `gpu_broadcast_kernel_cartesian` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.249 | 0.2 | 0.248 | 0.2 |
| 31 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 5 | 0.086 | 0.1 | 0.094 | 0.1 |
| 32 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.067 | 0.1 | 0.067 | 0.1 |
| 33 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 4 | 0.031 | 0.0 | 0.031 | 0.0 |
| 34 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.029 | 0.0 | 0.029 | 0.0 |
| | **Total kernel time** | | | **124.243** | 100 | **128.745** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms | Rank 1 kernel ms | Rank 1 GPU span ms |
|---|---|---|---|---|
| 1 | 124.605 | 128.215 | 127.267 | 126.033 |
| 2 | 124.048 | 127.681 | 129.542 | 127.747 |
| 3 | 124.076 | 127.714 | 129.427 | 127.672 |

## after_nonhydrostatic_2g

2 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % | Rank 1 ms/stage | Rank 1 % |
|---|---|---|---|---|---|---|---|
| 1 | `ncclDevKernel_SendRecv` | compute_pressure_correction! › fill_halo_regions! | 4 | 64.347 | 38.2 | 0.835 | 0.7 |
| 2 | `ncclDevKernel_SendRecv` | solve_for_pressure! › solve! | 2 | 14.656 | 8.7 | 14.513 | 13.0 |
| 3 | `gpu_broadcast_kernel_cartesian` | solve_for_pressure! › solve! | 3 | 9.304 | 5.5 | 9.454 | 8.5 |
| 4 | `ncclDevKernel_SendRecv` | update_state! › fill_halo_regions! | 4 | 1.476 | 0.9 | 7.194 | 6.4 |
| 5 | `vector_fft` | solve_for_pressure! › solve! | 4 | 6.319 | 3.7 | 6.325 | 5.7 |
| 6 | `gpu__batched_transpose_` | solve_for_pressure! › solve! | 4 | 6.198 | 3.7 | 6.196 | 5.5 |
| 7 | `gpu__rk3_substep_field_` | pressure_correction_rk3_substep! | 4 | 6.122 | 3.6 | 6.129 | 5.5 |
| 8 | `gpu_compute_Gu_` | compute_interior_tendency_contributions! | 3 | 5.749 | 3.4 | 5.967 | 5.3 |
| 9 | `gpu_compute_Gv_` | compute_interior_tendency_contributions! | 3 | 5.693 | 3.4 | 5.791 | 5.2 |
| 10 | `gpu_compute_Gw_` | compute_interior_tendency_contributions! | 3 | 5.709 | 3.4 | 5.757 | 5.2 |
| 11 | `gpu_compute_Gc_` | compute_interior_tendency_contributions! | 3 | 5.409 | 3.2 | 5.459 | 4.9 |
| 12 | `scal_kernel_ref` | solve_for_pressure! › solve! | 3 | 4.666 | 2.8 | 4.668 | 4.2 |
| 13 | `gpu__pack_buffer_x_to_y_` | solve_for_pressure! › solve! | 1 | 4.479 | 2.7 | 4.565 | 4.1 |
| 14 | `gpu__make_pressure_correction_` | make_pressure_correction! | 1 | 3.519 | 2.1 | 3.797 | 3.4 |
| 15 | `gpu__cache_field_tendencies_` | time_step! | 4 | 3.548 | 2.1 | 3.577 | 3.2 |
| 16 | `regular_fft` | solve_for_pressure! › solve! | 2 | 3.487 | 2.1 | 3.546 | 3.2 |
| 17 | `gpu__update_hydrostatic_pressure_` | compute_auxiliaries! | 3 | 2.415 | 1.4 | 2.382 | 2.1 |
| 18 | `gpu__compute_source_term_` | compute_source_term! | 1 | 2.027 | 1.2 | 2.028 | 1.8 |
| 19 | `gpu__spectral_poisson_solve_` | solve_for_pressure! › solve! | 1 | 1.691 | 1.0 | 1.712 | 1.5 |
| 20 | `gpu__unpack_buffer_y_from_x_` | solve_for_pressure! › solve! | 1 | 1.674 | 1.0 | 1.680 | 1.5 |
| 21 | `gpu__unpack_buffer_x_from_y_` | solve_for_pressure! › solve! | 1 | 1.649 | 1.0 | 1.653 | 1.5 |
| 22 | `gpu__pack_buffer_y_to_x_` | solve_for_pressure! › solve! | 1 | 1.622 | 1.0 | 1.623 | 1.5 |
| 23 | `gpu_unpermute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.604 | 1.0 | 1.605 | 1.4 |
| 24 | `gpu_permute_z_indices_` | solve_for_pressure! › solve! | 1 | 1.595 | 0.9 | 1.595 | 1.4 |
| 25 | `gpu__copy_real_component_` | solve_for_pressure! › solve! | 1 | 1.242 | 0.7 | 1.241 | 1.1 |
| 26 | `gpu__divide_by_` | make_pressure_correction! | 1 | 0.897 | 0.5 | 0.907 | 0.8 |
| 27 | `gpu__copy_from_buffer_` | compute_tendencies! | 8 | 0.398 | 0.2 | 0.398 | 0.4 |
| 28 | `gpu__copy_from_buffer_` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.394 | 0.2 | 0.397 | 0.4 |
| 29 | `gpu_broadcast_kernel_cartesian` | update_state! › fill_halo_regions! | 8 | 0.255 | 0.2 | 0.277 | 0.2 |
| 30 | `gpu_broadcast_kernel_cartesian` | compute_pressure_correction! › fill_halo_regions! | 8 | 0.249 | 0.1 | 0.249 | 0.2 |
| 31 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 5 | 0.086 | 0.1 | 0.093 | 0.1 |
| 32 | `gpu__fill_periodic_south_and_north_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.066 | 0.0 | 0.068 | 0.1 |
| 33 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 4 | 0.033 | 0.0 | 0.031 | 0.0 |
| 34 | `gpu__fill_bottom_and_top_halo_` | compute_pressure_correction! › fill_halo_regions! | 4 | 0.029 | 0.0 | 0.030 | 0.0 |
| | **Total kernel time** | | | **168.609** | 100 | **111.741** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms | Rank 1 kernel ms | Rank 1 GPU span ms |
|---|---|---|---|---|
| 1 | 292.757 | 296.302 | 110.961 | 109.014 |
| 2 | 107.162 | 110.658 | 111.530 | 109.937 |
| 3 | 105.907 | 109.407 | 112.732 | 109.490 |
