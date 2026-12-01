# GPU kernel time per RK3 stage

Mean over all captured stages (3 per step) of the summed GPU duration of every launch
of each kernel, in milliseconds. A row is a kernel short name and its call site: the
innermost Breeze/Oceananigans host-method NVTX range, then the innermost `call/` range
inside it. Every launch is counted once, so a column sums to the stage's kernel time.
Kernels on one GPU can overlap, so that sum can exceed the stage's GPU span (first
kernel start to last kernel end). NCCL kernels include time spent waiting for the
peer rank. Sorted by the slowest rank's time, greatest first.

## explicit_2g

2 rank(s), 10 captured steps, 30 stages.

| # | Kernel | Call site | Launches/stage | Rank 0 ms/stage | Rank 0 % | Rank 1 ms/stage | Rank 1 % |
|---|---|---|---|---|---|---|---|
| 1 | `gpu_compute_potential_temperature_tendency_` | compute_thermodynamic_tendency! | 1 | 13.020 | 13.7 | 13.026 | 13.7 |
| 2 | `gpu_compute_z_momentum_tendency_` | compute_momentum_tendencies! | 1 | 11.371 | 12.0 | 11.377 | 12.0 |
| 3 | `gpu_compute_y_momentum_tendency_` | compute_momentum_tendencies! | 1 | 11.157 | 11.8 | 11.162 | 11.8 |
| 4 | `gpu_compute_x_momentum_tendency_` | compute_momentum_tendencies! | 1 | 11.029 | 11.6 | 11.027 | 11.6 |
| 5 | `gpu_compute_scalar_tendency_` | compute_tendencies! | 1 | 11.022 | 11.6 | 11.024 | 11.6 |
| 6 | `gpu__ssp_rk3_substep_` | ssp_rk3_substep! | 6 | 10.079 | 10.6 | 10.079 | 10.6 |
| 7 | `gpu__compute_auxiliary_thermodynamic_variables_` | compute_auxiliary_thermodynamic_variables! | 1 | 4.319 | 4.6 | 4.315 | 4.5 |
| 8 | `gpu__compute_temperature_and_pressure_` | compute_auxiliary_dynamics_variables! | 1 | 3.822 | 4.0 | 3.820 | 4.0 |
| 9 | `gpu_broadcast_kernel_cartesian` | store_initial_state! | 2 | 3.789 | 4.0 | 3.787 | 4.0 |
| 10 | `gpu__compute_velocities_` | compute_velocities! | 1 | 3.035 | 3.2 | 3.036 | 3.2 |
| 11 | `ncclDevKernel_SendRecv` | compute_velocities! › fill_halo_regions! | 7 | 1.684 | 1.8 | 1.678 | 1.8 |
| 12 | `gpu__compute_density_tendency_` | compute_dynamics_tendency! | 1 | 1.676 | 1.8 | 1.675 | 1.8 |
| 13 | `ncclDevKernel_SendRecv` | update_state! › fill_halo_regions! | 6 | 1.674 | 1.8 | 1.671 | 1.8 |
| 14 | `gpu__compute_total_density_` | compute_total_density! | 1 | 1.277 | 1.3 | 1.276 | 1.3 |
| 15 | `ncclDevKernel_SendRecv` | compute_auxiliary_dynamics_variables! › fill_halo_regions! | 4 | 0.988 | 1.0 | 0.985 | 1.0 |
| 16 | `gpu__copy_from_buffer_` | compute_velocities! › fill_halo_regions! | 14 | 0.794 | 0.8 | 0.791 | 0.8 |
| 17 | `ncclDevKernel_SendRecv` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.723 | 0.8 | 0.721 | 0.8 |
| 18 | `gpu_broadcast_kernel_cartesian` | compute_velocities! › fill_halo_regions! | 14 | 0.469 | 0.5 | 0.468 | 0.5 |
| 19 | `gpu__copy_from_buffer_` | compute_auxiliary_dynamics_variables! › fill_halo_regions! | 8 | 0.454 | 0.5 | 0.452 | 0.5 |
| 20 | `gpu_broadcast_kernel_cartesian` | update_state! › fill_halo_regions! | 12 | 0.448 | 0.5 | 0.449 | 0.5 |
| 21 | `ncclDevKernel_SendRecv` | compute_total_density! › fill_halo_regions! | 1 | 0.284 | 0.3 | 0.374 | 0.4 |
| 22 | `gpu__copy_from_buffer_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 6 | 0.340 | 0.4 | 0.339 | 0.4 |
| 23 | `gpu_broadcast_kernel_cartesian` | compute_auxiliary_dynamics_variables! › fill_halo_regions! | 8 | 0.261 | 0.3 | 0.262 | 0.3 |
| 24 | `gpu_broadcast_kernel_cartesian` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 6 | 0.196 | 0.2 | 0.196 | 0.2 |
| 25 | `gpu__fill_periodic_south_and_north_halo_` | compute_velocities! › fill_halo_regions! | 7 | 0.178 | 0.2 | 0.181 | 0.2 |
| 26 | `gpu__fill_periodic_south_and_north_halo_` | update_state! › fill_halo_regions! | 6 | 0.158 | 0.2 | 0.164 | 0.2 |
| 27 | `gpu__copy_from_buffer_` | compute_total_density! › fill_halo_regions! | 2 | 0.112 | 0.1 | 0.112 | 0.1 |
| 28 | `gpu__fill_periodic_south_and_north_halo_` | compute_auxiliary_dynamics_variables! › fill_halo_regions! | 4 | 0.099 | 0.1 | 0.098 | 0.1 |
| 29 | `gpu__fill_periodic_south_and_north_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.075 | 0.1 | 0.075 | 0.1 |
| 30 | `gpu_broadcast_kernel_cartesian` | compute_total_density! › fill_halo_regions! | 2 | 0.065 | 0.1 | 0.065 | 0.1 |
| 31 | `gpu__fill_bottom_and_top_halo_` | update_state! › fill_halo_regions! | 6 | 0.056 | 0.1 | 0.055 | 0.1 |
| 32 | `gpu__fill_bottom_and_top_halo_` | compute_velocities! › fill_halo_regions! | 6 | 0.048 | 0.1 | 0.049 | 0.1 |
| 33 | `gpu__fill_bottom_and_top_halo_` | compute_auxiliary_dynamics_variables! › fill_halo_regions! | 4 | 0.031 | 0.0 | 0.031 | 0.0 |
| 34 | `gpu__fill_periodic_south_and_north_halo_` | compute_total_density! › fill_halo_regions! | 1 | 0.023 | 0.0 | 0.023 | 0.0 |
| 35 | `gpu__fill_bottom_and_top_halo_` | compute_auxiliary_thermodynamic_variables! › fill_halo_regions! | 3 | 0.023 | 0.0 | 0.023 | 0.0 |
| 36 | `gpu__compute_z_bcs_` | time_step! | 3 | 0.018 | 0.0 | 0.019 | 0.0 |
| 37 | `gpu__fill_bottom_and_top_halo_` | compute_total_density! › fill_halo_regions! | 1 | 0.006 | 0.0 | 0.006 | 0.0 |
| | **Total kernel time** | | | **94.804** | 100 | **94.896** | 100 |

Mean per stage index:

| Stage | Rank 0 kernel ms | Rank 0 GPU span ms | Rank 1 kernel ms | Rank 1 GPU span ms |
|---|---|---|---|---|
| 1 | 102.383 | 101.886 | 102.677 | 102.196 |
| 2 | 90.980 | 90.469 | 90.997 | 90.497 |
| 3 | 91.047 | 90.531 | 91.014 | 90.507 |
