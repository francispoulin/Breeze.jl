# Pressure-solve kernels before and after the tiled transpose

GPU milliseconds per RK3 stage (one pressure solve per stage), mean over the 30 captured
stages. Kernel rows are the slowest rank. The last rows add up every kernel of the whole
stage on each rank, split into NCCL and other kernels. An NCCL kernel runs until the other
rank joins, so its time includes waiting for that rank; see "Capture windows" at the end.
Before: Oceananigans 0.117.2. After: Oceananigans 911dc7c (tiled-transpose branch).
Same Breeze checkout (edda626), arguments and GPUs.
Written by compare_solve_kernels.py from kernels_per_stage.csv.

## anelastic_1g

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

## anelastic_2g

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

## nonhydrostatic_1g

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

## nonhydrostatic_2g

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

## Capture windows

Times in ms from the moment rank 0 started recording (`TARGET_INFO_SESSION_START_TIME`
plus kernel timestamps; the ranks run on one node, so their clocks agree, as the equal
last-kernel times show). "ms per step" is first-to-last-kernel span over the 10
captured steps.

| Capture | Rank | Recording starts | First kernel | Last kernel ends | ms per step | Longest NCCL kernel ms | It starts at |
|---|---|---|---|---|---|---|---|
| `before_anelastic_1g` | 0 | 0.0 | 53.1 | 2200.1 | 214.7 | no NCCL (1 GPU) |  |
| `after_anelastic_1g` | 0 | 0.0 | 33.8 | 2172.2 | 213.8 | no NCCL (1 GPU) |  |
| `before_anelastic_2g` | 0 | 0.0 | 31.8 | 4047.7 | 401.6 | 65.01 | 52.4 |
| `before_anelastic_2g` | 1 | 58.8 | 96.5 | 4047.7 | 395.1 | 7.67 | 1469.1 |
| `after_anelastic_2g` | 0 | 0.0 | 32.3 | 3568.0 | 353.6 | 7.72 | 2373.6 |
| `after_anelastic_2g` | 1 | -23.6 | 7.9 | 3568.0 | 356.0 | 24.61 | 25.9 |
| `before_nonhydrostatic_1g` | 0 | 0.0 | 31.6 | 2200.0 | 216.8 | no NCCL (1 GPU) |  |
| `after_nonhydrostatic_1g` | 0 | 0.0 | 27.7 | 2201.0 | 217.3 | no NCCL (1 GPU) |  |
| `before_nonhydrostatic_2g` | 0 | 0.0 | 38.1 | 3874.3 | 383.6 | 22.13 | 43.2 |
| `before_nonhydrostatic_2g` | 1 | 27.6 | 60.1 | 3874.7 | 381.5 | 7.61 | 601.2 |
| `after_nonhydrostatic_2g` | 0 | 0.0 | 35.7 | 5199.5 | 516.4 | 1879.88 | 40.9 |
| `after_nonhydrostatic_2g` | 1 | 1887.0 | 1915.4 | 5199.9 | 328.4 | 7.73 | 2522.1 |
