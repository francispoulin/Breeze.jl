# Time, on its own, the `permutedims!` that Oceananigans' distributed FFT Poisson solver
# runs around every y-FFT on the GPU (`gpu_permutedims_kernel_` in the Nsight profiles).
#
# `DistributedFFTBasedPoissonSolver` (Oceananigans 0.117.2) stores the y-pencil in
# `storage.yfield`, a halo-free `Field` of `Complex{FT}` built with
# `indices = (1:Nx, 1:Ny, 1:Nz)` (`TransposableField`), and allocates
# `buffer.y = on_architecture(child_arch, zeros(Complex{FT}, size(storage.yfield)...))`.
# Because cuFFT is faster along contiguous dimension 1, `apply_transform!` in
# `Oceananigans/src/Solvers/discrete_transforms.jl` calls
#
#     permutedims!(buffer.y, parent(storage.yfield), (2, 1, 3))
#     plan * buffer.y
#     permutedims!(parent(storage.yfield), buffer.y, (2, 1, 3))
#
# for each forward and backward y-FFT: 4 calls per pressure solve.
#
# This script builds the same two arrays on a single GPU and times that call alone, per
# element type: one correctness check, `warmup` untimed calls, then `calls` calls, each
# timed with CUDA events. Calls alternate between `A → B` and `B → A`, as in the solver.
#
# Usage:
#   julia --project=<environment> permutedims_benchmark.jl <output directory> [N] [calls] [warmup]
#
# Writes `permutedims_times.csv` (one row per timed call), `permutedims_summary.csv`
# (one row per element type) and `metadata.toml` to the output directory.

using Oceananigans
using Oceananigans.Architectures: on_architecture
using CUDA
using Dates: now
using Printf: @printf, @sprintf
using Random: Xoshiro, rand!
using Statistics: mean, median, std
using UUIDs: UUID

output_directory = ARGS[1]
N      = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 512
calls  = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 100
warmup = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 5

const permutation = (2, 1, 3)

mkpath(output_directory)

"""
Build the solver's two y-pencil arrays for an `N³` local grid with float type `FT`:
`A` is `parent(storage.yfield)` and `B` is `buffer.y`.
"""
function solver_arrays(FT, N)
    grid = RectilinearGrid(GPU(), FT; size = (N, N, N), extent = (1, 1, 1),
                           topology = (Periodic, Periodic, Bounded))
    yfield = Field((Center(), Center(), Center()), grid, Complex{FT};
                   indices = (1:N, 1:N, 1:N))
    A = parent(yfield)
    B = on_architecture(GPU(), zeros(Complex{FT}, size(yfield)...))
    return A, B
end

function benchmark_permutedims(FT, N, calls, warmup)
    A, B = solver_arrays(FT, N)
    @info "Arrays" FT typeof(A) size(A) typeof(B) size(B)

    # Fill A with random values and check one round trip against Base's CPU permutedims.
    A_host = rand!(Xoshiro(1), Array{Complex{FT}}(undef, size(A)))
    copyto!(A, A_host)
    permutedims!(B, A, permutation)
    Array(B) == permutedims(A_host, permutation) || error("permutedims!(B, A) is wrong for $FT")
    permutedims!(A, B, permutation)
    Array(A) == A_host || error("permutedims!(A, B) is wrong for $FT")
    A_host = nothing
    GC.gc()

    for call in 1:warmup
        destination, source = isodd(call) ? (B, A) : (A, B)
        permutedims!(destination, source, permutation)
    end
    CUDA.synchronize()

    milliseconds = zeros(calls)
    directions = Vector{String}(undef, calls)
    for call in 1:calls
        destination, source = isodd(call + warmup) ? (B, A) : (A, B)
        directions[call] = destination === B ? "A_to_B" : "B_to_A"
        milliseconds[call] = 1000 * CUDA.@elapsed permutedims!(destination, source, permutation)
    end

    bytes_per_array = sizeof(A)
    A = B = nothing
    GC.gc(true)
    CUDA.reclaim()

    return (; element_type = "Complex{$FT}", bytes_per_array, milliseconds, directions)
end

device = CUDA.device()
gpu_name = CUDA.name(device)
@info "Device" gpu_name CUDA_VISIBLE_DEVICES = get(ENV, "CUDA_VISIBLE_DEVICES", "unset")

results = [benchmark_permutedims(FT, N, calls, warmup) for FT in (Float32, Float64)]

open(joinpath(output_directory, "permutedims_times.csv"), "w") do io
    println(io, "element_type,call,direction,milliseconds")
    for result in results, call in eachindex(result.milliseconds)
        @printf(io, "%s,%d,%s,%.6f\n", result.element_type, call,
                result.directions[call], result.milliseconds[call])
    end
end

summary_header = "element_type,size,bytes_per_array,calls,warmup,mean_ms,median_ms,min_ms,max_ms,std_ms,effective_bandwidth_GB_per_s"

open(joinpath(output_directory, "permutedims_summary.csv"), "w") do io
    println(io, summary_header)
    for result in results
        t = result.milliseconds
        # One read and one write of every element per call.
        bandwidth = 2 * result.bytes_per_array / (mean(t) / 1000) / 1e9
        @printf(io, "%s,%dx%dx%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f\n",
                result.element_type, N, N, N, result.bytes_per_array, calls, warmup,
                mean(t), median(t), minimum(t), maximum(t), std(t), bandwidth)
        @printf("%-16s mean %.4f ms  median %.4f  min %.4f  max %.4f  std %.4f  (%.1f GB/s effective)\n",
                result.element_type, mean(t), median(t), minimum(t), maximum(t), std(t), bandwidth)
    end
end

loaded_version(name, uuid) = pkgversion(Base.loaded_modules[Base.PkgId(UUID(uuid), name)])

open(joinpath(output_directory, "metadata.toml"), "w") do io
    println(io, "date = \"", now(), "\"")
    println(io, "hostname = \"", gethostname(), "\"")
    println(io, "gpu = \"", gpu_name, "\"")
    println(io, "cuda_visible_devices = \"", get(ENV, "CUDA_VISIBLE_DEVICES", "unset"), "\"")
    println(io, "cuda_driver = \"", CUDA.driver_version(), "\"")
    println(io, "cuda_runtime = \"", CUDA.runtime_version(), "\"")
    println(io, "julia = \"", VERSION, "\"")
    println(io, "oceananigans = \"", pkgversion(Oceananigans), "\"")
    println(io, "cuda_jl = \"", pkgversion(CUDA), "\"")
    println(io, "gpuarrays = \"", loaded_version("GPUArrays", "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"), "\"")
    println(io, "kernelabstractions = \"", loaded_version("KernelAbstractions", "63c18a36-062a-441e-b654-da1e3ab1ce7c"), "\"")
    println(io, "size = [", N, ", ", N, ", ", N, "]")
    println(io, "permutation = [2, 1, 3]")
    println(io, "calls = ", calls)
    println(io, "warmup = ", warmup)
end
