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
# This script builds the same two arrays on a single GPU and times, per element type:
#
# - `permutedims!`: GPUArrays' generic kernel, which the solver calls in Oceananigans 0.117.2;
# - `batched_transpose!`: the shared-memory tiled transpose that replaces it on the
#   `tiled-transpose` branch of Oceananigans (timed only when the loaded Oceananigans defines it);
# - `cuTENSOR_planned`: cuTENSOR permutations planned once, before the timed calls, by
#   `Solvers.plan_transpose` and run by `Solvers.permute_dimensions!` and
#   `Solvers.unpermute_dimensions!`, as the solver does on the `cutensor-transpose` branch;
# - `cuTENSOR_per_call`: `cuTENSOR.permute!` without a plan, which builds and frees a plan in
#   every call (both cuTENSOR rows only when the environment has cuTENSOR and the loaded
#   Oceananigans has OceananigansCUTENSORExt). Both permute the real view of the complex arrays,
#   of size (2, N, N, N), with a real α = 1, as the extension does: cuTENSOR computes α A, and a
#   complex multiply by 1 does not leave signed zeros, infinities and NaNs unchanged;
# - `copyto!`: a plain device-to-device copy of the same bytes, the speed a transpose can approach.
#
# Each implementation gets one correctness check (the transposes only), `warmup` untimed calls,
# then `calls` calls, each timed with CUDA events. Calls alternate between `A → B` and `B → A`,
# as in the solver. Whatever an implementation prepares, such as cuTENSOR plans, it prepares
# before its correctness check.
#
# Usage:
#   julia --project=<environment> permutedims_benchmark.jl <output directory> [N] [calls] [warmup]
#
# Writes `permutedims_times.csv` (one row per timed call), `permutedims_summary.csv`
# (one row per implementation and element type) and `metadata.toml` to the output directory.

using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Solvers: Solvers
using CUDA
using Dates: now
using Printf: @printf, @sprintf
using Random: Xoshiro, rand!
using Statistics: mean, median, std
using UUIDs: UUID

# Only NVIDIA GPUs run cuTENSOR, so it is loaded only when the environment provides it.
const cutensor_available = !isnothing(Base.find_package("cuTENSOR"))
if cutensor_available
    using cuTENSOR: cuTENSOR
end

output_directory = ARGS[1]
N      = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 512
calls  = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 100
warmup = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 5

const permutation = (2, 1, 3)

transpose_with_permutedims!(destination, source) = permutedims!(destination, source, permutation)

# The solver's planned path: plans built once for A and B, then reused by every call.
function planned_cutensor_transpose(A, B)
    extension = Base.get_extension(Oceananigans, :OceananigansCUTENSORExt)
    transpose = Solvers.plan_transpose(GPU(), A, permutation)
    transpose isa extension.CuTensorTranspose || error("plan_transpose returned $(typeof(transpose)), not cuTENSOR plans")
    return function (destination, source)
        if destination === B && source === A
            Solvers.permute_dimensions!(B, A, transpose, GPU())
        elseif destination === A && source === B
            Solvers.unpermute_dimensions!(A, B, transpose, GPU())
        else
            error("These cuTENSOR plans are for the arrays A and B only")
        end
        return destination
    end
end

# The same permutation without a plan: cuTENSOR builds and frees one in every call.
function per_call_cutensor_transpose(A, B)
    extension = Base.get_extension(Oceananigans, :OceananigansCUTENSORExt)
    real_view, real_view_modes = extension.real_view, extension.real_view_modes
    operator = cuTENSOR.CUTENSOR_OP_IDENTITY
    return (destination, source) ->
        cuTENSOR.permute!(one(real(eltype(source))), real_view(source), real_view_modes(source, ['i', 'j', 'k']),
                          operator, real_view(destination), real_view_modes(source, ['j', 'i', 'k']))
end

# Each implementation builds its `transpose!(destination, source)` for the arrays `A` and `B`,
# before any timed call.
implementations = Pair{String, Function}["permutedims!" => (A, B) -> transpose_with_permutedims!]
if isdefined(Solvers, :batched_transpose!)
    push!(implementations, "batched_transpose!" => (A, B) -> Solvers.batched_transpose!)
else
    @warn "This Oceananigans does not define Solvers.batched_transpose!; timing permutedims! and copyto! only"
end
if cutensor_available && !isnothing(Base.get_extension(Oceananigans, :OceananigansCUTENSORExt))
    push!(implementations, "cuTENSOR_planned" => planned_cutensor_transpose)
    push!(implementations, "cuTENSOR_per_call" => per_call_cutensor_transpose)
elseif cutensor_available
    @warn "cuTENSOR loaded, but this Oceananigans has no OceananigansCUTENSORExt; not timing cuTENSOR"
end
push!(implementations, "copyto!" => (A, B) -> copyto!)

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

function benchmark(implementation, FT, N, calls, warmup)
    name, prepare = implementation
    A, B = solver_arrays(FT, N)
    transpose! = prepare(A, B)
    @info "Arrays" name FT typeof(A) size(A) typeof(B) size(B)

    A_host = rand!(Xoshiro(1), Array{Complex{FT}}(undef, size(A)))
    copyto!(A, A_host)

    # Check one round trip of each transpose against Base's CPU permutedims. copyto! is not a
    # transpose: it only sets the speed of moving the same bytes.
    if name != "copyto!"
        transpose!(B, A)
        Array(B) == permutedims(A_host, permutation) || error("$name(B, A) is wrong for $FT")
        transpose!(A, B)
        Array(A) == A_host || error("$name(A, B) is wrong for $FT")
    end
    A_host = nothing
    GC.gc()

    for call in 1:warmup
        destination, source = isodd(call) ? (B, A) : (A, B)
        transpose!(destination, source)
    end
    CUDA.synchronize()

    milliseconds = zeros(calls)
    directions = Vector{String}(undef, calls)
    for call in 1:calls
        destination, source = isodd(call + warmup) ? (B, A) : (A, B)
        directions[call] = destination === B ? "A_to_B" : "B_to_A"
        milliseconds[call] = 1000 * CUDA.@elapsed transpose!(destination, source)
    end

    bytes_per_array = sizeof(A)
    A = B = transpose! = nothing
    GC.gc(true)
    CUDA.reclaim()

    return (; implementation = name, element_type = "Complex{$FT}", bytes_per_array, milliseconds, directions)
end

device = CUDA.device()
gpu_name = CUDA.name(device)
@info "Device" gpu_name CUDA_VISIBLE_DEVICES = get(ENV, "CUDA_VISIBLE_DEVICES", "unset")

results = [benchmark(implementation, FT, N, calls, warmup)
           for FT in (Float32, Float64) for implementation in implementations]

open(joinpath(output_directory, "permutedims_times.csv"), "w") do io
    println(io, "implementation,element_type,call,direction,milliseconds")
    for result in results, call in eachindex(result.milliseconds)
        @printf(io, "%s,%s,%d,%s,%.6f\n", result.implementation, result.element_type, call,
                result.directions[call], result.milliseconds[call])
    end
end

summary_header = "implementation,element_type,size,bytes_per_array,calls,warmup,mean_ms,median_ms,min_ms,max_ms,std_ms,effective_bandwidth_GB_per_s"

open(joinpath(output_directory, "permutedims_summary.csv"), "w") do io
    println(io, summary_header)
    for result in results
        t = result.milliseconds
        # One read and one write of every element per call.
        bandwidth = 2 * result.bytes_per_array / (mean(t) / 1000) / 1e9
        @printf(io, "%s,%s,%dx%dx%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f\n",
                result.implementation, result.element_type, N, N, N, result.bytes_per_array, calls, warmup,
                mean(t), median(t), minimum(t), maximum(t), std(t), bandwidth)
        @printf("%-18s %-16s mean %.4f ms  median %.4f  min %.4f  max %.4f  std %.4f  (%.1f GB/s effective)\n",
                result.implementation, result.element_type, mean(t), median(t), minimum(t), maximum(t), std(t), bandwidth)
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
    println(io, "oceananigans_path = \"", pkgdir(Oceananigans), "\"")
    println(io, "implementations = [", join(("\"" * first(i) * "\"" for i in implementations), ", "), "]")
    println(io, "cuda_jl = \"", pkgversion(CUDA), "\"")
    println(io, "gpuarrays = \"", loaded_version("GPUArrays", "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"), "\"")
    println(io, "kernelabstractions = \"", loaded_version("KernelAbstractions", "63c18a36-062a-441e-b654-da1e3ab1ce7c"), "\"")
    if cutensor_available
        println(io, "cutensor_jl = \"", pkgversion(cuTENSOR), "\"")
        println(io, "cutensor_library = \"", cuTENSOR.version(), "\"")
    end
    println(io, "size = [", N, ", ", N, ", ", N, "]")
    println(io, "permutation = [2, 1, 3]")
    println(io, "calls = ", calls)
    println(io, "warmup = ", warmup)
end
