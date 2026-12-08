# Which cuFFT kernels do the x and y passes of the pressure solver's FFTs, and how long each takes,
# on one 512×512×512 ComplexF32 array: the single-GPU solver's 2D (x, y) transform, the distributed
# solver's dimension-1 transform (x, or y after the transpose), and the transpose itself.
#
# Uses Oceananigans' own planner (`plan_forward_transform`, which calls cuFFT's plan_fft!), so the
# plans are the ones the solvers make. Kernels and their GPU durations come from CUPTI through
# CUDA.@profile; each is applied 20 times after 100 untimed calls, so the GPU has reached its full
# SM clock (an idle A100 runs at 1095 MHz, which slows permutedims! by 28%).
#
# Usage: julia --project=<environment> cufft_passes.jl

using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Solvers: plan_forward_transform
using CUDA
using Random: Xoshiro, rand!
using Statistics: mean

const N = 512
const calls = 20
const warmup = 100

A = on_architecture(GPU(), rand!(Xoshiro(1), Array{ComplexF32}(undef, N, N, N)))
B = similar(A)

periodic = Periodic()
plans = [
    "2D (x, y): single-GPU solver, (Periodic, Periodic, Bounded)" => plan_forward_transform(A, periodic, [1, 2], nothing),
    "1D along dimension 1: distributed solver's x- and y-FFTs"    => plan_forward_transform(A, periodic, [1], nothing),
]

function profile_kernels(f)
    for _ in 1:warmup
        f()
    end
    CUDA.synchronize()
    profile = CUDA.@profile trace=true begin
        for _ in 1:calls
            f()
        end
        CUDA.synchronize()
    end
    kernels = Dict{String, Vector{Float64}}()
    # profile.device is a NamedTuple of vectors; start and stop are in seconds.
    for (name, start, stop) in zip(profile.device.name, profile.device.start, profile.device.stop)
        short_name = String(first(split(string(name), r"[(<]")))
        push!(get!(kernels, short_name, Float64[]), 1000 * (stop - start))
    end
    return kernels
end

function report(label, kernels)
    println(label)
    total = 0.0
    for (name, times) in sort(collect(kernels); by = first)
        length(times) < calls && continue  # incidental transfers, not part of each call
        per_call = sum(times) / calls
        total += per_call
        println("    ", rpad(name, 32), " launches per call ", lpad(length(times) ÷ calls, 2),
                "   ms per call ", round(per_call; digits = 3))
    end
    println("    total GPU ms per call ", round(total; digits = 3))
end

println("GPU: ", CUDA.name(CUDA.device()), ", array ", N, "^3 ComplexF32, ", calls, " calls each\n")

for (label, plan) in plans
    report(label, profile_kernels(() -> plan * A))
end

report("permutedims!(B, A, (2, 1, 3)): the distributed solver's transpose (Oceananigans 0.117.2)",
       profile_kernels(() -> permutedims!(B, A, (2, 1, 3))))

if isdefined(Oceananigans.Solvers, :batched_transpose!)
    report("batched_transpose!(B, A): the tiled transpose (tiled-transpose branch)",
           profile_kernels(() -> Oceananigans.Solvers.batched_transpose!(B, A)))
end

report("copyto!(B, A): one read and one write of the array, for reference",
       profile_kernels(() -> copyto!(B, A)))
