#####
##### Check that the tiled y-pencil transpose leaves the pressure solve bit-for-bit unchanged.
#####
##### Run with an environment whose Oceananigans defines `Solvers.batched_transpose!` (the
##### `tiled-transpose` branch). On a GPU, that branch's `apply_transform!` calls
##### `permute_dimensions!(B, A, (2, 1, 3), ::GPU)`, which runs `batched_transpose!` instead of
##### GPUArrays' `permutedims!` around every y-FFT.
#####
##### For the Breeze anelastic CBL or the Oceananigans nonhydrostatic case (`--case`), this builds
##### one model and keeps it, so every run uses the same cuFFT plans: separately built plans need
##### not give bitwise identical results (see validate_nvtx.jl). From one saved state it runs one
##### pressure solve (`pressure_solve.jl`), then `--steps` time steps:
#####
#####   1. with batched_transpose!;
#####   2. again with batched_transpose!, a repeat control;
#####   3. after redefining the GPU method of `permute_dimensions!` to call `permutedims!`, the
#####      code path of Oceananigans 0.117.2.
#####
##### and compares the pressure after the solve, and every prognostic, velocity and pressure field
##### after the steps, bitwise on every rank.
#####
##### Usage, from the root of the repository (one GPU per rank; several ranks use NCCLDistributed
##### with an R×1 partition):
#####
#####   mpiexec -n 2 julia --project=<environment> benchmarking/distributed/validate_tiled_transpose.jl \
#####       --case=anelastic --size=1024x512x512 --steps=3
#####
##### `--case` is anelastic (Δt = 0.01 s) or oceananigans_nonhydrostatic (Δt = 10 s), the time steps
##### of the benchmark campaigns at 512³ cells per GPU; Float32.
#####

using MPI
MPI.Init()

using CUDA
using NCCL
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.DistributedComputations: NCCLDistributed, Partition
using Oceananigans.Solvers: Solvers
using Oceananigans.TimeSteppers: time_step!, update_state!
using Breeze
using Printf

include(joinpath(@__DIR__, "..", "src", "convective_boundary_layer.jl"))
include(joinpath(@__DIR__, "oceananigans_rectilinear_buoyancy.jl"))
include(joinpath(@__DIR__, "pressure_solve.jl"))

const comm   = MPI.COMM_WORLD
const rank   = MPI.Comm_rank(comm)
const nranks = MPI.Comm_size(comm)

function option(name, default)
    for argument in ARGS
        startswith(argument, "--$name=") && return String(split(argument, "="; limit=2)[2])
    end
    return default
end

case_name = option("case", "anelastic")
Nx, Ny, Nz = Tuple(parse.(Int, split(option("size", "128x128x64"), 'x')))
steps = parse(Int, option("steps", "3"))

isdefined(Solvers, :batched_transpose!) ||
    error("This Oceananigans has no Solvers.batched_transpose!; use the tiled-transpose branch")

arch = nranks == 1 ? GPU() : NCCLDistributed(GPU(); partition = Partition(nranks, 1))

case = if case_name == "anelastic"
    (name = case_name, Δt = 0.01f0,
     model = convective_boundary_layer(arch; float_type = Float32, Nx, Ny, Nz, random_perturbation = false))
elseif case_name == "oceananigans_nonhydrostatic"
    (name = case_name, Δt = 10f0,
     model = oceananigans_rectilinear_buoyancy(arch, :nonhydrostatic; float_type = Float32, Nx, Ny, Nz))
else
    error("Unknown --case=$case_name")
end

# Take the model a few steps away from its initial condition, then save that state.
for _ in 1:3
    time_step!(case.model, case.Δt)
end
CUDA.synchronize()
saved_fields = map(field -> copy(parent(field)), prognostic_fields(case.model))
saved_clock = deepcopy(case.model.clock)

function restore!(model, fields, clock)
    for (field, saved) in zip(prognostic_fields(model), fields)
        copyto!(parent(field), saved)
    end
    for name in fieldnames(typeof(model.clock))
        setproperty!(model.clock, name, getproperty(clock, name))
    end
    update_state!(model)
    return nothing
end

host_interior(field) = Array(interior(field))

function run_case(case, fields, clock, steps)
    model = case.model
    restore!(model, fields, clock)
    pressure_solve!(model, case.Δt)
    CUDA.synchronize()
    solve = (; pressure = host_interior(solved_pressure(model)))

    restore!(model, fields, clock)
    for _ in 1:steps
        time_step!(model, case.Δt)
    end
    CUDA.synchronize()
    final = map(host_interior, merge(prognostic_fields(model), model.velocities,
                                     (; pressure = solved_pressure(model))))
    return (; solve, final)
end

# The method that GPU y-transforms call, to confirm which transpose each run used.
function transpose_method()
    method = which(Solvers.permute_dimensions!, Tuple{CuArray, CuArray, NTuple{3, Int}, GPU})
    return string(method.file, ":", method.line)
end

tiled_method = transpose_method()
endswith(first(split(tiled_method, ':')), "batched_transpose.jl") ||
    error("GPU y-transforms do not call batched_transpose.jl's permute_dimensions! but $tiled_method")
tiled = run_case(case, saved_fields, saved_clock, steps)
repeated = run_case(case, saved_fields, saved_clock, steps)

# The code path of Oceananigans 0.117.2: GPUArrays' permutedims! around every y-FFT.
@eval Solvers function permute_dimensions!(B, A, permutation, arch::GPU)
    permutedims!(B, A, permutation)
    return nothing
end
generic_method = Base.invokelatest(transpose_method)
generic_method != tiled_method || error("Redefining permute_dimensions! did not take effect")
rank == 0 && println("TRANSPOSE_METHODS tiled=$tiled_method permutedims=$generic_method")
generic = Base.invokelatest(run_case, case, saved_fields, saved_clock, steps)

# Compare on every rank; a comparison passes only if it passes on all ranks.
function compare(case, tiled, others)
    all_identical = true
    for (label, other) in others, stage in (:solve, :final)
        expected = getproperty(tiled, stage)
        actual = getproperty(other, stage)
        for name in keys(expected)
            identical = MPI.Allreduce(Int(actual[name] == expected[name]), min, comm) == 1
            difference = MPI.Allreduce(Float64(maximum(abs, actual[name] - expected[name])), max, comm)
            finite = MPI.Allreduce(Int(all(isfinite, expected[name])), min, comm) == 1
            all_identical &= identical && finite
            rank == 0 && @printf("COMPARE case=%s ranks=%d size=%dx%dx%d against=%s stage=%s field=%s identical=%s finite=%s max_abs_difference=%.3e\n",
                                 case.name, nranks, Nx, Ny, Nz, label, stage, name, identical, finite, difference)
        end
    end
    return all_identical
end

all_identical = compare(case, tiled, (("repeat_control", repeated), ("permutedims!", generic)))
MPI.Barrier(comm)
all_identical || error("Fields differ or are not finite; see the COMPARE lines")
rank == 0 && println("TILED_TRANSPOSE_VALIDATION_OK case=$case_name ranks=$nranks size=$(Nx)x$(Ny)x$(Nz) steps=$steps")
