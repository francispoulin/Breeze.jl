#####
##### Multi-GPU (MPI or NCCL) time-stepping benchmark for the convective boundary layer (CBL) case.
#####
##### Reuses `convective_boundary_layer` from `benchmarking/src`, but builds the model on an
##### Oceananigans `Distributed` architecture (one GPU per MPI rank) and times plain `time_step!`
##### calls, with no Reactant or Simulation overhead. See README.md in this folder.
#####
##### Usage, from the root of the repository:
#####
#####   mpiexec -n 4 julia --project=benchmarking/distributed \
#####       benchmarking/distributed/distributed_cbl_benchmark.jl \
#####       --dynamics=compressible_splitexplicit --size=512x512x128 --partition=2x2
#####
##### Options (all `--name=value`):
#####   --dynamics         anelastic | compressible_explicit | compressible_splitexplicit
#####                      | oceananigans_hydrostatic | oceananigans_nonhydrostatic
#####                                                                          (default compressible_splitexplicit)
#####   --size             global grid, NxNyxNz                                (default 256x256x128)
#####   --partition        ranks in x and y, RxxRy; must multiply to #ranks    (default <#ranks>x1)
#####   --comm             MPI | NCCL; one rank uses the serial GPU baseline (default MPI)
#####   --distributed      true | false: build the --comm distributed architecture even on one
#####                      rank (partition 1x1) instead of the serial GPU()     (default false)
#####   --time_steps       timed steps                                         (default 100)
#####   --warmup_steps     untimed steps (includes compilation)                (default 10)
#####   --time_step        Δt in seconds                                       (default 0.05)
#####   --substeps         acoustic substeps (split-explicit only)             (default 12)
#####   --float_type       Float32 | Float64                                   (default Float32)
#####   --simplified       true | false: drop geostrophic forcing and drag BCs (default false)
#####   --random_perturbation  true | false: random or smooth (sine) initial perturbation (default true);
#####                      false to compare runs on different partitions, as rand() differs between ranks
#####   --profile          true | false: capture the timed steps with Nsight  (default false)
#####   --nvtx             true | false: annotate Breeze (or, for the oceananigans_* cases,
#####                      Oceananigans model) host methods                    (default false)
#####   --pressure_solves  after the timed steps, time this many pressure solves (source term and
#####                      solve!; anelastic and oceananigans_nonhydrostatic only) (default 0)
#####   --results_file     append one CSV line of results to this file         (default: none)
#####   --cutensor         true | false: load cuTENSOR before building the model, so that GPU
#####                      y-FFTs transpose with cuTENSOR plans built with the solver (needs the
#####                      Oceananigans cutensor-transpose branch and cuTENSOR) (default false)
#####

using MPI
MPI.Init()

using CUDA
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.DistributedComputations: Distributed, NCCLDistributed, Partition
using Oceananigans.TimeSteppers: time_step!
using Breeze
using Breeze: CompressibleDynamics, SplitExplicitTimeDiscretization, ExplicitTimeStepping
using Printf

# Include the case directly rather than loading the whole BreezeBenchmarks module, which pulls in
# Reactant, Enzyme, AMDGPU and Metal.
include(joinpath(@__DIR__, "..", "src", "convective_boundary_layer.jl"))
include(joinpath(@__DIR__, "oceananigans_rectilinear_buoyancy.jl"))
include(joinpath(@__DIR__, "pressure_solve.jl"))
include(joinpath(@__DIR__, "transpose_backend.jl"))

const comm   = MPI.COMM_WORLD
const rank   = MPI.Comm_rank(comm)
const nranks = MPI.Comm_size(comm)

function option(name, default)
    for argument in ARGS
        startswith(argument, "--$name=") && return String(split(argument, "="; limit=2)[2])
    end
    return default
end

parse_dimensions(text) = Tuple(parse.(Int, split(text, ['x', '×', '*'])))

function advance_time_steps!(model, Δt, time_steps)
    for _ in 1:time_steps
        time_step!(model, Δt)
    end
    CUDA.synchronize()
    return nothing
end

# Time each pressure solve on every rank from a barrier to the end of its device work, and keep
# the slowest rank's time. Five untimed solves come first.
function time_pressure_solves(model, Δt, calls)
    for _ in 1:5
        pressure_solve!(model, Δt)
    end
    CUDA.synchronize()
    milliseconds = zeros(calls)
    for call in 1:calls
        MPI.Barrier(comm)
        call_start = time_ns()
        pressure_solve!(model, Δt)
        CUDA.synchronize()
        milliseconds[call] = MPI.Allreduce((time_ns() - call_start) / 1e6, max, comm)
    end
    return milliseconds
end

dynamics_name = option("dynamics", "compressible_splitexplicit")
comm_name     = uppercase(option("comm", option("communicator", "MPI")))
Nx, Ny, Nz    = parse_dimensions(option("size", "256x256x128"))
Rx, Ry        = parse_dimensions(option("partition", "$(nranks)x1"))
time_steps    = parse(Int, option("time_steps", "100"))
warmup_steps  = parse(Int, option("warmup_steps", "10"))
Δt            = parse(Float64, option("time_step", "0.05"))
substeps      = parse(Int, option("substeps", "12"))
FT            = option("float_type", "Float32") == "Float64" ? Float64 : Float32
simplified    = option("simplified", "false") == "true"
profile       = parse(Bool, option("profile", "false"))
nvtx          = parse(Bool, option("nvtx", "false"))
random_perturbation = option("random_perturbation", "true") == "true"
distributed   = parse(Bool, option("distributed", "false"))
pressure_solves = parse(Int, option("pressure_solves", "0"))
results_file  = option("results_file", "")
cutensor      = parse(Bool, option("cutensor", "false"))

if nvtx
    include(joinpath(@__DIR__, "nvtx_instrumentation.jl"))
    BreezeNVTX.enable!(startswith(dynamics_name, "oceananigans_") ? :Oceananigans : :Breeze)
end

Rx * Ry == nranks || error("--partition=$(Rx)x$(Ry) needs $(Rx * Ry) ranks but mpiexec started $nranks")
comm_name in ("MPI", "NCCL") || error("--comm must be MPI or NCCL")
comm_name == uppercase(option("communicator", comm_name)) ||
    error("--comm and --communicator must agree when both are supplied")
comm_name == "NCCL" && @eval using NCCL
pressure_solves == 0 || dynamics_name in ("anelastic", "oceananigans_nonhydrostatic") ||
    error("--pressure_solves needs --dynamics=anelastic or oceananigans_nonhydrostatic, which solve for pressure")

csv_header = "machine,dynamics,float,Nx,Ny,Nz,Rx,Ry,gpus,steps,seconds_per_step,points_per_second,max_abs_w,communication,fields_finite"
if !isempty(results_file) && isfile(results_file)
    readline(results_file) == csv_header || error("Results CSV header differs; use a fresh --results_file")
end

dynamics = if dynamics_name == "compressible_explicit"
    CompressibleDynamics(ExplicitTimeStepping())
elseif dynamics_name == "compressible_splitexplicit"
    CompressibleDynamics(SplitExplicitTimeDiscretization(FT; substeps))
elseif dynamics_name in ("anelastic", "oceananigans_hydrostatic", "oceananigans_nonhydrostatic")
    # `convective_boundary_layer` builds AnelasticDynamics when `dynamics` is `nothing`. On several
    # ranks its pressure solve is Oceananigans' DistributedFourierTridiagonalPoissonSolver (Breeze PR #1157).
    # The Oceananigans models do not use `dynamics`.
    nothing
else
    error("Unknown --dynamics=$dynamics_name")
end

# One rank is the plain serial baseline, with no MPI machinery in the model, unless
# --distributed=true. A 1x1 partition keeps Periodic local topologies, so Oceananigans adds no
# halo-communication boundary conditions or solver transposes: the distributed code path runs
# without inter-rank communication.
serial = nranks == 1 && !distributed
communication_name = serial ? "SERIAL" : comm_name
arch = if serial
    GPU()
elseif comm_name == "NCCL"
    NCCLDistributed(GPU(); partition = Partition(Rx, Ry))
else
    Distributed(GPU(); partition = Partition(Rx, Ry))
end

if !serial && comm_name == "NCCL"
    nccl_extension = Base.get_extension(Oceananigans, :OceananigansNCCLExt)
    isnothing(nccl_extension) && error("OceananigansNCCLExt did not load")
    arch.communicator isa nccl_extension.NCCLCommunicator || error("NCCL communicator was not selected")
    # OceananigansNCCLExt creates no NCCL communicator for a single rank (nothing to exchange).
    nranks > 1 && isnothing(arch.communicator.nccl) && error("NCCL communicator was not initialized")
end
communicator_type = serial ? "none" : string(nameof(typeof(arch.communicator)))
# Before the model: the solver plans its cuTENSOR permutations when it is built.
cutensor && load_cutensor()
@printf("PLACEMENT rank=%d host=%s gpu_uuid=%s communicator=%s threads=%d pool=%s\n",
        rank, gethostname(), string(CUDA.uuid(CUDA.device())), communicator_type,
        Threads.nthreads(), get(ENV, "JULIA_CUDA_MEMORY_POOL", "unset"))
@printf("DEVICE rank=%d uuid=%s visible=%s\n", rank, string(CUDA.uuid(CUDA.device())),
        get(ENV, "CUDA_VISIBLE_DEVICES", "all"))

model = if dynamics_name == "oceananigans_hydrostatic"
    oceananigans_rectilinear_buoyancy(arch, :hydrostatic; float_type = FT, Nx, Ny, Nz)
elseif dynamics_name == "oceananigans_nonhydrostatic"
    oceananigans_rectilinear_buoyancy(arch, :nonhydrostatic; float_type = FT, Nx, Ny, Nz)
else
    convective_boundary_layer(arch; float_type = FT, Nx, Ny, Nz, dynamics, simplified, random_perturbation)
end

# How each GPU y-FFT of the pressure solver transposes: "permutation(2,1,3)" (batched_transpose!,
# or permutedims! before Oceananigans' tiled-transpose branch) or "CuTensorTranspose".
y_transposes = hasproperty(model, :pressure_solver) ? transpose_labels(model.pressure_solver) : String[]
@printf("TRANSPOSE rank=%d cutensor=%s y_transforms=%s\n", rank, cutensor,
        isempty(y_transposes) ? "none" : join(y_transposes, ","))
if cutensor
    isempty(y_transposes) &&
        error("--cutensor=true, but no pressure-solver transform transposes; the serial solver transforms x and y together, so use --distributed=true")
    all(==("CuTensorTranspose"), y_transposes) || error("--cutensor=true, but y-transforms use $y_transposes")
end

rank == 0 && @info "Distributed CBL benchmark" dynamics_name FT (Nx, Ny, Nz) partition=(Rx, Ry) nranks Δt time_steps communication_name communicator_type cutensor profile

advance_time_steps!(model, FT(Δt), warmup_steps)

rank == 0 && @printf("TIMING_START communication=%s steps=%d\n", communication_name, time_steps)
MPI.Barrier(comm)
start_time = time_ns()

if profile
    @printf("PROFILE_START rank=%d steps=%d\n", rank, time_steps)
    # Warmup compiles this same stepping function. Only the requested timed steps and their
    # final device synchronization are captured; model setup and field checks stay outside.
    CUDA.@profile external=true advance_time_steps!(model, FT(Δt), time_steps)
    @printf("PROFILE_END rank=%d steps=%d\n", rank, time_steps)
else
    advance_time_steps!(model, FT(Δt), time_steps)
end

MPI.Barrier(comm)
elapsed = MPI.Allreduce((time_ns() - start_time) / 1e9, max, comm)
rank == 0 && @printf("TIMING_END communication=%s elapsed_seconds=%.9f\n", communication_name, elapsed)

# After the timed steps the solve is compiled and the GPU runs at its full clock.
if pressure_solves > 0
    solve_milliseconds = sort(time_pressure_solves(model, FT(Δt), pressure_solves))
    median_milliseconds = (solve_milliseconds[(pressure_solves + 1) ÷ 2] + solve_milliseconds[pressure_solves ÷ 2 + 1]) / 2
    rank == 0 && @printf("PRESSURE_SOLVE communication=%s calls=%d mean_ms=%.4f median_ms=%.4f min_ms=%.4f max_ms=%.4f\n",
                         communication_name, pressure_solves, sum(solve_milliseconds) / pressure_solves,
                         median_milliseconds, first(solve_milliseconds), last(solve_milliseconds))
end

# A blown-up run gives meaningless throughput, so check the solution is finite and report max |w|.
local_max_w = maximum(abs, interior(model.velocities.w))
max_w = MPI.Allreduce(Float64(local_max_w), max, comm)
local_fields_finite = all(field -> all(isfinite, interior(field)), values(prognostic_fields(model))) &&
                      all(field -> all(isfinite, interior(field)), values(model.velocities))
fields_finite = MPI.Allreduce(Int(local_fields_finite), min, comm) == 1
@printf("VALIDATION rank=%d fields_finite=%s gpu_used_bytes=%d\n",
        rank, string(local_fields_finite), CUDA.total_memory() - CUDA.free_memory())

if rank == 0
    machine           = gethostname()
    total_points      = Nx * Ny * Nz
    seconds_per_step  = elapsed / time_steps
    points_per_second = total_points / seconds_per_step

    # @printf needs a single string literal as its format, so this stays on one line.
    @printf("RESULT machine=%s dynamics=%s float=%s size=%dx%dx%d partition=%dx%d gpus=%d steps=%d seconds_per_step=%.4e points_per_second=%.4e points_per_second_per_gpu=%.4e max_abs_w=%.6e communication=%s fields_finite=%s\n",
            machine, dynamics_name, FT, Nx, Ny, Nz, Rx, Ry, nranks, time_steps,
            seconds_per_step, points_per_second, points_per_second / nranks, max_w, communication_name, string(fields_finite))

    fields_finite || @warn "Non-finite fields: the timing above is not meaningful" max_w

    if !isempty(results_file)
        write_header = !isfile(results_file)
        open(results_file, "a") do io
            write_header && println(io, csv_header)
            @printf(io, "%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%.6e,%.6e,%.6e,%s,%s\n",
                    machine, dynamics_name, FT, Nx, Ny, Nz, Rx, Ry, nranks, time_steps,
                    seconds_per_step, points_per_second, max_w, communication_name, string(fields_finite))
        end
    end
end

MPI.Barrier(comm)
fields_finite || error("Non-finite prognostic or velocity fields on at least one rank")
