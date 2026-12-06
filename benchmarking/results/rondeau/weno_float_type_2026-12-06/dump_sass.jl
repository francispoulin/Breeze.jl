# Dump the SASS of every kernel compiled while building the Float32 CBL model and taking two
# time steps, for counting FP64 instructions before and after the WENO float_type fix.
# (Rondeau restricts GPU performance counters to admins, so Nsight Compute cannot count them.)
#
# Usage: julia --project=<environment> dump_sass.jl <checkout> <dynamics> <output directory>

using CUDA
using Oceananigans
using Oceananigans.TimeSteppers: time_step!
using Breeze
using Breeze: CompressibleDynamics, SplitExplicitTimeDiscretization, ExplicitTimeStepping

checkout, dynamics_name, output = ARGS
include(joinpath(checkout, "benchmarking", "src", "convective_boundary_layer.jl"))

dynamics = if dynamics_name == "compressible_explicit"
    CompressibleDynamics(ExplicitTimeStepping())
elseif dynamics_name == "compressible_splitexplicit"
    CompressibleDynamics(SplitExplicitTimeDiscretization(Float32; substeps=12))
else
    nothing
end

mkpath(output)
sass = open(joinpath(output, "kernels.sass"), "w")
CUDA.@device_code_sass io=sass begin
    global model = convective_boundary_layer(GPU(); float_type=Float32, Nx=32, Ny=32, Nz=32,
                                      dynamics, random_perturbation=false)
    time_step!(model, 0.01f0)
    time_step!(model, 0.01f0)
    CUDA.synchronize()
end
close(sass)
println("momentum advection: ", typeof(model.advection.momentum))
