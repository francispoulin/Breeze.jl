#####
##### One pressure solve of the distributed benchmark's models: the source term and `solve!`.
#####
##### These are the `solve_for_pressure!` (Oceananigans `NonhydrostaticModel`) and
##### `solve_for_anelastic_pressure!` (Breeze `AnelasticModel`) call sites of the Nsight kernel
##### tables, which contain the four y-pencil transposes of each solve. Both write only the
##### pressure field and the solver's storage, so repeated calls from one model state give the
##### same pressure. `distributed_cbl_benchmark.jl --pressure_solves` times them and
##### `validate_tiled_transpose.jl` compares their results.
#####

using Breeze.AnelasticEquations: AnelasticModel, solve_for_anelastic_pressure!
using Oceananigans.Models.NonhydrostaticModels: NonhydrostaticModel, solve_for_pressure!

pressure_solve!(model::NonhydrostaticModel, Δt) =
    solve_for_pressure!(model.pressures.pNHS, model.pressure_solver, model.free_surface, model.velocities, Δt)

pressure_solve!(model::AnelasticModel, Δt) =
    solve_for_anelastic_pressure!(model.dynamics.pressure_anomaly, model.pressure_solver, model.momentum, Δt)

solved_pressure(model::NonhydrostaticModel) = model.pressures.pNHS
solved_pressure(model::AnelasticModel) = model.dynamics.pressure_anomaly
