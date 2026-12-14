#!/usr/bin/env bash
#SBATCH --job-name=tiled_transpose_setup
#SBATCH --account=def-fpoulin_cpu
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Resolve the base Julia environment, freeze the study, and precompile both frozen environments, in a
# CPU job because precompilation is too heavy for a Nibi login node. Submit from the checkout root:
#
#   sbatch --output=.runtime/tiled_transpose_setup-%j.out \
#       benchmarking/results/nibi/tiled_transpose_2026-12-14/setup_job.sh OCEANANIGANS_CHECKOUT
#
# OCEANANIGANS_CHECKOUT is a clone of our Oceananigans fork that contains the tiled-transpose commit.
set -eo pipefail
study="$(pwd)/benchmarking/results/nibi/tiled_transpose_2026-12-14"
source "$study/environment.sh"
export JULIA_NUM_PRECOMPILE_TASKS="$SLURM_CPUS_PER_TASK"
julia --startup-file=no benchmarking/distributed/fir/setup.jl > "$BREEZE_NIBI_ENV/setup.log" 2>&1
tail -n 20 "$BREEZE_NIBI_ENV/setup.log"
python3 "$study/campaign.py" prepare "$study" --oceananigans="${1:?Oceananigans checkout}"
for version in before after; do
    environment="$BREEZE_RUNTIME_ROOT/$(basename "$study")/environment_$version"
    echo "Precompiling $environment"
    julia --startup-file=no --project="$environment" -e 'using Pkg; Pkg.precompile(); Pkg.status()'
    julia --startup-file=no --project="$environment" -e '
        using MPI, CUDA, NCCL, Oceananigans, Breeze
        using Oceananigans.Solvers: Solvers
        println("SETUP_CHECK oceananigans=", pathof(Oceananigans), " batched_transpose=",
                isdefined(Solvers, :batched_transpose!), " breeze=", pathof(Breeze),
                " nccl_extension=", !isnothing(Base.get_extension(Oceananigans, :OceananigansNCCLExt)))'
done
