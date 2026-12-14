#!/usr/bin/env bash
# Source on a Nibi login node or inside Nibi jobs, the same module stack as the earlier Nibi, Fir and
# Trillium series. /home is writable on compute nodes, so the runtime (base environment, depot, frozen
# study sources, caches and temporary files) stays in the checkout's .runtime; the allocation scripts
# set BREEZE_RUNTIME_ROOT explicitly, because they source the frozen copy of this file.
module load StdEnv/2023 gcc/12.3 cuda/12.6 openmpi/4.1.5 julia/1.12.5 python/3.11 scipy-stack/2025a || return 1
export BREEZE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
export BREEZE_RUNTIME_ROOT="${BREEZE_RUNTIME_ROOT:-$BREEZE_ROOT/.runtime}"
# The base environment that setup_job.sh resolves (fir/setup.jl reads BREEZE_FIR_ENV); each study
# copies it with the frozen sources.
export BREEZE_NIBI_ENV="${BREEZE_NIBI_ENV:-$BREEZE_RUNTIME_ROOT/environments/nibi_tiled_transpose}"
export BREEZE_FIR_ENV="$BREEZE_NIBI_ENV"
export BREEZE_NIBI_ACCOUNT="${BREEZE_NIBI_ACCOUNT:-def-fpoulin_gpu}"
# An H100 node has 8 GPUs and 112 cores; each rank gets its 14-core share.
export BREEZE_NIBI_CPUS_PER_TASK="${BREEZE_NIBI_CPUS_PER_TASK:-14}"
export TMPDIR="$BREEZE_RUNTIME_ROOT/tmp/nibi_tiled_transpose"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export OMPI_MCA_orte_tmpdir_base="$TMPDIR/mpi"
export XDG_CACHE_HOME="$BREEZE_RUNTIME_ROOT/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/python"
# The runtime depot comes first and receives new packages and compiled caches. The depot of the
# earlier Nibi series ($HOME/Breeze.jl/.runtime/depot) and the home depot are read-only fallbacks
# that already hold the registry, packages and CUDA artifacts.
export JULIA_DEPOT_PATH="$BREEZE_RUNTIME_ROOT/depot:$HOME/Breeze.jl/.runtime/depot:$HOME/.julia:"
export JULIA_NUM_THREADS=1 JULIA_NUM_GC_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JULIA_NUM_PRECOMPILE_TASKS=2 JULIA_PKG_PRECOMPILE_AUTO=0
export JULIA_CUDA_MEMORY_POOL=none
export OPAL_PREFIX="$EBROOTOPENMPI"
mkdir -p "$BREEZE_NIBI_ENV" "$TMPDIR/mpi" "$MPLCONFIGDIR"
