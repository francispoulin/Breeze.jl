export PATH="/opt/uw/openmpi/4.1.7-with-cuda/bin:/opt/uw/nsight/2024.5.1/bin:$PATH"
export LD_LIBRARY_PATH="/opt/uw/openmpi/4.1.7-with-cuda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JULIA_DEPOT_PATH=/u/ajtse/.julia JULIA_LOAD_PATH=@:@stdlib
export JULIA_PKG_PRECOMPILE_AUTO=0 JULIA_NUM_THREADS=1 JULIA_NUM_GC_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_CUDA_MEMORY_POOL=none
export TMPDIR=/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR" OMPI_MCA_orte_tmpdir_base="$TMPDIR/mpi"
export CUDA_CACHE_PATH="$TMPDIR/cuda_cache" XDG_CACHE_HOME="$TMPDIR/cache"
mkdir -p "$OMPI_MCA_orte_tmpdir_base" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$TMPDIR/nvidia/nsight_systems"
# Nsight's per-rank agents reject a session directory that is not world-writable (see e068fa0).
chmod 0777 "$TMPDIR/nvidia" "$TMPDIR/nvidia/nsight_systems"
export JULIA_NVTX_CALLBACKS=gc NSYS_MPI_STORE_TEAMS_PER_RANK=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?}
