#!/bin/bash
# Nsight Systems captures of the tiled-transpose before/after pair, with the exact environments,
# frozen Breeze checkout and benchmark arguments of the timing campaign in
# ../tiled_transpose_2026-12-06 (logs/*.command.sh there), plus --nvtx=true --profile=true and
# 10 measured steps. The capture covers only the cudaProfilerApi window, the 10 measured steps.
#
# Usage: bash run_captures.sh [case ...]   (default: all eight; a finished case is skipped)
set -euo pipefail

OUT=$(cd "$(dirname "$0")" && pwd)
R=/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08
CAMPAIGN=/u/ajtse/Breeze.jl/.runtime/tiled_transpose_2026-12-06
JULIA=/u/ajtse/.local/opt/julia-1.12.7/bin/julia
DRIVER=$CAMPAIGN/breeze/benchmarking/distributed/distributed_cbl_benchmark.jl

# name version ranks GPUs dynamics size partition time_step
CASES="
before_anelastic_1g      before 1 1   anelastic                   512x512x512  1x1 0.01
after_anelastic_1g       after  1 1   anelastic                   512x512x512  1x1 0.01
before_anelastic_2g      before 2 1,2 anelastic                   1024x512x512 2x1 0.005
after_anelastic_2g       after  2 1,2 anelastic                   1024x512x512 2x1 0.005
before_nonhydrostatic_1g before 1 1   oceananigans_nonhydrostatic 512x512x512  1x1 10
after_nonhydrostatic_1g  after  1 1   oceananigans_nonhydrostatic 512x512x512  1x1 10
before_nonhydrostatic_2g before 2 1,2 oceananigans_nonhydrostatic 1024x512x512 2x1 10
after_nonhydrostatic_2g  after  2 1,2 oceananigans_nonhydrostatic 1024x512x512 2x1 10
"

# The frozen code both versions run: Breeze edda626 and, for "after", Oceananigans 911dc7c.
test "$(git -C "$CAMPAIGN/breeze" rev-parse --short=7 HEAD)" = edda626
test -z "$(git -C "$CAMPAIGN/breeze" status --porcelain)"
test "$(git -C /u/ajtse/Oceananigans-tiled-transpose rev-parse --short=7 HEAD)" = 911dc7c
test -z "$(git -C /u/ajtse/Oceananigans-tiled-transpose status --porcelain)"

gpu_busy() {  # prints compute processes on the given comma-separated GPU indices
    local uuids
    uuids=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v list=",$1," 'index(list, ","$1",") {print $2}')
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | grep -F "$uuids" || true
}

echo "$CASES" | while read -r name version ranks gpus dynamics size partition time_step; do
    [ -z "$name" ] && continue
    if [ $# -gt 0 ] && [[ ! " $* " == *" $name "* ]]; then continue; fi
    directory=$R/raw/$name
    if [ -f "$directory/rank_$((ranks - 1))/profile.sqlite" ]; then echo "SKIP $name (done)"; continue; fi
    busy=$(gpu_busy "$gpus")
    if [ -n "$busy" ]; then echo "ABORT $name: GPUs $gpus busy: $busy"; exit 1; fi

    command=(timeout --foreground --kill-after=30s 2400s mpiexec --bind-to none -n "$ranks"
             bash "$OUT/profile_rank.sh" "$CAMPAIGN/environment_$version" "$JULIA" "$DRIVER" "$directory"
             --dynamics="$dynamics" --size="$size" --partition="$partition" --time_step="$time_step"
             --float_type=Float32 --simplified=false --random_perturbation=false --comm=NCCL
             --warmup_steps=10 --time_steps=10 --nvtx=true --profile=true
             --results_file="$OUT/logs/$name.csv")
    printf 'CUDA_VISIBLE_DEVICES=%s bash -c %q\n' "$gpus" ". $OUT/environment.sh && exec ${command[*]}" > "$OUT/logs/$name.command.sh"
    echo "START $name $(date -u +%FT%TZ) GPUs $gpus"
    CUDA_VISIBLE_DEVICES=$gpus bash -c ". '$OUT/environment.sh' && exec \"\$@\"" _ "${command[@]}" \
        < /dev/null > "$OUT/logs/$name.log" 2>&1  # mpiexec would otherwise read the case list
    busy=$(gpu_busy "$gpus")
    [ -n "$busy" ] && echo "WARNING $name: processes on GPUs $gpus after the run: $busy"
    for ((rank = 0; rank < ranks; rank++)); do
        report=$directory/rank_$rank/profile.nsys-rep
        nsys export --type=sqlite --output="${report%.nsys-rep}.sqlite" "$report" \
            < /dev/null > "$OUT/logs/export_${name}_$rank.log" 2>&1
    done
    echo "DONE  $name $(date -u +%FT%TZ)"
done
