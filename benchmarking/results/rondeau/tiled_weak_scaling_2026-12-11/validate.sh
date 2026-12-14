#!/usr/bin/env bash
# Bit-for-bit validation of the tiled transpose on the 1-GPU path of this study: the distributed
# solver on a 1×1 partition, which transposes like 2 and 4 GPUs (the 2026-12-06 validation covered
# only the serial solver on 1 GPU, which does not transpose). Same build as the timing runs.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash validate.sh
set -euo pipefail
RESULTS=$(cd "$(dirname "$0")" && pwd)
RUNTIME=/u/ajtse/Breeze.jl/.runtime/cutensor_transpose_2026-12-11
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to one free GPU}"
. "$RESULTS/environment.sh"
for model in anelastic oceananigans_nonhydrostatic; do
    log="$RESULTS/logs/validate_${model}_1x1.log"
    echo "$(date -u +%FT%TZ) start $model on GPU $CUDA_VISIBLE_DEVICES" >> "$RESULTS/logs/validate.out"
    status=0
    timeout --foreground --kill-after=30s 2400s mpiexec --bind-to none -n 1 \
        /u/ajtse/.local/opt/julia-1.12.7/bin/julia --project="$RUNTIME/environment_cutensor" \
        "$RUNTIME/breeze/benchmarking/distributed/validate_tiled_transpose.jl" \
        --case=$model --size=512x512x512 --steps=3 --distributed=true < /dev/null > "$log" 2>&1 || status=$?
    echo "$(date -u +%FT%TZ) exit $status $model" >> "$RESULTS/logs/validate.out"
done
