#!/bin/bash
# Recompute the step-time and pressure-solve tables of ../tiled_transpose_2026-12-06 straight
# from its raw benchmark logs, without report.py. Each log ends with lines such as
#   PRESSURE_SOLVE communication=NCCL calls=50 mean_ms=72.6566 median_ms=72.6365 ...
#   RESULT ... gpus=2 steps=100 seconds_per_step=3.8958e-01 ... max_abs_w=1.781170e-04 ...
# Every case ran twice (r1, r2); the table gives both runs and their mean.
#
# Usage: bash recompute_timing_from_logs.sh
LOGS=$(cd "$(dirname "$0")/../tiled_transpose_2026-12-06/logs" && pwd)

printf '%-46s %10s %10s %10s   %9s %9s %9s   %s\n' case step_r1 step_r2 step_ms solve_r1 solve_r2 solve_ms max_abs_w
for model in anelastic oceananigans_nonhydrostatic; do
    for gpus in 1g 2g 4g; do
        for version in before after; do
            steps=() solves=() w=()
            for run in r1 r2; do
                log=$LOGS/${version}_${model}_${gpus}_${run}.log
                steps+=("$(grep -o 'seconds_per_step=[^ ]*' "$log" | cut -d= -f2)")
                solves+=("$(grep '^PRESSURE_SOLVE' "$log" | grep -o 'mean_ms=[^ ]*' | cut -d= -f2)")
                w+=("$(grep -o 'max_abs_w=[^ ]*' "$log" | cut -d= -f2)")
            done
            awk -v name="${version}_${model}_${gpus}" -v s1="${steps[0]}" -v s2="${steps[1]}" \
                -v p1="${solves[0]}" -v p2="${solves[1]}" -v w="${w[0]} ${w[1]}" 'BEGIN {
                printf "%-46s %10.1f %10.1f %10.1f   %9.2f %9.2f %9.2f   %s\n",
                       name, 1000*s1, 1000*s2, 500*(s1+s2), p1, p2, (p1+p2)/2, w }'
        done
    done
done
