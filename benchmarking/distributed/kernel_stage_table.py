"""Rank GPU kernels by their time per RK3 stage in NVTX/Nsight captures.

Usage: python3 kernel_stage_table.py /path/to/results/captures.json [case ...]

Kernels never nest, so every launch is counted exactly once and a stage's rows sum to its
total kernel time. Nested NVTX host ranges are used only to label where a launch came from:
a row is (kernel short name, innermost host-method range › innermost call/ range inside it),
so one generic kernel launched from several places (halo fills, broadcasts) gets one row per
call site instead of one merged row. Launches are attributed to ranges through CUDA launch
correlation IDs, as in analyze_nvtx.py, not by intersecting host ranges with GPU timestamps.

Stage boundaries: each RK3 stage ends with one outermost `update_state!` range inside
`time_step!` (Oceananigans RungeKutta3; Breeze SSP-RK3 and acoustic RK3 have the same
structure). Stage k spans from the end of stage k - 1 (or the start of `time_step!`) to the
end of the k-th `update_state!`, on the host thread that launches the kernels. The script
stops if any time step does not contain exactly three such ranges.

Writes kernels_per_stage.csv and kernels_per_stage.md beside captures.json.
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sqlite3
import sys

from analyze_nvtx import MODULES

STAGES = 3


def short(label):
    return label.split("/", 1)[1]


def host_ranges(connection):
    strings = dict(connection.execute("SELECT id, value FROM StringIds"))
    ranges = [(start, end, tid, strings.get(text_id, text))
              for start, end, tid, text_id, text in connection.execute(
                  "SELECT start, end, globalTid, textId, text FROM NVTX_EVENTS "
                  "WHERE end IS NOT NULL AND eventType IN (59, 60, 70, 71)")]
    return strings, sorted(r for r in ranges if r[3] and (r[3].startswith(MODULES) or r[3].startswith("call/")))


def stage_windows(ranges, database):
    """Return [(start, end, tid, step, stage)] for every RK3 stage of every captured step."""
    steps = [r for r in ranges if r[3].endswith("/time_step!")]
    windows = []
    for step, (step_start, step_end, tid, _) in enumerate(steps):
        updates = [r for r in ranges if r[2] == tid and r[3].endswith("/update_state!")
                   and step_start <= r[0] and r[1] <= step_end]
        outermost = [r for r in updates
                     if not any(o is not r and o[0] <= r[0] and r[1] <= o[1] for o in updates)]
        if len(outermost) != STAGES:
            raise RuntimeError(f"Step {step} has {len(outermost)} outermost update_state! ranges, "
                               f"expected {STAGES}: {database}")
        boundary = step_start
        for stage, (_, update_end, _, _) in enumerate(outermost):
            windows.append((boundary, update_end, tid, step, stage + 1))
            boundary = update_end
    return windows


def analyze(database):
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        strings, ranges = host_ranges(connection)
        launches = connection.execute("SELECT start, end, globalTid, correlationId "
                                      "FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId IN "
                                      "(SELECT correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL) "
                                      "ORDER BY start").fetchall()
        kernels = connection.execute("SELECT start, end, correlationId, shortName "
                                     "FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    windows = stage_windows(ranges, database)
    origin = {}
    for start, end, tid, identifier in launches:
        stage = next((w for w in windows if w[2] == tid and w[0] <= start < w[1]), None)
        if stage is None:
            continue
        enclosing = [r for r in ranges if r[2] == tid and r[0] <= start and end <= r[1]]
        functions = [r for r in enclosing if r[3].startswith(MODULES)]
        function = min(functions, key=lambda r: r[1] - r[0])
        calls = [r for r in enclosing if r[3].startswith("call/") and function[0] <= r[0] and r[1] <= function[1]]
        label = short(function[3])
        if calls:
            label += " › " + short(min(calls, key=lambda r: r[1] - r[0])[3])
        origin[identifier] = (stage[3], stage[4], label)
    rows = defaultdict(lambda: [0, 0])
    per_stage = defaultdict(lambda: [0, None, None])  # summed kernel ns, first start, last end
    for start, end, identifier, name_id in kernels:
        if identifier not in origin:
            continue
        step, stage, label = origin[identifier]
        rows[(strings[name_id], label)][0] += end - start
        rows[(strings[name_id], label)][1] += 1
        entry = per_stage[(step, stage)]
        entry[0] += end - start
        entry[1] = start if entry[1] is None else min(entry[1], start)
        entry[2] = end if entry[2] is None else max(entry[2], end)
    if len(per_stage) != len(windows):
        raise RuntimeError(f"Some stages launched no kernels: {database}")
    by_index = defaultdict(lambda: [0, 0, 0])
    for (_, stage), (summed, first, last) in per_stage.items():
        by_index[stage][0] += summed
        by_index[stage][1] += last - first
        by_index[stage][2] += 1
    return dict(stages=len(windows), rows=rows,
                stage_index={k: dict(kernel_ms=1e-6 * v[0] / v[2], span_ms=1e-6 * v[1] / v[2])
                             for k, v in sorted(by_index.items())})


def main():
    manifest = Path(sys.argv[1])
    selected = set(sys.argv[2:])
    cases = [c for c in json.loads(manifest.read_text()) if not selected or c["case"] in selected]
    if not cases:
        raise RuntimeError("No matching cases in captures.json")
    csv_rows = []
    lines = ["# GPU kernel time per RK3 stage", "",
             "Mean over all captured stages (3 per step) of the summed GPU duration of every launch",
             "of each kernel, in milliseconds. A row is a kernel short name and its call site: the",
             "innermost Breeze/Oceananigans host-method NVTX range, then the innermost `call/` range",
             "inside it. Every launch is counted once, so a column sums to the stage's kernel time.",
             "Kernels on one GPU can overlap, so that sum can exceed the stage's GPU span (first",
             "kernel start to last kernel end). NCCL kernels include time spent waiting for the",
             "peer rank. Sorted by the slowest rank's time, greatest first.", ""]
    for case in cases:
        if case["state"] != "COMPLETE":
            raise RuntimeError(f"Incomplete case: {case['case']}")
        results = {p["rank"]: analyze(p["sqlite"]) for p in case["profiles"]}
        rank_ids = sorted(results)
        stages = {r["stages"] for r in results.values()}
        if len(stages) != 1:
            raise RuntimeError(f"Ranks of {case['case']} captured different numbers of stages")
        stages = stages.pop()
        keys = {key for r in results.values() for key in r["rows"]}
        table = []
        for key in keys:
            metrics = [results[rank]["rows"].get(key, [0, 0]) for rank in rank_ids]
            milliseconds = [1e-6 * m[0] / stages for m in metrics]
            calls = [m[1] / stages for m in metrics]
            table.append((key, calls, milliseconds))
            for rank, call, time in zip(rank_ids, calls, milliseconds):
                csv_rows.append(dict(case=case["case"], rank=rank, kernel=key[0], call_site=key[1],
                                     stages=stages, launches_per_stage=call, milliseconds_per_stage=time))
        table.sort(key=lambda entry: -max(entry[2]))
        totals = [sum(entry[2][i] for entry in table) for i in range(len(rank_ids))]
        lines += [f"## {case['case']}", "",
                  f"{len(rank_ids)} rank(s), {case['steps']} captured steps, {stages} stages.", ""]
        lines += ["| # | Kernel | Call site | Launches/stage | "
                  + " | ".join(f"Rank {rank} ms/stage | Rank {rank} %" for rank in rank_ids) + " |",
                  "|" + "---|" * (4 + 2 * len(rank_ids))]
        for number, ((name, site), calls, milliseconds) in enumerate(table, 1):
            call_text = " / ".join(sorted({f"{call:g}" for call in calls}))
            cells = " | ".join(f"{time:.3f} | {100 * time / total:.1f}"
                               for time, total in zip(milliseconds, totals))
            lines.append(f"| {number} | `{name}` | {site} | {call_text} | {cells} |")
        lines.append("| | **Total kernel time** | | | "
                     + " | ".join(f"**{total:.3f}** | 100" for total in totals) + " |")
        lines += ["", "Mean per stage index:", "",
                  "| Stage | " + " | ".join(f"Rank {rank} kernel ms | Rank {rank} GPU span ms" for rank in rank_ids) + " |",
                  "|" + "---|" * (1 + 2 * len(rank_ids))]
        for index in range(1, STAGES + 1):
            lines.append(f"| {index} | " + " | ".join(
                f"{results[rank]['stage_index'][index]['kernel_ms']:.3f} | "
                f"{results[rank]['stage_index'][index]['span_ms']:.3f}" for rank in rank_ids) + " |")
        lines.append("")
    with manifest.with_name("kernels_per_stage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    manifest.with_name("kernels_per_stage.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
