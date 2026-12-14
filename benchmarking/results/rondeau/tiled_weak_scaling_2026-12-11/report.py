#!/usr/bin/env python3
"""Summarize weak scaling before and after the tiled transpose, on 1 (1×1 distributed), 2 and 4 GPUs.

Reads measurements.csv here (tiled) and ../before_weak_scaling_2026-12-11/measurements.csv (before),
which share the layouts, Δt and setup, and, for the serial-solver reference, the 1-GPU runs of
../tiled_transpose_2026-12-06/measurements.csv. Writes summary.csv, summary.md and
tiled_weak_scaling.png/.svg. Step times are means over the runs; solve times are means over the runs
of each run's median solve. Weak-scaling efficiency is the 1-GPU (1×1) time over the N-GPU time.
"""

import csv
import importlib.util
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
BEFORE = RESULTS.parent / "before_weak_scaling_2026-12-11"

specification = importlib.util.spec_from_file_location("before_report", BEFORE / "report.py")
before_report = importlib.util.module_from_spec(specification)
specification.loader.exec_module(before_report)
before_report.RESULTS = RESULTS  # save() writes figures here
mean, spread, read_runs = before_report.mean, before_report.spread, before_report.read_runs
DYNAMICS_NAMES, SOLVES_PER_STEP = before_report.DYNAMICS_NAMES, before_report.SOLVES_PER_STEP

VERSIONS = ["before", "tiled"]
LABELS = {"before": "Before: permutedims! (Oceananigans 0.117.2)", "tiled": "After: tiled batched_transpose!"}


def summarize(runs, serial):
    rows = []
    for dynamics in DYNAMICS_NAMES:
        for gpus in sorted({key[2] for key in runs if key[1] == dynamics}):
            row = dict(dynamics=dynamics, gpus=gpus)
            for version in VERSIONS:
                case, one = runs.get((version, dynamics, gpus)), runs.get((version, dynamics, 1))
                row[f"{version}_runs"] = len(case["step"]) if case else 0
                row[f"{version}_step_ms"] = mean(case["step"]) if case else None
                row[f"{version}_step_spread"] = spread(case["step"]) if case else None
                row[f"{version}_solve_ms"] = mean(case["solve_median"]) if case else None
                for measure, key in (("step", "step"), ("solve", "solve_median")):
                    row[f"{version}_{measure}_efficiency"] = (mean(one[key]) / mean(case[key])
                                                              if case and one else None)
            both = row["before_step_ms"] is not None and row["tiled_step_ms"] is not None
            row["step_saved_ms"] = row["before_step_ms"] - row["tiled_step_ms"] if both else None
            row["solves_saved_ms"] = (SOLVES_PER_STEP * (row["before_solve_ms"] - row["tiled_solve_ms"])
                                      if both else None)
            row["serial_step_ms"] = serial.get(dynamics) if gpus == 1 else None
            rows.append(row)
    return rows


def cell(value, digits, percent=False):
    if value is None:
        return ""
    return f"{100 * value:.{digits}f}%" if percent else f"{value:.{digits}f}"


def write_tables(rows, serial):
    with (RESULTS / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = ["| Model | GPUs | Runs (before/tiled) | Step ms: before | tiled | Saved "
             "| Solve ms: before | tiled | Saved × 3 solves "
             "| Step efficiency: before | tiled | Solve efficiency: before | tiled |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        gpus = "1 (1×1 distributed)" if row["gpus"] == 1 else str(row["gpus"])
        lines.append(
            f"| {DYNAMICS_NAMES[row['dynamics']]} | {gpus} | {row['before_runs']}/{row['tiled_runs']} "
            f"| {cell(row['before_step_ms'], 1)} | {cell(row['tiled_step_ms'], 1)} | {cell(row['step_saved_ms'], 1)} "
            f"| {cell(row['before_solve_ms'], 2)} | {cell(row['tiled_solve_ms'], 2)} "
            f"| {cell(row['solves_saved_ms'], 1)} "
            f"| {cell(row['before_step_efficiency'], 0, True)} | {cell(row['tiled_step_efficiency'], 0, True)} "
            f"| {cell(row['before_solve_efficiency'], 0, True)} | {cell(row['tiled_solve_efficiency'], 0, True)} |")
    lines += ["", "| Model | 1 GPU, serial solver: step ms (2026-12-06, before and after) |", "|---|---:|"]
    lines += [f"| {DYNAMICS_NAMES[dynamics]} | {value:.1f} |" for dynamics, value in serial.items()]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    runs = read_runs(BEFORE / "measurements.csv", versions={"before"})
    runs.update(read_runs(RESULTS / "measurements.csv", versions={"tiled"}))
    serial = before_report.serial_step_ms(before_report.EARLIER, {"before", "after"})
    rows = summarize(runs, serial)
    write_tables(rows, serial)
    before_report.plot_weak_scaling(runs, VERSIONS, LABELS, "tiled_weak_scaling",
                                    "Tiled transpose, Rondeau A100s: every step is about 55 ms faster, "
                                    "all of it in the pressure solves", serial=serial)
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
