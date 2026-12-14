#!/usr/bin/env python3
"""Summarize the Nibi tiled-transpose campaign: time step and pressure solve, before and after, on 1 to 16 H100s.

Reads measurements.csv and validation.json (written by `campaign.py collect`). Writes summary.csv,
summary.md and three figures:

- weak_scaling: each step split into its pressure solves and the rest, before and after, with the
  weak-scaling efficiency against the distributed 1×1 baseline (plot_weak_scaling of
  ../../rondeau/before_weak_scaling_2026-12-11/report.py);
- saving: time saved per step and per pressure solve, and the share of the step saved, per layout;
- efficiency: weak-scaling efficiency before and after, against the distributed 1×1 and the serial
  1-GPU baselines.

Values are means over the repetitions of each case; a pressure solve is the median of the 50 solves
timed in each run. Layouts with no completed run in both versions are left out of comparisons.
"""

import csv
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent
RONDEAU = RESULTS.parent.parent / "rondeau"
specification = importlib.util.spec_from_file_location(
    "before_weak_scaling_report", RONDEAU / "before_weak_scaling_2026-12-11" / "report.py")
shared = importlib.util.module_from_spec(specification)
specification.loader.exec_module(shared)
shared.RESULTS = RESULTS  # save() writes the figures here

LAYOUTS = ["1g_serial", "1g", "2g", "4g", "8g", "16g"]
LAYOUT_LABELS = {"1g_serial": "1\nserial", "1g": "1\n1×1", "2g": "2", "4g": "4", "8g": "8", "16g": "16"}
VERSIONS = ["before", "after"]
VERSION_LABELS = {"before": "Before: permutedims! (Oceananigans 0.117.2)",
                  "after": "After: tiled transpose (batched_transpose!)"}
# Categorical slots 1 and 2 of the reference palette: models in the saving figure, versions in the
# efficiency figure, as in the Rondeau tiled-transpose reports (before blue, after orange).
FIRST, SECOND = shared.SERIES_COLORS[0], shared.SERIES_COLORS[1]
MODEL_COLORS = {"anelastic": FIRST, "oceananigans_nonhydrostatic": SECOND}
VERSION_COLORS = {"before": FIRST, "after": SECOND}
DYNAMICS = list(shared.DYNAMICS_NAMES)
BAR = dict(edgecolor="white", linewidth=2)  # 2 px surface gap between adjacent bars


def read_runs():
    """(version, dynamics, layout) -> {"step": [ms, ...], "solve": [ms, ...]}: each completed run's time
    per step and median pressure solve."""
    runs = {}
    with (RESULTS / "measurements.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["state"] != "COMPLETE":
                continue
            case = runs.setdefault((row["version"], row["dynamics"], row["layout"]), {"step": [], "solve": []})
            case["step"].append(1000 * float(row["seconds_per_step"]))
            case["solve"].append(float(row["pressure_solve_median_ms"]))
    return runs


def summarize(runs):
    rows = []
    mean = shared.mean
    for dynamics in DYNAMICS:
        for layout in LAYOUTS:
            before, after = runs.get(("before", dynamics, layout)), runs.get(("after", dynamics, layout))
            if before is None or after is None:
                continue
            row = dict(dynamics=dynamics, layout=layout, runs_before=len(before["step"]), runs_after=len(after["step"]))
            for version, case in (("before", before), ("after", after)):
                row[f"step_ms_{version}"] = mean(case["step"])
                row[f"step_spread_{version}"] = shared.spread(case["step"])
                row[f"solve_ms_{version}"] = mean(case["solve"])
                for baseline in ("1g", "1g_serial"):
                    one = runs.get((version, dynamics, baseline))
                    row[f"efficiency_{baseline}_{version}"] = mean(one["step"]) / mean(case["step"]) if one else None
            row["step_saved_ms"] = row["step_ms_before"] - row["step_ms_after"]
            row["step_speedup"] = row["step_ms_before"] / row["step_ms_after"]
            row["solve_saved_ms"] = row["solve_ms_before"] - row["solve_ms_after"]
            row["step_saved_percent"] = 100 * row["step_saved_ms"] / row["step_ms_before"]
            row["solve_speedup"] = row["solve_ms_before"] / row["solve_ms_after"]
            rows.append(row)
    return rows


def percent(value):
    return "" if value is None else f"{100 * value:.0f}%"


def write_tables(rows, validations):
    with (RESULTS / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = ["| Model | GPUs | Runs | Step ms before | Step ms after | Saved ms | Speedup | Solve ms before "
             "| Solve ms after | Saved ms | Speedup | Efficiency before | Efficiency after "
             "| Efficiency vs serial before | Efficiency vs serial after |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        gpus = LAYOUT_LABELS[row["layout"]].replace("\n", " ")
        lines.append(
            f"| {shared.DYNAMICS_NAMES[row['dynamics']]} | {gpus} | {row['runs_before']}+{row['runs_after']} "
            f"| {row['step_ms_before']:.1f} | {row['step_ms_after']:.1f} | {row['step_saved_ms']:.1f} "
            f"| **{row['step_speedup']:.2f}×** | {row['solve_ms_before']:.2f} | {row['solve_ms_after']:.2f} "
            f"| {row['solve_saved_ms']:.2f} | {row['solve_speedup']:.2f}× "
            f"| {percent(row['efficiency_1g_before'])} | {percent(row['efficiency_1g_after'])} "
            f"| {percent(row['efficiency_1g_serial_before'])} | {percent(row['efficiency_1g_serial_after'])} |")
    lines += ["", "| Validation | GPUs | Grid | Fields compared | Identical | State |", "|---|---:|---|---:|---:|---|"]
    for entry in validations:
        result = entry.get("result", {})
        lines.append(f"| {shared.DYNAMICS_NAMES[entry['dynamics']]} | {entry['gpus']} | {entry['size']} "
                     f"| {result.get('comparisons', '')} | {result.get('identical', '')} | {entry['state']} |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")


def plot_saving(rows):
    """Time saved per step and per pressure solve, and the share of the step saved, as bars grouped by layout."""
    layouts = [layout for layout in LAYOUTS if any(row["layout"] == layout for row in rows)]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    width = 0.38
    panels = (("step_saved_ms", "Time saved per step", "ms", "{:.0f}"),
              ("solve_saved_ms", "Time saved per pressure solve", "ms", "{:.1f}"),
              ("step_saved_percent", "Share of the step saved", "% of the step before", "{:.0f}%"))
    for axis, (key, title, unit, label) in zip(axes, panels):
        for offset, dynamics in zip((-width / 2, width / 2), DYNAMICS):
            for index, layout in enumerate(layouts):
                row = next((r for r in rows if r["dynamics"] == dynamics and r["layout"] == layout), None)
                if row is None:
                    continue
                axis.bar(index + offset, row[key], width, color=MODEL_COLORS[dynamics], **BAR)
                axis.annotate(label.format(row[key]), (index + offset, row[key]), xytext=(0, 3),
                              textcoords="offset points", ha="center", va="bottom", fontsize=8,
                              color=shared.PRIMARY_INK)
        axis.set_xticks(range(len(layouts)), [LAYOUT_LABELS[layout] for layout in layouts])
        axis.set_xlabel("GPUs (512³ cells each)", color=shared.SECONDARY_INK)
        shared.style(axis, title, unit)
        axis.axhline(0, color=shared.BASELINE, linewidth=1)
        axis.margins(y=0.12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[d]) for d in DYNAMICS]
    figure.legend(handles, [shared.DYNAMICS_NAMES[d] for d in DYNAMICS], loc="upper right", ncol=2, frameon=False,
                  labelcolor=shared.PRIMARY_INK, fontsize=9)
    figure.suptitle("What the tiled transpose saves on Nibi H100s (Float32, NCCL; means of the runs)",
                    x=0.01, ha="left", color=shared.PRIMARY_INK, fontsize=12)
    figure.text(0.01, 0.0, "1 serial: the plain GPU() solver, which transforms x and y together and never transposes. "
                "1 1×1: the distributed solver on one GPU, which transposes around every y-FFT like several GPUs do.",
                color=shared.SECONDARY_INK, fontsize=8, ha="left", va="bottom")
    figure.tight_layout(rect=(0, 0.04, 1, 0.93))
    shared.save(figure, "saving")


def plot_efficiency(runs):
    """Weak-scaling efficiency, the 1-GPU step time over the N-GPU step time, before and after; one row per
    1-GPU baseline, one column per model."""
    counts = [(layout, int(layout.rstrip("g"))) for layout in LAYOUTS[1:]]
    baselines = (("1g", "Against the distributed 1×1 solver on 1 GPU"),
                 ("1g_serial", "Against the serial solver on 1 GPU"))
    figure, axes = plt.subplots(2, len(DYNAMICS), figsize=(11, 7.4), sharex=True, sharey=True, squeeze=False)
    for row_axes, (baseline, baseline_title) in zip(axes, baselines):
        for axis, dynamics in zip(row_axes, DYNAMICS):
            ends = {}
            for version in VERSIONS:
                one = runs.get((version, dynamics, baseline))
                points = [(gpus, 100 * shared.mean(one["step"]) / shared.mean(runs[(version, dynamics, layout)]["step"]))
                          for layout, gpus in counts if one and (version, dynamics, layout) in runs]
                if not points:
                    continue
                x, y = zip(*points)
                axis.plot(x, y, color=VERSION_COLORS[version], linewidth=2, marker="o", markersize=7,
                          markeredgecolor="white", markeredgewidth=2, label=VERSION_LABELS[version])
                ends[version] = (x[-1], y[-1])
            # The value at the last GPU count, at the end of each line; close values move apart, the larger up.
            close = len(ends) == 2 and abs(ends["before"][1] - ends["after"][1]) < 6
            for version, (x, y) in ends.items():
                larger = y >= max(value for _, value in ends.values())
                axis.annotate(f"{y:.0f}%", (x, y), xytext=(8, (6 if larger else -6) if close else 0),
                              textcoords="offset points", va="center", fontsize=9, color=shared.PRIMARY_INK)
            axis.set_xscale("log", base=2)
            axis.set_xticks([gpus for _, gpus in counts], [str(gpus) for _, gpus in counts])
            axis.set_ylim(0, 110)
            shared.style(axis, f"{shared.DYNAMICS_NAMES[dynamics]}: {baseline_title[0].lower()}{baseline_title[1:]}",
                         "Efficiency (%)")
        row_axes[0].set_xlim(0.85, 22)
    for axis in axes[-1]:
        axis.set_xlabel("GPUs (512³ cells each)", color=shared.SECONDARY_INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=2, frameon=False,
                  labelcolor=shared.PRIMARY_INK, fontsize=9)
    figure.suptitle("Weak-scaling efficiency on Nibi H100s: 1-GPU step time ÷ N-GPU step time",
                    x=0.01, ha="left", color=shared.PRIMARY_INK, fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    shared.save(figure, "efficiency")


def main():
    runs = read_runs()
    validations = json.loads((RESULTS / "validation.json").read_text())
    rows = summarize(runs)
    write_tables(rows, validations)
    distributed = {(version, dynamics, int(layout.rstrip("g"))): case for (version, dynamics, layout), case in runs.items()
                   if layout != "1g_serial"}
    for case in distributed.values():
        case["solve_median"] = case["solve"]
    shared.plot_weak_scaling(distributed, VERSIONS, VERSION_LABELS, "weak_scaling",
                             "The tiled transpose on Nibi H100s: time per step before and after, 1 to 16 GPUs")
    plot_saving(rows)
    plot_efficiency(runs)
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
