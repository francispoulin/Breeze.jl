#!/usr/bin/env python3
"""Summarize the before weak-scaling campaign: time step and pressure solve on 1, 2 and 4 GPUs.

Reads measurements.csv here and, for comparison, the "before" runs of
../tiled_transpose_2026-12-06/measurements.csv (2 and 4 GPUs; its 1-GPU runs used the serial
solver, which never transposes, so they are not compared). Writes summary.csv, summary.md and
before_weak_scaling.png/.svg. Values are means over the repetitions of each case; weak-scaling
efficiency is the 1-GPU time over the N-GPU time. GPU counts with no completed run are left out.

The functions read_runs, style, save and plot_weak_scaling are reused by
../cutensor_transpose_2026-12-11/report.py.
"""

import csv
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent
EARLIER = RESULTS.parent / "tiled_transpose_2026-12-06" / "measurements.csv"
# Categorical slots 1 to 4 of the reference palette, in order.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
PRIMARY_INK, SECONDARY_INK, GRIDLINE, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DYNAMICS_NAMES = {"anelastic": "Anelastic", "oceananigans_nonhydrostatic": "Nonhydrostatic"}
MEASURES = {"step": "Time per step (ms)", "solve": "Pressure solve (ms)"}


def mean(values):
    return sum(values) / len(values)


def spread(values):
    return (max(values) - min(values)) / mean(values)


def read_runs(path, versions=None):
    """(version, dynamics, gpus) -> {"step": [ms, ...], "solve": [ms, ...], "solve_median": [ms, ...]} of the
    completed runs: time per step, and the mean and median of each run's timed pressure solves."""
    runs = {}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["state"] != "COMPLETE" or (versions and row["version"] not in versions):
                continue
            case = runs.setdefault((row["version"], row["dynamics"], int(row["gpus"])),
                                   {"step": [], "solve": [], "solve_median": []})
            case["step"].append(1000 * float(row["seconds_per_step"]))
            case["solve"].append(float(row["pressure_solve_mean_ms"]))
            case["solve_median"].append(float(row["pressure_solve_median_ms"]))
    return runs


def summarize(runs, earlier):
    rows = []
    for (version, dynamics, gpus), case in sorted(runs.items(), key=lambda item: (item[0][1], item[0][2])):
        one = runs.get((version, dynamics, 1))
        previous = earlier.get(("before", dynamics, gpus)) if gpus > 1 else None
        rows.append(dict(
            dynamics=dynamics, gpus=gpus, repetitions=len(case["step"]),
            step_ms=mean(case["step"]), step_spread=spread(case["step"]),
            solve_ms=mean(case["solve"]), solve_spread=spread(case["solve"]),
            step_efficiency=mean(one["step"]) / mean(case["step"]) if one else None,
            solve_efficiency=mean(one["solve"]) / mean(case["solve"]) if one else None,
            earlier_step_ms=mean(previous["step"]) if previous else None,
            earlier_solve_ms=mean(previous["solve"]) if previous else None,
            earlier_repetitions=len(previous["step"]) if previous else 0))
    return rows


def number(value, digits):
    return "" if value is None else f"{value:.{digits}f}"


def write_tables(rows):
    with (RESULTS / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = ["| Model | GPUs | Runs | Step ms | Spread | Efficiency | Solve ms | Spread | Efficiency "
             "| 2026-12-06 step ms | 2026-12-06 solve ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        efficiency = lambda value: "" if value is None else f"{100 * value:.0f}%"
        lines.append(
            f"| {DYNAMICS_NAMES[row['dynamics']]} | {row['gpus']} | {row['repetitions']} "
            f"| {row['step_ms']:.1f} | {100 * row['step_spread']:.1f}% | {efficiency(row['step_efficiency'])} "
            f"| {row['solve_ms']:.2f} | {100 * row['solve_spread']:.1f}% | {efficiency(row['solve_efficiency'])} "
            f"| {number(row['earlier_step_ms'], 1)} | {number(row['earlier_solve_ms'], 2)} |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")


def style(axis, title, ylabel):
    axis.set_title(title, color=PRIMARY_INK, fontsize=11, loc="left")
    axis.set_ylabel(ylabel, color=SECONDARY_INK)
    axis.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(BASELINE)
    axis.tick_params(colors=SECONDARY_INK, length=0)


def save(figure, name):
    """Write name.png and a reproducible name.svg with no trailing whitespace to RESULTS, with the
    save() of ../tiled_transpose_2026-12-06/report.py."""
    specification = importlib.util.spec_from_file_location("tiled_report", EARLIER.parent / "report.py")
    tiled_report = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(tiled_report)
    tiled_report.RESULTS = RESULTS
    tiled_report.save(figure, name)
    plt.close(figure)


def plot_weak_scaling(runs, versions, labels, name, title):
    """One panel per model and measure: grouped bars by GPU count, one bar per version (mean of the
    repetitions, each repetition a dot), labelled with the mean and, beyond one GPU, the efficiency."""
    dynamics_list = [d for d in DYNAMICS_NAMES if any(key[1] == d for key in runs)]
    gpu_counts = sorted({key[2] for key in runs})
    figure, axes = plt.subplots(len(MEASURES), len(dynamics_list), figsize=(5.2 * len(dynamics_list), 7.4),
                                squeeze=False)
    width = 0.8 / len(versions)
    for column, dynamics in enumerate(dynamics_list):
        for row, (measure, ylabel) in enumerate(MEASURES.items()):
            axis = axes[row][column]
            for index, version in enumerate(versions):
                for position, gpus in enumerate(gpu_counts):
                    case = runs.get((version, dynamics, gpus))
                    if case is None:
                        continue
                    x = position + (index - (len(versions) - 1) / 2) * width
                    value = mean(case[measure])
                    axis.bar(x, value, width, color=SERIES_COLORS[index], edgecolor="white", linewidth=2,
                             label=labels[version] if position == 0 else None)
                    axis.scatter([x] * len(case[measure]), case[measure], s=10, color=PRIMARY_INK, zorder=3)
                    one = runs.get((version, dynamics, 1))
                    text = f"{value:.0f}" if measure == "step" else f"{value:.1f}"
                    if one and gpus > 1:
                        text += f"\n{100 * mean(one[measure]) / value:.0f}%"
                    axis.annotate(text, (x, max(case[measure])), xytext=(0, 3), textcoords="offset points",
                                  ha="center", va="bottom", color=PRIMARY_INK, fontsize=7.5)
            axis.set_xticks(range(len(gpu_counts)), [f"{g} GPU" + ("s" if g > 1 else "") for g in gpu_counts])
            axis.set_ylim(0, axis.get_ylim()[1] * 1.12)
            style(axis, f"{DYNAMICS_NAMES[dynamics]}: {ylabel.split(' (')[0].lower()}", ylabel)
    figure.suptitle(title, color=PRIMARY_INK, fontsize=12, x=0.01, ha="left")
    figure.text(0.01, -0.01, "Bars: mean of the repetitions (dots). Percentages: weak-scaling efficiency, "
                "1-GPU time over N-GPU time. 512³ cells per GPU, Float32, NCCL; 1 GPU uses the distributed "
                "1×1 solver.", color=SECONDARY_INK, fontsize=8, ha="left")
    if len(versions) > 1:
        # One legend row between the title and the panels, clear of the bar labels
        handles, names = axes[0][0].get_legend_handles_labels()
        figure.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(versions),
                      frameon=False, labelcolor=SECONDARY_INK, fontsize=9)
        figure.tight_layout(rect=(0, 0, 1, 0.93))
    else:
        figure.tight_layout()
    save(figure, name)


def main():
    runs = read_runs(RESULTS / "measurements.csv")
    earlier = read_runs(EARLIER, versions={"before"})
    rows = summarize(runs, earlier)
    write_tables(rows)
    plot_weak_scaling(runs, ["before"], {"before": "Oceananigans 0.117.2 (permutedims!)"}, "before_weak_scaling",
                      "Weak scaling before the tiled transpose, Rondeau A100s")
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
