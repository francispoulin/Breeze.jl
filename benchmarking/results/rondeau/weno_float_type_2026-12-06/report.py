#!/usr/bin/env python3
"""Summarize and plot the WENO float_type before/after campaign written by run_campaign.py.

Usage: python3 report.py   (from any directory; reads and writes next to this file)

Writes summary.csv and summary.md (mean over repetitions, run-to-run spread, change, 1→2 GPU weak
efficiency) and weno_float_type_before_after.{png,svg}.
"""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/u/ajtse/Breeze.jl/.runtime/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent
DYNAMICS = [("anelastic", "Anelastic"), ("compressible_explicit", "Compressible explicit"),
            ("compressible_splitexplicit", "Compressible split-explicit")]
GPUS = [1, 2]
VERSIONS = [("before", "Before: Float64 WENO (2225cea)"), ("after", "After: Float32 WENO (5eb296f)")]
SERIES_COLORS = {"before": "#257de0", "after": "#f47230"}
PRIMARY_INK = "#191919"
SECONDARY_INK = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"


def mean(values):
    return sum(values) / len(values)


def summarize(runs):
    rows = []
    for dynamics, label in DYNAMICS:
        for gpus in GPUS:
            row = dict(dynamics=dynamics, label=label, gpus=gpus)
            for version, _ in VERSIONS:
                selected = [r for r in runs if r["state"] == "COMPLETE" and r["dynamics"] == dynamics
                            and r["gpus"] == gpus and r["version"] == version]
                if not selected:
                    break
                times = [r["seconds_per_step"] for r in selected]
                memory = [max(r["peak_memory_mib_per_rank"]) for r in selected]
                row[f"{version}_runs"] = len(selected)
                row[f"{version}_seconds_per_step"] = mean(times)
                row[f"{version}_spread_percent"] = 100 * (max(times) - min(times)) / mean(times)
                row[f"{version}_peak_memory_mib"] = max(memory)
                row[f"{version}_max_abs_w"] = selected[0]["max_abs_w"]
            else:
                before, after = row["before_seconds_per_step"], row["after_seconds_per_step"]
                row["change_percent"] = 100 * (after - before) / before
                row["speedup"] = before / after
                row["memory_change_mib"] = row["after_peak_memory_mib"] - row["before_peak_memory_mib"]
                rows.append(row)
    for row in rows:
        if row["gpus"] == 2:
            one = next((r for r in rows if r["dynamics"] == row["dynamics"] and r["gpus"] == 1), None)
            for version, _ in VERSIONS:
                if one:
                    row[f"{version}_weak_efficiency_percent"] = (
                        100 * one[f"{version}_seconds_per_step"] / row[f"{version}_seconds_per_step"])
    return rows


def write_tables(rows):
    columns = ["dynamics", "gpus", "before_runs", "after_runs", "before_seconds_per_step",
               "after_seconds_per_step", "change_percent", "speedup", "before_spread_percent",
               "after_spread_percent", "before_peak_memory_mib", "after_peak_memory_mib", "memory_change_mib",
               "before_weak_efficiency_percent", "after_weak_efficiency_percent", "before_max_abs_w",
               "after_max_abs_w"]
    with open(RESULTS / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = ["| Dynamics | GPUs | Before s/step | After s/step | Change | Speedup | Run-to-run spread (before / after) "
             "| Peak MiB per rank (before → after) | Weak efficiency 1→2 GPUs (before → after) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        efficiency = ""
        if "before_weak_efficiency_percent" in row:
            efficiency = (f"{row['before_weak_efficiency_percent']:.1f}% → "
                          f"{row['after_weak_efficiency_percent']:.1f}%")
        lines.append(f"| {row['label']} | {row['gpus']} | {row['before_seconds_per_step']:.4f} "
                     f"| {row['after_seconds_per_step']:.4f} | {row['change_percent']:+.1f}% "
                     f"| {row['speedup']:.3f}× | {row['before_spread_percent']:.1f}% / "
                     f"{row['after_spread_percent']:.1f}% | {row['before_peak_memory_mib']:,} → "
                     f"{row['after_peak_memory_mib']:,} | {efficiency} |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")


def style(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(BASELINE)
    axis.tick_params(colors=SECONDARY_INK, length=0)
    axis.yaxis.grid(True, color=GRIDLINE, linewidth=0.8)
    axis.set_axisbelow(True)


def plot(rows):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    labels = [row["label"].replace("Compressible ", "Compressible\n") + f"\n{row['gpus']} GPU"
              + ("s" if row["gpus"] > 1 else "") for row in rows]
    positions = range(len(rows))
    width = 0.38
    panels = [("seconds_per_step", "Seconds per time step (mean of repetitions)", "{:.3f}"),
              ("peak_memory_mib", "Peak GPU memory per rank (GiB)", "{:.1f}")]
    for axis, (key, title, number) in zip(axes, panels):
        scale = 1 / 1024 if key == "peak_memory_mib" else 1
        tops = []
        for offset, (version, legend) in zip((-width / 2, width / 2), VERSIONS):
            values = [row[f"{version}_{key}"] * scale for row in rows]
            tops.append(values)
            axis.bar([p + offset for p in positions], values, width=width - 0.03,
                     color=SERIES_COLORS[version], label=legend, edgecolor="white", linewidth=1)
        for p, row, before, after in zip(positions, rows, *tops):
            if key == "seconds_per_step":
                text = f"{row['change_percent']:+.1f}%"
            else:
                change = row["memory_change_mib"]
                text = "unchanged" if change == 0 else f"{change:+,} MiB"
            axis.annotate(text, (p, max(before, after)), xytext=(0, 4), textcoords="offset points",
                          ha="center", va="bottom", color=PRIMARY_INK, fontsize=9)
        axis.set_xticks(list(positions))
        axis.set_xticklabels(labels, fontsize=8.5, color=PRIMARY_INK)
        axis.set_title(title, loc="left", color=PRIMARY_INK, fontsize=11)
        style(axis)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9, labelcolor=PRIMARY_INK)
    figure.suptitle("Breeze CBL on Rondeau A100s: Float64 vs Float32 WENO in a Float32 model "
                    "(512³ cells per GPU, NCCL on 2 GPUs)", x=0.01, ha="left", color=PRIMARY_INK, fontsize=12)
    figure.savefig(RESULTS / "weno_float_type_before_after.png", dpi=150)
    # Reproducible SVG with no trailing whitespace (matplotlib leaves spaces at the ends of path lines)
    svg = RESULTS / "weno_float_type_before_after.svg"
    with plt.rc_context({"svg.hashsalt": "breeze-weno-float-type", "svg.fonttype": "none"}):
        figure.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()).rstrip() + "\n")


def main():
    runs = json.loads((RESULTS / "runs.json").read_text())
    rows = summarize(runs)
    write_tables(rows)
    if rows:
        plot(rows)
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
