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
STYLES = {
    "before": dict(label="Before (permutedims!)", color="#526479", linestyle="--", marker="s"),
    "tiled": dict(label="Tiled (batched_transpose!)", color="#006bc4", linestyle="-", marker="o"),
}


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


def plot_efficiency(rows):
    """Compare whole-step weak-scaling efficiency against each version's distributed 1-GPU run."""
    figure, axes = before_report.plt.subplots(1, len(DYNAMICS_NAMES), figsize=(11, 5), sharey=True)
    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.20, top=0.74, wspace=0.11)
    ink, muted = before_report.PRIMARY_INK, before_report.SECONDARY_INK
    for axis, (dynamics, name) in zip(axes, DYNAMICS_NAMES.items()):
        cases = [row for row in rows if row["dynamics"] == dynamics]
        gpus = [row["gpus"] for row in cases]
        for version in VERSIONS:
            efficiency = [row[f"{version}_step_efficiency"] for row in cases]
            style = STYLES[version]
            axis.plot(gpus, efficiency, **style, linewidth=2.3, markersize=7, markeredgecolor="white")
            for count, value in zip(gpus, efficiency):
                if count == 1 or value is None:
                    continue
                above = version == "before"
                axis.annotate(f"{value:.1%}", (count, value), textcoords="offset points",
                              xytext=(17 if above and count == 2 else 0, 9 if above else -9),
                              ha="center", va="bottom" if above else "top", color=style["color"],
                              fontsize=10, fontweight="bold",
                              bbox=dict(facecolor="white", edgecolor="none", pad=0.5))

        axis.set_title(name, fontsize=13, fontweight="bold", color=ink, pad=10)
        axis.set_xlabel("GPUs", color=ink, labelpad=6)
        axis.set_xticks(gpus)
        axis.margins(x=0.09)
        axis.set_ylim(0.65, 1.02)
        axis.yaxis.set_major_formatter("{x:.0%}")
        axis.grid(axis="y", color=before_report.GRIDLINE)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0, pad=6)
        for spine in axis.spines.values():
            spine.set_visible(False)

    axes[0].set_ylabel("Step efficiency", color=ink, labelpad=10)
    figure.suptitle("Weak-scaling efficiency before and after the tiled transpose",
                    fontsize=17, fontweight="bold", color=ink)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.92),
                  ncol=2, frameon=False, handlelength=3, fontsize=11, labelcolor=ink)
    figure.text(0.5, 0.035, "Rondeau A100s  ·  512³ cells per GPU  ·  Float32  ·  NCCL  ·  "
                "Each line uses its own 1-GPU distributed step time as the 100% baseline.",
                ha="center", color=muted, fontsize=9)
    before_report.save(figure, "tiled_weak_scaling")


def main():
    runs = read_runs(BEFORE / "measurements.csv", versions={"before"})
    runs.update(read_runs(RESULTS / "measurements.csv", versions={"tiled"}))
    serial = before_report.serial_step_ms(before_report.EARLIER, {"before", "after"})
    rows = summarize(runs, serial)
    write_tables(rows, serial)
    plot_efficiency(rows)
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
