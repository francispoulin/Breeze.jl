#!/usr/bin/env python3
"""Summarize the before weak-scaling campaign: time step and pressure solve on 1, 2 and 4 GPUs.

Reads measurements.csv here and, for comparison, the "before" runs of
../tiled_transpose_2026-12-06/measurements.csv (2 and 4 GPUs; its 1-GPU runs used the serial
solver, which never transposes, so they are not compared). Writes summary.csv, summary.md and
before_weak_scaling.png/.svg. Values are means over the repetitions of each case; weak-scaling
efficiency is the 1-GPU time over the N-GPU time. The figure splits each step into its pressure solves
and the rest (see plot_weak_scaling). GPU counts with no completed run are left out.

The functions read_runs, serial_step_ms, save and plot_weak_scaling are reused by
../tiled_weak_scaling_2026-12-11/report.py.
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
# One pressure solve per RK3 stage: the Nsight captures show 12 transposes per step, 4 per solve.
SOLVES_PER_STEP = 3
SOLVE_COLOR, REST_COLOR = SERIES_COLORS[0], "#c4c4c4"  # the rest of the step is context, in neutral grey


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


def save(figure, name):
    """Write name.png and a reproducible name.svg with no trailing whitespace to RESULTS, with the
    save() of ../tiled_transpose_2026-12-06/report.py."""
    specification = importlib.util.spec_from_file_location("tiled_report", EARLIER.parent / "report.py")
    tiled_report = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(tiled_report)
    tiled_report.RESULTS = RESULTS
    tiled_report.save(figure, name)
    plt.close(figure)


def gpu_label(gpus):
    return "1 GPU (1×1 distributed)" if gpus == 1 else f"{gpus} GPUs"


def serial_step_ms(path, versions):
    """dynamics -> mean time per step (ms) over the completed 1-GPU runs of versions in path, which used
    the serial solver: it transforms x and y together and never transposes."""
    steps = {}
    for (_, dynamics, gpus), case in read_runs(path, versions).items():
        if gpus == 1:
            steps.setdefault(dynamics, []).extend(case["step"])
    return {dynamics: mean(values) for dynamics, values in steps.items()}


def plot_weak_scaling(runs, versions, labels, name, title, serial=None):
    """Time per step as one horizontal bar per case, split into the pressure solves (SOLVES_PER_STEP times
    the mean over the runs of each run's median standalone solve) and the rest of the step (the mean step
    time minus those solves). One panel per model, one block of rows per version (headed by its label
    when there is more than one), the step time at each bar end and the weak-scaling efficiency, the
    1-GPU (1×1 distributed) step time over the N-GPU step time, in a column on the right. serial, if
    given, maps each model to the serial solver's 1-GPU step time, drawn as a black line."""
    dynamics_list = [d for d in DYNAMICS_NAMES if any(key[1] == d for key in runs)]
    gpu_counts = sorted({key[2] for key in runs})
    headed = len(versions) > 1
    rows, headers, y = [], [], 0.0
    for version in versions:
        if headed:
            headers.append((y, version))
            y += 1
        for gpus in gpu_counts:
            rows.append((y, version, gpus))
            y += 1
        y += 0.5
    bottom_row = y - 1.5

    # Sizes in inches: rows of 0.3, the panels' width, and the space for the efficiency column
    row_height, panel_width, column_width, gap = 0.3, 4.6, 0.7, 0.5
    footnote_lines = 4 if serial else 3
    top, base, left, margin = 1.05, 0.5 + 0.17 * footnote_lines, 1.75, 0.15
    width = left + len(dynamics_list) * (panel_width + column_width) + (len(dynamics_list) - 1) * gap + 0.1
    height = top + base + row_height * (bottom_row + 2)
    figure, axes = plt.subplots(1, len(dynamics_list), figsize=(width, height), sharex=True, sharey=True,
                                squeeze=False)
    figure.subplots_adjust(left=left / width, right=1 - (column_width + 0.1) / width, top=1 - top / height,
                           bottom=base / height, wspace=(column_width + gap) / panel_width)
    longest = max(mean(case["step"]) for case in runs.values())
    for axis, dynamics in zip(axes[0], dynamics_list):
        for y, version, gpus in rows:
            case = runs.get((version, dynamics, gpus))
            if case is None:
                continue
            step = mean(case["step"])
            solves = SOLVES_PER_STEP * mean(case["solve_median"])
            axis.barh(y, solves, 0.7, color=SOLVE_COLOR, edgecolor="white", linewidth=1.5)
            axis.barh(y, step - solves, 0.7, left=solves, color=REST_COLOR, edgecolor="white", linewidth=1.5)
            axis.annotate(f"{step:.0f} ms", (step, y), xytext=(5, 0), textcoords="offset points", va="center",
                          color=PRIMARY_INK, fontsize=9)
            one = runs.get((version, dynamics, 1))
            efficiency = "—" if gpus == 1 else f"{100 * mean(one['step']) / step:.0f}%" if one else ""
            axis.text(1 + column_width / panel_width, y, efficiency, transform=axis.get_yaxis_transform(),
                      ha="right", va="center", color=PRIMARY_INK, fontsize=9)
        if serial and dynamics in serial:
            for version in versions:  # one segment per block, clear of the block headers
                block = [y for y, row_version, _ in rows if row_version == version]
                axis.vlines(serial[dynamics], min(block) - 0.45, max(block) + 0.45, color=PRIMARY_INK,
                            linewidth=1.2, zorder=3)
            axis.annotate(f"1 GPU, serial solver: {serial[dynamics]:.0f} ms", (serial[dynamics], -1), xytext=(-4, 0),
                          textcoords="offset points", ha="right", va="center", color=PRIMARY_INK, fontsize=8.5)
        for y, version in headers:
            axis.text(0, y, labels[version], ha="left", va="center", color=PRIMARY_INK, fontsize=9.5,
                      fontweight="bold")
        axis.text(1 + column_width / panel_width, -1, "Efficiency", transform=axis.get_yaxis_transform(),
                  ha="right", va="center", color=SECONDARY_INK, fontsize=9)
        axis.set_title(DYNAMICS_NAMES[dynamics], color=PRIMARY_INK, fontsize=11, loc="left")
        axis.set_xlabel("Time per step (ms)", color=SECONDARY_INK)
        axis.grid(axis="x", color=GRIDLINE, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(BASELINE)
        axis.tick_params(colors=SECONDARY_INK, length=0)
    axes[0][0].set_yticks([y for y, _, _ in rows], [gpu_label(gpus) for _, _, gpus in rows])
    axes[0][0].set_ylim(bottom_row + 0.6, -1.6)  # first row on top, room for the column header
    axes[0][0].set_xlim(0, 1.12 * longest)

    figure.text(margin / width, 1 - 0.3 / height, title, color=PRIMARY_INK, fontsize=12, ha="left", va="center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SOLVE_COLOR), plt.Rectangle((0, 0), 1, 1, color=REST_COLOR)]
    figure.legend(handles, [f"{SOLVES_PER_STEP} pressure solves (one per RK3 stage)", "Rest of the step"],
                  loc="center left", bbox_to_anchor=(margin / width - 0.005, 1 - 0.62 / height), ncol=2,
                  frameon=False, labelcolor=PRIMARY_INK, fontsize=9, handlelength=1.2)
    figure.text(margin / width, 0.15 / height,
                f"512³ cells per GPU, Float32, NCCL. Step: mean of the runs. Pressure solves: {SOLVES_PER_STEP} × the "
                "median solve, timed on its own.\n1 GPU (1×1 distributed): the distributed solver on one GPU, which "
                "transposes like 2 and 4 GPUs; it is the efficiency baseline."
                + ("\nBlack line: the serial solver on 1 GPU (2026-12-06 runs), which never transposes and is "
                   "faster than the 1×1 distributed solver." if serial else "") +
                "\nEfficiency: 1-GPU (1×1) step time ÷ N-GPU step time, so 100% means adding GPUs (and cells) costs "
                "no time.",
                color=SECONDARY_INK, fontsize=8, ha="left", va="bottom")
    save(figure, name)


def main():
    runs = read_runs(RESULTS / "measurements.csv")
    earlier = read_runs(EARLIER, versions={"before"})
    rows = summarize(runs, earlier)
    write_tables(rows)
    plot_weak_scaling(runs, ["before"], {"before": "Oceananigans 0.117.2 (permutedims!)"}, "before_weak_scaling",
                      "Before the tiled transpose (permutedims!), Rondeau A100s: "
                      "beyond 1 GPU, the step grows mostly in the pressure solves",
                      serial=serial_step_ms(EARLIER, {"before"}))
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
