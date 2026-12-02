"""Plot per-call permutedims! times written by permutedims_benchmark.jl.

Usage:
    python3 plot_permutedims_benchmark.py <output.png> <label>=<run directory> [<label>=<run directory> ...]

Draws one panel per element type and one line per run, in the order given.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
PRIMARY_INK = "#191919"
SECONDARY_INK = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"


def read_times(run_directory):
    times = {}
    with (Path(run_directory) / "permutedims_times.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            times.setdefault(row["element_type"], []).append(
                (int(row["call"]), float(row["milliseconds"])))
    return times


def main():
    output = Path(sys.argv[1])
    runs = [argument.split("=", 1) for argument in sys.argv[2:]]
    times = {label: read_times(directory) for label, directory in runs}
    element_types = list(next(iter(times.values())))

    figure, axes = plt.subplots(1, len(element_types), figsize=(5.2 * len(element_types), 3.8),
                                sharex=True, sharey=True)
    for axis, element_type in zip(axes, element_types):
        for (label, _), color in zip(runs, SERIES_COLORS):
            calls, milliseconds = zip(*times[label][element_type])
            axis.plot(calls, milliseconds, color=color, linewidth=2, label=label,
                      solid_capstyle="round")
        axis.set_title(element_type.replace("Complex{", "Complex").replace("}", ""),
                       color=PRIMARY_INK, fontsize=11, loc="left")
        axis.set_xlim(1, max(calls))
        axis.set_xlabel("Timed call", color=SECONDARY_INK)
        axis.grid(axis="y", color=GRIDLINE, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(BASELINE)
        axis.tick_params(colors=SECONDARY_INK, length=0)
    slowest = max(t for run in times.values() for rows in run.values() for _, t in rows)
    axes[0].set_ylim(0, 1.08 * slowest)
    axes[0].set_ylabel("GPU time per call (ms)", color=SECONDARY_INK)
    axes[0].legend(frameon=False, labelcolor=SECONDARY_INK, loc="lower right")
    figure.suptitle("permutedims!(B, A, (2, 1, 3)) on 512³ arrays, A100-SXM4-40GB (Rondeau)",
                    color=PRIMARY_INK, fontsize=12, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(output, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
