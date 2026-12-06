"""Plot per-call permutedims! times written by permutedims_benchmark.jl.

Usage:
    python3 plot_permutedims_benchmark.py <output.png> <label>=<run directory> [<label>=<run directory> ...]

Draws one panel per element type and one line per run and implementation, in the order given.
Runs written before permutedims_benchmark.jl had an `implementation` column timed
permutedims! only. With one run, lines are named by implementation alone and also
labeled directly with their mean.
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
    """Return {element_type: {implementation: [(call, milliseconds), ...]}}."""
    times = {}
    with (Path(run_directory) / "permutedims_times.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            implementation = row.get("implementation", "permutedims!")
            times.setdefault(row["element_type"], {}).setdefault(implementation, []).append(
                (int(row["call"]), float(row["milliseconds"])))
    return times


def main():
    output = Path(sys.argv[1])
    runs = [argument.split("=", 1) for argument in sys.argv[2:]]
    times = {label: read_times(directory) for label, directory in runs}
    element_types = list(next(iter(times.values())))

    # One series per run and implementation, colored in that fixed order.
    series = []
    single_implementation = all(len(times[label][element_types[0]]) == 1 for label, _ in runs)
    for label, _ in runs:
        for implementation in times[label][element_types[0]]:
            if len(runs) == 1:
                name = implementation
            elif single_implementation:
                name = label
            else:
                name = f"{label}, {implementation}"
            series.append((name, label, implementation))
    if len(series) > len(SERIES_COLORS):
        raise SystemExit(f"{len(series)} series but only {len(SERIES_COLORS)} colors")
    implementations = {implementation for _, _, implementation in series}
    direct_labels = len(runs) == 1

    slowest = max(t for run in times.values() for by_implementation in run.values()
                  for rows in by_implementation.values() for _, t in rows)
    top = 1.08 * slowest

    figure, axes = plt.subplots(1, len(element_types), figsize=(5.2 * len(element_types), 3.8),
                                sharex=True, sharey=True)
    for axis, element_type in zip(axes, element_types):
        means = []
        for (name, label, implementation), color in zip(series, SERIES_COLORS):
            calls, milliseconds = zip(*times[label][element_type][implementation])
            axis.plot(calls, milliseconds, color=color, linewidth=2, label=name,
                      solid_capstyle="round")
            means.append((sum(milliseconds) / len(milliseconds), name))
        if direct_labels:
            # Label each line just above it with its mean, stacking labels of lines that
            # nearly coincide so the text never overlaps.
            label_heights = []
            for mean, name in sorted(means):
                height = mean + 0.03 * top
                if label_heights and height - label_heights[-1] < 0.07 * top:
                    height = label_heights[-1] + 0.07 * top
                label_heights.append(height)
                axis.text(max(calls), height, f"{name} mean {mean:.2f} ms", ha="right",
                          va="bottom", color=PRIMARY_INK, fontsize=8)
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
    axes[0].set_ylim(0, top)
    axes[0].set_ylabel("GPU time per call (ms)", color=SECONDARY_INK)
    axes[0].legend(frameon=False, labelcolor=SECONDARY_INK,
                   loc="center right" if direct_labels else "lower right")
    title = ("permutedims!(B, A, (2, 1, 3))" if implementations == {"permutedims!"}
             else "Transpose B[j, i, k] = A[i, j, k]")
    figure.suptitle(f"{title} on 512³ arrays, A100-SXM4-40GB (Rondeau)",
                    color=PRIMARY_INK, fontsize=12, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(output, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
