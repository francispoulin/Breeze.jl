#!/usr/bin/env python3
"""Summarize the tiled-transpose campaign: kernel, pressure solve and time step speedups.

Reads kernel/permutedims_summary.csv and measurements.csv; writes summary.csv, summary.md and
tiled_transpose_speedups.png/.svg. Values are means over the repetitions of each case.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

RESULTS = Path(__file__).resolve().parent
BEFORE_COLOR, AFTER_COLOR, COPY_COLOR = "#257de0", "#f47230", "#00b894"
PRIMARY_INK, SECONDARY_INK, GRIDLINE, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DYNAMICS_NAMES = {"anelastic": "Anelastic", "oceananigans_nonhydrostatic": "Nonhydrostatic"}
SOLVES_PER_STEP = 3  # one per RK3 stage


def transposes_per_solve(gpus):
    # Only GPU transforms along y alone (dims == [2]) transpose. The distributed solvers transform
    # one dimension per pencil, so the forward and backward y-FFTs make 2 transposes each. On one
    # GPU, both solvers batch the periodic x and y FFTs into one plan and never transpose.
    return 0 if gpus == 1 else 4


def mean(values):
    return sum(values) / len(values)


def spread(values):
    return (max(values) - min(values)) / mean(values)


def read_kernel():
    with (RESULTS / "kernel" / "permutedims_summary.csv").open(newline="") as stream:
        return {(row["implementation"], row["element_type"]): float(row["mean_ms"]) for row in csv.DictReader(stream)}


def read_cases():
    cases = {}
    with (RESULTS / "measurements.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["state"] != "COMPLETE":
                continue
            case = cases.setdefault((row["dynamics"], int(row["gpus"])), {"before": [], "after": []})
            case[row["version"]].append((1000 * float(row["seconds_per_step"]), float(row["pressure_solve_mean_ms"])))
    return cases


def summarize(cases, transpose_saving):
    rows = []
    for (dynamics, gpus), case in sorted(cases.items(), key=lambda item: (item[0][0], item[0][1])):
        before_step, before_solve = zip(*case["before"])
        after_step, after_solve = zip(*case["after"])
        rows.append(dict(
            dynamics=dynamics, gpus=gpus, repetitions=f"{len(before_step)}/{len(after_step)}",
            before_solve_ms=mean(before_solve), after_solve_ms=mean(after_solve),
            solve_saved_ms=mean(before_solve) - mean(after_solve),
            solve_speedup=mean(before_solve) / mean(after_solve),
            solve_spread_before=spread(before_solve), solve_spread_after=spread(after_solve),
            before_step_ms=mean(before_step), after_step_ms=mean(after_step),
            step_saved_ms=mean(before_step) - mean(after_step),
            step_speedup=mean(before_step) / mean(after_step),
            step_spread_before=spread(before_step), step_spread_after=spread(after_step),
            transposes_per_solve=transposes_per_solve(gpus),
            expected_solve_saved_ms=transposes_per_solve(gpus) * transpose_saving,
            expected_step_saved_ms=SOLVES_PER_STEP * transposes_per_solve(gpus) * transpose_saving))
    return rows


def write_tables(kernel, rows):
    with (RESULTS / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.6g}" if isinstance(value, float) else value for key, value in row.items()})

    lines = ["## Transpose kernel, one call on 512³ arrays (mean of 100 calls)", "",
             "| Element type | `permutedims!` ms | `batched_transpose!` ms | `copyto!` ms | Speedup | Tiled / copy |",
             "|---|---|---|---|---|---|"]
    for element_type in ("Complex{Float32}", "Complex{Float64}"):
        old, new, copy = (kernel[(name, element_type)] for name in ("permutedims!", "batched_transpose!", "copyto!"))
        lines.append(f"| {element_type.replace('Complex{Float', 'ComplexF').replace('}', '')} | {old:.3f} | {new:.3f} | "
                     f"{copy:.3f} | {old / new:.2f}× | {new / copy:.3f} |")
    lines += ["", "## Pressure solve (mean of 50 solves per run)", "",
              "| Model | GPUs | Transposes per solve | Before ms | After ms | Saved ms | Expected saving ms | Speedup | Run-to-run spread (before / after) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {DYNAMICS_NAMES[row['dynamics']]} | {row['gpus']} | {row['transposes_per_solve']} | {row['before_solve_ms']:.2f} | "
                     f"{row['after_solve_ms']:.2f} | {row['solve_saved_ms']:.2f} | {row['expected_solve_saved_ms']:.2f} | "
                     f"{row['solve_speedup']:.3f}× | {100 * row['solve_spread_before']:.1f}% / "
                     f"{100 * row['solve_spread_after']:.1f}% |")
    lines += ["", "## Time step (100 timed steps per run)", "",
              "| Model | GPUs | Transposes per step | Before ms | After ms | Saved ms | Expected saving ms | Speedup | Run-to-run spread (before / after) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {DYNAMICS_NAMES[row['dynamics']]} | {row['gpus']} | {SOLVES_PER_STEP * row['transposes_per_solve']} | {row['before_step_ms']:.1f} | "
                     f"{row['after_step_ms']:.1f} | {row['step_saved_ms']:.1f} | {row['expected_step_saved_ms']:.1f} | "
                     f"{row['step_speedup']:.3f}× | {100 * row['step_spread_before']:.1f}% / "
                     f"{100 * row['step_spread_after']:.1f}% |")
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


def bar_label(axis, bar, text):
    axis.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3),
                  textcoords="offset points", ha="center", va="bottom", color=PRIMARY_INK, fontsize=8)


def plot(kernel, rows):
    figure, axes = plt.subplots(1, 3, figsize=(18, 4.4), gridspec_kw=dict(width_ratios=[0.9, 2.0, 2.0]))
    bar = dict(edgecolor="white", linewidth=2)  # 2 px surface gap between adjacent bars

    names = ["permutedims!", "batched_transpose!", "copyto!"]
    values = [kernel[(name, "Complex{Float32}")] for name in names]
    bars = axes[0].bar(range(3), values, color=[BEFORE_COLOR, AFTER_COLOR, COPY_COLOR], width=0.7, **bar)
    for b, value in zip(bars, values):
        bar_label(axes[0], b, f"{value:.2f}")
    axes[0].set_xticks(range(3), ["permutedims!\n(before)", "batched_\ntranspose!\n(after)", "copyto!\n(no transpose)"])
    style(axes[0], "Transpose, one call\n(ComplexF32, 512³)", "ms")

    # Bars grouped by model (rows are sorted by dynamics, then GPU count), with a gap between models;
    # GPU counts label the ticks and each model's name sits once under its group.
    models = list(dict.fromkeys(row["dynamics"] for row in rows))
    positions = [index + 0.6 * models.index(row["dynamics"]) for index, row in enumerate(rows)]
    labels = [f"{row['gpus']} GPU{'s' if row['gpus'] > 1 else ''}" for row in rows]
    width = 0.38
    for axis, key, title in ((axes[1], "solve", "Pressure solve, one call\n(transposes: none on 1 GPU, 4 per rank on 2 and 4)"),
                             (axes[2], "step", "Time step\n(3 pressure solves)")):
        before = [row[f"before_{key}_ms"] for row in rows]
        after = [row[f"after_{key}_ms"] for row in rows]
        before_bars = axis.bar([p - width / 2 for p in positions], before, width, color=BEFORE_COLOR,
                               label="Before: permutedims!", **bar)
        after_bars = axis.bar([p + width / 2 for p in positions], after, width, color=AFTER_COLOR,
                              label="After: batched_transpose!", **bar)
        for b, value in zip(before_bars, before):
            bar_label(axis, b, f"{value:.1f}")
        for b, value, row in zip(after_bars, after, rows):
            bar_label(axis, b, f"{value:.1f}\n{row[f'{key}_speedup']:.2f}×")
        axis.set_xticks(positions, labels)
        for model in models:
            centre = mean([x for x, row in zip(positions, rows) if row["dynamics"] == model])
            axis.text(centre, -0.10, DYNAMICS_NAMES[model], transform=blended_transform_factory(axis.transData, axis.transAxes),
                      ha="center", va="top", color=PRIMARY_INK, fontsize=10)
        axis.set_ylim(0, 1.18 * max(before))
        style(axis, title, "ms")
    axes[1].legend(frameon=False, labelcolor=SECONDARY_INK, loc="upper left")
    figure.suptitle("Tiled y-pencil transpose in the pressure solver, A100-SXM4-40GB (Rondeau), Float32",
                    color=PRIMARY_INK, fontsize=12, x=0.01, ha="left")
    figure.tight_layout()
    saving = dict(facecolor="white", bbox_inches="tight", pad_inches=0.15)  # keep the model names below the axes
    figure.savefig(RESULTS / "tiled_transpose_speedups.png", dpi=180, **saving)
    # Reproducible SVG with no trailing whitespace (matplotlib leaves spaces at the ends of path lines)
    svg = RESULTS / "tiled_transpose_speedups.svg"
    with plt.rc_context({"svg.hashsalt": "breeze-tiled-transpose", "svg.fonttype": "none"}):
        figure.savefig(svg, metadata={"Date": None}, **saving)
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()).rstrip() + "\n")


def main():
    kernel = read_kernel()
    transpose_saving = kernel[("permutedims!", "Complex{Float32}")] - kernel[("batched_transpose!", "Complex{Float32}")]
    rows = summarize(read_cases(), transpose_saving)
    write_tables(kernel, rows)
    plot(kernel, rows)
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
