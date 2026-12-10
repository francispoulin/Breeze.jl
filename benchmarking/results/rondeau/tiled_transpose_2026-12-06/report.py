#!/usr/bin/env python3
"""Summarize the tiled-transpose campaign: kernel, pressure solve and time step speedups.

Reads kernel/permutedims_summary.csv and measurements.csv; writes summary.csv, summary.md,
tiled_transpose_speedups.png/.svg (before and after) and tiled_transpose_breakdown.png/.svg (the time
step split into pressure solves and the rest, weak-scaling efficiency, and the saving per solve of
each run against the kernel's prediction). Values are means over the repetitions of each case,
except the per-run savings.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

RESULTS = Path(__file__).resolve().parent
BEFORE_COLOR, AFTER_COLOR, COPY_COLOR = "#257de0", "#f47230", "#00b894"
REST_COLOR, SAVING_COLOR = "#c4c4c4", "#4d4d4d"
PRIMARY_INK, SECONDARY_INK, GRIDLINE, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BAR = dict(edgecolor="white", linewidth=2)  # 2 px surface gap between adjacent bars and segments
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


def read_repetitions():
    """(dynamics, gpus) -> {repetition: {version: pressure-solve mean ms}} of the completed runs."""
    runs = {}
    with (RESULTS / "measurements.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["state"] == "COMPLETE":
                case = runs.setdefault((row["dynamics"], int(row["gpus"])), {})
                case.setdefault(int(row["repetition"]), {})[row["version"]] = float(row["pressure_solve_mean_ms"])
    return runs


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


def grouped_positions(rows):
    """Bar-group centres for rows sorted by model, then GPU count, with a gap between models."""
    models = list(dict.fromkeys(row["dynamics"] for row in rows))
    positions = [index + 0.6 * models.index(row["dynamics"]) for index, row in enumerate(rows)]
    labels = [f"{row['gpus']} GPU{'s' if row['gpus'] > 1 else ''}" for row in rows]
    return positions, labels, models


def label_models(axis, positions, rows, models):
    """GPU counts label the ticks; each model's name sits once under its group."""
    for model in models:
        centre = mean([x for x, row in zip(positions, rows) if row["dynamics"] == model])
        axis.text(centre, -0.10, DYNAMICS_NAMES[model], transform=blended_transform_factory(axis.transData, axis.transAxes),
                  ha="center", va="top", color=PRIMARY_INK, fontsize=10)


def save(figure, name):
    saving = dict(facecolor="white", bbox_inches="tight", pad_inches=0.15)  # keep the model names below the axes
    figure.savefig(RESULTS / f"{name}.png", dpi=180, **saving)
    # Reproducible SVG with no trailing whitespace (matplotlib leaves spaces at the ends of path lines)
    svg = RESULTS / f"{name}.svg"
    with plt.rc_context({"svg.hashsalt": "breeze-tiled-transpose", "svg.fonttype": "none"}):
        figure.savefig(svg, metadata={"Date": None}, **saving)
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()).rstrip() + "\n")


def plot(kernel, rows):
    figure, axes = plt.subplots(1, 3, figsize=(18, 4.4), gridspec_kw=dict(width_ratios=[0.9, 2.0, 2.0]))
    bar = BAR

    names = ["permutedims!", "batched_transpose!", "copyto!"]
    values = [kernel[(name, "Complex{Float32}")] for name in names]
    bars = axes[0].bar(range(3), values, color=[BEFORE_COLOR, AFTER_COLOR, COPY_COLOR], width=0.7, **bar)
    for b, value in zip(bars, values):
        bar_label(axes[0], b, f"{value:.2f}")
    axes[0].set_xticks(range(3), ["permutedims!\n(before)", "batched_\ntranspose!\n(after)", "copyto!\n(no transpose)"])
    style(axes[0], "Transpose, one call\n(ComplexF32, 512³)", "ms")

    positions, labels, models = grouped_positions(rows)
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
        label_models(axis, positions, rows, models)
        axis.set_ylim(0, 1.18 * max(before))
        style(axis, title, "ms")
    axes[1].legend(frameon=False, labelcolor=SECONDARY_INK, loc="upper left")
    figure.suptitle("Tiled y-pencil transpose in the pressure solver, A100-SXM4-40GB (Rondeau), Float32",
                    color=PRIMARY_INK, fontsize=12, x=0.01, ha="left")
    figure.tight_layout()
    save(figure, "tiled_transpose_speedups")


def segment_label(axis, x, y, text):
    axis.text(x, y, text, ha="center", va="center", color=PRIMARY_INK, fontsize=8)


def plot_breakdown(rows, repetitions, transpose_saving):
    figure, axes = plt.subplots(1, 3, figsize=(18, 4.6), gridspec_kw=dict(width_ratios=[2.2, 1.25, 1.9]))
    positions, labels, models = grouped_positions(rows)
    width = 0.38

    # Time step = 3 pressure solves + the rest. The solves were timed separately (50 calls after the
    # timed steps), so the rest is the step time minus 3 x that mean.
    axis = axes[0]
    for offset, version, color in ((-width / 2, "before", BEFORE_COLOR), (width / 2, "after", AFTER_COLOR)):
        xs = [p + offset for p in positions]
        solves = [SOLVES_PER_STEP * row[f"{version}_solve_ms"] for row in rows]
        rests = [row[f"{version}_step_ms"] - solve for row, solve in zip(rows, solves)]
        name = "Before: 3 pressure solves (permutedims!)" if version == "before" else "After: 3 pressure solves (batched_transpose!)"
        axis.bar(xs, solves, width, color=color, label=name, **BAR)
        axis.bar(xs, rests, width, bottom=solves, color=REST_COLOR,
                 label="Rest of the step (step − 3 solves)" if version == "before" else None, **BAR)
        for x, solve, rest in zip(xs, solves, rests):
            segment_label(axis, x, solve / 2, f"{solve:.0f}")
            segment_label(axis, x, solve + rest / 2, f"{rest:.0f}")
    axis.set_xticks(positions, labels)
    label_models(axis, positions, rows, models)
    axis.set_ylim(0, 1.32 * max(row["before_step_ms"] for row in rows))
    style(axis, "Time step: 3 pressure solves + the rest\n(left bar before, right bar after; ms)", "ms")
    handles, names = axis.get_legend_handles_labels()  # plotted before, rest, after: list before, after, rest
    axis.legend([handles[i] for i in (0, 2, 1)], [names[i] for i in (0, 2, 1)], frameon=False,
                labelcolor=SECONDARY_INK, loc="upper right", fontsize=9)

    # Weak scaling: 512^3 cells per GPU, so ideal is the 1-GPU step time at every GPU count.
    axis = axes[1]
    one_gpu = {(row["dynamics"], version): row[f"{version}_step_ms"] for row in rows if row["gpus"] == 1
               for version in ("before", "after")}
    multi = [row for row in rows if row["gpus"] > 1]
    multi_positions, multi_labels, _ = grouped_positions(multi)
    for offset, version, color in ((-width / 2, "before", BEFORE_COLOR), (width / 2, "after", AFTER_COLOR)):
        efficiency = [100 * one_gpu[(row["dynamics"], version)] / row[f"{version}_step_ms"] for row in multi]
        bars = axis.bar([p + offset for p in multi_positions], efficiency, width, color=color, **BAR)
        for b, value in zip(bars, efficiency):
            bar_label(axis, b, f"{value:.0f}%")
    axis.set_xticks(multi_positions, multi_labels)
    label_models(axis, multi_positions, multi, models)
    axis.set_ylim(0, 100)
    style(axis, "Weak-scaling efficiency\n(1-GPU step time / N-GPU step time)", "%")

    # Saving per pressure solve of each run (before and after of the same repetition), against
    # transposes per solve x the kernel's saving per transpose.
    axis = axes[2]
    for x, row in zip(positions, rows):
        expected = transposes_per_solve(row["gpus"]) * transpose_saving
        axis.plot([x - 0.32, x + 0.32], [expected] * 2, color=SECONDARY_INK, linestyle="--", linewidth=1.5,
                  label="Predicted: transposes per solve × kernel saving" if x == positions[0] else None)
        runs = repetitions[(row["dynamics"], row["gpus"])]
        savings = [runs[r]["before"] - runs[r]["after"] for r in sorted(runs)]
        axis.plot([x - 0.1 + 0.2 * i / max(1, len(savings) - 1) for i in range(len(savings))], savings, "o",
                  color=SAVING_COLOR, markersize=6, markeredgecolor="white", markeredgewidth=1.5, linestyle="none",
                  label="Measured, one run each" if x == positions[0] else None)
        axis.annotate(f"{mean(savings):.1f}", (x, max(max(savings), expected)), xytext=(0, 7), textcoords="offset points",
                      ha="center", va="bottom", color=PRIMARY_INK, fontsize=8)
    axis.set_xticks(positions, labels)
    label_models(axis, positions, rows, models)
    axis.set_ylim(-1.5, 26)
    style(axis, "Saving per pressure solve, each run\n(label: mean of the runs; ms)", "ms saved")
    axis.legend(frameon=False, labelcolor=SECONDARY_INK, loc="upper left", fontsize=9)

    figure.suptitle("Where the tiled transpose saves time, A100-SXM4-40GB (Rondeau), Float32, 512³ cells per GPU",
                    color=PRIMARY_INK, fontsize=12, x=0.01, ha="left")
    figure.tight_layout()
    save(figure, "tiled_transpose_breakdown")


def main():
    kernel = read_kernel()
    transpose_saving = kernel[("permutedims!", "Complex{Float32}")] - kernel[("batched_transpose!", "Complex{Float32}")]
    rows = summarize(read_cases(), transpose_saving)
    write_tables(kernel, rows)
    plot(kernel, rows)
    plot_breakdown(rows, read_repetitions(), transpose_saving)
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
