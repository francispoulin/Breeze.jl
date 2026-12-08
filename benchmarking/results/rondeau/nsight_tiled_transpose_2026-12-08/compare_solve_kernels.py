"""Before/after table of the pressure-solve kernels in the Nsight captures of run_captures.sh.

Usage: python3 compare_solve_kernels.py

1. Writes captures.json (one entry per capture: reports, SQLite exports, their SHA-256).
2. Runs ../../../distributed/kernel_stage_table.py on it, which attributes every kernel launch
   to its NVTX call site through CUDA launch correlation IDs and writes kernels_per_stage.csv/.md.
3. Writes solve_kernels_before_after.md/.csv: for each layout, every kernel launched inside the
   pressure solve (call site `solve_for_anelastic_pressure! › solve!` or
   `solve_for_pressure! › solve!`), before and after, in GPU milliseconds per RK3 stage on the
   slowest rank, plus each rank's total kernel time in the whole stage, split into NCCL and
   other kernels. NCCL kernels are timed including the wait for the other rank.
4. Appends a table of each capture's window, read from the SQLite exports: when each rank's
   recording started, its first and last kernel, the GPU time per step inside the capture, and
   its longest NCCL kernel. Each rank's Nsight starts recording when that rank calls
   cudaProfilerStart, and the ranks do not start together; the rank that starts first waits in
   its first NCCL exchange until the other rank begins.
"""

import csv
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

OUT = Path(__file__).resolve().parent
RAW = Path("/u/ajtse/Breeze.jl/.runtime/nsight_tiled_transpose_2026-12-08/raw")
STAGE_TABLE = OUT.parents[2] / "distributed" / "kernel_stage_table.py"
LAYOUTS = ["anelastic_1g", "anelastic_2g", "nonhydrostatic_1g", "nonhydrostatic_2g"]
SOLVE_SITES = ("solve_for_anelastic_pressure! › solve!", "solve_for_pressure! › solve!")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_captures():
    captures = []
    for layout in LAYOUTS:
        for version in ("before", "after"):
            name = f"{version}_{layout}"
            ranks = sorted((RAW / name).glob("rank_*"))
            profiles = [dict(rank=int(r.name.split("_")[1]), report=str(r / "profile.nsys-rep"),
                             sqlite=str(r / "profile.sqlite"), sha256=sha256(r / "profile.nsys-rep"))
                        for r in ranks]
            captures.append(dict(case=name, state="COMPLETE", steps=10, profiles=profiles))
    (OUT / "captures.json").write_text(json.dumps(captures, indent=1) + "\n")


def capture_windows():
    """Markdown lines: each capture's recording window per rank, from the SQLite exports."""
    lines = ["## Capture windows", "",
             "Times in ms from the moment rank 0 started recording (`TARGET_INFO_SESSION_START_TIME`",
             "plus kernel timestamps; the ranks run on one node, so their clocks agree, as the equal",
             "last-kernel times show). \"ms per step\" is first-to-last-kernel span over the 10",
             "captured steps.", "",
             "| Capture | Rank | Recording starts | First kernel | Last kernel ends | ms per step | Longest NCCL kernel ms | It starts at |",
             "|---|---|---|---|---|---|---|---|"]
    for case in json.loads((OUT / "captures.json").read_text()):
        windows = []
        for profile in case["profiles"]:
            db = sqlite3.connect(f"file:{profile['sqlite']}?mode=ro", uri=True)
            start = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
            first, last = db.execute('SELECT MIN(start), MAX("end") FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()
            nccl = db.execute('SELECT k.start, k."end" - k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k '
                              'JOIN StringIds s ON k.shortName = s.id WHERE s.value LIKE \'nccl%\' '
                              'ORDER BY k."end" - k.start DESC LIMIT 1').fetchone()
            db.close()
            windows.append((profile["rank"], start, first, last, nccl))
        origin = windows[0][1]
        for rank, start, first, last, nccl in windows:
            ms = lambda t: f"{(start + t - origin) / 1e6:.1f}"
            longest = (f"{nccl[1] / 1e6:.2f} | {ms(nccl[0])}") if nccl else "no NCCL (1 GPU) | "
            lines.append(f"| `{case['case']}` | {rank} | {ms(0)} | {ms(first)} | {ms(last)} | "
                         f"{(last - first) / 1e6 / case['steps']:.1f} | {longest} |")
    return lines + [""]


def main():
    write_captures()
    subprocess.run([sys.executable, str(STAGE_TABLE), str(OUT / "captures.json")], check=True,
                   cwd=STAGE_TABLE.parent)
    # kernel_stage_table.py writes CRLF rows in no fixed order: use LF (git diff --check) and sort
    stage_csv = OUT / "kernels_per_stage.csv"
    header, *rows = stage_csv.read_text().replace("\r\n", "\n").splitlines()
    stage_csv.write_text("\n".join([header, *sorted(rows)]) + "\n")

    # (case, kernel, call_site) -> [launches per stage, slowest rank's ms per stage]
    rows = defaultdict(lambda: [0.0, 0.0])
    stage_total = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))  # case -> rank -> [other, NCCL] ms per stage
    with open(OUT / "kernels_per_stage.csv", newline="") as stream:
        for row in csv.DictReader(stream):
            milliseconds = float(row["milliseconds_per_stage"])
            stage_total[row["case"]][row["rank"]][row["kernel"].startswith("nccl")] += milliseconds
            if row["call_site"] in SOLVE_SITES:
                entry = rows[(row["case"], row["kernel"])]
                entry[0] = max(entry[0], float(row["launches_per_stage"]))
                entry[1] = max(entry[1], milliseconds)

    lines = ["# Pressure-solve kernels before and after the tiled transpose", "",
             "GPU milliseconds per RK3 stage (one pressure solve per stage), mean over the 30 captured",
             "stages. Kernel rows are the slowest rank. The last rows add up every kernel of the whole",
             "stage on each rank, split into NCCL and other kernels. An NCCL kernel runs until the other",
             "rank joins, so its time includes waiting for that rank; see \"Capture windows\" at the end.",
             "Before: Oceananigans 0.117.2. After: Oceananigans 911dc7c (tiled-transpose branch).",
             "Same Breeze checkout (edda626), arguments and GPUs.",
             "Written by compare_solve_kernels.py from kernels_per_stage.csv.", ""]
    csv_rows = []
    for layout in LAYOUTS:
        before, after = f"before_{layout}", f"after_{layout}"
        kernels = sorted({k for (case, k) in rows if case in (before, after)},
                         key=lambda k: -max(rows[(before, k)][1], rows[(after, k)][1]))
        lines += [f"## {layout}", "",
                  "| Kernel | Launches before | Launches after | Before ms | After ms | Difference ms |",
                  "|---|---|---|---|---|---|"]
        solve = [0.0, 0.0]
        for kernel in kernels:
            b, a = rows[(before, kernel)], rows[(after, kernel)]
            solve[0] += b[1]
            solve[1] += a[1]
            lines.append(f"| `{kernel}` | {b[0]:g} | {a[0]:g} | {b[1]:.3f} | {a[1]:.3f} | {a[1] - b[1]:+.3f} |")
            csv_rows.append(dict(layout=layout, kernel=kernel, launches_before=b[0], launches_after=a[0],
                                 ms_before=round(b[1], 4), ms_after=round(a[1], 4)))
        lines.append(f"| **All pressure-solve kernels** | | | **{solve[0]:.3f}** | **{solve[1]:.3f}** | **{solve[1] - solve[0]:+.3f}** |")
        for rank in sorted(stage_total[before]):
            for index, label in ((0, "Non-NCCL kernels in the whole stage"), (1, "NCCL kernels in the whole stage")):
                b, a = stage_total[before][rank][index], stage_total[after][rank][index]
                if index == 1 and b == a == 0:
                    continue
                lines.append(f"| {label}, rank {rank} | | | {b:.3f} | {a:.3f} | {a - b:+.3f} |")
        lines.append("")
    lines += capture_windows()
    (OUT / "solve_kernels_before_after.md").write_text("\n".join(lines))
    with open(OUT / "solve_kernels_before_after.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
