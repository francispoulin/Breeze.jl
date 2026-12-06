#!/usr/bin/env python3
"""Count FP64 SASS instructions and registers per kernel in the dumps written by dump_sass.jl.

Usage: python3 count_fp64_sass.py <sass directory> <output directory>

<sass directory> holds <version>_<dynamics>/kernels.sass. Writes fp64_sass_summary.csv (one row per
version and dynamics) and fp64_sass_kernels.csv (one row per kernel that has FP64 instructions in
either version, with its before/after FP64 count and register count).

The counts are static: instructions in the compiled kernel, not instructions executed.
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

FP64 = re.compile(r"^\s+(?:@!?P\d\s+)?(D(?:ADD|MUL|FMA|SETP|MNMX)|F2F\.F64\.F32|F2F\.F32\.F64|F2F\.F64\.F64"
                  r"|I2F\.F64[\w.]*|F2I[\w.]*\.F64[\w.]*|MUFU\.(?:RCP|RSQ)64H)\b")
SECTION = re.compile(r"^//-+ \.text\.(\S+) -+$")
REGISTERS = re.compile(r'SHI_REGISTERS=(\d+)')
VERSIONS = ["before", "after"]
DYNAMICS = ["anelastic", "compressible_explicit", "compressible_splitexplicit"]


def kernel_name(mangled):
    """Readable name: the function name from an Itanium-mangled `_Z<length><name>...` symbol."""
    match = re.match(r"_Z(\d+)", mangled)
    if not match:
        return mangled
    start = match.end()
    return mangled[start:start + int(match.group(1))]


def parse(path):
    kernels = {}
    current = None
    for line in path.read_text(errors="replace").splitlines():
        section = SECTION.match(line)
        if section:
            current = section.group(1)
            kernels.setdefault(current, dict(name=kernel_name(current), fp64=Counter(), registers=None))
            continue
        if current is None:
            continue
        registers = REGISTERS.search(line)
        if registers:
            kernels[current]["registers"] = int(registers.group(1))
        instruction = FP64.match(line)
        if instruction:
            kernels[current]["fp64"][instruction.group(1)] += 1
    return kernels


def main():
    sass, output = Path(sys.argv[1]), Path(sys.argv[2])
    parsed = {(version, dynamics): parse(sass / f"{version}_{dynamics}" / "kernels.sass")
              for version in VERSIONS for dynamics in DYNAMICS}

    with open(output / "fp64_sass_summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["version", "dynamics", "kernels", "kernels_with_fp64", "fp64_instructions",
                         "dfma", "dmul", "dadd", "f64_conversions", "other_fp64"])
        for (version, dynamics), kernels in parsed.items():
            total = Counter()
            for kernel in kernels.values():
                total.update(kernel["fp64"])
            conversions = sum(count for op, count in total.items() if op.startswith(("F2F", "I2F", "F2I")))
            named = total["DFMA"] + total["DMUL"] + total["DADD"] + conversions
            writer.writerow([version, dynamics, len(kernels), sum(1 for k in kernels.values() if k["fp64"]),
                             sum(total.values()), total["DFMA"], total["DMUL"], total["DADD"], conversions,
                             sum(total.values()) - named])

    # Kernels are matched across versions by readable name plus their order among same-named kernels,
    # since the mangled symbols differ (they encode the WENO float type).
    with open(output / "fp64_sass_kernels.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["dynamics", "kernel", "instance", "fp64_before", "fp64_after",
                         "registers_before", "registers_after"])
        for dynamics in DYNAMICS:
            sides = {}
            for version in VERSIONS:
                seen = Counter()
                for kernel in parsed[(version, dynamics)].values():
                    seen[kernel["name"]] += 1
                    sides.setdefault((kernel["name"], seen[kernel["name"]]), {})[version] = kernel
            rows = []
            for (name, instance), side in sides.items():
                before, after = side.get("before"), side.get("after")
                fp64_before = sum(before["fp64"].values()) if before else ""
                fp64_after = sum(after["fp64"].values()) if after else ""
                if not (fp64_before or fp64_after):
                    continue
                rows.append([dynamics, name, instance, fp64_before, fp64_after,
                             before["registers"] if before else "", after["registers"] if after else ""])
            rows.sort(key=lambda row: -(row[3] or 0))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
