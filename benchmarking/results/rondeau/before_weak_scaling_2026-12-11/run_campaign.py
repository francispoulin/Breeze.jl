#!/usr/bin/env python3
"""Weak scaling of the CBL benchmark before the tiled transpose, on 1, 2 and 4 Rondeau A100s.

Repeats the "before" half of ../tiled_transpose_2026-12-06 with three repetitions: Oceananigans
0.117.2 from the registry (GPUArrays' permutedims! around every GPU y-FFT), the same frozen Breeze
checkout (edda626), 512³ cells per GPU, Float32, NCCL, 10 warm-up and 100 timed steps, then 50
timed pressure solves.

- 2 GPUs: 1024×512×512, 2×1; 4 GPUs: 2048×512×512, 4×1.
- 1 GPU: 512³ on one rank. ONE_GPU_DISTRIBUTED selects the plain GPU() solver (as on 2026-12-06) or
  the distributed NCCL architecture with a 1×1 partition (--distributed=true).

The 1- and 2-GPU runs come first, interleaved by repetition. The 4-GPU runs then wait until all
four GPUs have no other process (another user's job held GPUs 1 and 2 when this started). Every
launch records its GPUs, and a launch that finds another user's process on its GPUs is FAILED.

Reuses the launch, GPU-waiting and memory-sampling code of ../tiled_transpose_2026-12-06/run_campaign.py.
Writes plan.json, runs.json, measurements.csv and memory_samples.csv here and launch logs to logs/.
Live state: <runtime>/status.json. Launches already COMPLETE in runs.json are skipped.
"""

import importlib.util
import json
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
RUNTIME = Path("/u/ajtse/Breeze.jl/.runtime/before_weak_scaling_2026-12-11")

specification = importlib.util.spec_from_file_location(
    "tiled_transpose_campaign", RESULTS.parent / "tiled_transpose_2026-12-06" / "run_campaign.py")
campaign = importlib.util.module_from_spec(specification)
specification.loader.exec_module(campaign)
# The reused launch() writes logs and memory samples under RESULTS and sources ENVIRONMENT_SCRIPT.
campaign.RESULTS = RESULTS
campaign.ENVIRONMENT_SCRIPT = RESULTS / "environment.sh"

ENVIRONMENT = campaign.ENVIRONMENTS["before"]
OCEANANIGANS_VERSION = "0.117.2"
ONE_GPU_DISTRIBUTED = True  # chosen after the Nsight path check in README.md
REPETITIONS = 3
LAYOUTS = {
    1: dict(gpus=1, size="512x512x512", partition="1x1", devices="0"),
    2: dict(gpus=2, size="1024x512x512", partition="2x1", devices="0,3"),
    4: dict(gpus=4, size="2048x512x512", partition="4x1", devices="0,1,2,3"),
}


def environment_oceananigans_version():
    manifest = (ENVIRONMENT / "Manifest.toml").read_text()
    block = manifest.split("[[deps.Oceananigans]]", 1)[1].split("\n\n", 1)[0]
    match = re.search(r'^version = "([^"]+)"', block, re.M)
    return match.group(1) if match else None


def run_timing(layout, dynamics, repetition, status):
    name = f"before_{dynamics}_{layout['gpus']}g_r{repetition}"
    distributed = layout["gpus"] > 1 or ONE_GPU_DISTRIBUTED
    time_step = campaign.TIME_STEPS_SECONDS[(dynamics, layout["gpus"])]
    arguments = [f"--dynamics={dynamics}", f"--size={layout['size']}", f"--partition={layout['partition']}",
                 f"--time_step={time_step}", *campaign.COMMON]
    if layout["gpus"] == 1 and ONE_GPU_DISTRIBUTED:
        arguments.append("--distributed=true")
    preferred = [int(index) for index in layout["devices"].split(",")]
    text, details, problems = campaign.launch(name, layout["gpus"], preferred, ENVIRONMENT,
                                              campaign.DISTRIBUTED / "distributed_cbl_benchmark.jl", arguments, status)
    result = campaign.parse_fields(campaign.RESULT_PATTERN, text)
    pressure = campaign.parse_fields(campaign.PRESSURE_PATTERN, text)
    placements = campaign.PLACEMENT_PATTERN.findall(text)
    if result is None:
        problems.append("no RESULT line")
    else:
        if result.get("fields_finite") != "true":
            problems.append("non-finite fields")
        if int(result.get("gpus", 0)) != layout["gpus"]:
            problems.append("wrong rank count")
        expected = "NCCL" if distributed else "SERIAL"
        if result.get("communication") != expected:
            problems.append(f"communication {result.get('communication')} != {expected}")
    if pressure is None or int(pressure.get("calls", 0)) != campaign.PRESSURE_SOLVES:
        problems.append("no PRESSURE_SOLVE line")
    if len(placements) != layout["gpus"] or len({p[2] for p in placements}) != layout["gpus"]:
        problems.append("ranks did not land on distinct GPUs")
    return dict(details, version="before", dynamics=dynamics, gpus=layout["gpus"], size=layout["size"],
                partition=layout["partition"], distributed=distributed, time_step=float(time_step),
                repetition=repetition,
                seconds_per_step=float(result["seconds_per_step"]) if result else None,
                max_abs_w=float(result["max_abs_w"]) if result else None,
                pressure_solve_ms={key: float(pressure[key]) for key in ("mean_ms", "median_ms", "min_ms", "max_ms")}
                if pressure else None,
                placements=[dict(rank=int(p[0]), gpu_uuid=p[2], communicator=p[3]) for p in placements],
                problems=problems, state="COMPLETE" if not problems else "FAILED")


def main():
    (RESULTS / "logs").mkdir(exist_ok=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    breeze = campaign.verify_frozen(*reversed(campaign.BREEZE))
    oceananigans = environment_oceananigans_version()
    if oceananigans != OCEANANIGANS_VERSION:
        raise SystemExit(f"{ENVIRONMENT} has Oceananigans {oceananigans}, not {OCEANANIGANS_VERSION}")
    if not (RESULTS / "memory_samples.csv").exists():
        (RESULTS / "memory_samples.csv").write_text("name,seconds,gpu_uuid,pid,used_mib\n")
    runs_path = RESULTS / "runs.json"
    runs = json.loads(runs_path.read_text()) if runs_path.exists() else []
    finished = {run["name"] for run in runs if run["state"] == "COMPLETE"}

    def status(**details):
        campaign.write_json(RUNTIME / "status.json", dict(updated=campaign.utc_now(), completed=len(finished), **details))

    order = []
    for gpu_counts in ((1, 2), (4,)):
        for repetition in range(1, REPETITIONS + 1):
            dynamics_order = campaign.DYNAMICS if repetition % 2 == 1 else list(reversed(campaign.DYNAMICS))
            for gpus in gpu_counts:
                for dynamics in dynamics_order:
                    order.append((LAYOUTS[gpus], dynamics, repetition))

    campaign.write_json(RESULTS / "plan.json", dict(
        breeze=breeze, oceananigans=oceananigans, environment=str(ENVIRONMENT), julia=campaign.JULIA,
        one_gpu_distributed=ONE_GPU_DISTRIBUTED, layouts=list(LAYOUTS.values()),
        time_steps={f"{d}_{g}g": t for (d, g), t in campaign.TIME_STEPS_SECONDS.items()},
        repetitions=REPETITIONS, common_arguments=campaign.COMMON,
        order=[f"before_{d}_{l['gpus']}g_r{r}" for l, d, r in order]))

    for layout, dynamics, repetition in order:
        name = f"before_{dynamics}_{layout['gpus']}g_r{repetition}"
        if name in finished:
            continue
        run = run_timing(layout, dynamics, repetition, status)
        runs = [r for r in runs if r["name"] != name] + [run]
        campaign.write_json(runs_path, runs)
        campaign.write_measurements(runs)
        if run["state"] == "COMPLETE":
            finished.add(name)
        print(f"{campaign.utc_now()} {name}: {run['state']} GPUs {run['devices']} s/step={run['seconds_per_step']} "
              f"pressure={run['pressure_solve_ms']} {'; '.join(run['problems'])}", flush=True)

    failed = [r["name"] for r in runs if r["state"] != "COMPLETE"]
    status(state="COMPLETE" if not failed else "FINISHED_WITH_FAILURES", failed=failed)


if __name__ == "__main__":
    main()
