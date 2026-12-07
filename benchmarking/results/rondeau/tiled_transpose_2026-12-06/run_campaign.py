#!/usr/bin/env python3
"""Validate and time the tiled y-pencil transpose in the pressure solver on Rondeau.

Both versions run the same frozen Breeze checkout and differ only in Oceananigans:

- before: Oceananigans 0.117.2 from the registry (GPUArrays' permutedims! around every y-FFT);
- after: the tiled-transpose branch of our Oceananigans fork (batched_transpose!).

Phase 1 runs validate_tiled_transpose.jl (after environment) for both models on 1 GPU (512³ and
100×72×32), 2 GPUs (1024×512×512 and 200×72×32, 2×1, NCCL) and 4 GPUs (2048×512×512 and
400×72×32, 4×1, NCCL), and stops unless every launch prints TILED_TRANSPOSE_VALIDATION_OK. Only
the distributed solvers transpose: on one GPU both solvers batch the periodic x and y FFTs, so the
1-GPU launches check that nothing changed there. The small multi-GPU grids give each rank
100×72×32 cells, which is not square and not a multiple of the 32×32 tile.

Phase 2 runs distributed_cbl_benchmark.jl with --pressure_solves for both models with 512³ cells
per GPU on 1 GPU (plain GPU()), 2 GPUs (2×1, NCCL) and 4 GPUs (4×1, NCCL), two repetitions in
alternating order, and samples nvidia-smi once a second for each rank's GPU memory.

Launches already COMPLETE in validation.json or runs.json are skipped, so adding a layout and
rerunning runs only the new launches (the 4-GPU ones ran on 2026-12-07, a day after the others).

Writes validation.json, runs.json and measurements.csv here, launch logs to logs/, memory samples
to memory_samples.csv. Live state: <runtime>/status.json.
"""

import csv
import datetime
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
RUNTIME = Path("/u/ajtse/Breeze.jl/.runtime/tiled_transpose_2026-12-06")
JULIA = "/u/ajtse/.local/opt/julia-1.12.7/bin/julia"
ENVIRONMENT_SCRIPT = RESULTS / "environment.sh"
USER = os.environ.get("USER", "ajtse")

BREEZE = ("edda626", RUNTIME / "breeze")
OCEANANIGANS = ("911dc7c", Path("/u/ajtse/Oceananigans-tiled-transpose"))
ENVIRONMENTS = {"before": RUNTIME / "environment_before", "after": RUNTIME / "environment_after"}
DISTRIBUTED = BREEZE[1] / "benchmarking" / "distributed"

DYNAMICS = ["anelastic", "oceananigans_nonhydrostatic"]
# Δt of the earlier Rondeau campaigns: the anelastic CBL halves Δt with the domain resolution
# (0.01 s at 512³, 0.005 s at 1024×512×512, 0.0025 s at 2048×512×512); the Oceananigans suite
# uses 10 s.
TIME_STEPS_SECONDS = {("anelastic", 1): "0.01", ("anelastic", 2): "0.005", ("anelastic", 4): "0.0025",
                      ("oceananigans_nonhydrostatic", 1): "10", ("oceananigans_nonhydrostatic", 2): "10",
                      ("oceananigans_nonhydrostatic", 4): "10"}
LAYOUTS = [
    dict(gpus=1, size="512x512x512", partition="1x1", devices="1"),
    dict(gpus=2, size="1024x512x512", partition="2x1", devices="1,2"),
    dict(gpus=4, size="2048x512x512", partition="4x1", devices="0,1,2,3"),
]
VALIDATION_SIZES = {1: ["100x72x32", "512x512x512"], 2: ["200x72x32", "1024x512x512"],
                    4: ["400x72x32", "2048x512x512"]}
VALIDATION_STEPS = 3
REPETITIONS = 2
WARMUP_STEPS = 10
TIME_STEPS = 100
PRESSURE_SOLVES = 50
COMMON = ["--float_type=Float32", "--simplified=false", "--random_perturbation=false",
          "--comm=NCCL", f"--warmup_steps={WARMUP_STEPS}", f"--time_steps={TIME_STEPS}",
          f"--pressure_solves={PRESSURE_SOLVES}"]
MINIMUM_FREE_MIB = 35000
TIMEOUT_SECONDS = 2400

RESULT_PATTERN = re.compile(r"^RESULT (.*)$", re.M)
PRESSURE_PATTERN = re.compile(r"^PRESSURE_SOLVE (.*)$", re.M)
PLACEMENT_PATTERN = re.compile(r"^PLACEMENT rank=(\d+) host=(\S+) gpu_uuid=(\S+) communicator=(\S+)", re.M)
COMPARE_PATTERN = re.compile(r"^COMPARE (.*)$", re.M)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def verify_frozen(checkout, commit):
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if not head.startswith(commit) or status:
        raise RuntimeError(f"{checkout} is not a clean checkout of {commit}: HEAD {head}, status {status!r}")
    return head


def gpu_table():
    """Return {index: (uuid, free MiB)} and a list of (uuid, pid, used MiB) compute processes."""
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True).stdout
    table = {}
    for line in gpus.strip().splitlines():
        index, uuid, free = [field.strip() for field in line.split(",")]
        table[int(index)] = (uuid, int(free))
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    processes = []
    for line in apps.strip().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3 and fields[1].isdigit():
            processes.append((fields[0], int(fields[1]), int(fields[2]) if fields[2].isdigit() else 0))
    return table, processes


def process_owner(pid):
    result = subprocess.run(["ps", "-o", "user=", "-p", str(pid)], capture_output=True, text=True)
    return result.stdout.strip() or "?"


def wait_for_gpus(count, preferred, status):
    """Wait for `count` GPUs with no compute processes and enough free memory. Use the preferred
    devices when they are all free, otherwise the lowest-numbered free ones. Returns (indices, uuids)."""
    while True:
        table, processes = gpu_table()
        occupied = {p[0] for p in processes}
        free = [index for index, (uuid, free_mib) in sorted(table.items())
                if uuid not in occupied and free_mib >= MINIMUM_FREE_MIB]
        if all(index in free for index in preferred):
            indices = preferred
        elif len(free) >= count:
            indices = free[:count]
        else:
            busy = [f"{p[1]} ({process_owner(p[1])})" for p in processes]
            status(state="WAITING_FOR_GPUS", free=free, busy=busy)
            time.sleep(30)
            continue
        return indices, {table[index][0] for index in indices}


def sample_memory(uuids, done, samples, foreign, start):
    while not done.is_set():
        _, processes = gpu_table()
        now = time.time() - start
        for uuid, pid, used in processes:
            if uuid not in uuids:
                continue
            owner = process_owner(pid)
            if owner == USER:
                samples.append((round(now, 1), uuid, pid, used))
            elif owner != "?":  # "?": the process exited between nvidia-smi and ps (our own ranks do at the end)
                foreign.add(f"{pid} ({owner})")
        done.wait(1.0)


def parse_fields(pattern, text):
    match = pattern.search(text)
    if not match:
        return None
    return dict(item.split("=", 1) for item in match.group(1).split())


def launch(name, gpus, preferred, environment, script, arguments, status):
    """Run one mpiexec launch on free GPUs, sampling memory. Returns (log text, details)."""
    log = RESULTS / "logs" / f"{name}.log"
    julia = [JULIA, f"--project={environment}", str(script), *arguments]
    command = (f". {ENVIRONMENT_SCRIPT} && exec timeout --foreground --kill-after=30s {TIMEOUT_SECONDS}s "
               f"mpiexec --bind-to none -n {gpus} " + " ".join(julia))
    indices, uuids = wait_for_gpus(gpus, preferred, status)
    devices = ",".join(str(index) for index in indices)
    (RESULTS / "logs" / f"{name}.command.sh").write_text(f"CUDA_VISIBLE_DEVICES={devices} bash -c '{command}'\n")
    status(state="RUNNING", case=name, devices=devices)
    samples, foreign, done = [], set(), threading.Event()
    start = time.time()
    sampler = threading.Thread(target=sample_memory, args=(uuids, done, samples, foreign, start), daemon=True)
    sampler.start()
    started = utc_now()
    with open(log, "w") as output:
        returncode = subprocess.run(["bash", "-c", command], stdout=output, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices)).returncode
    done.set()
    sampler.join()
    peak_by_pid = {}
    for _, uuid, pid, used in samples:
        peak_by_pid[(uuid, pid)] = max(peak_by_pid.get((uuid, pid), 0), used)
    with open(RESULTS / "memory_samples.csv", "a", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for seconds, uuid, pid, used in samples:
            writer.writerow([name, seconds, uuid, pid, used])
    problems = []
    if returncode != 0:
        problems.append(f"exit code {returncode}")
    if foreign:
        problems.append("other users' processes on these GPUs: " + ", ".join(sorted(foreign)))
    details = dict(name=name, devices=devices, started=started, wall_seconds=round(time.time() - start, 1),
                   returncode=returncode, peak_memory_mib_per_rank=sorted(peak_by_pid.values(), reverse=True),
                   foreign_processes=sorted(foreign))
    return log.read_text(errors="replace"), details, problems


def run_validation(dynamics, layout, size, status):
    name = f"validate_{dynamics}_{layout['gpus']}g_{size}"
    arguments = [f"--case={dynamics}", f"--size={size}", f"--steps={VALIDATION_STEPS}"]
    preferred = [int(index) for index in layout["devices"].split(",")]
    text, details, problems = launch(name, layout["gpus"], preferred, ENVIRONMENTS["after"],
                                     DISTRIBUTED / "validate_tiled_transpose.jl", arguments, status)
    comparisons = [dict(item.split("=", 1) for item in line.split()) for line in COMPARE_PATTERN.findall(text)]
    if "TILED_TRANSPOSE_VALIDATION_OK" not in text:
        problems.append("no TILED_TRANSPOSE_VALIDATION_OK")
    if not comparisons or any(c["identical"] != "true" or c["finite"] != "true" for c in comparisons):
        problems.append("a comparison is not identical or not finite")
    methods = re.search(r"^TRANSPOSE_METHODS (.*)$", text, re.M)
    return dict(details, dynamics=dynamics, gpus=layout["gpus"], size=size, steps=VALIDATION_STEPS,
                transpose_methods=methods.group(1) if methods else None,
                comparisons=len(comparisons), identical=sum(c["identical"] == "true" for c in comparisons),
                problems=problems, state="COMPLETE" if not problems else "FAILED")


def run_timing(version, layout, dynamics, repetition, status):
    name = f"{version}_{dynamics}_{layout['gpus']}g_r{repetition}"
    time_step = TIME_STEPS_SECONDS[(dynamics, layout["gpus"])]
    arguments = [f"--dynamics={dynamics}", f"--size={layout['size']}", f"--partition={layout['partition']}",
                 f"--time_step={time_step}", *COMMON]
    preferred = [int(index) for index in layout["devices"].split(",")]
    text, details, problems = launch(name, layout["gpus"], preferred, ENVIRONMENTS[version],
                                     DISTRIBUTED / "distributed_cbl_benchmark.jl", arguments, status)
    result = parse_fields(RESULT_PATTERN, text)
    pressure = parse_fields(PRESSURE_PATTERN, text)
    placements = PLACEMENT_PATTERN.findall(text)
    if result is None:
        problems.append("no RESULT line")
    else:
        if result.get("fields_finite") != "true":
            problems.append("non-finite fields")
        if int(result.get("gpus", 0)) != layout["gpus"]:
            problems.append("wrong rank count")
        expected = "SERIAL" if layout["gpus"] == 1 else "NCCL"
        if result.get("communication") != expected:
            problems.append(f"communication {result.get('communication')} != {expected}")
    if pressure is None or int(pressure.get("calls", 0)) != PRESSURE_SOLVES:
        problems.append("no PRESSURE_SOLVE line")
    if len(placements) != layout["gpus"] or len({p[2] for p in placements}) != layout["gpus"]:
        problems.append("ranks did not land on distinct GPUs")
    return dict(details, version=version, dynamics=dynamics, gpus=layout["gpus"], size=layout["size"],
                partition=layout["partition"], time_step=float(time_step), repetition=repetition,
                seconds_per_step=float(result["seconds_per_step"]) if result else None,
                max_abs_w=float(result["max_abs_w"]) if result else None,
                pressure_solve_ms={key: float(pressure[key]) for key in ("mean_ms", "median_ms", "min_ms", "max_ms")}
                if pressure else None,
                placements=[dict(rank=int(p[0]), gpu_uuid=p[2], communicator=p[3]) for p in placements],
                problems=problems, state="COMPLETE" if not problems else "FAILED")


def write_measurements(runs):
    with open(RESULTS / "measurements.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["name", "version", "dynamics", "gpus", "size", "partition", "time_step", "repetition",
                         "seconds_per_step", "pressure_solve_mean_ms", "pressure_solve_median_ms",
                         "pressure_solve_min_ms", "pressure_solve_max_ms", "max_abs_w",
                         "peak_memory_mib_max_rank", "state"])
        for run in runs:
            peak = max(run["peak_memory_mib_per_rank"]) if run["peak_memory_mib_per_rank"] else ""
            pressure = run["pressure_solve_ms"] or {}
            writer.writerow([run["name"], run["version"], run["dynamics"], run["gpus"], run["size"],
                             run["partition"], run["time_step"], run["repetition"], run["seconds_per_step"],
                             pressure.get("mean_ms", ""), pressure.get("median_ms", ""),
                             pressure.get("min_ms", ""), pressure.get("max_ms", ""),
                             run["max_abs_w"], peak, run["state"]])


def main():
    (RESULTS / "logs").mkdir(exist_ok=True)
    commits = dict(breeze=verify_frozen(BREEZE[1], BREEZE[0]),
                   oceananigans_after=verify_frozen(OCEANANIGANS[1], OCEANANIGANS[0]))
    status_path = RUNTIME / "status.json"
    if not (RESULTS / "memory_samples.csv").exists():
        (RESULTS / "memory_samples.csv").write_text("name,seconds,gpu_uuid,pid,used_mib\n")

    validation_path = RESULTS / "validation.json"
    validations = json.loads(validation_path.read_text()) if validation_path.exists() else []
    runs_path = RESULTS / "runs.json"
    runs = json.loads(runs_path.read_text()) if runs_path.exists() else []
    finished = {entry["name"] for entry in validations + runs if entry["state"] == "COMPLETE"}

    def status(**details):
        write_json(status_path, dict(updated=utc_now(), completed=len(finished), **details))

    validation_order = [(dynamics, layout, size) for layout in LAYOUTS for dynamics in DYNAMICS
                        for size in VALIDATION_SIZES[layout["gpus"]]]
    timing_order = []
    for repetition in range(1, REPETITIONS + 1):
        versions = ["before", "after"] if repetition % 2 == 1 else ["after", "before"]
        for layout in LAYOUTS:
            for dynamics in DYNAMICS:
                for version in versions:
                    timing_order.append((version, layout, dynamics, repetition))

    write_json(RESULTS / "plan.json", dict(
        commits=commits, environments={k: str(v) for k, v in ENVIRONMENTS.items()}, julia=JULIA,
        dynamics=DYNAMICS, layouts=LAYOUTS, time_steps={f"{d}_{g}g": t for (d, g), t in TIME_STEPS_SECONDS.items()},
        validation=dict(sizes=VALIDATION_SIZES, steps=VALIDATION_STEPS,
                        order=[f"validate_{d}_{l['gpus']}g_{s}" for d, l, s in validation_order]),
        repetitions=REPETITIONS, common_arguments=COMMON,
        timing_order=[f"{v}_{d}_{l['gpus']}g_r{r}" for v, l, d, r in timing_order]))

    for dynamics, layout, size in validation_order:
        name = f"validate_{dynamics}_{layout['gpus']}g_{size}"
        if name in finished:
            continue
        entry = run_validation(dynamics, layout, size, status)
        validations = [v for v in validations if v["name"] != name] + [entry]
        write_json(validation_path, validations)
        if entry["state"] == "COMPLETE":
            finished.add(name)
        print(f"{utc_now()} {name}: {entry['state']} {entry['identical']}/{entry['comparisons']} identical "
              f"{'; '.join(entry['problems'])}", flush=True)
    failed = [v["name"] for v in validations if v["state"] != "COMPLETE"]
    if failed:
        status(state="VALIDATION_FAILED", failed=failed)
        raise SystemExit(f"Validation failed: {failed}; not timing")

    for version, layout, dynamics, repetition in timing_order:
        name = f"{version}_{dynamics}_{layout['gpus']}g_r{repetition}"
        if name in finished:
            continue
        run = run_timing(version, layout, dynamics, repetition, status)
        runs = [r for r in runs if r["name"] != name] + [run]
        write_json(runs_path, runs)
        write_measurements(runs)
        if run["state"] == "COMPLETE":
            finished.add(name)
        print(f"{utc_now()} {name}: {run['state']} s/step={run['seconds_per_step']} "
              f"pressure={run['pressure_solve_ms']} {'; '.join(run['problems'])}", flush=True)

    failed = [r["name"] for r in runs if r["state"] != "COMPLETE"]
    status(state="COMPLETE" if not failed else "FINISHED_WITH_FAILURES", failed=failed)


if __name__ == "__main__":
    main()
