#!/usr/bin/env python3
"""Before/after timing of the WENO float_type fix (commit 5eb296f) on Rondeau.

Before the fix, `convective_boundary_layer`'s default `advection = WENO(order=5)` was evaluated
before the body set `Oceananigans.defaults.FloatType = Float32`, so Float32 models ran Float64
WENO reconstructions. This runs the distributed CBL benchmark from two frozen checkouts that
differ only in that default, for the three Breeze dynamics on 1 GPU (512³) and 2 GPUs
(1024×512×512, 2×1, NCCL), two repetitions in alternating order, and samples nvidia-smi once
a second for each rank's GPU memory.

Writes runs.json and measurements.csv here, launch logs to logs/, memory samples to
memory_samples.csv. Live state: <runtime>/status.json.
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
RUNTIME = Path("/u/ajtse/Breeze.jl/.runtime/weno_float_type_2026-12-06")
JULIA = "/u/ajtse/.local/opt/julia-1.12.7/bin/julia"
ENVIRONMENT = RUNTIME / "environment"
ENVIRONMENT_SCRIPT = RESULTS / "environment.sh"
USER = os.environ.get("USER", "ajtse")

VERSIONS = {
    "before": ("2225cea", RUNTIME / "before"),
    "after": ("5eb296f", RUNTIME / "after"),
}
DYNAMICS = ["anelastic", "compressible_explicit", "compressible_splitexplicit"]
LAYOUTS = [
    # Preferred devices. Repetition 1 used 0 and 0,1; from 18:41 UTC on 2026-12-06 they are 1 and 1,2, because
    # another user's jobs kept starting on GPU 0 (and fpoulin's long job holds GPU 3).
    dict(gpus=1, size="512x512x512", partition="1x1", time_step="0.01", devices="1"),
    dict(gpus=2, size="1024x512x512", partition="2x1", time_step="0.005", devices="1,2"),
]
REPETITIONS = 2
WARMUP_STEPS = 10
TIME_STEPS = 100
COMMON = ["--float_type=Float32", "--simplified=false", "--random_perturbation=false",
          "--comm=NCCL", f"--warmup_steps={WARMUP_STEPS}", f"--time_steps={TIME_STEPS}"]
MINIMUM_FREE_MIB = 35000
TIMEOUT_SECONDS = 2400

RESULT_PATTERN = re.compile(r"^RESULT (.*)$", re.M)
PLACEMENT_PATTERN = re.compile(r"^PLACEMENT rank=(\d+) host=(\S+) gpu_uuid=(\S+) communicator=(\S+)", re.M)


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
    """Wait for `count` GPUs with no compute processes and enough free memory. Use the layout's
    preferred devices when they are all free, otherwise the lowest-numbered free ones (another user
    took GPU 0 during repetition 2). Returns (indices, uuids)."""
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


def parse_result(text):
    match = RESULT_PATTERN.search(text)
    if not match:
        return None
    return dict(item.split("=", 1) for item in match.group(1).split())


def run_case(version, layout, dynamics, repetition, status):
    commit, checkout = VERSIONS[version]
    name = f"{version}_{dynamics}_{layout['gpus']}g_r{repetition}"
    log = RESULTS / "logs" / f"{name}.log"
    csv_file = RESULTS / "logs" / f"{name}.csv"
    csv_file.unlink(missing_ok=True)
    script = checkout / "benchmarking" / "distributed" / "distributed_cbl_benchmark.jl"
    arguments = [f"--dynamics={dynamics}", f"--size={layout['size']}", f"--partition={layout['partition']}",
                 f"--time_step={layout['time_step']}", *COMMON, f"--results_file={csv_file}"]
    julia = [JULIA, f"--project={ENVIRONMENT}", str(script), *arguments]
    command = (f". {ENVIRONMENT_SCRIPT} && exec timeout --foreground --kill-after=30s {TIMEOUT_SECONDS}s "
               f"mpiexec --bind-to none -n {layout['gpus']} " + " ".join(julia))
    preferred = [int(index) for index in layout["devices"].split(",")]
    indices, uuids = wait_for_gpus(layout["gpus"], preferred, status)
    devices = ",".join(str(index) for index in indices)
    (RESULTS / "logs" / f"{name}.command.sh").write_text(f"CUDA_VISIBLE_DEVICES={devices} bash -c '{command}'\n")
    status(state="RUNNING", case=name, devices=devices)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=devices)
    samples, foreign, done = [], set(), threading.Event()
    start = time.time()
    sampler = threading.Thread(target=sample_memory, args=(uuids, done, samples, foreign, start), daemon=True)
    sampler.start()
    started = utc_now()
    with open(log, "w") as output:
        returncode = subprocess.run(["bash", "-c", command], stdout=output, stderr=subprocess.STDOUT,
                                    env=environment).returncode
    done.set()
    sampler.join()
    wall_seconds = time.time() - start

    text = log.read_text(errors="replace")
    result = parse_result(text)
    placements = PLACEMENT_PATTERN.findall(text)
    peak_by_pid = {}
    for _, uuid, pid, used in samples:
        peak_by_pid[(uuid, pid)] = max(peak_by_pid.get((uuid, pid), 0), used)

    problems = []
    if returncode != 0:
        problems.append(f"exit code {returncode}")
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
    if len(placements) != layout["gpus"] or len({p[2] for p in placements}) != layout["gpus"]:
        problems.append("ranks did not land on distinct GPUs")
    if foreign:
        problems.append("other users' processes on these GPUs: " + ", ".join(sorted(foreign)))

    run = dict(name=name, version=version, commit=commit, dynamics=dynamics, gpus=layout["gpus"],
               size=layout["size"], partition=layout["partition"], time_step=float(layout["time_step"]),
               repetition=repetition, devices=devices, started=started,
               wall_seconds=round(wall_seconds, 1), returncode=returncode,
               seconds_per_step=float(result["seconds_per_step"]) if result else None,
               max_abs_w=float(result["max_abs_w"]) if result else None,
               peak_memory_mib_per_rank=sorted(peak_by_pid.values(), reverse=True),
               placements=[dict(rank=int(p[0]), gpu_uuid=p[2], communicator=p[3]) for p in placements],
               foreign_processes=sorted(foreign), problems=problems,
               state="COMPLETE" if not problems else "FAILED")
    with open(RESULTS / "memory_samples.csv", "a", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for seconds, uuid, pid, used in samples:
            writer.writerow([name, seconds, uuid, pid, used])
    return run


def write_measurements(runs):
    with open(RESULTS / "measurements.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["name", "version", "commit", "dynamics", "gpus", "size", "partition", "time_step",
                         "repetition", "seconds_per_step", "max_abs_w", "peak_memory_mib_max_rank", "state"])
        for run in runs:
            peak = max(run["peak_memory_mib_per_rank"]) if run["peak_memory_mib_per_rank"] else ""
            writer.writerow([run["name"], run["version"], run["commit"], run["dynamics"], run["gpus"],
                             run["size"], run["partition"], run["time_step"], run["repetition"],
                             run["seconds_per_step"], run["max_abs_w"], peak, run["state"]])


def main():
    (RESULTS / "logs").mkdir(exist_ok=True)
    commits = {version: verify_frozen(checkout, commit) for version, (commit, checkout) in VERSIONS.items()}
    status_path = RUNTIME / "status.json"
    runs_path = RESULTS / "runs.json"
    runs = json.loads(runs_path.read_text()) if runs_path.exists() else []
    finished = {run["name"] for run in runs if run["state"] == "COMPLETE"}
    if not (RESULTS / "memory_samples.csv").exists():
        (RESULTS / "memory_samples.csv").write_text("name,seconds,gpu_uuid,pid,used_mib\n")

    def status(**details):
        write_json(status_path, dict(updated=utc_now(), completed=len(finished), **details))

    order = []
    for repetition in range(1, REPETITIONS + 1):
        versions = ["before", "after"] if repetition % 2 == 1 else ["after", "before"]
        for layout in LAYOUTS:
            for dynamics in DYNAMICS:
                for version in versions:
                    order.append((version, layout, dynamics, repetition))

    write_json(RESULTS / "plan.json", dict(
        commits=commits, dynamics=DYNAMICS, layouts=LAYOUTS, repetitions=REPETITIONS,
        common_arguments=COMMON, julia=JULIA, environment=str(ENVIRONMENT),
        order=[f"{v}_{d}_{l['gpus']}g_r{r}" for v, l, d, r in order]))

    for version, layout, dynamics, repetition in order:
        name = f"{version}_{dynamics}_{layout['gpus']}g_r{repetition}"
        if name in finished:
            continue
        run = run_case(version, layout, dynamics, repetition, status)
        runs = [r for r in runs if r["name"] != name] + [run]
        write_json(runs_path, runs)
        write_measurements(runs)
        if run["state"] == "COMPLETE":
            finished.add(name)
        print(f"{utc_now()} {name}: {run['state']} s/step={run['seconds_per_step']} "
              f"peak MiB={run['peak_memory_mib_per_rank']} {'; '.join(run['problems'])}", flush=True)

    failed = [r["name"] for r in runs if r["state"] != "COMPLETE"]
    status(state="COMPLETE" if not failed else "FINISHED_WITH_FAILURES", failed=failed)


if __name__ == "__main__":
    main()
