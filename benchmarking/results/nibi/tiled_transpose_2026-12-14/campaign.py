#!/usr/bin/env python3
"""Weak scaling before and after the tiled transpose on Nibi H100s, 1 to 16 GPUs, as Slurm jobs.

Two versions run the same frozen Breeze source and differ only in Oceananigans:

- before: Oceananigans 0.117.2 from the registry (GPUArrays' permutedims! around every GPU y-FFT);
- after: the tiled-transpose branch of our Oceananigans fork (batched_transpose!), frozen from a
  `git archive` of OCEANANIGANS_COMMIT.

Models: the Breeze anelastic CBL and the Oceananigans nonhydrostatic case, Float32, 512³ cells per
GPU, R×1 partitions, NCCL, 10 warm-up and 100 timed steps, then 50 timed pressure solves.
Layouts, one exclusive whole-node Slurm allocation each (8 H100s per node):

- 1g_serial: the plain GPU() model, whose solver transforms x and y together and never transposes;
- 1g: the distributed 1×1 NCCL model (--distributed=true), which transposes like several GPUs;
- 2g, 4g, 8g on one node and 16g on two nodes.

Each allocation first checks both environments (which Oceananigans loads, and whether it defines
batched_transpose!). Distributed allocations then run validate_tiled_transpose.jl for both models
on a small grid (100×72×32 cells per rank: not square, not a multiple of the 32×32 tile), which
must print TILED_TRANSPOSE_VALIDATION_OK. Then come the timing launches, REPETITIONS of each
version and model, with the order of the versions and of the models alternating between
repetitions. Launches already COMPLETE are skipped, so resubmitting an allocation resumes it; an
allocation stops after MAXIMUM_FAILURES_IN_A_ROW failed launches in a row.

    campaign.py prepare STUDY --oceananigans=CHECKOUT   freeze sources and environments, write plan.json
    campaign.py submit STUDY [LAYOUT ...]               one sbatch per layout (default: all)
    campaign.py run STUDY LAYOUT                        inside an allocation
    campaign.py collect STUDY                           write runs.json, validation.json, measurements.csv

STUDY is this folder in the Nibi checkout. `prepare` freezes the Breeze sources (`git archive` of
HEAD), the fork and the two environments into $BREEZE_RUNTIME_ROOT/<study name>, and records their
hashes; every launch checks them before and after it runs. Every rank runs under rorqual/rank.sh,
which keeps its log, nvidia-smi -q of its node and five-second memory samples in the launch
directory, launches/<layout>/<name>/.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "distributed"))
from rorqual.run_case import timestamp, write_json

REPOSITORY = Path(__file__).resolve().parents[4]
CAMPAIGN = Path(__file__).resolve().parent.relative_to(REPOSITORY)
OCEANANIGANS_COMMIT = "911dc7cc86118076b177f4df609190c4cf699844"  # tiled-transpose, on top of v0.117.2
OCEANANIGANS_VERSION = "0.117.2"
VERSIONS = ("before", "after")
DYNAMICS = ("anelastic", "oceananigans_nonhydrostatic")
GPUS_PER_NODE = 8
REPETITIONS = 3
WARMUP_STEPS, TIME_STEPS, PRESSURE_SOLVES = 10, 100, 50
COMMON = ["--float_type=Float32", "--simplified=false", "--random_perturbation=false", "--comm=NCCL",
          f"--warmup_steps={WARMUP_STEPS}", f"--time_steps={TIME_STEPS}", f"--pressure_solves={PRESSURE_SOLVES}",
          "--profile=false", "--nvtx=false"]
LAYOUTS = {"1g_serial": dict(gpus=1, distributed=False), "1g": dict(gpus=1, distributed=True),
           **{f"{count}g": dict(gpus=count, distributed=True) for count in (2, 4, 8, 16)}}
VALIDATION_STEPS = 3
LAUNCH_MINUTES = 30
ALLOCATION_TIME = "03:00:00"
MAXIMUM_FAILURES_IN_A_ROW = 2

# Sources the launches need, frozen from the checkout's HEAD by `prepare`.
BREEZE_PATHS = ["src", "ext", "Project.toml", "Artifacts.toml", "benchmarking/src",  # Artifacts.toml: the P3 tables
                f"{CAMPAIGN}/campaign.py", f"{CAMPAIGN}/environment.sh",
                "benchmarking/distributed/rorqual/run_case.py", "benchmarking/distributed/rorqual/rank.sh",
                "benchmarking/distributed/distributed_cbl_benchmark.jl",
                "benchmarking/distributed/oceananigans_rectilinear_buoyancy.jl",
                "benchmarking/distributed/validate_tiled_transpose.jl",
                "benchmarking/distributed/pressure_solve.jl", "benchmarking/distributed/transpose_backend.jl"]
OCEANANIGANS_PATHS = ["Project.toml", "src", "ext"]

PLACEMENT = re.compile(r"^PLACEMENT rank=(\d+) host=(\S+) gpu_uuid=(\S+) communicator=(\S+) threads=(\d+) pool=(\S+)", re.M)
TRANSPOSE = re.compile(r"^TRANSPOSE rank=(\d+) cutensor=false y_transforms=(\S+)", re.M)
FIELDS = re.compile(r"^VALIDATION rank=(\d+) fields_finite=true gpu_used_bytes=(\d+)", re.M)
RESULT = re.compile(r"^RESULT (.*)$", re.M)
PRESSURE = re.compile(r"^PRESSURE_SOLVE (.*)$", re.M)
COMPARE = re.compile(r"^COMPARE (.*)$", re.M)
CHECK = re.compile(r"^ENVIRONMENT_CHECK (.*)$", re.M)


def read_json(path):
    return json.loads(Path(path).read_text())


def fields(line):
    return dict(item.split("=", 1) for item in line.split())


def time_step(dynamics, gpus):
    # The anelastic CBL halves Δt with every doubling of the resolution of its fixed domain; the
    # Oceananigans suite uses 10 s at every size (as in the Rondeau campaigns).
    return 0.01 / gpus if dynamics == "anelastic" else 10.0


def launch_name(version, dynamics, layout, repetition):
    return f"{version}_{dynamics}_{layout}_r{repetition}"


def build_plan():
    plan = {}
    for layout, shape in LAYOUTS.items():
        launches = []
        gpus = shape["gpus"]
        if shape["distributed"]:
            for dynamics in DYNAMICS:
                launches.append(dict(name=f"validate_{dynamics}_{layout}", kind="validation", version="after",
                                     dynamics=dynamics, layout=layout, gpus=gpus, distributed=True,
                                     size=f"{100 * gpus}x72x32", partition=f"{gpus}x1"))
        for repetition in range(1, REPETITIONS + 1):
            versions = VERSIONS if repetition % 2 else tuple(reversed(VERSIONS))
            dynamics_order = DYNAMICS if repetition % 2 else tuple(reversed(DYNAMICS))
            for dynamics in dynamics_order:
                for version in versions:
                    launches.append(dict(name=launch_name(version, dynamics, layout, repetition), kind="timing",
                                         version=version, dynamics=dynamics, layout=layout, gpus=gpus,
                                         distributed=shape["distributed"], size=f"{512 * gpus}x512x512",
                                         partition=f"{gpus}x1", time_step=time_step(dynamics, gpus),
                                         repetition=repetition))
        plan[layout] = launches
    return plan


def hash_files(paths):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def check_frozen(study):
    for name, expected in read_json(study / "hashes.json").items():
        path = Path(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen source or environment changed: {path}")


def extract(repository, commit, paths, destination):
    """Write `git archive` of `paths` at `commit` into `destination`."""
    archive = destination.with_suffix(".tar")
    subprocess.run(["git", "-C", str(repository), "archive", "--format=tar", f"--output={archive}", commit, "--", *paths],
                   check=True)
    with tarfile.open(archive) as handle:
        handle.extractall(destination, filter="data")
    archive.unlink()


def write_environment(base, destination, breeze, oceananigans=None):
    """Copy the base environment (set up by setup.sh with Breeze from the checkout) with Breeze taken
    from `breeze` and, if given, Oceananigans from the path `oceananigans` instead of the registry:
    the two manifests then differ in that one entry."""
    destination.mkdir(parents=True)
    for name in ("Project.toml", "Manifest.toml", "LocalPreferences.toml"):
        text = (base / name).read_text()
        if name != "LocalPreferences.toml":
            checkout = f'path = "{REPOSITORY}"'
            if text.count(checkout) != 1:
                raise RuntimeError(f"{base / name} does not take Breeze from {REPOSITORY}")
            text = text.replace(checkout, f'path = "{breeze}"')
        if name == "Manifest.toml":
            block = re.search(r"\[\[deps\.Oceananigans\]\].*?(?=\n\n)", text, re.S)
            version = re.search(r'^version = "([^"]+)"', block.group(0), re.M)
            if version is None or version.group(1) != OCEANANIGANS_VERSION:
                raise RuntimeError(f"{base} does not have Oceananigans {OCEANANIGANS_VERSION}")
            if oceananigans is None and "git-tree-sha1" not in block.group(0):
                raise RuntimeError(f"{base} does not take Oceananigans from the registry")
            if oceananigans is not None:
                entry = re.sub(r'^git-tree-sha1 = "[^"]*"$', f'path = "{oceananigans}"', block.group(0), flags=re.M)
                entry = re.sub(r'^registries = "[^"]*"\n', "", entry, flags=re.M)
                text = text.replace(block.group(0), entry)
        (destination / name).write_text(text)


def prepare(study, oceananigans_checkout):
    runtime = Path(os.environ["BREEZE_RUNTIME_ROOT"]) / study.name
    if (study / "plan.json").exists() or runtime.exists():
        raise RuntimeError(f"{study} is already prepared")
    if subprocess.run(["git", "status", "--porcelain", "--", *BREEZE_PATHS], cwd=REPOSITORY,
                      capture_output=True, text=True, check=True).stdout.strip():
        raise RuntimeError("Commit the benchmark sources before freezing the study")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, capture_output=True, text=True,
                            check=True).stdout.strip()
    runtime.mkdir(parents=True)
    breeze = runtime / "breeze"
    oceananigans = runtime / "oceananigans_tiled_transpose"
    extract(REPOSITORY, commit, BREEZE_PATHS, breeze)
    extract(oceananigans_checkout, OCEANANIGANS_COMMIT, OCEANANIGANS_PATHS, oceananigans)
    base = Path(os.environ["BREEZE_NIBI_ENV"])
    environments = {"before": runtime / "environment_before", "after": runtime / "environment_after"}
    write_environment(base, environments["before"], breeze)
    write_environment(base, environments["after"], breeze, oceananigans)
    files = [path for root in (breeze, oceananigans, *environments.values()) for path in root.rglob("*") if path.is_file()]
    config = dict(prepared=timestamp(), breeze_commit=commit, oceananigans_commit=OCEANANIGANS_COMMIT,
                  oceananigans_version=OCEANANIGANS_VERSION, runtime_root=os.environ["BREEZE_RUNTIME_ROOT"],
                  breeze=str(breeze), oceananigans=str(oceananigans),
                  environments={key: str(value) for key, value in environments.items()},
                  account=os.environ["BREEZE_NIBI_ACCOUNT"], gpus_per_node=GPUS_PER_NODE,
                  cpus_per_task=int(os.environ["BREEZE_NIBI_CPUS_PER_TASK"]), repetitions=REPETITIONS,
                  common_arguments=COMMON, validation_steps=VALIDATION_STEPS, launch_minutes=LAUNCH_MINUTES,
                  allocation_time=ALLOCATION_TIME)
    write_json(study / "config.json", config)
    write_json(study / "plan.json", build_plan())
    files += [study / "config.json", study / "plan.json"]
    write_json(study / "hashes.json", hash_files(files))
    for layout in LAYOUTS:
        directory = study / "allocations" / layout
        directory.mkdir(parents=True)
        # The frozen copies of this script and environment.sh; the runtime root stays the checkout's.
        (directory / "allocation.sh").write_text(
            "#!/usr/bin/env bash\nset -eo pipefail\n"
            f"export BREEZE_RUNTIME_ROOT={shlex.quote(config['runtime_root'])}\n"
            f"source {shlex.quote(str(breeze / CAMPAIGN / 'environment.sh'))}\n"
            + shlex.join(["python3", str(breeze / CAMPAIGN / "campaign.py"), "run", str(study), layout]) + "\n")
    count = sum(len(launches) for launches in build_plan().values())
    print(f"Prepared {count} launches in {len(LAYOUTS)} allocations: {study}")


def submit(study, layouts):
    check_frozen(study)
    config = read_json(study / "config.json")
    path = study / "submission.json"
    submission = read_json(path) if path.exists() else dict(jobs=[])
    for layout in layouts:
        directory = study / "allocations" / layout
        nodes = math.ceil(LAYOUTS[layout]["gpus"] / GPUS_PER_NODE)
        # Whole nodes: every GPU of each node, all its memory, no other jobs on it.
        command = ["sbatch", "--parsable", f"--account={config['account']}", f"--job-name=tiled_transpose_{layout}",
                   f"--nodes={nodes}", f"--ntasks-per-node={GPUS_PER_NODE}", f"--cpus-per-task={config['cpus_per_task']}",
                   f"--gpus-per-node=h100:{GPUS_PER_NODE}", "--exclusive", "--mem=0",
                   f"--time={config['allocation_time']}", f"--chdir={directory}",
                   f"--output={directory / 'slurm-%j.out'}", str(directory / "allocation.sh")]
        job = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip().split(";")[0]
        submission["jobs"].append(dict(layout=layout, job_id=job, submitted=timestamp(), command=command))
        write_json(path, submission)
        print(f"Submitted {layout}: {job}", flush=True)


def srun(config, gpus, *arguments):
    nodes = math.ceil(gpus / GPUS_PER_NODE)
    # Every allocated GPU stays visible (--gpu-bind=none, all 8 per node in the step); Oceananigans picks
    # the device of each rank from its node-local rank.
    return ["srun", "--mpi=pmix", "--exact", "--kill-on-bad-exit=1", f"--time=00:{LAUNCH_MINUTES}:00",
            f"--nodes={nodes}", f"--ntasks={gpus}", f"--ntasks-per-node={min(gpus, GPUS_PER_NODE)}",
            f"--cpus-per-task={config['cpus_per_task']}", "--cpu-bind=none",
            f"--gpus-per-node=h100:{GPUS_PER_NODE}", "--gpu-bind=none", "--distribution=block:block", *arguments]


def julia(config, version, script, arguments):
    return ["julia", "--startup-file=no", "--threads=1", f"--project={config['environments'][version]}",
            str(Path(config["breeze"]) / "benchmarking/distributed" / script), *arguments]


def launch_command(config, launch, directory):
    rank = ["bash", str(Path(config["breeze"]) / "benchmarking/distributed/rorqual/rank.sh"), str(directory)]
    if launch["kind"] == "validation":
        arguments = [f"--case={launch['dynamics']}", f"--size={launch['size']}", f"--steps={VALIDATION_STEPS}"]
        if launch["gpus"] == 1:
            arguments.append("--distributed=true")
        program = julia(config, "after", "validate_tiled_transpose.jl", arguments)
    else:
        arguments = [f"--dynamics={launch['dynamics']}", f"--size={launch['size']}",
                     f"--partition={launch['partition']}", f"--time_step={launch['time_step']}", *COMMON]
        if launch["gpus"] == 1 and launch["distributed"]:
            arguments.append("--distributed=true")
        program = julia(config, launch["version"], "distributed_cbl_benchmark.jl", arguments)
    return srun(config, launch["gpus"], *rank, *program)


def rank_logs(directory, gpus):
    return [(directory / f"rank_{rank}.log").read_text(errors="replace") for rank in range(gpus)]


def check_hardware(directory, gpus):
    hardware = list(directory.glob("hardware_rank_*.txt"))
    if len(hardware) != math.ceil(gpus / GPUS_PER_NODE) or any("H100" not in path.read_text() for path in hardware):
        raise RuntimeError("Missing H100 hardware evidence for a node")


def peak_memory(directory):
    """Largest sampled process memory (MiB) on each GPU of the launch."""
    peaks = {}
    for path in directory.glob("memory_rank_*.csv"):
        for line in path.read_text().splitlines():
            columns = [column.strip() for column in line.split(",")]
            if len(columns) == 3 and columns[2].isdigit():
                peaks[columns[0]] = max(peaks.get(columns[0], 0), int(columns[2]))
    return sorted(peaks.values(), reverse=True)


def check_validation(launch, directory):
    logs = rank_logs(directory, launch["gpus"])
    comparisons = [fields(line) for line in COMPARE.findall(logs[0])]
    if f"TILED_TRANSPOSE_VALIDATION_OK case={launch['dynamics']} ranks={launch['gpus']} distributed=true" not in logs[0]:
        raise RuntimeError("No TILED_TRANSPOSE_VALIDATION_OK")
    if not comparisons or any(c["identical"] != "true" or c["finite"] != "true" for c in comparisons):
        raise RuntimeError("A comparison is not identical or not finite")
    methods = re.search(r"^TRANSPOSE_METHODS (.*)$", logs[0], re.M)
    transposes = re.search(r"^TRANSPOSE y_transforms=(\S+)", logs[0], re.M)
    return dict(comparisons=len(comparisons), identical=sum(c["identical"] == "true" for c in comparisons),
                transpose_methods=methods.group(1) if methods else None,
                y_transforms=transposes.group(1) if transposes else None)


def check_timing(launch, directory):
    gpus = launch["gpus"]
    logs = rank_logs(directory, gpus)
    expected_communicator = "NCCLCommunicator" if launch["distributed"] else "none"
    placements, device_memory = set(), []
    for rank, log in enumerate(logs):
        placement = PLACEMENT.findall(log)
        if len(placement) != 1:
            raise RuntimeError(f"Rank {rank}: missing or duplicate PLACEMENT")
        found, host, uuid, communicator, threads, pool = placement[0]
        if (int(found), communicator, threads, pool) != (rank, expected_communicator, "1", "none"):
            raise RuntimeError(f"Rank {rank}: unexpected placement {placement[0]}")
        placements.add((host, uuid))
        transposes = TRANSPOSE.findall(log)
        if len(transposes) != 1 or int(transposes[0][0]) != rank:
            raise RuntimeError(f"Rank {rank}: missing TRANSPOSE line")
        # Comma-separated labels such as "permutation(2,1,3)", which contain commas themselves.
        labels = re.findall(r"permutation\([\d,]+\)|\w+", transposes[0][1])
        # The distributed solvers transpose around every y-FFT; the serial solver never does.
        if (labels == ["none"]) == launch["distributed"] or (launch["distributed"] and set(labels) != {"permutation(2,1,3)"}):
            raise RuntimeError(f"Rank {rank}: unexpected y-transforms {transposes[0][1]}")
        validation = FIELDS.findall(log)
        if len(validation) != 1 or int(validation[0][0]) != rank:
            raise RuntimeError(f"Rank {rank}: finite-field validation missing")
        device_memory.append(int(validation[0][1]))
    if len(placements) != gpus:
        raise RuntimeError("Ranks share a GPU")
    result = RESULT.findall(logs[0])
    pressure = PRESSURE.findall(logs[0])
    if len(result) != 1 or len(pressure) != 1:
        raise RuntimeError("Missing RESULT or PRESSURE_SOLVE line")
    result, pressure = fields(result[0]), fields(pressure[0])
    expected = dict(dynamics=launch["dynamics"], float="Float32", size=launch["size"], partition=launch["partition"],
                    gpus=str(gpus), steps=str(TIME_STEPS), fields_finite="true",
                    communication="NCCL" if launch["distributed"] else "SERIAL")
    differences = {key: result.get(key) for key, value in expected.items() if result.get(key) != value}
    if differences:
        raise RuntimeError(f"RESULT differs from the plan: {differences}")
    if int(pressure["calls"]) != PRESSURE_SOLVES:
        raise RuntimeError("Wrong number of pressure solves")
    seconds = float(result["seconds_per_step"])
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(float(result["max_abs_w"])):
        raise RuntimeError("Invalid timing or max |w|")
    return dict(seconds_per_step=seconds, max_abs_w=float(result["max_abs_w"]),
                pressure_solve_ms={key: float(pressure[key]) for key in ("mean_ms", "median_ms", "min_ms", "max_ms")},
                hosts=sorted({host for host, _ in placements}), gpu_uuids=sorted(uuid for _, uuid in placements),
                final_device_memory_bytes=max(device_memory))


def run_launch(study, config, launch):
    directory = study / "launches" / launch["layout"] / launch["name"]
    if directory.exists():
        shutil.rmtree(directory)  # an earlier, incomplete attempt
    directory.mkdir(parents=True)
    status = dict(launch=launch, state="running", started=timestamp(), job_id=os.environ.get("SLURM_JOB_ID"))
    write_json(directory / "status.json", status)
    try:
        check_frozen(study)
        command = launch_command(config, launch, directory)
        (directory / "command.sh").write_text(shlex.join(command) + "\n")
        with (directory / "launcher.log").open("w") as handle:
            returncode = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                                        timeout=LAUNCH_MINUTES * 60 + 120).returncode
        status["returncode"] = returncode
        if returncode:
            raise RuntimeError(f"srun exit code {returncode}")
        check_hardware(directory, launch["gpus"])
        check = check_validation if launch["kind"] == "validation" else check_timing
        status["result"] = check(launch, directory)
        status["result"]["peak_memory_mib_per_gpu"] = peak_memory(directory)
        check_frozen(study)
        status["state"] = "COMPLETE"
    except Exception as error:
        status.update(state="FAILED", error=str(error))
    finally:
        status["finished"] = timestamp()
        write_json(directory / "status.json", status)
    return status


def check_environments(study, config, directory):
    """Record, for each version, which Oceananigans it loads and whether it has batched_transpose!."""
    code = ('using Oceananigans, Breeze, CUDA, MPI; using Oceananigans.Solvers: Solvers; '
            'println("ENVIRONMENT_CHECK oceananigans=", pathof(Oceananigans), " version=", pkgversion(Oceananigans), '
            '" batched_transpose=", isdefined(Solvers, :batched_transpose!), " breeze=", pathof(Breeze), '
            '" cuda_functional=", CUDA.functional(), " devices=", length(CUDA.devices()), '
            '" device=", replace(CUDA.name(CUDA.device()), " " => "_"))')
    checks = {}
    for version in VERSIONS:
        command = ["julia", "--startup-file=no", "--threads=1", f"--project={config['environments'][version]}", "-e", code]
        output = subprocess.run(srun(config, 1, *command), capture_output=True, text=True, timeout=1200)
        (directory / f"environment_check_{version}.log").write_text(output.stdout + output.stderr)
        found = CHECK.findall(output.stdout)
        if output.returncode or len(found) != 1:
            raise RuntimeError(f"Environment check of {version} failed; see environment_check_{version}.log")
        checks[version] = fields(found[0])
    expected = {"before": ("false", "/packages/Oceananigans/"), "after": ("true", config["oceananigans"])}
    for version, (batched, location) in expected.items():
        check = checks[version]
        if (check["batched_transpose"] != batched or location not in check["oceananigans"]
                or check["version"] != OCEANANIGANS_VERSION or not check["breeze"].startswith(config["breeze"])
                or check["cuda_functional"] != "true" or "H100" not in check["device"]):
            raise RuntimeError(f"{version} environment loads the wrong packages or GPU: {check}")
    write_json(directory / "environment_check.json", checks)


def run(study, layout):
    config = read_json(study / "config.json")
    launches = read_json(study / "plan.json")[layout]
    directory = study / "allocations" / layout
    allocation = dict(layout=layout, job_id=os.environ.get("SLURM_JOB_ID"), started=timestamp(), state="running")
    write_json(directory / f"status_{allocation['job_id']}.json", allocation)
    try:
        check_frozen(study)
        environment = 'module -t list 2>&1; julia --version; scontrol show job "$SLURM_JOB_ID"; nvidia-smi topo -m'
        with (directory / f"environment_{allocation['job_id']}.log").open("w") as handle:
            subprocess.run(["bash", "-c", environment], stdout=handle, stderr=subprocess.STDOUT)
        check_environments(study, config, directory)
        failures_in_a_row = 0
        for launch in launches:
            previous = study / "launches" / layout / launch["name"] / "status.json"
            if previous.exists() and read_json(previous)["state"] == "COMPLETE":
                continue
            print(f"{timestamp()} START {launch['name']}", flush=True)
            status = run_launch(study, config, launch)
            print(f"{timestamp()} {status['state']} {launch['name']} {status.get('error', '')}", flush=True)
            failures_in_a_row = 0 if status["state"] == "COMPLETE" else failures_in_a_row + 1
            # Stop rather than spend a whole-node allocation on a broken setup; resubmitting resumes.
            if failures_in_a_row == MAXIMUM_FAILURES_IN_A_ROW:
                raise RuntimeError(f"{failures_in_a_row} launches in a row failed; stopping this allocation")
        states = [read_json(study / "launches" / layout / launch["name"] / "status.json")["state"] for launch in launches]
        allocation["state"] = "COMPLETE" if all(state == "COMPLETE" for state in states) else "FINISHED_WITH_FAILURES"
    except Exception as error:
        allocation.update(state="FAILED", error=str(error))
        print(f"Allocation failed: {error}", flush=True)
    finally:
        allocation["finished"] = timestamp()
        write_json(directory / f"status_{allocation['job_id']}.json", allocation)
    return 0 if allocation["state"] == "COMPLETE" else 1


def collect(study):
    """Gather every launch's status into runs.json and validation.json, and the timings into measurements.csv."""
    plan = read_json(study / "plan.json")
    runs, validations = [], []
    for layout, launches in plan.items():
        for launch in launches:
            path = study / "launches" / layout / launch["name"] / "status.json"
            status = read_json(path) if path.exists() else dict(launch=launch, state="NOT_RUN")
            if status["state"] == "running":
                status["state"] = "UNFINISHED"
            entry = dict(launch, **{key: value for key, value in status.items() if key != "launch"})
            (validations if launch["kind"] == "validation" else runs).append(entry)
    write_json(study / "runs.json", runs)
    write_json(study / "validation.json", validations)
    with (study / "measurements.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["name", "version", "dynamics", "layout", "gpus", "distributed", "size", "partition",
                         "time_step", "repetition", "seconds_per_step", "pressure_solve_mean_ms",
                         "pressure_solve_median_ms", "pressure_solve_min_ms", "pressure_solve_max_ms", "max_abs_w",
                         "peak_memory_mib_max_gpu", "hosts", "state"])
        for run in runs:
            result = run.get("result", {})
            pressure = result.get("pressure_solve_ms", {})
            peaks = result.get("peak_memory_mib_per_gpu") or [""]
            writer.writerow([run["name"], run["version"], run["dynamics"], run["layout"], run["gpus"],
                             str(run["distributed"]).lower(), run["size"], run["partition"], run["time_step"],
                             run["repetition"], result.get("seconds_per_step", ""), pressure.get("mean_ms", ""),
                             pressure.get("median_ms", ""), pressure.get("min_ms", ""), pressure.get("max_ms", ""),
                             result.get("max_abs_w", ""), peaks[0], " ".join(result.get("hosts", [])), run["state"]])
    complete = sum(entry["state"] == "COMPLETE" for entry in runs + validations)
    print(f"{complete}/{len(runs) + len(validations)} launches COMPLETE "
          f"({sum(r['state'] == 'COMPLETE' for r in runs)}/{len(runs)} timing, "
          f"{sum(v['state'] == 'COMPLETE' for v in validations)}/{len(validations)} validation)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("study", type=Path)
    preparation.add_argument("--oceananigans", type=Path, required=True,
                             help="Checkout of the Oceananigans fork that contains OCEANANIGANS_COMMIT")
    submission = commands.add_parser("submit")
    submission.add_argument("study", type=Path)
    submission.add_argument("layouts", nargs="*", help=f"Layouts to submit (default: all of {', '.join(LAYOUTS)})")
    worker = commands.add_parser("run")
    worker.add_argument("study", type=Path)
    worker.add_argument("layout", choices=list(LAYOUTS))
    commands.add_parser("collect").add_argument("study", type=Path)
    arguments = parser.parse_args()
    study = arguments.study.resolve()
    if arguments.action == "prepare":
        prepare(study, arguments.oceananigans.resolve())
    elif arguments.action == "submit":
        unknown = set(arguments.layouts) - set(LAYOUTS)
        if unknown:
            parser.error(f"unknown layouts {sorted(unknown)}")
        submit(study, arguments.layouts or list(LAYOUTS))
    elif arguments.action == "run":
        return run(study, arguments.layout)
    else:
        collect(study)
    return 0


if __name__ == "__main__":
    sys.exit(main())
