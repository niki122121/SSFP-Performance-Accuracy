#!/usr/bin/env python3
import csv
import json
import os
import shutil
import statistics
import subprocess
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
REPEATS = 40
SCHEME = "ultra_honk"

projects = [
    ROOT / "benchmarks" / f"{operation}_{variant}_{n}"
    for operation in ("min_max", "zscore")
    for variant in ("array", "matrix")
    for n in (10, 100, 1000, 10000)
]

# Resolve the dependency from each manifest, so changing it does not
# require changing this script.
for project in projects:
    manifest = tomllib.loads((project / "Nargo.toml").read_text())
    dependency = manifest["dependencies"]["ssfp"]["path"]
    if not (project / dependency / "Nargo.toml").is_file():
        raise SystemExit(f"SSFP dependency not found: {(project / dependency).resolve()}")
for command in ("/usr/bin/time", "nargo", "bb"):
    if not shutil.which(command):
        raise SystemExit(f"Required command not found: {command}")

env = {**os.environ, "LC_ALL": "C"}


def mean(values):
    return statistics.mean(values) if values else ""


def std(values):
    return statistics.stdev(values) if len(values) >= 2 else ""


with TemporaryDirectory() as tmp, \
     (ROOT / "normalization_results.csv").open("w", newline="") as summary_file, \
     (ROOT / "normalization_runs.csv").open("w", newline="") as runs_file:

    timing = Path(tmp) / "time.txt"
    summary = csv.writer(summary_file)
    raw = csv.writer(runs_file)
    summary.writerow([
        "operation", "variant", "N", "acir_opcodes", "bb_gates",
        "compile_time_s_mean", "compile_time_s_stddev",
        "compile_peak_ram_kib_mean", "compile_peak_ram_kib_stddev",
        "attempted_runs", "successful_runs", "failed_runs", "status",
    ])
    raw.writerow([
        "operation", "variant", "N", "run",
        "compile_time_s", "compile_peak_ram_kib", "acir_opcodes", "bb_gates",
        "compile_status", "gates_status",
    ])
    summary_file.flush()
    runs_file.flush()

    for i, project in enumerate(projects, 1):
        operation, variant, n = project.name.rsplit("_", 2)
        times, rams = [], []
        acir = gates = ""
        gate_attempted = False

        for run in range(1, REPEATS + 1):
            print(f"[{i}/{len(projects)}] {project.name} run {run}/{REPEATS}", flush=True)
            seconds = ram = ""
            compile_status = "PASS"
            gates_status = ""
            timing.unlink(missing_ok=True)

            try:
                result = subprocess.run(
                    ["/usr/bin/time", "-o", str(timing), "-f", "%e %M",
                     "nargo", "compile", "--silence-warnings", "--force"],
                    cwd=project, env=env, stdout=subprocess.DEVNULL,
                )
                if timing.exists():
                    seconds, ram = map(float, timing.read_text().splitlines()[-1].split())
                    ram = int(ram)
                result.check_returncode()
                if seconds == "" or ram == "":
                    raise ValueError("Missing GNU time measurements")
                times.append(seconds)
                rams.append(ram)
            except (subprocess.CalledProcessError, OSError, ValueError, IndexError) as e:
                compile_status = f"FAIL: {e}"
                print(compile_status, flush=True)

            # Circuit counts are deterministic for the same source and toolchain.
            # Obtain them once, after the first successful compilation.
            if compile_status == "PASS" and not gate_attempted:
                gate_attempted = True
                try:
                    result = subprocess.run(
                        ["bb", "gates", "-s", SCHEME, "-b", f"target/{project.name}.json"],
                        cwd=project, env=env, text=True, stdout=subprocess.PIPE,
                        check=True,
                    )
                    output = result.stdout
                    functions = json.loads(output[output.index("{"):output.rindex("}") + 1])["functions"]
                    if not functions:
                        raise ValueError("No functions in bb gates output")
                    acir = sum(fn["acir_opcodes"] for fn in functions)
                    gates = sum(fn["circuit_size"] for fn in functions)
                    gates_status = "PASS"
                except (subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError) as e:
                    acir = gates = ""
                    gates_status = f"FAIL: {e}"
                    print(gates_status, flush=True)

            raw.writerow([operation, variant, n, run, seconds, ram,
                          acir if gates_status == "PASS" else "",
                          gates if gates_status == "PASS" else "",
                          compile_status, gates_status])
            runs_file.flush()

        successes = len(times)
        status = "PASS" if successes == REPEATS and acir != "" and gates != "" else (
            "FAIL" if successes == 0 else "PARTIAL"
        )
        summary.writerow([operation, variant, n, acir, gates,
                          mean(times), std(times), mean(rams), std(rams),
                          REPEATS, successes, REPEATS - successes, status])
        summary_file.flush()

print("Results saved to normalization_results.csv and normalization_runs.csv")
