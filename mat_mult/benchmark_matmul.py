#!/usr/bin/env python3
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SCHEME = "ultra_honk"
projects = sorted(p for p in (ROOT / "benchmarks").glob("matmul_*")
                  if (p / "Nargo.toml").is_file())

if not projects:
    raise SystemExit("No Nargo projects found in benchmarks/")
if not (ROOT.parent.parent / "Noir-SSFP" / "Nargo.toml").is_file():
    raise SystemExit("Place Noir-SSFP next to the ssfp_matmul_projects folder.")
for command in ("/usr/bin/time", "nargo", "bb"):
    if not shutil.which(command):
        raise SystemExit(f"Required command not found: {command}")

env = {**os.environ, "LC_ALL": "C"}

with TemporaryDirectory() as tmp, (ROOT / "matmul_results.csv").open("w", newline="") as f:
    timing = Path(tmp) / "time.txt"
    writer = csv.writer(f)
    writer.writerow(["batch_size", "mode", "block_size", "grouping_size",
                     "compile_time_s", "compile_peak_ram_kib",
                     "acir_opcodes", "bb_gates", "status"])

    for i, project in enumerate(projects, 1):
        batch, mode, block, group = map(int, project.name.split("_")[2::2])
        print(f"[{i}/{len(projects)}] {project.name}", flush=True)

        seconds = ram = acir = gates = ""
        try:
            timing.unlink(missing_ok=True)
            result = subprocess.run(
                ["/usr/bin/time", "-o", str(timing), "-f", "%e %M",
                 "nargo", "compile", "--silence-warnings", "--force"],
                cwd=project, env=env, stdout=subprocess.DEVNULL,
            )
            if timing.exists():
                seconds, ram = timing.read_text().splitlines()[-1].split()
            result.check_returncode()

            result = subprocess.run(
                ["bb", "gates", "-s", SCHEME, "-b", f"target/{project.name}.json"],
                cwd=project, env=env, text=True, stdout=subprocess.PIPE,
                check=True,
            )
            output = result.stdout
            functions = json.loads(output[output.index("{"):output.rindex("}") + 1])["functions"]
            acir = sum(fn["acir_opcodes"] for fn in functions)
            gates = sum(fn["circuit_size"] for fn in functions)
            status = "PASS"
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as e:
            status = f"FAIL: {e}"
            print(status, flush=True)

        writer.writerow([batch, mode, block, group, seconds, ram, acir, gates, status])
        f.flush()

print("Results saved to matmul_results.csv")
