# SSFP normalization benchmarks

16 independent Noir projects: min-max and z-score normalization, each with
raw SSFP arrays and SSFP_MATRIX, for N = 10, 100, 1000, 10000.

The source is taken from the supplied implementations; only the selected
function/imports and N differ. Both variants retain their explicit input
checks, context configuration, and original SSFP_CTX_SOLVE arguments.

## Directory structure

The dependency is set to the most recently requested path:

    ssfp = {path = "../../../../Noir-SSFP"}

For example:

    workspace/
      Noir-SSFP/
        Nargo.toml
      experiments/
        ssfp_normalization_benchmarks/
          benchmark_normalization.py
          benchmarks/
            min_max_array_10/
              Nargo.toml
              Prover.toml
              src/main.nr
            ...

If your layout differs, change the dependency path in the manifests;
the Python script checks the paths from the manifests themselves.

Each Prover.toml contains N field values alternating between 65536 and
196608 (representing 1 and 3 with 16 fractional bits). Nonconstant data
avoids a zero range or zero variance. Inputs are not used in the
compilation-only benchmark.

## Run

    cd ssfp_normalization_benchmarks
    python3 benchmark_normalization.py

Or in the background:

    nohup python3 -u benchmark_normalization.py > benchmark.log 2>&1 &

Requirements: Python 3.11+ (standard library only), nargo, bb, GNU time.

The runner sequentially attempts 40 forced compilations for each project
(640 compilations altogether). GNU time records wall-clock time in seconds
and peak RSS in KiB. bb gates runs once after the first successful
compilation in each configuration. No witness generation, VK generation,
or proving is performed.

- normalization_results.csv: one row per configuration, ACIR opcodes and
  BB gates, mean and sample standard deviation (n-1) for successful
  compilation measurements, attempted/successful/failed counts and status.
- normalization_runs.csv: individual compilation time/RAM and status
  for each attempt, plus the circuit counts from the single gates call.

Failed compilation attempts are recorded in the raw CSV and not included
in the statistics. A missing standard deviation means fewer than two
successful measurements. Errors do not stop the remaining attempts or
projects. Both CSVs are flushed incrementally; starting the script again
overwrites the results. There is no resume mode or timeout.

The source is not modified and target folders are retained.
