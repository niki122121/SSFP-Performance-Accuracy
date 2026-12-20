# Normalization Benchmarks

Benchmarks for **Min-Max normalization** and **Z-score normalization**, each implemented using both raw `SSFP` operations and `SSFP_MATRIX`.

## Selecting an Implementation

Uncomment the implementation you want to profile and comment out all others. Only one implementation should be active at a time.

## Running Benchmarks

### Full Profiling

Run the following command to perform a complete performance analysis.

```bash
./test_deep.sh
```

The script collects the following metrics.

| Stage | Metrics |
|-------|---------|
| ACIR | Opcode count |
| Barretenberg (`bb`) | Gate count |
| Compilation | Time and RAM usage |
| Execution | Time and RAM usage |
| Verification key generation | Time and RAM usage |
| Proof generation | Time and RAM usage |

### Average Compilation Performance

Run multiple compilations to measure average compilation time and peak memory usage.

```bash
./test_avg.sh <N>
```

Where `N` is the total number of compilation runs (`N ≥ 2`).

The first run is excluded as a warm-up, and statistics are computed over the remaining `N - 1` runs.

**Example**

```bash
./test_avg.sh 11
```

This performs 11 compilations and reports statistics for the last 10 runs.