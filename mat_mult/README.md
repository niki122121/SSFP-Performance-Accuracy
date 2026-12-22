# SSFP matrix multiplication benchmarks

This benchmark suite evaluates the **compilation scalability of SSFP's matrix-multiplication implementations**, rather than the runtime performance of matrix multiplication. It isolates the largest matrix product in the fully connected neural network (FCNN) experiment: multiplication of a `BATCH_SIZE × 784` matrix by a `784 × 64` matrix, for batch sizes of 4, 8, 16, 32, and 64.

The main objective is to determine how different strategies for constructing intermediate matrix-multiplication expressions affect **compilation time and peak resident memory (RSS)**. Peak compilation memory is the primary selection criterion: high memory requirements can prevent compilation altogether, whereas longer compilation times may still be tolerable. We also record circuit size to check whether changes to the compilation strategy alter the generated circuit.

## Implementations and parameter sweep

The three modes compute the same matrix product but organize intermediate expressions differently:

- **Mode 0 — baseline:** conventional nested-loop matrix multiplication, without intermediate accumulator materialization.
- **Mode 1 — accumulator materialization:** periodically applies Noir's `std::as_witness` to the running accumulator, at intervals determined by the block size.
- **Mode 2 — independent partial sums:** computes and materializes separate partial sums before combining them. This mode also supports grouping output columns so that input elements can be reused across multiple accumulators.

The suite covers **130 configurations**: 26 per batch size, across five batch sizes (`4`, `8`, `16`, `32`, `64`). The configurations are:

- **Mode 0:** one baseline project per batch size. Its project name uses block size `64` and grouping `8`, but these parameters do not affect this mode.
- **Mode 1:** block sizes `8`, `16`, `32`, `64`, and `128`. Its project names use grouping `8`, which is not an active parameter for this mode.
- **Mode 2:** all combinations of block sizes `8`, `16`, `32`, `64`, and `128` with output-column grouping sizes `1`, `2`, `4`, and `8`.

Each configuration is an independent Nargo binary project under `benchmarks/`, named according to its batch size, mode, block size, and grouping. The project's package name matches its directory name. Every project declares the same local SSFP dependency:

```toml
ssfp = { path = "../../../../Noir-SSFP" }
```

Each `main.nr` specifies matrices with dimensions `BATCH_SIZE × 784` and `784 × 64`. The corresponding `Prover.toml` contains zero-filled matrices of those dimensions, but **the runner does not use these inputs**: the sweep measures compilation and circuit size only, not witness execution, matrix-product accuracy, or proving performance.

## Running the benchmark

From the suite directory, run:

```bash
python3 benchmark_matmul.py
```

The runner executes each configuration **once, sequentially**. For each project, it forces recompilation, measures wall-clock compilation time and peak RSS, and invokes `bb gates` with UltraHonk to obtain the ACIR opcode count and the unpadded Barretenberg gate count.

Results are written incrementally to `matmul_results.csv`, which is overwritten when a new benchmark run starts. Failed configurations are recorded without stopping the rest of the sweep. Compiled `target` directories are retained. The runner does not modify source files or generate witnesses or proofs. Individual Nargo projects can also be compiled or executed separately.

Because each case is measured once, the results below are **individual measurements**, not means over repetitions. Measurements may vary with the hardware, software versions, and available system resources.

## Compilation results

For each batch size and mode, the table reports the configuration with the **lowest measured peak compilation RSS** in the sweep. The baseline has no applicable tuning parameters. Times are in seconds, memory is peak RSS in GiB, and gate counts are unpadded Barretenberg gates.

| Batch size | Mode | Block size | Column grouping | Compilation time (s) | Peak RSS (GiB) | BB gates |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | — | — | 18.57 | 3.255 | 200,977 |
| 4 | 1 | 64 | — | 17.44 | 0.681 | 200,977 |
| 4 | **2** | **32** | **4** | **15.23** | **0.453** | 200,977 |
| 8 | 0 | — | — | 36.50 | 6.407 | 401,937 |
| 8 | 1 | 64 | — | 35.99 | 1.292 | 401,937 |
| 8 | **2** | **16** | **8** | **30.84** | **0.842** | 401,937 |
| 16 | 0 | — | — | 81.12 | 12.718 | 803,857 |
| 16 | 1 | 64 | — | 78.49 | 2.498 | 803,857 |
| 16 | **2** | **16** | **8** | **63.86** | **1.573** | 803,857 |
| 32 | 0 | — | — | 174.52 | 25.358 | 1,607,697 |
| 32 | 1 | 64 | — | 169.18 | 5.031 | 1,607,697 |
| 32 | **2** | **16** | **4** | **143.04** | **3.124** | 1,607,697 |
| 64 | 0 | — | — | **Failed** | 30.033 | — |
| 64 | 1 | 64 | — | 371.59 | 9.946 | 3,215,377 |
| 64 | **2** | **16** | **4** | **311.36** | **6.222** | 3,215,377 |

**Failed** indicates that compilation did not complete because of excessive memory usage. The 30.033 GiB shown for the failed baseline is the peak RSS observed before failure; no completed compilation time or gate count is available. An em dash indicates a parameter or result that is not applicable or unavailable. Bold identifies the minimum-RSS configuration at each batch size.

## Interpretation and configuration selection

Both materialization strategies substantially reduce compiler memory consumption compared with the baseline, and **mode 2 achieves the lowest peak RSS for every tested batch size**.

At batch size 32, the minimum-RSS mode 2 configuration reduces peak memory from **25.358 GiB to 3.124 GiB** (approximately **87.7% less**) and compilation time from **174.52 s to 143.04 s**. At batch size 64, the baseline fails after reaching approximately **30 GiB** of RSS, whereas modes 1 and 2 compile successfully, using **9.946 GiB** and **6.222 GiB**, respectively. The reported mode 2 configuration also compiles approximately **16.2% faster** than mode 1 at this batch size.

For each batch size, all configurations that compile successfully produce **identical ACIR opcode and Barretenberg gate counts**. The improvements therefore arise from how intermediate expressions are organized and materialized during compilation, **not from reducing the complexity of the resulting arithmetic circuit**. This experiment isolates compilation behavior; it does not establish a corresponding reduction in witness-generation or proof-generation costs.

For the isolated `64 × 784` by `784 × 64` product, **mode 2, block size 16, grouping 4** is the configuration with the lowest measured peak RSS. The full FCNN experiment used **mode 2, block size 16, grouping 8**. These should not be conflated: the standalone benchmark identifies the minimum-memory configuration for one matrix product, while the FCNN measurement concerns an entire training circuit with additional operations.

The complete per-configuration sweep, including configurations not shown in the summary table, is available in `matmul_results.csv` after running the benchmark.
