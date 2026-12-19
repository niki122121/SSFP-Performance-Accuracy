# SSFP matrix multiplication benchmarks

All 130 cases are independent Nargo binary projects. They are grouped
under benchmarks/ and named by batch size, mode, block size and grouping.

Each project uses exactly:

    ssfp = {path = "../../../../Noir-SSFP"}

The project package name is its directory name. Each Prover.toml contains
zero-filled matrices of the dimensions specified in main.nr:
a is BATCH_SIZE by 784; b is 784 by 64. The benchmark runner does not use
these inputs because it measures compilation and circuit size only.

The sweep contains five batch sizes (4, 8, 16, 32, 64):
- Mode 0: block 64 and grouping 8 (fixed).
- Mode 1: five block sizes (8, 16, 32, 64, 128); grouping 8 (fixed).
- Mode 2: five block sizes (8, 16, 32, 64, 128) and four grouping sizes
  (1, 2, 4, 8).

Run from the suite directory:

    python3 benchmark_matmul.py

The runner executes each case once, sequentially. It forces compilation,
measures wall-clock time and peak RAM, then calls bb gates with UltraHonk
to obtain ACIR opcodes and unpadded Barretenberg gates. The CSV is written
incrementally to matmul_results.csv and overwritten on a new run.
Failures are recorded and the runner proceeds to the next project.
Compiled target directories are retained. The runner does not modify
source files or generate witnesses/proofs.

Each project can also be compiled or executed independently
