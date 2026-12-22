# Noir numerical-arithmetic benchmarks — standalone projects

All **119 runnable circuits are real, separate Noir projects**, already present
with `src/main.nr`, `Nargo.toml`, and `Prover.toml`. The only Python file,
`benchmark.py`, discovers and runs these existing projects, times the toolchain,
and writes CSVs. It never writes, regenerates or rewrites any Noir source,
manifest or input file. Edit a project's files directly if needed.

## Tables reported in the paper

The benchmark tables reported in the original paper are collected in the file `Noir_SSFP_Tables`. The sections below document the benchmark projects, measurement procedure, and output files used to reproduce the results.

## Setup

All SSFP manifests already use `ssfp = { path = "../../../Noir-SSFP" }`.
For an existing SSFP checkout elsewhere, a symlink named Noir-SSFP beside the
script is sufficient. No generator or setup script is required. Each benchmark
may be executed directly, for example:

```bash
cd ssfp_operations/ssfp_ln_fast_checked
nargo check
nargo execute
cd ../..
```

The target toolchain is Noir/Nargo 1.0.0 (compiler commit
275d3ab1a5c916c6ea73e8d6b943f685f574500c), Barretenberg 6.0.0, UltraHonk.
Requirements: Python 3.11+ (standard library only), native Linux, GNU time,
nargo and bb. Sparq stays pinned to its original Git dependency,
`sparq-org/noir_IEEE754` tag `v0.11.0`, so it must be reachable or cached.
The other five third-party libraries are included locally, with their previous
compatibility adaptations where applicable. See the per-library provenance notes below. 

## Running

From the root of the archive:

```bash
nargo --version
bb --version
python3 benchmark.py --list
python3 benchmark.py --check-only --output preflight
python3 benchmark.py --operation addition --repeats 1 --output smoke
python3 benchmark.py --output results_full
```

Full runs default to 40 repeats; check-only defaults to 1. Every invocation
creates a fresh output directory (use a unique name). The `--list` command
requires no toolchain or SSFP copy. The script runs the already existing
projects directly from their folders. **Existing target/ directories in
selected benchmark projects are deleted before each measured run** to force
fresh circuit/VK/proof artifacts and deleted afterwards to control disk usage.
`--keep-target` retains only the last run's artifacts, not previous artifacts.

For long runs, use a persistent terminal such as tmux. Warm dependency/CRS
caches separately if needed; the smoke run above is one way to start.
Run sequentially on an otherwise idle machine, with consistent thread settings.
The runner does not change the toolchain, shared caches or thread configuration.

Examples:

```bash
python3 benchmark.py --library ssfp --operation ln --repeats 1
python3 benchmark.py --library noir_mpc --operation comparison_equals --repeats 1
python3 benchmark.py --library ssfp --mode precise --checks checked
python3 benchmark.py --operation sum_of_products --operation product_of_sums --n 100
python3 benchmark.py --library ssfp --operation sum_of_products --mode reset --output results_sop_reset
python3 benchmark.py --library wad
```

Filters are repeatable (OR within a filter, AND across filters). The supported
library identifiers are fixedPoint, fraction, noir_mpc, sparq, wad, zkfloat,
ssfp. Modes: default/fast/precise/reset. Checks: native/checked/unchecked.
Executable overrides: --nargo, --bb, --time (GNU time).
Proof verification is enabled by default; --no-verify is diagnostic only.

### Resume

CSV rows and means are saved incrementally after every finished run. To resume,
use the same flags as the original run, replacing --output with --resume:

```bash
python3 benchmark.py --resume results_full
```

The runner validates selection, script and project sources/inputs, dependency
fingerprints, environment and toolchain against the original metadata. It refuses
to pool changed sources or settings. Completed attempts, including failed attempts,
are not silently retried; an incomplete run without a raw CSV row is retried and
its previous logs retained. The source projects are shared so only one runner
may operate on this suite at a time. Both known failing Fraction N=1000
composites have no project folder and are always skipped even if manually added.

## SSFP settings

W=32, D=16, inversion precision P=1, initial level L=1 (except reset-intensive SOP), unknown compile-time
metadata, priority mode 0 and zero-aware comparison disabled. All 17 operations/sizes
are evaluated with and without explicit input `.check()` during initialization.
For only inversion, division and natural logarithm, both configurations are generated:

| Setting | Fast | Precise |
|---|---|---|
| CTX_LAZY_ZERO_ADJUST | true | false |
| CTX_RESET_ROUND | false | true |
| CTX_INV_ROUND | false | true |
| CTX_LN_LAZY_BOUNDS | true | false |

All other standard SSFP cases are labeled `default` and use the exact fast
configuration (no duplicate precise cases). The fast/precise mode changes all four
flags together; it is an end-to-end configuration comparison, not an isolation of
individual flags.

Six additional SOP projects (N=10,100,1000, checked and unchecked) use
`SSFP::init(10, ...)` for both operand arrays instead of level 1. This is the
reset-intensive version (SSFP-CR / SSFP-UR): the input levels are chosen to
force a reset after each product, without inserting explicit reset calls or
changing the precision, flags, metadata, input values or accumulation order.
The runner records `operation=sum_of_products`, `mode=reset`, and the
corresponding `checks`. The usual level-1 SOP projects are unchanged and use
`mode=default`. The full benchmark includes both; use `--mode reset` to select
only the six new projects.

All direct benchmarks apply the operation to N=100 independent private inputs/pairs
and return an array of N public outputs. SOP/POS run at N=10,100,1000, starting from
the first term (no constant identity or extra operation), and return one scalar public
result. SSFP uses `.eq`, `.gt`, `.abs`, `.sqrt`, `.exp`, `.ln` and `.inv`,
and `SSFP_PUSH_OUTPUT`/ `SSFP_PUSH_OUTPUTS` exactly as in the corrected prior
generator. All prover inputs remain the previous numerical zero/one encodings:
inversion denominator is one, division numerator zero and denominator one,
log input is exactly raw Field 131072 (2^17), everything else zero. Fraction's
internal denominator is always one. SSFP's encoded numerical one is 65536. The log input is exactly 131072. No new arithmetic implementation
or output-correctness assertion has been added. Proof verification is not a numerical
accuracy or soundness audit, and zero-heavy input may influence witness runtime.

## Operation audit (existing paper operation set only)

All bundled local sources were reviewed, including the MPC quantized and utility
modules. The prior direct operation suite was complete **except for NFP and MPC
equality**, added here as canonical single-field equality (public `Quantized.x`,
analogous to the existing WAD field equality). No explicit new arithmetic algorithm
is introduced.

| Operation | NFP | MPC | Fraction | WAD | ZKFloat | IEE | SSFP |
|---|---|---|---|---|---|---|---|
| Addition | yes | yes | yes | yes | yes | yes | yes |
| Subtraction | yes | yes | yes | yes | yes | yes | yes |
| Multiplication | yes | yes | yes | yes | yes | yes | yes |
| Inversion | via div | — | yes | via div | via div | via div | yes |
| Division | yes | — | yes | yes | yes | yes | yes |
| Equality | field | field | compare | field | — | yes | yes |
| Greater-than | Ord | Ord | compare | — | — | yes | yes |
| Absolute value | — | — | — | — | — | yes | yes |
| Square root | — | — | unconstrained only | — | — | yes | yes |
| Exponential | — | — | — | — | — | — | yes |
| Natural log | — | — | — | — | — | — | yes |
| SOP and POS | yes | yes | yes (10,100) | yes | yes | yes | yes |

- NFP and MPC: the public struct field `x` contains the scaled encoded number;
  equality tests compare it directly. No additional validation is inserted. NFP
  supplies `Div`; MPC explicitly omits division and thus cannot supply inversion.
  Both supply `Ord`; existing greater-than expressions retained. Neither exposes
  an absolute value, square root, exponential or log implementation.
- Fraction: `compareFraction` returns the library comparison code (0 equal, 1
  greater). An explicit `pub unconstrained fn sqrt(x: Fraction, passes: u8)`
  exists but is NOT a constrained square-root implementation: using its witness
  result without verifying the relation does not prove a square root. It is
  intentionally not included as comparable arithmetic, and we did not invent
  constraints. Fraction's sin, cos, integer powers, floor, ceiling, increment,
  decrement, etc. are outside the agreed operation set.
- WAD: `wad_add/sub/mul/div` are present. WAD's equality is the original Field
  equality exception. The representation is unsigned but no explicit abs
  operation exists, so we do not invent one. `wad_mul_div` is a distinct ternary
  operation outside the agreed set.
- ZKFloat: only public addFloats, subFloats, mulFloats, divFloats;
  invert by division of numerical one as before. Raw struct-field equality
  would not compare equivalent numerical values with different mantissas and
  exponents, so equality and comparison are not invented. Private ReLU/truncate
  helpers are not the requested operations.
- IEE (Sparq): retained the original successful f64 circuit entry points and
  pinned dependency (v0.11.0). The public upstream README lists arithmetic,
  comparisons, abs and sqrt but no exp/ln (https://github.com/sparq-org/noir_IEEE754).
  The exact tag's source was not included in the archive and was not accessible
  for independent inspection here; this is the one coverage-audit limitation.
- SSFP: API as supplied by the library author; the actual SSFP library is not in
  the archives and must be provided separately.

| Library | Direct runnable | Composite runnable | Runnable total |
|---|---:|---:|---:|
| NFP | 7 | 6 | 13 |
| MPC | 5 | 6 | 11 |
| Fraction | 7 | 4 | 11 |
| WAD | 6 | 6 | 12 |
| ZKFloat | 5 | 6 | 11 |
| IEE | 9 | 6 | 15 |
| SSFP | 28 | 18 | 46 |
| **Total** | **67** | **52** | **119** |

119 runnable cases × 40 repeats = **4,760 full stage pipelines**. Two excluded
Fraction cases (SOP/POS N=1000) are separately recorded, zero attempts.

## Compatibility and provenance

Each comparison-library folder has a short README with the upstream repository
and the known local changes. Existing upstream READMEs and licenses are preserved.

| Comparison library | Provenance and adaptations |
|---|---|
| NFP | [README](fixedPoint_operations/README.md) (base commit and division/visibility edits) |
| MPC | [README](noir_mpc_operations/README.md) (verified unmodified at archived commit) |
| Fraction | [README](fraction_operations/README.md) (runtime globals, identical local copies) |
| WAD | [README](wad_operations/README.md) (Aztec dependency and test logging removed) |
| ZKFloat | [README](zkfloat_operations/README.md) (visibility and explicit casts) |
| IEEE / Sparq | [README](sparq_operations/README.md) (unchanged pinned Git dependency) |
| SSFP | [README](ssfp_operations/README.md) (externally supplied library; level-10 SOP variants) |

The NFP, MPC and WAD vendored library directories also contain their own
`README.benchmark.md` files.

All external circuit templates except the two new equality cases are the old
benchmark projects' main.nr entry points, with N substituted for the composite size.
The two bundled Quantized libraries, WAD files, Fraction module and ZKFloat module
are copied from the supplied, previously working benchmark archive. No new
algorithm or compatibility edits are made in this update: all existing source
files are byte-for-byte unchanged. Git history and generated
target folders are not needed and are not bundled. The previous manual fixes are
preserved in the copied files, not applied as speculative patches at runtime:

- WAD uses the **local** fixed wad-lib and the manifest has no Aztec Git dependency.
  The Aztec test-logging removal and prior compatibility work are already inside
  the supplied source. No remote WAD version is used.
- Fraction's MAX, MIN, ZERO, ONE and NEGATIVE_ONE are already runtime-compatible
  `pub global` declarations rather than `pub comptime global`. All 13 copies
  in the original archive were identical; the exact fixed source is already included in every Fraction project.
- NFP retains the public-module/native-u128 division adaptations recorded in its
  provenance README. MPC was verified unmodified relative to its archived Git
  commit. ZKFloat retains its existing visibility and explicit-cast adaptations;
  all local copies are identical. Sparq retains its original pinned tag.
- Each project's manifest points to the correct copy, and its stored Prover.toml
  retains the exact previous inputs. All SSFP sources are already materialized with
  the requested configuration changes and additional log variants.

## Output files and profiling semantics

For every invocation (except --list) the output directory contains:

```text
results_full/
├── results.csv         <-- COMBINED mean results for ALL libraries and configurations
├── results_raw.csv     <-- each attempted run, original measurements and errors
├── metadata.json       <-- toolchain, hardware, configuration and source fingerprints
└── logs/               <-- per-case/per-repeat command, stdout, stderr and GNU time logs
```

The exact prior pipeline is repeated sequentially for each of the 40 independent
measurements (target artifacts are removed before each run):

1. `nargo compile --silence-warnings --force`
2. `nargo info --silence-warnings`
3. `bb gates -s ultra_honk -b target/<package>.json`
4. `nargo execute --silence-warnings`
5. `bb write_vk -s ultra_honk -b target/<package>.json -o target/`
6. `bb prove -s ultra_honk -b target/<package>.json -w target/<package>.gz -k target/vk -o target/`
7. `bb verify -s ultra_honk -k target/vk -p target/proof -i target/public_inputs`

Every stage is instrumented with GNU time `%e %M` (wall-clock seconds and peak
resident set size in KiB). Witness generation uses the prior compiled circuit
and proof generation uses the freshly generated verification key. ACIR opcodes
and BB gates are extracted from bb gates JSON `functions[].acir_opcodes` and
`functions[].circuit_size` (summed if several entries). No use of padded gates or
invented metrics. Raw nargo info is preserved separately.

The mean CSV contains one row per selected case, with case, library, operation,
N, checks, mode, run counts, status and circuit counts (including min/max and a
consistency flag). The columns for each stage include:

- `*_samples`: number of successful, measured executions of that stage.
- `*_time_s_mean`: arithmetic mean wall-clock seconds.
- `*_time_s_stddev`: sample standard deviation (blank for fewer than 2 samples).
- `*_peak_ram_kib_mean`: arithmetic mean of per-run peak RSS in KiB.
- `*_peak_ram_mib_mean`: the same average in MiB (KiB / 1024).
- `*_peak_ram_mib_stddev`: sample standard deviation in MiB.

For example, the paper's columns can be populated directly from
`compile_time_s_mean`, `compile_peak_ram_mib_mean`, `execute_time_s_mean`,
`execute_peak_ram_mib_mean`, `vk_gen_time_s_mean`, `vk_gen_peak_ram_mib_mean`,
`prove_time_s_mean`, `prove_peak_ram_mib_mean`. Counts should be deterministic:
`acir_opcodes` and `bb_gates` are filled only when all measured count pairs agree;
otherwise mean/min/max are available with `counts_consistent=false`.

Failed stages and unexecuted stages do not contribute to any means (not zero).
A successful stage before a later failure can contribute to that stage's mean;
its sample count is explicit. Circuit counts from successfully parsed gates
reports are retained even if a later stage fails. PASS means all planned
runs passed, PARTIAL at least one but not all passed, FAIL none passed after
all attempts, RUNNING partially attempted, PENDING not attempted, SKIPPED
intentionally excluded. For paper comparisons, inspect status and sample counts;
ideally all relevant stages have 40 samples per case. Failed runs continue to
the next repeat/case and the process returns nonzero if any run failed. A run
with all selected cases passing (plus deliberate skips) returns zero.

Peak RSS is **mean of each execution's peak**, not peak across all executions.
No averaging of timings across different libraries, N, SSFP configs or checks.
No fabricated values are included in this archive.
