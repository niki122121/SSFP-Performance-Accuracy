# ZKFloat (ZKF) — benchmark provenance

- Upstream: [0x3327/ZKFloat](https://github.com/0x3327/ZKFloat).
- Upstream source: [`zkfloat.nr` on master](https://github.com/0x3327/ZKFloat/blob/master/zkfloat.nr).
- Each ZKFloat benchmark includes the same local `src/zkfloat.nr` module, copied from the supplied benchmark archive.

Differences identified by comparing the supplied local module with the upstream master source (ignoring whitespace):

- Export `Float`, its `sign`, `mantissa` and `exponent` fields, and the four arithmetic functions `addFloats`, `subFloats`, `mulFloats` and `divFloats` using `pub`.
- Explicitly cast the loop index to `Field` when assigning `logValue` in truncation and when computing the exponent for division.
- Cast the denominator mantissa to `u64` for the positivity assertion in division, instead of comparing a `Field` directly.

These are the existing visibility and compiler-compatibility changes. The exact historical upstream commit was not recorded; the comparison is against the accessible master source, not a pinned historical revision. All 11 included copies are identical (SHA-256: `5986d24927f6d0af3d2ef6f61f3c0f69be15efb9731116eeb2617368dd095bd8`). No new source or arithmetic modifications were made in this update.
