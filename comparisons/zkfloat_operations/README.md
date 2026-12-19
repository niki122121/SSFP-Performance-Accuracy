# ZKFloat (ZKF) — benchmark provenance

- Upstream: [0x3327/ZKFloat](https://github.com/0x3327/ZKFloat).
- Upstream source: [`zkfloat.nr` on master](https://github.com/0x3327/ZKFloat/blob/master/zkfloat.nr).
- Each ZKFloat benchmark includes the same local `src/zkfloat.nr` module, copied from the supplied benchmark archive.

- Export `Float`, its `sign`, `mantissa` and `exponent` fields, and the four arithmetic functions `addFloats`, `subFloats`, `mulFloats` and `divFloats` using `pub`.
- Explicitly cast the loop index to `Field` when assigning `logValue` in truncation and when computing the exponent for division.
- Cast the denominator mantissa to `u64` for the positivity assertion in division, instead of comparing a `Field` directly.
