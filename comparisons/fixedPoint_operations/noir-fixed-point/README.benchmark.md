# noir-fixed-point (NFP) — benchmark provenance

- Upstream: [hashcloak/noir-fixed-point](https://github.com/hashcloak/noir-fixed-point).
- Base commit: [`3dbd377c49e544b6e36103fa5475d5bf22762794`](https://github.com/hashcloak/noir-fixed-point/tree/3dbd377c49e544b6e36103fa5475d5bf22762794).
- The local library is in `noir-fixed-point/` under `fixedPoint_operations/`.

The supplied benchmark snapshot retains two compatibility edits relative to the upstream commit:

- `src/lib.nr`: export the `quantized` module using `pub mod quantized;`.
- `src/quantized.nr`: in division, replace the previous `U128::from_le_bytes` / `Field::from_le_bytes` conversions with native `u128` and `Field` casts; division is performed using native `u128`.

No other library-source or manifest changes were found in the prior archived Git checkout. Generated target files and Git metadata are omitted from this benchmark distribution. The upstream README and LICENSE are retained. The equality benchmark compares the encoded `Quantized.x` field directly; this is benchmark-driver code, not a library algorithm or library patch.

The supplied local sources remain byte-for-byte unchanged in this update.
