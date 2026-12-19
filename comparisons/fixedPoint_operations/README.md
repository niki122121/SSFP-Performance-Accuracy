# noir-fixed-point (NFP) — benchmark provenance

- Upstream: [hashcloak/noir-fixed-point](https://github.com/hashcloak/noir-fixed-point).
- Base commit: [`3dbd377c49e544b6e36103fa5475d5bf22762794`](https://github.com/hashcloak/noir-fixed-point/tree/3dbd377c49e544b6e36103fa5475d5bf22762794).
- The local library is in `noir-fixed-point/` under `fixedPoint_operations/`.

The supplied benchmark snapshot retains two compatibility edits relative to the upstream commit:

- `src/lib.nr`: export the `quantized` module using `pub mod quantized;`.
- `src/quantized.nr`: in division, replace the previous `U128::from_le_bytes` / `Field::from_le_bytes` conversions with native `u128` and `Field` casts; division is performed using native `u128`.
