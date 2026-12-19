# noir-mpc-ml (MPC) — benchmark provenance

- Upstream: [hashcloak/noir-mpc-ml](https://github.com/hashcloak/noir-mpc-ml).
- Base commit: [`f427c09dcd50a39ed89a2a01b8c0efeefa34a5cb`](https://github.com/hashcloak/noir-mpc-ml/tree/f427c09dcd50a39ed89a2a01b8c0efeefa34a5cb).
- The local library is in `noir-mpc-ml/` under `noir_mpc_operations/`.

The benchmark uses the repository's quantized fixed-point arithmetic module, rather than its ML training pipeline. The prior archived Git checkout was clean at the base commit, and the supplied library sources and manifest are identical to that checkout. No library-code compatibility edits were identified. Git metadata and generated artifacts are not included; the upstream README and LICENSE are retained.

The equality benchmark compares the public encoded `Quantized.x` field directly in the benchmark driver. No division or inversion implementation was invented (neither is exposed by this library). The supplied local sources remain unchanged in this update.
