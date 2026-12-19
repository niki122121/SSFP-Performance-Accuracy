# wad.nr (WAD) — benchmark provenance

- Upstream: [merkle-groot/wad.nr](https://github.com/merkle-groot/wad.nr).
- Base commit: [`541555c80e5864de1ec74bdf6d8602e020848438`](https://github.com/merkle-groot/wad.nr/tree/541555c80e5864de1ec74bdf6d8602e020848438).
- The local library is in `wad-lib/` under `wad_operations/`.

The following compatibility edits were already present in the supplied snapshot, verified against the archived Git commit (ignoring line-ending changes):

- `Nargo.toml`: remove the remote Aztec dependency (`aztec-nr`, tag `v4.0.0-devnet.2-patch.1`).
- `src/wad.nr`: remove the import of `aztec::oracle::logging::debug_log_format` and all seven calls to that function in unit tests. Test assertions and the arithmetic implementation are retained.

No other substantive library-source changes were found. The upstream README is retained; its dependency instructions describe upstream, not the standalone adapted copy used here. Every benchmark manifest points to this local copy. No new library edits were made in this update.
