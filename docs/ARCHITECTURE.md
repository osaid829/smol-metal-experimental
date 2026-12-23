# Architecture

## Upstream

The public headers in `include/smol/` define engine options, backend registration and pack formats. `src/core/engine.mm` selects a backend. The Qwen4 experimental and Inkling-2 backends use the Metal runtime and shared expert cache. Shaders live in `kernels/`. The tools provide inspection, scanning, repacking, benchmarking and an HTTP server. These capabilities and the upstream optimization work predate this experiment.

The Qwen backend keeps selected tensors resident, streams routed experts from storage and reads embedding and PLE rows on demand. It uses Metal compute, CPU paths and Accelerate where applicable. The upstream single-file `.q4pack` layout assumes offsets in one GGUF.

## Experimental changes

- `src/core/gguf_utils.h` discovers named shards, opens them and builds a tensor index with shard-relative offsets. It checks duplicate names and selected metadata.
- `src/core/expert_cache.h` carries gate, up and down shard indices and routes reads to shard-specific file descriptors or Metal I/O handles.
- `src/core/metal_runtime.h` adds per-shard Metal I/O resources. The backend wires them into resident reads, cache fetches and synchronization.
- The Qwen backend and DFlash2 loader adjust file access. DFlash2 is disabled for split inputs; the cache ignores single-file pack sidecars for split inputs.
- Inspection, scan and repack tools have limited adaptations. The server changes the no-thinking heuristic for Qwen4.

These are the existing working-tree changes relative to the pinned upstream commit. Metal I/O was unavailable in the reported real run, which used the pread fallback. Cross-shard GPU synchronization and numerical equivalence remain unverified.

## Known limits

The implementation is experimental. Shard discovery relies on filename patterns and has a 64-shard probe limit. Its custom `split.shard_index` and `split.shard_count` checks do not establish validation of standard `split.no` and `split.count` metadata. Tool support is uneven and should be checked individually. The synthetic generator creates custom metadata and random F32 tensors, not a numerical reference model.
