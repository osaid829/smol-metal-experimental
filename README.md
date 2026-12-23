# smol-metal experimental

Native split-GGUF development for [smol-metal](https://github.com/hyperionaidev/smol-metal), an Apple Silicon Metal inference engine. Load a sharded GGUF directly and stream MoE experts through shard-aware file access.

**Active experiment. Generation correctness remains under development and is not yet qualified.**

## Measured progress

A real two-shard Qwen4-35B-A3B checkpoint loaded and executed in the R02 investigation.

| Experimental measurement | Reported result |
|---|---:|
| Decode | 13.01 tok/s |
| Prefill, 512 tokens | 119.9 tok/s |
| Expert cache hit rate | 82.7% |
| Resident weights | 1,236.4 MiB |
| Expert cache allocated | 2,040.8 MiB |
| KV cache at 16K context | 170 MiB |

Memory figures are component sizes from R02-C, not total process footprint. The reported run used file reads when Metal I/O was unavailable. Performance does not establish generation correctness. See [qualification results](docs/QUALIFICATION.md) for scope and upstream measurements.

## Build

Requires Apple Silicon macOS, Xcode Command Line Tools, CMake 3.20+ and a built compatible [llama.cpp](https://github.com/ggml-org/llama.cpp) checkout. Set `LLAMA_DIR` to that checkout's absolute path.

```sh
cmake -S . -B build -DLLAMA_DIR="$LLAMA_DIR"
cmake --build build -j4
./build/smol-bench "$MODEL" --cache-mib 2048 --decode 64 --mode bench
```

Set `MODEL` to a single GGUF or the first shard of a standard split filename, with all shards alongside it. Obtain model weights separately. See [benchmark instructions](docs/BENCHMARKS.md).

## Development

The experiment adds shard discovery, tensor indexing and per-shard I/O to the upstream engine. Single-file support and the existing Metal backends originate upstream. See [architecture](docs/ARCHITECTURE.md) and [history and attribution](docs/HISTORY.md).

Implementation was AI-assisted under owner supervision. Upstream authorship is preserved. The project is [MIT licensed](LICENSE).
