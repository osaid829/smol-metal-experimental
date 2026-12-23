# Benchmark instructions

These are commands for a future operator. No benchmark was rerun for publication preparation. Use a model you have permission to use, sufficient disk space and a trusted local path. Keep logs and model files outside the repository.

## Build and record

Build a compatible llama.cpp checkout and this project as described in the README. The locally observed llama.cpp checkout was `127699c614315eb978a84fc39c63f7fea3c3cec6`; compatibility with other revisions has not been established. Record the macOS version, chip, RAM, power state, storage, dependency revision, model source and shard hashes before comparing runs.

```sh
git -C "$LLAMA_DIR" rev-parse HEAD
git rev-parse HEAD
git status -sb
shasum -a 256 "$MODEL"
./build/smol-bench "$MODEL" --cache-mib 2048 --decode 64 --mode bench --json /tmp/smol-bench.jsonl
```

Set `MODEL` to the first shard or a single GGUF. Hash every shard separately. The benchmark measures prefill and a median decode rate over fixed prompts. Record the exact cache budget and environment overrides. Run repeated trials on the same hardware and compare like-for-like. Physical footprint is a process measurement; Metal allocation is a separate reading and should not be added to it.

The benchmark uses greedy token selection and its prompt formatting may differ from the model's chat template. It is not a generation correctness test. Quality mode requires an appropriate golden reference; internal consistency alone cannot establish reference accuracy.

## Local chat checks

```sh
./build/smol-server -m "$MODEL" --max-ctx 16384 --cache-mib 2048 --alias local-test --host 127.0.0.1 --port 8080
```

In another terminal, send a deterministic request:

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-test","messages":[{"role":"user","content":"Output exactly HELLO WORLD."}],"temperature":0,"max_tokens":128,"enable_thinking":false,"stream":false}'
```

Inspect content, reasoning content and finish reason. Repeat the cases in the qualification report with thinking on and off. Stop the server with Ctrl-C. A correct short answer does not qualify generation.

## Synthetic fixtures

The recovered fixture generator requires NumPy and the llama.cpp `gguf-py` package. With a compatible Python environment:

```sh
PYTHONPATH="$LLAMA_DIR/gguf-py" python3 tools/create_synthetic_gguf.py
```

It writes generated fixtures to a new temporary directory and prints the paths. It creates valid split and single-file cases plus duplicate-tensor, missing-shard and mismatched-metadata cases. These fixtures are for reader testing. The generator does not assert backend correctness and is not an end-to-end qualification suite. Remove the printed temporary directory when finished.
