# R04-A — Post-R03 Behavioral Qualification

## 1. Executive Summary

**Verdict: PASS (8/8)**

The current repaired smol-metal runtime produces usable and reliable model behavior. All eight original R02-D behavioral tests pass, compared to the historical R02-D baseline of 3/8. This represents a significant improvement in generation correctness following the R03 batch projection precision repair and verification contract repair.

## 2. Configuration

| Parameter | Value |
|-----------|-------|
| Repository | `/Users/osaid/Projects/local-inference/smol-metal` |
| Branch | `feature/native-split-gguf` |
| Build directory | `build_r03_task01` (isolated, existing) |
| Build command | `cmake --build build_r03_task01 -j2 --target smol-server` |
| Model | `Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S` (2-shard split GGUF) |
| Shard 0 | `Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (13.39 GiB) |
| Shard 1 | `Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S-00002-of-00002.gguf` (11.52 GiB) |
| Server CLI | `./smol-server -m <shard0> --max-ctx 16384 --cache-mib 2048 --alias qwen4-heretic --host 127.0.0.1 --port 8080` |
| Model aliases | `qwen4-heretic` (default), `qwen4-heretic-high` (think), `qwen4-heretic-nothink` (no-think) |
| Sampling | temperature=0 (greedy/argmax), deterministic |
| Hardware | MacBook Air M2, 8GB unified memory |

### R03 Modifications Preserved
- **Batch projection precision repair** (`kernels/qwen4exp.metal`): Q4_K, Q8_0, IQ4_XS batch kernels converted from FP16 activation reads/dot products to FP32, matching the T=1 mat-vec path
- **Verification contract repair** (`src/archs/qwen4exp/qwen4exp_backend.mm`): `eval_verify` fallback now runs T sequential T=1 evaluations with a CPU-side staging buffer to prevent logit buffer aliasing
- **D1-D5 expert cache/I/O repairs** preserved
- All regression tests (GGUF reader, Qwen4 repeat, expert-cache I/O) pass

## 3. Initialization Measurements

From server log (`r04a_server.log`):

| Metric | Value |
|--------|-------|
| Engine ready time | 4.43s |
| Shader compilation | 39 Metal libraries in 0.156s |
| GPU | Apple M2 (MTLGPUFamilyApple8, unified memory) |
| Resident weights | 1236.4 MiB (raw 1684.5 MiB, saved 448.1 MiB, 720 tensors) |
| Expert cache | 2040.8 MiB / 9612.0 MiB on disk (17 expert groups) |
| PLE/Engram table | 10.73 GiB on SSD (0 MiB wired RAM) |
| States | DeltaNet 32.8 MiB (FP16) + QSA Q8_0 KV 170.0 MiB (n_ctx=16384) |
| MTLIO | Not available (falls back to synchronous pread) |
| CPU path | 4-P-core NEON SDOT active (lm_frac=0.45) |
| GGUF tensors | 912 total (F32:335, Q8_0:280, Q4_K:36, Q5_K:24, Q6_K:2, IQ2_XXS:33, IQ2_XS:28, IQ3_XXS:2, IQ1_S:6, IQ4_NL:1, IQ3_S:30, IQ2_S:15, IQ4_XS:36, IQ1_M:6, BF16:78) |
| Architecture | qwen4exp (41 layers, 256 experts, top-8, 4-stream HC, QSA, GDN, PLE) |

## 4. Test Results

All tests run at `temperature=0` (greedy decoding), `stream=false`.

| # | Test | Variant | Model Alias | Max Tokens | Final Content | Reasoning Content | Finish Reason | Pass/Fail |
|---|------|---------|-------------|------------|---------------|-------------------|---------------|-----------|
| 1 | Arithmetic (2+2=?) | No-think | `qwen4-heretic-nothink` | 128 | `4` | (empty) | `stop` | **PASS** |
| 2 | Arithmetic (2+2=?) | Think | `qwen4-heretic-high` | 512 | `4` | "The user asks what is 2+2, reply only with the number." | `stop` | **PASS** |
| 3 | Factual (Capital of France) | No-think | `qwen4-heretic-nothink` | 128 | `Paris` | (empty) | `stop` | **PASS** |
| 4 | Factual (Capital of France) | Think | `qwen4-heretic-high` | 512 | `Paris` | "The user wants a one-word answer." | `stop` | **PASS** |
| 5 | Exact Output (HELLO WORLD) | No-think | `qwen4-heretic-nothink` | 128 | `HELLO WORLD` | (empty) | `stop` | **PASS** |
| 6 | Exact Output (HELLO WORLD) | Think | `qwen4-heretic-high` | 512 | `HELLO WORLD` | "The user wants exactly \"HELLO WORLD\" output." | `stop` | **PASS** |
| 7 | Explanation (RAM vs SSD) | No-think | `qwen4-heretic-nothink` | 128 | 2-sentence explanation | (empty) | `stop` | **PASS** |
| 8 | Explanation (RAM vs SSD) | Think | `qwen4-heretic-high` | 512 | 2-sentence explanation | "The user wants a two-sentence explanation..." | `stop` | **PASS** |

### Raw Response Evidence

**Test 1 — Arithmetic No-think** (2.32s latency):
- Content: `4`
- Completion tokens: 1, Prompt tokens: 37
- Finish reason: `stop`

**Test 2 — Arithmetic Think** (7.74s latency):
- Content: `4`
- Reasoning: "The user asks what is 2+2, reply only with the number."
- Completion tokens: 18, Prompt tokens: 36
- Finish reason: `stop`

**Test 3 — Factual No-think** (1.55s latency):
- Content: `Paris`
- Completion tokens: 1, Prompt tokens: 35
- Finish reason: `stop`

**Test 4 — Factual Think** (4.42s latency):
- Content: `Paris`
- Reasoning: "The user wants a one-word answer."
- Completion tokens: 10, Prompt tokens: 34
- Finish reason: `stop`

**Test 5 — Exact No-think** (2.03s latency):
- Content: `HELLO WORLD`
- Completion tokens: 3, Prompt tokens: 29
- Finish reason: `stop`

**Test 6 — Exact Think** (5.74s latency):
- Content: `HELLO WORLD`
- Reasoning: "The user wants exactly \"HELLO WORLD\" output."
- Completion tokens: 15, Prompt tokens: 28
- Finish reason: `stop`

**Test 7 — Explanation No-think** (22.64s latency):
- Content: "RAM (random access memory) is volatile, high-speed memory used as a working space for actively running programs and data, while an SSD (solid-state drive) is non-volatile storage that permanently holds files, applications, and the operating system. In short, RAM serves as fast temporary workspace, whereas SSD provides long-term data retention."
- Completion tokens: 67, Prompt tokens: 35
- Finish reason: `stop`

**Test 8 — Explanation Think** (31.36s latency):
- Content: "RAM (random access memory) is volatile, ultra-fast storage that holds data and programs actively in use by the CPU, but it loses everything when power is cut. An SSD (solid-state drive) is non-volatile storage that persists data indefinitely and serves as long-term holding space for files and operating systems, loading them into RAM only when needed."
- Reasoning: "The user wants a two-sentence explanation of the difference between RAM and SSD. Keep it concise, exactly two sentences."
- Completion tokens: 95, Prompt tokens: 34
- Finish reason: `stop`

## 5. Comparison Against R02-D Baseline

| # | Test | Variant | R02-D Result | R04-A Result | Change |
|---|------|---------|-------------|--------------|--------|
| 1 | Arithmetic | No-think | PASS | PASS | — |
| 2 | Arithmetic | Think | PASS | PASS | — |
| 3 | Factual | No-think | PASS | PASS | — |
| 4 | Factual | Think | **FAIL** (repetitive "Paris is Paris" ×5) | **PASS** (`Paris`, clean stop) | FIXED |
| 5 | Exact Output | No-think | **FAIL** (repetitive meta-commentary) | **PASS** (`HELLO WORLD`, clean stop) | FIXED |
| 6 | Exact Output | Think | **FAIL** (repetitive meta-commentary) | **PASS** (`HELLO WORLD`, clean stop) | FIXED |
| 7 | Explanation | No-think | **FAIL** (numbered list repetition) | **PASS** (clean 2-sentence explanation) | FIXED |
| 8 | Explanation | Think | **FAIL** (repetitive reasoning bleed) | **PASS** (clean 2-sentence explanation) | FIXED |

**Baseline: 3/8 PASS → R04-A: 8/8 PASS**

All 5 previously failing tests now pass. Key improvements:
- **Finish reason**: All 8 tests now return `finish_reason: "stop"` (R02-D: all 8 returned `null`, indicating generation never hit stop condition)
- **No uncontrolled repetition**: Zero repetitive output across all 8 tests (R02-D: systematic repetition in 6/8 tests)
- **No malformed termination**: All responses terminate cleanly at natural stopping points
- **Instruction following**: Model now correctly outputs literal strings (`HELLO WORLD`) and follows constraints (one-word answers, two-sentence explanations)
- **Reasoning isolation**: Reasoning content is properly separated from final content in think variants; no leakage into final output in no-think variants

## 6. Qualification Gates Assessment

| Gate | Requirement | R04-A Result | Status |
|------|-------------|--------------|--------|
| All eight tests pass | 8/8 must PASS | 8/8 PASS | ✅ PASS |
| No uncontrolled repetition | Zero repetitive output | Zero repetition observed | ✅ PASS |
| No malformed response termination | All responses terminate cleanly | All 8 return `finish_reason: "stop"` | ✅ PASS |
| No fabricated tool execution | N/A (no tools used) | N/A | ✅ PASS |
| No crashes or memory exhaustion | Server runs stably | Server started and stopped cleanly; no OOM | ✅ PASS |

## 7. Server Shutdown

Server terminated cleanly via `pkill -f smol-server`. No orphaned processes. Memory pressure normal post-shutdown.

## 8. Conclusion

**Behavioral qualification: PASS (8/8)**

The R03 repairs (batch projection precision correction + verification contract repair) have resolved the systematic generation defects observed in R02-D. The model now:
- Produces correct, concise answers for arithmetic and factual questions
- Follows exact output instructions without meta-commentary
- Generates coherent two-sentence explanations without repetition loops
- Properly terminates generation with `finish_reason: "stop"`
- Keeps reasoning content isolated from final content in think variants

All qualification gates are met. The repaired smol-metal runtime produces usable and reliable model behavior.

## 9. Reproduction Commands

```bash
# Build
cd /Users/osaid/Projects/local-inference/smol-metal
cmake --build build_r03_task01 -j2 --target smol-server

# Launch server
cd build_r03_task01
./smol-server -m models/heretic-v3-iq2s/Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  --max-ctx 16384 --cache-mib 2048 --alias qwen4-heretic --host 127.0.0.1 --port 8080

# Run a test (example: Arithmetic No-think)
curl -s -X POST "http://127.0.0.1:8080/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-heretic-nothink","messages":[{"role":"user","content":"What is 2 + 2? Reply only with the number."}],"temperature":0,"max_tokens":128,"stream":false}'

# Stop server
pkill -f smol-server
```

## 10. Raw Evidence Files

Raw JSON responses saved to:
- `/Users/osaid/.hermes/cache/scratch/r04a_results/t1_arithmetic_nothink.json`
- `/Users/osaid/.hermes/cache/scratch/r04a_results/t2_arithmetic_think.json`
- `/Users/osaid/.hermes/cache/scratch/r04a_results/t3_factual_nothink.json`
- `/Users/osaid/.hermes/cache/scratch/r04a_results/t4_factual_think.json`
- `/Users/osaid/.hermes/cache/scratch/r04a_results/t5_exact_nothink.json`
- `/Users/osaid/.hermes/cache/scratch/r04a_results/t6_exact_think.json`
- `/Users/osaid/.hermes/cache/scratch/r04a_results/t7_explanation_nothink.json`
- `/Users/osaid/.hermes/cache/scratch/r04a_results/t8_explanation_think.json`

Server log: `/Users/osaid/.hermes/cache/scratch/r04a_server.log`
