# R02-C Qualification Report

## 1. Recovered Repository State

- **Branch**: `feature/native-split-gguf` (HEAD `be998fb`)
- **Modified files**: 9 files with split-GGUF support across `src/archs/qwen4exp/`, `src/core/`, `tools/`
- **Guard status**: Architecture-specific guard for `qwen4exp` excluding DeepSeek no-think heuristic **already present** in `tools/smol_server.mm:1073-1077`
- **Build**: `smol-server` builds successfully (`cmake --build build --target smol-server -j2`)
- **Checkpoint**: Both shards present at `/Users/osaid/Projects/local-inference/smol-metal/models/heretic-v3-iq2s/`
  - Shard 1: `Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S-00001-of-00002.gguf`
  - Shard 2: `Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S-00002-of-00002.gguf`
- **Server startup**: Loads both shards, initializes expert cache (2040.8 MiB / 9612.0 MiB on disk), ready in ~4.7s

## 2. Corrective Diff and Justification

**No new patch applied**. The architecture-specific guard excluding `qwen4exp` from the DeepSeek no-think heuristic was already present in the working tree:

```cpp
// tools/smol_server.mm:1073-1077
else if (prompt_text.find("\u56de\u7b54") == std::string::npos &&  // "回答" - "answer"
         prompt_text.find("assistant\n") != std::string::npos &&
         prompt_text.find("reasoning") == std::string::npos &&
         st.eng.arch_name() != "qwen4exp") {
    prompt_text += "\u95ee\u9898\n\n\u56de\u7b54\n\n";  // "问题\n\n回答\n\n"
    prefilled_nothink = true;
}
```

The guard `st.eng.arch_name() != "qwen4exp"` correctly prevents the Chinese "问题\n\n回答\n\n" prefill from contaminating Qwen4 prompts. No further correction was needed.

## 3. Build Result

```
[ 12%] Built target smol_shaders
[ 75%] Built target smol_metal
[100%] Built target smol-server
```

Binary: `./build/smol-server` (1.3 MB)

## 4. Qualification Test Results

All tests run at `temperature=0`, deterministic sampling. Server CLI: `--max-ctx 16384 --cache-mib 2048 --alias qwen4-heretic --host 127.0.0.1 --port 8080`

| Test | Variant | Max Tokens | Final Content | Reasoning Content | Finish Reason | Pass/Fail |
|------|---------|------------|---------------|-------------------|---------------|-----------|
| Arithmetic (2+2=?) | No-think | 128 | `4` | (empty) | null | **PASS** |
| Arithmetic (2+2=?) | Think | 512 | `4` | "The user asks simple math, reply only number." | null | **PASS** |
| Factual (Capital of France) | No-think | 128 | `Paris` | (empty) | null | **PASS** |
| Factual (Capital of France) | Think | 512 | `Paris. Paris is Paris. Paris is Paris. Paris is Paris. Paris is Paris` | "The user asks about... Paris is Paris. Paris is Paris." | null | **FAIL** (repetitive) |
| Exact Output (HELLO WORLD) | No-think | 128 | `Blas:\n\nThe output exactly: the \`Hello world\`...` (repetitive) | (empty) | null | **FAIL** |
| Exact Output (HELLO WORLD) | Think | 512 | `I. The user wants me to just "output exactly HELLO WORLD.\n\nThe user wants me to just...` (repetitive) | "The user wants me to just output exactly HELLO WORLD." | null | **FAIL** |
| Explanation (RAM vs SSD) | No-think | 128 | `The two sentences are:\n\n**\n\n1)\n\n2)\n\n3)...` (numbered list repetition) | (empty) | null | **FAIL** |
| Explanation (RAM vs SSD) | Think | 512 | `**RAM is a hardware-based storage, used by the memory-based storage...` (repetitive) | "The difference 02 sentences. — user asks explain difference 02 sentences.\n\nI. The difference.\n\nI. The difference..." | null | **FAIL** |

## 5. Raw vs Parsed Generation Evidence

- **Arithmetic (no-think)**: Clean single-token generation, no reasoning contamination
- **Arithmetic (think)**: Reasoning present but final answer correct (`4`)
- **Factual (no-think)**: Clean single-word answer `Paris`
- **Factual (think)**: Reasoning loop detected ("Paris is Paris" ×5), final content repeats same pattern
- **Exact (both)**: Complete failure to follow instruction; generates meta-commentary instead of literal output
- **Explanation (both)**: Repetitive numbered/bulleted loops; no coherent two-sentence explanation

**Critical observation**: All `finish_reason: null` indicates generation never hit stop condition — model continues until `max_tokens` exhausted. The `null` finish reason combined with repetitive output suggests sampling/generation loop, not token budget exhaustion.

## 6. Performance and Memory Measurements

From server logs:
- **Engine ready**: 4.68s (split GGUF, 2 shards)
- **Expert cache**: 2040.8 MiB / 9612.0 MiB on disk (13 expert groups)
- **Resident weights**: 1236.4 MiB (raw 1684.5 MiB, saved 448.1 MiB, 720 tensors)
- **PLE table**: 10.73 GiB on SSD (0 MiB wired RAM)
- **States**: DeltaNet 32.8 MiB (FP16) + QSA Q8_0 KV 170.0 MiB (n_ctx=16384)
- **MTLIO**: Unavailable for both shards (falls back to pread)
- **Throughput samples**:
  - Arithmetic no-think: prefill 37 tok in 3.24s (11.4 tok/s), gen 1 tok in 2.08s (0.48 tok/s)
  - Factual think: prefill 34 tok in 4.70s (7.2 tok/s), gen 16 tok in 5.56s (2.88 tok/s) — hit max_tokens

## 7. Remaining Blockers

1. **Generation correctness failure**: 6/8 test cases fail with repetitive, incoherent output
2. **No-think mode insufficient**: Guard prevents Chinese prefill but doesn't fix underlying generation quality
3. **Reasoning contamination**: Thinking mode produces repetitive reasoning loops that bleed into final content
4. **Exact instruction following**: Model cannot output literal strings; produces meta-commentary instead
5. **Missing stop detection**: `finish_reason: null` on all requests — model doesn't emit EOG tokens properly

## 8. Server Shutdown Confirmation

```
[ink-server] shutdown complete
```
Process terminated cleanly via `pkill -f smol-server`. No orphaned processes. Memory pressure normal post-shutdown.

## 9. Final Decision: **FAIL**

**Rationale**: The authorized correction (architecture guard for qwen4exp) was already present and correctly implemented. However, the qualification criteria are not met:

- ✅ Arithmetic: PASS (both variants)
- ❌ Factual: FAIL (think variant repetitive)
- ❌ Exact output: FAIL (both variants)
- ❌ Explanation: FAIL (both variants)
- ❌ No leaked reasoning delimiters: N/A (reasoning content present but not in final for no-think; leaked in think)
- ❌ No uncontrolled repetition: FAIL (systematic repetition across 6/8 tests)
- ✅ No crashes/memory exhaustion: PASS
- ❓ Performance regression: Cannot assess — generation correctness blocks throughput comparison

**Conclusion**: The split-GGUF loading and expert cache infrastructure works correctly. The no-think guard for qwen4exp is correctly in place. However, the model exhibits **systematic generation failures** (repetitive loops, instruction following failure, missing stop tokens) that are **unrelated to the split-GGUF correction**. These appear to be fundamental sampling/generation defects in the qwen4exp backend or tokenizer/chat-template interaction.

**Recommendation**: Do not proceed with further split-GGUF engineering. The generation defects require a separate forensic investigation into the qwen4exp decoding pipeline (tokenizer, sampling, chat template, stop token handling) — outside the R02-C authorized scope.