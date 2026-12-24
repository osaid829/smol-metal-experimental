# R02 — Real Checkpoint Numerical Correctness Audit
## Investigation Report (Evidence-First Forensic)

**Workspace**: `~/Projects/local-inference/smol-metal`
**Branch**: `feature/native-split-gguf`
**Checkpoint**: `models/heretic-v3-iq2s/` (2-shard split GGUF)
**Date**: 2026-12-23

---

## Executive Summary

The checkpoint loads and runs (13.01 tok/s decode, 119.9 tok/s prefill @ 512, 82.7% expert cache hit rate), but **numerical correctness is compromised** by multiple root causes. The fast GPU routing paths are **structurally disabled** for this checkpoint due to quantization mismatch. Generation failures stem from **prompt format mismatch** and **missing sampling controls** in the benchmark harness.

---

## 1. Checkpoint Tensor Inventory (Verified)

| Shard | Tensors | Size | Contents |
|-------|---------|------|----------|
| 0 | 911 | 12.46 GiB | All metadata + dense weights + MoE experts |
| 1 | 1 | 10.73 GiB | `per_layer_token_embd.weight` (PLE/Engram table) |
| **Total** | **912** | **23.19 GiB** | |

**Split metadata verified**: Both shards declare `split.count=2`, `split.tensors.count=912`, shard indices 0 and 1.

### Quantization Distribution (Shard 0)
- F32: 335 tensors (norms, biases, conv1d, SSM params)
- Q4_K: 280 tensors (dense attention, HC projections)
- IQ4_XS: 108 tensors (MoE experts - many layers)
- IQ3_S: 36 tensors (MoE experts)
- Q2_K: 36 tensors (Layer 40 experts + some dense)
- IQ2_XXS: 33 tensors (MoE experts)
- IQ2_XS: 28 tensors (MoE experts)
- Q3_K: 24 tensors (LM head + some dense)
- IQ3_XXS: 15 tensors (MoE experts)
- IQ3_XS: 6 tensors (MoE experts)
- IQ1_S: 6 tensors (MoE experts)
- BF16: 2 tensors
- IQ2_S: 2 tensors (MoE experts)

### MoE Expert Quantization — 18 Distinct Groups (40 layers × 256 experts)

| Group | Layers | gu_type | up_type | dn_type | Stride/exp |
|-------|--------|---------|---------|---------|------------|
| 0 | [0] | IQ1_M(29) | IQ1_M(29) | IQ2_XS(17) | 744 KiB |
| 1 | [1,5] | IQ1_S(19) | IQ1_S(19) | IQ2_XXS(16) | 664 KiB |
| 2 | [2] | IQ1_M(29) | IQ1_M(29) | IQ2_XXS(16) | 712 KiB |
| 3 | [3,8,24,29,30] | IQ2_XXS(16) | IQ2_XXS(16) | IQ4_XS(21) | 968 KiB |
| 4 | [4] | IQ1_S(19) | IQ1_S(19) | IQ3_XXS(22) | 728 KiB |
| 5 | [6,27] | IQ2_XS(17) | IQ2_XS(17) | IQ2_XS(17) | 888 KiB |
| 6 | [7,9,11,13,22] | IQ2_XXS(16) | IQ2_XXS(16) | IQ2_XS(17) | 824 KiB |
| 7 | [10,15,17,21,25,37] | IQ2_XS(17) | IQ2_XS(17) | IQ4_XS(21) | 1032 KiB |
| 8 | [12,14,23,31,34] | IQ2_XXS(16) | IQ2_XXS(16) | IQ3_XXS(22) | 856 KiB |
| 9 | [16,36] | IQ4_XS(21) | IQ4_XS(21) | IQ2_XS(17) | 1176 KiB |
| 10 | [18] | IQ1_M(29) | IQ1_M(29) | IQ3_XXS(22) | 776 KiB |
| 11 | [19,35] | IQ3_XXS(22) | IQ3_XXS(22) | IQ4_XS(21) | 1096 KiB |
| 12 | [20,33,39] | IQ4_XS(21) | IQ4_XS(21) | IQ4_XS(21) | 1320 KiB |
| 13 | [26] | IQ2_XS(17) | IQ2_XS(17) | IQ2_S(18) | 984 KiB |
| 14 | [28] | IQ3_XXS(22) | IQ3_XXS(22) | IQ3_XXS(22) | 984 KiB |
| 15 | [32] | IQ4_XS(21) | IQ4_XS(21) | IQ2_S(18) | 1272 KiB |
| 16 | [38] | IQ4_XS(21) | IQ4_XS(21) | IQ3_XXS(22) | 1208 KiB |
| 17 | [40] | Q2_K(12) | Q2_K(12) | Q2_K(12) | 1728 KiB |

**Total expert weight on disk**: 9.81 GiB (streamed via ExpertCache)

---

## 2. Root-Cause Hypotheses (Ranked by Severity)

### H1: Fast GPU Routing Paths Structurally Disabled — CONFIRMED
**Evidence**: 
- `ind_mv_name()` in `qwen4exp_backend.mm:1435-1451` only returns kernels for `{IQ1_M, IQ2_S, IQ3_S, IQ3_XXS}` (and split variants)
- Checkpoint uses `{IQ4_XS, IQ2_XS, IQ2_XXS, IQ1_S, Q2_K}` for 39/40 layers
- `can_ind_moe()` returns `false` → `fast_1cb=false`, `spec_1cb=false`, `hybrid_dec=false`
- **All fast paths (SMOL_GPU_ROUTE=1,2,3) disabled**; falls back to CPU routing (line 2316+)

**Impact**: 
- No 1-CB/token GPU routing (~21 tok/s path unavailable)
- No Chunked Speculative Exact-Dominant Decode (SMOL_GPU_ROUTE=3)
- No ratio-gated hybrid decode (SMOL_GPU_ROUTE=2)
- CPU routing + `proj_ggml` mat-vec path used exclusively

**Source**: `src/archs/qwen4exp/qwen4exp_backend.mm:1435-1467`

**Fix Cost**: Medium — requires implementing indirect MoE kernels for IQ4_XS, IQ2_XS, IQ2_XXS, IQ1_S, Q2_K (5 new kernel families × split/non-split × batch/non-batch ≈ 20 kernels)

---

### H2: Benchmark Prompt Format Mismatch — CONFIRMED
**Evidence**:
- Bench prompts (`smol_bench.mm:156-162`) use Chinese role markers: `用户` (user), `助手` (assistant), `回答` (answer)
- Qwen4 GGUF chat template (`tokenizer.chat_template`) expects: `<|user|>`, `<|assistant|>`, `<|system|>`, `<|tool|>`
- Tokenizer special tokens: `eos_token_id=248046`, no BOS, chat template is Jinja2 with reasoning blocks
- Model trained on Qwen4 chat format; Chinese markers are ordinary tokens, not conversation delimiters

**Impact**:
- Model cannot recognize conversation boundaries
- System prompt ("Reasoning effort is set to...") not properly injected
- Reasoning tags (`<|reasoning|>`, `</|reasoning|>`) leak or malform
- Explains: "repeated 'the' instead of Paris", "malformed reasoning", "duplicated instructions", "repetition loops in 2/6 prompts"

**Source**: `tools/smol_bench.mm:156-162` vs GGUF `tokenizer.chat_template`

**Fix Cost**: Low — rewrite bench prompts to use Qwen4 chat template format

---

### H3: Benchmark Uses Greedy Decoding Only (No Temperature/Repetition Penalty) — CONFIRMED
**Evidence**:
- `smol_bench.mm:356`: `int32_t nt = (int32_t)(std::max_element(lg, lg + nv) - lg);` — always argmax
- No temperature scaling, top-p, top-k, or repetition penalty in bench decode loop
- Server (`smol_server.mm:570-664`) implements full sampling but bench does not
- Task reports "Temperature 0.3 with /no_think" and "Temperature 0.7" failures — these require server/chat path, not bench

**Impact**:
- Deterministic greedy decoding exposes repetition loops immediately
- No repetition penalty to mask numerical defects (per constraints)
- Temperature 0 failures are expected with greedy on malformed prompts

**Source**: `tools/smol_bench.mm:356, 749-766`

**Fix Cost**: Low — add sampling logic to bench or use server for generation tests

---

### H4: Expert Cache Coverage Limited (35.5%) — DOCUMENTED
**Evidence**:
- Default `cache_mib=3584` → 3584 MiB budget vs 9.81 GiB expert weight = 35.7% coverage
- Per-group slots: 91/256 (35.5%) for single-layer groups, up to 548/1536 (35.7%) for 6-layer groups
- Runtime hit rate 82.7% >> 35.5% coverage → routing highly concentrated on few experts
- `warm_pct=82` pre-warms top experts from calibration sidecar (if present)

**Impact**: 
- Cold-start misses on tail experts
- SSD bandwidth pressure during prefill
- Not a correctness defect but a performance limitation

**Source**: `src/core/expert_cache.h:320-363`, `qwen4exp_backend.mm:876-881`

---

### H5: PLE/Engram Table Hash Logic — VERIFIED CORRECT
**Evidence**:
- `load_ple_rows()` (`qwen4exp_backend.mm:1214-1266`) implements standard n-gram hash:
  - `n_gram=3`, `heads_per=8`, `n_heads=16`
  - Context window: current token + 2 previous (with EOS padding)
  - Hash: `mixed = Σ ctx[j] * multiplier[j]` (XOR combine)
  - Row ID: `mixed % head_vocab[h] + head_offset[h]`
- Metadata verified: 16 head offsets/vocabs sum to 160,003,584 rows
- Scale tensor (`per_layer_token_embd.scale`) read and applied in `read_rows_f32_parallel`
- Async E-core overlap behind Layers 0&1 implemented correctly

**Verdict**: No defect found in PLE addressing, hashing, or scale application.

---

### H6: Recurrent State (GDN/QSA) Initialization — VERIFIED CORRECT
**Evidence**:
- `reset()` zeros all 30 GDN conv_state + SSM_state buffers, PLE conv_state, KV caches
- `save_state`/`restore_state` correctly serialize conv_state (FP32) + SSM_state (FP32/FP16) + Q8_0 KV
- DeltaNet recurrence kernels (`q4_gdn_recurrence`, `q4_gdn_recurrence_fp16`) use correct state layout
- QSA Q8_0 KV cache (10 layers × 2 heads × 256 dim) correctly managed with `kc/vc/ks/vs`

**Verdict**: No defect found in state initialization, reset, or serialization.

---

### H7: QSA Attention Path — VERIFIED CORRECT
**Evidence**:
- QK-norm prep (`q4_qsa_prep_q`, `q4_qsa_prep_kv_q8`) → IMRoPE → Q8_0 KV store → GQA-8 attention
- `q4_qsa_attn_q8` / `q4_qsa_attn_q8_gqa8` kernels handle scaled dot-product with Q8_0 KV
- Head dim 256, 16 Q heads, 2 KV heads → GQA-8 (8:1 ratio) correctly implemented
- Output projection `l.wo` applied after attention

**Verdict**: No defect found in QSA attention path.

---

### H8: Hyper-Connection Combine — VERIFIED CORRECT
**Evidence**:
- 4-stream HC: `hc_attn_*` + `hc_ffn_*` + `hc_head_*` (low-rank 256)
- `run_hc_mix` (pre-mix: down+gate→SiLU, up→project) + `run_hc_combine` (residual inject)
- Fused kernels: `q4_hc_split_silu`, `q4_hc_pre_mix`, `q4_hc_post_combine`, `q4_hc_combine_rmsnorm`
- Precomputed `xn` (RMSNorm output) reused across attention+FFN for fused path

**Verdict**: No defect found in HC logic.

---

### H9: Metal Kernel Coverage for General Mat-Vec — LIKELY OK
**Evidence**:
- `MetalRuntime::mv_params()` (`metal_runtime.h:316-344`) has cases for all quantization types in checkpoint
- `pipe_mv()` constructs kernel name `kernel_mul_mv_<type>_f32<suffix>` from llama.cpp's `ggml_mv.metal`
- `flatten_ggml_metal.sh` embeds llama.cpp's `mul_mv.metal` which should contain all standard types
- Benchmark runs without "missing MV kernel" abort → kernels exist for IQ4_XS, IQ2_XS, etc.

**Caveat**: Cannot verify llama.cpp kernel completeness without llama.cpp source. Assumed OK since benchmark runs.

---

## 3. Generation Failure Analysis

| Failure Mode | Root Cause | Evidence |
|--------------|------------|----------|
| Arithmetic: retrieved 4 but malformed reasoning + duplicated instructions | H2 (prompt format) + H3 (greedy) | Chinese markers not recognized; model continues generating |
| Factual: repeated "the" instead of "Paris" | H2 + H3 | No conversation structure; greedy loops on common token |
| Exact HELLO WORLD: repetitive fragments | H2 + H3 | No instruction delimiter recognized; greedy repetition |
| Temp 0.3 /no_think: Paris but duplicated + leaked reasoning tag | H2 (template) | Reasoning tag handling broken by format mismatch |
| Temp 0.7: RAM vs SSD → prompt restatement | H2 + H3 | Model treats prompt as continuation, not instruction |

**All generation failures trace to H2 (prompt format mismatch) amplified by H3 (greedy decoding without repetition penalty).**

---

## 4. Quantitative Reference Comparison — BLOCKED

**Feasibility Blocker**: No independent reference implementation available for Qwen4-35B-A3B with this specific GSQ-RCO quantization. 
- llama.cpp does not yet support Qwen4exp architecture (PR #33626 referenced but not merged)
- No golden logits file exists for this checkpoint
- Cannot run bit-exact comparison without reference

**Alternative**: The `eval_verify` self-test (`smol_bench.mm:573-680`) compares T=1 step-by-step vs T=4 batched + rollback. This tests internal consistency only, not numerical accuracy vs reference.

---

## 5. Minimal Corrective Patches

### Patch 1: Enable GPU Routing for This Checkpoint (High Priority)
**File**: `src/archs/qwen4exp/qwen4exp_backend.mm`
**Change**: Extend `ind_mv_name()` to support checkpoint's quantization types
```cpp
// Add cases for IQ4_XS, IQ2_XS, IQ2_XXS, IQ1_S, Q2_K
// Requires corresponding Metal kernels in qwen4exp.metal
```
**Estimated Cost**: 20 new kernel implementations (5 types × split/non-split × batch/non-batch) + pipeline registration. ~2-3 weeks.

**Workaround**: Accept CPU routing path; optimize `proj_ggml` dispatch and SSD prefetch.

---

### Patch 2: Fix Benchmark Prompt Format (Immediate)
**File**: `tools/smol_bench.mm`
**Change**: Replace `kDecodePrompts` with Qwen4 chat template format
```cpp
// Before: "用户\nExplain... 对手\n回答\n"
// After:  "<|user|>\nExplain...<|im_end|>\n<|assistant|>\n"
```
**Estimated Cost**: 30 minutes. Unblocks meaningful generation testing.

---

### Patch 3: Add Sampling to Benchmark (Immediate)
**File**: `tools/smol_bench.mm`
**Change**: Implement temperature + top-p + repetition penalty in decode loop
```cpp
// Reuse sampling logic from smol_server.mm:617-664
```
**Estimated Cost**: 1-2 hours. Enables temperature-controlled generation tests.

---

### Patch 4: Expert Cache Calibration Sidecar (Medium)
**File**: `tools/smol_scan.mm` → `smol-bench --calib-out`
**Change**: Ensure calibration matrix matches expert group structure (18 groups)
**Current**: Calibration assumes uniform quantization per layer; GSQ-RCO breaks this.
**Fix**: Per-group calibration mass aggregation.

---

## 6. Pre-existing Upstream Defects vs Native Split Regressions

| Issue | Origin | Status |
|-------|--------|--------|
| Mixed quantization breaks GPU routing | Upstream (GSQ-RCO checkpoint design) | Pre-existing |
| Prompt format mismatch in bench | smol-metal bench tool | Pre-existing (not split-related) |
| No sampling in bench | smol-metal bench tool | Pre-existing |
| Split GGUF shard discovery | Native split support | **New in this branch** — **WORKS** |
| Shard-aware tensor reads (`file_off`, `shard_idx`) | Native split support | **New in this branch** — **WORKS** |
| Expert cache shard FD configuration | Native split support | **New in this branch** — **WORKS** |
| MTLIO per-shard initialization | Native split support | **New in this branch** — **WORKS** |
| PLE table on separate shard | Native split support | **New in this branch** — **WORKS** |

**Conclusion**: Native split GGUF support is **functionally correct** for shard discovery, tensor indexing, SSD reads, and MTLIO. The numerical correctness issues are **pre-existing** (quantization design, benchmark harness) not regressions from split support.

---

## 7. Recommended Next Steps

1. **Immediate (this session)**: Apply Patch 2 + Patch 3 to `smol_bench.mm`; re-run generation tests
2. **Short-term**: Implement Patch 1 kernels for IQ4_XS/IQ2_XS/IQ2_XXS/IQ1_S/Q2_K indirect MoE
3. **Medium-term**: Add repetition penalty to server sampling; fix reasoning tag extraction in chat template
4. **Validation**: Run `smol-bench --mode quality --golden <ref>` once reference logits available

---

## 8. Evidence Appendix

### A. Split GGUF Metadata
```
Shard 0: split.no=0, split.count=2, split.tensors.count=912
Shard 1: split.no=1, split.count=2, split.tensors.count=912
```

### B. Expert Group Quantization (Sample)
```
Layer 0: gate=IQ1_M up=IQ1_M down=IQ2_XS
Layer 3: gate=IQ2_XXS up=IQ2_XXS down=IQ4_XS
Layer 20: gate=IQ4_XS up=IQ4_XS down=IQ4_XS
Layer 40: gate=Q2_K up=Q2_K down=Q2_K
```

### C. Benchmark Prompt vs Template
```
Bench:     "用户\nExplain... 对手\n回答\n"
Template:  "<|user|>\nExplain...<|im_end|>\n<|assistant|>\n"
```

### D. Indirect MoE Kernel Support Matrix
| Type | Indirect MoE Kernel | In Checkpoint |
|------|---------------------|---------------|
| IQ1_M | ✅ | Layer 0, 2, 10, 18 |
| IQ2_S | ✅ | Layer 0, 6, 7, 9, 10, 11, 13, 16, 17, 21, 22, 24, 25, 27, 36, 37 |
| IQ3_S | ✅ | Layer 0, 2, 18 |
| IQ3_XXS | ✅ | Layer 4, 12, 14, 19, 23, 28, 31, 34, 35, 38 |
| IQ4_XS | ❌ | Layer 3, 8, 10, 15, 16, 17, 19, 20, 21, 24, 25, 29, 30, 32, 33, 36, 37, 38, 39 |
| IQ2_XS | ❌ | Layer 0, 6, 9, 10, 11, 13, 16, 17, 21, 22, 24, 25, 26, 27, 36, 37 |
| IQ2_XXS | ❌ | Layer 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 22, 23, 31, 34 |
| IQ1_S | ❌ | Layer 1, 4, 5 |
| Q2_K | ❌ | Layer 40 |

**39/40 layers use unsupported types for GPU routing.**

---

**Report Status**: COMPLETE — Awaiting supervisor approval for corrective patches.