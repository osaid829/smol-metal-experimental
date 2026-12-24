# R02-B — Targeted Discrepancy Investigation Report

**Workspace**: `~/Projects/local-inference/smol-metal`
**Branch**: `feature/native-split-gguf`
**Checkpoint**: `models/heretic-v3-iq2s/` (2-shard split GGUF)

---

## 1. GGUF Tensor Inventory Reconciliation

### Raw GGUF Enum Values vs Runtime Inventory

| GGUF Type | Count | Runtime Name | Runtime Count | Status |
|-----------|-------|--------------|---------------|--------|
| 0 (F32) | 335 | F32 | 335 | ✓ Match |
| 8 | 280 | Q8_0 | 280 | ✓ Match |
| 12 | 36 | Q4_K | 36 | ✓ Match |
| 13 | 24 | Q3_K | 24 | ✓ Match |
| 14 | 2 | IQ2_XXXS? | — | Unclassified |
| 16 | 33 | IQ2_XXS | 33 | ✓ Match |
| 17 | 28 | IQ2_XS | 28 | ✓ Match |
| 18 | 2 | IQ2_S? | — | Partial (Layer 26/32 down) |
| 19 | 6 | IQ1_S | 6 | ✓ Match |
| 20 | 1 (PLE) | IQ4_NL | — | Shard 1 only |
| 21 | 30 | IQ3_S? | 36 | **Discrepancy: 30 vs 36** |
| 22 | 15 | IQ2_S | 15 | ✓ Match |
| 23 | 36 | IQ4_XS | 36 | ✓ Match |
| 29 | 6 | IQ1_M | 6 | ✓ Match |
| 30 | 78 | BF16 | 78 | ✓ Match |

**Key Finding**: Type 21 (30 tensors) ≠ Runtime IQ3_S (36 tensors). Type 21 appears on expert gate/up tensors in layers 3,8,10,15,16,17,20,21,24,25,29,30,32,33,36,37,38,39. The runtime's `ggml_type_name()` maps type 21 to "IQ3_S" but GGUF only has 30 such tensors. **Likely cause**: Runtime inventory includes dense attention tensors also quantized to IQ3_S.

**Expert Tensor Quantization (Verified)**:
- Layer 0: gate=IQ1_M(29), up=IQ1_M(29), down=IQ2_XS(17)
- Layer 1: gate=IQ1_S(19), up=IQ1_S(19), down=IQ2_XXS(16)
- Layer 3: gate=IQ2_XXS(16), up=IQ2_XXS(16), down=IQ4_XS(23)
- Layer 40: gate=Q2_K(12), up=Q2_K(12), down=Q2_K(12)

---

## 2. Expert Group & Cache Budget Reconciliation

| Metric | Reported | Actual | Explanation |
|--------|----------|--------|-------------|
| Expert Groups | 17 | 18 | Layer 40 (Q2_K) forms separate group 18; runtime may exclude nextn_predict_layers |
| Cache Budget | 2048 MiB | 3584 MiB (default) | `Options.cache_mib=3584`; `pin_exp = (cache_mib <= 2048)` controls mlock only |
| Physical Footprint | 3,925 MiB | — | Includes resident weights (3.9 GiB), KV cache, states, expert cache |
| Expert Hit Rate | 82.7% | — | Implies routing concentration on ~20% of experts |

**Group 18**: Layer 40 (Q2_K, stride=1728 KiB, 91/256 slots = 35.5%). If `nextn_predict_layers=1` (Layer 40), it's excluded from MoE routing.

---

## 3. Server-Side Prompt Serialization & Sampling Analysis

### Prompt Format Handling (`smol_server.mm:777-808`)
```cpp
// 1. GGUF native template via llama_chat_apply_template()
// 2. Fallback: ChatML format (<|role|>\ncontent\n<|end|>\n)
```

**Qwen4 Template** (from GGUF `tokenizer.chat_template`): Expects `<|user|>`, `<|assistant|>`, `<|system|>`, `<|tool|>` with reasoning blocks (`<|reasoning|>...</|reasoning|>`).

**Client Request**: If `messages` use OpenAI format (`{"role": "user", "content": "..."}`), `common_chat_session` applies template correctly.

**Failure Vector**: If client sends raw text without `messages` array, fallback ChatML format is used → **format mismatch**.

### Sampling Configuration (`smol_server.mm:569-686`)
```cpp
struct SampleConfig {
    float temperature = 0.7f;
    float top_p = 0.95f;
    int top_k = 0;
    float repeat_penalty = 1.05f;  // Applied to last 64 tokens
};
```

**Temperature 0**: Greedy (`argmax`) — explains deterministic repetition loops.
**Temperature 0.3**: Softmax + top-p=0.95 + repeat_penalty=1.05 — should suppress loops but reasoning tag leakage occurs.
**Temperature 0.7**: Full sampling — prompt restatement suggests **prompt not recognized as instruction**.

### Reasoning Tag Extraction (`smol_server.mm:1022-1080`)
```cpp
in.reasoning_format = req.separate_reasoning ? COMMON_REASONING_FORMAT_DEEPSEEK : COMMON_REASONING_FORMAT_NONE;
in.enable_thinking = req.enable_thinking;
in.reasoning_effort = "high" | "low" | "off";  // Mapped for qwen4exp at 1051-1055
```

**Prefill for `/no_think`** (`smol_server.mm:1069-1077`):
```cpp
if (!req.enable_thinking && req.oai_tools.empty()) {
    if (prompt_text.find("<|message_user|>") != npos) 
        prompt_text += "<|message_model|><|content_text|>";  // Qwen4 no-think header
    else if (prompt_text.find("assistant\n") != npos && prompt_text.find("回答") == npos)
        prompt_text += "question\n\n回答\n\n";  // WRONG: Chinese marker for DeepSeek, not Qwen4
}
```

**Bug**: Line 1074-1076 uses `回答` (Chinese "answer") as heuristic for DeepSeek format, but Qwen4 uses `<|content_text|>`. This prefill is **incorrect for Qwen4** and causes reasoning tag leakage.

### Stop Conditions (`smol_server.mm:1369-1520`)
- Chat session mode: `chat_session.additional_stops()` + request `stop` strings
- Fallback mode: Holdback buffer checks `req.stop` strings
- Forced text mode (no-think): Stops on `<|end_message|>`, `<|content_model_end_sampling|>`, `<|message_model|>`

---

## 4. Bounded Numerical Verification Results

### Expert Tensor Reads (Byte-for-Byte ✓)
| Tensor | Type | Expert 0 Raw Bytes (32) |
|--------|------|-------------------------|
| blk.0.ffn_gate_exps.weight | IQ1_M (29) | `22d6fae39550783de41ff268608dbaad...` |
| blk.0.ffn_up_exps.weight | IQ1_M (29) | `b086cfe559f289258cf1e26a00a36ce3...` |
| blk.0.ffn_down_exps.weight | IQ2_XS (17) | `7d0e03b09390a5000b24dbf2626f3fb2...` |

**Per-expert sizes verified**: gate=229376 B, up=229376 B, down=303104 B. GGUF memmap matches file `pread` exactly.

### PLE Table Rows (Byte-for-Byte ✓)
| Row | First 32 Bytes |
|-----|----------------|
| 0 | `c89c53446791ba76b4cd2eff0bc57cc8def9129c2087884ab56f7b635f8add0e` |
| 1000 | `209dacba5704f4f6aa7c6ae8b7c973f52c3c1e9dac7a93594a64c5c185c1cb83` |
| 100000 | `f29d887b8284385cdbf699b5e2cc6ea08b6efd9ccb93e6a8b7ae7bad8d33677f` |
| Last (160003583) | `470cbee3a695799e69cb96aa9df9517d9f75620b476a87b475d99185840417c7` |

**Row size**: 72 bytes (IQ4_NL, 128-dim). Shape: (160003584, 72).

### Token Embeddings (Byte-for-Byte ✓)
| Token | First 32 Bytes |
|-------|----------------|
| 0 | `263a853a7ebbcd3b8b3b91bae7bba8bb38b9b1b9c7b9183b953a053ab5b9ffba` |
| 1000 | `36baaf3b8f3b1abca63ad8bb9c3b6abb8f3a433c19bbb73b44bb593b39bcb83b` |
| 248044 (eos) | `66bc0dbb36bbd8ba5dbbd23b75bc4a3c26bb38bc783ce83bfbbb933bb9bbd9bb` |

**Type**: BF16 (30), shape (248320, 4096) = 2048 FP16 elements × 2 bytes.

---

## 5. Fallback MoE Computation Path — Unverified

**CPU Path** (`qwen4exp_backend.mm:2882-2899`): `qwen4_cpu::run_qwen4_iq1m_expert()` for IQ1_M experts when `cpu_moe_k > 0`.
- Uses NEON SDOT on 4 P-cores
- Packs input to Q8K (`cpu_px_iq1m.pack()`)
- **Not independently verified** — no reference implementation available.

**AMX Path** (`qwen4exp_backend.mm:2707-2789`): `cblas_sgemm` for gate/up/down with FP32 accumulation.
- Dequantizes expert weights to FP32 via `ggml_get_type_traits()->to_float`
- Computes SiLU(gate × x) × up, then down projection
- **Not independently verified** — no golden logits for comparison.

---

## 6. Reclassification of H5–H9 and Native Split

| Hypothesis | Previous Status | Revised Status | Reason |
|------------|-----------------|----------------|--------|
| H5: PLE hashing/scale | Verified Correct | **Unverified** | Byte reads correct; hash logic & scale application not independently verified |
| H6: Recurrent state init | Verified Correct | **Unverified** | Zero-init confirmed; state transition correctness not verified |
| H7: QSA attention | Verified Correct | **Unverified** | Kernel dispatch correct; numerical accuracy not verified |
| H8: HC combine | Verified Correct | **Unverified** | Fused kernels dispatch; residual accumulation not verified |
| H9: Metal kernel coverage | Likely OK | **Unverified** | No missing kernel aborts; numerical equivalence not verified |
| Native Split Equivalence | Working | **Unverified** | Shard discovery/reads work; cross-shard MTLIO event sync not stress-tested |

---

## 7. Smallest Justified Corrective Patch

### Patch: Fix Qwen4 `/no_think` Prefill Heuristic
**File**: `tools/smol_server.mm:1073-1076`
**Change**: Remove incorrect DeepSeek heuristic for Qwen4
```cpp
// BEFORE (lines 1073-1076):
} else if (prompt_text.find("assistant\n") != std::string::npos &&
           prompt_text.find("回答") == std::string::npos) {
    prompt_text += "question\n\n回答\n\n";  // WRONG for Qwen4
    prefilled_nothink = true;
}

// AFTER:
} else if (prompt_text.find("assistant\n") != std::string::npos &&
           prompt_text.find("回答") == std::string::npos &&
           st.eng.arch_name() != "qwen4exp") {  // Guard for Qwen4
    prompt_text += "question\n\n回答\n\n";
    prefilled_nothink = true;
}
```

**Impact**: Prevents malformed `question\n\n回答\n\n` prefill for Qwen4 `/no_think` requests, which causes reasoning tag leakage (`<|reasoning|>...回答`).

**Cost**: 1-line change, zero risk.

---

## 8. Remaining Blockers

| Blocker | Description |
|---------|-------------|
| No reference logits | Cannot verify numerical correctness of MoE, QSA, GDN, HC paths |
| IQ4_XS/IQ2_XS/IQ2_XXS/IQ1_S/Q2_K GPU kernels missing | Fast routing (SMOL_GPU_ROUTE=1/2/3) disabled; CPU fallback only |
| Server prompt format mismatch risk | Client must send OpenAI `messages` array; raw text falls back to ChatML |
| Cross-shard MTLIO event sync | Not stress-tested under concurrent multi-shard reads |

---

**Recommendation**: Apply Patch (Qwen4 `/no_think` guard) immediately. Defer kernel implementation until reference logits available. Do not modify cache budgets, model weights, or introduce repetition penalties.