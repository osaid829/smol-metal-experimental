# R04-C0 — Performance Reconciliation Report

**Date:** Friday, December 25, 2026  
**Workspace:** `/Users/osaid/Projects/local-inference/smol-metal`  
**Branch:** `feature/native-split-gguf`  
**Current HEAD:** `68e38a75df17d4e32b7d2d1177972d5404bb34f9` (checkpoint: native split-GGUF R03 repairs and R04-A behavioral pass)  
**R02-C HEAD:** `be998fb` (docs: streamline README for readability and quickstart clarity)  
**Hardware:** MacBook Air M2, 8 GB unified memory  
**Model:** Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S (23.19 GiB, 2 shards, mixed quantization incl. IQ2_S, Q4_K, Q8_0, BF16, F32, etc.)

---

## 1. Measured Findings (existing evidence)

### 1.1 R04-B server mode (n_ctx=16384, thinking variant `qwen4-heretic-high`, effort=0.9)

Source: `.hermes/qualifications/r04b/evidence/r04b_server.log` lines 235-240

| Task | Prompt tok | Gen tok | Think tok | Prefill (s) | Prefill tok/s | Gen (s) | Gen tok/s | Finish |
|------|-----------|---------|-----------|-------------|---------------|---------|-----------|--------|
| B01 | 201 | 219 | 488 | 3.59 | 56.0 | 72.75 | 3.01 | stop |
| B02 | 210 | 315 | 766 | 3.90 | 53.9 | 91.25 | 3.45 | stop |
| B03 | 260 | 434 | 966 | 3.80 | 68.3 | 128.60 | 3.37 | stop |
| B04 | 198 | 611 | 195 | 7.24 | 27.4 | 223.48 | 2.73 | stop [kv_preserved:694] |
| B05 | 259 | 74 | 19 | 6.22 | 41.7 | 30.44 | 2.43 | stop |
| B06 | 169 | 421 | 0 | 3.26 | 51.8 | 139.15 | 3.03 | stop |

- **Weighted average decode:** 3.02 tok/s
- **Min decode:** 2.43 tok/s (B05)
- **Max decode:** 3.45 tok/s (B02)
- **TTFT mean:** 4.67s (B06=3.26s, B01=3.59s, B03=3.80s, B02=3.90s, B05=6.22s, B04=7.24s)
- **KV cache:** Q8_0, 170.0 MiB at n_ctx=16384
- **Expert cache:** 2040.8 MiB / 9612.0 MiB on disk
- **MTLIO:** unavailable (pread fallback)
- **Resident weights:** 1236.4 MiB

### 1.2 Probe 2 — bench mode (ctx=512, no thinking, cache-mib=2048, decode=16)

Source: `/tmp/probe2_bench.log` (executed 2026-12-25, binary `build_r03_task01/smol-bench`)

```
smol-bench [run] mode=bench arch=qwen4exp init=3.97s phys=3972 MiB metal=3654 MiB
  prefill 128 tok: 5.72 s = 22.4 tok/s
  prefill 512 tok: 8.05 s = 63.6 tok/s
  prompt[0] (pt=29, ttft=1.47s): gen=16 in 6.72s = 2.38 tok/s
  prompt[1] (pt=35, ttft=1.38s): gen=16 in 6.78s = 2.36 tok/s
  prompt[2] (pt=53, ttft=1.70s): gen=16 in 6.47s = 2.47 tok/s
  prompt[3] (pt=36, ttft=1.16s): gen=16 in 7.32s = 2.19 tok/s
  prompt[4] (pt=32, ttft=1.40s): gen=16 in 8.39s = 1.91 tok/s
  prompt[5] (pt=25, ttft=2.04s): gen=16 in 8.54s = 1.87 tok/s [LOOP!]
SUMMARY [run]: pf128=22.4 pf512=63.6 | decode_median=2.27 tok/s (min=1.87 max=2.47 loops=1) | hit=68.6% | phys=3950 MiB metal=3654 MiB
```

- **Decode median:** 2.27 tok/s (min=1.87, max=2.47)
- **Prefill 128 tok:** 22.4 tok/s
- **Prefill 512 tok:** 63.6 tok/s
- **Physical memory:** 3950-3972 MiB
- **Metal memory:** 3654 MiB

### 1.3 R02-C actual server log measurements (n_ctx=16384)

Source: `R02_C_QUALIFICATION_REPORT.md` section 6

| Test | Prefill tok | Prefill (s) | Prefill tok/s | Gen tok | Gen (s) | Gen tok/s |
|------|-----------|-------------|---------------|---------|---------|-----------|
| Arithmetic no-think | 37 | 3.24 | 11.4 | 1 | 2.08 | 0.48 |
| Factual think | 34 | 4.70 | 7.2 | 16 | 5.56 | 2.88 |

### 1.4 Claimed baseline (GitHub README, NOT reproducible)

Source: `https://github.com/osaid829/smol-metal-experimental/blob/main/README.md` "Measured progress" table

| Metric | Claimed value |
|--------|--------------|
| Decode | 13.01 tok/s |
| Prefill, 512 tokens | 119.9 tok/s |
| Expert cache hit rate | 82.7% |
| Resident weights | 1,236.4 MiB |
| Expert cache allocated | 2,040.8 MiB |
| KV cache at 16K context | 170 MiB |

---

## 2. Configuration Differences: R02-C vs R04-B

| Factor | R02-C (claim) | R04-B (measured) | Probe 2 (measured) |
|--------|--------------|------------------|-------------------|
| Git HEAD | be998fb | 68e38a7 (+R03 repairs) | 68e38a7 (+R03 repairs) |
| Mode | bench (`--mode bench`) | server (chat API / `step()`) | bench (`--mode bench`) |
| Context | `--ctx 512` | `--max-ctx 16384` | `--ctx 512` |
| KV cache | 5.3 MiB (claimed at 512) | 170.0 MiB (Q8_0 at 16384) | 5.3 MiB (Q8_0 at 512) |
| Thinking | none | thinking variant (effort=0.9) | none |
| Expert cache | 2040.8 MiB | 2040.8 MiB | 2040.8 MiB |
| MTLIO | unavailable (pread) | unavailable (pread) | unavailable (pread) |
| Decode tok/s | **13.01** (claimed) | 3.02 (weighted avg) | 2.27 (median) |
| Prefill 512 tok/s | **119.9** (claimed) | 68.3 (max observed) | 63.6 |

---

## 3. Analysis: What Explains the 13.01 → 3.02 Discrepancy?

### 3.1 Bench vs server mode — NOT the cause

Probe 2 (bench mode, ctx=512, no thinking) achieves **2.27 tok/s** decode median. R04-B (server mode, n_ctx=16384, thinking) achieves **3.02 tok/s** weighted avg. These are in the same range. The mode difference does not explain a 4.3× gap.

### 3.2 Thinking tokens — NOT the sole cause

B06 has **0 thinking tokens** and still decodes at **3.03 tok/s**, essentially identical to the weighted average of 3.02 tok/s. Thinking adds tokens but does not explain the baseline gap.

### 3.3 HTTP overhead — NOT the cause

The R04-B server logs measure generation time directly (wall clock from server), not client-measured. HTTP overhead was separately measured at ~0.4% and is negligible.

### 3.4 Context size (512 vs 16384) — partial factor for prefill, not decode

Probe 2 prefill at 512 tok: 63.6 tok/s. R04-B prefill at up to 260 tok (within n_ctx=16384): 27.4-68.3 tok/s. The prefill rates are comparable. Decode is per-token and should not be significantly affected by total KV cache size beyond attention over cached keys, which is already reflected in the measurements.

### 3.5 Code state change (be998fb → 68e38a7) — LIKELY PRIMARY FACTOR

Current HEAD `68e38a7` includes R03 repairs on top of R02-C's HEAD `be998fb`:

```
24 files changed, 5306 insertions(+), 363 deletions(-)
- kernels/qwen4exp.metal              31 lines  (R03 batch projection kernel repairs)
- src/archs/qwen4exp/qwen4exp_backend.mm  324 lines  (R03 backend repairs)
- src/core/expert_cache.h             503 lines  (expert cache rework)
- src/core/gguf_utils.h               459 lines  (GGUF utils rework)
- src/core/metal_runtime.h            183 lines  (Metal runtime changes)
- split.patch                        1973 lines  (split-GGUF infrastructure)
```

The R03 repairs (batch projection precision fixes, backend verification contract changes) may have introduced performance regressions. This has not been isolated experimentally.

### 3.6 The 13.01 tok/s figure is not from actual R02-C logs

The R02-C qualification report's actual server log measurements show:
- Arithmetic no-think: gen 1 tok in 2.08s = 0.48 tok/s
- Factual think: gen 16 tok in 5.56s = 2.88 tok/s

These are **consistent with current measurements** (~2.3-3.0 tok/s). The 13.01 tok/s figure appears only in the GitHub README "Measured progress" table, which may reflect an earlier, different hardware/software state or aspirational targets.

---

## 4. Hypotheses (unverified)

| Hypothesis | Status | Evidence |
|------------|--------|----------|
| R03 kernel/backend repairs reduced decode throughput | UNVERIFIED | Plausible given 5306 lines changed between be998fb and 68e38a7, but not isolated |
| 13.01 tok/s measured on different hardware/thermal state | UNVERIFIED | README figure not corroborated by any server log |
| Expert cache warmup differences between bench and server | UNVERIFIED | Probe 2 shows cold-cache bench at 2.27 tok/s, similar to R04-B server |
| n_ctx=16384 KV cache pressure causes decode slowdown | UNLIKELY | Probe 2 at ctx=512 shows same 2.27 tok/s decode |
| Thinking mode reduces throughput | PARTIAL | B06 (0 think) at 3.03 tok/s ≈ weighted avg 3.02 tok/s |

---

## 5. Conclusion

**Measured decode throughput is ~2.3-3.0 tok/s in both bench and server modes.** The claimed 13.01 tok/s baseline from the GitHub README is **not reproducible** with the current code (HEAD 68e38a7, which includes R03 repairs).

The discrepancy is **not explained by:**
- Bench vs server execution mode
- Thinking/reasoning tokens
- HTTP overhead
- Context size (512 vs 16384)

The most likely explanation is that the 13.01 tok/s figure predates the R03 repairs (HEAD be998fb → 68e38a7 added 5306 lines including kernel precision fixes and backend verification changes) or was measured under non-representative conditions. The R02-C actual server log measurements (max 2.88 tok/s gen) are consistent with current results.

**Recommendation:** Before proceeding to R04-C, either (a) re-measure baseline at HEAD be998fb to confirm whether R03 repairs caused a performance regression, or (b) accept ~3.0 tok/s as the current baseline and update the expected performance figures. Do not treat 13.01 tok/s as a release-qualified baseline.

---

## 6. Diagnostic files created/used

| File | Purpose |
|------|---------|
| `/tmp/probe2_bench.log` | Probe 2 output: bench mode at ctx=512, decode=16, cache-mib=2048 |
| `/tmp/probe1_bench.log` | Probe 1 (killed): stuck at initialization, no benchmark output |
| `.hermes/qualifications/r04b/evidence/r04b_server.log` | R04-B server timing log (primary source) |
| `.hermes/qualifications/r04b/evidence/B0*_metrics.json` | R04-B per-task client metrics (6 files) |
| `R02_C_QUALIFICATION_REPORT.md` | R02-C baseline report |

---

## 7. Probes executed

| Probe | Command | Result |
|-------|---------|--------|
| Probe 1 | `smol-bench --mode bench --decode 256 --ctx 512` (default cache) | Killed after 6+ min — stuck at initialization (expert cache 3575 MiB too large for 8 GB) |
| Probe 2 | `smol-bench --mode bench --decode 16 --ctx 512 --cache-mib 2048` | Completed — decode_median=2.27 tok/s, prefill 512=63.6 tok/s |

Probe 3 remains available but is not needed; existing evidence is sufficient.
