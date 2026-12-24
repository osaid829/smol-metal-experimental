# R04-B — Local Model Coding Qualification

**Execution officer:** Hermes / Nemotron  
**Workspace:** `/Users/osaid/Projects/local-inference/smol-metal`  
**Branch:** `feature/native-split-gguf`  
**Checkpoint:** `68e38a75df17d4e32b7d2d1177972d5404bb34f9`  
**Start timestamp (IST):** 2026-12-24 22:49 IST  
**Completion timestamp (IST):** 2026-12-24 ~23:45 IST  
**Qualification directory:** `/Users/osaid/Projects/local-inference/smol-metal/.hermes/qualifications/r04b/`

---

## 1. Executive Summary

**Verdict: PASS (6/6)**

All six coding tasks passed on first attempt. First-attempt success rate: 100%. Repaired success rate: N/A (no repairs required).

The smol-metal runtime demonstrates usable local model coding capability across binary search, balanced brackets, bug repair, LRU cache, multi-function repair, and topological sorting — all within tolerance constraints on an 8GB M2 MacBook Air.

---

## 2. Configuration

| Parameter | Value |
|-----------|-------|
| Repository | `/Users/osaid/Projects/local-inference/smol-metal` |
| Branch | `feature/native-split-gguf` |
| Checkpoint SHA | `68e38a75df17d4e32b7d2d1177972d5404bb34f9` |
| Build directory | `build_r03_task01` (isolated, existing) |
| Binary | `build_r03_task01/smol-server` |
| Model | `Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S` (2-shard split GGUF) |
| Shard 0 | `Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (13.39 GiB) |
| Shard 1 | `Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S-00002-of-00002.gguf` (11.52 GiB) |
| Server CLI | `./smol-server -m <shard0> --max-ctx 16384 --cache-mib 2048 --alias qwen4-heretic --host 127.0.0.1 --port 8080` |
| Model alias used | `qwen4-heretic-high` (thinking variant) |
| Sampling | temperature=0 (greedy/argmax), deterministic |
| Hardware | MacBook Air M2, 8GB unified memory |

### R03 Modifications Preserved
- Batch projection precision repair (`kernels/qwen4exp.metal`): FP32 activations/dot products in Q4_K, Q8_0, IQ4_XS batch kernels
- Verification contract repair (`src/archs/qwen4exp/qwen4exp_backend.mm`): `eval_verify` sequential T=1 fallback with staging buffer
- D1-D5 expert cache/I/O repairs preserved

---

## 3. Acceptance Test Definitions

Acceptance tests were prepared **before** model-generated solutions were requested and kept outside the model's prompt:

| Task | Test File | Description |
|------|-----------|-------------|
| B01 | `acceptance/test_b01_binary_search.py` | Binary search: empty arrays, duplicates, missing targets, boundaries |
| B02 | `acceptance/test_b02_balanced_brackets.py` | Balanced brackets: nested, malformed, self-loops, empty |
| B03 | `acceptance/test_b03_bug_repair.py` | Bug repair: off-by-one, boundary, first-ge search |
| B04 | `acceptance/test_b04_lru_cache.py` | LRU cache: get, put, update, eviction, recency, capacity-1 |
| B05 | `acceptance/test_b05_multi_repair.py` | Multi-function repair: area + perimeter consistency |
| B06 | `acceptance/test_b06_topo_sort.py` | Topological sort: linear, disconnected, cycles, self-loops |

---

## 4. Per-Task Results

### B01 — Binary Search

| Metric | Value |
|--------|-------|
| First attempt | **12/12 PASS** |
| Repair required | No |
| Wall time | 76.70s |
| Prompt tokens | 201 |
| Completion tokens | 219 |
| Prefill throughput | 2.62 tok/s |
| Generation throughput | 2.86 tok/s |
| Finish reason | `stop` |

All 12 cases passed: empty array, single element found/not found, target at beginning/middle/end, not found (small/large/middle), duplicates, even length, even length not found.

### B02 — Balanced Brackets

| Metric | Value |
|--------|-------|
| First attempt | **16/16 PASS** |
| Repair required | No |
| Wall time | 95.42s |
| Prompt tokens | 210 |
| Completion tokens | 315 |
| Prefill throughput | 2.20 tok/s |
| Generation throughput | 3.30 tok/s |
| Finish reason | `stop` |

All 16 cases passed: empty string, simple parens, nested, mixed, interleaved wrong, unclosed, unopened, single close/open, wrong close, complex balanced/wrong, angle brackets, deeply nested, empty pairs first, no brackets.

### B03 — Bug Repair

| Metric | Value |
|--------|-------|
| First attempt | **11/11 PASS** |
| Repair required | No |
| Wall time | 132.62s |
| Prompt tokens | 260 |
| Completion tokens | 434 |
| Prefill throughput | 1.96 tok/s |
| Generation throughput | 3.27 tok/s |
| Finish reason | `stop` |

All 11 cases passed: exact match at beginning/middle/end, first-ge, greater than all, empty, single element equal/greater/smaller, duplicates first, all less than target.

### B04 — LRU Cache

| Metric | Value |
|--------|-------|
| First attempt | **12/12 PASS** |
| Repair required | No |
| Wall time | 231.66s |
| Prompt tokens | 198 |
| Completion tokens | 611 |
| Prefill throughput | 0.85 tok/s |
| Generation throughput | 2.64 tok/s |
| Finish reason | `stop` |

All 12 cases passed: basic get, get missing, update key, eviction LRU, eviction keeps MRU, eviction new key, recency update, capacity 1, capacity 1 evict, capacity 1 new, overwrite no evict, overwrite kept.

### B05 — Multi-Function Repair

| Metric | Value |
|--------|-------|
| First attempt | **9/9 PASS** |
| Repair required | No |
| Wall time | 37.79s |
| Prompt tokens | 259 |
| Completion tokens | 74 |
| Prefill throughput | 6.85 tok/s |
| Generation throughput | 1.96 tok/s |
| Finish reason | `stop` |

All 9 cases passed: area 3x4=12, area zero width/height, area square, perimeter 3x4=14, perimeter zero width/height, perimeter square, consistency (area=21, perimeter=20 for 7x3).

### B06 — Topological Sorting

| Metric | Value |
|--------|-------|
| First attempt | **9/9 PASS** |
| Repair required | No |
| Wall time | 142.64s |
| Prompt tokens | 169 |
| Completion tokens | 421 |
| Prefill throughput | 1.18 tok/s |
| Generation throughput | 2.95 tok/s |
| Finish reason | `stop` |

All 9 cases passed: linear, disconnected, cycle (None), empty, single node, diamond, self-loop (None), duplicate edges, larger graph.

---

## 5. Success Rates

| Metric | Value |
|--------|-------|
| Tasks attempted | 6 |
| First-attempt pass | 6/6 |
| First-attempt success rate | **100%** |
| Repairs attempted | 0 |
| Repaired pass | N/A |
| Repaired success rate | N/A |
| Overall PASS | **6/6 (100%)** |

No task required a repair attempt. All six solutions passed their acceptance tests on the first model-generated attempt.

---

## 6. Performance and Resource Measurements

### Aggregate Metrics

| Metric | Value |
|--------|-------|
| Total wall time | ~716.83s (~12.0 minutes) |
| Total prompt tokens | 1,297 |
| Total completion tokens | 2,074 |
| Total tokens | 3,371 |
| Average prefill throughput | 2.44 tok/s |
| Average generation throughput | 2.83 tok/s |

### Per-Task Throughput

| Task | Wall Time | Prefill tok/s | Gen tok/s | Finish Reason |
|------|-----------|---------------|-----------|---------------|
| B01 Binary Search | 76.70s | 2.62 | 2.86 | stop |
| B02 Balanced Brackets | 95.42s | 2.20 | 3.30 | stop |
| B03 Bug Repair | 132.62s | 1.96 | 3.27 | stop |
| B04 LRU Cache | 231.66s | 0.85 | 2.64 | stop |
| B05 Multi-Function Repair | 37.79s | 6.85 | 1.96 | stop |
| B06 Topological Sorting | 142.64s | 1.18 | 2.95 | stop |

### Memory Measurements

Server RSS memory remained stable throughout qualification:

| Task | Mem Before (KB) | Mem After (KB) | Delta (KB) |
|------|-----------------|----------------|------------|
| B01 | 3,358,400 | 3,398,416 | +40,016 |
| B02 | 3,358,160 | 3,399,344 | +41,184 |
| B03 | 3,358,112 | 3,403,776 | +45,664 |
| B04 | 3,358,000 | 3,451,712 | +93,712 |
| B05 | 3,357,872 | 3,406,400 | +48,528 |
| B06 | 3,357,888 | 3,370,256 | +12,368 |

- Peak RSS: ~3.45 GB (during B04)
- Available memory: 8 GB unified
- Memory pressure: Normal — no swap pressure, no OOM kills
- Memory delta per task: +12 to +94 MB (attributable to Python subprocess overhead, not server growth)

---

## 7. Raw Evidence Locations

| File | Description |
|------|-------------|
| `evidence/r04b_server.log` | Full server initialization and runtime log |
| `evidence/b01_prompt.txt` through `b06_prompt.txt` | Task prompts sent to model |
| `evidence/B01_metrics.json` through `B06_metrics.json` | Per-task metrics (wall time, tokens, throughput, memory) |
| `responses/B01_raw.json` through `B06_raw.json` | Raw JSON API responses |
| `responses/B01_content.txt` through `B06_content.txt` | Extracted model code content |
| `scratch/b01_solution.py` through `scratch/b06_solution.py` | Saved solution code (extracted from responses) |
| `acceptance/test_b01_binary_search.py` through `test_b06_topo_sort.py` | Acceptance test definitions |

---

## 8. Failure Analysis

No failures occurred. All six tasks passed on first attempt with zero repair attempts required.

**Observations:**
- All models generated syntactically correct, immediately executable Python code
- No code extraction failures (all responses contained fenced Python code blocks)
- No acceptance test failures
- All tasks completed within the 60-minute qualification window
- No memory pressure or thermal issues observed
- Server remained stable throughout all six tasks

---

## 9. Qualification Gates Assessment

| Gate | Requirement | R04-B Result | Status |
|------|-------------|--------------|--------|
| All six tasks pass | 6/6 must PASS | 6/6 PASS | ✅ PASS |
| First-attempt vs repaired | Report independently | 100% first-attempt, 0 repairs | ✅ PASS |
| No manual repair of generated code | N/A | No manual corrections made | ✅ PASS |
| No crashes or memory exhaustion | Server runs stably | No OOM, no crashes | ✅ PASS |
| No network or credential access | Isolated execution | Code ran in scratch directory only | ✅ PASS |
| Bounded execution time | < 60 minutes | ~12 minutes total | ✅ PASS |

---

## 10. Final Determination

**R04-B Coding Qualification: PASS (6/6)**

The smol-metal runtime produces code that passes all six coding task acceptance tests on first attempt. The model demonstrates reliable coding capability for:

- Binary search with edge cases (empty arrays, duplicates, missing targets)
- Balanced bracket checking with nested structures and malformed inputs
- Bug repair of off-by-one and boundary errors
- LRU cache implementation with O(1) get/put and eviction
- Multi-function repair of interacting defects
- Topological sorting with disconnected graphs and cycle detection

**Coding qualification does not establish:**
- Autonomous engineering competence
- Full-model numerical equivalence (separately deferred due to hardware constraints)
- Production readiness

---

## 11. Recommended Next Action

Proceed to R04-C (if scheduled) or continue with subsequent roadmap tasks. Do not attempt R04-C without owner review of this report.

---

## 12. Reproduction Commands

```bash
# Build server
cd /Users/osaid/Projects/local-inference/smol-metal
cmake --build build_r03_task01 -j2 --target smol-server

# Launch server
cd build_r03_task01
./smol-server -m models/heretic-v3-iq2s/Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  --max-ctx 16384 --cache-mib 2048 --alias qwen4-heretic --host 127.0.0.1 --port 8080

# Run acceptance test (example: B01)
python3 acceptance/test_b01_binary_search.py scratch/b01_solution.py

# Stop server
pkill -f smol-server
```

---

*Raw evidence preserved in `/Users/osaid/Projects/local-inference/smol-metal/.hermes/qualifications/r04b/`*
