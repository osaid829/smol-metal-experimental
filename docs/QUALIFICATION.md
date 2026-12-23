# Qualification results

**Generation correctness remains under active development and is not yet qualified.**

## Experimental split GGUF

R02 reported execution of a two-shard Qwen4-35B-A3B GSQ-RCO IQ2_S-named checkpoint, totaling 23.19 GiB on disk.

| Measurement | Reported result |
|---|---:|
| Decode | 13.01 tok/s |
| Prefill at 512 tokens | 119.9 tok/s |
| Expert cache hit rate | 82.7% |

R02-B reported matching sampled tensor and PLE byte reads. R02-C reported server startup in about 4.68 seconds and the following component sizes.

| Component | Reported size |
|---|---:|
| Resident weights | 1,236.4 MiB |
| Expert cache | 2,040.8 MiB |
| PLE table on SSD | 10.73 GiB |
| Recurrent state | 32.8 MiB |
| KV cache at 16K | 170 MiB |

The real run used file reads when Metal I/O was unavailable. Component sizes do not represent total physical footprint. R02-C passed simple arithmetic in both modes and the factual no-thinking case. Exact-output and explanation checks did not pass. These results do not qualify generation.

No standalone R01 record is available in the recovered material.

## Upstream baseline

The upstream [pinned plan](https://github.com/hyperionaidev/smol-metal/blob/be998fb3c27acccb29bc91b09e4a7a21c882b5a2/hillclimb/PLAN.md) reports a separate Qwen4-35B-A3B IQ1_M single-file run on an 8 GB M1 MacBook Pro on AC power. Its optimized default with a pack sidecar reported 27.05 tok/s median decode over six 64-token prompts, 196.9 tok/s prefill at 512 tokens and 5,009 MiB physical footprint. The baseline reported 11.79 tok/s, 127.4 tok/s and 5,166 MiB respectively. Max-prefill variants reported 208.6–215.2 tok/s.

These upstream figures describe a different checkpoint and configuration. They do not qualify the split-GGUF experiment.
