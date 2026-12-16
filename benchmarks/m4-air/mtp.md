# Qwen3.5 4B on a 16 GiB M4 MacBook Air

The opt-in Metal decoder reached **61.00 tokens/s median** across 15 warm runs. Standard MLX reached 37.51 on the same prompts. Nine of 15 speculative runs cleared 60. Including prompt processing, the median rates were 58.03 and 36.26 respectively.

| Prompt | MLX tokens/s | Larpy MTP tokens/s | Identical decoded text |
| --- | ---: | ---: | --- |
| Electricity | 37.20 | 60.79 | Yes |
| Ocean currents | 37.52 | 54.21 | Yes |
| Computing history | 37.51 | 55.00 | No |
| Linked-list reversal | 37.55 | 65.15 | Yes |
| Binary search | 37.51 | 73.52 | Yes |

## How to interpret the result

The table shows the median of three trials per prompt. The overall result uses all 15 trials per engine. The prompts were used during tuning. The three essay prompts alone reached a median of 55.00 tokens/s with MTP. The two code prompts reached 71.07. These are short, greedy generations with thinking off. Throughput varies with how well the draft head predicts the next token. On prose, the target accepted 576 of 1,125 proposals. On code it accepted 468 of 582.

The timer starts at the first visible chunk and counts 127 remaining tokens through the worker's completion signal. Both paths use this same external timer (`stream_tps`). The separate `tps` field is the engine's own metric, which can use a different token count. `wall_tps` counts all 128 tokens from request to completion. Median warm request time fell from 3.53 to 2.21 seconds. Model loading, discovery and the warm-up are excluded. Median first text arrived in 147 ms with MLX and 126 ms with MTP.

Each round ran one worker at a time, reversing engine order in round two and rotating prompt order. Each worker did a discarded 16-token warm-up, then generated 128 tokens for each prompt without reusing prior conversations. Both used the Balanced profile and the same local MLX 4-bit checkpoint. No elevated memory pressure or swap growth was sampled. Peak MLX allocation reached 2.60 GB for standard decoding and 2.76 GB for MTP. This excludes other system memory.

## Output verification

Each engine produced stable text across rounds. On computing history, the first difference was at generated token 53. On the same prefix the unmodified MLX model scored “ very” and “ nature” at 17.0 each in single-token mode. In three-token blocks it scored “ nature” at 17.0 and “ very” at 16.875. The single-token path chose “ very” and both batched paths chose “ nature”. Replaying the generated tokens through the unmodified model in three-token blocks matched all 640 greedy choices. This check covers those prompts only. Exact reproduction of single-token generation is not guaranteed.

## Reproduce

Use the [setup instructions](../../ADVANCED.md#experimental-qwen35-4b-metal-decoder) with MLX-LM 0.32.2 and MLX 0.32.5. Run from the project root with the MLX interpreter. The benchmark writes a separate result file. It samples macOS pressure and swap and cancels on a warning or over 192 MiB of swap growth. This guard belongs to the benchmark only.

```sh
python3 benchmarks/experimental/compare_mtp.py --output build/q35/retest.json
python3 scripts/test_qwen35.py --mtp build/q35/mtp.safetensors --replay
```

[Raw timings, output hashes and prompts](mtp.json)

## Follow-up experiment with asynchronous Metal scheduling

The current decoder submits intermediate GPU work after layers 4, 12, 20 and 28 while Python constructs later operations. It keeps the two-token draft width. More aggressive variable-width experiments changed at least one token compared with the fixed-width batched reference and were excluded.

**The 75 tokens/s target was reached on binary search only.** The first comparison isolated the scheduling change by alternating both versions in one process with the same loaded model and head. Each generated 128 tokens per prompt, twice, swapping order in round two. Timing starts after the first token. Every response hash matched the original MTP benchmark. The median relative improvement across the ten pairs was 7.94%.

| Prompt | Original round 1 | Scheduled round 1 | Original round 2 | Scheduled round 2 |
| --- | ---: | ---: | ---: | ---: |
| Electricity | 52.64 | 57.73 | 53.93 | 57.90 |
| Ocean currents | 49.39 | 53.78 | 49.40 | 52.82 |
| Computing history | 53.04 | 57.11 | 52.35 | 56.55 |
| Linked-list reversal | 62.88 | 68.40 | 62.87 | 66.18 |
| Binary search | 70.20 | 75.72 | 69.10 | 75.50 |

A [separate 30-generation run](mtp-scheduled.json) used the original five-prompt benchmark script and worker timing. Its medians were **54.47 tokens/s scheduled MTP** and **35.15 standard MLX**, or 51.84 and 33.77 including prompt time. No MTP run reached 75 in that test. Both engines ran more slowly than in the earlier session. Use the alternating pairs above to assess the scheduling change. Memory pressure remained normal and sampled swap usage never exceeded the starting level.

The desktop comparison uses a different mix of two coding prompts and one explanation. Its smoke test returned 64.48 tokens/s with MTP and 35.16 with MLX including prompt time. The desktop does not use these results to set Auto.

## Sustained throughput and quality

Count all tokens after the first in each response and divide by total decode time, including stalls. The two earlier sessions each produced 1,905 such tokens in 861 verification blocks. At 2.213 tokens per block, sustaining 75 tokens/s requires **29.50 ms per block** including drafting, verification and host overhead.

| Archived session | Combined tokens/s | ms/block | Runs at or above 75 |
| --- | ---: | ---: | ---: |
| [Original](mtp.json) | 60.62 | 36.50 | 1/15 |
| [Scheduled](mtp-scheduled.json) | 53.82 | 41.11 | 0/15 |

These estimates reconstruct elapsed time from rounded rates. All 15 scheduled outputs matched the saved MTP hashes. The sessions ran under different conditions.

Single exploratory passes over the same five 128-token prompts averaged 61.10 tokens/s with an 8-bit prediction head, 60.66 with earlier draft dispatch and 61.08 with packed projections and scheduling changes. All matched the five text hashes with two draft tokens. The packed variant peaked at 77.41 on binary search. With three draft tokens the 8-bit experiment changed the computing-history response. None of these variants shipped.

Run from the project root on Apple silicon with the local model and head installed. Choose fresh output paths.

```sh
.mlx-env/bin/python benchmarks/experimental/compare_mtp.py --mtp-only --output build/q35/quality.json
.mlx-env/bin/python benchmarks/experimental/sustain_mtp.py --output build/q35/sustain.json
```

The first test checks all saved MTP responses. The second generates four consecutive 512-token responses after warmup, then checks every greedy choice against the unmodified MLX model using three-position batches. This checks agreement at the chosen batch width. Single-token MLX can round differently. The long test aborts on elevated memory pressure, a sampled swap increase over 128 MiB, early termination or a token mismatch.

### Four new prompts on the M4 Air

The [completed run](mtp-sustained.json) achieved **55.08 tokens/s** across 2,044 post-first tokens, or **53.96 tokens/s** including prompt time with the model warm. Weather, cache implementation, itinerary and CSV parser scored 55.92, 56.45, 52.79 and 55.32 respectively. All 2,048 tokens matched the batched reference. This covers about 37 seconds of decoding, too short to establish thermal steady state.

An initial attempt stopped on a memory warning. After recovery, pressure stayed normal throughout the completed run and sampled swap never exceeded its starting value. Peak MLX allocation was 2.60 GiB.

With 2.116 tokens per block on this workload, reaching 75 requires reducing average block time from 38.41 to 28.21 ms (26.6%) at unchanged acceptance. At unchanged block time it would require 2.88 tokens per block, close to the three-token maximum.

## Per-device Metal scheduling on the 16 GiB M4 Air

The [15 short trials](mtp-adaptive.json) averaged 57.64 tokens/s combined and matched every archived response. The three fresh workers selected dispatch intervals of 16, 8 and 8 layers respectively. Each worker used a 64 MiB idle cache limit. Timing differences this small can vary with system load.

The [four 512-token responses](mtp-adaptive-long.json) averaged 54.75 tokens/s versus the earlier 55.08. These separate sessions show no clear speedup. All four hashes matched the prior long run and all 2,048 greedy choices matched the batched reference. Sampled pressure stayed normal with zero swap. The long run selected 8 layers.

### Why pause tuning this configuration?

The long test now measures a 256 MiB contiguous GPU sum before loading weights. It reports the median input rate over ten timed reads after three warmups. The local result was 98.52 GB/s. This is a synthetic comparison point, not a hardware maximum.

Estimate weight traffic by counting the quantized target parameters once per verification block, plus the prediction head and its share of the embedding projection once per proposed token. At the observed acceptance, this gives an estimated 69.62 GB/s during generation and 95.38 GB/s at 75 tokens/s. The estimate omits state, activations and repeated reads, and cache reuse can reduce physical traffic. It does not measure DRAM counters.

The target would consume about 97% of the synthetic read rate for weights alone. Further scheduling changes seem unlikely to close that gap on this machine. Revisit if draft acceptance improves or the decoder can move fewer bytes while preserving reference choices. Test other Macs with the same commands above before drawing conclusions about their performance.
