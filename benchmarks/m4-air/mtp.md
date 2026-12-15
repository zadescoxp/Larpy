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

Use the [setup instructions](../../README.md#experimental-qwen35-4b-metal-decoder) with MLX-LM 0.32.2 and MLX 0.32.5. Run from the project root with the MLX interpreter. The benchmark writes a separate result file. It samples macOS pressure and swap and cancels on a warning or over 192 MiB of swap growth. This guard belongs to the benchmark only.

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
