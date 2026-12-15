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
