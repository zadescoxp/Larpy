# Qwen3.5 4-bit on an M4 MacBook Air with 16 GB

Each row compares stock MLX-LM and Larpy Metal MTP on the same MLX Community snapshot. Links include the exact revision, prompts, timing, token hashes and dispatch calibration.

| Model | Stock tokens/s | Larpy tokens/s | Gain | Larpy range | Identical replies to stock |
|---|---:|---:|---:|---:|---:|
| [0.8B](qwen35-0.8b.json) | 177.55 | 244.99 | 38.0% | 227.45–271.15 | 4/4 |
| [2B](qwen35-2b.json) | 82.62 | 128.94 | 56.1% | 123.51–143.93 | 4/4 |
| [4B](qwen35-4b.json) | 36.70 | 51.17 | 39.4% | 44.87–59.36 | 0/4 |

MLX 0.32.5, MLX-LM 0.32.2. Each engine warmed up before four 512-token greedy replies with thinking disabled. The order alternated by prompt. Decode throughput divides all tokens after the first in each reply by combined decode time. Including prompt processing, Larpy reached 241.52, 126.65 and 50.18 tokens/s respectively. These are single-session results on one Mac. The desktop adds UI and transport overhead. Memory pressure stayed normal with zero swap. Peak MLX allocation across both engines was 0.63, 1.30 and 2.79 GB respectively.

For 0.8B and 2B the harness checks every generated token against stock single-token generation. For 4B it replays the candidate history through unmodified MLX in blocks of three. Every choice passed that check, but rounding can change the sequence compared with single-token decoding. The 4B timings therefore compare different completions. No semantic quality evaluation was performed. The [earlier 4B benchmark](mtp.md) used shorter replies and a different summary statistic.

## Reproduce

Follow [setup](../../ADVANCED.md#experimental-qwen35-metal-decoder) first. From the checkout, choose 0.8B or 2B and a fresh output file. For 4B set the head path to `build/q35/mtp.safetensors`.

```sh
size=0.8B
head="$HOME/Library/Application Support/Larpy/mtp-${size}.safetensors"
.mlx-env/bin/python benchmarks/experimental/small_mtp.py "$size" --head "$head" --output "run-$size.json"
```

The default uses two drafts and a 65,536-token draft vocabulary. The target still scores its full vocabulary. Try `--depth 1` or `--depth 3` to compare on another Mac. The script stops on early completion or a failed reference check. The guard monitors memory pressure and swap.
