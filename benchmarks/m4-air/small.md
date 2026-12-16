# Qwen3.5 4-bit on an M4 MacBook Air with 16 GB

## Consecutive runs with the smaller draft vocabulary

The updated small-model path submits draft work while the CPU builds the verification graph. It scores 32,768 draft candidates and all 248,320 target tokens. The 4B path is unchanged. The worker still calibrates its Metal dispatch interval locally and sizes its idle cache for the device.

| Model | Stock tokens/s | Larpy tokens/s | Larpy range | Goal | Replies meeting goal |
|---|---:|---:|---:|---:|---:|
| [0.8B](qwen35-0.8b-sustained.json) | 175.49 | 258.70 | 240.84–277.00 | 300 | 0/4 |
| [2B](qwen35-2b-sustained.json) | 79.30 | 122.38 | 107.25–132.33 | 150 | 0/4 |

After warm-up, Larpy ran all four prompts back-to-back before stock MLX generated its replies. Each generated 512 tokens per prompt. All 4,096 Larpy tokens matched greedy MLX, including the last token of every reply. Both sessions had normal memory pressure and zero swap. These short sessions do not establish long-term thermal equilibrium. The alternating tests below used a different order.

A [separate 2B comparison](qwen35-2b-ab.json) alternated the old and updated Larpy decoders on the same four prompts. Aggregate throughput went from 117.16 to 120.47 tokens/s (+2.8%). The first pair overlapped a smoke test, so both timings for that prompt were discarded and repeated after cooling. All hashes matched stock. This small difference needs confirmation on more devices.

At the observed acceptance rate, 0.8B needed 6.82 ms per block and took 7.91 ms. For 2B the figures were 13.90 and 17.04 ms. Estimated weight traffic at the goals was 71.03 and 86.51 GB/s, respectively. The measured contiguous read probes were 96.73 and 94.36 GB/s. These estimates assume one complete weight pass per verification and one draft pass per proposal. They omit caches, recurrent state, activations and dispatch overhead. A read probe cannot establish a hard hardware ceiling.

The reports predate thermal logging. A later tuning sweep slowed down while macOS reported a fair thermal state and was stopped. New sustained runs require a nominal starting state and record thermal state at the beginning and end. Use `--sustained` in the command below for this test. The goal passes only when every reply reaches it using unrounded timing.

## Earlier alternating runs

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

The default uses two drafts. Pass `--vocab 65536` to test the earlier draft vocabulary size. The target still scores its full vocabulary. Try `--depth 1` or `--depth 3` to compare on another Mac. The script stops on early completion or a failed reference check. The guard monitors memory pressure and swap.
