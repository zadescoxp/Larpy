# Qwen3.5 4-bit on an M4 MacBook Air with 16 GB

## 0.8B Metal verification kernels

The [combined run](qwen35-0.8b-conv.json) averaged **283.71 tokens/s** across four consecutive 512-token replies. Stock MLX averaged 177.76 tokens/s in the same session. All 2,048 greedy token IDs matched stock. Only one of four replies reached the sustained goal of 300 tokens/s.

| Stage | Aggregate tokens/s | Weather guide | LRU cache | Itinerary | CSV parser |
|---|---:|---:|---:|---:|---:|
| [Mixed draft](qwen35-0.8b-mixed.json) | 267.97 | 266.11 | 292.93 | 249.94 | 266.33 |
| [Compact checkpoints](qwen35-0.8b-delta.json) | 276.23 | 275.18 | 296.55 | 257.45 | 278.54 |
| [Plus fused convolution](qwen35-0.8b-conv.json) | 283.71 | 280.80 | 312.26 | 264.09 | 281.81 |

These are separate sessions on one Mac. The combined run reached 279.02 tokens/s including prompt processing. Peak MLX allocation was 632.4 MB, swap stayed at zero and macOS reported nominal thermal state at both endpoints. The slowest reply took about 7.68 ms per verification block. At the same acceptance rate, 300 tokens/s would require 6.76 ms. These results do not establish a hardware ceiling.

The 0.8B two-draft path saves one complete recurrent state and replays only accepted updates from the remaining positions. This avoids writing two full state copies across 18 layers, or 36 MiB per three-token block before counting the smaller updates. A second kernel combines history assembly, depthwise convolution and SiLU. Local checks compare the optimized operations with the original operations before use. The worker falls back on a mismatch and retains its per-device dispatch calibration.

Use the sustained benchmark command below to run the current implementation. To check rollback and convolution independently, run `.mlx-env/bin/python -m unittest discover -s tests -p 'test_tiny_metal.py'`.

## Earlier 0.8B mixed-precision prediction head

The [consecutive benchmark](qwen35-0.8b-mixed.json) measured **267.97 tokens/s** across four 512-token replies. Stock MLX reached 176.36 tokens/s in the same session. All 2,048 greedy tokens matched. The individual rates were 266.11, 292.93, 249.94 and 266.33 tokens/s. No reply reached 300. Prompt-inclusive throughput was 263.68 tokens/s. Thermal state went from nominal to fair over the full session including the stock checks, with normal memory pressure and zero swap.

The 0.8B draft now uses 8-bit fusion and attention with a 4-bit MLP. Metal working-set headroom must cover the size of the source head or Larpy retains the compact 4-bit draft. The target stays at 4 bits and scores the full vocabulary. The mixed head required 943 verification blocks, down from 999 with the earlier compact head. Peak MLX allocation rose by 4.5 MiB to 632.4 MB. The 3.6% increase over the earlier 258.70 tokens/s comes from separate sessions on one Mac.

[Recorded draft replay](qwen35-0.8b-replay.json) removed the proposal pass during timed decoding. The remaining verification loop exceeded its time budget on three prompts. The last replay was slower than live decoding in the separate benchmark, so these measurements cannot establish a hardware ceiling or isolate an exact draft cost. Replay is a diagnostic only.

To reproduce after [setup](../../ADVANCED.md#experimental-qwen35-metal-decoder), run each command separately from a nominal thermal state. Append `--compact-head` and use a fresh output path for the older draft.

```sh
head="$HOME/Library/Application Support/Larpy/mtp-0.8B.safetensors"
.mlx-env/bin/python benchmarks/experimental/small_mtp.py 0.8B --head "$head" --sustained --output mixed.json
.mlx-env/bin/python benchmarks/experimental/replay_tiny.py --head "$head" --output replay.json
```

## Earlier consecutive runs with the smaller draft vocabulary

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
