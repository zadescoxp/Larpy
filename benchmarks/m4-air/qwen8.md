# Qwen3 8B on the 16 GiB M4 Air

[Paired results and token ID hashes](qwen8.json) for the MLX Community 4-bit checkpoint, revision `545dc4251c05440727734bcd94334791f6ab0192`. The comparison uses a single warm model with the same 64 MiB idle allocation cache on both paths. It alternates the order between four prompts, generating 256 tokens per response with greedy decoding and thinking disabled.

| Path | Decode tokens/s | Including prompt | Minimum decode tokens/s |
| --- | ---: | ---: | ---: |
| Stock MLX | 21.03 | 20.44 | 20.64 |
| Adaptive MLX | 21.09 | 20.52 | 20.92 |

All 1,024 adaptive token IDs matched the stock outputs. This measures parity with this specific quantized checkpoint. It does not establish equivalence to higher precision weights. Peak MLX allocation was 4.51 GiB. Memory pressure stayed normal and sampled swap remained zero.

Median token intervals were 46.98 ms with standard dispatch, 46.86 ms at six layers and 48.65 ms at twelve. The worker retained standard dispatch. There was no clear decode speedup. The eight alternating responses include about 97 seconds of decoding in total.

A rough weight traffic estimate counts one pass over 4.26 GB per token, excluding the input embedding table. At 21.09 tokens/s that implies about 89.8 GB/s. The separate GPU reduction measured 82.32 GB/s. These are different workloads and the estimate exceeds the synthetic result. Neither measures physical DRAM traffic during inference. The small response to scheduling changes and large weight traffic suggest limited room for dispatch tuning on this Mac. No absolute hardware ceiling was established.

## Follow-up latency

In a separate worker test, a 738-token follow-up reused 645 tokens. First text arrived after 0.598 s with reuse and 4.115 s with full prefill. Both returned the same 64-token text. This is a single warm comparison against disabled reuse. It does not isolate the effect of trimming versus copying. Different prefill boundaries can affect floating-point rounding on other prompts.

## Reproduce

With the snapshot installed, choose a new output path. The paired test stops on macOS memory warnings or a sampled swap increase above 128 MiB.

```sh
.mlx-env/bin/python benchmarks/experimental/qwen8.py --output build/qwen8-paired.json
.venv/bin/python scripts/test_qwen8.py
LARPY_TEST_QWEN8=1 .venv/bin/python scripts/test-native.py
```

## Speculative decoding with Qwen3 0.6B

The [paired speculative run](qwen8-speculative.json) rotates stock, two-draft and three-draft generation on the same warm 8B target. The draft stays resident throughout the comparison. Each mode generates four 256-token answers with thinking disabled. Decode time starts after the first token and includes subsequent stalls. The last column counts generated tokens proposed by the draft and accepted by the target, out of 1,024 output tokens.

| Mode | Decode tokens/s | Including prefill | Slowest prompt | Accepted |
| --- | ---: | ---: | ---: | ---: |
| Stock | 20.86 | 20.19 | 20.61 | 0 |
| Two drafts | 29.31 | 27.77 | 26.07 | 528 |
| Three drafts | 24.57 | 23.46 | 21.66 | 588 |

**Two drafts won** by 40.5% in decode throughput and 37.5% including prefill. Three drafts accepted more tokens but cost more time per block. Peak MLX allocation was 4.86 GiB and sampled swap stayed at zero. The selected mode ranged from 26.07 to 34.37 tokens/s. These are alternating warm trials on a single fanless Mac. They do not establish long-session thermal performance.

Initial experiments with ordinary batched verification changed token choices, including a divergence at token 109 on the weather prompt. The shipped verifier adapts the projection kernel from Larpy commit `cd8df4f` to Qwen3 and computes each attention query over its own prefix. Both tested depths matched all 1,024 fresh stock token IDs and all four archived stock hashes. That evidence is limited to the measured prompts, software and hardware. The 8B checkpoint remains 4-bit.

The live worker reused 645 prompt tokens. The cached and fresh follow-up had identical text, with first text at 0.965 and 5.614 seconds respectively. The draft adds prefill and loading work, which can outweigh faster decoding for short answers. The first native desktop smoke test stopped on a macOS memory warning. A retry after recovery passed with the guard active. Choose Low memory to release the draft and use only the target.

See the [local calibration instructions](../../ADVANCED.md#optional-speculative-decoding-for-qwen3-8b). The profile is tied to the local environment and is excluded from the repository.

## Checking a sustained 40 tokens/s

The new gate requires **each of four consecutive 512-token replies** to generate at least 40 tokens/s after its first token. It counts stalls and uses unrounded times. The test replays the entire workload with stock MLX after timing. A token mismatch or early stop prevents a verified report. A successful run covers this workload, without establishing long-term thermal stability.

The initial attempts stopped on memory pressure while loading. Once more memory became available, the [calibrated two-draft decoder](qwen8-sustained.json) completed four consecutive 512-token responses in about 60 seconds, including prefill. It generated **35.12 tokens/s** across 2,044 post-first tokens and **34.28 tokens/s** including prompt time. All 2,048 generated tokens matched a fresh stock MLX replay. The four decode rates were 34.49, 37.77, 33.68 and 34.80 tokens/s. Peak MLX allocation was 4.86 GiB and sampled swap stayed at zero.

The run required 975 verification blocks. At the same acceptance rate, averaging 40 tokens/s would require reducing mean time per block from 59.69 to 52.41 ms, roughly 12.2%. The slowest prompt would need a larger reduction to clear the per-response threshold. This session used the existing calibration. Differences from the previous 256-token trials cannot be attributed to a code change.

### Projection experiments

The [layer measurements](qwen8-rows.json) compare the existing two-output-row Metal kernel against a variant that loads four rows of packed weights and streams four input values at a time. Each timing is the median of 20 alternating samples, each averaged over layers 0, 17 and 35. The inputs are synthetic BF16 activations with real checkpoint weights. Every sampled result matched the single-token projection.

At width four (three drafts), gate and down projections took about 9.7% less time, while key projection took 40.4% longer. At width three (two drafts), the changes ranged from 1.3% faster to 4.3% slower. These are isolated projection timings. The experimental hybrid keeps the original kernel for narrow output matrices. It matched all output elements of nine isolated transformer block comparisons across the same three layers and prefix lengths 255, 512 and 1,024.

Run these checks from the checkout on a Mac with the pinned checkpoints. The first two commands load only selected weights. The last two require space for both models. Choose unused output paths.

```sh
.mlx-env/bin/python benchmarks/experimental/compare_rows.py --output build/qwen8-rows.json
.mlx-env/bin/python benchmarks/experimental/check_blocks.py
.mlx-env/bin/python benchmarks/experimental/sustain8.py --output build/qwen8-sustained.json
.mlx-env/bin/python benchmarks/experimental/sustain8.py --depth 3 --four-rows --output build/qwen8-hybrid.json
```

The default run reads the verified local draft depth. Explicit depth overrides and the hybrid apply only to this process. Add `--paged` to test mapping the target's input table from the checkpoint. This avoids a roughly 350 MB MLX allocation during the timed run but synchronizes token IDs with the CPU. Stock replay restores the normal input table after unloading the draft. The guard stops the process on elevated pressure or sampled swap growth above 128 MiB.

### Full hybrid comparison

The [three-draft hybrid](qwen8-hybrid.json) also completed four 512-token replies. Each reply matched its stock replay and the corresponding two-draft token hash. Sampled memory pressure stayed normal and swap remained zero.

| Configuration | Decode tokens/s | Including prefill | Blocks | Mean ms/block | Replies at 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibrated two drafts | 35.12 | 34.28 | 975 | 59.69 | 0/4 |
| Three drafts with four-row projections | 25.04 | 24.45 | 859 | 95.03 | 0/4 |

The hybrid saved 116 blocks, but each took longer on average. Keep the existing two-draft calibration on this Mac. The runs were sequential with the hybrid second and differed in both depth and kernel. They do not isolate the cost of either change or establish a hardware ceiling.
