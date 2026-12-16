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

See the [local calibration instructions](../../README.md#optional-speculative-decoding-for-qwen3-8b). The profile is tied to the local environment and is excluded from the repository.
