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
