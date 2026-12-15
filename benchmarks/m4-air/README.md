# Larpy on a 16 GiB M4 MacBook Air

**Use Qwen2.5 Coder 7B for interactive chat.** It reached about 21 tokens/s in the existing app runtime. Both larger models are installed. Their Ollama warm-ups hit memory pressure, and only experimental loaders completed the timing tests.

## Generation speed

Each row reports medians for three prompts after a separate warm-up. The prompts covered CPU caching, Python sorting and a 16-line workload log. The second column gives the generation cap per prompt. First text includes prompt processing and excludes the initial model load.

| Model and path | Output cap | Tokens/s | First text | Allocation |
| --- | ---: | ---: | ---: | ---: |
| 7B · Ollama defaults | 64 | 20.93 | 0.180 s | 4.76 GB |
| 7B · Balanced | 64 | 20.92 | 0.187 s | 4.76 GB |
| 7B · Low memory | 64 | 21.04 | 0.175 s | 4.52 GB |
| 12B · experimental MLX | 64 | 2.96 | 1.242 s | 4.43 GB |
| 14B · experimental Metal | 12 | 0.52 | 13.514 s | 4.10 GB |

Ollama reports a loaded model allocation for 7B. MLX reports peak allocator usage for 12B and 14B. Neither captures total system memory. The engines, prompt templates and output caps differ. This is a practical test on one Mac under its existing workload. The numbers cannot establish a kernel speedup or rank the models on other hardware.

Balanced uses 4,096 context tokens and a 512-token prompt batch. Low memory uses 2,048 and 128. Ollama chose 4,096 for the 7B baseline. The two larger models used Low memory settings through Larpy’s generation code with experimental loaders. These loaders are outside the desktop and CLI releases. No app preferences were changed.

## What happened under memory pressure

- **Gemma 4 12B** downloaded 7.71 GB. The Ollama MLX warm-up hit critical pressure and the guard stopped it. System swap rose from 903 MiB to 2,650 MiB. Loading all the text weights separately also hit a warning. The successful run kept 28 transformer layers in memory and read the other 20 on demand. It skipped the draft model, audio and vision weights.
- **Qwen2.5 Coder 14B** downloaded 8.99 GB in Q4_K_M. Ollama warm-ups requesting 16 and zero GPU layers each hit a warning. A separate CPU run with Ollama's bundled llama.cpp used memory mapping with weight repacking disabled and took 67.34 seconds for four tokens including prompt processing. I stopped the longer run. The successful experiment kept 20 transformer layers in memory and streamed the other 28. Custom Q4_K and Q6_K Metal products matched the GGUF reference on four matrix samples within 0.0001 absolute tolerance.
- The completed runs had normal pressure and no measured swap growth. Reading weights on demand can cause heavy disk activity and long delays. The benchmark guard was specific to these tests. It does not protect future app sessions.

## Answer checks

| Model | Python result, expected 38 | Rate, expected 12 | Linked list |
| --- | ---: | ---: | ---: |
| 7B | 14 | 12 with explanation | 5/5 |
| 12B | 15 | 100 | 5/5 |
| 14B | 25 | 10 | 5/5 |

The Python sum is 1 × 5 + 3 × 7 + 4 × 3. The rate is 1,080 tokens in 90 seconds. The 7B rate answer included extra prose despite the integer-only instruction. The linked-list check verified the original nodes in reverse order and a null tail at lengths 0, 1, 2, 5 and 1,000. These are small spot checks. Template handling, generation limits and the experimental implementations may influence the answers.

[Inspect prompts, replies, per-run timings, model IDs and pressure readings](measurements.json)
