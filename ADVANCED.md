# Larpy

Chat with local Ollama and MLX models, inspect model downloads, and compare inference settings on your computer.

## First run

Open `dist/Larpy.app` on the Mac where you built it. The app uses the system webview. Use Ollama with an installed text model or an eligible Hugging Face snapshot with MLX. This local Mac build uses the optional Python environment at its original project path in `.mlx-env`. Keep the project there or rebuild after moving it. The model inventory works without a running server.

- Choose a model in the top left of the chat. Click the cat to make her jump.
- Press Enter to send or Shift+Enter for a new line. The plus button attaches UTF-8 text. Attachments count toward context.
- Open **Models** to rescan Ollama and Hugging Face. On Apple Silicon, complete MLX Community Qwen3.5, Qwen3-8B-4bit and Gemma 4 snapshots with supported tokenizers can run directly. Other Hugging Face weights and speech models are inventory only. A present file is not a guarantee that a runtime can load it.
- Hover over a recent chat and use the pencil to rename it. Search includes custom titles. **Use automatic title** returns to a short title based on the first substantive prompt, skipping common greetings. Existing automatic titles are refreshed when opened in this version.
- Fenced code blocks get a language label and a **Copy code** button. Use language labels like `python`, `js`, or `rust` for highlighting. Unknown languages fall back to plain text.
- Open **Benchmarks** to compare two profiles. **Use profile** applies the selection to future requests. The composer also offers a longer context.
- Select the metrics below a reply to see prompt throughput and model loading time.

## CLI

From the project directory with Python 3.10 or newer, run the following commands. The base CLI runs without extra packages. Direct MLX inference needs the optional MLX environment.

```sh
python3 -m larpy scan
python3 -m larpy chat llama3.2:3b "What is memory bandwidth?"
python3 -m larpy chat llama3.2:3b --profile "Low memory"
python3 -m larpy bench qwen2.5-coder:7b --json
python3 -m larpy optimize mlx-community/Qwen3.5-4B-MLX-4bit
python3 -m larpy chat mlx-community/Qwen3.5-4B-MLX-4bit --profile Auto
```

Use your installed model tags. Enter `/quit` to exit interactive chat. To install the CLI in an active virtual environment, run `python -m pip install .`. The `larpy` command replaces `python3 -m larpy` after installation. The local wheel in `dist/` is another install option.

## Automatic settings and cache reuse

`larpy optimize MODEL` and the desktop benchmark save settings for that model on this machine. `larpy bench` only reports results. Auto uses Balanced before calibration. It selects Low memory for short chats when first-text latency stays within 10% of Balanced and either generation improves by at least 5% or memory drops by at least 5% with at most a 3% throughput loss. For larger requests (over 900 UTF-8 bytes including a 32-byte allowance per message), Auto uses Balanced. Re-run after replacing weights or changing hardware. Choose Long context manually when needed.

MLX keeps one model warm for up to two minutes after use. When a conversation has at least 96 tokens, Larpy can save a snapshot of the stable prefix before the assistant generation marker. Only exact token-prefix matches reuse it. Changing models or stopping a run releases the worker. Expand a reply's metrics to see reused tokens and peak MLX allocator memory. This can reduce first-text latency while leaving generation speed largely unchanged.

## Measurement

| Profile | Requested context | Prompt batch |
| --- | ---: | ---: |
| Balanced | 4,096 | 512 |
| Low memory | 2,048 | 128 |
| Long context | 8,192 | 512 |

The benchmark runs Balanced first, then Low memory. Each profile gets a warm-up and the same three prompts (including a longer workload log) with greedy sampling and a 64-token output limit. The desktop displays median generation speed, median time to first text, and the peak MLX allocator count or Ollama's reported model allocation. These memory metrics measure different things. The CLI JSON includes individual measurements.

Throughput uses MLX-LM's reported generation speed or Ollama's generated token count divided by generation time. First-text timing begins at the MLX worker request or Ollama HTTP request and includes model loading. It excludes server startup and model discovery. Reported allocation is not peak system memory. The runtime may reuse allocations or ignore some settings. Heat, prompt caching and background work can affect results. Shorter context can drop earlier messages. This comparison does not measure answer quality or establish a speedup against default Ollama.

## Storage and privacy

Larpy reads the default Ollama and Hugging Face caches, honoring `OLLAMA_MODELS`, `HF_HUB_CACHE` and `HF_HOME`. It does not download models. For MLX, it runs a separate local worker with the Hub offline and remote code disabled. For Ollama, it checks loopback port 11434 or `LARPY_PORT`. If unavailable, it starts a private loopback instance with cloud disabled and shuts that instance down on exit. Existing servers keep their own configuration.

Desktop history, including attached text, is stored as plain JSON in the current user's Larpy state directory. On macOS this is `~/Library/Application Support/Larpy/state.json`. CLI conversations are held in memory. Avoid attaching secrets.

## Development

Build the interface with Node.js 22 and npm. The following commands reproduce the tested Apple Silicon setup with Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[desktop]' pyinstaller==6.22.3
# Optional Apple Silicon backend for this checkout and the local Mac build
python3.12 -m venv .mlx-env
.mlx-env/bin/python -m pip install mlx-lm==0.32.2
npm ci
npm run build
.venv/bin/larpy desktop
```

For a wheel installation, install the `mlx` extra on Apple Silicon to run MLX directly.

Run `node --test tests/titles.test.mjs` and `.venv/bin/python -m unittest discover -s tests -v` for the backend tests and `node scripts/test-ui.mjs` for the interface smoke test with Chrome and a simulated bridge. The optional `.venv/bin/python scripts/test-native.py` test needs a local Ollama text model. It sends a short sample prompt and uses a temporary chat history. Use `LARPY_TEST_MLX=1 .venv/bin/python scripts/test-native.py` to verify a highlighted MLX response with cached Qwen3.5 4B. Run `.venv/bin/python scripts/test-mlx.py` to compare three follow-ups with and without cache reuse on that model.

Run `scripts/build-mac.sh` to build the local app. The ad hoc signature is for local use. This build has not been notarized or tested on Windows or Linux.

## Experimental Qwen3.5 Metal decoder

[M4 Air results and reproduction instructions for all three sizes](benchmarks/m4-air/small.md)

### 0.8B and 2B

With the MLX extra installed, run these commands from the checkout. Set `size=2B` for the larger checkpoint. Skip the first Python command if the model is cached.

```sh
size=0.8B
model="mlx-community/Qwen3.5-${size}-MLX-4bit"
.mlx-env/bin/python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1], allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])' "$model"
python3 scripts/fetch_small_mtp.py "$size"
head="$HOME/Library/Application Support/Larpy/mtp-${size}.safetensors"
python3 -m larpy chat "$model" --mtp "$head"
```

The installer verifies the SHA-256 of the prediction head before saving it. In the desktop app, rescan **Models**, select the matching MLX model and turn on **Metal MTP**. Each model keeps its own setting. Both smaller models use single-token projections during verification to reduce rounding differences.

### 4B

On Apple Silicon, install the MLX extra and cache the exact `mlx-community/Qwen3.5-4B-MLX-4bit` model. From this checkout, download the prediction head once (about 241 MB from the official Qwen3.5-4B checkpoint), then start a chat.

```sh
python3 scripts/fetch_qwen_mtp.py
python3 -m larpy chat mlx-community/Qwen3.5-4B-MLX-4bit --mtp build/q35/mtp.safetensors
```

In the desktop app, select **Qwen 3.5 4B** from MLX, then click **Metal MTP** beside the profile selector. The blue button indicates that it is on. Larpy remembers the setting only for this model. Expand a reply’s metrics for peak MLX allocation and accepted draft tokens. Turn Metal MTP off to use the standard conversation cache.

### How it works

With Metal MTP enabled, both CLI and desktop automatically time dispatch intervals of 4, 8 and 16 layers over the first 72 full verification blocks across replies. The worker keeps 8 unless another interval reduces median time by more than 3%. It recalibrates when the worker restarts, including after two idle minutes. Expand reply metrics to see the device, calibration status and idle cache limit. This runs independently of the chat context profile.

The idle MLX allocator cache uses the smaller of 1/256 of unified RAM and 1/128 of Metal’s recommended working set, bounded to 16–256 MiB. Typical 16, 24 and 32 GiB configurations allow 64, 96 and 128 MiB respectively. These are conservative defaults for reusable allocations. Live weights, recurrent state and context require additional memory. More RAM alone does not predict decoding speed.

For 4B the desktop app looks for `mtp.safetensors` in its local data folder (`~/Library/Application Support/Larpy` on macOS), then in the checkout’s `build/q35` directory. After fetching the head, rescan Models. For the bundled app, keep the original checkout and its MLX environment in place.

In **Benchmarks → MLX vs Metal MTP**, Larpy runs the decoders one at a time using Balanced. It discards a warm-up and reports median request throughput including prompt processing for three prompts. The **Use decoder** button changes chat mode without modifying the profile or Auto calibration. The separate Profiles tab still benchmarks standard MLX.

Run `LARPY_TEST_MTP=1 LARPY_TEST_COMPARE=1 .venv/bin/python scripts/test-native.py` to smoke-test chat and comparison in a hidden webview with temporary history.

Larpy loads the local prediction head and drafts two tokens at a time. Only the draft uses a shortened vocabulary. The main model scores the whole vocabulary for each position. Larpy commits the matching prefix and the main model's next token, using Metal checkpoints to restore the recurrent state. MLX and MLX-LM supply the runtime, tokenizer, base model, and several layer operations. The experimental decoder recomputes the prompt each turn and uses greedy decoding. Batched arithmetic can change close token choices compared with normal MLX. Omit `--mtp` for the default model path and conversation cache.

Run `python3 scripts/test_qwen35.py --mtp build/q35/mtp.safetensors` with the MLX interpreter to check state rollback and generation. The setup script needs curl and verifies both byte ranges. Model weights stay local and are subject to the [original checkpoint license](https://huggingface.co/Qwen/Qwen3.5-4B).

[Qwen3.5 4B paired benchmark and output checks](benchmarks/m4-air/mtp.md)

## Qwen3 8B on Apple silicon

Use the [4-bit MLX checkpoint](https://huggingface.co/mlx-community/Qwen3-8B-4bit/tree/545dc4251c05440727734bcd94334791f6ab0192). The weights take about 4.61 GB on disk. Skip the first command if you already have this snapshot.

```sh
.mlx-env/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Qwen3-8B-4bit", revision="545dc4251c05440727734bcd94334791f6ab0192", allow_patterns=["*.json", "merges.txt", "model.safetensors"])'
.venv/bin/python -m larpy chat mlx-community/Qwen3-8B-4bit
```

In desktop, rescan Models and select **Qwen 3 8B**. Calibration starts automatically in both interfaces. Expand reply metrics for the selected dispatch schedule and idle cache limit. The 4B MTP toggle applies only to Qwen3.5.

The 8B worker times standard MLX dispatch and intermediate submissions every 6 or 12 layers during the first 96 eligible decode intervals. It keeps standard dispatch unless another schedule reduces median latency by more than 3%. Calibration resets when the worker exits. The model uses the same full-vocabulary greedy decoder during tuning and chat. The worker checks macOS memory pressure before and after loading and during generation. A warning ends the worker and releases the model.

For prompts of at least 96 tokens, the worker retains matching history by trimming attention cache offsets after generation. Editing the prefix invalidates reuse. The separate context profiles still control maximum sequence length and prefill batch size.

[Read the M4 Air comparison and reproduce the token checks](benchmarks/m4-air/qwen8.md).

### Optional speculative decoding for Qwen3 8B

A local [Qwen3 0.6B draft](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) proposes tokens. The 8B target checks every proposal using a Metal kernel that shares quantized weights across positions and preserves the single-vector reduction order. MLX-LM handles greedy acceptance and cache rollback. The draft needs approximately 335 MB of weights plus its own attention cache.

Install both pinned snapshots in the same Hugging Face cache. Close any active model sessions before calibrating. Run these commands from the checkout on Apple silicon. Choose a new report path each time.

```sh
.mlx-env/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Qwen3-0.6B-4bit", revision="73e3e38d981303bc594367cd910ea6eb48349da8", allow_patterns=["*.json", "merges.txt", "model.safetensors"])'
.mlx-env/bin/python benchmarks/experimental/speculate8.py --output qwen8-local.json --apply
.venv/bin/python scripts/test_qwen8.py --speculative
```

Calibration rotates stock MLX and draft depths 2 and 3 over four 256-token prompts. Any token mismatch aborts the comparison. Only a gain above 5% including prompt time qualifies for activation. Omit `--apply` to measure without updating settings. Run the last command only when a draft depth wins.

Restart the worker or reopen Larpy after calibration. Balanced and Long context can use the selected draft. Auto follows its chosen profile. Select Low memory for target-only generation. Expand desktop reply metrics or check CLI output for depth and accepted token counts. Removing `~/Library/Application Support/Larpy/qwen8-draft.json` disables speculation on the next worker start.

Calibration is specific to the GPU, RAM, OS release, MLX versions, model revisions and verifier source. The worker falls back to regular MLX without a matching profile or draft. Conservative eligibility checks require at least 12 GiB of RAM and a 7 GiB recommended Metal working set. The memory pressure guard can still stop generation. Recheck performance after changing hardware or software.
