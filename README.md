# Larpy

Run local AI models on Apple silicon Macs. Larpy discovers your Ollama and Hugging Face downloads, lets you chat with supported models, and measures speed and memory use.

[Get Larpy for Mac](https://github.com/zadescoxp/Larpy/releases/latest) · [Watch the demo](https://github.com/zadescoxp/Larpy/releases/latest/download/larpy-demo.mp4)

![Larpy desktop app demo](docs/larpy-demo.gif)

## Install the app

1. Download **Larpy-0.3.0-arm64.dmg**, open it and drag **Larpy** into **Applications**.
2. Open **Larpy**. This preview is ad hoc signed and Apple notarization is pending. If macOS blocks it, review the warning in **System Settings → Privacy & Security** and use **Open Anyway** if you trust the download.
3. Install [Ollama](https://ollama.com/download/mac) and download a model, for example `ollama pull llama3.2:3b`. In Larpy, open **Models**, rescan, and select **Chat** next to the model.

Open **Benchmarks** to compare profiles on your Mac. Expand the metrics below a reply to see generation speed and load time.

## Use the CLI

With Python 3.12, download the `larpy_cli` wheel from the release. From your Downloads folder, run:

```sh
python3.12 -m venv larpy-cli
source larpy-cli/bin/activate
python -m pip install ./larpy_cli-0.3.0-py3-none-any.whl
larpy scan
larpy chat llama3.2:3b "Explain unified memory."
larpy bench llama3.2:3b
```

Run `larpy chat MODEL` for an interactive session. Type `/quit` to exit.

## Optional MLX setup

Run this with Python 3.12 to enable MLX in the installed desktop app. For CLI-only use, you can install the wheel with the `[mlx]` extra in your CLI environment.

```sh
python3.12 -m venv "$HOME/Library/Application Support/Larpy/mlx"
"$HOME/Library/Application Support/Larpy/mlx/bin/python" -m pip install mlx-lm==0.32.2
```

Download a supported MLX snapshot into the Hugging Face cache. For example:

```sh
"$HOME/Library/Application Support/Larpy/mlx/bin/python" -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Qwen3.5-4B-MLX-4bit", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])'
```

Restart Larpy, then rescan **Models**. The installer includes the desktop app. Model weights, Ollama and the optional MLX environment are installed separately.

See [advanced setup and development](ADVANCED.md) for Qwen acceleration, benchmarks, cache locations and source builds.
