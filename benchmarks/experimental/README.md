# Apple Silicon benchmark experiments

These standalone scripts record the M4 Air experiments. They require the specific local models used in the [report](../m4-air/README.md). The larger models triggered memory pressure during testing, even with monitoring. Save work before running them.

- `compare.py` compares direct MLX-LM with Larpy on Qwen3.5 2B and 4B. It writes to [the comparison file](../m4-air/qwen35-comparison.json).
- `measure.py` and `guarded.py` take an installed Ollama tag as the first argument. The latter uses a tighter stop threshold.
- `gemma.py` and `qml.py` test streaming layers from the exact Gemma 4 12B and Qwen2.5 Coder 14B Ollama formats used here. `qwen.py` tests Ollama's bundled llama.cpp server on macOS.
- `metal14.py` checks Q4_K and Q6_K products against GGUF reference samples. Run scripts from the project root with the project installed in editable mode. The MLX tests used MLX 0.32.5 and MLX-LM 0.32.2. Qwen's custom kernels also require gguf 0.19.0.

Use only trusted local checkpoints. These experiments are separate from the desktop and CLI runtime.
