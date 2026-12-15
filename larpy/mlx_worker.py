"""Isolated local MLX process. Only parent-supplied cache paths reach this module."""
import contextlib
import copy
import json
from pathlib import Path
import sys
import time


def output(**fields):
    print(json.dumps(fields), file=sys.__stdout__, flush=True)


def generate(request, model, tokenizer, mx, stream_generate, load, previous):
    from mlx_lm.models.cache import make_prompt_cache
    messages = request["messages"]
    options = request["options"]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    available = options["num_ctx"] - len(prompt)
    if available < 16:
        raise ValueError("This chat exceeds the selected context. Choose Long context or start a new chat.")
    # The assistant generation suffix can change on the next turn (e.g. Qwen
    # drops the thinking delimiter). Save the stable history before that suffix.
    prefix = previous.get("tokens", [])
    cache = previous.get("cache")
    previous.clear()
    if not request["reuse"] or not prefix or prompt[:len(prefix)] != prefix:
        cache = make_prompt_cache(model)
        prefix = []
    cached = position = len(prefix)
    start = time.monotonic()
    mx.reset_peak_memory()
    if request["reuse"] and len(prompt) >= 96:
        history = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
        )
        if position < len(history) < len(prompt) and prompt[:len(history)] == history:
            while position < len(history):
                end = min(position + options["num_batch"], len(history))
                model(mx.array([prompt[position:end]]), cache=cache)
                mx.eval([layer.state for layer in cache])
                position = end
            # Generation mutates recurrent layers as well as attention offsets.
            previous.update(tokens=history, cache=copy.deepcopy(cache))
    prefill_time = time.monotonic() - start
    for part in stream_generate(model, tokenizer, prompt=prompt[position:],
                                prompt_cache=cache, prefill_step_size=options["num_batch"],
                                max_tokens=min(request["limit"], available)):
        if part.text:
            output(text=part.text)
    processed = len(prompt) - cached
    prefill = processed / (prefill_time + part.prompt_tokens / part.prompt_tps)
    output(stats=dict(tps=round(part.generation_tps, 2), tokens=part.generation_tokens,
                      prefill=round(prefill, 2), load=round(load, 3),
                      peak=mx.get_peak_memory(), truncated=part.finish_reason=="length",
                      cached=cached, prompt_tokens=processed, backend="MLX"))


def main():
    path = Path(sys.argv[1])
    if not path.is_dir():
        raise ValueError("The snapshot is no longer cached.")
    started = time.monotonic()
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    model, tokenizer = load(path, tokenizer_config={"trust_remote_code": False,
                                                    "local_files_only": True},
                            trust_remote_code=False)
    delay = time.monotonic() - started
    previous = {}
    for line in sys.stdin:
        try:
            generate(json.loads(line), model, tokenizer, mx, stream_generate, delay, previous)
        except Exception as error:
            previous.clear()
            output(error=str(error))
        delay = 0.0


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        try:
            main()
        except Exception as error:
            output(error=str(error))
