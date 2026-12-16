"""Isolated local MLX process. Only parent-supplied cache paths reach this module."""
import contextlib
import copy
import json
from pathlib import Path
import statistics
import sys
import time


class MetalSchedule:
    """Calibrate on real full-width blocks in this worker, without extra generations."""

    # Rotate order to distribute warm-up and thermal drift across candidates.
    order = (8, 4, 16, 16, 4, 8, 4, 8, 16, 16, 8, 4)
    window = 6

    def __init__(self, info):
        self.device = info.get("device_name", "Metal")
        # Limit retained idle allocations, not live weights or the KV cache.
        mib = 1024**2
        ram = info.get("memory_size") or 16 * 1024 * mib
        working = info.get("max_recommended_working_set_size") or ram
        self.cache_mib = max(16, min(256, ram // (256*mib), working // (128*mib)))
        self.stride = 8
        self.samples = {k: [] for k in self.order}
        self.count = 0
        self.ready = False

    def observe(self, seconds):
        if self.ready:
            return
        # Discard the first block of each window to allow dispatch to settle.
        if self.count % self.window:
            self.samples[self.stride].append(seconds)
        self.count += 1
        index = self.count // self.window
        if index < len(self.order):
            self.stride = self.order[index]
            return
        times = {k: statistics.median(v) for k, v in self.samples.items()}
        fastest = min(times, key=times.get)
        self.stride = fastest if times[fastest] < .97 * times[8] else 8
        self.ready = True

    def stats(self):
        return dict(device=self.device, cache_mib=self.cache_mib,
                    stride=self.stride, calibrated=self.ready,
                    median_ms={str(k): round(1000 * statistics.median(v), 3)
                               for k, v in self.samples.items() if v})


def configure_metal(mx):
    schedule = MetalSchedule(mx.device_info())
    mx.set_cache_limit(schedule.cache_mib * 1024**2)
    return schedule


def output(**fields):
    print(json.dumps(fields), file=sys.__stdout__, flush=True)


def load_speculator(model, path):
    # The worker runs with -I. Import only our sibling file, never model code.
    import importlib.util
    spec = importlib.util.spec_from_file_location("qwen35", Path(__file__).with_name("qwen35.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.Decoder(model)  # Check the target before loading the draft layer.
    return module.Speculator(model, module.PredictionHead(model, path))


def generate_mtp(engine, prompt, limit, batch, tokenizer, mx, load):
    mx.reset_peak_memory()
    detok = tokenizer.detokenizer
    start = time.monotonic()
    first = None
    count = 0
    for token in engine.generate(prompt, limit, tokenizer.eos_token_ids, batch):
        if first is None:
            first = time.monotonic()
        count += 1
        detok.add_token(token)
        if text := detok.last_segment:
            output(text=text)
    detok.finalize()
    if text := detok.last_segment:
        output(text=text)
    end = time.monotonic()
    first = first or end
    rate = (count - 1) / (end - first) if count > 1 else 0
    metal = engine.schedule.stats() if getattr(engine, "schedule", None) else None
    output(stats=dict(metal=metal, tps=round(rate, 2), tokens=count, load=round(load, 3),
                      prefill=round(len(prompt) / (first - start), 2),
                      peak=mx.get_peak_memory(), truncated=count == limit,
                      cached=0, prompt_tokens=len(prompt), backend="Larpy Metal MTP",
                      accepted=engine.accepted, proposed=engine.proposed, blocks=engine.blocks))


def generate(request, model, tokenizer, mx, stream_generate, load, previous, speculator=None):
    from mlx_lm.models.cache import make_prompt_cache
    messages = request["messages"]
    options = request["options"]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    available = options["num_ctx"] - len(prompt)
    if available < 16:
        raise ValueError("This chat exceeds the selected context. Choose Long context or start a new chat.")
    if speculator is not None:
        return generate_mtp(speculator, prompt, min(request["limit"], available),
                            options["num_batch"], tokenizer, mx, load)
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
    schedule = configure_metal(mx) if len(sys.argv) > 2 else None
    model, tokenizer = load(path, tokenizer_config={"trust_remote_code": False,
                                                    "local_files_only": True},
                            trust_remote_code=False)
    speculator = load_speculator(model, sys.argv[2]) if len(sys.argv) > 2 else None
    if speculator is not None:
        speculator.schedule = schedule
    delay = time.monotonic() - started
    previous = {}
    for line in sys.stdin:
        try:
            generate(json.loads(line), model, tokenizer, mx, stream_generate, delay, previous, speculator)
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
