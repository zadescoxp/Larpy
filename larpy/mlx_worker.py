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
    settle = 1

    def __init__(self, info):
        self.device = info.get("device_name", "Metal")
        # Limit retained idle allocations, not live weights or the KV cache.
        mib = 1024**2
        ram = info.get("memory_size") or 16 * 1024 * mib
        working = info.get("max_recommended_working_set_size") or ram
        self.cache_mib = max(16, min(256, ram // (256*mib), working // (128*mib)))
        self.stride = self.order[0]
        self.samples = {k: [] for k in self.order}
        self.count = 0
        self.ready = False

    def observe(self, seconds):
        if self.ready:
            return
        if self.count % self.window >= self.settle:
            self.samples[self.stride].append(seconds)
        self.count += 1
        index = self.count // self.window
        if index < len(self.order):
            self.stride = self.order[index]
            return
        times = {k: statistics.median(v) for k, v in self.samples.items()}
        fastest = min(times, key=times.get)
        base = self.order[0]
        self.stride = fastest if times[fastest] < .97 * times[base] else base
        self.ready = True

    def stats(self):
        return dict(device=self.device, cache_mib=self.cache_mib,
                    stride=self.stride, calibrated=self.ready,
                    median_ms={str(k): round(1000 * statistics.median(v), 3)
                               for k, v in self.samples.items() if v})


class Qwen8Schedule(MetalSchedule):
    """Compare stock MLX submission with intermediate dispatches on decode only."""

    order = (0, 6, 12, 12, 6, 0, 6, 0, 12, 12, 0, 6)
    # MLX-LM submits one token ahead. Skip pipeline transitions on each switch.
    window = 8
    settle = 2

    def dispatch(self, layer, length):
        return length == 1 and self.stride and layer % self.stride == 0 and layer < 36

    def stream(self, parts):
        previous = None
        for part in parts:
            if not self.ready:
                now = time.perf_counter()
                if previous is not None and part.finish_reason is None:
                    self.observe(now - previous)
                previous = now
            yield part


def install_qwen8(model, schedule, mx):
    """Wrap only possible submission boundaries. Leave the original layers intact."""
    import mlx.nn as nn

    class Dispatch(nn.Module):
        def __init__(self, block, index):
            super().__init__()
            self.block = block
            self.index = index

        @property
        def self_attn(self):
            return self.block.self_attn

        @property
        def mlp(self):
            return self.block.mlp

        def __call__(self, x, *args, **kwargs):
            result = self.block(x, *args, **kwargs)
            if schedule.dispatch(self.index, result.shape[1]):
                mx.async_eval(result)
            return result

    layers = model.model.layers
    for index in range(6, len(layers), 6):
        layers[index-1] = Dispatch(layers[index-1], index)


def configure_metal(mx, policy=MetalSchedule):
    schedule = policy(mx.device_info())
    mx.set_cache_limit(schedule.cache_mib * 1024**2)
    return schedule


def output(**fields):
    print(json.dumps(fields), file=sys.__stdout__, flush=True)


def worker_module(name):
    # The worker runs with -I. Import only our sibling file, never model code.
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_speculator(model, path):
    module = worker_module("qwen35")
    if model.language_model.args.hidden_size != 2560:
        module.small_project = worker_module("qwen8").project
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


class DraftSession:
    """Use only a verified calibration for the current Mac and local snapshots."""

    def __init__(self, path, model, load):
        self.path, self.model, self.load = path, model, load
        self.draft = None
        self.depth = 0
        self.module = None
        if (Path.home() / "Library/Application Support/Larpy/qwen8-draft.json").is_file():
            try:
                self.module = worker_module("qwen8")
                self.depth = self.module.calibrated_depth(path)
            except (ImportError, OSError, RuntimeError, ValueError):
                self.depth = 0

    def select(self, options):
        if not self.depth or options["num_batch"] <= 128:
            self.draft = None
            return None
        if self.draft is None:
            check_pressure()
            try:
                self.draft = self.module.load_draft(self.model, self.path, self.load)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError):
                self.depth = 0
                return None
            check_pressure()
        return self.draft


def retain_history(previous, history, cache):
    """Qwen3 has only trimmable KV layers. Drop decode offsets after streaming."""
    if not cache or not all(c.is_trimmable() and c.offset >= len(history) for c in cache):
        return
    for layer in cache:
        layer.trim(layer.offset - len(history))
    previous.update(tokens=history, cache=cache)


def generate(request, model, tokenizer, mx, stream_generate, load, previous, speculator=None, schedule=None, session=None):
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
    draft = session.select(options) if session else None
    if previous.get("speculative", False) != (draft is not None):
        previous.clear()
    prefix = previous.get("tokens", [])
    cache = previous.get("cache")
    previous.clear()
    if not request["reuse"] or not prefix or prompt[:len(prefix)] != prefix:
        cache = make_prompt_cache(model)
        if draft is not None:
            cache.extend(make_prompt_cache(draft))
        prefix = []
    cached = position = len(prefix)
    start = time.monotonic()
    mx.reset_peak_memory()
    retained = None
    if request["reuse"] and len(prompt) >= 96:
        history = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
        )
        if position < len(history) < len(prompt) and prompt[:len(history)] == history:
            if isinstance(schedule, Qwen8Schedule):
                # Let stock MLX prefill normally, preserving its chunk boundaries.
                retained = history
            else:
                while position < len(history):
                    end = min(position + options["num_batch"], len(history))
                    model(mx.array([prompt[position:end]]), cache=cache)
                    mx.eval([layer.state for layer in cache])
                    position = end
                # Recurrent state cannot be restored by trimming attention offsets.
                previous.update(tokens=history, cache=copy.deepcopy(cache))
    prefill_time = time.monotonic() - start
    accepted = 0
    target, extra = model, {}
    if draft is not None:
        target = session.module.Verifier(model, len(prompt)-1)
        extra = dict(draft_model=draft, num_draft_tokens=session.depth)
    parts = stream_generate(target, tokenizer, prompt=prompt[position:],
                            prompt_cache=cache, prefill_step_size=options["num_batch"],
                            max_tokens=min(request["limit"], available), **extra)
    if schedule and draft is None:
        parts = schedule.stream(parts)
    for part in parts:
        if draft is not None:
            accepted += part.from_draft
        if schedule and part.generation_tokens % 8 == 1:
            check_pressure()
        if part.text:
            output(text=part.text)
    if retained is not None:
        retain_history(previous, retained, cache)
        previous["speculative"] = draft is not None
    processed = len(prompt) - cached
    prefill = processed / (prefill_time + part.prompt_tokens / part.prompt_tps)
    metal = schedule.stats() if schedule else None
    if draft is not None:
        metal = dict(device=schedule.device, cache_mib=schedule.cache_mib,
                     draft_depth=session.depth, draft_accepted=accepted, calibrated=True)
    output(stats=dict(tps=round(part.generation_tps, 2), tokens=part.generation_tokens,
                      prefill=round(prefill, 2), load=round(load, 3),
                      peak=mx.get_peak_memory(), truncated=part.finish_reason=="length",
                      cached=cached, prompt_tokens=processed, backend="MLX",
                      metal=metal))


def check_pressure():
    """Release this isolated worker if macOS signals a memory warning."""
    import ctypes

    level = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(level))
    status = ctypes.CDLL(None).sysctlbyname(
        b"kern.memorystatus_vm_pressure_level", ctypes.byref(level), ctypes.byref(size), None, 0)
    if status == 0 and level.value > 1:
        output(error="Memory pressure rose. Unloaded Qwen3 8B. Close other apps or try a smaller model.")
        raise SystemExit(1)


def main():
    path = Path(sys.argv[1])
    if not path.is_dir():
        raise ValueError("The snapshot is no longer cached.")
    started = time.monotonic()
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    qwen8 = path.parent.parent.name == "models--mlx-community--Qwen3-8B-4bit"
    schedule = None
    if qwen8:
        check_pressure()
        schedule = configure_metal(mx, Qwen8Schedule)
    elif len(sys.argv) > 2:
        schedule = configure_metal(mx)
    model, tokenizer = load(path, tokenizer_config={"trust_remote_code": False,
                                                    "local_files_only": True},
                            trust_remote_code=False)
    speculator = load_speculator(model, sys.argv[2]) if len(sys.argv) > 2 else None
    if speculator is not None:
        speculator.schedule = schedule
    elif qwen8:
        check_pressure()
        install_qwen8(model, schedule, mx)
    session = DraftSession(path, model, load) if qwen8 else None
    delay = time.monotonic() - started
    previous = {}
    for line in sys.stdin:
        try:
            if qwen8:
                check_pressure()
            generate(json.loads(line), model, tokenizer, mx, stream_generate, delay, previous, speculator, schedule, session)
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
