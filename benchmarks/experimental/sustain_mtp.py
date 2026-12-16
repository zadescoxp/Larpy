"""Measure an uninterrupted session and replay each token with stock batched MLX."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

from tasks import snapshot
from quality_gate import rates, block_budget, verify_tokens

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"

PROMPTS = [
    "Write a 1500-word beginner's guide to reading a weather map, including worked examples.",
    "Write a complete Python implementation of an LRU cache with time-based expiry, then a comprehensive unittest suite with at least ten cases and detailed explanations.",
    "Prepare a detailed ten-day itinerary for visiting a fictional city. Give a morning, afternoon and evening plan for each day and explain all your choices.",
    "Write a Python CSV streaming parser from scratch. Include detailed comments, edge cases, tests and a walkthrough of the algorithm.",
]


def read_probe(mx):
    """Time a large contiguous GPU reduction. This is a proxy, not peak DRAM speed."""
    import statistics

    data = mx.arange(64 * 1024**2, dtype=mx.uint32)
    mx.eval(data)
    samples = []
    for i in range(13):
        start = time.perf_counter()
        mx.eval(mx.sum(data, stream=mx.gpu))
        elapsed = time.perf_counter() - start
        if i >= 3:
            samples.append(data.nbytes / elapsed / 1e9)
    return round(statistics.median(samples), 2)


def traffic(decoder, rows, read_gbps, target_tps=75):
    """Estimate one parameter pass per target block and per draft step."""
    from mlx.utils import tree_flatten

    def size(module):
        return sum(v.nbytes for _, v in tree_flatten(module.parameters()))

    target = size(decoder.model.model)
    embedding = decoder.model.model.embed_tokens
    draft = size(decoder.head) + size(embedding) * decoder.vocab // embedding.weight.shape[0]
    total = sum(target * r["blocks"] + draft * r["proposed"] for r in rows)
    seconds = sum(r["decode_s"] for r in rows)
    tokens = sum(r["tokens"] - 1 for r in rows)
    return dict(read_probe_GBs=read_gbps, target_bytes=target, draft_bytes=draft,
                estimated_GBs=round(total / seconds / 1e9, 2),
                **{f"estimated_GBs_at_{target_tps}": round(total * target_tps / tokens / 1e9, 2)})


@contextmanager
def guarded_session():
    initial = snapshot()
    if initial["pressure"] != 1:
        sys.exit("Elevated memory pressure")
    samples = [initial]
    done = threading.Event()

    def guard():
        while not done.wait(.3):
            try:
                sample = snapshot()
                samples.append(sample)
                if sample["pressure"] != 1 or sample["swap_MiB"] > initial["swap_MiB"] + 128:
                    raise RuntimeError(sample)
            except Exception as exc:
                print("Stopping benchmark:", exc, file=sys.stderr, flush=True)
                os._exit(1)  # Dedicated benchmark process, including any GPU work.

    thread = threading.Thread(target=guard, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        done.set()
        thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp", type=Path, default=ROOT / "build/q35/mtp.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new file for the results")
    with guarded_session() as samples:
        initial = samples[0]
        import mlx.core as mx
        from mlx_lm import load
        from larpy.inventory import scan
        from larpy.qwen35 import PredictionHead, Speculator
        from scripts.test_qwen35 import NAME, reference

        from larpy.mlx_worker import configure_metal

        schedule = configure_metal(mx)
        read_gbps = read_probe(mx)
        mx.clear_cache()
        path = next(m.path for m in scan() if m.name == NAME and m.chat)
        model, tokenizer = load(Path(path))
        decoder = Speculator(model, PredictionHead(model, args.mtp))

        decoder.schedule = schedule

        def encode(text):
            return tokenizer.apply_chat_template(
                [dict(role="user", content=text)], tokenize=True,
                enable_thinking=False, add_generation_prompt=True)

        list(decoder.generate(encode("Explain binary search."), 16, tokenizer.eos_token_ids))
        rows = []
        for prompt in PROMPTS:
            start = time.perf_counter()
            ids = encode(prompt)
            tokens = []
            for token in decoder.generate(ids, 512, tokenizer.eos_token_ids):
                if not tokens:
                    first = time.perf_counter()
                tokens.append(token)
            end = time.perf_counter()
            if len(tokens) != 512:
                raise RuntimeError(f"Early stop after {len(tokens)} tokens")
            rate = round(511 / (end - first), 2)
            rows.append(dict(prompt=prompt, tokens=len(tokens), stream_tps=rate,
                             decode_s=end-first, wall_s=end-start, accepted=decoder.accepted,
                             proposed=decoder.proposed, blocks=decoder.blocks, ids=ids, output=tokens))
            print(len(rows), rate, "tokens/s", flush=True)

        # Replay after the timed session to keep the four generations back-to-back.
        for row in rows:
            tokens = row.pop("output")
            choices = reference(model, row.pop("ids"), tokens, 3)
            verify_tokens(tokens, choices)
            row["sha256"] = hashlib.sha256(tokenizer.decode(tokens).encode()).hexdigest()
        result = dict(model=NAME, runs=rows, verified=rates(rows), budget=block_budget(rows),
                      metal=schedule.stats(), traffic=traffic(decoder, rows, read_gbps),
                      initial_swap_MiB=initial["swap_MiB"],
                      peak_swap_MiB=max(s["swap_MiB"] for s in samples),
                      peak_pressure=max(s["pressure"] for s in samples),
                      peak_mlx_bytes=mx.get_peak_memory())
        with args.output.open("x") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
        print(result["verified"])


if __name__ == "__main__":
    main()
