"""Measure an uninterrupted session and replay each token with stock single-token MLX."""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp", type=Path, default=ROOT / "build/q35/mtp.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new file for the results")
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
        import mlx.core as mx
        from mlx_lm import load
        from larpy.inventory import scan
        from larpy.qwen35 import PredictionHead, Speculator, load_basis
        from scripts.test_qwen35 import NAME, reference

        mx.set_cache_limit(64 * 1024**2)
        path = next(m.path for m in scan() if m.name == NAME and m.chat)
        model, tokenizer = load(Path(path))
        decoder = Speculator(model, PredictionHead(model, args.mtp), basis=load_basis(args.mtp))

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
            choices = reference(model, row.pop("ids"), tokens)
            verify_tokens(tokens, choices)
            row["sha256"] = hashlib.sha256(tokenizer.decode(tokens).encode()).hexdigest()
        result = dict(model=NAME, runs=rows, verified=rates(rows), budget=block_budget(rows),
                      initial_swap_MiB=initial["swap_MiB"],
                      peak_swap_MiB=max(s["swap_MiB"] for s in samples),
                      peak_pressure=max(s["pressure"] for s in samples),
                      peak_mlx_bytes=mx.get_peak_memory())
        with args.output.open("x") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
        print(result["verified"])
    finally:
        done.set()
        thread.join()


if __name__ == "__main__":
    main()
