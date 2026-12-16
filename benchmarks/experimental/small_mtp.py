"""Paired greedy MLX and Metal MTP comparison for small Qwen3.5 checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from sustain_mtp import PROMPTS, guarded_session
from quality_gate import verify_tokens, rates
from larpy.inventory import scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["0.8B", "2B", "4B"])
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--depth", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--vocab", type=int, default=65536)
    args = parser.parse_args()
    if args.tokens < 16 or args.output.exists():
        parser.error("Use at least 16 tokens and a fresh output path")
    name = f"mlx-community/Qwen3.5-{args.size}-MLX-4bit"
    path = next((Path(m.path) for m in scan() if m.chat and m.name == name), None)
    if path is None:
        parser.error(f"Missing local MLX snapshot for {name}")

    with guarded_session() as samples:
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from larpy.mlx_worker import configure_metal
        from larpy.qwen35 import PredictionHead, Speculator

        schedule = configure_metal(mx)
        model, tokenizer = load(path, trust_remote_code=False, tokenizer_config={"local_files_only": True})
        spec = Speculator(model, PredictionHead(model, args.head), args.depth, args.vocab)
        spec.schedule = schedule

        def measure(prompt, mode, limit):
            ids = tokenizer.apply_chat_template([dict(role="user", content=prompt)], tokenize=True,
                                                 enable_thinking=False, add_generation_prompt=True)
            tokens = []
            start = time.perf_counter()
            if mode == "stock":
                stream = (p.token for p in stream_generate(model, tokenizer, prompt=ids,
                                                           prefill_step_size=512, max_tokens=limit))
            else:
                stream = spec.generate(ids, limit, tokenizer.eos_token_ids)
            for token in stream:
                if not tokens:
                    first = time.perf_counter()
                tokens.append(token)
            end = time.perf_counter()
            if len(tokens) != limit:
                raise RuntimeError(f"Early stop after {len(tokens)} tokens")
            row = dict(tokens=limit, decode_s=end-first, wall_s=end-start,
                       stream_tps=round((limit-1)/(end-first), 2),
                       sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())
            if mode == "mtp":
                row.update(blocks=spec.blocks, proposed=spec.proposed, accepted=spec.accepted)
            return tokens, row

        warm = "Explain binary search in detail."
        warm_tokens = measure(warm, "mtp", 32)[0]
        warm_stock = measure(warm, "stock", 32)[0]
        if args.size != "4B":
            verify_tokens(warm_tokens, warm_stock)
        checks = []
        rows = {"stock": [], "mtp": []}
        for index, text in enumerate(PROMPTS):
            outputs = {}
            for mode in list(rows)[::(-1)**index]:
                outputs[mode], row = measure(text, mode, args.tokens)
                rows[mode].append(dict(prompt=index, **row))
                print(index, mode, row["stream_tps"], flush=True)
            if args.size == "4B":
                checks.append((text, outputs["mtp"]))
            else:
                verify_tokens(outputs["mtp"], outputs["stock"])
        # The historical 4B decoder uses batched MLX arithmetic.
        if checks:
            from scripts.test_qwen35 import reference
            for text, tokens in checks:
                ids = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=True,
                                                     enable_thinking=False, add_generation_prompt=True)
                verify_tokens(tokens, reference(model, ids, tokens, args.depth+1))
        summary = {k: rates(v) for k, v in rows.items()}
        result = dict(model=name, revision=path.name, prompts=PROMPTS, depth=args.depth,
                      reference_width=args.depth + 1 if checks else 1,
                      draft_vocab=args.vocab, metal=schedule.stats(), runs=rows, verified=summary,
                      peak_mlx_bytes=mx.get_peak_memory(), initial_swap_MiB=samples[0]["swap_MiB"],
                      peak_swap_MiB=max(s["swap_MiB"] for s in samples),
                      peak_pressure=max(s["pressure"] for s in samples))
        with args.output.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(summary)


if __name__ == "__main__":
    main()
