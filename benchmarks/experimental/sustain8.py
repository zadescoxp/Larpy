"""Check consecutive Qwen3 8B replies at the local draft depth against greedy MLX."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
import time

from qwen8 import NAME, PROMPTS, scan, guarded_session
from quality_gate import block_budget, verify_tokens, sustained_rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--depth", type=int, choices=(2, 3), help="Override local choice for this test only")
    parser.add_argument("--paged", action="store_true", help="Map the target input embedding on demand")
    parser.add_argument("--four-rows", action="store_true", help="Try four-row projections on wide blocks")
    args = parser.parse_args()
    if args.output.exists() or args.tokens < 512:
        parser.error("Choose a new result file and at least 512 tokens")
    path = next((Path(m.path) for m in scan() if m.name == NAME and m.chat), None)
    if not path:
        parser.error("Missing local Qwen3 8B MLX checkpoint")

    with guarded_session() as samples:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm import load, stream_generate
        from larpy.mlx_worker import configure_metal, Qwen8Schedule
        from larpy import qwen8

        schedule = configure_metal(mx, Qwen8Schedule)
        depth = args.depth or qwen8.calibrated_depth(path)
        if not depth or path.name != qwen8.TARGET:
            parser.error("Use a calibrated snapshot or explicitly select --depth on the pinned revision")
        if args.four_rows and depth != 3:
            parser.error("Four-row test requires --depth 3")
        model, tokenizer = load(path, lazy=True, trust_remote_code=False,
                                tokenizer_config={"local_files_only": True, "trust_remote_code": False})
        if args.paged:
            from paged_embedding import PagedEmbedding
            original_embedding = model.model.embed_tokens
            model.model.embed_tokens = PagedEmbedding(path)
        for _, tensor in tree_flatten(model.parameters()):
            mx.eval(tensor)
        mx.clear_cache()
        draft = qwen8.load_draft(model, path, load)
        kernel = nullcontext()
        if args.four_rows:
            from four_rows import project
            original = qwen8.project

            def hybrid(layer, x):
                if x.shape[1] == 4 and layer.weight.shape[0] >= 4096:
                    return project(layer, x)
                return original(layer, x)

            kernel = patch.object(qwen8, "project", hybrid)

        class Meter(qwen8.Verifier):
            blocks = 0

            def __call__(self, ids, cache):
                if cache[0].offset >= self.prefix:
                    self.blocks += 1
                return super().__call__(ids, cache)

        def run(prompt, limit, speculate):
            ids = tokenizer.apply_chat_template([dict(role="user", content=prompt)],
                                                 tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False)
            target = Meter(model, len(ids)-1) if speculate else model
            tokens = []
            accepted = 0
            start = time.perf_counter()
            for part in stream_generate(target, tokenizer, prompt=ids, max_tokens=limit,
                                        draft_model=draft if speculate else None,
                                        num_draft_tokens=depth, prefill_step_size=512):
                if not tokens:
                    first = time.perf_counter()
                tokens.append(part.token)
                accepted += part.from_draft
            end = time.perf_counter()
            if len(tokens) != limit:
                raise RuntimeError(f"Early stop at {len(tokens)} tokens")
            return tokens, dict(tokens=limit, accepted=accepted, blocks=target.blocks if speculate else 0,
                                wall_s=end-start, decode_s=end-first,
                                stream_tps=round((limit-1)/(end-first), 2),
                                sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())

        with kernel:
            run("Explain why the sky is blue.", 16, True)
            rows, saved = [], []
            for i, prompt in enumerate(PROMPTS):
                tokens, row = run(prompt, args.tokens, True)
                rows.append(dict(prompt=i, **row))
                saved.append(tokens)
                print(i, row["stream_tps"], row["blocks"], flush=True)

        # Release the draft before returning to stock input lookup for replay.
        del draft
        mx.clear_cache()
        if args.paged:
            model.model.embed_tokens = original_embedding
        # No stock generations interspersed with the measured session.
        for i, prompt in enumerate(PROMPTS):
            verify_tokens(saved[i], run(prompt, args.tokens, False)[0])
            print("Verified", i, flush=True)
        report = dict(model=NAME, identity=qwen8.identity(path), prompts=PROMPTS, depth=depth,
                      paged=args.paged, four_rows=args.four_rows, runs=rows,
                      verified=sustained_rates(rows, 40), budget=block_budget(rows, 40),
                      cache_mib=schedule.cache_mib, peak_mlx_bytes=mx.get_peak_memory(),
                      initial_swap_MiB=samples[0]["swap_MiB"],
                      peak_swap_MiB=max(s["swap_MiB"] for s in samples),
                      peak_pressure=max(s["pressure"] for s in samples))
        with args.output.open("x") as out:
            json.dump(report, out, indent=2)
            out.write("\n")
        print(report["verified"], report["budget"])


if __name__ == "__main__":
    main()
