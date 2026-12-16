"""Compare greedy Qwen3-8B MLX with adaptive dispatch using identical prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from sustain_mtp import PROMPTS, guarded_session, read_probe
from quality_gate import rates, verify_tokens
from larpy.inventory import scan
from larpy.mlx_worker import Qwen8Schedule, configure_metal, install_qwen8

NAME = "mlx-community/Qwen3-8B-4bit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()
    if args.output.exists() or args.tokens < 2:
        parser.error("Use a new output file and at least two tokens")
    path = next((Path(m.path) for m in scan() if m.chat and m.name == NAME), None)
    if not path:
        parser.error(f"Install {NAME} in the Hugging Face cache first")

    with guarded_session() as samples:
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx.utils import tree_flatten

        schedule = configure_metal(mx, Qwen8Schedule)
        read = read_probe(mx)
        mx.clear_cache()
        model, tokenizer = load(path, trust_remote_code=False,
                                tokenizer_config={"local_files_only": True, "trust_remote_code": False})
        layers = model.model.layers
        original = list(layers)
        install_qwen8(model, schedule, mx)
        adaptive = list(layers)

        def measure(text, limit, tuned):
            layers[:] = adaptive if tuned else original
            ids = tokenizer.apply_chat_template([dict(role="user", content=text)],
                                                 tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False)
            start = time.perf_counter()
            tokens = []
            parts = stream_generate(model, tokenizer, prompt=ids, max_tokens=limit,
                                    prefill_step_size=512)
            for part in schedule.stream(parts) if tuned else parts:
                if not tokens:
                    first = time.perf_counter()
                tokens.append(part.token)
            end = time.perf_counter()
            if len(tokens) != limit:
                raise RuntimeError(f"Early stop after {len(tokens)} tokens")
            return tokens, dict(tokens=limit, decode_s=end-first, wall_s=end-start,
                                stream_tps=round((limit-1)/(end-first), 2),
                                sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())

        # One model in memory. Warm both paths, then reverse order on alternate prompts.
        warm = "Write a detailed history of astronomy."
        verify_tokens(measure(warm, 16, False)[0], measure(warm, 16, True)[0])
        rows = {"stock": [], "adaptive": []}
        for i, prompt in enumerate(PROMPTS):
            outputs = {}
            for mode in (list(rows) if i % 2 == 0 else list(reversed(rows))):
                outputs[mode], row = measure(prompt, args.tokens, mode == "adaptive")
                rows[mode].append(dict(prompt=i, **row))
                print(i, mode, row["stream_tps"], flush=True)
            verify_tokens(outputs["adaptive"], outputs["stock"])

        def size(module):
            return sum(v.nbytes for _, v in tree_flatten(module.parameters()))

        weight_bytes = size(model) - size(model.model.embed_tokens)
        summary = {k: rates(v) for k, v in rows.items()}
        report = dict(model=NAME, revision=path.name, prompts=PROMPTS, runs=rows,
                      verified=summary, metal=schedule.stats(), read_probe_GBs=read,
                      projected_weight_bytes_per_token=weight_bytes,
                      peak_mlx_bytes=mx.get_peak_memory(),
                      initial_swap_MiB=samples[0]["swap_MiB"],
                      peak_swap_MiB=max(s["swap_MiB"] for s in samples),
                      peak_pressure=max(s["pressure"] for s in samples))
        with args.output.open("x") as out:
            json.dump(report, out, indent=2)
            out.write("\n")
        print(summary, schedule.stats())


if __name__ == "__main__":
    main()
