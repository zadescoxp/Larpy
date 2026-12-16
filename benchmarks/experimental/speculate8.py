"""Select a Qwen3 draft depth only after matching every local greedy choice."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from qwen8 import NAME, PROMPTS, scan, guarded_session, rates
from quality_gate import verify_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Save this Mac's winning depth for chat")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result path")
    path = next((Path(m.path) for m in scan() if m.name == NAME and m.chat), None)
    if not path:
        parser.error(f"Install {NAME} first")

    with guarded_session() as samples:
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from larpy.mlx_worker import configure_metal, Qwen8Schedule
        from larpy.qwen8 import Verifier, identity, load_draft, save_depth

        schedule = configure_metal(mx, Qwen8Schedule)
        model, tokenizer = load(path, trust_remote_code=False,
                                tokenizer_config={"local_files_only": True, "trust_remote_code": False})
        draft = load_draft(model, path, load)
        depths = (0, 2, 3)
        rows = {d: [] for d in depths}

        def measure(text, depth, limit):
            ids = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=True,
                                                 enable_thinking=False, add_generation_prompt=True)
            target = Verifier(model, len(ids)-1) if depth else model
            tokens = []
            accepted = 0
            start = time.perf_counter()
            for part in stream_generate(target, tokenizer, prompt=ids, max_tokens=limit,
                                        draft_model=draft if depth else None,
                                        num_draft_tokens=depth, prefill_step_size=512):
                if not tokens:
                    first = time.perf_counter()
                tokens.append(part.token)
                accepted += part.from_draft
            end = time.perf_counter()
            if len(tokens) != limit:
                raise RuntimeError("Incomplete generation")
            return tokens, dict(tokens=limit, accepted=accepted, decode_s=end-first, wall_s=end-start,
                                stream_tps=round((limit-1)/(end-first), 2),
                                sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())

        warm = "Explain recursion in detail."
        reference = measure(warm, 0, 16)[0]
        for depth in depths[1:]:
            verify_tokens(measure(warm, depth, 16)[0], reference)
        for i, prompt in enumerate(PROMPTS):
            outputs = {}
            offset = i % len(depths)
            for depth in depths[offset:] + depths[:offset]:
                outputs[depth], row = measure(prompt, depth, 256)
                rows[depth].append(dict(prompt=i, **row))
                print(i, depth, row["stream_tps"], flush=True)
            for depth in depths[1:]:
                verify_tokens(outputs[depth], outputs[0])

        summary = {d: rates(v) for d, v in rows.items()}
        best = max(depths, key=lambda d: summary[d]["wall_tps"])
        if summary[best]["wall_tps"] <= 1.05 * summary[0]["wall_tps"]:
            best = 0
        report = dict(model=NAME, identity=identity(path), prompts=PROMPTS, runs=rows,
                      verified=summary, selected_depth=best, cache_mib=schedule.cache_mib,
                      peak_mlx_bytes=mx.get_peak_memory(), initial_swap_MiB=samples[0]["swap_MiB"],
                      peak_swap_MiB=max(s["swap_MiB"] for s in samples),
                      peak_pressure=max(s["pressure"] for s in samples))
        with args.output.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        if args.apply:
            save_depth(path, best)
        print("Selected depth", best, summary)


if __name__ == "__main__":
    main()
