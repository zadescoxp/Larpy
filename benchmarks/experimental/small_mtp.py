"""Paired greedy MLX and Metal MTP comparison for small Qwen3.5 checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from sustain_mtp import PROMPTS, guarded_session, read_probe, traffic
from quality_gate import verify_tokens, sustained_rates, block_budget
from larpy.inventory import scan


def thermal_state():
    """Query macOS outside timed intervals, without requiring PyObjC in MLX."""
    value = subprocess.check_output([
        "/usr/bin/osascript", "-l", "JavaScript", "-e",
        'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState',
    ], text=True, timeout=5)
    return ("nominal", "fair", "serious", "critical")[int(value)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["0.8B", "2B", "4B"])
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--depth", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--vocab", type=int)
    parser.add_argument("--compact-head", action="store_true",
                        help="Use the original all-4-bit prediction head for 0.8B")
    parser.add_argument("--sustained", action="store_true",
                        help="Run all Larpy prompts consecutively before stock replay")
    args = parser.parse_args()
    if args.compact_head and args.size != "0.8B":
        parser.error("--compact-head is only needed for 0.8B")
    if args.tokens < 16 or args.output.exists():
        parser.error("Use at least 16 tokens and a fresh output path")
    target = {"0.8B": 300, "2B": 150, "4B": 75}[args.size]
    name = f"mlx-community/Qwen3.5-{args.size}-MLX-4bit"
    path = next((Path(m.path) for m in scan() if m.chat and m.name == name), None)
    if path is None:
        parser.error(f"Missing local MLX snapshot for {name}")

    initial_thermal = thermal_state()
    if initial_thermal in ("serious", "critical") or (args.sustained and initial_thermal != "nominal"):
        parser.error(f"Mac thermal state is {initial_thermal}. Let it cool before benchmarking.")
    with guarded_session() as samples:
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from larpy.mlx_worker import configure_metal
        from larpy.qwen35 import PredictionHead, Speculator

        schedule = configure_metal(mx)
        probe = read_probe(mx)
        mx.reset_peak_memory()
        model, tokenizer = load(path, trust_remote_code=False, tokenizer_config={"local_files_only": True})
        head = PredictionHead(model, args.head, compact=args.compact_head)
        spec = Speculator(model, head, args.depth, args.vocab)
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
        rows = {"stock": [], "mtp": []}
        outputs = [{} for _ in PROMPTS]
        if args.sustained:
            order = [(i, mode) for mode in ("mtp", "stock") for i in range(len(PROMPTS))]
        else:
            order = [(i, mode) for i in range(len(PROMPTS)) for mode in list(rows)[::(-1)**i]]
        for index, mode in order:
            outputs[index][mode], row = measure(PROMPTS[index], mode, args.tokens)
            rows[mode].append(dict(prompt=index, **row))
            print(index, mode, row["stream_tps"], flush=True)
        final_thermal = thermal_state()
        checks = []
        for text, pair in zip(PROMPTS, outputs):
            if args.size == "4B":
                checks.append((text, pair["mtp"]))
            else:
                verify_tokens(pair["mtp"], pair["stock"])
        # The historical 4B decoder uses batched MLX arithmetic.
        if checks:
            from scripts.test_qwen35 import reference
            for text, tokens in checks:
                ids = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=True,
                                                     enable_thinking=False, add_generation_prompt=True)
                verify_tokens(tokens, reference(model, ids, tokens, args.depth+1))
        summary = {k: sustained_rates(v, target) for k, v in rows.items()}
        budget = block_budget(rows["mtp"], target)
        bandwidth = traffic(spec, rows["mtp"], probe, target)
        result = dict(model=name, revision=path.name, prompts=PROMPTS, depth=args.depth,
                      reference_width=args.depth + 1 if checks else 1,
                      draft_precision="8-bit fusion and attention, 4-bit MLP" if head.mixed else "4-bit",
                      draft_vocab=spec.vocab, consecutive=args.sustained,
                      budget=budget, traffic=bandwidth, metal=schedule.stats(), runs=rows, verified=summary,
                      initial_thermal=initial_thermal, final_thermal=final_thermal,
                      peak_mlx_bytes=mx.get_peak_memory(), initial_swap_MiB=samples[0]["swap_MiB"],
                      peak_swap_MiB=max(s["swap_MiB"] for s in samples),
                      peak_pressure=max(s["pressure"] for s in samples))
        with args.output.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(summary)


if __name__ == "__main__":
    main()
