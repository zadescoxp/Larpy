"""Measure verification cost with recorded drafts. This is not generation speed."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from small_mtp import thermal_state
from sustain_mtp import guarded_session
from larpy.inventory import scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = Path(__file__).resolve().parents[1] / "m4-air/qwen35-0.8b-mixed.json"
    baseline = json.loads(report.read_text())
    path = next((Path(m.path) for m in scan() if m.chat and m.name == baseline["model"]
                 and Path(m.path).name == baseline["revision"]), None)
    if path is None or args.output.exists():
        parser.error("Use the measured 0.8B snapshot and a fresh output path")
    if thermal_state() != "nominal":
        parser.error("Let the Mac cool before replay")

    with guarded_session() as samples:
        from mlx_lm import load
        import mlx.core as mx
        from larpy.mlx_worker import configure_metal
        from larpy.qwen35 import PredictionHead, Speculator

        class Replay(Speculator):
            def propose(self, hidden, ids, cache, depth):
                if self.recording:
                    draft = super().propose(hidden, ids, cache, depth)
                    self.tape.append(draft)
                    return draft
                return next(self.cursor)

        schedule = configure_metal(mx)
        model, tokenizer = load(path, trust_remote_code=False, tokenizer_config={"local_files_only": True})
        spec = Replay(model, PredictionHead(model, args.head))
        if not spec.head.mixed:
            parser.error("Insufficient Metal headroom for the mixed draft")
        spec.schedule = schedule
        rows = []
        for i, prompt in enumerate(baseline["prompts"]):
            ids = tokenizer.apply_chat_template([dict(role="user", content=prompt)],
                                                 tokenize=True, enable_thinking=False,
                                                 add_generation_prompt=True)
            stock = baseline["runs"]["stock"][i]
            spec.tape = []
            for spec.recording in (True, False):
                spec.cursor = iter(spec.tape)
                stream = spec.generate(ids, stock["tokens"], tokenizer.eos_token_ids)
                tokens = [next(stream)]
                start = time.perf_counter()
                tokens.extend(stream)
                elapsed = time.perf_counter() - start
                digest = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
                if digest != stock["sha256"] or spec.blocks != baseline["runs"]["mtp"][i]["blocks"]:
                    raise ValueError(f"Token or block mismatch for prompt {i}")
                if not spec.recording and next(spec.cursor, None) is not None:
                    raise ValueError("Incomplete draft replay")
            row = dict(prompt=i, blocks=spec.blocks, sha256=digest,
                       replay_ms_per_block=round(1000 * elapsed / spec.blocks, 3),
                       budget_ms_per_block=round(1000 * (len(tokens)-1) / (300 * spec.blocks), 3))
            rows.append(row)
            print(row, flush=True)
        data = dict(description=__doc__, reference=report.name, rows=rows, metal=schedule.stats(),
                    peak_pressure=max(s["pressure"] for s in samples), final_thermal=thermal_state())
        with args.output.open("x") as out:
            json.dump(data, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
