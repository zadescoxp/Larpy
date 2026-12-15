"""Paired CLI-worker timings for Qwen3.5 4B. Requires macOS and the local MTP file."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

from tasks import snapshot
from quality_gate import rates, validate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from larpy.runtime import Runtime

NAME = "mlx-community/Qwen3.5-4B-MLX-4bit"
DIR = ROOT / "benchmarks/m4-air"
PROMPTS = json.loads((DIR / "qwen35-comparison.json").read_text())["prompts"] + [
    "Give Python code for an iterative function reverse(head) that reverses a linked list.",
    "Write a Python function to perform a binary search, then explain its complexity.",
]


def measure(runtime, caps, prompt, limit):
    parts = []
    times = []

    def emit(event):
        times.append(time.perf_counter())
        parts.append(event["text"])

    start = time.perf_counter()
    result = runtime._generate(NAME, [dict(role="user", content=prompt)],
                               "Balanced", emit, caps, limit, True)
    end = time.perf_counter()
    if not times or result["tokens"] != limit:
        raise RuntimeError("Expected a full, nonempty generation")
    digest = hashlib.sha256("".join(parts).encode()).hexdigest()
    # Same timer on both paths. First visible chunk can contain multiple tokens.
    return dict(result, sha256=digest, decode_s=end-times[0], wall_s=round(end-start, 5),
                wall_tps=round(limit/(end-start), 2),
                stream_tps=round((limit-1)/(end-times[0]), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp", type=Path, default=ROOT / "build/q35/mtp.safetensors")
    parser.add_argument("--mtp-only", action="store_true", help="Run only the 15 MTP trials")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = DIR / "mtp.json"
    if args.output.resolve() == baseline.resolve():
        parser.error("Choose a separate output file to preserve the reference")
    reference = json.loads(baseline.read_text())
    runs, samples = [], []
    report = dict(model=NAME, prompts=PROMPTS, runs=runs)
    samples.append(snapshot())
    if samples[0]["pressure"] != 1:
        sys.exit("Elevated memory pressure")
    for trial in range(3):
        for mode in (["mlx", "mtp"] if trial != 1 else ["mtp", "mlx"]):
            if args.mtp_only and mode != "mtp":
                continue
            engine = Runtime(mtp=args.mtp if mode == "mtp" else None)
            stop = threading.Event()

            def monitor():
                while not stop.wait(.75):
                    sample = snapshot()
                    samples.append(sample)
                    if sample["pressure"] != 1 or sample["swap_MiB"] > samples[0]["swap_MiB"] + 192:
                        engine.cancel()
                        return

            thread = threading.Thread(target=monitor, daemon=True)
            thread.start()
            try:
                caps = engine.verify(NAME)
                measure(engine, caps, PROMPTS[0], 16)
                for i in range(len(PROMPTS)):
                    index = (i + trial) % len(PROMPTS)
                    stats = measure(engine, caps, PROMPTS[index], 128)
                    print(trial+1, mode, index, stats["stream_tps"], stats["wall_tps"],
                          stats["sha256"][:8], flush=True)
                    runs.append(dict(trial=trial+1, mode=mode, prompt=index, **stats))
            finally:
                stop.set()
                thread.join()
                engine.close()
            report.update(peak_pressure=max(x["pressure"] for x in samples),
                          initial_swap_MiB=samples[0]["swap_MiB"],
                          peak_swap_MiB=max(x["swap_MiB"] for x in samples))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    # Leave the raw observations available if the quality gate raises.
    report["verified"] = {mode: rates(validate(reference, report, mode))
                          for mode in sorted({r["mode"] for r in runs})}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["verified"])


if __name__ == "__main__":
    main()
