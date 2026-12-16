"""Exercise the actual Qwen3 8B worker with and without retained chat history."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from larpy.runtime import Runtime

NAME = "mlx-community/Qwen3-8B-4bit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speculative", action="store_true")
    args = parser.parse_args()
    engine = Runtime()

    def run(messages, bench=False, profile="Balanced"):
        parts = []
        stats = engine._generate(NAME, messages, profile, lambda e: parts.append(e["text"]),
                                 caps, 64, bench)
        print(stats, flush=True)
        return "".join(parts), stats

    try:
        caps = engine.verify(NAME)
        totals = " ".join(f"Day {i}: {i+10}" for i in range(80))
        messages = [dict(role="user", content="Summarize the following daily totals in detail. " + totals)]
        response, _ = run(messages)
        messages.extend([dict(role="assistant", content=response),
                         dict(role="user", content="Explain how to find the average in Python with examples.")])
        cached, warm = run(messages)
        fresh, cold = run(messages, bench=True)
        assert warm["cached"] > 0 and cold["cached"] == 0
        assert cached and cached == fresh
        assert cold["metal"]["calibrated"]
        if args.speculative:
            assert warm["metal"]["draft_depth"] in (2, 3)
            assert cold["metal"]["draft_accepted"] > 0
            simple = [dict(role="user", content="Explain recursion in Python with examples.")]
            fast, _ = run(simple)
            stock, low = run(simple, profile="Low memory")
            assert "draft_depth" not in low["metal"] and fast == stock
        print("Follow-up matched. Seconds to first text with and without reuse:", warm["first"], cold["first"])
    finally:
        engine.close()


if __name__ == "__main__":
    main()
