"""Fit the subspace used to shortlist draft tokens. Run once with the MLX environment.

Generates text locally from the prompts below and keeps the main directions of
the hidden states. None of these prompts appear in the benchmarks. The basis
affects draft speed and acceptance only, never which tokens are accepted.
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["HF_HUB_OFFLINE"] = "1"

PROMPTS = [
    "Explain how vaccines train the immune system, for a curious teenager.",
    "Write a Python class for a thread-safe priority queue with docstrings and tests.",
    "Compare three ways to brew coffee at home with step by step instructions.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Write a JavaScript debounce and throttle library with usage examples.",
    "Draft a project plan for migrating a small company's email system.",
    "Explain the causes of the French Revolution and its main turning points.",
    "Solve this step by step: a train leaves at 9:40 and averages 84 km/h. When does it finish 315 km?",
    "Write a SQL schema and five useful queries for a library lending system.",
    "Give a polite reply to a customer whose parcel arrived damaged, then a firmer version.",
    "Explain how TCP congestion control works with a worked example.",
    "Write a C function that parses integers from a string safely, and explain each check.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp", type=Path, default=Path("build/q35/mtp.safetensors"))
    parser.add_argument("--tokens", type=int, default=384, help="Tokens per prompt")
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    target = args.mtp.with_name("draft-basis.safetensors")
    if target.exists():
        parser.error(f"{target} already exists")
    import mlx.core as mx
    from mlx_lm import load
    from larpy.inventory import scan
    from larpy.qwen35 import Decoder, PredictionHead, Speculator
    from scripts.test_qwen35 import NAME

    mx.set_cache_limit(64 * 1024**2)
    path = next(m.path for m in scan() if m.name == NAME and m.chat)
    model, tokenizer = load(Path(path))
    states = []
    verify = Decoder.verify

    def record(self, ids):
        states.append(verify(self, ids))
        return states[-1]

    Decoder.verify = record
    decoder = Speculator(model, PredictionHead(model, args.mtp))
    total = mx.zeros((2560, 2560))
    count = 0
    for prompt in PROMPTS:
        ids = tokenizer.apply_chat_template([dict(role="user", content=prompt)], tokenize=True,
                                            enable_thinking=False, add_generation_prompt=True)
        tokens = sum(1 for _ in decoder.generate(ids, args.tokens, tokenizer.eos_token_ids))
        hidden = mx.concatenate(states, axis=1)[0].astype(mx.float32)
        total = total + hidden.T @ hidden
        count += hidden.shape[0]
        mx.eval(total)
        states.clear()
        print(tokens, "tokens from:", prompt, flush=True)
    _, vectors = mx.linalg.eigh(total / count, stream=mx.cpu)
    basis = mx.contiguous(vectors[:, ::-1][:, :args.size])
    mx.save_safetensors(str(target), {"basis": basis.astype(mx.float16)})
    print("Saved", target)


if __name__ == "__main__":
    main()
