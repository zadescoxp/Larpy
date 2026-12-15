"""Offline GPU integration test. Run from the checkout with the MLX environment."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["HF_HUB_OFFLINE"] = "1"
import mlx.core as mx
from mlx_lm import load
from larpy.inventory import scan
from larpy.qwen35 import Decoder, PredictionHead, Speculator, delta_states
from mlx_lm.models.gated_delta import gated_delta_kernel

NAME = "mlx-community/Qwen3.5-4B-MLX-4bit"


def reference(model, prompt, tokens, width):
    """Teacher-force the candidate tokens through the unmodified model."""
    cache = model.make_cache()
    model(mx.array([prompt[:-1]]), cache=cache)
    mx.eval([c.state for c in cache])
    initial = model(mx.array([prompt[-1:]]), cache=cache)
    choices = [mx.argmax(initial).item()]
    for offset in range(0, len(tokens)-1, width):
        ids = mx.array([tokens[offset:offset+width]])
        scores = model(ids, cache=cache)
        choices.extend(mx.argmax(scores, axis=-1).tolist()[0])
    return choices[:len(tokens)]


def replay(model, tokenizer, spec):
    path = Path(__file__).resolve().parents[1] / "benchmarks/m4-air/mtp.json"
    report = json.loads(path.read_text())
    for index, text in enumerate(report["prompts"]):
        prompt = tokenizer.apply_chat_template(
            [dict(role="user", content=text)], tokenize=True,
            enable_thinking=False, add_generation_prompt=True)
        tokens = list(spec.generate(prompt, 128, tokenizer.eos_token_ids))
        assert len(tokens) == 128
        target = reference(model, prompt, tokens, spec.depth + 1)
        assert target == tokens, (index, "batched reference mismatch")
        digest = hashlib.sha256(tokenizer.decode(tokens).encode()).hexdigest()
        matches = [r["mode"] for r in report["runs"]
                   if r["trial"] == 1 and r["prompt"] == index and r["sha256"] == digest]
        print("Prompt", index, "all 128 batched choices verified, saved hashes matching", matches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mtp", type=Path)
    parser.add_argument("--replay", action="store_true", help="Verify all five benchmark prompts")
    args = parser.parse_args()
    if args.replay and not args.mtp:
        parser.error("--replay requires --mtp")
    path = next(m.path for m in scan() if m.chat and m.name == NAME)
    model, tokenizer = load(Path(path))
    ref = model.make_cache()
    engine = Decoder(model)
    prompt = mx.array([[10, 42, 100, 57, 80]])
    expected = model(prompt, cache=ref)
    actual = engine.project(engine.forward(prompt))
    assert mx.array_equal(expected, actual).item()
    # The reference uses different matmul reductions at different widths.
    # Compare equal widths, then independently check every recurrent prefix.
    for width in (1, 2, 3, 4, 8):
        ids = mx.arange(width)[None, :] + 100
        expected = model(ids, cache=ref)
        actual = engine.project(engine.forward(ids, verify=True))
        engine.commit(width)
        assert mx.array_equal(expected, actual).item(), width
        for i, (a, b) in enumerate(zip(ref, engine.cache)):
            if i % 4 == 3:
                assert a.offset == b.offset
            else:
                assert mx.array_equal(a[0], b[0]).item(), i
                assert mx.array_equal(a[1], b[1]).item(), i
        print("Reference logits and states match at width", width)

    offset = engine.cache[3].offset
    engine.forward(mx.array([[10, 9, 8, 7]]), verify=True)
    checkpoints = list(engine.pending)
    engine.commit(2)
    for cache, conv, history in checkpoints:
        assert mx.array_equal(cache[0], conv[:, 2:5]).item()
        assert mx.array_equal(cache[1], history[1:2]).item()
    assert all(c.offset == offset + 2 for c in engine.cache[3::4])

    mx.random.seed(17)
    q, k, v = [mx.random.normal((1, 8, heads, 128)).astype(mx.bfloat16)
               for heads in (16, 16, 32)]
    g = mx.random.uniform(shape=(1, 8, 32))
    beta = mx.random.uniform(shape=g.shape).astype(mx.bfloat16)
    state = mx.random.normal((1, 32, 128, 128))
    y, states = delta_states(q, k, v, g, beta, state)
    for i in range(8):
        step = [x[:, i:i+1] for x in (q, k, v, g, beta)]
        out, state = gated_delta_kernel(*step, state)
        assert mx.array_equal(out, y[:, i:i+1]).item(), i
        assert mx.array_equal(state, states[i:i+1]).item(), i
    print("All eight Metal checkpoints match sequential updates")

    if args.mtp:
        spec = Speculator(model, PredictionHead(model, args.mtp))
        if args.replay:
            replay(model, tokenizer, spec)
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Write Python code for binary search."}],
            tokenize=True, enable_thinking=False, add_generation_prompt=True)
        tokens = list(spec.generate(ids, 48, set()))
        assert len(tokens) == 48 and spec.accepted + spec.blocks == 47
        assert 0 < spec.accepted < spec.proposed
        assert list(spec.generate(ids, 1, set())) == tokens[:1]
        assert not list(spec.generate(ids, 8, {tokens[0]}))
        # Force rejection of all proposals. No draft token may leak.
        spec.propose = lambda h, x, c, n: mx.zeros((1, n), dtype=mx.uint32)
        assert list(spec.generate(ids, 48, set())) == tokens
        assert spec.accepted == 0 and spec.blocks == 47
        print("Verified token limits, stop tokens and forced rejections")


if __name__ == "__main__":
    main()
