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
from larpy.qwen35 import Decoder, PredictionHead, Speculator, delta_replay, load_basis, project
from mlx_lm.models.gated_delta import gated_delta_kernel

NAME = "mlx-community/Qwen3.5-4B-MLX-4bit"


def reference(model, prompt, tokens, width=1):
    """Teacher-force the candidate tokens through the unmodified model.

    Width 1 is plain greedy MLX decoding. Wider blocks round differently.
    """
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
        assert reference(model, prompt, tokens) == tokens, (index, "greedy MLX mismatch")
        digest = hashlib.sha256(tokenizer.decode(tokens).encode()).hexdigest()
        matches = [r["mode"] for r in report["runs"]
                   if r["trial"] == 1 and r["prompt"] == index and r["sha256"] == digest]
        assert "mlx" in matches, (index, "saved standard MLX output mismatch")
        print("Prompt", index, "all 128 single-token MLX choices verified")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mtp", type=Path)
    parser.add_argument("--replay", action="store_true", help="Verify all five benchmark prompts")
    args = parser.parse_args()
    if args.replay and not args.mtp:
        parser.error("--replay requires --mtp")
    path = next(m.path for m in scan() if m.chat and m.name == NAME)
    model, tokenizer = load(Path(path))
    mx.random.seed(17)
    layers = model.model.layers
    for layer in (layers[0].linear_attn.in_proj_qkv, layers[0].linear_attn.in_proj_a,
                  layers[0].linear_attn.out_proj, layers[0].mlp.down_proj,
                  layers[3].self_attn.q_proj, model.model.embed_tokens):
        x = mx.random.normal((1, 8, layer.weight.shape[1] * 8)).astype(mx.bfloat16)
        single = mx.concatenate([mx.quantized_matmul(
            x[:, i:i+1], layer.weight, layer.scales, layer.biases, bits=4, group_size=64)
            for i in range(8)], axis=1)
        for width in range(1, 9):
            assert mx.array_equal(project(layer, x[:, :width]), single[:, :width]).item(), width
    print("Multi-row projections match single-token MLX at widths 1 to 8")

    q, k, v = [mx.random.normal((1, 8, heads, 128)).astype(mx.bfloat16)
               for heads in (16, 16, 32)]
    g = mx.random.uniform(shape=(1, 8, 32))
    beta = mx.random.uniform(shape=g.shape).astype(mx.bfloat16)
    start = state = mx.random.normal((1, 32, 128, 128))
    outs, states = [], [state]
    for i in range(8):
        out, state = gated_delta_kernel(*[x[:, i:i+1] for x in (q, k, v, g, beta)], state)
        outs.append(out)
        states.append(state)
    for keep in range(5):
        old = [x[:, :4] for x in (q, k, v, g, beta)]
        new = [x[:, keep:keep+3] for x in (q, k, v, g, beta)]
        out, state = delta_replay(old, keep, new, start)
        assert mx.array_equal(state, states[keep]).item(), keep
        assert mx.array_equal(out, mx.concatenate(outs[keep:keep+3], axis=1)).item(), keep
    print("Replayed recurrent states match sequential MLX updates")

    # Decode fixed text with rejected guesses appended to each block. Every
    # logit for a kept token must equal stock MLX running one token at a time.
    prompt = mx.array([list(range(1000, 1040))])
    tokens = mx.random.randint(100, 60000, (32,)).tolist()
    cache = model.make_cache()
    mx.eval(model(prompt, cache=cache))
    expected = []
    for token in tokens:
        expected.append(model(mx.array([[token]]), cache=cache)[0, 0])
        mx.eval(expected[-1])
    engine = Decoder(model)
    mx.eval(engine.prefill(prompt))
    position = 0
    for width, keep in [(3, 2), (1, 1), (5, 1), (8, 8), (4, 3), (2, 1), (7, 4),
                        (3, 3), (3, 1), (2, 2), (6, 6)]:
        block = tokens[position:position+keep] + [7] * (width - keep)
        logits = engine.logits(engine.verify(mx.array([block])))
        for i in range(keep):
            assert mx.array_equal(logits[0, i], expected[position+i]).item(), (width, keep, i)
        engine.commit(keep)
        position += keep
        assert all(c.offset == 40 + position for c in engine.cache[3::4])
    assert position == len(tokens)
    for bad in (0, 9):
        try:
            engine.commit(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid commit accepted")
    print("All logits match single-token MLX after rejected drafts at widths 1 to 8")

    if args.mtp:
        spec = Speculator(model, PredictionHead(model, args.mtp), basis=load_basis(args.mtp))
        print("Draft scoring uses", "the fitted basis" if spec.sketch else "the first 65,536 tokens")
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
