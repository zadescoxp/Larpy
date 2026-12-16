"""Exercise selected Qwen3 layers on identical inputs, including a KV allocation boundary."""
import json
from unittest.mock import patch

from qwen8 import NAME, scan, guarded_session, Path


def main():
    with guarded_session():
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import KVCache
        from mlx_lm.models.activations import swiglu
        from larpy import qwen8
        from four_rows import project

        path = next(Path(m.path) for m in scan() if m.chat and m.name == NAME)
        if path.name != qwen8.TARGET:
            raise ValueError("Expected pinned Qwen3 8B")
        mx.set_cache_limit(32 << 20)
        model, _ = load(path, lazy=True, trust_remote_code=False)
        qwen8.validate_target(model)
        mx.random.seed(42)
        stock = qwen8.project

        def hybrid(layer, x):
            return project(layer, x) if layer.weight.shape[0] >= 4096 else stock(layer, x)

        checks = 0
        for index in (0, 17, 35):
            layer = model.layers[index]
            for length in (255, 512, 1024):
                cache = KVCache()
                prompt = mx.random.normal((1, length, 4096), dtype=mx.bfloat16)
                layer(prompt, "causal", cache)
                mx.eval(cache.state)
                x = mx.random.normal((1, 4, 4096), dtype=mx.bfloat16)
                expected = mx.concatenate([layer(x[:, i:i+1], None, cache) for i in range(4)], axis=1)
                mx.eval(expected)
                cache.trim(4)
                with patch.object(qwen8, "project", hybrid):
                    h = x + qwen8.attend(layer.self_attn, layer.input_layernorm(x), cache)
                    z = layer.post_attention_layernorm(h)
                    m = layer.mlp
                    y = h + hybrid(m.down_proj, swiglu(hybrid(m.gate_proj, z), hybrid(m.up_proj, z)))
                if not mx.array_equal(y, expected).item():
                    raise ValueError(f"Mismatch at layer {index}, prefix {length}")
                checks += 1
        print(json.dumps(dict(checks=checks, peak_mlx_bytes=mx.get_peak_memory())))


if __name__ == "__main__":
    main()
