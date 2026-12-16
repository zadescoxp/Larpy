"""Measure projection latency on actual Qwen3 layers without loading the entire model."""
import argparse
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

from qwen8 import NAME, scan, guarded_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new result file")
    path = next(Path(m.path) for m in scan() if m.chat and m.name == NAME)
    with guarded_session() as samples:
        import mlx.core as mx
        from larpy.qwen8 import project, TARGET
        from four_rows import project as candidate

        if path.name != TARGET:
            parser.error("Expected the pinned Qwen3 8B revision")
        mx.set_cache_limit(32 << 20)
        mx.random.seed(42)
        weights = mx.load(str(path / "model.safetensors"))
        rows = []
        # Evaluate only the selected arrays. Rotate layers to limit cache reuse.
        for name in ("self_attn.k_proj", "self_attn.q_proj", "mlp.gate_proj", "mlp.down_proj"):
            layers = [SimpleNamespace(**{k: weights.pop(f"model.layers.{i}.{name}.{k}")
                                        for k in ("weight", "scales", "biases")})
                      for i in (0, 17, 35)]
            for n in (3, 4):
                x = mx.random.normal((1, n, layers[0].weight.shape[1]*8), dtype=mx.bfloat16)
                for layer in layers:
                    ref = mx.concatenate([project(layer, x[:, i:i+1]) for i in range(n)], axis=1)
                    for op in (project, candidate):
                        if not mx.array_equal(op(layer, x), ref).item():
                            raise ValueError(f"Output differs for {name} at width {n}")
                times = {project: [], candidate: []}
                for i in range(20):
                    for op in list(times)[::(-1)**i]:
                        start = time.perf_counter()
                        mx.eval([op(layer, x) for layer in layers])
                        times[op].append((time.perf_counter()-start)*1e6/len(layers))
                base, alt = (statistics.median(t) for t in times.values())
                rows.append(dict(layer=name, width=n, current_us=round(base, 2),
                                 candidate_us=round(alt, 2), change_pct=round(100*(alt/base-1), 2)))
                print(rows[-1], flush=True)
            del layers, layer
        result = dict(device=mx.device_info()["device_name"], model=NAME, revision=path.name,
                      rows=rows, peak_mlx_bytes=mx.get_peak_memory(),
                      peak_pressure=max(s["pressure"] for s in samples))
        with args.output.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
