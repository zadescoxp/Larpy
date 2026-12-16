"""Greedy Qwen3 8B verification with single-position reductions on Apple GPUs."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import swiglu

TARGET = "545dc4251c05440727734bcd94334791f6ab0192"
DRAFT = "73e3e38d981303bc594367cd910ea6eb48349da8"
PROFILE = Path.home() / "Library/Application Support/Larpy/qwen8-draft.json"


def draft_path(target):
    return target.parents[2] / "models--mlx-community--Qwen3-0.6B-4bit" / "snapshots" / DRAFT


def identity(path):
    info = mx.device_info()
    return dict(device=info["device_name"], memory=info["memory_size"],
                architecture=info.get("architecture"), os=platform.release(),
                mlx=importlib.metadata.version("mlx"), lm=importlib.metadata.version("mlx-lm"),
                target=path.name, draft=DRAFT,
                verifier=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def save_depth(path, depth):
    PROFILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=PROFILE.parent, delete=False) as f:
        json.dump(dict(identity=identity(path), depth=depth), f)
    os.replace(f.name, PROFILE)


def calibrated_depth(path):
    try:
        record = json.loads(PROFILE.read_text())
        if record["identity"] == identity(path) and record["depth"] in (2, 3):
            return int(record["depth"])
    except (OSError, KeyError, TypeError, ValueError, importlib.metadata.PackageNotFoundError):
        pass
    return 0


def load_draft(model, path, load):
    validate_target(model)
    draft = draft_path(path)
    if path.name != TARGET or not (draft / "model.safetensors").is_file():
        raise ValueError("Install the pinned Qwen3 8B and 0.6B MLX snapshots")
    if (draft / "tokenizer.json").read_bytes() != (path / "tokenizer.json").read_bytes():
        raise ValueError("Draft and target tokenizers differ")
    info = mx.device_info()
    # Leave space for prompt caches, the app and the OS.
    if info["memory_size"] < 12 * 1024**3 or info["max_recommended_working_set_size"] < 7 * 1024**3:
        raise ValueError("Insufficient Metal memory budget for both models")
    return load(draft, trust_remote_code=False,
                tokenizer_config={"local_files_only": True, "trust_remote_code": False})[0]


# MIT License
#
# Copyright © 2023 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# MLX's affine_qmv_fast (MIT, Apple Inc.) with M input vectors per weight read.
# The order of the float operations is part of the contract. Each lane sums 16
# products, applies that group's scale and bias, then joins one simd_sum.
_rows = mx.fast.metal_kernel(
    name="larpy_row_exact_qmm",
    input_names=["w", "scales", "biases", "x"],
    output_names=["y"],
    source="""
    const int K = x_shape[1], N = w_shape[0], wr = K/2, gr = K/64;
    uint lid = thread_index_in_simdgroup;
    int out = threadgroup_position_in_grid.y*8 + simdgroup_index_in_threadgroup*2;
    const device uchar* ws = (const device uchar*)w + out*wr + lid*8;
    const device T* sl = scales + out*gr + lid/4;
    const device T* bl = biases + out*gr + lid/4;
    const device T* xs = x + lid*16;
    float res[M][2];
    for (int m=0; m<M; m++) for (int r=0; r<2; r++) res[m][r] = 0;
    for (int k=0; k<K; k+=512) {
        float xt[M][16], sum[M];
        for (int m=0; m<M; m++) {
            const device T* p = xs + m*K;
            float s = 0;
            for (int i=0; i<16; i+=4) {
                s += float(p[i]) + float(p[i+1]) + float(p[i+2]) + float(p[i+3]);
                for (int j=0; j<4; j++) xt[m][i+j] = p[i+j];
            }
            sum[m] = s;
        }
        for (int r=0; r<2; r++) {
            float s = sl[r*gr], b = bl[r*gr];
            const device ushort* p = (const device ushort*)(ws + r*wr);
            float acc[M];
            for (int m=0; m<M; m++) acc[m] = 0;
            for (int i=0; i<4; i++) {
                ushort q = p[i];
                half c0 = q & 0xf, c1 = (q>>4) & 0xf, c2 = (q>>8) & 0xf, c3 = q>>12;
                for (int m=0; m<M; m++)
                    acc[m] += (xt[m][4*i]*float(c0) + xt[m][4*i+1]*float(c1)
                             + xt[m][4*i+2]*float(c2) + xt[m][4*i+3]*float(c3));
            }
            for (int m=0; m<M; m++) res[m][r] += s*acc[m] + sum[m]*b;
        }
        ws += 256; sl += 8; bl += 8; xs += 512;
    }
    for (int m=0; m<M; m++) for (int r=0; r<2; r++) {
        float v = simd_sum(res[m][r]);
        if (lid == 0) y[m*N + out + r] = T(v);
    }
    """,
)


def project(layer, x):
    """Repeat the MLX single-vector reduction order for each input row."""
    n = x.shape[1]
    if n == 1:
        return mx.quantized_matmul(x, layer.weight, layer.scales, layer.biases,
                                   group_size=64, bits=4)
    if (not 2 <= n <= 4 or x.shape[0] != 1 or x.shape[2] != layer.weight.shape[1] * 8
            or x.dtype != layer.scales.dtype):
        raise ValueError("Invalid verification shape")
    rows = layer.weight.shape[0]
    return _rows(inputs=[layer.weight, layer.scales, layer.biases, x[0]],
                 template=[("M", n), ("T", x.dtype)],
                 grid=(128, rows // 8, 1), threadgroup=(128, 1, 1),
                 output_shapes=[(1, n, rows)], output_dtypes=[x.dtype])[0]


def attend(a, x, cache):
    n, start = x.shape[1], cache.offset
    q = project(a.q_proj, x).reshape(1, n, 32, 128)
    k = project(a.k_proj, x).reshape(1, n, 8, 128)
    v = project(a.v_proj, x).reshape(1, n, 8, 128)
    q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=start)
    k = a.rope(a.k_norm(k).transpose(0, 2, 1, 3), offset=start)
    k, v = cache.update_and_fetch(k, v.transpose(0, 2, 1, 3))
    pieces = [mx.fast.scaled_dot_product_attention(
        q[:, :, i:i+1], k[:, :, :start+i+1], v[:, :, :start+i+1], scale=a.scale)
        for i in range(n)]
    return project(a.o_proj, mx.concatenate(pieces, axis=2).transpose(0, 2, 1, 3).reshape(1, n, 4096))


def validate_target(model):
    """Only admit the affine weight layout understood by the Metal kernel."""
    args = model.args
    if (args.model_type, args.hidden_size, args.num_hidden_layers, args.head_dim,
        args.num_attention_heads, args.num_key_value_heads, args.tie_word_embeddings) != (
            "qwen3", 4096, 36, 128, 32, 8, False):
        raise ValueError("Expected Qwen3 8B")
    projections = [model.lm_head]
    for block in model.layers:
        a, m = block.self_attn, block.mlp
        projections.extend([a.q_proj, a.k_proj, a.v_proj, a.o_proj,
                            m.gate_proj, m.up_proj, m.down_proj])
    for layer in projections:
        rows, packed = layer.weight.shape
        if (layer.bits != 4 or layer.group_size != 64 or layer.mode != "affine"
                or layer.weight.dtype != mx.uint32 or rows % 8 or packed % 64
                or layer.scales.shape != (rows, packed // 8)
                or layer.biases.shape != layer.scales.shape
                or layer.scales.dtype != layer.biases.dtype or "bias" in layer):
            raise ValueError("Unsupported quantized projection")


class Verifier(nn.Module):
    """MLX-LM handles prefill, draft proposals, greedy acceptance and KV rollback."""

    def __init__(self, target, prefix):
        super().__init__()
        self.target = target
        self.prefix = prefix

    @property
    def layers(self):
        return self.target.layers

    def __call__(self, ids, cache):
        if cache[0].offset < self.prefix or ids.shape[1] == 1:
            return self.target(ids, cache=cache)
        net = self.target.model
        x = net.embed_tokens(ids)
        for i, (block, state) in enumerate(zip(net.layers, cache)):
            block = getattr(block, "block", block)  # Optional stock dispatch wrapper.
            x = x + attend(block.self_attn, block.input_layernorm(x), state)
            m = block.mlp
            h = block.post_attention_layernorm(x)
            x = x + project(m.down_proj, swiglu(project(m.gate_proj, h), project(m.up_proj, h)))
            if i % 8 == 3:
                mx.async_eval(x)
        return project(self.target.lm_head, net.norm(x))
