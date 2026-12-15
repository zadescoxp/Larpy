"""Single-sequence Apple Silicon decoder for the 4-bit MLX Qwen3.5 4B checkpoint.

MLX-LM supplies checkpoint conversion, tokenizer and prompt caches. MLX rounds
differently at widths 1, 2 to 3 and 4+, so its batched logits drift from
single-token decoding. The kernels here repeat the single-token arithmetic for
every position in a block. Verified tokens match plain greedy MLX bit for bit.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import compute_g, normalize_qk
from mlx_lm.models.activations import swiglu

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
    """Apply a 4-bit layer to each position exactly as MLX does one at a time."""
    n = x.shape[1]
    if n == 1:
        return mx.quantized_matmul(x, layer.weight, layer.scales, layer.biases,
                                   group_size=64, bits=4)
    if n > 4:  # Wider kernels run out of registers and lose more than they save.
        return mx.concatenate([project(layer, x[:, i:i+3]) for i in range(0, n, 3)], axis=1)
    rows = layer.weight.shape[0]
    return _rows(inputs=[layer.weight, layer.scales, layer.biases, x[0]],
                 template=[("M", n), ("T", x.dtype)],
                 grid=(128, rows // 8, 1), threadgroup=(128, 1, 1),
                 output_shapes=[(1, n, rows)], output_dtypes=[x.dtype])[0]


# Four lanes own a row of the delta memory. The 32 value heads share 16
# query/key heads. Saving the 2 MiB memory after each proposed token would cost
# more than the recurrence itself. Replay the tokens accepted from the previous
# block first, save that state, then run the new tokens in registers only.
_replay = mx.fast.metal_kernel(
    name="larpy_delta_replay",
    input_names=["q0", "k0", "v0", "g0", "b0", "keep",
                 "q1", "k1", "v1", "g1", "b1", "initial"],
    output_names=["readout", "state"],
    source="""
    uint lane = thread_index_in_simdgroup;
    uint sub = lane & 3;
    uint row = thread_position_in_grid.y * 8 + lane / 4;
    uint head = row / 128;
    uint cell = row * 128 + sub * 32;
    uint shared = (head / 2) * 128 + sub * 32;
    float mem[32];
    for (int d=0; d<32; ++d) mem[d] = initial[cell+d];
    int kept = keep, total = kept + int(q1_shape[1]);
    if (kept == 0) for (int d=0; d<32; ++d) state[cell+d] = mem[d];
    for (int step=0; step<total; step++) {
        bool old = step < kept;
        int t = old ? step : step - kept;
        const device T* k = (old ? k0 : k1) + t*2048 + shared;
        float g = (old ? g0 : g1)[t*32 + head];
        float part[8];
        for (int a=0; a<8; ++a) {
            float acc = 0;
            for (int b=0; b<4; ++b) {
                mem[4*a+b] *= g;
                acc += mem[4*a+b] * float(k[4*a+b]);
            }
            part[a] = acc;
        }
        float sim = ((part[0]+part[1])+(part[2]+part[3])) + ((part[4]+part[5])+(part[6]+part[7]));
        sim += simd_shuffle_xor(sim, 1);
        sim += simd_shuffle_xor(sim, 2);
        float change = (float((old ? v0 : v1)[t*4096 + row]) - sim) * float((old ? b0 : b1)[t*32 + head]);
        if (old) {
            for (int d=0; d<32; ++d) mem[d] += float(k[d]) * change;
            if (step == kept-1) for (int d=0; d<32; ++d) state[cell+d] = mem[d];
        } else {
            const device T* q = q1 + t*2048 + shared;
            for (int a=0; a<8; ++a) {
                float acc = 0;
                for (int b=0; b<4; ++b) {
                    int d = 4*a+b;
                    mem[d] += float(k[d]) * change;
                    acc += mem[d] * float(q[d]);
                }
                part[a] = acc;
            }
            float out = ((part[0]+part[1])+(part[2]+part[3])) + ((part[4]+part[5])+(part[6]+part[7]));
            out += simd_shuffle_xor(out, 1);
            out += simd_shuffle_xor(out, 2);
            if (sub == 0) readout[t*4096 + row] = T(out);
        }
    }
    """,
)


def delta_replay(accepted, keep, block, state):
    """Return readouts for block and the state after keep accepted tokens."""
    for q, k, v, g, beta in (accepted, block):
        steps = q.shape[1]
        if (q.shape != (1, steps, 16, 128) or k.shape != q.shape
                or v.shape != (1, steps, 32, 128) or g.shape != (1, steps, 32)
                or beta.shape != g.shape or g.dtype != mx.float32
                or not 1 <= steps <= 8):
            raise ValueError("Unsupported Qwen3.5 delta inputs or verification width")
    if (state.shape != (1, 32, 128, 128) or state.dtype != mx.float32
            or not 0 <= keep <= accepted[0].shape[1]):
        raise ValueError("Unsupported Qwen3.5 delta state or accepted length")
    v = block[2]
    return _replay(inputs=[*accepted, keep, *block, state], template=[("T", v.dtype)],
                   grid=(32, 512, 1), threadgroup=(32, 1, 1),
                   output_shapes=[v.shape, state.shape],
                   output_dtypes=[v.dtype, mx.float32])


class Recurrent:
    """DeltaNet state, up to one block behind the accepted tokens."""

    def __init__(self, cache):
        self.conv, self.state = cache[0], cache[1]
        dtype = self.conv.dtype
        self.block = [mx.zeros((1, 1, heads, 128), dtype=dtype) for heads in (16, 16, 32)]
        self.block += [mx.zeros((1, 1, 32)), mx.zeros((1, 1, 32), dtype=dtype)]
        self.keep = 0

    def __call__(self, attn, x):
        n = x.shape[1]
        conv = mx.concatenate([self.conv, project(attn.in_proj_qkv, x)], axis=1)
        q, k, v = mx.split(nn.silu(attn.conv1d(conv)), [2048, 4096], axis=-1)
        q, k = normalize_qk(q.reshape(1, n, 16, 128), k.reshape(1, n, 16, 128),
                            inv_scale=128**-0.5, eps=1e-6)
        block = [q, k, v.reshape(1, n, 32, 128),
                 compute_g(attn.A_log, project(attn.in_proj_a, x), attn.dt_bias),
                 mx.sigmoid(project(attn.in_proj_b, x))]
        out, self.state = delta_replay(self.block, self.keep, block, self.state)
        self.conv, self.block = conv, block
        out = attn.norm(out, project(attn.in_proj_z, x).reshape(out.shape))
        return project(attn.out_proj, out.reshape(1, n, 4096))

    def commit(self, count):
        self.conv = self.conv[:, count:count+3]
        self.keep = count


def attend(attn, x, cache):
    """Full attention, one query at a time over the prefix it would have seen."""
    n, start = x.shape[1], cache.offset
    q, gate = mx.split(project(attn.q_proj, x).reshape(1, n, 16, 512), 2, axis=-1)
    k = project(attn.k_proj, x).reshape(1, n, 4, 256)
    v = project(attn.v_proj, x).reshape(1, n, 4, 256).transpose(0, 2, 1, 3)
    q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=start)
    k = attn.rope(attn.k_norm(k).transpose(0, 2, 1, 3), offset=start)
    k, v = cache.update_and_fetch(k, v)
    out = mx.concatenate([
        mx.fast.scaled_dot_product_attention(
            q[:, :, i:i+1], k[:, :, :start+i+1], v[:, :, :start+i+1], scale=attn.scale)
        for i in range(n)], axis=2)
    out = out.transpose(0, 2, 1, 3).reshape(1, n, 4096)
    return project(attn.o_proj, out * mx.sigmoid(gate.reshape(1, n, 4096)))


class Decoder:
    """One request at a time. Call commit after each verification block."""

    def __init__(self, model):
        args = model.language_model.args
        dims = (args.hidden_size, args.num_hidden_layers, args.full_attention_interval,
                args.linear_num_key_heads, args.linear_num_value_heads, args.linear_conv_kernel_dim,
                args.linear_key_head_dim, args.linear_value_head_dim, args.vocab_size)
        if dims != (2560, 32, 4, 16, 32, 4, 128, 128, 248320) or not args.tie_word_embeddings:
            raise ValueError("Expected Qwen3.5 4B with tied embeddings")
        self.model = model
        self.net = model.model
        self.embedding = self.net.embed_tokens
        if getattr(self.embedding, "bits", None) != 4 or self.embedding.group_size != 64:
            raise ValueError("Expected 4-bit MLX weights with group size 64")
        self.cache = model.make_cache()
        self.recurrent = None
        self.width = 0

    def logits(self, hidden):
        """Score the whole vocabulary from hidden states after the final norm."""
        return project(self.embedding, hidden)

    def prefill(self, ids):
        """Run prompt tokens through the standard MLX layers."""
        if self.recurrent:
            raise RuntimeError("Create a new decoder for another prompt")
        x = self.embedding(ids)
        mask = "causal" if ids.shape[1] > 1 else None
        for block, cache in zip(self.net.layers, self.cache):
            x = block(x, mask=None if block.is_linear else mask, cache=cache)
        return self.net.norm(x)

    def verify(self, ids):
        """Return normed hidden states for each token. Call commit afterwards."""
        if self.width:
            raise RuntimeError("Commit the previous block before continuing")
        if not 1 <= ids.shape[1] <= 8 or self.cache[0][0] is None:
            raise ValueError("Prefill first, then verify 1 to 8 tokens")
        if self.recurrent is None:
            self.recurrent = {i: Recurrent(c) for i, c in enumerate(self.cache) if i % 4 != 3}
        x = self.embedding(ids)
        for index, block in enumerate(self.net.layers):
            norm = block.input_layernorm(x)
            if block.is_linear:
                x = x + self.recurrent[index](block.linear_attn, norm)
            else:
                x = x + attend(block.self_attn, norm, self.cache[index])
            mlp = block.mlp
            norm = block.post_attention_layernorm(x)
            x = x + project(mlp.down_proj, swiglu(project(mlp.gate_proj, norm),
                                                  project(mlp.up_proj, norm)))
            # Overlap Metal work with graph construction at full attention boundaries.
            if index % 8 == 3:
                mx.async_eval(x)
        self.width = ids.shape[1]
        return self.net.norm(x)

    def commit(self, count):
        """Keep the first count tokens of the last block and discard the rest."""
        if not 1 <= count <= self.width:
            raise ValueError("Invalid accepted prefix length")
        for layer in self.recurrent.values():
            layer.commit(count)
        for cache in self.cache[3::4]:
            cache.trim(self.width - count)
        self.width = 0


class PredictionHead(nn.Module):
    """One-layer MTP draft model sharing the target's token embeddings.

    It expects hidden states after the final norm, from the target or itself.
    Unnormed states run without an error but the second draft matches less often.
    """

    def __init__(self, model, path):
        from mlx_lm.models.qwen3_5 import DecoderLayer

        super().__init__()
        args = model.language_model.args
        self.fc = nn.Linear(5120, 2560, bias=False)
        self.layers = [DecoderLayer(args, 3)]
        self.norm = nn.RMSNorm(2560, eps=1e-6)
        self.pre_fc_norm_embedding = nn.RMSNorm(2560, eps=1e-6)
        self.pre_fc_norm_hidden = nn.RMSNorm(2560, eps=1e-6)
        weights = mx.load(path, format="safetensors")
        # Upstream Qwen RMSNorm stores a residual relative to one.
        self.load_weights([(k, v + 1 if v.ndim == 1 else v) for k, v in weights.items()])
        nn.quantize(self, bits=4, group_size=64)
        self.eval()
        mx.eval(self.parameters())

    def __call__(self, hidden, embedded, cache):
        x = self.fc(mx.concatenate([self.pre_fc_norm_embedding(embedded),
                                    self.pre_fc_norm_hidden(hidden)], axis=-1))
        mask = "causal" if x.shape[1] > 1 else None
        return self.norm(self.layers[0](x, mask=mask, cache=cache)[:, -1:, :])


# The best candidate from each stride of the vocabulary. Frequent tokens have
# nearby ids, so strides rarely put two strong candidates in the same bucket.
_buckets = mx.fast.metal_kernel(
    name="larpy_bucket_argmax",
    input_names=["scores"],
    output_names=["best"],
    source="""
    uint lane = thread_position_in_grid.x, bucket = thread_position_in_grid.y;
    float top = -INFINITY;
    uint at = bucket;
    for (uint i=lane*Buckets+bucket; i<scores_shape[0]; i+=32*Buckets)
        if (float(scores[i]) > top) { top = scores[i]; at = i; }
    uint id = simd_min(top == simd_max(top) ? at : uint(-1));
    if (lane == 0) best[bucket] = id;
    """,
)


class Sketch:
    """Cheap draft scoring. Shortlist in a small subspace, then score exactly.

    This only picks guesses. The target model still checks its full vocabulary.
    """

    def __init__(self, embedding, basis, vocab=131072, buckets=1024):
        if basis.ndim != 2 or basis.shape[0] != 2560 or basis.shape[1] % 64:
            raise ValueError("Unsupported draft basis")
        self.embedding = embedding
        self.basis = basis.astype(mx.bfloat16)
        self.buckets = buckets
        parts = []
        for i in range(0, vocab, 16384):  # Dequantizing it all would need 1.3 GB.
            rows = slice(i, min(i + 16384, vocab))
            full = mx.dequantize(embedding.weight[rows], embedding.scales[rows],
                                 embedding.biases[rows], group_size=64, bits=4)
            parts.append((full.astype(mx.float32) @ basis).astype(mx.bfloat16))
            mx.eval(parts[-1])
        self.table = mx.quantize(mx.concatenate(parts), group_size=64, bits=4)
        mx.eval(self.table, self.basis)

    def __call__(self, hidden):
        rough = mx.quantized_matmul(hidden @ self.basis, *self.table, group_size=64, bits=4)
        ids = _buckets(inputs=[rough.reshape(-1)], template=[("Buckets", self.buckets)],
                       grid=(32, self.buckets, 1), threadgroup=(32, 1, 1),
                       output_shapes=[(self.buckets,)], output_dtypes=[mx.uint32])[0]
        e = self.embedding
        scores = mx.quantized_matmul(hidden, e.weight[ids], e.scales[ids], e.biases[ids],
                                     group_size=64, bits=4)
        return ids[mx.argmax(scores, axis=-1)]


def load_basis(path):
    """Find the optional basis written by scripts/fit_draft_basis.py beside the head."""
    from pathlib import Path

    path = Path(path).with_name("draft-basis.safetensors")
    return mx.load(str(path), format="safetensors")["basis"] if path.is_file() else None


class Speculator:
    def __init__(self, model, head, depth=2, vocab=65536, basis=None):
        if not 1 <= depth <= 7:
            raise ValueError("Draft depth must be between 1 and 7")
        if not 1 <= vocab <= 248320:
            raise ValueError("Invalid draft vocabulary size")
        self.model = model
        self.head = head
        self.depth = depth
        self.vocab = vocab
        self.sketch = None if basis is None else Sketch(model.model.embed_tokens, basis)

    def pick(self, hidden):
        if self.sketch:
            return self.sketch(hidden)
        table = self.model.model.embed_tokens
        return mx.argmax(mx.quantized_matmul(
            hidden, table.weight[:self.vocab], table.scales[:self.vocab],
            table.biases[:self.vocab], bits=4, group_size=64), axis=-1)

    def propose(self, hidden, ids, cache, depth):
        embedding = self.model.model.embed_tokens
        drafts = []
        for _ in range(depth):
            hidden = self.head(hidden, embedding(ids), cache)
            ids = self.pick(hidden)
            drafts.append(ids)
        # Only the first pass used verified hidden states. Refill the rest
        # from the target next round, even when the guessed tokens matched.
        cache.trim(depth - 1)
        return mx.concatenate(drafts, axis=1)

    def generate(self, prompt, limit, stops, batch=512):
        from mlx_lm.models.cache import KVCache

        if not prompt or limit < 1 or batch < 1:
            raise ValueError("Expected a prompt and positive token limits")
        self.accepted = self.proposed = self.blocks = 0
        engine = Decoder(self.model)
        cache = KVCache()
        ids = mx.array([prompt], dtype=mx.uint32)
        # Mirror MLX-LM's final single-token prefill. Fill the draft KV
        # using the next *known* token at each position in the prompt.
        for start in range(0, len(prompt)-1, batch):
            end = min(start + batch, len(prompt)-1)
            h = engine.prefill(ids[:, start:end])
            self.head(h, engine.embedding(ids[:, start+1:end+1]), cache)
            mx.eval([c.state for c in engine.cache], cache.state)
        hidden = engine.prefill(ids[:, -1:])
        first = mx.argmax(engine.logits(hidden), axis=-1)
        token = first.item()
        if token in stops:
            return
        yield token
        remaining = limit - 1
        shifted = first
        while remaining:
            depth = min(remaining - 1, self.depth)
            inputs = shifted[:, -1:]
            if depth:
                draft = self.propose(hidden, shifted, cache, depth)
                inputs = mx.concatenate([inputs, draft], axis=1)
            mx.async_eval(inputs)
            states = engine.verify(inputs)
            winners = mx.argmax(engine.logits(states), axis=-1)
            mx.eval(inputs, winners)
            proposed = inputs.tolist()[0][1:]
            verified = winners.tolist()[0]
            count = 1
            for guess, actual in zip(proposed, verified):
                if guess != actual:
                    break
                count += 1
            engine.commit(count)
            self.blocks += 1
            self.accepted += count - 1
            self.proposed += depth
            remaining -= count
            for token in verified[:count]:
                if token in stops:
                    return
                yield token
            hidden = states[:, :count]
            shifted = winners[:, :count]
