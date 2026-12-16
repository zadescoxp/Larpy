"""Single-sequence Apple Silicon decoder for the 4-bit MLX Qwen3.5 family.

MLX-LM supplies checkpoint conversion, tokenizer and prompt caches. Speculative
blocks keep a state for each possible acceptance length. Only full attention
layers support a KV trim. Recurrent layers need their accepted state back.
"""
from functools import lru_cache
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import compute_g, normalize_qk
from mlx_lm.models.activations import swiglu

if __package__:
    from .qwen8 import project as small_project
# The isolated desktop worker supplies the same function from its bundled sibling.

# Each SIMD group owns a row of the delta memory. The value heads
# share 16 query/key heads. Compact mode stores only the first checkpoint
# and the FP32 rank-one update coefficients for subsequent tokens.
_delta = mx.fast.metal_kernel(
    name="larpy_delta_checkpoints",
    input_names=["query", "key", "value", "forget", "beta", "initial", "prev_k", "prev_g", "prev_d"],
    output_names=["readout", "history", "changes"],
    source="""
    uint row = thread_position_in_grid.y;
    uint lane = thread_position_in_grid.x;
    uint head = row / 128;
    uint col = lane * 4;
    uint cell = row * 128 + col;
    uint shared = (head / (Heads / 16)) * 128 + col;
    float4 mem = float4(initial[cell], initial[cell+1], initial[cell+2], initial[cell+3]);
    // Replay only accepted updates beyond the first saved state.
    for (uint t=1; t<Accepted; ++t) {
        uint j = t * 2048 + shared;
        float4 k = float4(prev_k[j], prev_k[j+1], prev_k[j+2], prev_k[j+3]);
        mem *= float(prev_g[t*Heads + head]);
        mem += prev_d[t*Heads*128 + row] * k;
    }
    for (uint t=0; t<Steps; t++) {
        uint j = t * 2048 + shared;
        uint i = t * Heads * 128 + row;
        float4 k = float4(key[j], key[j+1], key[j+2], key[j+3]);
        float4 q = float4(query[j], query[j+1], query[j+2], query[j+3]);
        mem *= float(forget[t*Heads + head]);
        float similarity = 0;
        for (int d=0; d<4; ++d) similarity += mem[d] * k[d];
        float change = (float(value[i]) - simd_sum(similarity)) * float(beta[t*Heads + head]);
        mem += change * k;
        float score = 0;
        for (int d=0; d<4; ++d) {
            score += mem[d] * q[d];
            if (!Compact || t == 0) history[t*Heads*16384 + cell + d] = mem[d];
        }
        float sum = simd_sum(score);
        if (Compact && lane == 0) changes[i] = change;
        if (lane == 0) readout[i] = T(sum);
    }
    """,
)


def delta_states(q, k, v, g, beta, state, carry=None):
    steps = q.shape[1]
    heads = v.shape[2]
    if (q.shape != (1, steps, 16, 128) or k.shape != q.shape
            or heads not in (16, 32) or v.shape != (1, steps, heads, 128)
            or g.shape != (1, steps, heads)
            or beta.shape != g.shape or state.shape != (1, heads, 128, 128)
            or state.dtype != mx.float32 or not 1 <= steps <= 8):
        raise ValueError("Unsupported Qwen3.5 delta state or verification width")
    compact = carry is not None
    # Unused arguments alias existing buffers and are compiled out.
    count, pk, pg, pd = carry or (0, k, g, state)
    if carry and (not 1 <= count <= pk.shape[1] or pk.shape != (1, pk.shape[1], 16, 128)
                  or pg.shape != (1, pk.shape[1], heads) or pd.shape != (*pg.shape, 128)
                  or pd.dtype != mx.float32):
        raise ValueError("Invalid compact delta checkpoint")
    out, history, changes = _delta(
        inputs=[q, k, v, g, beta, state, pk, pg, pd],
        template=[("Steps", steps), ("Heads", heads), ("T", v.dtype),
                  ("Compact", compact), ("Accepted", count)],
        grid=(32, heads*128, 1), threadgroup=(32, 8 if compact else 4, 1),
        output_shapes=[v.shape, (1 if compact else steps, heads, 128, 128),
                       v.shape if compact else (1,)],
        output_dtypes=[v.dtype, mx.float32, mx.float32])
    return out, (history, k, g, changes) if compact else history


@lru_cache(maxsize=1)
def compact_supported():
    """Check the local Metal compiler's update rounding once per worker."""
    try:
        key = mx.random.key(81)
        q, k, v = mx.split(mx.random.normal((1, 9, 16, 128), key=key).astype(mx.bfloat16), 3, axis=1)
        g = mx.random.uniform(shape=(1, 3, 16), key=key)
        beta = g.astype(mx.bfloat16)
        state = mx.random.normal((1, 16, 128, 128), key=key)
        args = q, k, v, g, beta
        ref, states = delta_states(*args, state)
        out, (base, keys, gates, changes) = delta_states(*args, state, ())
        if not mx.array_equal(ref, out).item():
            return False
        for count in (1, 2, 3):
            y, (first, *_) = delta_states(*args, base, (count, keys, gates, changes))
            expected, history = delta_states(*args, states[count-1:count])
            if not (mx.array_equal(y, expected).item() and mx.array_equal(first, history[:1]).item()):
                return False
        return True
    except RuntimeError:
        return False


def linear(layer, x):
    return layer(x)


def small_attention(a, x, cache, project):
    n, start = x.shape[1], cache.offset
    q, gate = mx.split(project(a.q_proj, x).reshape(1, n, 8, 512), 2, axis=-1)
    k = project(a.k_proj, x).reshape(1, n, 2, 256)
    v = project(a.v_proj, x).reshape(1, n, 2, 256)
    q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=start)
    k = a.rope(a.k_norm(k).transpose(0, 2, 1, 3), offset=start)
    k, v = cache.update_and_fetch(k, v.transpose(0, 2, 1, 3))
    parts = [mx.fast.scaled_dot_product_attention(
        q[:, :, i:i+1], k[:, :, :start+i+1], v[:, :, :start+i+1], scale=a.scale)
        for i in range(n)]
    out = mx.concatenate(parts, axis=2).transpose(0, 2, 1, 3).reshape(1, n, 2048)
    return project(a.o_proj, out * mx.sigmoid(gate.reshape(out.shape)))


_tiny_conv = mx.fast.metal_kernel(
    name="larpy_tiny_conv_silu",
    input_names=["prev", "current", "weight"],
    output_names=["history", "activated"],
    source="""
    uint c = thread_position_in_grid.x;
    T x[6];
    for (int i = 0; i < 3; ++i) {
        x[i] = prev[i*6144+c];
        x[i+3] = current[i*6144+c];
        history[i*6144+c] = x[i];
        history[(i+3)*6144+c] = x[i+3];
    }
    for (int t = 0; t < 3; ++t) {
        float acc = 0;
        for (int j = 0; j < 4; ++j)
            acc += float(x[t+j]) * float(weight[c*4+j]);
        // Preserve the BF16 rounding boundaries of MLX Conv1d and SiLU.
        T a = T(acc);
        auto tail = 1 / (1 + metal::precise::exp(metal::abs(a)));
        activated[t*6144+c] = a * T(a < 0 ? tail : 1-tail);
    }
    """,
)


def tiny_conv(prev, current, weight):
    return _tiny_conv(
        inputs=[prev, current, weight], template=[("T", current.dtype)],
        grid=(6144, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 6, 6144), current.shape], output_dtypes=[current.dtype]*2)


@lru_cache(maxsize=1)
def fused_conv_supported():
    """Compare the local Metal implementation with the MLX primitives."""
    try:
        weight = mx.random.normal((6144, 4, 1), key=mx.random.key(99)).astype(mx.bfloat16)
        x = mx.random.normal((1, 6, 6144), key=mx.random.key(17)).astype(mx.bfloat16)
        history, y = tiny_conv(*mx.split(x, 2, axis=1), weight)
        expected = nn.silu(mx.conv1d(x, weight, groups=6144))
        return mx.array_equal(history, x).item() and mx.array_equal(y, expected).item()
    except RuntimeError:
        return False


def recurrent(attn, x, cache, project=linear, carry=None):
    steps = x.shape[1]
    qkv = project(attn.in_proj_qkv, x)
    if (carry is not None and qkv.shape == (1, 3, 6144) and qkv.dtype == mx.bfloat16
            and attn.conv1d.weight.shape == (6144, 4, 1) and fused_conv_supported()):
        conv, y = tiny_conv(cache[0], qkv, attn.conv1d.weight)
    else:
        conv = mx.concatenate([cache[0], qkv], axis=1)
        y = nn.silu(attn.conv1d(conv))
    q, k, v = mx.split(y, [2048, 4096], axis=-1)
    q, k = normalize_qk(q.reshape(1, steps, 16, 128), k.reshape(1, steps, 16, 128),
                        inv_scale=128**-0.5, eps=1e-6)
    g = compute_g(attn.A_log, project(attn.in_proj_a, x), attn.dt_bias)
    beta = mx.sigmoid(project(attn.in_proj_b, x))
    out, history = delta_states(q, k, v.reshape(1, steps, -1, 128), g, beta, cache[1], carry)
    gated = attn.norm(out, project(attn.in_proj_z, x).reshape(out.shape))
    return project(attn.out_proj, gated.reshape(1, steps, -1)), (cache, conv, history)


class Decoder:
    """One request at a time. Call commit after each verification block."""

    def __init__(self, model, *, compact=False):
        args = model.language_model.args
        dims = (args.hidden_size, args.num_hidden_layers, args.full_attention_interval,
                args.linear_num_key_heads, args.linear_num_value_heads, args.linear_conv_kernel_dim,
                args.linear_key_head_dim, args.linear_value_head_dim, args.vocab_size)
        supported = {(width, layers, 4, 16, heads, 4, 128, 128, 248320)
                     for width, layers, heads in [(1024, 24, 16), (2048, 24, 16), (2560, 32, 32)]}
        if dims not in supported or not args.tie_word_embeddings:
            raise ValueError("Expected Qwen3.5 0.8B, 2B or 4B with tied embeddings")
        self.kernel = linear
        if args.hidden_size != 2560:
            if (args.num_attention_heads, args.num_key_value_heads, args.head_dim) != (8, 2, 256):
                raise ValueError("Unsupported small Qwen3.5 attention layout")
            self.kernel = small_project
        self.model = model
        self.net = model.model
        self.embedding = self.net.embed_tokens
        if getattr(self.embedding, "bits", None) != 4 or self.embedding.group_size != 64:
            raise ValueError("Expected 4-bit MLX weights with group size 64")
        if self.kernel is not linear:
            for _, layer in model.named_modules():
                if isinstance(layer, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
                    if (layer.bits != 4 or layer.group_size != 64 or layer.mode != "affine"
                            or layer.weight.shape[0] % 8 or layer.weight.shape[1] % 64):
                        raise ValueError("Unsupported small Qwen3.5 quantization")
        self.cache = model.make_cache()
        self.carry = {} if compact and args.hidden_size == 1024 and compact_supported() else None
        self.pending = []
        self.width = 0

    def project(self, hidden):
        norm = self.net.norm(hidden)
        if self.kernel is linear:
            return self.embedding.as_linear(norm)
        return self.kernel(self.embedding, norm)

    def forward(self, ids, verify=False, stride=8):
        if self.width:
            raise RuntimeError("Commit the previous block before continuing")
        if not verify and self.carry:
            raise RuntimeError("Compact decoding requires verification after prefill")
        n = ids.shape[1]
        if verify and (not 1 <= n <= 8 or self.cache[0][0] is None):
            raise ValueError("Prefill first, then verify 1 to 8 tokens")
        x = self.embedding(ids)
        mask = "causal" if n > 1 else None
        project = self.kernel if verify else linear
        for index, (block, cache) in enumerate(zip(self.net.layers, self.cache)):
            norm = block.input_layernorm(x)
            if block.is_linear:
                if verify:
                    carry = self.carry.get(id(cache), ()) if self.carry is not None else None
                    residual, checkpoint = recurrent(block.linear_attn, norm, cache, project, carry)
                    self.pending.append(checkpoint)
                else:
                    residual = block.linear_attn(norm, cache=cache)
            elif project is not linear:
                residual = small_attention(block.self_attn, norm, cache, project)
            else:
                residual = block.self_attn(norm, mask=mask, cache=cache)
            x = x + residual
            mlp = block.mlp
            norm = block.post_attention_layernorm(x)
            x = x + project(mlp.down_proj, swiglu(project(mlp.gate_proj, norm), project(mlp.up_proj, norm)))
            # Overlap Metal work with graph construction at full attention boundaries.
            if verify and (index - 3) % stride == 0:
                mx.async_eval(x)
        self.width = n if verify else 0
        return x

    def commit(self, count):
        if not 1 <= count <= self.width:
            raise ValueError("Invalid accepted prefix length")
        for cache, conv, history in self.pending:
            cache[0] = mx.contiguous(conv[:, count:count+3])
            if self.carry is not None:
                cache[1], k, g, changes = history
                self.carry[id(cache)] = (count, k, g, changes) if count > 1 else ()
            else:
                cache[1] = history[count-1:count]
        for cache in self.cache[3::4]:
            cache.trim(self.width - count)
        self.pending.clear()
        self.width = 0


class PredictionHead(nn.Module):
    """One-layer MTP draft model sharing the target's token embeddings."""

    def __init__(self, model, path, *, compact=False):
        from mlx_lm.models.qwen3_5 import DecoderLayer

        super().__init__()
        args = model.language_model.args
        width = args.hidden_size
        self.small = width != 2560
        self.fc = nn.Linear(2 * width, width, bias=False)
        self.layers = [DecoderLayer(args, 3)]
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.pre_fc_norm_embedding = nn.RMSNorm(width, eps=1e-6)
        self.pre_fc_norm_hidden = nn.RMSNorm(width, eps=1e-6)
        weights = mx.load(path, format="safetensors")
        # Upstream Qwen RMSNorm stores a residual relative to one.
        self.load_weights([(k, v + 1 if v.ndim == 1 else v) for k, v in weights.items()])
        # A more precise fusion and attention pass reduces rejected proposals
        # on 0.8B. Keep the larger draft MLP and the target at four bits.
        self.mixed = False
        if width == 1024 and not compact:
            budget = mx.device_info().get("max_recommended_working_set_size", 0)
            # Allow room for both source tensors and the quantized copy.
            self.mixed = budget - mx.get_active_memory() >= sum(v.nbytes for v in weights.values())
        if self.mixed:
            self.fc = self.fc.to_quantized(bits=8, group_size=64)
            nn.quantize(self.layers[0].self_attn, bits=8, group_size=64)
            nn.quantize(self.layers[0].mlp, bits=4, group_size=64)
        else:
            nn.quantize(self, bits=4, group_size=64)
        self.eval()
        mx.eval(self.parameters())

    def __call__(self, hidden, embedded, cache):
        x = self.fc(mx.concatenate([self.pre_fc_norm_embedding(embedded),
                                    self.pre_fc_norm_hidden(hidden)], axis=-1))
        mask = "causal" if x.shape[1] > 1 else None
        result = self.layers[0](x, mask=mask, cache=cache)[:, -1:, :]
        return self.norm(result) if self.small else result


class Speculator:
    def __init__(self, model, head, depth=2, vocab=None):
        if head.small and depth > 3:
            raise ValueError("Small models support at most three drafts")
        if not 1 <= depth <= 7:
            raise ValueError("Draft depth must be between 1 and 7")
        if vocab is None:
            vocab = 32768 if head.small else 65536
        if not 1 <= vocab <= 248320:
            raise ValueError("Invalid draft vocabulary size")
        self.model = model
        self.head = head
        self.depth = depth
        self.vocab = vocab
        self.schedule = None

    def propose(self, hidden, ids, cache, depth):
        embedding = self.model.model.embed_tokens
        if self.head.small:
            hidden = self.model.model.norm(hidden)
        drafts = []
        for _ in range(depth):
            hidden = self.head(hidden, embedding(ids), cache)
            logits = mx.quantized_matmul(
                hidden if self.head.small else self.head.norm(hidden), embedding.weight[:self.vocab],
                embedding.scales[:self.vocab], embedding.biases[:self.vocab],
                bits=4, group_size=64)
            ids = mx.argmax(logits, axis=-1)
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
        # Only this loop guarantees all forwards after prefill are verified.
        engine = Decoder(self.model, compact=self.depth == 2)
        cache = KVCache()
        ids = mx.array([prompt], dtype=mx.uint32)
        # Mirror MLX-LM's final single-token prefill. Fill the draft KV
        # using the next *known* token at each position in the prompt.
        for start in range(0, len(prompt)-1, batch):
            end = min(start + batch, len(prompt)-1)
            h = engine.forward(ids[:, start:end])
            self.head(engine.net.norm(h) if self.head.small else h, engine.embedding(ids[:, start+1:end+1]), cache)
            mx.eval([c.state for c in engine.cache], cache.state)
        hidden = engine.forward(ids[:, -1:])
        first = mx.argmax(engine.project(hidden[:, -1:, :]), axis=-1)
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
                # Overlap the draft GPU pass with building the verifier graph.
                if self.head.small:
                    mx.async_eval(draft)
                inputs = mx.concatenate([inputs, draft], axis=1)
            schedule = self.schedule
            measure = schedule and not schedule.ready and depth == 2
            if measure:
                started = time.perf_counter()
            states = engine.forward(inputs, verify=True, stride=schedule.stride if schedule else 8)
            winners = mx.argmax(engine.project(states), axis=-1)
            mx.eval(inputs, winners)
            if measure:
                schedule.observe(time.perf_counter() - started)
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
