"""Exactness checks for the 0.8B verification kernels. No downloads needed."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "requires MLX-LM")
class TinyMetalTests(unittest.TestCase):
    def test_rollback_and_replay(self):
        from larpy.qwen35 import mx, delta_states

        def sample(width):
            q, k, v = [mx.random.normal((1, width, 16, 128)).astype(mx.bfloat16)
                       for _ in range(3)]
            g = mx.random.uniform(shape=(1, width, 16))
            return q, k, v, g, mx.random.uniform(shape=g.shape).astype(mx.bfloat16)

        mx.random.seed(17)
        for width in (1, 2, 3, 4):
            a, b = sample(width), sample(3)
            state = mx.random.normal((1, 16, 128, 128))
            ref, hist = delta_states(*a, state)
            out, (base, k, g, d) = delta_states(*a, state, ())
            self.assertTrue(mx.array_equal(ref, out).item())
            self.assertTrue(mx.array_equal(hist[:1], base).item())
            for count in range(1, width+1):
                with self.subTest(width=width, accepted=count):
                    expected, full = delta_states(*b, hist[count-1:count])
                    y, (first, *_) = delta_states(*b, base, (count, k, g, d))
                    self.assertTrue(mx.array_equal(expected, y).item())
                    self.assertTrue(mx.array_equal(full[:1], first).item())
            with self.assertRaises(ValueError):
                delta_states(*b, base, (width+1, k, g, d))

    def test_fused_conv(self):
        from larpy.qwen35 import mx, nn, tiny_conv

        for scale in (0.1, 1, 6):
            weight = mx.random.normal((6144, 4, 1)).astype(mx.bfloat16)
            x = (scale * mx.random.normal((1, 6, 6144))).astype(mx.bfloat16)
            history, out = tiny_conv(*mx.split(x, 2, axis=1), weight)
            ref = nn.silu(mx.conv1d(x, weight, groups=6144))
            self.assertTrue(mx.array_equal(x, history).item())
            self.assertTrue(mx.array_equal(out, ref).item())
