"""Test draft precision selection on Apple Silicon without model downloads."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "requires MLX-LM")
class TinyHeadTests(unittest.TestCase):
    def test_precision_by_width_and_memory(self):
        from types import SimpleNamespace
        from larpy.qwen35 import PredictionHead, mx, nn

        class Layer(nn.Module):
            def __init__(self, args, index):
                super().__init__()
                self.self_attn = nn.Sequential(nn.Linear(64, 64))
                self.mlp = nn.Sequential(nn.Linear(64, 64))

        cases = [
            (1024, False, 8 << 30, 8),
            (1024, True, 8 << 30, 4),
            (1024, False, 0, 4),
            (2048, False, 8 << 30, 4),
            (2560, False, 8 << 30, 4),
        ]
        for width, compact, budget, expected in cases:
            model = SimpleNamespace(language_model=SimpleNamespace(args=SimpleNamespace(hidden_size=width)))
            with self.subTest(width=width, compact=compact, budget=budget), \
                    patch("mlx_lm.models.qwen3_5.DecoderLayer", Layer), \
                    patch.object(mx, "load", return_value={}), \
                    patch.object(nn.Module, "load_weights"), \
                    patch.object(mx, "device_info", return_value={"max_recommended_working_set_size": budget}):
                head = PredictionHead(model, "unused", compact=compact)
                self.assertEqual(head.fc.bits, expected)
                self.assertEqual(head.layers[0].self_attn.layers[0].bits, expected)
                self.assertEqual(head.layers[0].mlp.layers[0].bits, 4)
