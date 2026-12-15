import unittest
from unittest.mock import patch
from types import SimpleNamespace

from larpy.runtime import Runtime
from larpy.mlx_worker import generate_mtp


class MTPTests(unittest.TestCase):
    def test_model_and_weight_guards(self):
        runtime = Runtime(mtp="/nonexistent/larpy/head")
        with self.assertRaisesRegex(ValueError, "Qwen3.5"):
            runtime.verify("llama3.2:3b")
        with self.assertRaisesRegex(ValueError, "Missing MTP"):
            runtime.verify("mlx-community/Qwen3.5-4B-MLX-4bit")

    def test_stream_and_empty_response(self):
        class Detokenizer:
            def add_token(self, token):
                self.last_segment = str(token)

            def finalize(self):
                self.last_segment = ""

        tok = SimpleNamespace(detokenizer=Detokenizer(), eos_token_ids={42})
        mx = SimpleNamespace(reset_peak_memory=lambda: None, get_peak_memory=lambda: 10)
        for tokens in ([], [1], [1, 2]):
            engine = SimpleNamespace(accepted=0, proposed=0, blocks=0,
                                     generate=lambda *args: iter(tokens))
            events = []
            with patch("larpy.mlx_worker.output", lambda **event: events.append(event)):
                generate_mtp(engine, [10], 2, 128, tok, mx, 0)
            self.assertEqual([e["text"] for e in events[:-1]], list(map(str, tokens)))
            self.assertEqual(events[-1]["stats"]["truncated"], len(tokens) == 2)
            self.assertEqual(events[-1]["stats"]["tokens"], len(tokens))
