import unittest
from pathlib import Path
from unittest.mock import patch

from larpy.desktop import Bridge, MTP_MODEL
from larpy.runtime import Runtime


class DesktopMTPTests(unittest.TestCase):
    def test_small_models_require_their_own_heads(self):
        from tempfile import TemporaryDirectory
        from larpy.desktop import prediction_head

        with TemporaryDirectory() as folder, patch("larpy.desktop.storage", return_value=Path(folder)):
            (Path(folder) / "mtp.safetensors").touch()
            for size in ("0.8B", "2B"):
                name = MTP_MODEL.replace("4B", size)
                self.assertIsNone(prediction_head(name))
                head = Path(folder) / f"mtp-{size}.safetensors"
                head.touch()
                self.assertEqual(prediction_head(name), head)

    def test_switch_releases_worker(self):
        bridge = Bridge()
        initial = bridge._engine
        head = Path("head.safetensors")
        with patch("larpy.desktop.prediction_head", return_value=head), \
                patch.object(Runtime, "chat", return_value={}):
            bridge.start("chat", MTP_MODEL, [], "Balanced", True)
            self.assertTrue(bridge.poll()[0]["done"])
            self.assertTrue(initial.cancelled.is_set())
            fast = bridge._engine
            self.assertEqual(fast.mlx.mtp, head)
            bridge.start("chat", MTP_MODEL, [], "Balanced", False)
            self.assertTrue(bridge.poll()[0]["done"])
            self.assertTrue(fast.cancelled.is_set())
            self.assertIsNone(bridge._engine.mlx.mtp)

    def test_missing_head_and_incompatible_requests(self):
        bridge = Bridge()
        with patch("larpy.desktop.prediction_head", return_value=None):
            for task, name in [("chat", "wrong"), ("bench", MTP_MODEL), ("chat", MTP_MODEL)]:
                with self.assertRaises(ValueError):
                    bridge.start(task, name, [], "Balanced", True)
        self.assertFalse(bridge._running)

    def test_comparison_is_separate_from_auto(self):
        bridge = Bridge()
        rows = []
        head = Path("head.safetensors")

        def generate(*args):
            rows.append(bridge._engine.mlx.mtp)
            return dict(tokens=128, seconds=2, peak=10, first=.1)

        with patch("larpy.desktop.prediction_head", return_value=head), \
                patch.object(Runtime, "verify", return_value={}), \
                patch.object(Runtime, "_generate", side_effect=generate), \
                patch.object(Runtime, "optimize") as optimize:
            bridge.start("compare", MTP_MODEL, [], "Auto", True)
            events = []
            for _ in range(10):
                events.extend(bridge.poll())
                if events and events[-1].get("done"):
                    break
            optimize.assert_not_called()
        self.assertEqual(rows, [None]*4 + [head]*4)
        self.assertEqual([(e["measured"], e["tps"]) for e in events if "measured" in e],
                         [("MLX", 64), ("Metal MTP", 64)])
