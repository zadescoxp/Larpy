import unittest
from pathlib import Path
from unittest.mock import patch

from larpy.desktop import Bridge, MTP_MODEL
from larpy.runtime import Runtime


class DesktopMTPTests(unittest.TestCase):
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
