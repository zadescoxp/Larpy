import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from larpy.desktop import Bridge
from larpy.runtime import Runtime, metrics


class RuntimeTest(unittest.TestCase):
    def test_metrics(self):
        stats = metrics(dict(eval_count=64, eval_duration=2_000_000_000,
                             prompt_eval_count=6, prompt_eval_duration=50_000_000), .12)
        self.assertEqual(stats["tps"], 32)
        self.assertEqual(stats["prefill"], 120)
        self.assertIsNone(metrics(dict(eval_count=20, eval_duration=0), None)["tps"])

    def test_no_download_or_cloud(self):
        engine = Runtime()
        with patch("larpy.runtime.scan", return_value=[SimpleNamespace(name="here", chat=True)]), \
             patch.object(engine, "_local_models", return_value=[dict(name="here", remote_host="remote")]) as tags:
            with self.assertRaises(ValueError):
                engine.verify("missing")
            tags.assert_not_called()
            with self.assertRaises(ValueError):
                engine.verify("here")

    def test_benchmark_excludes_warmup(self):
        engine = Runtime()
        events = []
        with patch.object(engine, "verify", return_value=[]), \
             patch.object(engine, "_get", return_value=dict(models=[])), \
             patch.object(engine, "_generate", side_effect=[dict(tps=t, first=.2) for t in
                         [99, 12, 10, 20, 88, 11, 22, 13]]) as generate:
            result = engine.benchmark("demo", events.append)
        self.assertEqual(generate.call_count, 8)
        self.assertEqual(len(result["Balanced"]), 3)
        self.assertEqual([e["tps"] for e in events if "measured" in e], [12, 13])

    def test_stop_and_resume(self):
        bridge = Bridge()
        def wait(*args):
            bridge._engine.cancelled.wait(timeout=1)
            return {}
        with patch.object(bridge._engine, "chat", side_effect=wait):
            bridge.start("chat", "local", [], "Balanced")
            with self.assertRaises(RuntimeError):
                bridge.start("chat", "local", [], "Balanced")
            bridge.stop()
            self.assertTrue(bridge.poll()[-1]["stopped"])
        with patch.object(bridge._engine, "chat", return_value={"tokens": 6}):
            bridge.start("chat", "local", [], "Balanced")
            self.assertEqual(bridge.poll()[-1]["stats"]["tokens"], 6)

    def test_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = dict(sessions=[dict(title="🐈 नमस्ते")])
            Bridge(path).save(state)
            with patch("larpy.desktop.scan",return_value=[]):
                self.assertEqual(Bridge(path).load()["state"], state)
