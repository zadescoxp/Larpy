import json
from pathlib import Path
import tempfile
import unittest

from larpy.inventory import scan


class InventoryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.hub = self.root / "hub"
        self.ollama = self.root / "models"

    def models(self):
        return scan(self.ollama, self.hub)

    def test_missing_caches(self):
        self.assertEqual(self.models(), [])

    def test_shards(self):
        folder = self.hub / "models--team--small/snapshots/123"
        folder.mkdir(parents=True)
        index = {"weight_map": {"a": "1.safetensors", "b": "1.safetensors", "c": "2.safetensors"}}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))
        (folder / "1.safetensors").write_bytes(b"abc")
        model, = self.models()
        self.assertEqual((model.name, model.size_bytes, model.status), ("team/small", 3, "incomplete"))
        (folder / "2.safetensors").write_bytes(b"xyz")
        model, = self.models()
        self.assertEqual((model.size_bytes, model.status), (6, "present"))

    def test_ollama(self):
        tags = self.ollama / "manifests/registry.ollama.ai/library/demo"
        tags.mkdir(parents=True)
        blobs = self.ollama / "blobs"
        blobs.mkdir()
        config = b'{"file_type":"Q4_K_M"}'
        (blobs / ("sha256-" + "a"*64)).write_bytes(config)
        weights = blobs / ("sha256-" + "b"*64)
        weights.write_bytes(b"data")
        (tags / "7b").write_text(json.dumps({
            "config": {"digest": "sha256:" + "a"*64, "size": len(config)},
            "layers": [{"digest": "sha256:" + "b"*64, "size": 4}]}))
        (tags / "broken").write_text("invalid")
        model, bad = self.models()
        self.assertEqual((model.name, model.quantization, model.status), ("demo:7b", "Q4_K_M", "present"))
        self.assertEqual(bad.status, "error")
        weights.write_bytes(b"x")
        self.assertEqual(self.models()[0].status, "incomplete")

    def test_index_cannot_reference_outside_paths(self):
        folder = self.hub / "models--team--broken/snapshots/abcd"
        folder.mkdir(parents=True)
        (folder / "model.index.json").write_text('{"weight_map":{"w":"../outside"}}')
        self.assertEqual(self.models()[0].status, "error")

    def test_qwen8_requires_matching_snapshot_and_local_runtime(self):
        from unittest.mock import patch

        folder = self.hub / "models--mlx-community--Qwen3-8B-4bit/snapshots/abc"
        folder.mkdir(parents=True)
        config = dict(model_type="qwen3", num_hidden_layers=36, hidden_size=4096,
                      quantization=dict(bits=4))
        (folder / "config.json").write_text(json.dumps(config))
        for name in ("tokenizer.json", "model.safetensors"):
            (folder / name).write_bytes(b"x")
        with patch("larpy.inventory.interpreter", return_value=Path("python")):
            self.assertFalse(self.models()[0].chat)
            (folder / "tokenizer_config.json").write_text("{}")
            self.assertTrue(self.models()[0].chat)
            with patch("larpy.inventory.interpreter", return_value=None):
                self.assertFalse(self.models()[0].chat)
            config["num_hidden_layers"] = 28
            (folder / "config.json").write_text(json.dumps(config))
            self.assertFalse(self.models()[0].chat)
