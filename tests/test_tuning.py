import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from larpy.tuning import choose, save_profile, recommendation
from larpy.runtime import Runtime


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(measured="Balanced", tps=40, first=.25, size=3000)
        self.low = dict(measured="Low memory", tps=39.6, first=.26, size=2600)

    def test_latency_and_speed_guards(self):
        self.assertEqual(recommendation([self.base,self.low]),"Low memory")
        for override in [dict(first=.5),dict(tps=36),dict(size=None)]:
            self.assertEqual(recommendation([self.base,dict(self.low,**override)]),"Balanced")

    def test_per_model_and_longer_chat(self):
        with tempfile.TemporaryDirectory() as tmp, patch("larpy.tuning.storage",return_value=Path(tmp)):
            save_profile("test/model",[self.base,self.low])
            self.assertEqual(choose("test/model",[dict(content="Hello")]),"Low memory")
            self.assertEqual(choose("other",[]),"Balanced")
            self.assertEqual(choose("test/model",[dict(content="a"*1000)]),"Balanced")

    def test_explicit_profile(self):
        engine = Runtime()
        with patch.object(engine,"verify",return_value=[]), patch.object(engine,"_generate",return_value={}), patch("larpy.runtime.choose") as auto:
            result=engine.chat("mock",[dict(role="user",content="hi")],"Long context",print)
            auto.assert_not_called()
            self.assertEqual(result["profile"],"Long context")
