import copy
import unittest

from benchmarks.experimental.quality_gate import rates, validate


class QualityGateTest(unittest.TestCase):
    def setUp(self):
        self.baseline = dict(model="m", prompts=["test"], runs=[
            dict(mode="mtp", trial=i, prompt=0, tokens=101, sha256="same",
                 decode_s=s, wall_s=s+.5, stream_tps=100/s)
            for i, s in enumerate([1, 1, 4], 1)])
        self.sample = copy.deepcopy(self.baseline)

    def test_stalls_count_even_when_median_passes(self):
        result = rates(validate(self.baseline, self.sample))
        self.assertEqual(result["median_tps"], 100)
        self.assertEqual(result["decode_tps"], 50)
        self.assertEqual(result["runs_at_75"], 2)

    def test_output_change_fails(self):
        for key, value in [("tokens", 10), ("sha256", "different")]:
            copy_run = copy.deepcopy(self.sample)
            copy_run["runs"][0][key] = value
            with self.assertRaisesRegex(ValueError, "Output changed"):
                validate(self.baseline, copy_run)

    def test_missing_or_duplicate_fails(self):
        self.sample["runs"].pop()
        with self.assertRaises(ValueError):
            validate(self.baseline, self.sample)
        self.sample["runs"].append(self.sample["runs"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate(self.baseline, self.sample)
