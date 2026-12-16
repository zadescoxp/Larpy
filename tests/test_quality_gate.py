import copy
import unittest

from benchmarks.experimental.quality_gate import rates, validate, block_budget, verify_tokens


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

    def test_block_budget(self):
        rows = [dict(blocks=10, tokens=21, decode_s=.4)]
        budget = block_budget(rows)
        self.assertEqual(budget["tokens_per_block"], 2)
        self.assertEqual(budget["ms_per_block"], 40)
        self.assertEqual(budget["required_ms_per_block"], 26.67)

    def test_replay_checks_last_token_and_length(self):
        verify_tokens([10, 20], [10, 20])
        with self.assertRaisesRegex(ValueError, "token 2"):
            verify_tokens([10, 20], [10, 21])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_tokens([10, 20], [10])

    def test_sustained_requires_each_unrounded_run(self):
        from benchmarks.experimental.quality_gate import sustained_rates
        rows = self.baseline["runs"]
        rows[-1].update(stream_tps=40.0, decode_s=2.5001)
        result = sustained_rates(rows, 40)
        self.assertGreater(result["decode_tps"], 40)
        self.assertFalse(result["sustained"])
        self.assertEqual(result["runs_at_target"], 2)
        rows[-1]["decode_s"] = 2.5
        self.assertTrue(sustained_rates(rows, 40)["sustained"])
