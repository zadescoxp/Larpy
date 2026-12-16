import unittest

from larpy.mlx_worker import MetalSchedule


class MetalTests(unittest.TestCase):
    def test_device_limits(self):
        for ram, expected in [(8, 32), (16, 64), (24, 96), (32, 128), (128, 256)]:
            s = MetalSchedule(dict(memory_size=ram << 30))
            self.assertEqual(s.cache_mib, expected)
        s = MetalSchedule(dict(memory_size=32 << 30, max_recommended_working_set_size=6 << 30))
        self.assertEqual(s.cache_mib, 48)

    def test_measured_winner_and_noisy_tie(self):
        for winner, gain, expected in [(4, .12, 4), (16, .05, 16), (16, .02, 8)]:
            s = MetalSchedule({})
            for i in range(72):
                self.assertFalse(s.ready)
                duration = 1 - gain if s.stride == winner else 1
                s.observe(9 if i % 17 == 0 else duration)
            self.assertTrue(s.ready)
            self.assertEqual(s.stride, expected)
            self.assertEqual([len(v) for v in s.samples.values()], [20]*3)
            old = s.stats()
            s.observe(5)
            self.assertEqual(s.stats(), old)
