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

    def test_qwen8_keeps_stock_dispatch_unless_clear_win(self):
        from larpy.mlx_worker import Qwen8Schedule

        for gain, winner in [(.02, 0), (.1, 6)]:
            schedule = Qwen8Schedule({})
            for _ in range(96):
                schedule.observe(1 - gain if schedule.stride == 6 else 1)
            self.assertTrue(schedule.ready)
            self.assertEqual(schedule.stride, winner)
            self.assertEqual([len(v) for v in schedule.samples.values()], [24]*3)
            self.assertFalse(schedule.dispatch(6, 512))
            self.assertFalse(schedule.dispatch(36, 1))
            self.assertEqual(bool(schedule.dispatch(6, 1)), bool(winner))

    def test_qwen8_excludes_prompt_and_final_flush(self):
        from larpy.mlx_worker import Qwen8Schedule
        from types import SimpleNamespace
        schedule = Qwen8Schedule({})
        parts = [SimpleNamespace(finish_reason=r) for r in [None, None, None, "stop"]]
        for _ in range(2):
            self.assertEqual(list(schedule.stream(parts)), parts)
        self.assertEqual(schedule.count, 4)

    def test_qwen8_rewinds_all_layers_without_copy(self):
        from larpy.mlx_worker import retain_history

        class Layer:
            def __init__(self, offset):
                self.offset = offset

            def is_trimmable(self):
                return True

            def trim(self, n):
                self.offset -= n

        previous = {}
        layers = [Layer(5), Layer(1)]
        retain_history(previous, [1, 2], layers)
        self.assertEqual(previous, {})
        self.assertEqual(layers[0].offset, 5)
        layers[1].offset = 5
        retain_history(previous, [1, 2], layers)
        self.assertIs(previous["cache"], layers)
        self.assertEqual([layer.offset for layer in layers], [2, 2])

    def test_pressure_warning_exits_isolated_worker(self):
        from unittest.mock import patch
        from larpy.mlx_worker import check_pressure

        def read_level(name, level, *args):
            level._obj.value = 2
            return 0

        with patch("ctypes.CDLL") as library, patch("larpy.mlx_worker.output") as output:
            library.return_value.sysctlbyname.side_effect = read_level
            with self.assertRaises(SystemExit):
                check_pressure()
            self.assertIn("Memory pressure", output.call_args.kwargs["error"])
