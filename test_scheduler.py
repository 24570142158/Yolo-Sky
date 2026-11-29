"""Deterministic scheduling regressions. No screen capture or accelerator required."""
from concurrent.futures import Future
import unittest
from scheduler import FrameScheduler


class Model:
    def predict(self, frame, conf):
        return frame


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.s = FrameScheduler(Model(), Model, 10, 6, .25)
        self.addCleanup(self.s.close)

    def test_fast_cpu_never_loads_gpu(self):
        s = self.s
        s.jobs['CPU'] = None
        s.cpu_samples, s.cpu_time = 100, .08
        for i in range(100):
            self.assertIsNone(s.lane(i*.1))
        self.assertIsNone(s.loading)

    def test_cpu_priority_and_gpu_cap(self):
        s = self.s
        s.cpu_samples, s.cpu_time, s.credit = 10, .17, 2
        self.assertEqual(s.lane(10), 'CPU')
        s.jobs['CPU'] = None
        self.assertEqual(s.lane(10), 'GPU')
        s.gpu = Model()
        s.submit('GPU', [1], 10)
        s.jobs.pop('CPU')
        s.jobs['GPU'][0].result()
        s.poll(10.04)
        s.jobs['CPU'] = None
        self.assertIsNone(s.lane(10.1))
        self.assertEqual(s.lane(10.2), 'GPU')

    def test_out_of_order_and_focus_reset(self):
        s = self.s
        f = Future()
        first = [10, 'CPU', None, False]
        s.jobs['CPU'] = f, s.epoch, 10, first
        s.pending.extend([first, [10.02, 'GPU', [2], True]])
        self.assertIsNone(s.take(10.12))
        f.set_result([1]); s.poll(10.14)
        self.assertEqual(s.take(10.14)[0], [1])
        self.assertEqual(s.take(10.19)[0], [2])
        s.submit('CPU', [3], 11)
        s.reset(); s.jobs['CPU'][0].result(); s.poll(11.1)
        self.assertIsNone(s.take(11.1))


if __name__ == '__main__':
    unittest.main()
