"""Regression coverage for timestamp defects seen in O'Doherty broadband files."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ndsp.clocks import ClockDataError, SampleClock, inspect_clock
from ndsp.recordings import _lower_bound


class ClockTests(unittest.TestCase):
    def test_gap_and_isolated_zero_across_scan_chunks(self):
        valid = 20.0 + np.arange(60, dtype=float) / 1000
        valid[35:] += 0.125
        stored = valid.copy()
        stored[[8, 23]] = 0.0
        audit = inspect_clock(stored, chunk=8)
        self.assertEqual([i for i, value in audit.repairs], [8, 23])
        self.assertEqual(audit.breaks, ((valid[34], valid[35]),))
        clock = SampleClock(stored, audit)
        np.testing.assert_allclose(clock[4:37], valid[4:37], atol=1e-12, rtol=0)
        self.assertEqual(_lower_bound(clock, valid[8] - 0.0001), 8)
        self.assertEqual(stored[8], 0.0)
        plan = audit.interval(valid[20], valid[-1])
        self.assertEqual(plan["selected_s"], (valid[35], valid[-1]))
        self.assertEqual(audit.interval(valid[2], valid[12])["selected_s"], (valid[2], valid[12]))
        with self.assertRaises(ClockDataError):
            audit.interval(valid[34] + 0.001, valid[35] - 0.001)

    def test_clock_reset_is_reported(self):
        t = 30.0 + np.arange(32) / 1000
        t[14:16] = 0
        with self.assertRaises(ClockDataError):
            inspect_clock(t, chunk=8)
