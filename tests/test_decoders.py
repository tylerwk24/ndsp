from unittest import TestCase

import numpy as np
import pandas as pd
from test_pipeline import small

from ndsp.decoders.kalman import score_stream
from ndsp.decoders.ridge import bounded_inputs
from ndsp.statistics import summarize


class RevisionTests(TestCase):
    def test_training_bounds(self):
        train = np.arange(36.0).reshape(18, 2)
        test = train.copy()
        test[-1, 0] = 1e9
        cfg = small()
        safe, bounds, stats = bounded_inputs([train, train, test], cfg)
        self.assertTrue(np.array_equal(safe[0], train))
        self.assertEqual(safe[-1][-1, 0], bounds[1][0])
        self.assertGreater(stats["test_clipped_frames"], 0)
        self.assertEqual(stats["train_clip_fraction"], 0)
        targets = [train[4:]] * 3
        row, pred = score_stream(np.vstack([train, train, test]), [18] * 3, targets, cfg, 0.05)
        self.assertTrue(np.isfinite(row["test_r2"]))
        self.assertLess(abs(pred).max(), 500)

    def test_paired(self):
        frame = pd.DataFrame(
            {
                "session": ["a_20200101_1", "a_20200101_2", "a_20200102_1"],
                "decoder": "Ridge",
                "method": "Raw",
                "reference": "Raw",
                "test_r2": [-0.5, 0.2, 0.4],
                "delta_r2": 0.0,
                "delta_from_raw": 0.0,
            }
        )
        result = summarize(
            frame, frame.assign(decoder="LSTM"), repetitions=100, flagged=[frame.session.iloc[0]]
        ).set_index("scope")
        self.assertEqual(result.loc["all", "dates"], 2)
        self.assertEqual(result.loc["all", "passes"], 3)
        self.assertEqual(result.loc["omit_original_failures", "n"], 2)
        self.assertEqual(result.loc["nonnegative_raw", "median_r2_high"], 0.4)
