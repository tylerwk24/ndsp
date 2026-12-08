"""Tiny generated recordings only. No study data, downloads or GPU required."""

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ndsp.cache import run_cached
from ndsp.experiments import inventory
from ndsp.pipeline import conditions, focused, select_sessions


def miniature(root):
    t = np.arange(24001) / 12000
    rng = np.random.default_rng(6)
    with h5py.File(root / "tiny.nwb", "w") as f:
        b = f.create_group("acquisition/timeseries/broadband")
        b["timestamps"] = t
        b["data"] = rng.integers(-100, 100, (len(t), 2), dtype="i2")
        b["data"].attrs["conversion"] = 1e-6
        b["electrode_names"] = [b"M1 1", b"M1 2"]
    with h5py.File(root / "tiny.mat", "w") as f:
        f["t"] = t[None, ::120]
        f["cursor_pos"] = np.array([np.sin(8 * t[::120]), np.cos(6 * t[::120])])
        for key in ("chan_names", "spikes"):
            refs = f.create_dataset(key, (1, 2), dtype=h5py.ref_dtype)
            for i in range(2):
                values = (
                    list(map(ord, f"M1 {i + 1}")) if key == "chan_names" else rng.uniform(0, 2, 35)
                )
                refs[0, i] = f.create_dataset(key + str(i), data=values).ref
    return inventory(root)


def small():
    return focused(
        channel_limit=2,
        duration_s=2,
        calibration_s=0.2,
        history_bins=2,
        ridge_alphas=(1,),
        keep=(8, 16),
        ranks=(2,),
        feature_ranks=(2,),
        rates=(),
        quantizers=(),
        wavelets=("haar",),
    )


class PipelineTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(len(conditions(focused(), 96)), 44)
        names = ["indy_20200101_02", "indy_20200102_01", "indy_20200102_03"]
        self.assertEqual(select_sessions(names, "all"), names)
        self.assertEqual(select_sessions(names, 1, names[-1]), [names[-1]])
        with self.assertRaises(ValueError):
            select_sessions(names, 1, "missing")

    def test_trailing_windows_reset(self):
        from ndsp.windows import integrate

        x = np.arange(1, 7, dtype=float)[:, None]
        counts = integrate(x, [3, 3], 2)
        np.testing.assert_array_equal(counts[:, 0], [1, 3, 5, 4, 9, 11])
        means = integrate(x, [3, 3], 2, np.array([1, 2, 1, 1, 2, 1]))
        np.testing.assert_allclose(means[:, 0], [1, 5 / 3, 7 / 3, 4, 14 / 3, 16 / 3])

    def test_compression_references(self):
        from ndsp.decoders.lstm import canonical, parent

        self.assertEqual(canonical("TC + SBP"), "Raw")
        self.assertEqual(parent("MAND lag 9 · PCA 2 · 8 bit"), "MAND lag 9")
        self.assertEqual(parent("Uniform b4"), "Raw")
        grid = conditions(focused(), 96)
        self.assertIn("MAND lag 9 · 4 bit", grid)
        self.assertNotIn("MAND lag 9 · PCA 4 · 4 bit", grid)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            row = miniature(root).loc["tiny"]

            def interrupt(i, total, label):
                if label == "Saved TC + SBP":
                    raise InterruptedError

            with self.assertRaises(InterruptedError):
                run_cached("tiny", row, small(), root, interrupt)
            log = []
            path = run_cached("tiny", row, small(), root, lambda i, n, s: log.append(s))
            self.assertIn("Recovered Raw", log)
            self.assertIn("Recovered TC + SBP", log)
            data = pd.read_csv(path / "scores.csv").assign(session="tiny")
            self.assertEqual(set(data.method), set(conditions(small(), 2)))
            with np.load(path / "traces.npz") as traces:
                for method in data.method:
                    self.assertEqual(traces["pred/" + method].shape, traces["observed"].shape)

            # A validation subset can omit LFP and wavelet power while retaining both MAND delays.
            subset = ("DCT largest k8 L256 b16", "MAND lag 9 · PCA 2 · 8 bit")
            cfg = replace(small(), only=subset)
            final = run_cached("tiny", row, cfg, root, lambda *args: None)
            scores = pd.read_csv(final / "scores.csv")
            self.assertEqual(set(scores.method), set(conditions(cfg, 2)))
            self.assertIn("MAND lag 9", set(scores.method))
            self.assertTrue(np.isfinite(scores.loc[scores.method == subset[1], "fixed_r2"]).all())
            with np.load(final / "traces.npz") as traces:
                self.assertEqual(traces["event_counts"].shape[1], 2)
