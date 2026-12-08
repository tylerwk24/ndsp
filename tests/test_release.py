"""Check public outputs using synthetic data only."""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from test_pipeline import miniature, small

from ndsp.decoders.lstm import LSTMOptions
from ndsp.results import identify, load
from ndsp.traces import verify_traces
from ndsp.workflow import execute


class ReleaseTests(unittest.TestCase):
    def test_recording_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            file = root / "sample.mat"
            file.write_bytes(b"abc")
            before = identify(file, root)
            self.assertEqual(before, identify(file))
            file.write_bytes(b"abcd")
            self.assertNotEqual(before["sha256"], identify(file, root)["sha256"])

    def test_export_and_resume(self):
        # A short temporary path also exercises Windows installations without long paths.
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            inv = miniature(root)
            cfg = small()
            work = root / "work"
            output = root / "results"
            reference = root / "reference.csv"
            pd.DataFrame([identify(inv.loc["tiny", ext]) for ext in ("mat", "nwb")]).to_csv(
                reference, index=False
            )
            params = {
                "dsp": asdict(cfg),
                "dct": "cpu",
                "kalman_shrinkage": 0.05,
                "lstm": asdict(LSTMOptions(seeds=(11,), epochs=1, device="cpu")),
                "statistics": {"seed": 42, "repetitions": 100, "flagged": []},
            }

            def fake_fit(torch, inputs, targets, *args):
                pred = np.zeros_like(targets[-1])
                xy = r2_score(targets[-1], pred, multioutput="raw_values")
                return {
                    "test_r2": xy.mean(),
                    "validation_r2": 0.1,
                    "test_r2_x": xy[0],
                    "test_r2_y": xy[1],
                    "best_epoch": 1,
                    "epochs_run": 1,
                }, {"prediction": pred}

            args = inv, ["tiny"], params, 1, work, reference, output
            with (
                patch("IPython.display.display", return_value=MagicMock()),
                patch("ndsp.decoders.lstm.fit", side_effect=fake_fit) as fit,
            ):
                execute(*args)
                self.assertGreater(fit.call_count, 0)
                first_manifest = (output / "sessions.csv").read_bytes()
                fit.reset_mock()
                with patch("ndsp.decoders.kalman.score_stream", side_effect=AssertionError):
                    execute(*args)
                fit.assert_not_called()
                self.assertEqual(first_manifest, (output / "sessions.csv").read_bytes())
            for file in output.rglob("*"):
                if file.is_file() and file.suffix != ".npz":
                    self.assertNotIn(str(root), file.read_text(encoding="utf8"))
            with np.load(output / "predictions/tiny.npz", allow_pickle=False) as z:
                self.assertIn("LSTM/Raw/11", z.files)
                self.assertEqual(z["Kalman/Raw"].shape, z["observed"].shape)
            moved = root / "portable"
            output.rename(moved)
            verify_traces(moved)
            ridge, scores, choices = load(moved)
            self.assertEqual(len(scores), 3 * len(ridge))
            self.assertEqual(set(choices.decoder), {"Ridge", "Kalman", "LSTM"})
            self.assertEqual(len(list((moved / "tables").glob("*.csv"))), 6)
