"""Portable waveform excerpts, observed velocity and individual model predictions."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def save_session(root, session, arrays):
    directory = Path(root) / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        np.savez_compressed(tmp, **dict(sorted(arrays.items())))
    os.replace(tmp.name, directory / (session + ".npz"))


def publish_traces(root, paths, kalman, seeds):
    for session, folder in paths.items():
        with np.load(folder / "traces.npz", allow_pickle=False) as stored:
            arrays = {
                k: stored[k]
                for k in stored.files
                if k in ("observed", "voltage_uv", "event_counts")
                or k.startswith(("pred/", "wave/"))
            }
        for decoder, frame in (("Kalman", kalman), ("LSTM", seeds)):
            for row in frame[frame.session.eq(session)].itertuples():
                key = decoder + "/" + row.method
                if decoder == "LSTM":
                    key += "/" + str(row.seed)
                with np.load(row.checkpoint, allow_pickle=False) as data:
                    arrays[key] = data["prediction"]
        save_session(root, session, arrays)


def load_session(root, session):
    with np.load(Path(root) / "predictions" / (session + ".npz"), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def verify_traces(root):
    root = Path(root)
    config = json.loads((root / "configuration.json").read_text(encoding="utf8"))
    dsp = config["dsp"]
    sessions = pd.read_csv(root / "sessions.csv")
    signal = pd.read_csv(root / "tables/signal_metrics.csv")
    scores = pd.read_csv(root / "tables/decoder_scores.csv").set_index(
        ["session", "method", "decoder"]
    )
    seeds = pd.read_csv(root / "tables/lstm_seeds.csv").set_index(["session", "method", "seed"])
    if {p.stem for p in (root / "predictions").glob("*.npz")} != set(sessions.session):
        raise ValueError("Prediction files do not match the session manifest")
    for row in sessions.itertuples():
        name = row.session
        data = load_session(root, name)
        y = data["observed"].astype(float)
        expected = row.test_bins - dsp["warmup_bins"] - dsp["history_bins"] + 1
        if y.shape != (expected, 2) or any(not np.isfinite(x).all() for x in data.values()):
            raise ValueError(f"Invalid trace shape or values for {name}")
        keys = {"observed", "voltage_uv", "event_counts"}
        for method, experiment in signal.loc[
            signal.session.eq(name), ["method", "experiment"]
        ].values:
            if experiment == "I":
                keys.add("wave/" + method)
            for decoder, prefix in (("Ridge", "pred"), ("Kalman", "Kalman"), ("LSTM", "LSTM")):
                measured = []
                for seed in config["lstm"]["seeds"] if decoder == "LSTM" else [None]:
                    key = prefix + "/" + method
                    if seed is not None:
                        key += "/" + str(seed)
                    keys.add(key)
                    xy = r2_score(y, data[key], multioutput="raw_values")
                    measured.append([xy.mean(), *xy])
                    if seed is not None:
                        check(seeds.loc[(name, method, seed)], measured[-1], name + " " + key)
                check(
                    scores.loc[(name, method, decoder)],
                    np.mean(measured, axis=0),
                    name + " " + decoder + " " + method,
                )
        if keys != set(data):
            raise ValueError(f"Unexpected or missing arrays for {name}: {keys ^ set(data)}")


def check(row, actual, label):
    # The stored Ridge trajectories are float32. Scores were calculated before serialization.
    expected = row[["test_r2", "test_r2_x", "test_r2_y"]].to_numpy(dtype=float)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6, err_msg=label)
