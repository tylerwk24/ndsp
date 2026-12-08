"""Validate a release or compare a reproduction with the published reference."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ndsp.traces import verify_traces

KEYS = {
    "sessions.csv": ["session"],
    "tables/signal_metrics.csv": ["session", "method"],
    "tables/decoder_scores.csv": ["session", "method", "decoder"],
    "tables/lstm_seeds.csv": ["session", "method", "seed"],
    "tables/validation_selections.csv": ["session", "decoder", "scope", "rule"],
    "tables/paired_statistics.csv": ["scope", "decoder", "method"],
    "tables/computational_cost.csv": ["session", "method"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(directory):
    config = json.loads((directory / "configuration.json").read_text(encoding="utf8"))
    tables = {}
    for name, keys in KEYS.items():
        frame = pd.read_csv(directory / name)
        require(not frame.duplicated(keys).any(), f"Duplicate keys in {name}")
        tables[name] = frame.set_index(keys).sort_index()
    scores = tables["tables/decoder_scores.csv"].test_r2.unstack("decoder")
    signals = tables["tables/signal_metrics.csv"]
    seeds = tables["tables/lstm_seeds.csv"].test_r2.unstack("seed")
    require(set(scores.columns) == {"LSTM", "Kalman", "Ridge"}, "Missing decoder")
    require(set(seeds.columns) == set(config["lstm"]["seeds"]), "Wrong seed set")
    require(
        scores.index.equals(signals.index) and seeds.index.equals(signals.index), "Unequal grids"
    )
    require(
        set(scores.index.get_level_values(0)) == set(tables["sessions.csv"].index), "Wrong sessions"
    )
    require(np.isfinite(scores).all().all() and np.isfinite(seeds).all().all(), "Nonfinite scores")
    np.testing.assert_allclose(seeds.mean(axis=1), scores.LSTM, atol=1e-12)
    for control in ("DEFLATE", "TC + SBP"):
        np.testing.assert_allclose(
            scores.xs(control, level="method"), scores.xs("Raw", level="method")
        )
    stats = tables["tables/paired_statistics.csv"].xs("all", level="scope")
    observed = scores.groupby(level="method").median()
    pd.testing.assert_frame_equal(
        stats.median_r2.unstack("decoder").sort_index(),
        observed,
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )
    verify_traces(directory)
    figures = {f.relative_to(directory) for f in directory.rglob("*.png")}
    require(figures and all((directory / f).stat().st_size for f in figures), "Missing figures")
    print(
        f"{directory} — {len(scores)} condition rows, {scores.size} decoder scores, {len(figures)} figures"
    )
    return config, tables, figures


def compare(reference, candidate):
    settings, expected, figures = validate(reference)
    actual_settings, actual, actual_figures = validate(candidate)
    require(settings == actual_settings, "Configurations differ")
    require(figures == actual_figures, "Figure filenames differ")
    for name in KEYS:
        require(list(expected[name]) == list(actual[name]), f"Column mismatch in {name}")
        require(expected[name].index.equals(actual[name].index), f"Row keys differ in {name}")
    pd.testing.assert_frame_equal(expected["sessions.csv"], actual["sessions.csv"])
    pd.testing.assert_frame_equal(
        expected["tables/signal_metrics.csv"],
        actual["tables/signal_metrics.csv"],
        check_exact=False,
        rtol=1e-5,
        atol=1e-7,
    )
    key = "tables/decoder_scores.csv"
    delta = (expected[key].test_r2 - actual[key].test_r2).abs().unstack("decoder")
    print("Absolute test R² differences")
    print(delta.agg(["median", "max"]).to_string())
    for decoder in ("Ridge", "Kalman"):
        np.testing.assert_allclose(
            expected[key].test_r2.xs(decoder, level="decoder"),
            actual[key].test_r2.xs(decoder, level="decoder"),
            rtol=1e-4,
            atol=1e-5,
        )
    choices = "tables/validation_selections.csv"
    print(
        "Changed validation selections",
        int((expected[choices].method != actual[choices].method).sum()),
    )
    print(
        "Inspect recurrent differences separately. Runtime and image bytes are hardware dependent."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", nargs="?", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.candidate is None:
        validate(args.reference)
    else:
        compare(args.reference, args.candidate)
