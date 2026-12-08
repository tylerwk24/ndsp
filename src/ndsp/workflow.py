"""Run a selected cohort, publish portable tables and per-recording trajectories."""

import json
from pathlib import Path

import pandas as pd

from .decoders.lstm import LSTMOptions
from .experiments import Study
from .pipeline import conditions, run
from .results import export, session_manifest
from .traces import publish_traces


def execute(inv, names, config, workers, work, reference, output):
    cfg = Study(**config["dsp"])
    cfg.check()
    output = Path(output)
    prior = output / "configuration.json"
    if prior.exists():
        previous = json.loads(prior.read_text(encoding="utf8"))
        previous_names = pd.read_csv(output / "sessions.csv").session
        if previous != json.loads(json.dumps(config)) or set(previous_names) != set(names):
            raise ValueError("Choose a separate OUTPUT for a different configuration or cohort.")
    manifest = session_manifest(inv, names, cfg, reference, cache=work)
    source = inv.copy()
    for row in manifest.itertuples():
        source.loc[row.session, "content_id"] = row.mat_sha256 + row.nwb_sha256
    paths, ridge, kalman, seeds = run(
        names,
        source,
        cfg,
        Path(work) / "runs",
        workers,
        config["dct"],
        config["kalman_shrinkage"],
        LSTMOptions(**config["lstm"]),
    )
    for row in manifest.itertuples():
        expected = set(conditions(cfg, row.channels, row.sample_rate_hz))
        available = set(ridge.loc[ridge.session == row.session, "method"])
        # Short recordings can support fewer spatial components.
        for rank in cfg.feature_ranks:
            if rank > row.train_bins - cfg.warmup_bins:
                expected = {m for m in expected if f" · PCA {rank} · " not in m}
        if expected != available:
            raise ValueError(f"Condition mismatch for {row.session}: {expected ^ available}")
    export(output, config, manifest, ridge, kalman, seeds)
    publish_traces(output, paths, kalman, seeds)
    return manifest


def figure_path(root, name):
    prefix = name.split("_", 1)[0]
    group = {
        "01": "waveform",
        "02": "waveform",
        "03": "waveform",
        "04": "features",
        "05": "decoding",
        "06": "decoding",
        "07": "engineering",
        "08": "waveform",
        "09": "decoding",
        "10": "decoding",
    }.get(prefix, "summary")
    return Path(root) / "figures" / group / (name + ".png")
