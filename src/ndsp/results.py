"""Portable scientific outputs. Runtime checkpoints stay in the private workspace."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .decoders.kalman import comparison
from .experiments import Study, plan_clock
from .recordings import Recording
from .selection import decisions
from .statistics import summarize

KEY = ["session", "method"]
QUALITY = ["validation_r2", "test_r2", "test_r2_x", "test_r2_y"]
CLIPPING = [
    "test_max_abs_z",
    *[
        f"{part}_{suffix}"
        for part in ("train", "validation", "test")
        for suffix in ("clip_fraction", "clipped_frames")
    ],
]
RIDGE = ["alpha", "velocity_rmse", "velocity_corr", "direction_deg", "fixed_r2"]
TIME = ["source_ms_s", "encode_ms_s", "decode_ms_s", "realtime_factor"]
SIGNAL = [
    "experiment",
    "family",
    "rate_basis",
    "waveform_nrmse",
    "ac_nrmse",
    "waveform_rmse_uv",
    "waveform_snr_db",
    "waveform_corr",
    "psd_mae_db",
    "spike_f1",
    "spike_amplitude_mae_uv",
    "tc_corr",
    "sbp_corr",
    "tc_mae",
    "sbp_mae",
    "recorded_rate_hz",
    "transmitted_sample_hz",
    "kbps",
    "ratio",
    "reduction_pct",
    "mb_per_hour",
    "payload_bytes",
    "setup_bytes",
    "buffer_ms",
    "buffer_bytes",
    "update_ms",
    "integration_ms",
    "history_frames",
    "input_span_ms",
]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False
    ) as tmp:
        if isinstance(value, pd.DataFrame):
            value.to_csv(tmp, index=False, lineterminator="\n")
        else:
            json.dump(value, tmp, indent=2, sort_keys=True, allow_nan=False)
            tmp.write("\n")
    os.replace(tmp.name, path)


def identify(path, cache=None):
    """Cache only the expensive digest lookup. Public identity is content-based."""
    path = Path(path)
    stat = path.stat()
    key = hashlib.sha256(
        str((path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)).encode()
    ).hexdigest()
    saved = Path(cache) / "hashes" / (key + ".json") if cache else None
    if saved and saved.is_file():
        return json.loads(saved.read_text(encoding="utf8"))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (path.stat().st_size, path.stat().st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise ValueError(f"Recording changed during verification: {path}")
    result = {"file": path.name, "bytes": stat.st_size, "sha256": digest}
    if saved:
        write(saved, result)
    return result


def session_manifest(inv, names, cfg, reference, cache=None, verified=None):
    """Record actual overlap, splits and both input hashes without publishing local paths."""
    expected = pd.read_csv(reference).set_index("file")
    rows = []
    for session in sorted(names):
        row = inv.loc[session]
        info = {"session": session}
        for ext in ("mat", "nwb"):
            path = row[ext]
            identity = identify(path, cache) if verified is None else verified[path.name]
            if (
                path.name in expected.index
                and identity["sha256"] != expected.at[path.name, "sha256"]
            ):
                raise ValueError(f"Checksum mismatch for {path.name}. Check dataset version.")
            info.update({f"{ext}_{key}": identity[key] for key in ("file", "bytes", "sha256")})
        with Recording(row, cfg.region, cfg.channel_limit) as rec:
            dt, start, sizes, _ = plan_clock(rec, cfg)
            info.update(
                channels=len(rec.labels),
                sample_rate_hz=rec.fs,
                start_s=start,
                duration_s=sum(sizes) * dt,
                train_bins=sizes[0],
                validation_bins=sizes[1],
                test_bins=sizes[2],
            )
        rows.append(info)
    return pd.DataFrame(rows)


def export(root, config, sessions, ridge, kalman, seeds):
    """Use the same validation, scoring and serialization for every experiment."""
    root = Path(root)
    cfg = Study(**config["dsp"])
    seed_ids = sorted(config["lstm"]["seeds"])
    keys = set(map(tuple, ridge[KEY].values))
    if sessions.session.duplicated().any() or set(sessions.session) != set(ridge.session):
        raise ValueError("Session manifest does not match the score tables")
    for frame in (ridge, kalman, seeds):
        unique = KEY + (["seed"] if frame is seeds else [])
        if (
            frame.duplicated(unique).any()
            or set(map(tuple, frame[KEY].values)) != keys
            or not np.isfinite(frame[QUALITY]).all().all()
        ):
            raise ValueError("Duplicate, missing or nonfinite decoder scores")
    if any(sorted(g.seed) != seed_ids for _, g in seeds.groupby(KEY)):
        raise ValueError("Missing or unexpected recurrent seeds")
    signal = ridge[KEY].copy()
    for col in SIGNAL:
        signal[col] = ridge.get(col, np.nan)
    rates = signal[KEY + ["experiment", "kbps", "ratio"]]
    recurrent = seeds.groupby(KEY, as_index=False)[QUALITY].mean()
    detail = pd.concat(
        [
            ridge[KEY + QUALITY + CLIPPING + RIDGE].assign(decoder="Ridge"),
            kalman[KEY + QUALITY + CLIPPING].assign(decoder="Kalman"),
            recurrent.assign(decoder="LSTM"),
        ],
        ignore_index=True,
    )
    scores = comparison(ridge, kalman, seeds, cfg.tolerance)
    scores = scores.merge(
        detail.drop(columns="test_r2"), on=KEY + ["decoder"], validate="one_to_one"
    )
    control = scores.pivot(index=["session", "decoder"], columns="method", values="test_r2")
    for alias in ("DEFLATE", "TC + SBP"):
        if alias in control and not np.allclose(control.Raw, control[alias], equal_nan=False):
            raise ValueError(f"Control mismatch for {alias}")
    selections = []
    for decoder, group in detail.groupby("decoder"):
        inputs = group.merge(rates, on=KEY, validate="one_to_one").sort_values(KEY)
        selections.append(decisions(inputs, cfg.tolerance, cfg.keep95).assign(decoder=decoder))
    stats = summarize(scores, seeds, cfg.tolerance, **config["statistics"])
    timings = ridge.reindex(columns=KEY + TIME).copy()
    timings["kalman_s"] = (
        kalman.set_index(KEY).wall_s.reindex(pd.MultiIndex.from_frame(ridge[KEY])).values
    )
    # Shared controls reuse fits. Per-method costs must not be summed as elapsed run time.
    tables = {
        "signal_metrics": (signal, KEY),
        "decoder_scores": (scores, KEY + ["decoder"]),
        "lstm_seeds": (
            seeds[KEY + ["seed", *QUALITY, "best_epoch", "epochs_run", "wall_s"]],
            KEY + ["seed"],
        ),
        "validation_selections": (pd.concat(selections), ["session", "decoder", "scope", "rule"]),
        "paired_statistics": (stats, ["scope", "decoder", "method"]),
        "computational_cost": (timings, KEY),
    }
    for name, (frame, order) in tables.items():
        write(root / "tables" / (name + ".csv"), frame.sort_values(order))
    write(root / "sessions.csv", sessions.sort_values("session"))
    write(root / "configuration.json", config)


def load(root):
    """Reconstruct notebook views from published CSVs alone."""
    root = Path(root)

    def table(name):
        return pd.read_csv(root / "tables" / (name + ".csv"), dtype={"session": str})

    scores = table("decoder_scores")
    ridge = (
        scores[scores.decoder == "Ridge"]
        .drop(
            columns=[
                "decoder",
                "reference",
                "reference_r2",
                "raw_r2",
                "delta_r2",
                "within_raw_tolerance",
            ]
        )
        .rename(columns={"delta_from_raw": "delta_test_r2"})
    )
    ridge = ridge.merge(table("signal_metrics"), on=KEY).merge(table("computational_cost"), on=KEY)
    return ridge, scores, table("validation_selections")
