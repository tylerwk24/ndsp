"""One study per parameter set, with independently resumable decoders."""

import json
import os
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import asdict, replace
from datetime import timedelta
from hashlib import sha256
from html import escape
from pathlib import Path
from time import monotonic

import pandas as pd
from joblib.externals.loky import ProcessPoolExecutor

from .acceleration import choose_backend
from .cache import run_cached, session_lock
from .decoders.kalman import run_kalman
from .decoders.lstm import run_lstm
from .experiments import Study, fingerprint
from .features import feature_jobs, feature_label
from .packets import specifications


def focused(**options):
    defaults = {
        "focused": True,
        "quantizers": ("Uniform", "Mu-law"),
        "rates": (10000, 5000),
        "resample_bits": (16,),
        "coeff_bits": (16,),
        "keep": (8, 16, 64),
        "ranks": (4, 8, 16),
        "mand_lags": (1, 9),
        "hybrid_lag": 9,
        "feature_bits": (2, 4, 8),
        "feature_ranks": (2, 4, 8, 16, 32),
        "pca_bits": (8,),
        "bin_ms": 50,
        "integration_ms": 200,
        "tile_bins": 1,
        "history_bins": 4,
        "feature_bins": (),
        "channel_counts": (),
        "tc_sigmas": (),
        "sbp_bands": (),
        "energies": (),
        "blocks": (),
        "levels": (),
    }
    return Study(**(defaults | options))


def conditions(cfg, channels, fs=24414):
    cfg.check()
    return [s.label for s in specifications(cfg, fs, channels)] + [
        feature_label(*j) for j in feature_jobs(cfg, channels)
    ]


def select_sessions(ready, count="all", names=None):
    available = set(ready)
    if isinstance(names, str):
        names = [names]
    chosen = sorted(available) if names is None else [Path(n).stem for n in names]
    missing = set(chosen) - available
    if missing:
        raise ValueError(f"Unavailable or excluded sessions: {sorted(missing)}")
    if not chosen or len(chosen) != len(set(chosen)):
        raise ValueError("Select at least one ready session, without duplicates.")
    if count == "all":
        return chosen
    if type(count) is not int or count < 1:
        raise ValueError('Session count must be a positive integer or "all".')
    return chosen[:count]


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def publish(path, value):
    temporary = path.with_suffix(".pending")
    if isinstance(value, pd.DataFrame):
        value.to_csv(temporary, index=False)
    else:
        temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf8")
    os.replace(temporary, path)


def _worker(name, row, cfg, cache, progress):
    # Each worker has one writer. The notebook tolerates a partial progress read on Windows.
    started = monotonic()
    saved = recovered = 0

    def notify(i, total, label):
        nonlocal saved, recovered
        saved += int(label.startswith("Saved "))
        recovered += int(label.startswith("Recovered "))
        try:
            progress.write_text(
                json.dumps([saved, recovered, label, monotonic() - started]), encoding="utf8"
            )
        except PermissionError:
            pass  # A transient Windows reader lock must never interrupt a condition.

    return run_cached(name, row, cfg, cache, notify)


def _duration(seconds):
    return str(timedelta(seconds=int(max(0, seconds))))


def run_ridge(names, inv, cfg, cache, workers, out):
    from IPython.display import HTML, display

    count = len(conditions(cfg, cfg.channel_limit or 96))
    panel = display(HTML("Preparing ridge sessions…"), display_id=True)
    start = monotonic()
    paths, status = {}, {}
    for name in names:
        dest = cache / name / fingerprint(inv.loc[name], cfg)
        if dest.is_dir():
            paths[name] = dest
        (out / (name + ".progress")).unlink(missing_ok=True)
    todo = [n for n in names if n not in paths]
    pool = ProcessPoolExecutor(max_workers=min(workers, len(todo))) if todo else None
    try:
        pending = {
            pool.submit(_worker, name, inv.loc[name], cfg, cache, out / (name + ".progress")): name
            for name in todo
        }
        while pending:
            done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for future in done:
                paths[pending.pop(future)] = future.result()
            lines = []
            for name in names:
                if name in paths:
                    continue
                file = out / (name + ".progress")
                try:
                    status[name] = json.loads(file.read_text(encoding="utf8"))
                except (OSError, ValueError):
                    pass
                if name not in status:
                    continue
                saved, reused, label, elapsed = status[name]
                left = max(0, count - saved - reused)
                # A completed waveform and a completed feature can have very different costs.
                eta = _duration(elapsed * left / saved) if saved else "estimating"
                lines.append(
                    f"{escape(name)} · {escape(label)}<br>"
                    f"<progress value='{saved + reused}' max='{count}'></progress> "
                    f"{saved + reused}/{count} · {reused} restored · approximate session ETA {eta}"
                )
            header = (
                f"<b>Ridge</b> · {len(paths)}/{len(names)} sessions · elapsed {_duration(monotonic() - start)}"
                f"<br><progress value='{len(paths)}' max='{len(names)}'></progress>"
            )
            panel.update(HTML("<br>".join([header, *lines])))
    except BaseException:
        if pool:
            pool.shutdown(wait=True, kill_workers=True)
        raise
    else:
        if pool:
            pool.shutdown(wait=True)
    panel.update(HTML(f"Ridge · {len(paths)} sessions ready · {_duration(monotonic() - start)}"))
    paths = {name: paths[name] for name in names}
    scores = pd.concat(
        [pd.read_csv(path / "scores.csv").assign(session=name) for name, path in paths.items()],
        ignore_index=True,
    )
    return paths, scores


def run(names, inv, cfg, root, workers, backend, shrinkage, lstm):
    """Run all three decoders. Selection and worker count never change study identity."""
    if type(workers) is not int or workers < 1 or not 0 <= shrinkage <= 1:
        raise ValueError("Check worker count and Kalman shrinkage.")
    cfg.check()
    root = Path(root)
    settings = {
        "dsp": asdict(cfg),
        "dct": backend,
        "kalman_shrinkage": shrinkage,
        "lstm": asdict(lstm),
    }
    study = root / ("study-" + digest(settings))
    study.mkdir(parents=True, exist_ok=True)
    # Keep snapshots for different subsets separate from the cumulative study tables.
    out = study / "reports" / digest(sorted(names))
    out.mkdir(parents=True, exist_ok=True)
    with session_lock(study / "run.lock"):
        plan = study / "settings.json"
        if plan.exists():
            device = json.loads(plan.read_text(encoding="utf8"))["resolved_dct"]
        else:
            device, benchmark = choose_backend(
                backend,
                cfg.block,
                cfg.channel_limit or 96,
                round(24414 * cfg.tile_bins * cfg.bin_ms / 1000),
            )
            publish(plan, dict(**settings, resolved_dct=device, benchmark=benchmark))
        cfg = replace(cfg, backend=device)
        publish(out / "selection.json", {"sessions": names, "workers": workers})
        paths, scores = run_ridge(names, inv, cfg, root / "cache", workers, out)
        kalman = run_kalman(paths, scores, cfg, shrinkage, out)
        seeds = run_lstm(paths, scores, cfg, lstm, out)
        return paths, scores, kalman, seeds
