"""Publish complete sessions atomically. Interrupted work stays under partial-*."""

import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .experiments import analyze, fingerprint


def metadata_value(value):
    """Keep NumPy clock counts and timestamps numeric in session metadata."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported session metadata type: {type(value).__name__}")


@contextmanager
def session_lock(path):
    # OS locks release automatically after a kernel crash or reboot.
    with open(path, "a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {path}. Check for another active run.") from exc
        yield


def run_cached(session, row, cfg, cache, notify):
    key = fingerprint(row, cfg)
    parent = Path(cache) / session
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / key
    partial = parent / ("partial-" + key)
    with session_lock(parent / (key + ".lock")):
        if dest.is_dir():
            notify(1, 1, "Cached · " + session)
            return dest
        with TemporaryDirectory(dir=parent, prefix="scratch-") as tmp:
            work = Path(tmp)
            table, meta, traces = analyze(row, cfg, work, notify, partial)
            if fingerprint(row, cfg) != key:
                raise OSError("Input or source changed. Rerun after the download or edit finishes.")
            ready = work / "ready"
            ready.mkdir()
            table.to_csv(ready / "scores.csv")
            (ready / "settings.json").write_text(
                json.dumps(meta, indent=2, default=metadata_value), encoding="utf8"
            )
            np.savez_compressed(ready / "traces.npz", **traces)
            # Preserve exact ridge inputs for later LSTM selection without replaying voltage.
            shutil.copytree(partial / "inputs", ready / "inputs")
            os.rename(ready, dest)
        # Only discard our redundant numeric checkpoints after successful publication.
        for item in partial.glob("*.npz"):
            item.unlink(missing_ok=True)
        for item in (partial / "inputs").glob("*.npz"):
            item.unlink(missing_ok=True)
        (partial / "reference.bin").unlink(missing_ok=True)
        (partial / "aligned.bin").unlink(missing_ok=True)
        notify(1, 1, "Complete · " + session)
        return dest
