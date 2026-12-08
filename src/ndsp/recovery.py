"""Atomic numeric checkpoints. Never deserialize executable estimator objects."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def save(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def checkpoint(folder, label):
    return folder / (hashlib.sha256(label.encode()).hexdigest() + ".npz")


def commit(folder, label, row, arrays):
    save(checkpoint(folder, label), record=json.dumps(row, default=float), **arrays)


def recover(folder, label):
    path = checkpoint(folder, label)
    if not path.exists():
        return None
    arrays = read(path)
    return json.loads(str(arrays.pop("record"))), arrays
