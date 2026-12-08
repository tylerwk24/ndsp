"""Session discovery and time-aligned reads for O'Doherty NWB 1.x / MATLAB v7.3."""

from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .clocks import ClockDataError, SampleClock, audit_file


def discover(data_dir):
    """Find pairs recursively. A duplicate session/extension needs an explicit resolution."""
    files = {}
    for path in sorted(Path(data_dir).rglob("*")):
        ext = path.suffix.lower()
        if ext not in (".mat", ".nwb") or not path.is_file():
            continue
        entry = files.setdefault(path.stem, {})
        if ext in entry:
            raise ValueError(f"Duplicate {ext} for {path.stem}: {entry[ext]} and {path}")
        entry[ext] = path
    rows = [
        {
            "session": name,
            "mat": paths.get(".mat"),
            "nwb": paths.get(".nwb"),
            "paired": len(paths) == 2,
        }
        for name, paths in files.items()
    ]
    return (
        pd.DataFrame(rows, columns=["session", "mat", "nwb", "paired"])
        .set_index("session")
        .sort_index()
    )


def choose_sessions(inventory, names, limit):
    """Select explicit sessions or the first limit matched sessions in sorted order."""
    paired = inventory.index[inventory.paired].tolist()
    if limit is not None and limit < 1:
        raise ValueError("session_limit must be positive or None")
    chosen = paired[:limit] if names is None else list(names)
    missing = set(chosen) - set(paired)
    if not chosen or missing:
        raise ValueError(
            f"Need matched .mat/.nwb files in Data. Requested but unpaired: {sorted(missing)}"
        )
    if len(chosen) != len(set(chosen)):
        raise ValueError("Remove duplicate session identifiers")
    return chosen


def _lower_bound(clock, value):
    """Binary search an HDF5 clock without loading the whole recording."""
    lo, hi = 0, clock.size
    while lo < hi:
        mid = (lo + hi) // 2
        if clock[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


class Recording(ExitStack):
    def __init__(self, paths, region, channel_limit):
        super().__init__()
        try:
            self._open(paths, region, channel_limit)
        except BaseException:
            self.close()
            raise

    def _open(self, paths, region, channel_limit):
        mat = self.enter_context(h5py.File(paths.mat, "r"))
        nwb = self.enter_context(h5py.File(paths.nwb, "r"))
        bb = nwb["acquisition/timeseries/broadband"]
        self.signal = bb["data"]
        self.clock_audit = audit_file(paths.nwb)
        self.clock = SampleClock(bb["timestamps"], self.clock_audit)
        self.uv = float(self.signal.attrs["conversion"]) * 1e6
        if self.signal.dtype != np.int16:
            raise ValueError(f"Expected signed 16-bit O'Doherty samples, got {self.signal.dtype}")
        self.fs = self.clock_audit.fs
        labels = [v.decode().strip() for v in bb["electrode_names"][:]]
        mat_labels = [
            "".join(chr(x) for x in mat[ref][:].ravel()).strip()
            for ref in mat["chan_names"][:].ravel()
        ]
        if len(set(labels)) != len(labels) or len(set(mat_labels)) != len(mat_labels):
            raise ValueError("Ambiguous electrode labels")
        if channel_limit is not None and channel_limit < 1:
            raise ValueError("channel_limit must be positive or None")
        self.channels = [
            i
            for i, name in enumerate(labels)
            if name in mat_labels and (region is None or name.split()[0] == region)
        ][:channel_limit]
        if not self.channels:
            raise ValueError(f"No matching electrodes for region {region!r}")
        self.labels = [labels[i] for i in self.channels]
        self.time = mat["t"][:].ravel()
        self.pos = mat["cursor_pos"][:].T
        if np.any(np.diff(self.time) <= 0) or not np.isfinite(self.pos).all():
            raise ValueError("Nonmonotonic behavior clock or missing cursor position")
        self.start = max(float(self.clock[0]), self.time[0])
        self.stop = min(float(self.clock[-1]), self.time[-1])
        self.events = []
        for name in self.labels:
            times = []
            for ref in mat["spikes"][:, mat_labels.index(name)]:
                if ref:
                    dataset = mat[ref]
                    if not dataset.attrs.get("MATLAB_empty", False):
                        times.extend(dataset[:].ravel())
            self.events.append(np.sort(times))

    def read(self, edges):
        """Return ADC samples and bin offsets for absolute half-open time bins."""
        lo = _lower_bound(self.clock, edges[0])
        hi = _lower_bound(self.clock, edges[-1])
        times = self.clock[lo:hi]
        offsets = np.searchsorted(times, edges)
        if np.any(np.diff(offsets) <= 0) or np.any(np.abs(np.diff(times) * self.fs - 1) > 0.1):
            raise ClockDataError(
                f"Empty bin or clock break in {self.signal.file.filename}, "
                f"[{edges[0]:.6f}, {edges[-1]:.6f}) s"
            )
        channels = self.channels
        selector = (
            slice(channels[0], channels[-1] + 1)
            if channels[-1] - channels[0] + 1 == len(channels)
            else channels
        )
        return self.signal[lo:hi, selector], offsets

    def behavior(self, edges):
        """Mean XY velocity in mm/s over each bin and pooled event counts per electrode."""
        position = np.column_stack([np.interp(edges, self.time, axis) for axis in self.pos.T])
        velocity = np.diff(position, axis=0) / np.diff(edges)[:, None]
        counts = np.column_stack([np.diff(np.searchsorted(times, edges)) for times in self.events])
        return velocity, counts
