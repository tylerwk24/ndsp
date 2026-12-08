"""Validate the broadband time base before using binary search or filtering voltage."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np


class ClockDataError(ValueError):
    """The requested interval cannot support a continuous waveform analysis."""


@dataclass(frozen=True)
class ClockAudit:
    fs: float
    repairs: tuple
    breaks: tuple

    def interval(self, start, stop):
        """Choose the longest continuous portion of this request, preferring the earliest tie."""
        spans = []
        gaps = []
        left = start
        for before, after in self.breaks:
            if after <= start or before >= stop:
                continue
            gaps.append((before, after))
            if before > left:
                spans.append((left, before))
            left = max(left, after)
        if left < stop:
            spans.append((left, stop))
        if not spans:
            raise ClockDataError(f"No continuous voltage in [{start:.6f}, {stop:.6f}) s")
        selected = max(spans, key=lambda pair: pair[1] - pair[0])
        return {
            "requested_s": (start, stop),
            "selected_s": selected,
            "gaps_s": gaps,
            "continuous_spans_s": spans,
            "repaired_in_window": sum(start <= value < stop for _, value in self.repairs),
        }


def inspect_clock(clock, chunk=1_000_000):
    initial = np.diff(clock[:4096])
    period = np.median(initial[np.isfinite(initial) & (initial > 0)])
    if not np.isfinite(period) or period <= 0:
        raise ClockDataError("No usable sample period in the broadband clock")
    repairs, breaks = {}, []
    for first in range(0, clock.size, chunk):
        end = min(first + chunk, clock.size)
        # Two left neighbors and one right neighbor cover anomalies on both chunk seams.
        lo = max(0, first - 2)
        t = np.array(clock[lo : min(end + 1, clock.size)], dtype=float, copy=True)
        for j in np.flatnonzero(t == 0):
            if not 0 < j < len(t) - 1 or t[j - 1] < 0 < t[j + 1]:
                continue
            if abs((t[j + 1] - t[j - 1]) / (2 * period) - 1) <= 0.1:
                t[j] = (t[j - 1] + t[j + 1]) / 2
                repairs[lo + j] = float(t[j])
        start = max(first - 1, 0)
        part = t[start - lo : end - lo]
        if not np.isfinite(part).all() or np.any(np.diff(part) <= 0):
            raise ClockDataError(f"Unrecoverable broadband clock at samples {start}–{end - 1}")
        for j in np.flatnonzero(abs(np.diff(part) / period - 1) > 0.1):
            breaks.append((float(part[j]), float(part[j + 1])))
    return ClockAudit(1 / period, tuple(sorted(repairs.items())), tuple(breaks))


@lru_cache(maxsize=128)
def _audit_file(path, size, modified_ns):
    # File identity in the cache key keeps resumed downloads from reusing a stale scan.
    with h5py.File(path, "r") as f:
        return inspect_clock(f["acquisition/timeseries/broadband/timestamps"])


def audit_file(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _audit_file(path, stat.st_size, stat.st_mtime_ns)


class SampleClock:
    """HDF5 clock with a sparse, read-only overlay for verified isolated zero timestamps."""

    def __init__(self, dataset, audit):
        self.dataset = dataset
        self.size = dataset.size
        self.repairs = dict(audit.repairs)

    def __getitem__(self, key):
        if isinstance(key, slice):
            values = np.array(self.dataset[key], copy=True)
            start, stop, step = key.indices(self.size)
            for i, value in self.repairs.items():
                if i in range(start, stop, step):
                    values[(i - start) // step] = value
            return values
        index = int(key)
        if index < 0:
            index += self.size
        return self.repairs[index] if index in self.repairs else self.dataset[index]
