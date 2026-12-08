"""Chronological velocity decoding and reconstruction metrics."""

from time import perf_counter

import numpy as np
from scipy import signal


def channel_correlation(a, b):
    a = a.astype("f8") - a.mean(0, dtype="f8")
    b = b.astype("f8") - b.mean(0, dtype="f8")
    denom = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    ok = denom > 0
    return np.mean(np.sum(a[:, ok] * b[:, ok], axis=0) / denom[ok]) if ok.any() else np.nan


class Extract:
    def __init__(self, filters, threshold):
        self.filters = filters
        self.threshold = threshold
        self.states = [np.zeros((len(s), 2, len(threshold))) for s in filters]
        self.previous = np.zeros(len(threshold), bool)

    def apply(self, x, idx):
        start = perf_counter()
        bp, self.states[0] = signal.sosfilt(self.filters[0], x, axis=0, zi=self.states[0])
        self.band_seconds = perf_counter() - start
        low = bp < self.threshold
        cross = low & ~np.vstack((self.previous, low[:-1]))
        self.previous = low[-1].copy()
        counts = np.add.reduceat(cross, idx[:-1], axis=0)
        self.tc_seconds = perf_counter() - start
        start = perf_counter()
        band, self.states[1] = signal.sosfilt(self.filters[1], x, axis=0, zi=self.states[1])
        power = np.add.reduceat(band**2, idx[:-1], axis=0) / np.diff(idx)[:, None]
        self.power_seconds = perf_counter() - start
        return np.hstack((counts, power)).astype("f4"), cross, bp


class Fidelity:
    def __init__(self, c):
        self.n = 0
        self.moments = np.zeros((5, c))
        self.err = 0.0
        self.psd = []
        self.events = np.zeros(3)
        self.amp_sum = 0.0
        self.amp_n = 0

    def add(self, x, y, cross, reference, bp, raw_bp, fs, jitter_ms, snippet_ms, px=None):
        x = x.astype("f8")
        y = y.astype("f8")
        self.n += len(x)
        self.moments += np.stack(
            [x.sum(0), y.sum(0), (x * x).sum(0), (y * y).sum(0), (x * y).sum(0)]
        )
        self.err += np.square(x - y).sum()
        nseg = min(512, len(x))
        if px is None:
            px = signal.welch(x, fs, axis=0, nperseg=nseg)[1].mean(1)
        py = signal.welch(y, fs, axis=0, nperseg=nseg)[1].mean(1)
        self.psd.append(np.mean(np.abs(10 * np.log10((py + 1e-15) / (px + 1e-15)))))
        tol = round(fs * jitter_ms / 1000)
        window = max(1, round(fs * snippet_ms / 2000))
        for ch in range(x.shape[1]):
            a = np.flatnonzero(reference[:, ch])
            b = np.flatnonzero(cross[:, ch])
            i = j = matched = 0
            while i < len(a) and j < len(b):
                if b[j] < a[i] - tol:
                    j += 1
                elif a[i] < b[j] - tol:
                    i += 1
                else:
                    matched += 1
                    i += 1
                    j += 1
            self.events += (matched, len(a), len(b))
            centers = a[(a >= window) & (a + window < len(x))]
            if len(centers):
                ix = centers[:, None] + np.arange(-window, window + 1)
                self.amp_sum += np.abs(bp[ix, ch].min(1) - raw_bp[ix, ch].min(1)).sum()
                self.amp_n += len(centers)

    def scores(self):
        sx, sy, xx, yy, xy = self.moments
        denom = np.sqrt(np.maximum(xx - sx * sx / self.n, 0) * np.maximum(yy - sy * sy / self.n, 0))
        ok = denom > 0
        tp, na, nb = self.events
        return {
            "waveform_nrmse": np.sqrt(self.err / max(xx.sum(), 1e-30)),
            "ac_nrmse": np.sqrt(self.err / max((xx - sx * sx / self.n).sum(), 1e-30)),
            "waveform_rmse_uv": np.sqrt(self.err / (self.n * len(sx))),
            "waveform_snr_db": 10 * np.log10(xx.sum() / self.err) if self.err else np.inf,
            "waveform_corr": (
                ((xy - sx * sy / self.n)[ok] / denom[ok]).mean() if ok.any() else np.nan
            ),
            "psd_mae_db": np.mean(self.psd),
            "spike_f1": 2 * tp / (na + nb) if na + nb else np.nan,
            "spike_amplitude_mae_uv": self.amp_sum / self.amp_n if self.amp_n else np.nan,
        }


def _cost(row, enc, dec, payload, setup, raw_bytes, duration, delay, buffer_bytes):
    total = payload + setup
    row.update(
        kbps=8 * total / duration / 1000,
        ratio=raw_bytes / total,
        reduction_pct=100 * (1 - total / raw_bytes),
        mb_per_hour=total / duration * 0.0036,
        payload_bytes=payload,
        setup_bytes=setup,
        encode_ms_s=1000 * enc / duration,
        decode_ms_s=1000 * dec / duration,
        realtime_factor=(enc + dec) / duration,
        buffer_ms=delay,
        buffer_bytes=buffer_bytes,
    )
