from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class Settings:
    region: str | None = "M1"
    channel_limit: int | None = 16
    start_s: float = 0
    duration_s: float | None = 60
    bin_ms: float = 20
    tile_bins: int = 50
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    calibration_s: float = 2
    history_bins: int = 8
    warmup_bins: int = 3
    spike_band: tuple = (300, 5000)
    power_band: tuple = (300, 1000)
    threshold_sigma: float = 4.5
    block: int = 256
    bits: tuple = (4, 8)
    factors: tuple = (2, 4)
    keep: tuple = (16, 64)
    wavelets: tuple = ("haar", "db4")
    ranks: tuple = (4, 8)
    ridge_alphas: tuple = (1, 100, 1000)
    tolerance: float = 0.02


def _filters(cfg, fs):
    return tuple(
        signal.butter(3, band, btype="bandpass", fs=fs, output="sos")
        for band in (cfg.spike_band, cfg.power_band)
    )


def _bins(rec, cfg):
    dt = cfg.bin_ms / 1000
    if (
        dt <= 0
        or cfg.start_s < 0
        or cfg.tile_bins < 1
        or cfg.history_bins < 1
        or cfg.warmup_bins < 0
        or cfg.threshold_sigma <= 0
        or cfg.tolerance < 0
        or not cfg.ridge_alphas
        or min(cfg.ridge_alphas) <= 0
    ):
        raise ValueError("Check bin, start, threshold, history, tolerance and ridge settings")
    if not (0 < cfg.train_fraction < cfg.train_fraction + cfg.validation_fraction < 1):
        raise ValueError("Train and validation fractions must leave three nonempty splits")
    start = rec.start + cfg.start_s
    duration = rec.stop - start
    if cfg.duration_s is not None:
        duration = min(duration, cfg.duration_s)
    n = int(np.floor(duration / dt))
    sizes = [int(n * cfg.train_fraction), int(n * cfg.validation_fraction)]
    sizes.append(n - sum(sizes))
    if min(sizes) < cfg.history_bins + cfg.warmup_bins + 2:
        raise ValueError(
            "Insufficient overlap for these splits and history. Increase duration or reduce history."
        )
    if not dt <= cfg.calibration_s <= sizes[0] * dt:
        raise ValueError(
            "calibration_s must fit entirely within training and span at least one bin"
        )
    return dt, start, sizes


def fit_pca(calibration):
    """Fit a shared spatial basis using only the initial training interval."""
    mean = calibration.mean(axis=0).astype("<f4")
    _, vectors = np.linalg.eigh(np.atleast_2d(np.cov(calibration.T)))
    return mean, vectors[:, ::-1].astype("<f4")
