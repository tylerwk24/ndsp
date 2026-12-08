"""Three O'Doherty experiments with per-session cached results and bounded voltage reads."""

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
from scipy import signal
from threadpoolctl import threadpool_limits

from .acceleration import Coefficients
from .clocks import ClockDataError, audit_file
from .decoders.ridge import _restore_ridge, _ridge_arrays, fit_decoder, frozen_score
from .evaluation import Extract, Fidelity, _cost, channel_correlation
from .features import _Aux, _feature_experiments
from .packets import (
    decode,
    encode,
    resampling_ratio,
    specifications,
)
from .preprocessing import Settings, _bins, _filters, fit_pca
from .recordings import Recording, _lower_bound, discover
from .recovery import checkpoint, commit, read, recover, save
from .windows import _split, integrate


@dataclass(frozen=True)
class Study(Settings):
    focused: bool = False
    feature_ranks: tuple = (2, 4, 8, 16, 32)
    hybrid_lag: int = 1
    integration_ms: int | None = None
    pca_bits: tuple = (8,)

    only: tuple = ()
    backend: str = "cpu"
    reuse_transforms: bool = True
    quantizers: tuple = ("Uniform", "Calibrated", "Mu-law")
    rates: tuple = (10000, 5000, 2500)
    resample_bits: tuple = (16, 8)
    coeff_bits: tuple = (4, 8)
    blocks: tuple = (128, 512)
    levels: tuple = (2, 4)
    energies: tuple = (0.90, 0.99)
    mand_lags: tuple = (1, 9, 20)
    feature_bits: tuple = (4, 8, 12)
    feature_bins: tuple = (5, 10, 20, 50, 100)
    channel_counts: tuple = (4, 8)
    tc_sigmas: tuple = (3.5, 4.5, 5.0)
    sbp_bands: tuple = ((300, 1000), (250, 3000))
    lfp_band: tuple = (8, 100)
    threshold_noise: str = "mad"
    direction_min_speed: float = 10.0
    match_ms: float = 0.4
    snippet_ms: float = 2.0
    z_limit: float = 8.0
    keep95: float = 0.95
    feature_wavelet: str = "db4"
    feature_level: int = 4

    @property
    def window_steps(self):
        return int((self.integration_ms or self.bin_ms) / self.bin_ms)

    def check(self):
        if self.bin_ms <= 0 or (
            self.integration_ms is not None
            and (self.integration_ms < self.bin_ms or self.integration_ms % self.bin_ms)
        ):
            raise ValueError("Integration must be a positive multiple of the update interval")
        if self.warmup_bins < self.window_steps - 1:
            raise ValueError("Increase warmup_bins to discard incomplete integration windows")
        if self.window_steps > 1 and not self.focused:
            raise ValueError("Overlapping integration requires the focused grid")

        if self.focused and (
            not self.mand_lags
            or len(set(self.mand_lags)) != len(self.mand_lags)
            or any(type(k) is not int for k in self.mand_lags)
        ):
            raise ValueError("MAND delays must be distinct positive integers in samples")
        if self.focused and (
            self.hybrid_lag not in self.mand_lags
            or not self.feature_ranks
            or min(self.feature_ranks) < 1
        ):
            raise ValueError("Choose a hybrid lag from mand_lags and positive feature ranks")
        if (
            self.bin_ms != int(self.bin_ms)
            or min(self.feature_bins, default=1) < 1
            or any(int(v) != v for v in self.feature_bins)
        ):
            raise ValueError("Time bins must be positive integer milliseconds")
        if (
            self.threshold_noise not in ("mad", "rms")
            or not 0 < self.keep95 <= 1
            or not np.isfinite(self.z_limit)
            or self.z_limit <= 0
        ):
            raise ValueError("Check noise estimator, score retention fraction and z limit")
        if (
            min(self.mand_lags) < 1
            or min(self.ranks) < 1
            or not 0 < self.match_ms
            or not 0 < self.snippet_ms
        ):
            raise ValueError("Lags, ranks and event windows must be positive")
        if any(
            v < 2 or v > 16
            for v in (
                *self.bits,
                *self.feature_bits,
                *self.pca_bits,
                *self.coeff_bits,
                *self.resample_bits,
            )
        ):
            raise ValueError("Bit depths must be in [2,16]")
        if any(b < 8 or b > 32768 or b & (b - 1) for b in (self.block, *self.blocks)):
            raise ValueError("Transform blocks must be powers of two from 8 to 32768")
        if any(k < 1 or k > self.block for k in self.keep) or any(
            not 0 < e <= 1 for e in self.energies
        ):
            raise ValueError("Check coefficient count or energy fraction")
        if any(v < 1 for v in (*self.rates, *self.channel_counts, *self.levels)) or any(
            s <= 0 for s in self.tc_sigmas
        ):
            raise ValueError("Rate, channel count, wavelet level and threshold must be positive")


def plan_clock(rec, cfg):
    dt, start, sizes = _bins(rec, cfg)
    audit = rec.clock_audit.interval(start, start + sum(sizes) * dt)
    if audit["gaps_s"]:
        left, right = audit["selected_s"]
        effective = replace(cfg, start_s=left - rec.start, duration_s=right - left)
        try:
            dt, start, sizes = _bins(rec, effective)
        except ValueError as exc:
            raise ClockDataError(f"Longest continuous span is {right - left:.3f} s: {exc}") from exc
    audit["used_s"] = (start, start + sum(sizes) * dt)
    return dt, start, sizes, audit


def inventory(data, cfg=None, exclude=()):
    inv = discover(data).drop(index=list(exclude), errors="ignore")
    status = []
    coverage = []
    for row in inv.itertuples():
        details = {}
        coverage.append(details)
        if not row.paired:
            status.append("waiting for .mat" if pd.isna(row.mat) else "waiting for .nwb")
            continue
        try:
            with h5py.File(row.mat) as m, h5py.File(row.nwb) as n:
                _ = m["t"][0, -1], n["acquisition/timeseries/broadband/data"][-1, 0]
                if cfg is not None:
                    audit = audit_file(row.nwb)
                    clock = n["acquisition/timeseries/broadband/timestamps"]
                    rec = SimpleNamespace(
                        start=max(clock[0], m["t"][0, 0]),
                        stop=min(clock[-1], m["t"][0, -1]),
                        clock_audit=audit,
                    )
                    _, _, _, span = plan_clock(rec, cfg)
                    bounds = span["used_s"]
                    details.update(
                        gaps=len(span["gaps_s"]),
                        repaired_timestamps=span["repaired_in_window"],
                        start_s=bounds[0],
                        end_s=bounds[1],
                        used_s=bounds[1] - bounds[0],
                        requested_s=span["requested_s"][1] - span["requested_s"][0],
                    )
            status.append("ready")
        except (KeyError, OSError, IndexError, ClockDataError, ValueError) as exc:
            status.append(f"unreadable: {exc}")
    return inv.assign(status=status).join(pd.DataFrame(coverage, index=inv.index))


def fingerprint(row, cfg):
    files = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in (row.mat, row.nwb)]
    # Content identity prevents stale reuse when timestamps were preserved.
    files.append(getattr(row, "content_id", None))
    h = hashlib.sha256(json.dumps([files, asdict(cfg)], sort_keys=True).encode())
    # Notebook, orchestration and downstream decoder edits cannot change ridge results.
    for name in (
        "experiments",
        "evaluation",
        "packets",
        "preprocessing",
        "windows",
        "features",
        "decoders/ridge",
        "recordings",
        "clocks",
        "acceleration",
    ):
        h.update((Path(__file__).parent / (name + ".py")).read_bytes())
    return h.hexdigest()[:18]


def _tiles(sizes, cfg):
    pos = 0
    for split, size in enumerate(sizes):
        for local in range(0, size, cfg.tile_bins):
            end = min(local + cfg.tile_bins, size)
            yield split, local, pos + local, pos + end
        pos += size


def _characterization(rec, start, dt, cfg, edges):
    # Archive cursor positions from the beginning of the test segment.
    ts = np.arange(min(100, len(edges) - 1)) * dt + start
    info = {
        "position": np.column_stack([np.interp(ts, rec.time, axis) for axis in rec.pos.T]),
        "position_time": ts - start,
    }
    return info


def analyze(row, cfg, stage, notify, folder=None):
    folder = Path(folder or stage)
    folder.mkdir(parents=True, exist_ok=True)
    cfg.check()
    with Recording(row, cfg.region, cfg.channel_limit) as rec, threadpool_limits(limits=1):
        dt, start, sizes, clock_audit = plan_clock(rec, cfg)
        count = sum(sizes)
        c = len(rec.labels)
        fine_ms = math.gcd(int(cfg.bin_ms), *map(int, cfg.feature_bins))
        sub = int(cfg.bin_ms) // fine_ms
        fine = start + np.arange(count * sub + 1) * (fine_ms / 1000)
        edges = fine[::sub]
        n = _lower_bound(rec.clock, edges[-1]) - _lower_bound(rec.clock, edges[0])
        reference_path = folder / "reference.bin"
        voltage = folder / "aligned.bin"
        offsets = folder / "offsets.npz"
        ready = offsets.exists() and voltage.exists() and voltage.stat().st_size == 2 * n * c
        if not ready:
            offsets.unlink(missing_ok=True)
        with (
            voltage.open("r+b" if ready else "w+b") as tmp,
            tempfile.TemporaryFile(dir=stage) as transform_file,
            reference_path.open("r+b" if reference_path.exists() else "w+b") as reference,
        ):
            raw = np.memmap(tmp, dtype="<i2", mode="r+" if ready else "w+", shape=(n, c))
            try:
                notify(0, 1, "Reading aligned voltage and behavior")
                if ready:
                    ix = read(offsets)["ix"]
                else:
                    ix = np.empty(len(fine), dtype="int64")
                    pos = 0
                    # Batch HDF5 reads without changing packet boundaries.
                    read_bins = max(1, round(2 / dt))
                    for a in range(0, count, read_bins):
                        b = min(count, a + read_bins)
                        x, i = rec.read(fine[a * sub : b * sub + 1])
                        raw[pos : pos + len(x)] = x
                        ix[a * sub : b * sub + 1] = pos + i
                        pos += len(x)
                    if pos != n:
                        raise ValueError("Overlapping or missing acquisition samples")
                    raw.flush()
                    save(offsets, ix=ix)
                vel, events = rec.behavior(edges)
                cal = np.array(raw[: ix[int(cfg.calibration_s / dt) * sub]])
                filters = _filters(cfg, rec.fs)
                bp = signal.sosfilt(filters[0], cal * rec.uv, axis=0)
                noise = (
                    np.median(abs(bp), axis=0) / 0.67449
                    if cfg.threshold_noise == "mad"
                    else np.sqrt((bp**2).mean(0))
                )
                lo, hi = np.percentile(cal, [0.1, 99.9], axis=0).astype("f4")
                model = {
                    "pca": fit_pca(cal),
                    "bounds": (lo, hi),
                    "amplitude": np.maximum(abs(lo), abs(hi)).clip(1),
                    "fs": rec.fs,
                }
                model.update(
                    backend=cfg.backend,
                    coefficients=Coefficients(transform_file, cfg.focused and cfg.reuse_transforms),
                    reference=reference,
                )
                specs = specifications(cfg, rec.fs, c)
                y = [v[cfg.warmup_bins + cfg.history_bins - 1 :] for v in _split(vel, sizes)]
                meta = {
                    "settings": asdict(cfg),
                    "electrodes": rec.labels,
                    "sample_rate_hz": rec.fs,
                    "bins_per_split": sizes,
                    "split_edges_s": edges[np.cumsum([0, *sizes])].tolist(),
                    "fine_ms": fine_ms,
                    "seconds": count * dt,
                    "clock_audit": clock_audit,
                }
                previews = _characterization(
                    rec, edges[sum(sizes[:2])], dt, cfg, edges[sum(sizes[:2]) :]
                )
                previews["observed"] = y[-1]
                previews["event_counts"] = events[sum(sizes[:2]) : sum(sizes[:2]) + 100].copy()
                scores, base, extra, feature_time = _waveforms(
                    raw,
                    ix,
                    sub,
                    sizes,
                    specs,
                    model,
                    noise,
                    filters,
                    rec,
                    cfg,
                    y,
                    events,
                    previews,
                    notify,
                    folder,
                )
                event_frames = integrate(events, sizes, cfg.window_steps)
                _feature_experiments(
                    scores,
                    base,
                    extra,
                    feature_time,
                    sizes,
                    cfg,
                    y,
                    event_frames,
                    previews,
                    notify,
                    c,
                    dt,
                    folder,
                )
                table = pd.DataFrame(scores).set_index("method")
                if missing := set(cfg.only) - set(table.index):
                    raise ValueError(
                        f"Unavailable conditions (check channels and grid): {sorted(missing)}"
                    )
                table["update_ms"] = cfg.bin_ms
                table["integration_ms"] = cfg.window_steps * cfg.bin_ms
                table["history_frames"] = cfg.history_bins
                table["input_span_ms"] = (cfg.window_steps + cfg.history_bins - 1) * cfg.bin_ms
                table["delta_test_r2"] = table.test_r2 - table.loc["Raw", "test_r2"]
                for name in ("DEFLATE", "Delta DEFLATE"):
                    if name not in table.index:
                        continue
                    if table.loc[name, "waveform_rmse_uv"] != 0 or not np.isclose(
                        table.loc[name, "test_r2"], table.loc["Raw", "test_r2"]
                    ):
                        raise RuntimeError(f"Lossless control failed: {name}")
                if not np.isclose(table.loc["TC + SBP", "test_r2"], table.loc["Raw", "test_r2"]):
                    raise RuntimeError("Direct feature control failed")
                return table, meta, previews
            finally:
                raw._mmap.close()


def _waveforms(
    raw, ix, sub, sizes, specs, model, noise, filters, rec, cfg, y, events, previews, notify, folder
):
    c = len(rec.labels)
    dt = cfg.bin_ms / 1000
    duration = sum(sizes) * dt
    combined = np.empty((sum(sizes), 2 * c), "f4")
    fine_features = np.empty((sum(sizes) * sub, 2 * c), "f4")
    extra = {}
    feature_time = {}
    rows = []
    ref_decoder = None
    # Test reference tiles persist on disk until the session is published.
    ref_cost = None
    raw_basis = model["pca"][1]
    previews["spatial_basis"] = raw_basis
    previews["cal_eigenvalues"] = np.linalg.eigvalsh(
        np.atleast_2d(np.cov(raw[: ix[int(cfg.calibration_s / dt) * sub]].T))
    )[::-1]
    # Use a fixed preview length across packet sizes.
    test_start = int(ix[sum(sizes[:2]) * sub])
    preview_length = min(8192, len(raw) - test_start)
    previews["voltage_uv"] = (
        raw[test_start : test_start + preview_length, : min(4, c)].astype("f4") * rec.uv
    )
    for number, spec in enumerate(specs):
        notify(number, len(specs), "I · " + spec.label)
        started = perf_counter()
        cached = recover(folder, spec.label)
        if cached:
            row, arrays = cached
            rows.append(row)
            if spec.kind == "Raw":
                combined[:] = arrays.pop("combined")
                fine_features = arrays.pop("fine")
                feature_time = json.loads(str(arrays.pop("cost")))
                extra.update({k[6:]: arrays.pop(k) for k in list(arrays) if k.startswith("extra/")})
                ref_cost = row["payload_bytes"]
                ref_decoder = _restore_ridge(arrays)
            elif "down" in arrays:
                label = f"Downsample + SBP {spec.k} Hz b{spec.bits}"
                extra[label] = arrays.pop("down")
                feature_time[label] = float(arrays.pop("down_cost"))
            previews.update(arrays)
            notify(number + 1, len(specs), "Recovered " + spec.label)
            continue
        if cfg.focused and spec.kind == "DEFLATE":
            # Verify every decoded sample. Identical inputs imply identical features and scores.
            enc = dec = payload = 0
            for _, _, a, b in _tiles(sizes, cfg):
                x = raw[ix[a * sub] : ix[b * sub]]
                t = perf_counter()
                packet = encode(x, spec, model)
                enc += perf_counter() - t
                t = perf_counter()
                restored = decode(packet, spec, model, c)
                dec += perf_counter() - t
                if not np.array_equal(x, restored):
                    raise RuntimeError("Lossless packet mismatch")
                payload += len(packet)
            row = dict(rows[0], method=spec.label, family=spec.family)
            _cost(
                row, enc, dec, payload, 0, ref_cost, duration, row["buffer_ms"], row["buffer_bytes"]
            )
            row["wall_s"] = perf_counter() - started
            arrays = {k + spec.label: previews[k + "Raw"] for k in ("wave/", "pred/")}
            previews.update(arrays)
            rows.append(row)
            commit(folder, spec.label, row, arrays)
            notify(number + 1, len(specs), "Saved " + spec.label)
            continue
        reference = model["reference"]
        reference.seek(0)
        previews["wave/" + spec.label] = np.empty(preview_length, dtype="f4")
        features = np.empty_like(combined)
        encoded = decoded = payload = 0
        power_cost = 0.0
        fidelity = Fidelity(c)
        setup = 0
        if spec.kind == "Spatial PCA":
            setup = 4 * c * (1 + spec.k)
        if spec.kind == "Calibrated":
            setup = 8 * c
        if spec.kind == "Mu-law":
            setup = 4 * c
        for split, local, a, b in _tiles(sizes, cfg):
            i = ix[a * sub : b * sub + 1]
            lo, hi = i[0], i[-1]
            offsets = i[::sub] - lo
            x = raw[lo:hi]
            if local == 0:
                bank = Extract(filters, -cfg.threshold_sigma * noise)
                if spec.kind == "Raw":
                    aux = _Aux(cfg, rec.fs, filters, noise, c)
            cache = model["coefficients"]
            cache.tile = a
            cache.adjust = 0.0
            now = perf_counter()
            packet = encode(x, spec, model)
            encoded += perf_counter() - now + cache.adjust
            now = perf_counter()
            restored = decode(packet, spec, model, c)
            decoded += perf_counter() - now
            if len(restored) != len(x):
                raise RuntimeError(f"Wrong decoded length for {spec.label}")
            payload += len(packet)
            volts = restored.astype("f4") * rec.uv
            if spec.kind == "Raw":
                start = perf_counter()
                ff, cross, bp = bank.apply(volts, i - lo)
                fine_features[a * sub : b * sub] = ff
                # Aggregate power with sample-count weights to preserve variable-length bins.
                cnt = ff[:, :c].reshape(b - a, sub, c).sum(1)
                pow_sum = (ff[:, c:] * np.diff(i)[:, None]).reshape(b - a, sub, c).sum(1)
                feat = np.column_stack((cnt, pow_sum / np.diff(offsets)[:, None])).astype("f4")
                for label, cost_value in (("TC", bank.tc_seconds), ("SBP", bank.power_seconds)):
                    feature_time[label] = feature_time.get(label, 0) + cost_value
                feature_time["TC + SBP"] = feature_time.get("TC + SBP", 0) + (
                    perf_counter() - start
                )
                for z in cfg.tc_sigmas:
                    label = f"TC {z:g} sigma"
                    feature_time[label] = feature_time.get(label, 0) + bank.band_seconds
                aux.add(volts, offsets, extra, feature_time, a, b, sum(sizes), bp, noise, cfg)
                if split == 2:
                    px = signal.welch(volts.astype("f8"), rec.fs, axis=0, nperseg=min(512, len(x)))[
                        1
                    ].mean(1)
                    # One sequential file avoids thousands of synced files at 50 ms per packet.
                    for value in (cross, bp.astype("f4"), px):
                        np.save(reference, value, allow_pickle=False)
                if split == 2 and local == 0:
                    centers = np.flatnonzero(cross[:, 0])
                    half = max(1, int(rec.fs * cfg.snippet_ms / 2000))
                    centers = centers[(centers >= half) & (centers + half < len(bp))][:32]
                    previews["snippets"] = bp[centers[:, None] + np.arange(-half, half + 1), 0]
            else:
                feat, cross, bp = bank.apply(volts, offsets)
            power_cost += bank.power_seconds
            features[a:b] = feat
            if split == 2:
                if spec.kind == "Raw":
                    rc, rb = cross, bp
                else:
                    rc, rb, px = (np.load(reference, allow_pickle=False) for _ in range(3))
                fidelity.add(
                    x.astype("f4") * rec.uv,
                    volts,
                    cross,
                    rc,
                    bp,
                    rb,
                    rec.fs,
                    cfg.match_ms,
                    cfg.snippet_ms,
                    px,
                )
                offset = int(lo) - test_start
                if offset < preview_length:
                    length = min(len(volts), preview_length - offset)
                    previews["wave/" + spec.label][offset : offset + length] = volts[:length, 0]
        # Weight continuous means by the actual sample count per frame.
        weights = np.diff(ix[::sub])
        start = perf_counter()
        features[:, :c] = integrate(features[:, :c], sizes, cfg.window_steps)
        tc_time = perf_counter() - start
        start = perf_counter()
        features[:, c:] = integrate(features[:, c:], sizes, cfg.window_steps, weights)
        sbp_time = perf_counter() - start
        if spec.kind == "Raw":
            feature_time["TC"] += tc_time
            feature_time["SBP"] += sbp_time
            feature_time["TC + SBP"] += tc_time + sbp_time
            for name, values in extra.items():
                start = perf_counter()
                extra[name] = integrate(values, sizes, cfg.window_steps, weights)
                feature_time[name] += perf_counter() - start
            reference.flush()
            os.fsync(reference.fileno())
            combined[:] = features
            ref_cost = payload
            previews["raw_features"] = features[sum(sizes[:2]) : sum(sizes[:2]) + 100].copy()
        pieces = _split(features, sizes)
        measures, pred, trained = fit_decoder(pieces, y, cfg)
        if spec.kind == "Raw":
            ref_decoder = trained
        test = pieces[-1][cfg.warmup_bins :]
        ref = combined[-sizes[-1] + cfg.warmup_bins :]
        row = dict(
            rate_basis="encoded waveform packets",
            method=spec.label,
            family=spec.family,
            experiment="I",
            **measures,
            **fidelity.scores(),
            fixed_r2=frozen_score(pieces[-1], y[-1], ref_decoder, cfg),
            tc_corr=channel_correlation(ref[:, :c], test[:, :c]),
            sbp_corr=channel_correlation(ref[:, c:], test[:, c:]),
            tc_mae=np.abs(test[:, :c] - ref[:, :c]).mean(),
            sbp_mae=np.abs(test[:, c:] - ref[:, c:]).mean(),
            recorded_rate_hz=rec.fs,
            transmitted_sample_hz=(
                float(resampling_ratio(spec.k, rec.fs) * rec.fs)
                if spec.kind == "Resample"
                else rec.fs
            ),
        )
        _cost(
            row,
            encoded,
            decoded,
            payload,
            setup,
            ref_cost,
            duration,
            dt * 1000 * min(cfg.tile_bins, max(sizes)),
            int(np.max(np.diff(ix[::sub]))) * min(cfg.tile_bins, max(sizes)) * c * 2,
        )
        rows.append(row)
        previews["pred/" + spec.label] = pred.astype("f4")
        arrays = {key: previews[key] for key in ("wave/" + spec.label, "pred/" + spec.label)}
        if spec.kind == "Raw":
            arrays.update({k: previews[k] for k in ("voltage_uv", "snippets", "raw_features")})
            arrays.update(_ridge_arrays(trained))
            arrays.update(combined=combined, fine=fine_features, cost=json.dumps(feature_time))
            arrays.update({"extra/" + k: v for k, v in extra.items()})
        if spec.kind == "Resample" and not cfg.focused:
            arrays.update(down=features[:, c:], down_cost=encoded + decoded + power_cost)
            extra["Downsample + SBP " + str(spec.k) + " Hz b" + str(spec.bits)] = features[
                :, c:
            ].copy()
            # This hybrid extracts SBP from the reconstructed decimated stream on the sender.
            feature_time["Downsample + SBP " + str(spec.k) + " Hz b" + str(spec.bits)] = (
                encoded + decoded + power_cost
            )
        row["wall_s"] = perf_counter() - started
        save(checkpoint(folder / "inputs", spec.label), x=features)
        commit(folder, spec.label, row, arrays)
        notify(number + 1, len(specs), "Saved " + spec.label)
    previews["base_tcsbp"] = combined
    previews["target_train"] = y[0]
    previews["target_validation"] = y[1]
    extra["_fine"] = fine_features
    return rows, combined, extra, feature_time
