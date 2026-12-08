"""Direct neural features, quantized transmission and feature-space PCA."""

import math
from itertools import pairwise
from time import perf_counter

import numpy as np
import pywt
from scipy import signal
from sklearn.decomposition import PCA

from .decoders.ridge import _restore_ridge, _ridge_arrays, fit_decoder, frozen_score
from .evaluation import _cost, channel_correlation
from .recovery import checkpoint, commit, recover, save
from .windows import _average, _split


class _Aux:
    def __init__(self, cfg, fs, filters, noise, c):
        self.fs = fs
        self.c = c
        self.history = np.zeros((max(cfg.mand_lags), c))
        self.last = {z: np.zeros(c, bool) for z in cfg.tc_sigmas}
        self.bands = {f"SBP {lo}–{hi} Hz": (lo, hi) for lo, hi in cfg.sbp_bands}
        self.bands["LFP power"] = cfg.lfp_band
        if cfg.only and "LFP power" not in cfg.only:
            self.bands.pop("LFP power", None)
        self.sos = {
            k: signal.butter(3, v, fs=fs, btype="bandpass", output="sos")
            for k, v in self.bands.items()
        }
        self.states = {k: np.zeros((len(s), 2, c)) for k, s in self.sos.items()}

    def add(self, x, idx, out, cost, a, b, n, bp, noise, cfg):
        def store(label, v, t):
            if label not in out:
                out[label] = np.empty((n, v.shape[1]), "f4")
            out[label][a:b] = v
            cost[label] = cost.get(label, 0) + (perf_counter() - t)

        for name, sos in self.sos.items():
            t = perf_counter()
            v, self.states[name] = signal.sosfilt(sos, x, axis=0, zi=self.states[name])
            store(name, _average(v * v, idx), t)
        prev = np.vstack((self.history, x))
        for lag in cfg.mand_lags:
            t = perf_counter()
            diff = x - prev[len(self.history) - lag : len(prev) - lag]
            store(f"MAND lag {lag}", _average(np.abs(diff), idx), t)
        self.history = prev[-len(self.history) :].copy()
        for z in cfg.tc_sigmas:
            t = perf_counter()
            low = bp < -z * noise
            cross = low & ~np.vstack((self.last[z], low[:-1]))
            self.last[z] = low[-1].copy()
            store(f"TC {z:g} sigma", np.add.reduceat(cross, idx[:-1], axis=0), t)
        t = perf_counter()
        if cfg.only and "Wavelet detail power" not in cfg.only:
            return
        # Compute local detail-band energy per bin. Group equal sample counts for vectorized DWTs.
        lens = np.diff(idx)
        v = np.zeros((len(lens), self.c))
        for length in np.unique(lens):
            sel = np.flatnonzero(lens == length)
            windows = x[idx[sel, None] + np.arange(length)]
            level = min(
                cfg.feature_level,
                pywt.dwt_max_level(length, pywt.Wavelet(cfg.feature_wavelet).dec_len),
            )
            if level < 1:
                raise ValueError("Increase bin duration or shorten the feature wavelet")
            band = pywt.wavedec(
                windows, cfg.feature_wavelet, level=level, mode="periodization", axis=1
            )[1]
            v[sel] = (band**2).mean(1)
        store("Wavelet detail power", v, t)


def _feature_experiments(
    rows, base, extra, cost, sizes, cfg, y, events, preview, notify, c, dt, folder
):
    train = sizes[0]
    nb = sum(sizes)
    dur = nb * dt
    refs = {}
    raw_bytes = rows[0]["payload_bytes"]
    fine = extra.pop("_fine")
    cu = np.cumsum([0, *sizes])
    jobs = []
    if cfg.focused:
        jobs = feature_jobs(cfg, c)
    else:
        for name in ("TC", "SBP", "TC + SBP", "Events", *extra.keys()):
            jobs.append(("direct", name, None))
        for k in cfg.feature_bits:
            jobs.append(("quant", "TC + SBP", k))
        for k in cfg.channel_counts:
            if k <= c:
                jobs.append(("channels", "TC + SBP", k))
        for ms in cfg.feature_bins:
            jobs.append(("bins", "TC + SBP", ms))
        mand = f"MAND lag {cfg.mand_lags[len(cfg.mand_lags) // 2]}"
        for name in ("TC + SBP", mand):
            width = base.shape[1] if name == "TC + SBP" else c
            for k in cfg.ranks:
                if k <= min(train, width):
                    jobs.append(("pca", name, (k, 32)))
                    for bits in cfg.feature_bits:
                        jobs.append(("pca", name, (k, bits)))
    tbin = math.gcd(int(cfg.bin_ms), *map(int, cfg.feature_bins))
    fit_start = cfg.warmup_bins
    # Full SVD cannot return more components than available training frames.
    jobs = [j for j in jobs if j[0] != "pca" or j[2][0] <= train - fit_start]
    raw_sets = {"TC": base[:, :c], "SBP": base[:, c:], "TC + SBP": base, "Events": events, **extra}

    def quant_frames(data, bits):
        lo, hi = np.percentile(data[fit_start:train], [0.1, 99.9], axis=0).astype("<f4")
        scale = np.maximum((hi - lo) / (2**bits - 1), 1e-12).astype("<f4")
        start = perf_counter()
        codes = np.rint((data - lo) / scale).clip(0, 2**bits - 1).astype("<u2")
        # Each bin is a separately byte-aligned frame, including odd latent dimensions.
        if bits in (8, 16):
            frames = codes.astype("u1" if bits == 8 else "<u2").tobytes()
            enc = perf_counter() - start
            start = perf_counter()
            unpacked = np.frombuffer(frames, "u1" if bits == 8 else "<u2").reshape(data.shape)
            byte_count = len(frames)
        else:
            planes = (
                ((codes[:, :, None] >> np.arange(bits, dtype="u2")) & 1)
                .astype("u1")
                .reshape(len(codes), -1)
            )
            frames = np.packbits(planes, axis=1, bitorder="little")
            enc = perf_counter() - start
            start = perf_counter()
            planes = np.unpackbits(frames, axis=1, count=data.shape[1] * bits, bitorder="little")
            unpacked = planes.reshape(*data.shape, bits) @ (1 << np.arange(bits, dtype="u2"))
            byte_count = frames.nbytes
        restored = lo + scale * unpacked
        return restored, byte_count, 2 * lo.nbytes, enc, perf_counter() - start

    bases = {}
    for number, (op, source, param) in enumerate(jobs):
        started = perf_counter()
        label = feature_label(op, source, param)
        cached = recover(folder, label)
        if cached:
            row, arrays = cached
            rows.append(row)
            if op == "direct":
                refs[source] = _restore_ridge(arrays)
            preview.update(arrays)
            notify(number + 1, len(jobs), "Recovered " + label)
            continue
        notify(number, len(jobs), f"II/III · {source} {op} {param or ''}")
        x = raw_sets[source]
        parent = x
        setup = 0
        enc = 0.0
        dec = 0.0
        delay = cfg.bin_ms
        frames = nb
        fixed_input = None
        # Source extraction is measured separately. Rows with unknown upstream sorting cost stay missing.
        upstream = cost.get(source, np.nan)
        if op == "direct":
            name = source
            is_counts = name in ("Events", "TC") or name.startswith("TC ")
            if name == "TC + SBP" or is_counts:
                counts = x[:, :c] if name == "TC + SBP" else x
                if counts.max() > 65535:
                    raise ValueError("Increase count precision or reduce bin duration")
            if name == "TC + SBP":
                nbytes = nb * c * 6
            else:
                nbytes = x.size * (2 if is_counts else 4)
            family = (
                "Downsample + SBP"
                if source.startswith("Downsample")
                else (
                    "MAND"
                    if source.startswith("MAND")
                    else (
                        "TC"
                        if source.startswith("TC ") and source != "TC + SBP"
                        else "SBP" if source.startswith("SBP ") else source
                    )
                )
            )
            if source.startswith("Downsample"):
                delay = cfg.tile_bins * cfg.bin_ms
        elif op == "quant":
            name = f"{source} · {param} bit"
            family = source + " quantization"
            x, nbytes, setup, enc, dec = quant_frames(x, param)
            fixed_input = x
        elif op == "channels":
            name = f"{source} · {param} electrodes"
            family = "Channel selection"
            # Rank electrodes by maximum absolute single-feature / XY-velocity correlation on training only.
            train_y = y[0]
            trim = cfg.warmup_bins + cfg.history_bins - 1
            f = x[trim:train].astype("f8")
            f -= f.mean(0)
            v = train_y - train_y.mean(0)
            corr = np.abs(f.T @ v) / np.maximum(
                np.linalg.norm(f, axis=0)[:, None] * np.linalg.norm(v, axis=0), 1e-12
            )
            order = np.argsort(-corr.reshape(2, c, 2).max(axis=(0, 2)), kind="stable")[:param]
            ix = np.r_[order, c + order]
            setup = order.size * 2
            t = perf_counter()
            x = x[:, ix].copy()
            enc = perf_counter() - t
            nbytes = nb * param * 6
            fixed_input = np.tile(parent[:train].mean(0), (nb, 1))
            fixed_input[:, ix] = x
        elif op == "bins":
            name = f"{source} · {param} ms"
            family = "Temporal binning"
            delay = param
            parts = []
            frames = 0
            samples = param // tbin
            # Latest completed frame at each common scoring time. Before the first packet use a training prior.
            for start, stop in pairwise(cu):
                f = fine[start * (int(cfg.bin_ms) // tbin) : stop * (int(cfg.bin_ms) // tbin)]
                nf = len(f) // samples
                t = perf_counter()
                f = f[: nf * samples].reshape(nf, samples, 2 * c)
                total = f[:, :, :c].sum(1)
                power = f[:, :, c:].mean(1)
                if total.size and total.max() > 65535:
                    raise ValueError("Temporal count exceeds uint16")
                fr = np.column_stack((total * cfg.bin_ms / param, power))
                ids = (np.arange(1, stop - start + 1) * int(cfg.bin_ms)) // param - 1
                seq = np.tile(parent[:train].mean(0), (len(ids), 1))
                ok = ids >= 0
                seq[ok] = fr[ids[ok]]
                parts.append(seq)
                frames += nf
                enc += perf_counter() - t
            x = np.concatenate(parts)
            nbytes = frames * c * 6
            fixed_input = x
        else:
            k, bits = param
            family = "Feature PCA" if source == "TC + SBP" else "MAND PCA"
            name = f"{source} · PCA {k} · {bits} bit"
            mu = parent[fit_start:train].mean(0)
            std = parent[fit_start:train].std(0)
            std[std < 1e-6] = 1
            if source not in bases:
                largest = max(j[2][0] for j in jobs if j[:2] == ("pca", source))
                bases[source] = PCA(n_components=largest, svd_solver="full").fit(
                    (parent[fit_start:train] - mu) / std
                )
            model = bases[source]
            basis = model.components_[:k]
            t = perf_counter()
            latent = (((parent - mu) / std - model.mean_) @ basis.T).astype("f4")
            enc = perf_counter() - t
            setup = (mu.size * 3 + basis.size) * 4
            if bits < 32:
                x, nbytes, nbounds, qe, qd = quant_frames(latent, bits)
                setup += nbounds
                enc += qe
                dec += qd
            else:
                x = latent
                nbytes = x.nbytes
            t = perf_counter()
            fixed_input = (x @ basis + model.mean_) * std + mu
            dec += perf_counter() - t
        pieces = _split(x, sizes)
        scores, pred, trained = fit_decoder(pieces, y, cfg)
        if op == "direct":
            refs[source] = trained
        same = source in refs and fixed_input is not None
        fixed = (
            frozen_score(fixed_input[-sizes[-1] :], y[-1], refs[source], cfg) if same else np.nan
        )
        if name == "TC + SBP":
            fixed = scores["test_r2"]
        row = dict(
            method=name,
            family=family,
            experiment="II" if op == "direct" and not name.startswith("Downsample") else "III",
            fixed_r2=fixed,
            **scores,
        )
        if fixed_input is not None and source == "TC + SBP":
            row.update(
                tc_corr=channel_correlation(
                    parent[-sizes[-1] :, :c], fixed_input[-sizes[-1] :, :c]
                ),
                sbp_corr=channel_correlation(
                    parent[-sizes[-1] :, c:], fixed_input[-sizes[-1] :, c:]
                ),
            )
        # Direct/hybrid rates model fixed typed frames with a 4-byte sequence header per emitted bin.
        _cost(
            row,
            enc + upstream,
            dec,
            nbytes + 4 * frames,
            setup,
            raw_bytes,
            dur,
            delay,
            math.ceil(delay / 1000 * rows[0]["recorded_rate_hz"]) * c * 2,
        )
        row["rate_basis"] = "typed feature frames"
        row["source_ms_s"] = upstream * 1000 / dur
        rows.append(row)
        preview["pred/" + name] = pred.astype("f4")
        row["wall_s"] = perf_counter() - started
        if name != "TC + SBP":
            save(checkpoint(folder / "inputs", name), x=x)
        arrays = {"pred/" + name: preview["pred/" + name]}
        if op == "direct":
            arrays.update(_ridge_arrays(trained))
        commit(folder, label, row, arrays)
        notify(number + 1, len(jobs), "Saved " + name)


def feature_label(op, source, param):
    if op == "direct":
        return source
    if op == "pca":
        return f"{source} · PCA {param[0]} · {param[1]} bit"
    unit = {"quant": "bit", "channels": "electrodes", "bins": "ms"}[op]
    return f"{source} · {param} {unit}"


def feature_jobs(cfg, c):
    mand = f"MAND lag {cfg.hybrid_lag}"
    direct = [
        "TC",
        "SBP",
        "TC + SBP",
        "Events",
        "LFP power",
        "Wavelet detail power",
        *(f"MAND lag {lag}" for lag in cfg.mand_lags),
    ]
    jobs = [("direct", name, None) for name in direct]
    for source, width in (("TC + SBP", 2 * c), (mand, c)):
        for bits in cfg.feature_bits:
            jobs.append(("quant", source, bits))
        for bits in cfg.pca_bits:
            jobs.extend(("pca", source, (k, bits)) for k in cfg.feature_ranks if k <= width)
    required = {"TC + SBP", "Events", *(f"MAND lag {lag}" for lag in cfg.mand_lags)}
    return [
        j
        for j in dict.fromkeys(jobs)
        if not cfg.only or feature_label(*j) in cfg.only or (j[0] == "direct" and j[1] in required)
    ]
