"""Measured packet codecs. The session configuration and electrode order are shared."""

import struct
import zlib
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pywt
from scipy import signal


@dataclass(frozen=True)
class Spec:
    kind: str
    k: int = 0
    bits: int = 16
    block: int = 256
    wave: str = "haar"
    level: int = 0
    policy: str = "largest"
    energy: float = 0
    entropy: bool = False
    soft: bool = False

    @property
    def family(self):
        if self.kind in ("DCT", "DWT"):
            return " ".join((self.kind, self.wave if self.kind == "DWT" else self.policy))
        return self.kind

    @property
    def label(self):
        if self.kind in ("DCT", "DWT"):
            retained = f"E{self.energy:g}" if self.energy else f"k{self.k}"
            return (
                f"{self.family} {retained} L{self.block} b{self.bits}"
                + (f" j{self.level or 'max'} {self.policy}" if self.kind == "DWT" else "")
                + (" soft" if self.soft else "")
                + (" + DEFLATE" if self.entropy else "")
            )
        return (
            self.kind
            + (f" {self.k}" if self.k else "")
            + (
                f" b{self.bits}"
                if self.kind in ("Uniform", "Calibrated", "Mu-law", "Resample")
                else ""
            )
        )


def pack(q, bits):
    flat = np.asarray(q, dtype="<u2").ravel()
    if bits == 16:
        return flat.tobytes()
    if bits == 8:
        return flat.astype("u1").tobytes()
    if bits < 1 or bits > 16:
        raise ValueError("precision must be 1 to 16 bits")
    if bits in (2, 4):
        group = 8 // bits
        padded = np.pad(flat.astype("u1"), (0, -flat.size % group)).reshape(-1, group)
        return np.bitwise_or.reduce(
            padded << (bits * np.arange(group, dtype="u1")), axis=1
        ).tobytes()
    planes = (flat[:, None] >> np.arange(bits, dtype="u2")) & 1
    return np.packbits(planes.ravel(), bitorder="little").tobytes()


def unpack(data, bits, shape):
    size = int(np.prod(shape))
    if bits in (8, 16):
        return np.frombuffer(data, "u1" if bits == 8 else "<u2", count=size).reshape(shape)
    data = np.frombuffer(data, "u1")
    if bits in (2, 4):
        codes = (
            (data[:, None] >> (bits * np.arange(8 // bits, dtype="u1"))) & (2**bits - 1)
        ).ravel()[:size]
    else:
        planes = np.unpackbits(data, bitorder="little", count=size * bits).reshape(size, bits)
        codes = planes @ (1 << np.arange(bits, dtype="u2"))
    return codes.reshape(shape)


def quantize(x, bits, bounds=None):
    lo, hi = (
        bounds
        if bounds is not None
        else (x.reshape(-1, x.shape[-1]).min(0), x.reshape(-1, x.shape[-1]).max(0))
    )
    lo, hi = np.asarray(lo, dtype="<f4"), np.asarray(hi, dtype="<f4")
    step = np.maximum((hi - lo) / (2**bits - 1), 1e-12).astype("<f4")
    codes = np.rint((x - lo) / step).clip(0, 2**bits - 1)
    header = lo.tobytes() + step.tobytes() if bounds is None else b""
    return header + pack(codes, bits)


def dequantize(buf, bits, shape, bounds=None):
    c = shape[-1]
    if bounds is None:
        lo, step = np.frombuffer(buf, "<f4", count=2 * c).reshape(2, c)
        buf = buf[8 * c :]
    else:
        lo, hi = bounds
        step = np.maximum((hi - lo) / (2**bits - 1), 1e-12).astype("f4")
    return lo + unpack(buf, bits, shape) * step


@lru_cache(maxsize=256)
def layout(s, fs):
    if s.kind == "DCT":
        return (), np.arange(s.block) * fs / (2 * s.block)
    maxj = pywt.dwt_max_level(s.block, pywt.Wavelet(s.wave).dec_len)
    j = min(s.level or maxj, maxj)
    if j < 1:
        raise ValueError(f"Block {s.block} is too short for {s.wave}")
    sizes = [s.block // (2**j)] + [s.block // 2**i for i in range(j, 0, -1)]
    bands = [fs / 2 ** (j + 2)] + [3 * fs / 2 ** (i + 2) for i in range(j, 0, -1)]
    return tuple(np.cumsum(sizes)[:-1]), np.repeat(bands, sizes)


def coefficients(x, s, fs, backend="cpu"):
    from .acceleration import cpu, gpu

    cuts, _ = layout(s, fs)
    padded = (
        np.pad(x, ((0, -len(x) % s.block), (0, 0)), mode="edge")
        .reshape(-1, s.block, x.shape[1])
        .astype("f4")
    )
    if s.kind == "DWT":
        return np.concatenate(
            pywt.wavedec(padded, s.wave, mode="periodization", level=len(cuts), axis=1), axis=1
        )
    return (gpu if backend == "cuda" else cpu)(padded)


def _transform(x, s, fs, model):
    _, freq = layout(s, fs)

    def compute():
        return coefficients(x, s, fs, model.get("backend", "cpu"))

    cache = model.get("coefficients")
    a = cache.get((s.kind, s.wave, s.block, s.level), compute) if cache else compute()
    if s.policy == "first":
        return quantize(a[:, : s.k], s.bits)
    weights = np.abs(a)
    if s.policy == "spike band":
        weights = weights * (1 + 3 * ((freq >= 300) & (freq <= 5000)))[None, :, None]
    if s.energy:
        # Store a per-block/channel count and each selected location; rows are independently decodable.
        order = np.argsort(-weights, axis=1)
        ranked = np.take_along_axis(a, order, axis=1)
        cumulative = np.cumsum(ranked.astype("f8") ** 2, axis=1)
        ks = np.minimum(s.block, (cumulative < s.energy * cumulative[:, -1:]).sum(axis=1) + 1)
        keep = np.arange(s.block)[None, :, None] < ks[:, None, :]
        idx = order[keep].astype("<u2")
        vals = ranked[keep][:, None]
        return ks.astype("<u2").tobytes() + idx.tobytes() + quantize(vals, s.bits)
    ix = np.argpartition(weights, -s.k, axis=1)[:, -s.k :].astype("<u2")
    vals = np.take_along_axis(a, ix, axis=1)
    if s.soft:
        vals = np.sign(vals) * np.maximum(
            np.abs(vals) - np.min(np.abs(vals), axis=1, keepdims=True), 0
        )
    return ix.tobytes() + quantize(vals, s.bits)


def _inverse(buf, n, c, s, fs, backend="cpu"):
    nb = (n + s.block - 1) // s.block
    a = np.zeros((nb, s.block, c), "f4")
    if s.energy:
        h = 2 * nb * c
        ks = np.frombuffer(buf, "<u2", count=nb * c).reshape(nb, c)
        size = int(ks.sum())
        ix = np.frombuffer(buf, "<u2", count=size, offset=h)
        vals = dequantize(buf[h + 2 * size :], s.bits, (size, 1)).ravel()
        i, _, ch = np.nonzero(np.arange(s.block)[None, :, None] < ks[:, None, :])
        a[i, ix, ch] = vals
    elif s.policy == "first":
        a[:, : s.k] = dequantize(buf, s.bits, (nb, s.k, c))
    else:
        size = nb * s.k * c
        ix = np.frombuffer(buf, "<u2", count=size).reshape(nb, s.k, c)
        np.put_along_axis(a, ix, dequantize(buf[2 * size :], s.bits, ix.shape), axis=1)
    if s.kind == "DWT":
        cuts, _ = layout(s, fs)
        x = pywt.waverec(np.split(a, cuts, axis=1), s.wave, mode="periodization", axis=1)
    else:
        from .acceleration import cpu, gpu

        x = (gpu if backend == "cuda" else cpu)(a, True)
    return x.reshape(-1, c)[:n]


@lru_cache(maxsize=128)
def resampling_ratio(target, fs):
    return Fraction(target / fs).limit_denominator(512)


def encode(raw, s, model):
    n, c = raw.shape
    prefix = struct.pack("<I", n)
    if s.kind in ("Raw", "DEFLATE", "Delta DEFLATE"):
        x = raw.astype("<i2", copy=False)
        if s.kind == "Delta DEFLATE":
            x = np.diff(x, axis=0, prepend=np.zeros((1, c), dtype="<i2"))
        data = x.tobytes()
        return prefix + (data if s.kind == "Raw" else zlib.compress(data, 1))
    x = raw.astype("f4")
    if s.kind == "Uniform":
        data = quantize(x, s.bits)
    elif s.kind == "Calibrated":
        data = quantize(x, s.bits, model["bounds"])
    elif s.kind == "Mu-law":
        scale = model["amplitude"]
        comp = np.sign(x) * np.log1p(255 * np.minimum(np.abs(x) / scale, 1)) / np.log(256)
        data = pack(np.rint((comp + 1) * 0.5 * (2**s.bits - 1)), s.bits)
    elif s.kind == "Resample":
        ratio = resampling_ratio(s.k, model["fs"])
        y = signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=0, padtype="line")
        data = (
            quantize(y, s.bits)
            if s.bits < 16
            else np.rint(y).clip(-32768, 32767).astype("<i2").tobytes()
        )
    elif s.kind == "Spatial PCA":
        mean, v = model["pca"]
        data = quantize((x - mean) @ v[:, : s.k], s.bits)
    elif s.kind == "Block SVD":
        # Transmit the two rank-k factors per block. US absorbs the singular values.
        padded = np.pad(x, ((0, -n % s.block), (0, 0)), mode="edge").reshape(-1, s.block, c)
        u, sigma, v = np.linalg.svd(padded, full_matrices=False)
        data = (u[:, :, : s.k] * sigma[:, None, : s.k]).astype("<f4").tobytes() + v[
            :, : s.k
        ].astype("<f4").tobytes()
    else:
        data = _transform(x, s, model["fs"], model)
    return prefix + (zlib.compress(data, 1) if s.entropy else data)


def decode(packet, s, model, c):
    n = struct.unpack_from("<I", packet)[0]
    buf = memoryview(packet)[4:]
    if s.entropy or s.kind in ("DEFLATE", "Delta DEFLATE"):
        buf = zlib.decompress(buf)
    if s.kind in ("Raw", "DEFLATE", "Delta DEFLATE"):
        x = np.frombuffer(buf, "<i2").reshape(n, c)
        return np.cumsum(x, axis=0, dtype="<i2") if s.kind == "Delta DEFLATE" else x
    if s.kind in ("Uniform", "Calibrated"):
        return dequantize(buf, s.bits, (n, c), model["bounds"] if s.kind == "Calibrated" else None)
    if s.kind == "Mu-law":
        y = 2 * unpack(buf, s.bits, (n, c)).astype("f4") / (2**s.bits - 1) - 1
        return np.sign(y) * np.expm1(np.abs(y) * np.log(256)) / 255 * model["amplitude"]
    if s.kind == "Resample":
        r = resampling_ratio(s.k, model["fs"])
        length = (n * r.numerator + r.denominator - 1) // r.denominator
        y = (
            dequantize(buf, s.bits, (length, c))
            if s.bits < 16
            else np.frombuffer(buf, "<i2").reshape(length, c).astype("f4")
        )
        return signal.resample_poly(y, r.denominator, r.numerator, axis=0, padtype="line")[:n]
    if s.kind == "Spatial PCA":
        mean, v = model["pca"]
        return dequantize(buf, s.bits, (n, s.k)) @ v[:, : s.k].T + mean
    if s.kind == "Block SVD":
        nb = (n + s.block - 1) // s.block
        size = nb * s.block * s.k
        us = np.frombuffer(buf, "<f4", count=size).reshape(nb, s.block, s.k)
        v = np.frombuffer(buf, "<f4", offset=4 * size).reshape(nb, s.k, c)
        return (us @ v).reshape(-1, c)[:n]
    return _inverse(buf, n, c, s, model["fs"], model.get("backend", "cpu"))


def specifications(cfg, fs, c):
    b = cfg.block
    if getattr(cfg, "focused", False):
        specs = [Spec("Raw"), Spec("DEFLATE")]
        specs.extend(Spec(q, bits=z) for q in cfg.quantizers for z in cfg.bits)
        specs.extend(
            Spec("Resample", hz, bits=z) for hz in cfg.rates if hz < fs for z in cfg.resample_bits
        )
        for wave in (None, *cfg.wavelets):
            specs.extend(
                Spec("DWT" if wave else "DCT", k, bits=bits, block=b, wave=wave or "haar")
                for bits in cfg.coeff_bits
                for k in cfg.keep
            )
        specs.extend(Spec("Spatial PCA", r) for r in cfg.ranks if r <= c)
        return [
            s
            for s in dict.fromkeys(specs)
            if not cfg.only or s.label in cfg.only or s.kind in ("Raw", "DEFLATE")
        ]
    specs = [Spec(k) for k in ("Raw", "DEFLATE", "Delta DEFLATE")]
    specs += [Spec(kind, bits=z) for kind in cfg.quantizers for z in cfg.bits]
    specs += [
        Spec("Resample", hz, bits=z) for hz in cfg.rates if hz < fs for z in cfg.resample_bits
    ]
    for k in cfg.keep:
        specs += [Spec("DCT", k, block=b, policy=p) for p in ("first", "largest")]
        specs += [Spec("DWT", k, block=b, wave=w) for w in cfg.wavelets]
    specs += [
        Spec(kind, r, block=b) for r in cfg.ranks if r <= c for kind in ("Spatial PCA", "Block SVD")
    ]
    # One-variable-at-a-time sensitivity grids use a common retention fraction.
    for kind in ("DCT", "DWT"):
        base = Spec(kind, max(1, b // 8), block=b, wave="db4")
        specs += [replace(base, bits=z) for z in cfg.coeff_bits]
        specs += [replace(base, energy=e) for e in cfg.energies]
        specs += [replace(base, block=L, k=max(1, L // 8)) for L in cfg.blocks]
        specs.append(replace(base, policy="spike band"))
        if kind == "DWT":
            specs.extend([replace(base, entropy=True), replace(base, soft=True)])
            specs += [replace(base, level=j) for j in cfg.levels if j <= pywt.dwt_max_level(b, 8)]
    return list(dict.fromkeys(specs))
