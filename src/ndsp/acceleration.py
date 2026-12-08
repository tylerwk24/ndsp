"""Optional transfer-inclusive DCT benchmark and a one-family disk cache."""

from statistics import median
from time import perf_counter

import numpy as np
from scipy import fft


def cpu(x, inverse=False):
    return (fft.idct if inverse else fft.dct)(x, axis=1, norm="ortho")


def gpu(x, inverse=False):
    import cupy as cp
    from cupyx.scipy import fft as cf

    return cp.asnumpy((cf.idct if inverse else cf.dct)(cp.asarray(x), axis=1, norm="ortho"))


def choose_backend(mode, block, channels, samples):
    if mode not in ("cpu", "auto", "cuda"):
        raise ValueError("Use cpu, auto or cuda")
    if mode == "cpu":
        return "cpu", "CPU selected"
    try:
        x = np.random.default_rng(0).standard_normal(
            (max(1, samples // block), block, channels), dtype=np.float32
        )
        np.testing.assert_allclose(gpu(x), cpu(x), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(gpu(gpu(x), True), x, atol=2e-5, rtol=2e-5)

        def measure(fn):
            times = []
            for _ in range(3):
                t = perf_counter()
                fn(fn(x), True)
                times.append(perf_counter() - t)
            return median(times)

        host, device = measure(cpu), measure(gpu)
        return (
            "cuda" if mode == "cuda" or device < host else "cpu",
            f"DCT round trip incl. transfers: CPU {host * 1000:.2f} ms, CUDA {device * 1000:.2f} ms",
        )
    except Exception as exc:
        if mode == "cuda":
            raise RuntimeError(
                "CUDA unavailable or failed numerical checks. Use auto or cpu."
            ) from exc
        return "cpu", f"CPU fallback: {str(exc)[:180]}"


class Coefficients:
    """Reuse one transform per tile across k. Charge its original cost to each codec."""

    def __init__(self, stream, enabled):
        self.stream = stream
        self.enabled = enabled
        self.family = None
        self.offsets = {}
        self.adjust = 0.0
        self.tile = 0

    def get(self, family, compute):
        if not self.enabled:
            return compute()
        stream = self.stream
        if family != self.family:
            stream.seek(0)
            stream.truncate()
            self.family, self.offsets = family, {}
        start = perf_counter()
        if self.tile in self.offsets:
            offset, cost = self.offsets[self.tile]
            stream.seek(offset)
            values = np.load(stream, allow_pickle=False)
        else:
            values = compute()
            cost = perf_counter() - start
            stream.seek(0, 2)
            self.offsets[self.tile] = stream.tell(), cost
            np.save(stream, values, allow_pickle=False)
        self.adjust = cost - (perf_counter() - start)
        return values
