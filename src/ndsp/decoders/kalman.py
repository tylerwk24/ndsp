"""Causal linear Gaussian velocity decoder for the saved NDSP feature streams."""

import json
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from ndsp.cache import session_lock
from ndsp.recovery import checkpoint, commit, read, recover

from .lstm import canonical, parent
from .ridge import bounded_inputs


@dataclass
class VelocityKF:
    center: np.ndarray
    scale: np.ndarray
    velocity_mean: np.ndarray
    transition: np.ndarray
    process: np.ndarray
    initial: np.ndarray
    projection: np.ndarray
    information: np.ndarray

    @classmethod
    def fit(cls, features, velocity, shrinkage):
        """Estimate dynamics and observations using aligned training frames only."""
        if not 0 <= shrinkage <= 1:
            raise ValueError("Observation shrinkage must be between zero and one.")
        x = np.asarray(features, dtype=float)
        y = np.asarray(velocity, dtype=float)
        if y.shape != (len(x), 2) or len(x) < 3:
            raise ValueError("Need at least three aligned XY training frames.")
        center, scale = x.mean(0), x.std(0)
        scale[scale < 1e-10] = 1.0
        z = (x - center) / scale
        mean = y.mean(0)
        v = y - mean
        transition = np.linalg.lstsq(v[:-1], v[1:], rcond=None)[0].T
        residual = v[1:] - v[:-1] @ transition.T
        floor = max(float(v.var()), 1.0) * 1e-9 * np.eye(2)
        process = residual.T @ residual / len(residual) + floor
        initial = v.T @ v / len(v) + floor

        # z = H v + noise. Shrink off-diagonal residual covariances for correlated channels.
        h = np.linalg.lstsq(v, z, rcond=None)[0].T
        error = z - v @ h.T
        noise = error.T @ error / len(error)
        noise = (1 - shrinkage) * noise + shrinkage * np.diag(noise.diagonal())
        noise.flat[:: len(noise) + 1] += 1e-7
        # Factor R once. Each exact information-form update then solves only a 2x2 system.
        projection = cho_solve(cho_factor(noise), h)
        return cls(center, scale, mean, transition, process, initial, projection, h.T @ projection)

    def predict(self, features):
        """Reset to the training prior for each split. No observed test velocity or smoothing."""
        observations = ((features - self.center) / self.scale) @ self.projection
        state = np.zeros(2)
        covariance = self.initial.copy()
        result = np.empty_like(observations)
        eye = np.eye(2)
        for i, observation in enumerate(observations):
            posterior = np.linalg.solve(eye + covariance @ self.information, covariance)
            posterior = (posterior + posterior.T) * 0.5
            state += posterior @ (observation - self.information @ state)
            result[i] = state + self.velocity_mean
            state = self.transition @ state
            covariance = self.transition @ posterior @ self.transition.T + self.process
        return result


def score_stream(x, sizes, targets, cfg, shrinkage):
    safe, _, stats = bounded_inputs(np.split(x, np.cumsum(sizes)[:-1]), cfg)
    parts = [v[cfg.warmup_bins :] for v in safe]
    skip = cfg.history_bins - 1
    if any(len(v) - skip != len(y) for v, y in zip(parts, targets, strict=True)):
        raise ValueError("KF and ridge scoring endpoints differ.")
    model = VelocityKF.fit(parts[0][skip:], targets[0], shrinkage)
    # Use the same initial complete frames as ridge for context, then score identical bins.
    validation = model.predict(parts[1])[skip:]
    prediction = model.predict(parts[2])[skip:]
    xy = r2_score(targets[2], prediction, multioutput="raw_values")
    return (
        dict(
            validation_r2=r2_score(targets[1], validation),
            test_r2=xy.mean(),
            test_r2_x=xy[0],
            test_r2_y=xy[1],
            **stats,
        ),
        prediction,
    )


def run_kalman(paths, scores, cfg, shrinkage, out):
    """Fit once per distinct stream. Cache each result independently of waveform processing."""
    from IPython.display import HTML, display

    out = Path(out)
    settings = {
        "state": ["vx", "vy"],
        "shrinkage": shrinkage,
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    signature = json.dumps(settings, sort_keys=True, indent=2)
    (out / "kalman_plan.json").write_text(signature, encoding="utf8")
    key = sha256(signature.encode()).hexdigest()[:16]
    progress = display(HTML("Preparing Kalman inputs…"), display_id=True)
    rows = []
    with threadpool_limits(limits=1):
        for session, path in paths.items():
            path = Path(path)
            folder = path / "kalman" / key
            folder.mkdir(parents=True, exist_ok=True)
            sizes = json.loads((path / "settings.json").read_text(encoding="utf8"))[
                "bins_per_split"
            ]
            with np.load(path / "traces.npz", allow_pickle=False) as archive:
                targets = [archive[k] for k in ("target_train", "target_validation", "observed")]
            methods = scores.loc[scores.session == session, "method"]
            for source in dict.fromkeys(map(canonical, methods)):
                file = checkpoint(folder, source)
                with session_lock(file.with_suffix(".lock")):
                    cached = recover(folder, source)
                    if cached is None:
                        x = read(checkpoint(path / "inputs", source))["x"]
                        start = perf_counter()
                        row, prediction = score_stream(x, sizes, targets, cfg, shrinkage)
                        row["wall_s"] = perf_counter() - start
                        commit(folder, source, row, {"prediction": prediction})
                    else:
                        row, _ = cached
                for method in methods:
                    if canonical(method) == source:
                        rows.append(
                            dict(
                                row,
                                session=session,
                                method=method,
                                input_method=source,
                                checkpoint=str(file),
                            )
                        )
                progress.update(
                    HTML(
                        f"Kalman · {escape(session)} · {escape(source)}<br>"
                        f"<progress value='{len(rows)}' max='{len(scores)}'></progress> "
                        f"{len(rows)}/{len(scores)}"
                    )
                )
    result = scores[["session", "method", "experiment", "family", "kbps", "ratio"]].merge(
        pd.DataFrame(rows), on=["session", "method"], validate="one_to_one"
    )
    if len(result) != len(scores):
        raise ValueError("Missing Kalman results for one or more ridge conditions.")
    result.to_csv(out / "kalman_scores.csv", index=False)
    return result


def comparison(ridge, kalman, lstm, tolerance):
    """One row per recording, representation and decoder. average LSTM seeds within each session."""
    cols = ["session", "method", "test_r2"]
    frames = [ridge[cols].assign(decoder="Ridge"), kalman[cols].assign(decoder="Kalman")]
    if lstm is not None:
        averaged = lstm.groupby(["session", "method"], as_index=False).test_r2.mean()
        frames.append(averaged.assign(decoder="LSTM"))
    table = pd.concat(frames, ignore_index=True)
    lookup = table.set_index(["session", "decoder", "method"]).test_r2
    if not lookup.index.is_unique:
        raise ValueError("Duplicate session, decoder or method")
    table["reference"] = table.method.map(parent)
    for column, references in (("reference_r2", table.reference), ("raw_r2", ["Raw"] * len(table))):
        keys = pd.MultiIndex.from_arrays([table.session, table.decoder, references])
        table[column] = lookup.loc[keys].to_numpy()
    table["delta_r2"] = table.test_r2 - table.reference_r2
    table["delta_from_raw"] = table.test_r2 - table.raw_r2
    table["within_raw_tolerance"] = table.delta_from_raw >= -tolerance
    return table
