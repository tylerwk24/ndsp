import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from ..evaluation import channel_correlation


def designs(parts, cfg):
    return [
        np.lib.stride_tricks.sliding_window_view(
            x[cfg.warmup_bins :], cfg.history_bins, axis=0
        ).reshape(len(x) - cfg.warmup_bins - cfg.history_bins + 1, -1)
        for x in parts
    ]


def bounded_inputs(parts, cfg):
    """Fit one bound per feature on aligned training frames before lag expansion."""
    skip = cfg.warmup_bins + cfg.history_bins - 1
    train = parts[0][skip:].astype(float)
    center, scale = train.mean(0), train.std(0)
    scale[scale < 1e-10] = 1.0
    bounds = (center - cfg.z_limit * scale, center + cfg.z_limit * scale)
    limited = [np.clip(part, *bounds) for part in parts]
    stats = {}
    for name, raw, safe in zip(("train", "validation", "test"), parts, limited, strict=True):
        mask = raw[skip:] != safe[skip:]
        stats[name + "_clip_fraction"] = float(mask.mean())
        stats[name + "_clipped_frames"] = float(mask.any(axis=1).mean())
    stats["test_max_abs_z"] = float(np.max(np.abs((parts[-1][skip:] - center) / scale)))
    return limited, bounds, stats


def fit_decoder(x, y, cfg):
    x, bounds, stats = bounded_inputs(x, cfg)
    a, b, c = designs(x, cfg)
    scaler = StandardScaler().fit(a)
    a, b, c = [scaler.transform(part) for part in (a, b, c)]
    scaler.bounds_ = bounds
    best = -np.inf
    for alpha in cfg.ridge_alphas:
        model = Ridge(alpha=alpha, solver="cholesky").fit(a, y[0])
        score = r2_score(y[1], model.predict(b))
        if score > best:
            best, selected = score, model
    pred = selected.predict(c)
    xy = r2_score(y[2], pred, multioutput="raw_values")
    true = y[2]
    norm = np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1)
    ok = (norm > 0) & (np.linalg.norm(true, axis=1) >= cfg.direction_min_speed)
    angle = np.arccos(np.clip(np.sum(pred[ok] * true[ok], axis=1) / norm[ok], -1, 1))
    scores = dict(
        validation_r2=best,
        test_r2=xy.mean(),
        test_r2_x=xy[0],
        test_r2_y=xy[1],
        alpha=selected.alpha,
        velocity_rmse=np.sqrt(np.mean((true - pred) ** 2)),
        velocity_corr=channel_correlation(true, pred),
        direction_deg=np.degrees(angle).mean() if len(angle) else np.nan,
        **stats,
    )
    return scores, pred, (scaler, selected)


def frozen_score(x, y, trained, cfg):
    z = trained[0].transform(designs([np.clip(x, *trained[0].bounds_)], cfg)[0])
    return r2_score(y, trained[1].predict(z))


def _ridge_arrays(trained):
    scaler, model = trained
    return {
        "ridge_bounds": np.asarray(scaler.bounds_),
        "ridge_mean": scaler.mean_,
        "ridge_scale": scaler.scale_,
        "ridge_coef": model.coef_,
        "ridge_intercept": model.intercept_,
    }


def _restore_ridge(arrays):
    # Only transform and predict are needed for the fixed-decoder control.
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler, model = StandardScaler(), Ridge()
    scaler.bounds_ = arrays.pop("ridge_bounds")
    scaler.mean_ = arrays.pop("ridge_mean")
    scaler.scale_ = arrays.pop("ridge_scale")
    model.coef_ = arrays.pop("ridge_coef")
    model.intercept_ = arrays.pop("ridge_intercept")
    scaler.n_features_in_ = len(scaler.mean_)
    model.n_features_in_ = model.coef_.shape[1]
    return scaler, model
