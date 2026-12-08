"""Paired session summaries with recording-date cluster bootstrap intervals."""

import re

import numpy as np
import pandas as pd


def day(session):
    match = re.search(r"^(.*?)_(\d{8})(?:_|$)", str(session))
    return match.group(0).rstrip("_") if match else str(session)


def draws(dates, repetitions, seed):
    # Resample entire dates. Keep recordings equally weighted within each replicate.
    groups = pd.factorize(np.asarray(dates))[0]
    blocks = [np.flatnonzero(groups == k) for k in range(groups.max() + 1)]
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(blocks), size=(repetitions, len(blocks)))
    batches = {}
    for draw in sampled:
        ix = np.concatenate([blocks[k] for k in draw])
        batches.setdefault(len(ix), []).append(ix)
    return [np.stack(batch) for batch in batches.values()]


def summarize(table, seeds, tolerance=0.02, repetitions=10000, seed=42, flagged=()):
    """Percentile intervals are exploratory. Seeds are repetitions within recordings."""
    sd = seeds.groupby(["session", "method"]).test_r2.std()
    output = []
    cache = {}
    for decoder, g in table.groupby("decoder"):
        raw = g[g.method == "Raw"].set_index("session").test_r2
        subsets = {"all": raw.index, "nonnegative_raw": raw.index[raw >= 0]}
        if set(flagged).intersection(raw.index):
            subsets["omit_original_failures"] = raw.index.difference(flagged)
        for scope, selected in subsets.items():
            for method, frame in g[g.session.isin(selected)].groupby("method"):
                frame = frame.sort_values("session")
                dates = tuple(map(day, frame.session))
                if dates not in cache and len(set(dates)) > 1:
                    cache[dates] = draws(dates, repetitions, seed)
                row = {
                    "decoder": decoder,
                    "scope": scope,
                    "method": method,
                    "n": len(frame),
                    "dates": len(set(dates)),
                    "parent": frame.reference.iloc[0],
                    "wins": int((frame.delta_from_raw > 0).sum()),
                    "passes": int((frame.delta_from_raw >= -tolerance).sum()),
                    "pass_fraction": float((frame.delta_from_raw >= -tolerance).mean()),
                    "q1": frame.test_r2.quantile(0.25),
                    "q3": frame.test_r2.quantile(0.75),
                    "median_seed_sd": np.nan,
                }
                if decoder == "LSTM":
                    keys = pd.MultiIndex.from_frame(frame[["session", "method"]])
                    values = sd.reindex(keys).dropna()
                    if len(values):
                        row["median_seed_sd"] = values.median()
                for column, label in [
                    ("test_r2", "median_r2"),
                    ("delta_from_raw", "delta_raw"),
                    ("delta_r2", "delta_parent"),
                ]:
                    values = frame[column].to_numpy()
                    row[label] = np.median(values)
                    lo = hi = np.nan
                    if dates in cache:
                        medians = np.concatenate(
                            [np.median(values[ix], axis=1) for ix in cache[dates]]
                        )
                        lo, hi = np.percentile(medians, [2.5, 97.5])
                    row[label + "_low"], row[label + "_high"] = lo, hi
                output.append(row)
    return pd.DataFrame(output)
