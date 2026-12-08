"""Validation-only operating point selection."""

import pandas as pd


def decisions(scores, tol, fraction):
    records = []
    for session, s in scores.groupby("session", sort=False):
        s = s.set_index("method")
        raw = s.loc["Raw"]
        for rule, cut, test_cut in [
            ("absolute", raw.validation_r2 - tol, raw.test_r2 - tol),
            ("relative", raw.validation_r2 * fraction, raw.test_r2 * fraction),
        ]:
            if rule == "relative" and (raw.validation_r2 <= 0 or raw.test_r2 <= 0):
                continue
            for scope, candidates in [("All", s), ("Waveform", s[s.experiment == "I"])]:
                eligible = candidates[candidates.validation_r2 >= cut].sort_values(
                    ["kbps", "validation_r2"], ascending=[True, False]
                )
                chosen = eligible.iloc[0]
                records.append(
                    {
                        "session": session,
                        "scope": scope,
                        "rule": rule,
                        "method": chosen.name,
                        "kbps": chosen.kbps,
                        "ratio": chosen.ratio,
                        "raw_test_r2": raw.test_r2,
                        "test_r2": chosen.test_r2,
                        "test_drop": raw.test_r2 - chosen.test_r2,
                        "test_pass": chosen.test_r2 >= test_cut,
                    }
                )
    return pd.DataFrame(records)
