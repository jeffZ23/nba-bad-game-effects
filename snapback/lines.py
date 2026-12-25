"""Simulated sportsbook lines, used until real ones are available."""
import numpy as np
import pandas as pd

FEATURES = ["form_long", "form_short", "last_points", "min_short", "opp_def", "home", "b2b"]


def to_half(x):
    """Books hang half-point lines so that a bet can never tie."""
    return np.floor(x) + 0.5


def _design(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(df)), df[FEATURES].to_numpy(float)])


def fit_median(df: pd.DataFrame, iterations: int = 60) -> np.ndarray:
    """Median regression by reweighted least squares. A line sits at the median."""
    X, y = _design(df), df["points"].to_numpy(float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iterations):
        w = 1 / np.sqrt(np.maximum(np.abs(y - X @ beta), 0.05))
        beta = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
    return beta


def add_lines(df: pd.DataFrame, warmup: int = 2, only=None) -> pd.DataFrame:
    """Add the line_* columns. `smart` for a season is fitted on earlier seasons only."""
    out = df[df["eligible"]].copy()
    out["fair"] = np.nan
    seasons = sorted(out["season"].unique())
    for season in seasons[warmup:]:
        if only is not None and season != only:
            continue
        train = out[(out["season"] < season) & out["points"].notna()]
        now = out["season"] == season
        out.loc[now, "fair"] = _design(out[now]) @ fit_median(train)
    out["line_baseline"] = to_half(out["baseline"])
    out["line_last5"] = to_half(out["last5"])
    out["line_smart"] = to_half(out["fair"])
    return out
