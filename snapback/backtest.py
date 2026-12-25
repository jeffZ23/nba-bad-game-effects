"""Measure what happens in the game after an unusual one."""
import numpy as np
import pandas as pd

BREAK_EVEN = {"-110": 0.524, "2-leg 3x": 0.577}
DEV, HOLDOUT = range(2020, 2026), range(2026, 2100)
LINES = ["line_baseline", "line_last5", "line_smart"]


def hits(d: pd.DataFrame, line: str, overreaction: float = 0.0) -> pd.Series:
    """Did the bet win? Bad game means Over, hot game means Under.

    `overreaction` moves the line further toward the last game, in our favour.
    """
    over = d["event"] == "bad"
    level = d[line] + np.where(over, -overreaction, overreaction)
    return pd.Series(np.where(over, d["points"] > level, d["points"] < level), index=d.index)


def interval(win: pd.Series, player: pd.Series, draws: int = 1000) -> tuple[float, float]:
    """95% bootstrap interval, resampling whole players since their games are related."""
    g = win.groupby(player).agg(["sum", "count"]).to_numpy(float)
    pick = np.random.default_rng(0).integers(0, len(g), (draws, len(g)))
    rate = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return tuple(np.quantile(rate, [0.025, 0.975]))


def slices(d: pd.DataFrame) -> dict[str, pd.Series]:
    """The fixed list of cuts. Adding cuts after seeing results invites false finds."""
    bad, hot = d["event"] == "bad", d["event"] == "hot"
    tough, soft = d["opp_def"] <= -3, d["opp_def"] >= 3
    return {
        "BAD -> Over: all": bad,
        "  star": bad & (d["tier"] == "star"),
        "  star, poor shooting": bad & (d["tier"] == "star") & (d["cause"] == "shooting"),
        "  star, few shots": bad & (d["tier"] == "star") & (d["cause"] == "volume"),
        "  star, short minutes": bad & (d["tier"] == "star") & (d["cause"] == "minutes"),
        "  star, next opp soft": bad & (d["tier"] == "star") & soft,
        "HOT -> Under: all": hot,
        "  rookie": hot & (d["tier"] == "rookie"),
        "  non-star": hot & (d["tier"] != "star"),
        "  non-star, tough opp": hot & (d["tier"] != "star") & tough,
        "  non-star, back-to-back": hot & (d["tier"] != "star") & (d["b2b"] == 1),
    }


def summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, mask in slices(d).items():
        s = d[mask]
        if len(s) < 30:
            continue
        lo, hi = interval(hits(s, "line_smart"), s["player_id"])
        rows.append({
            "slice": name, "games": len(s), "normal": s["baseline"].mean(),
            "last": s["last_points"].mean(), "next": s["points"].mean(),
            "win_baseline": hits(s, "line_baseline").mean(), "win_last5": hits(s, "line_last5").mean(),
            "win_smart": hits(s, "line_smart").mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows).set_index("slice")


def needed(d: pd.DataFrame, step: float = 0.5, top: float = 8) -> pd.DataFrame:
    """How far past the smart line a book must move before the bet breaks even."""
    rows = []
    for name, mask in slices(d).items():
        s = d[mask]
        if len(s) < 30:
            continue
        row = {"slice": name}
        for label, target in BREAK_EVEN.items():
            row[label] = next((x for x in np.arange(0, top + step, step)
                               if hits(s, "line_smart", x).mean() >= target), np.nan)
        rows.append(row)
    return pd.DataFrame(rows).set_index("slice")


def control(d: pd.DataFrame) -> pd.Series:
    """Over rate after ordinary games. Near 50% means the simulated line is fair."""
    n = d[d["event"] == "none"]
    return pd.Series({c: (n["points"] > n[c]).mean() for c in LINES})


def split(d: pd.DataFrame, seasons) -> pd.DataFrame:
    return d[d["season"].isin(seasons) & d["points"].notna() & d["fair"].notna() & d["last5"].notna()]


def report(lined: pd.DataFrame) -> str:
    pct = "{:.1%}".format
    out = []
    for title, seasons in (("DEVELOPMENT 2020-2025", DEV), ("HOLDOUT 2026-now", HOLDOUT)):
        d = split(lined, seasons)
        t = summary(d)
        t["95% range"] = [f"{pct(a)} to {pct(b)}" for a, b in zip(t.pop("lo"), t.pop("hi"))]
        fmt = {c: pct for c in t if c.startswith("win_")} | {c: "{:.1f}".format for c in ("normal", "last", "next")}
        out += [f"\n=== {title}: {len(d):,} player-games ===",
                "Over rate after ordinary games: "
                + ", ".join(f"{k[5:]} {pct(v)}" for k, v in control(d).items()),
                t.to_string(formatters=fmt),
                "\nPoints a book must overshoot the smart line before break-even:",
                needed(d).to_string(na_rep="8+")]
    return "\n".join(out)
