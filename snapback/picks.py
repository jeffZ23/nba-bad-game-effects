"""Daily watchlist: who is due to snap back today, and what line makes it worth it."""
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import features, lines

# Points past the smart line needed to break even, rounded up from the backtest.
EDGE = {"bad": {"single": 1.0, "parlay": 2.0}, "hot": {"single": 1.0, "parlay": 3.0}}


def upcoming(box: pd.DataFrame, schedule: pd.DataFrame, day: pd.Timestamp, season: int) -> pd.DataFrame:
    """Rows without an outcome, one per player whose team plays on `day`."""
    s = schedule[pd.to_datetime(schedule["game_date"]) == day]
    sides = [pd.DataFrame({
        "game_id": s["game_id"].astype("int64"), "team_id": s[f"{a}_id"].astype("int64"),
        "opp_id": s[f"{b}_id"].astype("int64"), "opp": s[f"{b}_abbreviation"], "home": float(a == "home")})
        for a, b in (("home", "away"), ("away", "home"))]
    past = box[(box["date"] < day) & (box["season"] == season)]
    latest = past.sort_values("date").drop_duplicates("player_id", keep="last")
    rows = latest[["player_id", "player", "team_id", "team", "date"]].merge(pd.concat(sides), on="team_id")
    dates = past.drop_duplicates(["team_id", "date"]).groupby("team_id")["date"].apply(list)
    rows["missed"] = [sum(d > last for d in dates[t]) for t, last in zip(rows["team_id"], rows["date"])]
    return rows.assign(date=day, season=season)


def not_started(schedule: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """In-play prices already know part of the result, so never compare against them."""
    return schedule[pd.to_datetime(schedule["game_date_time"], utc=True) > now]


def watchlist(box: pd.DataFrame, schedule: pd.DataFrame, day: pd.Timestamp, season: int) -> pd.DataFrame:
    rows = upcoming(box, schedule, day, season)
    f = features.build(pd.concat([box[box["date"] < day], rows], ignore_index=True))
    d = lines.add_lines(f, only=season)
    d = d[(d["date"] == day) & (d["event"] != "none") & d["fair"].notna()].copy()
    over = d["event"] == "bad"
    d["bet"] = np.where(over, "Over", "Under")
    sign = np.where(over, -1, 1)
    for kind in ("single", "parlay"):
        d[f"{kind}_line"] = d["line_smart"] + sign * d["event"].map(lambda e: EDGE[e][kind])
    return d.sort_values("last_z", key=abs, ascending=False)[[
        "date", "player", "team", "opp", "tier", "bet", "cause", "last_points", "last_minutes", "baseline",
        "b2b", "opp_def", "missed", "line_smart", "single_line", "parlay_line"]].reset_index(drop=True)


def _key(name: str) -> str:
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return "".join(c for c in plain.lower() if c.isalnum())


def compare(watch: pd.DataFrame, book: pd.DataFrame) -> pd.DataFrame:
    """Join real lines (player, book, line) and say which clear the bar."""
    m = watch.assign(k=watch["player"].map(_key)).merge(
        book.assign(k=book["player"].map(_key)).drop(columns="player"), on="k").drop(columns="k")
    if "side" in m:  # some books quote Over and Under separately
        m = m[m["side"].isna() | (m["side"] == m["bet"])].reset_index(drop=True)
    over = m["bet"] == "Over"

    def clears(col):
        return np.where(over, m["line"] <= m[col], m["line"] >= m[col])

    m["verdict"] = np.select([clears("parlay_line"), clears("single_line")], ["single or parlay", "single"], "pass")
    return m


def log_lines(book: pd.DataFrame, day: pd.Timestamp, path: Path) -> None:
    """Keep every real line seen, so a true backtest becomes possible later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    book = book.dropna(subset=["line"])
    if "side" in book:
        book = book.assign(book=book["book"] + ("-" + book["side"].str.lower()).fillna(""))
    book.assign(date=day.date(), logged_at=pd.Timestamp.now(tz="UTC").isoformat())[
        ["date", "player", "book", "line", "logged_at"]].to_csv(
        path, mode="a", header=not path.exists(), index=False)
