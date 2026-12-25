"""Live Polymarket player-points prices.

Public read-only endpoint. No account, no orders. Order books are often thin and
one-sided hours before tip-off, so midpoints mean little. Each side is judged by
what it costs to buy right now, fee included.

Unlike Kalshi, a player who never takes the court settles as "No": Over loses.
"""
import gzip
import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .backtest import BREAK_EVEN
from .kalshi import TEAMS

API = "https://gamma-api.polymarket.com/events"
COLUMNS = ["player", "book", "side", "line", "strike", "price", "note"]
OUT_ASK = 0.05


def slug(day: pd.Timestamp, away: str, home: str) -> str:
    return f"nba-{TEAMS.get(away, away)}-{TEAMS.get(home, home)}-{day:%Y-%m-%d}".lower()


def get(event: str) -> list[dict]:
    """All markets of one game. An unlisted game has none."""
    request = urllib.request.Request(f"{API}?{urllib.parse.urlencode({'slug': event})}",
                                     headers={"Accept-Encoding": "gzip", "User-Agent": "snapback"})
    with urllib.request.urlopen(request, timeout=30) as r:
        body = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
    return [m for e in json.loads(body) for m in e.get("markets", [])]


def _quote(m: dict) -> dict:
    schedule = (m.get("feeSchedule") or {}) if m.get("feesEnabled") else {}
    rate, power = schedule.get("rate", 0.0), schedule.get("exponent", 1)
    row = {"player": m["question"].split(":")[0], "strike": float(m["line"])}
    # Buying "No" means taking the other side of the best "Yes" bid.
    for side, price in (("Over", m.get("bestAsk")), ("Under", 1 - m["bestBid"] if m.get("bestBid") else None)):
        ok = price is not None and 0 < price < 1
        row[f"{side}_price"] = price if ok else np.nan
        row[f"{side}_cost"] = price + rate * (price * (1 - price)) ** power if ok else np.nan
    return row


def _side(ladder: pd.DataFrame, side: str) -> dict:
    """The line at which this side costs the same as an ordinary -110 bet."""
    if (ladder["Over_price"] <= OUT_ASK).all():
        return {"line": np.nan, "strike": np.nan, "price": np.nan, "note": "priced as OUT"}
    g = ladder.dropna(subset=[f"{side}_cost"]).sort_values(f"{side}_cost")
    cost, target = g[f"{side}_cost"].to_numpy(), BREAK_EVEN["-110"]
    if not len(g) or not cost[0] <= target <= cost[-1]:
        return {"line": np.nan, "strike": np.nan, "price": np.nan, "note": "no fair price"}
    near = g.iloc[np.abs(cost - target).argmin()]
    return {"line": round(float(np.interp(target, cost, g["strike"])), 2),
            "strike": near["strike"], "price": near[f"{side}_price"], "note": ""}


def lines_from(markets: list[dict]) -> pd.DataFrame:
    quotes = pd.DataFrame([_quote(m) for m in markets if m.get("sportsMarketType") == "points"
                           and m.get("acceptingOrders") and not m.get("closed")])
    if quotes.empty:
        return pd.DataFrame(columns=COLUMNS)
    return pd.DataFrame([{"player": player, "book": "polymarket", "side": side, **_side(g, side)}
                         for player, g in quotes.groupby("player") for side in ("Over", "Under")])[COLUMNS]


def today(schedule: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Live lines in the shape `picks --lines` uses, one row per player and side."""
    games = schedule[pd.to_datetime(schedule["game_date"]) == day]
    return lines_from([m for g in games.itertuples()
                       for m in get(slug(day, g.away_abbreviation, g.home_abbreviation))])
