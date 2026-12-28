"""Real Kalshi player-points prices: today's, and past ones as they stood before tip-off.

Public read-only endpoints. No account, no orders.
"""
import http.client
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest
from .picks import _key

API = "https://api.elections.kalshi.com/trade-api/v2"
FIRST_DAY = pd.Timestamp("2025-12-01")
TEAMS = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
MAX_SPREAD = 0.06
TRIES = 60


def get(path: str, **query) -> dict:
    """GET that waits as long as Kalshi asks. The quota is per IP address, often shared."""
    url = f"{API}{path}?{urllib.parse.urlencode(query)}"
    why = None
    for _ in range(TRIES):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            why = e
            time.sleep(float(e.headers.get("x-ratelimit-reset") or 2) + random.random())
        except (OSError, http.client.HTTPException) as e:  # dropped or timed out
            why = e
            time.sleep(2)
    raise RuntimeError(f"Gave up after {TRIES} tries, last error {why!r}: {url}")


def event_ticker(day: pd.Timestamp, away: str, home: str) -> str:
    return f"KXNBAPTS-{day:%y%b%d}".upper() + TEAMS.get(away, away) + TEAMS.get(home, home)


def recent_markets() -> dict[str, list[dict]]:
    """Every settled game Kalshi has not archived yet. Far cheaper than asking per game."""
    found, cursor = {}, ""
    while True:
        page = get("/events", series_ticker="KXNBAPTS", status="settled", with_nested_markets="true",
                   limit=200, **({"cursor": cursor} if cursor else {}))
        found |= {e["event_ticker"]: e.get("markets", []) for e in page["events"]}
        cursor = page.get("cursor")
        if not cursor:
            return found


def _row(m: dict, bid, ask) -> dict:
    return {"player": m["no_sub_title"].rsplit(":", 1)[0], "strike": float(m["floor_strike"]),
            "bid": float(bid), "ask": float(ask), "result": m.get("result", "")}


def _candles(names: list[str], archived: bool, **window) -> dict[str, list[dict]]:
    """Hourly quotes per market. Archived markets are only served one at a time."""
    if archived:
        return {t: get(f"/historical/markets/{t}/candlesticks", **window)["candlesticks"] for t in names}
    found = {}
    for i in range(0, len(names), 100):
        got = get("/markets/candlesticks", market_tickers=",".join(names[i:i + 100]), **window)
        found |= {m["market_ticker"]: m["candlesticks"] for m in got.get("markets", [])}
    return found


def before_tip(listed: list[dict], tip: pd.Timestamp, archived: bool = False) -> list[dict]:
    """The last hourly quote that closed at or before tip-off, for every strike."""
    markets = {m["ticker"]: m for m in listed}
    close = "close" if archived else "close_dollars"  # both are dollar strings
    end, rows = int(tip.timestamp()), []
    for ticker, candles in _candles(list(markets), archived, start_ts=end - 6 * 3600, end_ts=end,
                                    period_interval=60).items():
        candles = [c for c in candles if c["end_period_ts"] <= end
                   and c["yes_bid"].get(close) and c["yes_ask"].get(close)]
        if candles:
            last = max(candles, key=lambda c: c["end_period_ts"])
            rows.append(_row(markets[ticker], last["yes_bid"][close], last["yes_ask"][close]))
    return rows


def collect(schedule: pd.DataFrame, folder: Path, now: pd.Timestamp) -> None:
    """Save pre-game prices for finished games, newest first. Safe to stop and rerun."""
    folder.mkdir(parents=True, exist_ok=True)
    recent = recent_markets()
    s = schedule.assign(day=pd.to_datetime(schedule["game_date"]), tip=pd.to_datetime(schedule["game_date_time"], utc=True))
    s = s[(s["day"] >= FIRST_DAY) & (s["tip"] < now - pd.Timedelta(hours=12))].sort_values("tip", ascending=False)
    for n, g in enumerate(s.itertuples(), 1):
        event = event_ticker(g.day, g.away_abbreviation, g.home_abbreviation)
        path = folder / f"{event}.json"
        if path.exists():
            continue
        archived = not recent.get(event)
        listed = get("/historical/markets", event_ticker=event, limit=1000).get("markets", []) if archived else recent[event]
        rows = before_tip(listed, g.tip, archived)
        if rows or not listed:
            path.write_text(json.dumps({"date": str(g.day.date()), "rows": rows}))
        else:
            print(f"No prices before tip-off, will retry next time: {event}", file=sys.stderr, flush=True)
        if n % 25 == 0:
            print(f"{n}/{len(s)} {event}", file=sys.stderr, flush=True)


def load(folder: Path) -> pd.DataFrame:
    parts = []
    for f in folder.glob("*.json"):
        d = json.loads(f.read_text())
        parts += [{"date": d["date"], **r} for r in d["rows"]]
    out = pd.DataFrame(parts, columns=["date", "player", "strike", "bid", "ask", "result"])
    return out.assign(date=pd.to_datetime(out["date"]))


def _implied(ladder: pd.DataFrame) -> float:
    """The points total the market prices at 50%, read between neighbouring strikes."""
    g = ladder.sort_values("mid")
    if not g["mid"].iloc[0] <= 0.5 <= g["mid"].iloc[-1]:
        return np.nan
    return float(np.interp(0.5, g["mid"], g["strike"]))


def main_line(quotes: pd.DataFrame) -> pd.DataFrame:
    """Per player and day, the tradable strike priced closest to a coin flip.

    Strikes are 5 points apart, so compare `implied`, not `strike`, with other lines.
    """
    q = quotes[(quotes["bid"] > 0) & (quotes["ask"] < 1) & (quotes["ask"] - quotes["bid"] <= MAX_SPREAD + 1e-9)].copy()
    q["mid"] = (q["bid"] + q["ask"]) / 2
    q["off"] = (q["mid"] - 0.5).abs()
    q["k"] = q["player"].map(_key)
    if q.empty:
        return q.assign(implied=np.nan)
    implied = q.groupby(["date", "k"])[["mid", "strike"]].apply(_implied).rename("implied")
    q = q[q["off"] <= 0.2].join(implied, on=["date", "k"])
    return q.sort_values("off").drop_duplicates(["date", "k"])


def fee(price):
    """Kalshi's standard taker fee per $1 contract, before rounding to a cent per order."""
    return 0.07 * price * (1 - price)


def bets(lined: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """Join events to real prices. Pays the ask, plus the fee."""
    m = lined.assign(k=lined["player"].map(_key)).merge(
        main_line(quotes).drop(columns="player"), on=["date", "k"])
    m = m[m["result"].isin(["yes", "no"])].copy()
    for side, cost, won in (("over", m["ask"], m["result"] == "yes"), ("under", 1 - m["bid"], m["result"] == "no")):
        m[f"{side}_cost"] = cost + fee(cost)
        m[f"{side}_won"] = won.astype(float)
    return m


def report(m: pd.DataFrame) -> str:
    """Return per dollar staked at real prices, against betting ordinary games the same way."""
    bad, hot, none = (m["event"] == e for e in ("bad", "hot", "none"))
    gap = m["implied"] - m["fair"]
    cuts = {
        "Over after BAD: all": (bad, "over"), "  star": (bad & (m["tier"] == "star"), "over"),
        "  line 1+ below smart": (bad & (gap <= -1), "over"),
        "Under after HOT: all": (hot, "under"), "  non-star": (hot & (m["tier"] != "star"), "under"),
        "  line 1+ above smart": (hot & (gap >= 1), "under"),
        "Control: Over, ordinary": (none, "over"), "Control: Under, ordinary": (none, "under"),
    }
    rows = []
    for name, (mask, side) in cuts.items():
        s = m[mask]
        if len(s) < 20:
            continue
        won, cost = s[f"{side}_won"], s[f"{side}_cost"]
        lo, hi = backtest.interval(won - cost, s["player_id"])
        rows.append({"bet": name, "bets": len(s), "won": f"{won.mean():.1%}", "needed": f"{cost.mean():.1%}",
                     "edge": f"{(won - cost).mean():+.1%}", "95% range": f"{lo:+.1%} to {hi:+.1%}",
                     "return": f"{(won.sum() / cost.sum() - 1):+.1%}",
                     "line vs smart": round((s["implied"] - s["fair"]).mean(), 2)})
    days = f"{m['date'].min():%Y-%m-%d} to {m['date'].max():%Y-%m-%d}"
    return f"Real Kalshi prices before tip-off, {days}, fees included\n" + (
        pd.DataFrame(rows).to_string(index=False) if rows else "Not enough games collected yet.")


def today(schedule: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Live lines in the shape `picks --lines` uses."""
    s = schedule[pd.to_datetime(schedule["game_date"]) == day]
    rows = []
    for g in s.itertuples():
        event = event_ticker(day, g.away_abbreviation, g.home_abbreviation)
        rows += [_row(m, m["yes_bid_dollars"], m["yes_ask_dollars"])
                 for m in get("/markets", event_ticker=event, limit=1000).get("markets", []) if m["status"] == "active"]
    q = pd.DataFrame(rows, columns=["player", "strike", "bid", "ask", "result"]).assign(date=day)
    q = main_line(q)
    return q.dropna(subset=["implied"]).assign(book="kalshi", line=q["implied"].round(1), over_price=q["ask"], under_price=1 - q["bid"])[
        ["player", "book", "line", "strike", "over_price", "under_price"]]
