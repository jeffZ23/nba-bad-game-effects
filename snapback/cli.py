import argparse
from pathlib import Path

import pandas as pd

from . import backtest, data, features, kalshi, lines, picks, polymarket


def main() -> None:
    p = argparse.ArgumentParser(prog="snapback", description="NBA points snap-back finder")
    p.add_argument("--data", type=Path, default=Path("data"), help="data folder")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download or update box scores")
    sub.add_parser("backtest", help="measure the effect on past seasons")
    q = sub.add_parser("picks", help="list players due to snap back")
    q.add_argument("--date", type=pd.Timestamp, help="US Eastern date, default today")
    q.add_argument("--lines", type=Path, help="CSV of real lines: player,book,line")
    q.add_argument("--kalshi", action="store_true", help="compare with live Kalshi lines")
    q.add_argument("--polymarket", action="store_true", help="compare with live Polymarket lines")
    sub.add_parser("kalshi-fetch", help="save past Kalshi prices (slow, resumable)")
    sub.add_parser("kalshi-backtest", help="profit or loss at real Kalshi prices")
    a = p.parse_args()

    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    if a.cmd == "fetch":
        return data.fetch(a.data, data.current_season(today))
    if a.cmd == "kalshi-fetch":
        years = range(data.current_season(kalshi.FIRST_DAY), data.current_season(today) + 1)
        games = pd.concat([data.load_schedule(a.data, y) for y in years])
        return kalshi.collect(games, a.data / "kalshi", pd.Timestamp.now(tz="UTC"))
    box = data.load_box(a.data)
    if a.cmd == "backtest":
        return print(backtest.report(lines.add_lines(features.build(box))))
    if a.cmd == "kalshi-backtest":
        lined = lines.add_lines(features.build(box)).dropna(subset=["points", "fair"])
        return print(kalshi.report(kalshi.bets(lined, kalshi.load(a.data / "kalshi"))))

    day = a.date or today
    season = data.current_season(day)
    schedule = data.load_schedule(a.data, season)
    watch = picks.watchlist(box, schedule, day, season)
    print(f"Box scores up to {box.loc[box['date'] < day, 'date'].max():%Y-%m-%d}. Watchlist for {day:%Y-%m-%d}:")
    print(watch.drop(columns="date").round(1).to_string(index=False) if len(watch) else "Nobody qualifies.")
    books = [pd.read_csv(a.lines)] if a.lines else []
    ahead = picks.not_started(schedule, pd.Timestamp.now(tz="UTC"))
    if a.kalshi:
        books.append(kalshi.today(ahead, day))
    if a.polymarket:
        books.append(polymarket.today(ahead, day))
    if books:
        book = pd.concat(books)
        picks.log_lines(book, day, a.data / "line_log.csv")
        found = picks.compare(watch, book)
        cols = ["player", "bet", "book", "line", "line_smart", "verdict"]
        cols += [c for c in ("strike", "price", "over_price", "under_price", "note") if c in found]
        print("\nAgainst real lines:")
        print(found[cols].to_string(index=False, na_rep="") if len(found) else "No listed player is on the watchlist.")
        if a.polymarket:
            print("\nPolymarket: if a player does not take the court, Over loses.")


if __name__ == "__main__":
    main()
