import argparse
from pathlib import Path

import pandas as pd

from . import backtest, data, features, lines, picks


def main() -> None:
    p = argparse.ArgumentParser(prog="snapback", description="NBA points snap-back finder")
    p.add_argument("--data", type=Path, default=Path("data"), help="data folder")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download or update box scores")
    sub.add_parser("backtest", help="measure the effect on past seasons")
    q = sub.add_parser("picks", help="list players due to snap back")
    q.add_argument("--date", type=pd.Timestamp, help="US Eastern date, default today")
    q.add_argument("--lines", type=Path, help="CSV of real lines: player,book,line")
    a = p.parse_args()

    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    if a.cmd == "fetch":
        return data.fetch(a.data, data.current_season(today))
    box = data.load_box(a.data)
    if a.cmd == "backtest":
        return print(backtest.report(lines.add_lines(features.build(box))))

    day = a.date or today
    season = data.current_season(day)
    watch = picks.watchlist(box, data.load_schedule(a.data, season), day, season)
    print(f"Box scores up to {box.loc[box['date'] < day, 'date'].max():%Y-%m-%d}. Watchlist for {day:%Y-%m-%d}:")
    print(watch.drop(columns="date").round(1).to_string(index=False) if len(watch) else "Nobody qualifies.")
    if a.lines:
        book = pd.read_csv(a.lines)
        picks.log_lines(book, day, a.data / "line_log.csv")
        found = picks.compare(watch, book)
        cols = ["player", "bet", "book", "line", "line_smart", "verdict"]
        print("\nAgainst real lines:")
        print(found[cols].to_string(index=False) if len(found) else "No listed player is on the watchlist.")


if __name__ == "__main__":
    main()
