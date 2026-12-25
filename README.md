# Snapback

Finds NBA players likely to snap back in the game after an unusually bad
(bet Over) or unusually good (bet Under) scoring night. Points only for now.

```bash
pip install -e ".[dev]"
snapback fetch                      # download or update box scores
snapback backtest                   # measure the effect, about 10 seconds
snapback picks                      # today's watchlist
snapback picks --lines lines.csv    # compare with real lines (columns: player,book,line)
```

Real lines passed to `--lines` are kept in `data/line_log.csv`, so a backtest
on real prices becomes possible later.

## What the data says so far

No real historical prop lines were used. Lines are simulated, so nothing here
proves profit.

Holdout results (October 2025 to 23 December 2026; break-even at -110 is 52.4%):

| Situation | Games | Usual | Last game | Next game | Win rate vs last-5 average | Win rate vs smart line |
|---|---|---|---|---|---|---|
| Star after a bad game, Over | 388 | 24.0 | 10.9 | 22.7 | 54.1% | 50.3% |
| Non-star after a hot game, Under | 990 | 13.9 | 27.3 | 15.7 | 61.0% | 48.0% |

- Snapping back is real, but a reasonable line already accounts for it.
- The bet pays only when a book overreacts, by about 1 point for a single bet
  and 2 to 3 for a two-leg parlay paying 3x. `picks` prints those limits.
- A line far from the smart line may reflect news this tool cannot see, such as
  an injury or a teammate being out. Check before trusting it.

Rules and definitions: `docs/superpowers/specs/2026-12-25-snapback-design.md`.

Box scores: [hoopR-nba-data](https://github.com/sportsdataverse/hoopR-nba-data), CC BY 4.0.
