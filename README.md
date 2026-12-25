# Snapback

Finds NBA players likely to snap back in the game after an unusually bad
(bet Over) or unusually good (bet Under) scoring night. Points only for now.

```bash
pip install -e ".[dev]"
snapback fetch                      # download or update box scores
snapback backtest                   # measure the effect, about 10 seconds
snapback picks                      # today's watchlist
snapback picks --kalshi             # compare with live Kalshi lines
snapback picks --polymarket         # compare with live Polymarket lines (both flags work together)
snapback picks --lines lines.csv    # compare with lines you typed in (columns: player,book,line)
snapback kalshi-fetch               # save past Kalshi prices (slow, stop and rerun freely)
snapback kalshi-backtest            # profit or loss at those real prices
```

Every real line compared is kept in `data/line_log.csv`.

Polymarket books are often thin and one-sided hours before tip-off, so its
`line` is the points total at which buying that side right now, fee included,
costs the same as a -110 bet. "No fair price" means nobody is offering one.
"Priced as OUT" means the market expects the player to sit. **On Polymarket an
Over loses if the player never takes the court**; Kalshi settles at a fair price
instead. Only live prices are supported, not past ones.

Kalshi publishes settled player-points markets for free, back to December 2025.
Its request quota is per IP address, so run `kalshi-fetch` on your own computer:
shared cloud addresses are usually out of quota. PrizePicks blocks programs, so
type its lines into a CSV. Kalshi strikes are 5 points apart; the tool works out
the 50% point from all strikes before comparing.

## What the data says so far

These results use simulated lines, so nothing here proves profit. Run
`kalshi-fetch` and `kalshi-backtest` for the answer at real prices.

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
