# Snapback: design

**Intent.** Find NBA players whose next-game points are mispriced because their
last game was unusually bad (bet Over) or unusually good (bet Under).

**Goal of this version.** A framework that measures the effect on free data and
prints a daily watchlist. NBA only, points only, player props only.

**Non-goals.** Automatic betting, game markets, rebounds/assists, paid data.

**Anti-goal.** Reporting reversion to the average as if it were profit.

## Approaches

1. Buy historical prop lines: measures real profit, costs money. Deferred.
2. **Simulate the line from box scores (chosen):** free. Can rule ideas out and
   say how wrong a book would have to be, but cannot prove profit.
3. Collect live lines only: free, but no answer for months. Complements 2.

**Update, same day:** Kalshi's settled markets turned out to be public, so a
free backtest at real prices is possible. `kalshi-backtest` takes the strike
nearest 50%, buys at the ask on the last hourly quote before tip-off, adds the
fee, and compares with betting ordinary games the same way. These rules were
fixed before any result was seen.

## Rules (fixed before looking at any result)

- Baseline: exponentially weighted average of points (half-life 15 games), using
  only games before the one being judged. At least 10 prior games.
- Bad game: 1.25+ standard deviations below baseline. Hot game: 1.5+ above.
- Universe: baseline of 10+ points and 20+ minutes. Star: 20+ points.
  Rookie: first season in the data.
- Cause of a bad game, first match wins: `minutes` (under 75% of usual),
  `volume` (shot attempts under 75% of usual), else `shooting`.
- The next game must be in the same season and within 10 days.
- Simulated lines: `baseline` (ignores the last game), `last5` (average of the
  last five), `smart` (median regression on form, last game, minutes, opponent
  defence, home and back-to-back; fitted only on earlier seasons).
- Development: seasons 2020 to 2025. Holdout: 2026 and 2027 to date.
  Seasons are named by the year they end.
- Break-even: 52.4% (-110) and 57.7% (two-leg parlay paying 3x).

## Left for later

Past Polymarket prices, paper-bet ledger, injury reports, rebounds and PRA.
