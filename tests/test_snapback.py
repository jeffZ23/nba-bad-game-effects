import http.client
import io

import numpy as np
import pandas as pd
import pytest

from snapback import backtest, features, kalshi, lines, picks, polymarket


def make_box(points, minutes=None, fga=None, player_id=1, start="2025-11-01", season=2026):
    n = len(points)
    return pd.DataFrame({
        "game_id": np.arange(n) + player_id * 1000, "season": season,
        "date": pd.date_range(start, periods=n, freq="2D"),
        "player_id": player_id, "player": f"P{player_id}", "team_id": 1, "team": "AAA",
        "opp_id": 2, "opp": "BBB", "minutes": minutes or [34.0] * n,
        "points": np.array(points, float), "fga": fga or [18.0] * n, "fta": 5.0,
        "opp_score": 110.0, "home": 1.0})


STEADY = [22, 26, 24, 23, 25, 27, 21, 24, 25, 23, 24, 26]


def test_bad_game_flags_the_next_game_only():
    f = features.build(make_box(STEADY + [6, 25, 24]))
    assert f["event"].tolist()[12:] == ["none", "bad", "none"]
    assert f.loc[13, "cause"] == "shooting"
    assert f.loc[13, "baseline"] == pytest.approx(24, abs=1)


def test_hot_game():
    f = features.build(make_box(STEADY + [45, 25]))
    assert f.loc[13, "event"] == "hot"


@pytest.mark.parametrize("minutes,fga,cause", [(12.0, 5.0, "minutes"), (34.0, 7.0, "volume")])
def test_cause(minutes, fga, cause):
    f = features.build(make_box(STEADY + [6, 25], [34.0] * 12 + [minutes, 34.0], [18.0] * 12 + [fga, 18.0]))
    assert f.loc[13, "cause"] == cause


def test_no_leakage_from_the_predicted_game():
    cols = ["baseline", "base_sd", "form_long", "last5", "last_z", "event", "cause", "opp_def", *lines.FEATURES]
    a = features.build(make_box(STEADY + [6, 25]))
    changed = make_box(STEADY + [6, 60])
    changed.loc[13, ["minutes", "fga", "opp_score"]] = [48, 40, 160]
    pd.testing.assert_series_equal(a.loc[13, cols], features.build(changed).loc[13, cols])


def test_long_gap_is_not_an_event():
    box = make_box(STEADY + [6, 25])
    box.loc[13, "date"] += pd.Timedelta(days=30)
    assert features.build(box).loc[13, "event"] == "none"


def test_players_do_not_mix():
    f = features.build(pd.concat([make_box(STEADY + [6]), make_box([5] * 13, player_id=2)]))
    assert f[f.player_id == 2]["n_prior"].tolist() == list(range(13))
    assert f[f.player_id == 2]["last_points"].iloc[0] != 6


def test_half_lines_never_push():
    assert lines.to_half(np.array([24.0, 24.9])).tolist() == [24.5, 24.5]


def test_median_regression_ignores_outliers():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(4000, len(lines.FEATURES))), columns=lines.FEATURES)
    df["points"] = 20 + 3 * df["form_long"] + rng.normal(size=4000)
    df.loc[:300, "points"] += 100
    beta = lines.fit_median(df)
    assert beta[0] == pytest.approx(20, abs=0.3)
    assert beta[1] == pytest.approx(3, abs=0.2)


def test_smart_line_never_trains_on_its_own_season():
    rng = np.random.default_rng(1)
    parts = [make_box(rng.poisson(24, 40), season=s, start=f"{s-1}-11-01", player_id=p)
             for s in (2024, 2025, 2026) for p in (1, 2, 3)]
    box = pd.concat(parts, ignore_index=True)
    box["game_id"] += box["season"] * 100000
    f = features.build(box)
    before = lines.add_lines(f)
    f.loc[f.season == 2026, "points"] += 50
    after = lines.add_lines(f)
    mask = before.season == 2026
    np.testing.assert_allclose(before[mask]["fair"], after[mask]["fair"])


def test_hit_rate_direction_and_shift():
    d = pd.DataFrame({"event": ["bad", "bad", "hot", "hot"], "points": [25, 20, 20, 25],
                      "line_x": [22.5] * 4, "player_id": [1, 2, 3, 4]})
    assert backtest.hits(d, "line_x").tolist() == [True, False, True, False]
    # Book overreacts by 3: Over line drops to 19.5, Under line rises to 25.5.
    assert backtest.hits(d, "line_x", overreaction=3).all()


def test_verdicts_and_name_matching():
    watch = pd.DataFrame({"player": ["Luka Dončić", "P.J. Hot"], "bet": ["Over", "Under"],
                          "single_line": [27.5, 16.5], "parlay_line": [26.5, 18.5]})
    book = pd.DataFrame({"player": ["Luka Doncic", "Luka Doncic", "PJ Hot", "PJ Hot"], "book": "x",
                         "line": [28.5, 27.5, 18.5, 15.5]})
    assert picks.compare(watch, book)["verdict"].tolist() == ["pass", "single", "single or parlay", "pass"]


def test_upcoming_rows_have_no_outcome_and_count_missed_games():
    box = pd.concat([make_box(STEADY), make_box(STEADY[:10], player_id=2)], ignore_index=True)
    schedule = pd.DataFrame({"game_id": [9], "game_date": ["2025-12-01"], "home_id": [2], "away_id": [1],
                             "home_abbreviation": ["BBB"], "away_abbreviation": ["AAA"]})
    r = picks.upcoming(box, schedule, pd.Timestamp("2025-12-01"), 2026).set_index("player")
    assert r["missed"].to_dict() == {"P1": 0, "P2": 2}
    assert (r["home"] == 0).all() and "points" not in r


def test_kalshi_ticker():
    assert kalshi.event_ticker(pd.Timestamp("2026-12-25"), "SA", "NY") == "KXNBAPTS-26DEC25SASNYK"


def test_kalshi_uses_only_quotes_from_before_tip(monkeypatch):
    tip = pd.Timestamp("2026-12-24T03:30Z")
    end = int(tip.timestamp())

    def candle(ts, price):
        return {"end_period_ts": ts, "yes_bid": {"close_dollars": price}, "yes_ask": {"close_dollars": price}}

    market = {"ticker": "T", "no_sub_title": "A B: 10+", "floor_strike": 9.5, "result": "yes"}
    reply = {"markets": [
        {"market_ticker": "T", "candlesticks": [candle(end - 1800, "0.50"), candle(end + 1800, "0.99")]}]}
    monkeypatch.setattr(kalshi, "get", lambda path, **q: reply)
    assert kalshi.before_tip([market], tip) == [
        {"player": "A B", "strike": 9.5, "bid": 0.5, "ask": 0.5, "result": "yes"}]


def test_kalshi_bets_pay_the_ask_and_drop_voids():
    day = pd.Timestamp("2026-12-01")
    q = pd.DataFrame({"date": day, "player": ["A B", "A B", "C D"], "strike": [19.5, 24.5, 9.5],
                      "bid": [0.48, 0.20, 0.5], "ask": [0.52, 0.24, 0.52], "result": ["no", "no", "scalar"]})
    m = kalshi.bets(pd.DataFrame({"date": day, "player": ["A B", "C D"]}), q)
    assert m["strike"].tolist() == [19.5]
    assert m["over_cost"].iloc[0] == pytest.approx(0.52 + 0.07 * 0.52 * 0.48)
    assert m["under_won"].iloc[0] == 1


def test_kalshi_implied_line_reads_the_whole_ladder():
    # 9.5 trades at 65%, so the market's coin-flip number is well above 9.5.
    q = pd.DataFrame({"date": pd.Timestamp("2026-12-25"), "player": ["A B"] * 3 + ["C D"], "strike": [9.5, 14.5, 19.5, 9.5],
                      "bid": [0.64, 0.34, 0.1, 0.60], "ask": [0.66, 0.36, 0.12, 0.62], "result": ""})
    m = kalshi.main_line(q).set_index("player")
    assert m.loc["A B", "implied"] == pytest.approx(12.0)
    assert np.isnan(m.loc["C D", "implied"])  # one-sided ladder: do not guess


def pm_market(player, line, bid, ask, **extra):
    return {"sportsMarketType": "points", "question": f"{player}: Points O/U {line}", "line": line, "bestBid": bid,
            "bestAsk": ask, "outcomes": '["Yes", "No"]', "acceptingOrders": True, "closed": False,
            "feesEnabled": True, "feeSchedule": {"rate": 0.05, "exponent": 1}, **extra}


def pm_lines(*markets):
    return polymarket.lines_from(list(markets)).set_index(["player", "side"])


def test_polymarket_slug():
    assert polymarket.slug(pd.Timestamp("2026-12-25"), "SA", "NY") == "nba-sas-nyk-2026-12-25"


def test_polymarket_line_is_what_the_bet_costs_not_the_midpoint():
    d = pm_lines(pm_market("A B", 9.5, 0.03, 0.70), pm_market("A B", 14.5, 0.03, 0.40))
    # Cost with fee: 0.7105 at 9.5 and 0.412 at 14.5, so 0.524 falls between them.
    assert d.loc[("A B", "Over"), "line"] == pytest.approx(9.5 + 5 * (0.7105 - 0.524) / (0.7105 - 0.412), abs=0.01)
    assert np.isnan(d.loc[("A B", "Under"), "line"])
    assert d.loc[("A B", "Under"), "note"] == "no fair price"


def test_polymarket_under_uses_the_bid():
    d = pm_lines(pm_market("A B", 9.5, 0.68, 0.70), pm_market("A B", 14.5, 0.38, 0.40))
    # An Under costs more at a lower strike and is worse than the midpoint of about 12.8.
    assert 12 < d.loc[("A B", "Under"), "line"] > d.loc[("A B", "Over"), "line"] - 1
    assert d.loc[("A B", "Under"), "price"] == pytest.approx(1 - 0.38)


def test_polymarket_flags_a_player_priced_as_out():
    d = pm_lines(*[pm_market("Luka Dončić", x, 0.001, 0.01) for x in (9.5, 14.5, 33.5)])
    assert d["line"].isna().all()
    assert (d["note"] == "priced as OUT").all()


def test_polymarket_skips_other_and_closed_markets():
    d = polymarket.lines_from([pm_market("A B", 9.5, 0.4, 0.5, closed=True), pm_market("A B", 9.5, 0.4, 0.5, sportsMarketType="rebounds")])
    assert d.empty


def test_compare_uses_only_the_matching_side():
    watch = pd.DataFrame({"player": ["A B"], "bet": ["Over"], "single_line": [12.0], "parlay_line": [11.0]})
    book = pd.DataFrame({"player": ["A B", "A B"], "book": "polymarket", "line": [11.5, 20.0], "side": ["Over", "Under"]})
    m = picks.compare(watch, book)
    assert m["line"].tolist() == [11.5] and m["verdict"].tolist() == ["single"]


def test_log_keeps_its_columns_when_lines_have_sides(tmp_path):
    f = tmp_path / "log.csv"
    day = pd.Timestamp("2026-12-25")
    picks.log_lines(pd.DataFrame({"player": ["A"], "book": ["x"], "line": [9.5]}), day, f)
    picks.log_lines(pd.DataFrame({"player": ["A", "A"], "book": "polymarket", "line": [9.5, np.nan], "side": ["Over", "Under"]}), day, f)
    log = pd.read_csv(f)
    assert log["book"].tolist() == ["x", "polymarket-over"]


def test_started_games_are_dropped():
    s = pd.DataFrame({"game_id": [1, 2], "game_date_time": pd.to_datetime(["2026-12-25T17:00Z", "2026-12-25T20:00Z"])})
    assert picks.not_started(s, pd.Timestamp("2026-12-25T18:00Z"))["game_id"].tolist() == [2]


def test_kalshi_archived_games_use_the_archive_endpoint(monkeypatch, tmp_path):
    # Kalshi moves old markets: the live endpoint then answers with nothing.
    end = int(pd.Timestamp("2026-04-01T23:00Z").timestamp())
    market = {"ticker": "T", "no_sub_title": "A B: 10+", "floor_strike": 9.5, "result": "yes"}
    candle = {"end_period_ts": end - 1800, "yes_bid": {"close": "0.4800"}, "yes_ask": {"close": "0.5200"}}
    replies = {"/events": {"events": []}, "/markets/candlesticks": {"markets": []},
               "/historical/markets": {"markets": [market]},
               "/historical/markets/T/candlesticks": {"candlesticks": [candle]}}
    monkeypatch.setattr(kalshi, "get", lambda path, **q: replies[path])
    games = pd.DataFrame({"game_date": ["2026-04-01"], "game_date_time": ["2026-04-01T23:00Z"],
                          "away_abbreviation": ["ATL"], "home_abbreviation": ["ORL"]})
    kalshi.collect(games, tmp_path, pd.Timestamp("2026-12-25", tz="UTC"))
    assert kalshi.load(tmp_path)[["strike", "bid", "ask", "result"]].values.tolist() == [[9.5, 0.48, 0.52, "yes"]]


def test_kalshi_retries_a_dropped_connection(monkeypatch):
    replies = [http.client.RemoteDisconnected("closed"), http.client.IncompleteRead(b""), io.BytesIO(b'{"ok": 1}')]

    def urlopen(url, timeout):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(kalshi.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(kalshi.time, "sleep", lambda s: None)
    assert kalshi.get("/x") == {"ok": 1}


def test_kalshi_does_not_mark_a_game_done_when_its_prices_are_missing(monkeypatch, tmp_path):
    market = {"ticker": "T", "no_sub_title": "A B: 10+", "floor_strike": 9.5, "result": "yes"}
    replies = {"/events": {"events": []}, "/historical/markets": {"markets": [market]},
               "/historical/markets/T/candlesticks": {"candlesticks": []}}
    monkeypatch.setattr(kalshi, "get", lambda path, **q: replies[path])
    games = pd.DataFrame({"game_date": ["2026-04-01"], "game_date_time": ["2026-04-01T23:00Z"],
                          "away_abbreviation": ["ATL"], "home_abbreviation": ["ORL"]})
    kalshi.collect(games, tmp_path, pd.Timestamp("2026-12-25", tz="UTC"))
    assert not list(tmp_path.iterdir())


def test_kalshi_says_why_it_gave_up(monkeypatch):
    def urlopen(url, timeout):
        raise http.client.RemoteDisconnected("closed")

    monkeypatch.setattr(kalshi.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(kalshi.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="RemoteDisconnected"):
        kalshi.get("/x")
