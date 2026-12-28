"""Turn box scores into one row per player-game holding only pre-game information.

Prefix `last_` describes the player's previous game, judged against the baseline
that existed before it. Nothing in a row uses the game being predicted, apart
from the outcome columns `points` and `minutes`.
"""
import numpy as np
import pandas as pd

HALFLIFE = 15
MIN_PRIOR_GAMES = 10
BAD_Z, HOT_Z = -1.25, 1.5
MIN_BASELINE, MIN_MINUTES, STAR = 10, 20, 20
MAX_GAP_DAYS = 10
SHORT = 0.75


def _defence(box: pd.DataFrame) -> pd.DataFrame:
    """Points a team allowed relative to league average, before each game."""
    g = box.drop_duplicates(["game_id", "team_id"])[["season", "date", "game_id", "team_id", "opp_score"]]
    g = g.sort_values(["date", "game_id"])
    played = g.dropna(subset=["opp_score"])
    league = played.groupby("season")["opp_score"].transform(lambda s: s.expanding().mean())
    g["rel"] = g["opp_score"] - league
    g["opp_def"] = g.groupby(["season", "team_id"])["rel"].transform(
        lambda s: s.shift().ewm(halflife=20, min_periods=5).mean())
    return g[["game_id", "team_id", "opp_def"]].rename(columns={"team_id": "opp_id"})


def build(box: pd.DataFrame) -> pd.DataFrame:
    df = box.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)
    df = df.merge(_defence(box), on=["game_id", "opp_id"], how="left")
    df["opp_def"] = df["opp_def"].fillna(0.0)
    by = df["player_id"]

    def lag(s, n=1):
        return s.groupby(by).shift(n)

    def ewm(col, halflife, stat="mean"):
        return df.groupby("player_id")[col].transform(
            lambda s: getattr(s.ewm(halflife=halflife), stat)())

    df["n_prior"] = df.groupby("player_id").cumcount()
    form = ewm("points", HALFLIFE)
    # Known before this game.
    df["form_long"] = lag(form)
    df["form_short"] = lag(ewm("points", 4))
    df["min_short"] = lag(ewm("minutes", 4))
    df["last5"] = lag(df.groupby("player_id")["points"].transform(lambda s: s.rolling(5, 5).mean()))
    for col in ("points", "minutes", "fga", "date", "season", "opp"):
        df[f"last_{col}"] = lag(df[col])
    # Known before the previous game: what "normal" meant when it was played.
    df["baseline"] = lag(form, 2)
    df["base_sd"] = lag(ewm("points", HALFLIFE, "std"), 2)
    df["base_min"] = lag(ewm("minutes", HALFLIFE), 2)
    df["base_fga"] = lag(ewm("fga", HALFLIFE), 2)

    df["rest"] = (df["date"] - df["last_date"]).dt.days
    df["b2b"] = (df["rest"] == 1).astype(float)
    df["last_z"] = (df["last_points"] - df["baseline"]) / df["base_sd"]
    first = df.groupby("player_id")["season"].transform("min")
    rookie = (first == df["season"]) & (first > df["season"].min())
    df["tier"] = np.select([df["baseline"] >= STAR, rookie], ["star", "rookie"], "regular")
    df["eligible"] = (
        (df["n_prior"] >= MIN_PRIOR_GAMES + 1) & (df["baseline"] >= MIN_BASELINE)
        & (df["base_min"] >= MIN_MINUTES) & (df["base_sd"] > 0)
        & (df["last_season"] == df["season"]) & (df["rest"] <= MAX_GAP_DAYS))
    df["event"] = np.select(
        [df["eligible"] & (df["last_z"] <= BAD_Z), df["eligible"] & (df["last_z"] >= HOT_Z)],
        ["bad", "hot"], "none")
    df["cause"] = np.select(
        [df["event"] != "bad", df["last_minutes"] < SHORT * df["base_min"],
         df["last_fga"] < SHORT * df["base_fga"]],
        ["", "minutes", "volume"], "shooting")
    return df
