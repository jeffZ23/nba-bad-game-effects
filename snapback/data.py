"""Load box scores and the schedule from the open hoopR NBA dataset (CC BY 4.0)."""
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

REPO = "https://github.com/sportsdataverse/hoopR-nba-data"
FIRST_SEASON = 2017  # seasons are named by the year they end
BOX = "nba/player_box/parquet/player_box_{}.parquet"
SCHEDULE = "nba/schedules/parquet/nba_schedule_{}.parquet"
COLUMNS = {
    "game_id": "game_id", "season": "season", "game_date": "date",
    "athlete_id": "player_id", "athlete_display_name": "player",
    "team_id": "team_id", "team_abbreviation": "team",
    "opponent_team_id": "opp_id", "opponent_team_abbreviation": "opp",
    "home_away": "home_away", "minutes": "minutes", "points": "points",
    "field_goals_attempted": "fga", "free_throws_attempted": "fta",
    "opponent_team_score": "opp_score",
}


def current_season(today: pd.Timestamp) -> int:
    return today.year + (today.month >= 10)


def fetch(root: Path, last_season: int) -> None:
    """Clone or update only the files we need. The full repository is far larger."""
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}

    def git(*args):
        subprocess.run(["git", *args], check=True, env=env)

    clone = root / "hoopR-nba-data"
    if not (clone / ".git").exists():
        if clone.exists():
            shutil.rmtree(clone)
        root.mkdir(parents=True, exist_ok=True)
        git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO, str(clone))
    else:
        git("-C", str(clone), "fetch", "--depth", "1", "origin", "HEAD")
        git("-C", str(clone), "update-ref", "--no-deref", "HEAD", "FETCH_HEAD")
    listed = subprocess.run(
        ["git", "-C", str(clone), "ls-tree", "-r", "--name-only", "HEAD", "nba/player_box", "nba/schedules"],
        check=True, env=env, capture_output=True, text=True).stdout.split()
    wanted = [BOX.format(y) for y in range(FIRST_SEASON, last_season + 1)]
    wanted += [SCHEDULE.format(y) for y in range(FIRST_SEASON, last_season + 1)]
    git("-C", str(clone), "checkout", "HEAD", "--", *[f for f in wanted if f in listed])


def clean_box(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per player per game actually played, without All-Star teams."""
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    games = df.groupby(["season", "team_id"])["game_id"].transform("nunique")
    most = df.groupby("season")["game_id"].transform("nunique") * 2 / 30
    df = df[(games >= most * 0.4) & (df["minutes"] > 0)].dropna(subset=["player_id", "points"])
    df["player_id"] = df["player_id"].astype("int64")
    df["home"] = (df.pop("home_away") == "home").astype(float)
    return df.sort_values(["date", "game_id", "player_id"]).reset_index(drop=True)


def load_box(root: Path) -> pd.DataFrame:
    files = sorted((root / "hoopR-nba-data/nba/player_box/parquet").glob("player_box_*.parquet"))
    if not files:
        raise SystemExit("No data yet. Run: snapback fetch")
    return clean_box(pd.concat([pd.read_parquet(f, columns=list(COLUMNS)) for f in files]))


def load_schedule(root: Path, season: int) -> pd.DataFrame:
    return pd.read_parquet(root / "hoopR-nba-data" / SCHEDULE.format(season))
