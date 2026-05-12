"""Create model-ready NBA player points prediction features."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from nba_reference import (
        get_player_name_map,
        get_team_id_to_abbreviation_map,
        get_team_name_to_abbreviation_map,
        normalize_name,
    )
except ImportError:  # Allows `import src.feature_engineering` from the project root.
    from src.nba_reference import (
        get_player_name_map,
        get_team_id_to_abbreviation_map,
        get_team_name_to_abbreviation_map,
        normalize_name,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "clean_player_game_logs.csv"
TEAM_CONTEXT_PATH = PROJECT_ROOT / "data" / "raw" / "team_advanced_stats.csv"
FEATURE_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"


PRIOR_FEATURE_COLUMNS = [
    "points_last_3",
    "points_last_5",
    "points_last_10",
    "minutes_last_5",
    "fga_last_5",
    "fg3a_last_5",
    "fta_last_5",
    "season_avg_points_before_game",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build NBA points prediction features.")
    parser.add_argument("--input", default=str(CLEAN_PATH), help="Clean CSV input path.")
    parser.add_argument("--output", default=str(FEATURE_PATH), help="Feature CSV output path.")
    parser.add_argument(
        "--team-context",
        default=str(TEAM_CONTEXT_PATH),
        help="Optional team advanced stats CSV with DEF_RATING and PACE.",
    )
    return parser.parse_args()


def resolve_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def rolling_prior_average(series: pd.Series, window: int) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=1).mean()


def season_prior_average(series: pd.Series) -> pd.Series:
    return series.shift(1).expanding(min_periods=1).mean()


def normalize_team_context_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [column.strip().upper() for column in df.columns]
    return df


def add_matchup_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    matchup = df["MATCHUP"].fillna("").astype(str)

    df["home_away"] = matchup.str.contains(r"\bvs\.?\b", case=False, regex=True).map(
        {True: "HOME", False: "AWAY"}
    )
    df["is_home"] = (df["home_away"] == "HOME").astype(int)
    df["opponent_team"] = matchup.str.extract(r"(?:vs\.?|@)\s+([A-Z]{2,3})", expand=False)
    df["opponent_team"] = df["opponent_team"].fillna("UNKNOWN")

    return df


def add_player_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    player_name_map = get_player_name_map()
    df["PLAYER_NAME"] = df["PLAYER_ID"].astype(int).map(player_name_map).fillna("Unknown")
    return df


def load_team_context(team_context_path: Path) -> pd.DataFrame | None:
    if not team_context_path.exists():
        return None

    team_context = normalize_team_context_columns(pd.read_csv(team_context_path))
    if "TEAM_ABBREVIATION" not in team_context.columns:
        if "TEAM_ID" in team_context.columns:
            id_map = get_team_id_to_abbreviation_map()
            team_context["TEAM_ABBREVIATION"] = (
                pd.to_numeric(team_context["TEAM_ID"], errors="coerce")
                .astype("Int64")
                .map(id_map)
            )
        elif "TEAM_NAME" in team_context.columns:
            name_map = get_team_name_to_abbreviation_map()
            team_context["TEAM_ABBREVIATION"] = (
                team_context["TEAM_NAME"].astype(str).map(lambda value: name_map.get(normalize_name(value)))
            )

    if not {"SEASON", "TEAM_ABBREVIATION"}.issubset(team_context.columns):
        return None

    available_columns = [
        column
        for column in ["SEASON", "TEAM_ABBREVIATION", "DEF_RATING", "PACE"]
        if column in team_context.columns
    ]
    team_context = team_context[available_columns].copy()

    for column in ["DEF_RATING", "PACE"]:
        if column in team_context.columns:
            team_context[column] = pd.to_numeric(team_context[column], errors="coerce")
        else:
            team_context[column] = pd.NA

    team_context = (
        team_context.groupby(["SEASON", "TEAM_ABBREVIATION"], as_index=False)[["DEF_RATING", "PACE"]]
        .mean()
        .rename(
            columns={
                "TEAM_ABBREVIATION": "opponent_team",
                "DEF_RATING": "opponent_defensive_rating",
                "PACE": "opponent_pace",
            }
        )
    )
    return team_context


def add_opponent_context(df: pd.DataFrame, team_context_path: Path) -> pd.DataFrame:
    df = df.copy()
    team_context = load_team_context(team_context_path)
    if team_context is None:
        df["opponent_defensive_rating"] = pd.NA
        df["opponent_pace"] = pd.NA
        return df

    return df.merge(team_context, how="left", on=["SEASON", "opponent_team"])


def add_legacy_aliases(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["HOME_AWAY"] = df["home_away"]
    df["IS_HOME"] = df["is_home"]
    df["OPPONENT"] = df["opponent_team"]
    df["REST_DAYS"] = df["rest_days"]
    df["PLAYER_SEASON_AVG_PTS_BEFORE_GAME"] = df["season_avg_points_before_game"]
    df["LAST_5_GAME_PTS_AVG"] = df["points_last_5"]
    df["LAST_10_GAME_PTS_AVG"] = df["points_last_10"]
    df["LAST_5_MIN_AVG"] = df["minutes_last_5"]
    df["LAST_5_FGA_AVG"] = df["fga_last_5"]
    return df


def create_features(df: pd.DataFrame, team_context_path: Path | None = None) -> pd.DataFrame:
    df = df.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df = df.dropna(subset=["PLAYER_ID", "SEASON", "GAME_DATE", "PTS"])
    df = df.sort_values(["PLAYER_ID", "SEASON", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    for column in ["MIN", "FGA", "FG3A", "FTA"]:
        if column not in df.columns:
            df[column] = pd.NA

    group = df.groupby(["PLAYER_ID", "SEASON"], sort=False)
    df["season_avg_points_before_game"] = group["PTS"].transform(season_prior_average)
    df["points_last_3"] = group["PTS"].transform(lambda series: rolling_prior_average(series, 3))
    df["points_last_5"] = group["PTS"].transform(lambda series: rolling_prior_average(series, 5))
    df["points_last_10"] = group["PTS"].transform(lambda series: rolling_prior_average(series, 10))
    df["minutes_last_5"] = group["MIN"].transform(lambda series: rolling_prior_average(series, 5))
    df["fga_last_5"] = group["FGA"].transform(lambda series: rolling_prior_average(series, 5))
    df["fg3a_last_5"] = group["FG3A"].transform(lambda series: rolling_prior_average(series, 5))
    df["fta_last_5"] = group["FTA"].transform(lambda series: rolling_prior_average(series, 5))

    df = add_matchup_features(df)
    df["rest_days"] = group["GAME_DATE"].diff().dt.days
    df["rest_days"] = df["rest_days"].fillna(0).clip(lower=0)

    team_context_path = team_context_path or TEAM_CONTEXT_PATH
    df = add_opponent_context(df, team_context_path)
    df = add_player_names(df)
    df[PRIOR_FEATURE_COLUMNS] = df[PRIOR_FEATURE_COLUMNS].fillna(0)
    df = add_legacy_aliases(df)

    ordered_columns = [
        "PLAYER_ID",
        "PLAYER_NAME",
        "SEASON",
        "GAME_ID",
        "GAME_DATE",
        "TEAM_ABBREVIATION",
        "MATCHUP",
        "home_away",
        "is_home",
        "opponent_team",
        "rest_days",
        *PRIOR_FEATURE_COLUMNS,
        "opponent_defensive_rating",
        "opponent_pace",
        "HOME_AWAY",
        "IS_HOME",
        "OPPONENT",
        "REST_DAYS",
        "PLAYER_SEASON_AVG_PTS_BEFORE_GAME",
        "LAST_5_GAME_PTS_AVG",
        "LAST_10_GAME_PTS_AVG",
        "LAST_5_MIN_AVG",
        "LAST_5_FGA_AVG",
        "PTS",
    ]
    existing_columns = [column for column in ordered_columns if column in df.columns]
    extra_columns = [column for column in df.columns if column not in existing_columns]

    return df[existing_columns + extra_columns]


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    team_context_path = resolve_path(args.team_context)

    df = pd.read_csv(input_path)
    features = create_features(df, team_context_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)
    print(f"Saved features: {output_path} ({len(features)} rows)")


if __name__ == "__main__":
    main()
