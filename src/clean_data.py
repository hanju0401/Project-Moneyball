"""Clean raw NBA game logs into a typed, consistently named CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "player_game_logs.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "clean_player_game_logs.csv"


NUMERIC_COLUMNS = [
    "MIN",
    "FGM",
    "FGA",
    "FG_PCT",
    "FG3M",
    "FG3A",
    "FG3_PCT",
    "FTM",
    "FTA",
    "FT_PCT",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF",
    "PTS",
    "PLUS_MINUS",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean raw NBA player game logs.")
    parser.add_argument("--input", default=str(RAW_PATH), help="Raw CSV input path.")
    parser.add_argument("--output", default=str(PROCESSED_PATH), help="Clean CSV output path.")
    return parser.parse_args()


def resolve_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [column.strip().upper() for column in df.columns]

    if df.columns.duplicated().any():
        normalized = pd.DataFrame(index=df.index)
        for column in dict.fromkeys(df.columns):
            matches = df.loc[:, df.columns == column]
            if matches.shape[1] == 1:
                normalized[column] = matches.iloc[:, 0]
            else:
                normalized[column] = matches.bfill(axis=1).iloc[:, 0]
        df = normalized

    return df


def clean_game_logs(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)

    required_columns = {"PLAYER_ID", "GAME_ID", "GAME_DATE", "MATCHUP", "PTS"}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df["GAME_ID"] = df["GAME_ID"].astype(str)
    df["PLAYER_ID"] = pd.to_numeric(df["PLAYER_ID"], errors="coerce").astype("Int64")
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "TEAM_ABBREVIATION" not in df.columns:
        df["TEAM_ABBREVIATION"] = df["MATCHUP"].astype(str).str.extract(r"^([A-Z]{2,3})")

    df = df.dropna(subset=["PLAYER_ID", "GAME_DATE", "PTS"])
    df = df.drop_duplicates(subset=["PLAYER_ID", "GAME_ID"], keep="first")
    df = df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    return df


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)

    df = pd.read_csv(input_path)
    cleaned = clean_game_logs(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    print(f"Saved clean data: {output_path} ({len(cleaned)} rows)")


if __name__ == "__main__":
    main()
