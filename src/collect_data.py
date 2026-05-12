"""Collect raw NBA player game logs with nba_api.

Example:
    python src/collect_data.py --player-ids 2544 201939 --seasons 2022-23 2023-24
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguedashteamstats, playergamelog

try:
    from nba_reference import resolve_player
except ImportError:  # Allows `import src.collect_data` from the project root.
    from src.nba_reference import resolve_player


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_SEASONS = ("2023-24", "2024-25", "2025-26")
TEAM_CONTEXT_PATH = RAW_DIR / "team_advanced_stats.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download NBA player game logs.")
    parser.add_argument(
        "--player-ids",
        nargs="+",
        type=int,
        default=[],
        help="NBA player IDs to collect, for example: 2544 201939",
    )
    parser.add_argument(
        "--players",
        nargs="+",
        default=[],
        help='NBA player names to collect, for example: "Anthony Edwards"',
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=list(DEFAULT_SEASONS),
        help="Season strings accepted by nba_api, for example: 2023-24 2024-25",
    )
    parser.add_argument(
        "--season-type",
        default="Regular Season",
        help='Season type, for example: "Regular Season" or "Playoffs"',
    )
    parser.add_argument(
        "--output",
        default=str(RAW_DIR / "player_game_logs.csv"),
        help="Combined raw CSV output path.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Merge newly collected logs into the existing combined output instead of replacing it.",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0.7,
        help="Seconds to pause between nba_api calls.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Request timeout in seconds.",
    )
    parser.add_argument(
        "--include-team-context",
        action="store_true",
        help="Also collect team advanced stats for opponent pace/defensive rating features.",
    )
    parser.add_argument(
        "--team-context-only",
        action="store_true",
        help="Only collect team advanced stats, without player game logs.",
    )
    parser.add_argument(
        "--team-context-output",
        default=str(TEAM_CONTEXT_PATH),
        help="Team advanced stats CSV output path.",
    )
    args = parser.parse_args()

    if not args.player_ids and not args.players and not args.team_context_only:
        parser.error("Provide --player-ids, --players, or --team-context-only.")

    return args


def safe_name(value: str) -> str:
    return (
        value.strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
    )


def fetch_player_game_log(
    player_id: int,
    season: str,
    season_type: str,
    timeout: int,
) -> pd.DataFrame:
    game_log = playergamelog.PlayerGameLog(
        player_id=player_id,
        season=season,
        season_type_all_star=season_type,
        timeout=timeout,
    )
    df = game_log.get_data_frames()[0]
    if "PLAYER_ID" not in {column.upper() for column in df.columns}:
        df["PLAYER_ID"] = player_id
    df["SEASON"] = season
    df["SEASON_TYPE"] = season_type
    return df


def fetch_team_advanced_stats(season: str, season_type: str, timeout: int) -> pd.DataFrame:
    team_stats = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        season_type_all_star=season_type,
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="PerGame",
        timeout=timeout,
    )
    df = team_stats.get_data_frames()[0]
    df["SEASON"] = season
    df["SEASON_TYPE"] = season_type
    return df


def resolve_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def merge_with_existing_logs(new_data: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    if not output_path.exists():
        return new_data

    existing_data = pd.read_csv(output_path)
    combined = pd.concat([existing_data, new_data], ignore_index=True, sort=False)

    player_id_column = next(
        (column for column in combined.columns if column.upper() == "PLAYER_ID"),
        None,
    )
    game_id_column = next(
        (column for column in combined.columns if column.upper() == "GAME_ID"),
        None,
    )

    if player_id_column and game_id_column:
        combined = combined.drop_duplicates(
            subset=[player_id_column, game_id_column],
            keep="last",
        )
    else:
        combined = combined.drop_duplicates(keep="last")

    return combined.reset_index(drop=True)


def main() -> None:
    args = parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    all_frames: list[pd.DataFrame] = []
    player_ids = list(dict.fromkeys(args.player_ids))

    for player_name in args.players:
        player = resolve_player(player_name)
        player_ids.append(int(player["id"]))
        print(f"Resolved {player_name} -> player_id={player['id']}")

    player_ids = list(dict.fromkeys(player_ids))

    if not args.team_context_only:
        for player_id in player_ids:
            for season in args.seasons:
                print(f"Collecting player_id={player_id}, season={season}")
                df = fetch_player_game_log(
                    player_id=player_id,
                    season=season,
                    season_type=args.season_type,
                    timeout=args.timeout,
                )

                if df.empty:
                    print(f"No rows returned for player_id={player_id}, season={season}")
                else:
                    per_request_path = (
                        RAW_DIR
                        / f"player_{player_id}_{safe_name(season)}_{safe_name(args.season_type)}.csv"
                    )
                    df.to_csv(per_request_path, index=False)
                    print(f"Saved {len(df)} rows to {per_request_path}")
                    all_frames.append(df)

                time.sleep(args.pause)

        if not all_frames:
            raise RuntimeError("No game logs were collected. Check player IDs and seasons.")

        combined = pd.concat(all_frames, ignore_index=True)
        output_path = resolve_path(args.output)
        if args.append:
            combined = merge_with_existing_logs(combined, output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(output_path, index=False)
        print(f"Saved combined raw data: {output_path} ({len(combined)} rows)")

    if args.include_team_context or args.team_context_only:
        team_frames: list[pd.DataFrame] = []
        for season in args.seasons:
            print(f"Collecting team advanced stats, season={season}")
            team_df = fetch_team_advanced_stats(
                season=season,
                season_type=args.season_type,
                timeout=args.timeout,
            )
            team_frames.append(team_df)
            time.sleep(args.pause)

        team_context = pd.concat(team_frames, ignore_index=True)
        team_context_output_path = resolve_path(args.team_context_output)
        team_context_output_path.parent.mkdir(parents=True, exist_ok=True)
        team_context.to_csv(team_context_output_path, index=False)
        print(f"Saved team context: {team_context_output_path} ({len(team_context)} rows)")


if __name__ == "__main__":
    main()
