"""Predict player points and manual line probabilities.

Example:
    python src/predict.py --player "Anthony Edwards" --opponent "Pistons" --line 30.5
"""

from __future__ import annotations

import argparse
import math
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import playergamelog

try:
    from clean_data import clean_game_logs
    from feature_engineering import create_features
    from nba_reference import resolve_player, resolve_team_abbreviation, team_display_name
except ImportError:  # Allows `from src.predict import ...` from the project root.
    from src.clean_data import clean_game_logs
    from src.feature_engineering import create_features
    from src.nba_reference import resolve_player, resolve_team_abbreviation, team_display_name

try:
    from scipy.stats import norm
except ImportError:  # pragma: no cover - scipy is usually installed with scikit-learn.
    norm = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "points_model.pkl"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "predictions.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict NBA player points from manual inputs.")
    parser.add_argument("--input", default=str(FEATURE_PATH), help="Feature CSV input path.")
    parser.add_argument("--model", default=str(MODEL_PATH), help="Trained model pickle path.")
    parser.add_argument("--output", default=str(PREDICTIONS_PATH), help="Batch predictions CSV output path.")
    parser.add_argument("--player", help='Manual prediction player name, for example: "Anthony Edwards".')
    parser.add_argument("--opponent", help='Manual prediction opponent, for example: "Pistons" or "DET".')
    parser.add_argument("--line", type=float, help="Manual PrizePicks points line, for example: 30.5.")
    parser.add_argument("--game-date", help="Optional game date in YYYY-MM-DD format.")
    parser.add_argument(
        "--home-away",
        choices=["HOME", "AWAY", "home", "away", "H", "A"],
        help="Optional home/away setting for the player.",
    )
    parser.add_argument(
        "--latest-per-player",
        action="store_true",
        help="Batch mode only: predict the latest row for each player in the input.",
    )
    parser.add_argument(
        "--no-auto-fetch-history",
        action="store_true",
        help="Manual mode only: fail instead of fetching missing player history from nba_api.",
    )
    return parser.parse_args()


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_model_bundle(model_path: str | Path = MODEL_PATH) -> dict[str, Any]:
    return pickle.loads(resolve_path(model_path).read_bytes())


def load_features(features_path: str | Path = FEATURE_PATH) -> pd.DataFrame:
    df = pd.read_csv(resolve_path(features_path))
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    return df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)


def nba_season_for_date(game_date: pd.Timestamp) -> str:
    year = int(game_date.year)
    if int(game_date.month) >= 10:
        return f"{year}-{str(year + 1)[-2:]}"
    return f"{year - 1}-{str(year)[-2:]}"


def recent_seasons(game_date: str | None = None, count: int = 3) -> list[str]:
    anchor = pd.Timestamp(game_date) if game_date else pd.Timestamp.today()
    current_season = nba_season_for_date(anchor)
    start_year = int(current_season[:4])
    return [f"{year}-{str(year + 1)[-2:]}" for year in range(start_year, start_year - count, -1)]


def normalize_home_away(home_away: str | None) -> tuple[str, float]:
    if home_away is None:
        return "UNKNOWN", 0.5

    value = home_away.strip().upper()
    if value in {"HOME", "H"}:
        return "HOME", 1.0
    if value in {"AWAY", "A"}:
        return "AWAY", 0.0
    raise ValueError("--home-away must be HOME or AWAY when provided.")


def mean_tail(df: pd.DataFrame, column: str, window: int) -> float:
    if column not in df.columns:
        return 0.0
    value = pd.to_numeric(df[column], errors="coerce").tail(window).mean()
    return float(value) if pd.notna(value) else 0.0


def fetch_player_feature_history(
    player_id: int,
    seasons: list[str],
    season_type: str = "Regular Season",
    timeout: int = 30,
    pause: float = 0.7,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    last_error: Exception | None = None

    for season in seasons:
        try:
            game_log = playergamelog.PlayerGameLog(
                player_id=player_id,
                season=season,
                season_type_all_star=season_type,
                timeout=timeout,
            )
            df = game_log.get_data_frames()[0]
        except Exception as exc:  # nba_api/network failures should produce a clean CLI message.
            last_error = exc
            continue

        if not df.empty:
            if "PLAYER_ID" not in {column.upper() for column in df.columns}:
                df["PLAYER_ID"] = player_id
            df["SEASON"] = season
            df["SEASON_TYPE"] = season_type
            frames.append(df)

        time.sleep(pause)

    if not frames:
        detail = f" Last nba_api error: {last_error}" if last_error else ""
        raise RuntimeError(f"No nba_api game logs returned for player_id={player_id}.{detail}")

    raw_history = pd.concat(frames, ignore_index=True)
    clean_history = clean_game_logs(raw_history)
    return create_features(clean_history)


def latest_context_value(
    df: pd.DataFrame,
    opponent_abbreviation: str,
    season: str,
    column: str,
) -> float:
    if column not in df.columns:
        return float("nan")

    context = df[
        (df["opponent_team"] == opponent_abbreviation)
        & (df["SEASON"].astype(str) == str(season))
    ]
    if context.empty:
        context = df[df["opponent_team"] == opponent_abbreviation]

    value = pd.to_numeric(context[column], errors="coerce").dropna().tail(1)
    if value.empty:
        return float("nan")
    return float(value.iloc[0])


def build_manual_feature_row(
    feature_df: pd.DataFrame,
    feature_columns: list[str],
    player_name: str,
    opponent_team: str,
    game_date: str | None,
    home_away: str | None,
    auto_fetch_history: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    player = resolve_player(player_name)
    player_id = int(player["id"])
    opponent_abbreviation = resolve_team_abbreviation(opponent_team)
    opponent_label = team_display_name(opponent_abbreviation)

    player_history = feature_df[feature_df["PLAYER_ID"].astype(int) == player_id].copy()
    used_auto_fetch_history = False
    if player_history.empty:
        if not auto_fetch_history:
            raise ValueError(
                f"No local game-log data found for {player['full_name']} "
                f"(player_id={player_id}). Collect that player first, then rerun cleaning, "
                "feature engineering, and training."
            )
        fetched_features = fetch_player_feature_history(
            player_id=player_id,
            seasons=recent_seasons(game_date),
        )
        used_auto_fetch_history = True
        feature_df = pd.concat([feature_df, fetched_features], ignore_index=True)
        feature_df["GAME_DATE"] = pd.to_datetime(feature_df["GAME_DATE"], errors="coerce")
        player_history = feature_df[feature_df["PLAYER_ID"].astype(int) == player_id].copy()

    parsed_game_date = pd.Timestamp(game_date) if game_date else None
    usable_history = player_history
    if parsed_game_date is not None:
        usable_history = player_history[player_history["GAME_DATE"] < parsed_game_date]
        if usable_history.empty:
            raise ValueError(f"No {player['full_name']} games found before {parsed_game_date.date()}.")

    usable_history = usable_history.sort_values("GAME_DATE")
    latest_row = usable_history.tail(1).iloc[0]
    target_season = nba_season_for_date(parsed_game_date) if parsed_game_date is not None else str(latest_row["SEASON"])
    season_history = usable_history[usable_history["SEASON"].astype(str) == target_season]
    if season_history.empty:
        season_history = usable_history[usable_history["SEASON"].astype(str) == str(latest_row["SEASON"])]

    home_away_value, is_home = normalize_home_away(home_away)
    if parsed_game_date is not None:
        rest_days = max((parsed_game_date - latest_row["GAME_DATE"]).days, 0)
    else:
        rest_days = float(latest_row.get("rest_days", 0))

    feature_values: dict[str, Any] = {
        "season_avg_points_before_game": mean_tail(season_history, "PTS", len(season_history)),
        "points_last_3": mean_tail(usable_history, "PTS", 3),
        "points_last_5": mean_tail(usable_history, "PTS", 5),
        "points_last_10": mean_tail(usable_history, "PTS", 10),
        "minutes_last_5": mean_tail(usable_history, "MIN", 5),
        "fga_last_5": mean_tail(usable_history, "FGA", 5),
        "fg3a_last_5": mean_tail(usable_history, "FG3A", 5),
        "fta_last_5": mean_tail(usable_history, "FTA", 5),
        "is_home": is_home,
        "rest_days": float(rest_days),
        "opponent_defensive_rating": latest_context_value(
            feature_df,
            opponent_abbreviation,
            target_season,
            "opponent_defensive_rating",
        ),
        "opponent_pace": latest_context_value(
            feature_df,
            opponent_abbreviation,
            target_season,
            "opponent_pace",
        ),
        "home_away": home_away_value,
        "opponent_team": opponent_abbreviation,
    }

    model_row = pd.DataFrame([{column: feature_values.get(column, np.nan) for column in feature_columns}])
    context = {
        "player_id": player_id,
        "player_name": player["full_name"],
        "opponent_abbreviation": opponent_abbreviation,
        "opponent_label": opponent_label,
        "target_season": target_season,
        "latest_game_date": latest_row["GAME_DATE"],
        "history_rows": int(len(usable_history)),
        "player_scoring_std": historical_player_std(usable_history),
        "feature_values": feature_values,
        "used_auto_fetch_history": used_auto_fetch_history,
    }
    return model_row, context


def historical_player_std(player_history: pd.DataFrame) -> float:
    points = pd.to_numeric(player_history["PTS"], errors="coerce").dropna().tail(20)
    if len(points) < 2:
        points = pd.to_numeric(player_history["PTS"], errors="coerce").dropna()
    if len(points) < 2:
        return float("nan")
    return float(points.std(ddof=1))


def normal_cdf(value: float) -> float:
    if norm is not None:
        return float(norm.cdf(value))
    return float(0.5 * (1.0 + math.erf(value / math.sqrt(2.0))))


def probability_more_than_line(projected_points: float, points_line: float, uncertainty_std: float) -> tuple[float, float]:
    uncertainty_std = max(float(uncertainty_std), 1.0)
    z_score = (float(points_line) - float(projected_points)) / uncertainty_std
    prob_less = normal_cdf(z_score)
    prob_more = 1.0 - prob_less
    return prob_more, prob_less


def confidence_level(prob_more: float, history_rows: int) -> str:
    edge = abs(prob_more - 0.5)
    if history_rows < 10 or edge < 0.08:
        return "Low"
    if edge < 0.18:
        return "Medium"
    return "High"


def build_main_factors(feature_values: dict[str, Any]) -> list[str]:
    factors = [
        f"Last 5 games points average: {feature_values['points_last_5']:.1f}",
        f"Recent minutes trend: {feature_values['minutes_last_5']:.1f} minutes over last 5",
        (
            "Recent shot attempts: "
            f"{feature_values['fga_last_5']:.1f} FGA, "
            f"{feature_values['fg3a_last_5']:.1f} 3PA, "
            f"{feature_values['fta_last_5']:.1f} FTA over last 5"
        ),
        f"Rest days: {feature_values['rest_days']:.0f}",
    ]

    defensive_rating = feature_values.get("opponent_defensive_rating")
    pace = feature_values.get("opponent_pace")
    if pd.notna(defensive_rating):
        factors.append(f"Opponent defensive rating: {float(defensive_rating):.1f}")
    else:
        factors.append("Opponent defensive rating: unavailable")

    if pd.notna(pace):
        factors.append(f"Opponent pace: {float(pace):.1f}")
    else:
        factors.append("Opponent pace: unavailable")

    return factors


def predict_player_points_probability(
    player_name: str,
    opponent_team: str,
    points_line: float,
    game_date: str | None = None,
    home_away: str | None = None,
    features_path: str | Path = FEATURE_PATH,
    model_path: str | Path = MODEL_PATH,
    auto_fetch_history: bool = True,
) -> dict[str, Any]:
    """Predict expected points and probabilities for a manually entered line."""
    bundle = load_model_bundle(model_path)
    feature_columns = bundle["feature_columns"]
    metrics = bundle.get("metrics", {})
    feature_df = load_features(features_path)

    model_row, context = build_manual_feature_row(
        feature_df=feature_df,
        feature_columns=feature_columns,
        player_name=player_name,
        opponent_team=opponent_team,
        game_date=game_date,
        home_away=home_away,
        auto_fetch_history=auto_fetch_history,
    )

    projected_points = float(bundle["model"].predict(model_row)[0])
    model_error_std = float(metrics.get("residual_std") or metrics.get("rmse") or 1.0)
    player_std = context["player_scoring_std"]
    uncertainty_candidates = [model_error_std]
    if np.isfinite(player_std):
        uncertainty_candidates.append(float(player_std))
    uncertainty_std = max(uncertainty_candidates)

    prob_more, prob_less = probability_more_than_line(projected_points, points_line, uncertainty_std)

    return {
        "player": context["player_name"],
        "opponent": context["opponent_label"],
        "opponent_abbreviation": context["opponent_abbreviation"],
        "line": float(points_line),
        "projected_points": round(projected_points, 1),
        "prob_more": round(prob_more, 2),
        "prob_less": round(prob_less, 2),
        "confidence": confidence_level(prob_more, context["history_rows"]),
        "uncertainty_std": round(float(uncertainty_std), 2),
        "main_factors": build_main_factors(context["feature_values"]),
    }


def print_probability_result(result: dict[str, Any]) -> None:
    print(f"Player: {result['player']}")
    print(f"Opponent: {result['opponent']} ({result['opponent_abbreviation']})")
    print(f"Manual line: {result['line']:.1f} points")
    print(f"Projected points: {result['projected_points']:.1f}")
    print(f"Probability MORE: {result['prob_more']:.0%}")
    print(f"Probability LESS: {result['prob_less']:.0%}")
    print(f"Confidence: {result['confidence']}")
    print("Main factors:")
    for factor in result["main_factors"]:
        print(f"- {factor}")


def run_batch_predictions(args: argparse.Namespace) -> None:
    input_path = resolve_path(args.input)
    model_path = resolve_path(args.model)
    output_path = resolve_path(args.output)

    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    df = load_features(input_path)

    if args.latest_per_player:
        df = df.groupby("PLAYER_ID", as_index=False).tail(1).reset_index(drop=True)

    missing_columns = sorted(set(feature_columns) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")

    predictions = model.predict(df[feature_columns])

    output_columns = [
        column
        for column in [
            "PLAYER_ID",
            "PLAYER_NAME",
            "SEASON",
            "GAME_ID",
            "GAME_DATE",
            "TEAM_ABBREVIATION",
            "home_away",
            "opponent_team",
            "PTS",
        ]
        if column in df.columns
    ]
    output_df = df[output_columns].copy()
    output_df["PREDICTED_PTS"] = predictions

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(f"Saved predictions: {output_path} ({len(output_df)} rows)")


def main() -> None:
    args = parse_args()
    manual_fields = [args.player, args.opponent, args.line]
    if any(value is not None for value in manual_fields):
        if not all(value is not None for value in manual_fields):
            raise SystemExit("Manual mode requires --player, --opponent, and --line.")
        try:
            result = predict_player_points_probability(
                player_name=args.player,
                opponent_team=args.opponent,
                points_line=args.line,
                game_date=args.game_date,
                home_away=args.home_away,
                features_path=args.input,
                model_path=args.model,
                auto_fetch_history=not args.no_auto_fetch_history,
            )
        except Exception as exc:
            raise SystemExit(f"Prediction failed: {exc}") from exc
        print_probability_result(result)
        return

    run_batch_predictions(args)


if __name__ == "__main__":
    main()
