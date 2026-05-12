"""Train a chronological baseline model for NBA player points."""

from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "points_model.pkl"
METRICS_PATH = PROJECT_ROOT / "data" / "processed" / "metrics.json"

TARGET_COLUMN = "PTS"
NUMERIC_FEATURES = [
    "season_avg_points_before_game",
    "points_last_3",
    "points_last_5",
    "points_last_10",
    "minutes_last_5",
    "fga_last_5",
    "fg3a_last_5",
    "fta_last_5",
    "is_home",
    "rest_days",
    "opponent_defensive_rating",
    "opponent_pace",
]
CATEGORICAL_FEATURES = ["home_away", "opponent_team"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
INTERVAL_80_Z = 1.2815515655446004


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an NBA player points model.")
    parser.add_argument("--input", default=str(FEATURE_PATH), help="Feature CSV input path.")
    parser.add_argument("--model-output", default=str(MODEL_PATH), help="Model output path.")
    parser.add_argument("--metrics-output", default=str(METRICS_PATH), help="Metrics JSON output path.")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of latest unique game dates reserved for testing.",
    )
    parser.add_argument(
        "--test-start-date",
        default=None,
        help="Optional YYYY-MM-DD date. Rows on or after this date become the test set.",
    )
    return parser.parse_args()


def resolve_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def make_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def chronological_split(
    df: pd.DataFrame,
    test_size: float,
    test_start_date: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    df = df.sort_values("GAME_DATE").reset_index(drop=True)

    if test_start_date:
        cutoff_date = pd.Timestamp(test_start_date)
    else:
        if not 0 < test_size < 1:
            raise ValueError("--test-size must be between 0 and 1.")
        unique_dates = pd.Series(df["GAME_DATE"].dropna().unique()).sort_values().reset_index(drop=True)
        if len(unique_dates) < 2:
            raise ValueError("Need at least two unique game dates for a chronological split.")
        cutoff_index = int(np.floor(len(unique_dates) * (1 - test_size)))
        cutoff_index = min(max(cutoff_index, 1), len(unique_dates) - 1)
        cutoff_date = pd.Timestamp(unique_dates.iloc[cutoff_index])

    train_df = df[df["GAME_DATE"] < cutoff_date].copy()
    test_df = df[df["GAME_DATE"] >= cutoff_date].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Chronological split failed at cutoff {cutoff_date.date()}: "
            f"train rows={len(train_df)}, test rows={len(test_df)}"
        )

    return train_df, test_df, cutoff_date


def train_model(df: pd.DataFrame, test_size: float, test_start_date: str | None) -> tuple[Pipeline, dict]:
    missing_columns = sorted(set(FEATURE_COLUMNS + [TARGET_COLUMN, "GAME_DATE"]) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df = df.dropna(subset=["GAME_DATE", TARGET_COLUMN]).reset_index(drop=True)

    train_df, test_df, cutoff_date = chronological_split(df, test_size, test_start_date)

    model = Pipeline(
        steps=[
            ("preprocess", make_preprocessor()),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )

    model.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
    predictions = model.predict(test_df[FEATURE_COLUMNS])
    residuals = test_df[TARGET_COLUMN].to_numpy() - predictions

    mae = mean_absolute_error(test_df[TARGET_COLUMN], predictions)
    rmse = float(np.sqrt(mean_squared_error(test_df[TARGET_COLUMN], predictions)))
    residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else rmse
    if not np.isfinite(residual_std) or residual_std <= 0:
        residual_std = rmse if rmse > 0 else 1.0

    interval_80_radius = INTERVAL_80_Z * residual_std
    calibration_80_coverage = float(np.mean(np.abs(residuals) <= interval_80_radius))

    metrics = {
        "mae": float(mae),
        "rmse": rmse,
        "residual_std": residual_std,
        "mean_prediction_error": float(np.mean(residuals)),
        "calibration_80_interval_coverage": calibration_80_coverage,
        "calibration_80_expected_coverage": 0.8,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    return model, metrics


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    model_output_path = resolve_path(args.model_output)
    metrics_output_path = resolve_path(args.metrics_output)

    df = pd.read_csv(input_path)
    model, metrics = train_model(df, args.test_size, args.test_start_date)

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "metrics": metrics,
    }
    model_output_path.write_bytes(pickle.dumps(model_bundle))

    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"MAE: {metrics['mae']:.3f}")
    print(f"RMSE: {metrics['rmse']:.3f}")
    print(f"Residual std: {metrics['residual_std']:.3f}")
    print(
        "80% interval coverage: "
        f"{metrics['calibration_80_interval_coverage']:.3f} "
        f"(expected {metrics['calibration_80_expected_coverage']:.1f})"
    )
    print(f"Train rows: {metrics['train_rows']}")
    print(f"Test rows: {metrics['test_rows']}")
    print(f"Cutoff date: {metrics['cutoff_date']}")
    print(f"Saved model: {model_output_path}")
    print(f"Saved metrics: {metrics_output_path}")


if __name__ == "__main__":
    main()
