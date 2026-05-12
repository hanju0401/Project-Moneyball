# NBA Player Points Prediction Pipeline

This project builds a Python data pipeline for collecting NBA player game logs,
cleaning them, engineering prediction features, and training a baseline model to
predict player points.

## Project Structure

```text
data/
  raw/
  processed/
src/
  nba_reference.py
  collect_data.py
  clean_data.py
  feature_engineering.py
  train_model.py
  predict.py
README.md
```

## Setup

Install the core packages:

```bash
pip install pandas nba_api scikit-learn
```

## Run The Pipeline

Collect raw game logs for one or more player IDs or player names:

```bash
python src/collect_data.py --player-ids 2544 201939 --seasons 2022-23 2023-24 2024-25
```

```bash
python src/collect_data.py --players "Anthony Edwards" --seasons 2023-24 2024-25 2025-26
```

Optionally collect team advanced stats for opponent defensive rating and pace:

```bash
python src/collect_data.py --team-context-only --seasons 2023-24 2024-25 2025-26
```

Clean the raw data:

```bash
python src/clean_data.py
```

Create machine learning features:

```bash
python src/feature_engineering.py
```

Train the model with a chronological train/test split:

```bash
python src/train_model.py
```

Generate predictions:

```bash
python src/predict.py
```

To predict only the latest available row for each player:

```bash
python src/predict.py --latest-per-player
```

Manual PrizePicks-style line input:

```bash
python src/predict.py --player "Anthony Edwards" --opponent "Pistons" --line 30.5
```

If the player is not already in `data/processed/features.csv`, manual mode will
try to fetch that player's recent game logs from `nba_api` for the prediction.
Use `--no-auto-fetch-history` if you want it to fail unless the player is
already in your local dataset.

With optional date and home/away:

```bash
python src/predict.py --player "Anthony Edwards" --opponent "DET" --line 30.5 --game-date 2026-05-12 --home-away AWAY
```

This project does not use an Odds API. Lines are manually entered by the user.

## File Explanations

`data/raw/`

Stores CSV files exactly as they come back from `nba_api`. The collector writes
one CSV per player-season request and one combined file named
`player_game_logs.csv`.

`data/processed/`

Stores cleaned datasets, engineered feature tables, model artifacts, metrics,
and predictions created by the pipeline.

`src/collect_data.py`

Pulls player game logs from `nba_api.stats.endpoints.playergamelog` for multiple
players and seasons. It saves each raw player-season CSV and also saves a
combined raw CSV. It can also collect optional team advanced stats from
`nba_api` for opponent pace and defensive rating features.

`src/clean_data.py`

Loads the combined raw CSV, normalizes column names, parses dates, converts
box-score fields to numeric values, removes duplicates, and saves a cleaned CSV.

`src/feature_engineering.py`

Creates prediction features without leaking the current game's points into the
features. It computes points averages over the last 3, 5, and 10 games, last 5
minutes, last 5 FGA, last 5 3PA, last 5 FTA, season average points before each
game, home/away, opponent, rest days, and optional opponent pace/defensive
rating.

`src/train_model.py`

Trains a simple Ridge regression model using `scikit-learn`. The split is based
on game date: older games train the model and newer games test it. It reports
MAE, RMSE, residual standard deviation, and an 80% interval calibration check,
then saves the model and metrics.

`src/predict.py`

Loads the trained model and either writes batch predictions or accepts a manual
line with `--player`, `--opponent`, and `--line`. Manual mode returns projected
points, probability more, probability less, confidence, and the main factors.

`src/nba_reference.py`

Resolves NBA player names and team names/abbreviations using `nba_api` static
data. For example, `Pistons` resolves to `DET`.

## Notes

The collector accepts NBA player IDs or player names. A few common examples are:

```text
2544   LeBron James
201939 Stephen Curry
203999 Nikola Jokic
1629029 Luka Doncic
```

For a stronger model later, add more players, more seasons, injury context,
starting lineup information, team pace, defensive rating, and usage rate
features.
