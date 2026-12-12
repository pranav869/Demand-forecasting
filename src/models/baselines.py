from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path
from src.evaluation.metrics import evaluate_predictions

logger = logging.getLogger(__name__)


def time_train_val_split(
    df: pd.DataFrame,
    val_days: int = 28,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    unique_dates = np.sort(ordered["date"].unique())
    if val_days <= 0 or val_days >= len(unique_dates):
        raise ValueError(f"val_days={val_days} must be between 1 and {len(unique_dates) - 1}.")

    val_start = unique_dates[-val_days]
    train_df = ordered[ordered["date"] < val_start].sort_values(["id", "date"]).reset_index(drop=True)
    val_df = ordered[ordered["date"] >= val_start].sort_values(["id", "date"]).reset_index(drop=True)
    return train_df, val_df


def seasonal_naive_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    seasonality: int = 7,
    target_col: str = "sales",
) -> np.ndarray:
    ordered_train = train_df.sort_values(["id", "date"])
    train_tail: dict[str, np.ndarray] = {}
    for series_id, grp in ordered_train.groupby("id", observed=True, sort=False):
        train_tail[str(series_id)] = grp[target_col].to_numpy(dtype=np.float32)[-seasonality:]

    train_max_date = pd.to_datetime(ordered_train["date"].max())
    val_dates = pd.to_datetime(val_df["date"])
    horizons = (val_dates - train_max_date).dt.days.to_numpy()
    series_ids = val_df["id"].astype(str).to_numpy()

    preds = np.zeros(len(val_df), dtype=np.float32)
    for i, (sid, h) in enumerate(zip(series_ids, horizons)):
        tail = train_tail.get(sid)
        if tail is None or len(tail) == 0:
            continue
        if len(tail) >= seasonality:
            idx = (int(h) - 1) % seasonality
        else:
            idx = (int(h) - 1) % len(tail)
        preds[i] = tail[idx]
    return preds


def naive_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str = "sales",
) -> np.ndarray:
    last_vals = (
        train_df.sort_values(["id", "date"])
        .groupby("id", observed=True)[target_col]
        .last()
    )
    return (
        val_df["id"]
        .map(last_vals)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )


def moving_average_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    window: int = 28,
    target_col: str = "sales",
) -> np.ndarray:
    tail_means = (
        train_df.sort_values(["id", "date"])
        .groupby("id", observed=True)[target_col]
        .apply(lambda s: float(s.iloc[-window:].mean()))
    )
    return (
        val_df["id"]
        .map(tail_means)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )


def run_baseline_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, Path]:
    config = load_config(config_path)
    paths_cfg = config["paths"]
    forecast_cfg = config.get("forecast", {})

    val_days = int(forecast_cfg.get("val_days", 28))
    horizons = tuple(int(h) for h in forecast_cfg.get("horizons", [7, 14, 28]))

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(clean_path)
    train_df, val_df = time_train_val_split(df, val_days=val_days)

    logger.info(
        "Time split -> train: %s to %s (%s rows) | val: %s to %s (%s rows)",
        train_df["date"].min().strftime("%Y-%m-%d"),
        train_df["date"].max().strftime("%Y-%m-%d"),
        f"{len(train_df):,}",
        val_df["date"].min().strftime("%Y-%m-%d"),
        val_df["date"].max().strftime("%Y-%m-%d"),
        f"{len(val_df):,}",
    )

    forecasts_df = val_df[["id", "item_id", "cat_id", "store_id", "date", "sales"]].copy()
    forecasts_df["pred_seasonal_naive"] = seasonal_naive_forecast(train_df, val_df, seasonality=7, target_col="sales")
    forecasts_df["pred_naive"] = naive_forecast(train_df, val_df, target_col="sales")
    forecasts_df["pred_ma28"] = moving_average_forecast(train_df, val_df, window=28, target_col="sales")

    metrics_df = evaluate_predictions(
        val_df=forecasts_df,
        train_df=train_df,
        model_cols={
            "seasonal_naive": "pred_seasonal_naive",
            "naive": "pred_naive",
            "moving_avg_28": "pred_ma28",
        },
        target_col="sales",
        horizons=horizons,
        seasonality=7,
    )

    overall_metrics = metrics_df[metrics_df["scope"] == "overall"].sort_values(["horizon", "mae"])
    logger.info("=== Step 4 Baseline Evaluation (Overall) ===\n%s", overall_metrics.to_string(index=False))

    metrics_parquet = results_dir / "baseline_metrics.parquet"
    metrics_csv = results_dir / "baseline_metrics.csv"
    forecasts_parquet = results_dir / "baseline_forecasts.parquet"

    metrics_df.to_parquet(metrics_parquet, engine="pyarrow", index=False)
    metrics_df.to_csv(metrics_csv, index=False)
    forecasts_df.to_parquet(forecasts_parquet, engine="pyarrow", index=False)
    logger.info("Saved baseline metrics to %s and forecasts to %s", metrics_parquet, forecasts_parquet)
    return metrics_parquet, forecasts_parquet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 4 baseline forecasts.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_baseline_pipeline(args.config)
