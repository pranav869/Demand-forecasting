from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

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


def _fit_single_exp_smoothing(
    vals: np.ndarray,
    horizon: int,
    trend: str | None,
    seasonal: str | None,
    seasonality: int,
    damped_trend: bool,
) -> np.ndarray:
    """Fit Holt-Winters / ExponentialSmoothing on one series with safe fallbacks."""
    if len(vals) == 0:
        return np.zeros(horizon, dtype=np.float32)

    if np.allclose(vals, vals[0]):
        return np.full(horizon, float(vals[0]), dtype=np.float32)

    effective_seasonal = seasonal
    effective_trend = trend
    if effective_seasonal is not None and len(vals) < 2 * seasonality:
        effective_seasonal = None
    if effective_trend is not None and len(vals) < 4:
        effective_trend = None

    if len(vals) < 2:
        return np.full(horizon, float(vals[-1]), dtype=np.float32)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                vals,
                trend=effective_trend,
                damped_trend=damped_trend if effective_trend is not None else False,
                seasonal=effective_seasonal,
                seasonal_periods=seasonality if effective_seasonal is not None else None,
                initialization_method="estimated",
            )
            fitted = model.fit(optimized=True)
            fc = np.asarray(fitted.forecast(horizon), dtype=np.float64)
            if np.isfinite(fc).all():
                return fc.astype(np.float32)
    except Exception:
        pass

    fallback = float(np.mean(vals[-min(len(vals), seasonality) :]))
    return np.full(horizon, fallback, dtype=np.float32)


def _exp_smoothing_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    trend: str | None = None,
    seasonal: str | None = None,
    seasonality: int = 7,
    damped_trend: bool = True,
    target_col: str = "sales",
    clip_non_negative: bool = True,
) -> np.ndarray:
    """Generate multi-step forecasts per series using statsmodels ExponentialSmoothing."""
    if len(val_df) == 0:
        return np.empty(0, dtype=np.float32)

    ordered_train = train_df.sort_values(["id", "date"])
    train_max_date = pd.to_datetime(ordered_train["date"].max())
    val_dates = pd.to_datetime(val_df["date"])
    horizons = (val_dates - train_max_date).dt.days.to_numpy()
    max_horizon = int(max(1, horizons.max()))

    series_forecasts: dict[str, np.ndarray] = {}
    for series_id, grp in ordered_train.groupby("id", observed=True, sort=False):
        vals = grp[target_col].to_numpy(dtype=np.float64)
        fc = _fit_single_exp_smoothing(
            vals=vals,
            horizon=max_horizon,
            trend=trend,
            seasonal=seasonal,
            seasonality=seasonality,
            damped_trend=damped_trend,
        )
        if clip_non_negative:
            fc = np.clip(fc, 0.0, None)
        series_forecasts[str(series_id)] = fc

    series_ids = val_df["id"].astype(str).to_numpy()
    preds = np.zeros(len(val_df), dtype=np.float32)
    for i, (sid, h) in enumerate(zip(series_ids, horizons)):
        fc = series_forecasts.get(sid)
        if fc is None or h < 1:
            continue
        idx = min(int(h) - 1, len(fc) - 1)
        preds[i] = fc[idx]
    return preds


def ses_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str = "sales",
    clip_non_negative: bool = True,
) -> np.ndarray:
    """Simple Exponential Smoothing (level only) baseline."""
    return _exp_smoothing_forecast(
        train_df=train_df,
        val_df=val_df,
        trend=None,
        seasonal=None,
        target_col=target_col,
        clip_non_negative=clip_non_negative,
    )


def des_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    damped_trend: bool = True,
    target_col: str = "sales",
    clip_non_negative: bool = True,
) -> np.ndarray:
    """Double Exponential Smoothing (Holt's additive trend) baseline."""
    return _exp_smoothing_forecast(
        train_df=train_df,
        val_df=val_df,
        trend="add",
        seasonal=None,
        damped_trend=damped_trend,
        target_col=target_col,
        clip_non_negative=clip_non_negative,
    )


def tes_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    seasonality: int = 7,
    damped_trend: bool = True,
    target_col: str = "sales",
    clip_non_negative: bool = True,
) -> np.ndarray:
    """Triple Exponential Smoothing (Holt-Winters additive trend & seasonality) baseline."""
    return _exp_smoothing_forecast(
        train_df=train_df,
        val_df=val_df,
        trend="add",
        seasonal="add",
        seasonality=seasonality,
        damped_trend=damped_trend,
        target_col=target_col,
        clip_non_negative=clip_non_negative,
    )


def run_baseline_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, Path]:
    config = load_config(config_path)
    paths_cfg = config["paths"]
    forecast_cfg = config.get("forecast", {})
    base_cfg = config.get("baselines", {})

    val_days = int(forecast_cfg.get("val_days", 28))
    horizons = tuple(int(h) for h in forecast_cfg.get("horizons", [7, 14, 28]))
    seasonality = int(base_cfg.get("seasonality", 7))
    ma_window = int(base_cfg.get("ma_window", 28))
    damped_trend = bool(base_cfg.get("damped_trend", True))
    clip_non_negative = bool(base_cfg.get("clip_non_negative", True))

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    segments_path = resolve_path(paths_cfg.get("segments_file", str(results_dir / "segments.parquet")))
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
    if segments_path.exists():
        seg_df = pd.read_parquet(segments_path, columns=["id", "segment"])
        forecasts_df = forecasts_df.merge(seg_df, on="id", how="left")
        logger.info("Merged demand segments from %s", segments_path)

    ma_col = f"pred_ma{ma_window}"
    ma_name = f"moving_avg_{ma_window}"
    forecasts_df["pred_seasonal_naive"] = seasonal_naive_forecast(
        train_df, val_df, seasonality=seasonality, target_col="sales"
    )
    forecasts_df["pred_naive"] = naive_forecast(train_df, val_df, target_col="sales")
    forecasts_df[ma_col] = moving_average_forecast(
        train_df, val_df, window=ma_window, target_col="sales"
    )
    forecasts_df["pred_ses"] = ses_forecast(
        train_df, val_df, target_col="sales", clip_non_negative=clip_non_negative
    )
    forecasts_df["pred_des"] = des_forecast(
        train_df, val_df, damped_trend=damped_trend, target_col="sales", clip_non_negative=clip_non_negative
    )
    forecasts_df["pred_tes"] = tes_forecast(
        train_df,
        val_df,
        seasonality=seasonality,
        damped_trend=damped_trend,
        target_col="sales",
        clip_non_negative=clip_non_negative,
    )

    metrics_df = evaluate_predictions(
        val_df=forecasts_df,
        train_df=train_df,
        model_cols={
            "seasonal_naive": "pred_seasonal_naive",
            "naive": "pred_naive",
            ma_name: ma_col,
            "ses": "pred_ses",
            "des": "pred_des",
            "tes": "pred_tes",
        },
        target_col="sales",
        horizons=horizons,
        seasonality=seasonality,
    )

    overall_metrics = metrics_df[metrics_df["scope"] == "overall"].sort_values(["horizon", "mae"])
    logger.info("=== Step 5 Baseline Evaluation (Overall) ===\n%s", overall_metrics.to_string(index=False))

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
