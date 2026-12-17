"""Step 6: Per-series Prophet forecasting model with calendar/SNAP regressors."""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from prophet import Prophet

from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path
from src.evaluation.metrics import evaluate_predictions
from src.models.baselines import time_train_val_split
from src.models.common import select_series_ids

logger = logging.getLogger(__name__)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def prophet_forecast_series(
    series_train_df: pd.DataFrame,
    series_val_df: pd.DataFrame,
    target_col: str = "sales_clean",
    weekly_seasonality: bool = True,
    yearly_seasonality: bool = True,
    daily_seasonality: bool = False,
    clip_non_negative: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Prophet on one series and predict on series_val_df dates."""
    if len(series_val_df) == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty

    train_ordered = series_train_df.sort_values("date")
    val_ordered = series_val_df.sort_values("date")
    y_vals = train_ordered[target_col].to_numpy(dtype=np.float64)

    if len(train_ordered) < 14 or np.allclose(y_vals, y_vals[0]):
        mean_val = float(np.mean(y_vals)) if len(y_vals) else 0.0
        if clip_non_negative:
            mean_val = max(0.0, mean_val)
        const = np.full(len(val_ordered), mean_val, dtype=np.float32)
        return const, const, const

    regressors = [
        col for col in ("snap", "has_event") if col in train_ordered.columns and col in val_ordered.columns
    ]

    prophet_train = pd.DataFrame(
        {
            "ds": pd.to_datetime(train_ordered["date"]),
            "y": y_vals,
        }
    )
    future_df = pd.DataFrame({"ds": pd.to_datetime(val_ordered["date"])})
    for reg in regressors:
        prophet_train[reg] = train_ordered[reg].to_numpy(dtype=np.float64)
        future_df[reg] = val_ordered[reg].to_numpy(dtype=np.float64)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = Prophet(
                weekly_seasonality=weekly_seasonality,
                yearly_seasonality=yearly_seasonality,
                daily_seasonality=daily_seasonality,
            )
            for reg in regressors:
                model.add_regressor(reg)
            model.fit(prophet_train)
            pred_df = model.predict(future_df)

        yhat = pred_df["yhat"].to_numpy(dtype=np.float64)
        lower = pred_df["yhat_lower"].to_numpy(dtype=np.float64)
        upper = pred_df["yhat_upper"].to_numpy(dtype=np.float64)
        if np.isfinite(yhat).all():
            if clip_non_negative:
                yhat = np.clip(yhat, 0.0, None)
                lower = np.clip(lower, 0.0, None)
                upper = np.clip(upper, 0.0, None)
            return yhat.astype(np.float32), lower.astype(np.float32), upper.astype(np.float32)
    except Exception:
        pass

    tail = y_vals[-min(len(y_vals), 28) :]
    mean_val = float(np.mean(tail))
    std_val = float(np.std(tail, ddof=0))
    yhat = np.full(len(val_ordered), mean_val, dtype=np.float32)
    lower = np.full(len(val_ordered), mean_val - 1.96 * std_val, dtype=np.float32)
    upper = np.full(len(val_ordered), mean_val + 1.96 * std_val, dtype=np.float32)
    if clip_non_negative:
        yhat = np.clip(yhat, 0.0, None)
        lower = np.clip(lower, 0.0, None)
        upper = np.clip(upper, 0.0, None)
    return yhat, lower, upper


def prophet_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    series_ids: Sequence[str] | None = None,
    max_series: int | None = 30,
    segments_df: pd.DataFrame | None = None,
    weekly_seasonality: bool = True,
    yearly_seasonality: bool = True,
    daily_seasonality: bool = False,
    target_col: str = "sales_clean",
    seed: int = 42,
) -> pd.DataFrame:
    """Run per-series Prophet on selected series and return val rows with pred & intervals."""
    if series_ids is None:
        selected = select_series_ids(
            train_df, max_series=max_series, segments_df=segments_df, seed=seed
        )
    else:
        selected = sorted({str(s) for s in series_ids})

    sub_train = train_df[train_df["id"].astype(str).isin(selected)].sort_values(["id", "date"])
    sub_val = val_df[val_df["id"].astype(str).isin(selected)].sort_values(["id", "date"]).copy()
    if len(sub_val) == 0:
        sub_val["pred_prophet"] = np.empty(0, dtype=np.float32)
        sub_val["prophet_lower"] = np.empty(0, dtype=np.float32)
        sub_val["prophet_upper"] = np.empty(0, dtype=np.float32)
        return sub_val

    preds = np.zeros(len(sub_val), dtype=np.float32)
    lowers = np.zeros(len(sub_val), dtype=np.float32)
    uppers = np.zeros(len(sub_val), dtype=np.float32)

    train_groups = {str(sid): grp for sid, grp in sub_train.groupby("id", observed=True, sort=False)}
    for sid, val_grp in sub_val.groupby("id", observed=True, sort=False):
        tr_grp = train_groups.get(str(sid))
        if tr_grp is None:
            continue
        yhat, low, up = prophet_forecast_series(
            series_train_df=tr_grp,
            series_val_df=val_grp,
            target_col=target_col,
            weekly_seasonality=weekly_seasonality,
            yearly_seasonality=yearly_seasonality,
            daily_seasonality=daily_seasonality,
        )
        pos = sub_val.index.get_indexer(val_grp.index)
        preds[pos] = yhat
        lowers[pos] = low
        uppers[pos] = up

    sub_val["pred_prophet"] = preds
    sub_val["prophet_lower"] = lowers
    sub_val["prophet_upper"] = uppers
    return sub_val


def run_prophet_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, Path]:
    """Run per-series Prophet on the configured subset and save metrics/forecasts."""
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    paths_cfg = config["paths"]
    forecast_cfg = config.get("forecast", {})
    prophet_cfg = config.get("models", {}).get("prophet", {})

    val_days = int(forecast_cfg.get("val_days", 28))
    horizons = tuple(int(h) for h in forecast_cfg.get("horizons", [7, 14, 28]))
    max_series = prophet_cfg.get("max_series", 30)

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    segments_path = resolve_path(paths_cfg.get("segments_file", str(results_dir / "segments.parquet")))
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(clean_path)
    segments_df = pd.read_parquet(segments_path) if segments_path.exists() else None
    train_df, val_df = time_train_val_split(df, val_days=val_days)

    forecasts_df = prophet_forecast(
        train_df=train_df,
        val_df=val_df,
        max_series=int(max_series) if max_series is not None else None,
        segments_df=segments_df,
        weekly_seasonality=bool(prophet_cfg.get("weekly_seasonality", True)),
        yearly_seasonality=bool(prophet_cfg.get("yearly_seasonality", True)),
        daily_seasonality=bool(prophet_cfg.get("daily_seasonality", False)),
        target_col="sales_clean",
        seed=seed,
    )
    if segments_df is not None and "segment" not in forecasts_df.columns:
        forecasts_df = forecasts_df.merge(segments_df[["id", "segment"]], on="id", how="left")

    sub_train = train_df[train_df["id"].isin(forecasts_df["id"].unique())]
    metrics_df = evaluate_predictions(
        val_df=forecasts_df,
        train_df=sub_train,
        model_cols={"prophet": "pred_prophet"},
        target_col="sales",
        horizons=horizons,
        seasonality=7,
    )
    logger.info(
        "=== Prophet Evaluation (%d series | Overall) ===\n%s",
        forecasts_df["id"].nunique(),
        metrics_df[metrics_df["scope"] == "overall"].sort_values("horizon").to_string(index=False),
    )

    metrics_path = results_dir / "prophet_metrics.parquet"
    forecasts_path = results_dir / "prophet_forecasts.parquet"
    metrics_df.to_parquet(metrics_path, engine="pyarrow", index=False)
    forecasts_df.to_parquet(forecasts_path, engine="pyarrow", index=False)
    return metrics_path, forecasts_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run per-series Prophet forecasts.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_prophet_pipeline(args.config)
