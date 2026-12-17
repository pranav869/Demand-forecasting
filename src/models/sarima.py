"""Step 6: Per-series SARIMA forecasting model using statsmodels SARIMAX."""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path
from src.evaluation.metrics import evaluate_predictions
from src.models.baselines import time_train_val_split
from src.models.common import align_series_forecasts, select_series_ids

logger = logging.getLogger(__name__)


def sarima_forecast_1d(
    y: np.ndarray,
    horizon: int,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 1, 7),
    maxiter: int = 50,
    alpha: float = 0.05,
    clip_non_negative: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit SARIMAX on a single series and return (mean_forecast, lower, upper)."""
    arr = np.asarray(y, dtype=np.float64)
    if len(arr) == 0:
        zeros = np.zeros(horizon, dtype=np.float32)
        return zeros, zeros, zeros

    if np.allclose(arr, arr[0]):
        const = np.full(horizon, float(arr[0]), dtype=np.float32)
        if clip_non_negative:
            const = np.clip(const, 0.0, None)
        return const, const, const

    min_len = max(14, 2 * seasonal_order[3] if seasonal_order[3] > 0 else 10)
    if len(arr) >= min_len:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(
                    arr,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fit_res = model.fit(disp=False, maxiter=maxiter)
                fc_obj = fit_res.get_forecast(steps=horizon)
                mean_fc = np.asarray(fc_obj.predicted_mean, dtype=np.float64)
                conf = np.asarray(fc_obj.conf_int(alpha=alpha), dtype=np.float64)
                lower_fc = conf[:, 0]
                upper_fc = conf[:, 1]
                if np.isfinite(mean_fc).all() and np.isfinite(lower_fc).all() and np.isfinite(upper_fc).all():
                    if clip_non_negative:
                        mean_fc = np.clip(mean_fc, 0.0, None)
                        lower_fc = np.clip(lower_fc, 0.0, None)
                        upper_fc = np.clip(upper_fc, 0.0, None)
                    return (
                        mean_fc.astype(np.float32),
                        lower_fc.astype(np.float32),
                        upper_fc.astype(np.float32),
                    )
        except Exception:
            pass

    tail = arr[-min(len(arr), 28) :]
    mean_val = float(np.mean(tail))
    std_val = float(np.std(tail, ddof=0))
    mean_fc = np.full(horizon, mean_val, dtype=np.float32)
    lower_fc = np.full(horizon, mean_val - 1.96 * std_val, dtype=np.float32)
    upper_fc = np.full(horizon, mean_val + 1.96 * std_val, dtype=np.float32)
    if clip_non_negative:
        mean_fc = np.clip(mean_fc, 0.0, None)
        lower_fc = np.clip(lower_fc, 0.0, None)
        upper_fc = np.clip(upper_fc, 0.0, None)
    return mean_fc, lower_fc, upper_fc


def sarima_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    series_ids: Sequence[str] | None = None,
    max_series: int | None = 30,
    segments_df: pd.DataFrame | None = None,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 1, 7),
    maxiter: int = 50,
    target_col: str = "sales_clean",
    seed: int = 42,
) -> pd.DataFrame:
    """Run per-series SARIMA on selected series and return val rows with pred & intervals."""
    if series_ids is None:
        selected = select_series_ids(
            train_df, max_series=max_series, segments_df=segments_df, seed=seed
        )
    else:
        selected = sorted({str(s) for s in series_ids})

    sub_train = train_df[train_df["id"].astype(str).isin(selected)].sort_values(["id", "date"])
    sub_val = val_df[val_df["id"].astype(str).isin(selected)].copy()
    if len(sub_val) == 0:
        sub_val["pred_sarima"] = np.empty(0, dtype=np.float32)
        sub_val["sarima_lower"] = np.empty(0, dtype=np.float32)
        sub_val["sarima_upper"] = np.empty(0, dtype=np.float32)
        return sub_val

    train_max = pd.to_datetime(sub_train["date"]).max()
    max_horizon = int(max(1, (pd.to_datetime(sub_val["date"]).max() - train_max).days))

    mean_map: dict[str, np.ndarray] = {}
    lower_map: dict[str, np.ndarray] = {}
    upper_map: dict[str, np.ndarray] = {}

    for sid, grp in sub_train.groupby("id", observed=True, sort=False):
        vals = grp[target_col].to_numpy(dtype=np.float64)
        mean_fc, low_fc, up_fc = sarima_forecast_1d(
            vals,
            horizon=max_horizon,
            order=order,
            seasonal_order=seasonal_order,
            maxiter=maxiter,
        )
        key = str(sid)
        mean_map[key] = mean_fc
        lower_map[key] = low_fc
        upper_map[key] = up_fc

    sub_val["pred_sarima"] = align_series_forecasts(sub_train, sub_val, mean_map)
    sub_val["sarima_lower"] = align_series_forecasts(sub_train, sub_val, lower_map)
    sub_val["sarima_upper"] = align_series_forecasts(sub_train, sub_val, upper_map)
    return sub_val


def run_sarima_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, Path]:
    """Run per-series SARIMA on the configured subset and save metrics/forecasts."""
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    paths_cfg = config["paths"]
    forecast_cfg = config.get("forecast", {})
    sarima_cfg = config.get("models", {}).get("sarima", {})

    val_days = int(forecast_cfg.get("val_days", 28))
    horizons = tuple(int(h) for h in forecast_cfg.get("horizons", [7, 14, 28]))
    order = tuple(int(x) for x in sarima_cfg.get("order", [1, 1, 1]))
    seasonal_order = tuple(int(x) for x in sarima_cfg.get("seasonal_order", [1, 0, 1, 7]))
    max_series = sarima_cfg.get("max_series", 30)
    maxiter = int(sarima_cfg.get("maxiter", 50))

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    segments_path = resolve_path(paths_cfg.get("segments_file", str(results_dir / "segments.parquet")))
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(clean_path)
    segments_df = pd.read_parquet(segments_path) if segments_path.exists() else None
    train_df, val_df = time_train_val_split(df, val_days=val_days)

    forecasts_df = sarima_forecast(
        train_df=train_df,
        val_df=val_df,
        max_series=int(max_series) if max_series is not None else None,
        segments_df=segments_df,
        order=order,  # type: ignore[arg-type]
        seasonal_order=seasonal_order,  # type: ignore[arg-type]
        maxiter=maxiter,
        target_col="sales_clean",
        seed=seed,
    )
    if segments_df is not None and "segment" not in forecasts_df.columns:
        forecasts_df = forecasts_df.merge(segments_df[["id", "segment"]], on="id", how="left")

    sub_train = train_df[train_df["id"].isin(forecasts_df["id"].unique())]
    metrics_df = evaluate_predictions(
        val_df=forecasts_df,
        train_df=sub_train,
        model_cols={"sarima": "pred_sarima"},
        target_col="sales",
        horizons=horizons,
        seasonality=7,
    )
    logger.info(
        "=== SARIMA Evaluation (%d series | Overall) ===\n%s",
        forecasts_df["id"].nunique(),
        metrics_df[metrics_df["scope"] == "overall"].sort_values("horizon").to_string(index=False),
    )

    metrics_path = results_dir / "sarima_metrics.parquet"
    forecasts_path = results_dir / "sarima_forecasts.parquet"
    metrics_df.to_parquet(metrics_path, engine="pyarrow", index=False)
    forecasts_df.to_parquet(forecasts_path, engine="pyarrow", index=False)
    return metrics_path, forecasts_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run per-series SARIMA forecasts.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_sarima_pipeline(args.config)
