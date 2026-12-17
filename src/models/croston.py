"""Step 6: Croston, Syntetos-Boylan Approximation (SBA), and TSB intermittent-demand models."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path
from src.evaluation.metrics import evaluate_predictions
from src.models.baselines import time_train_val_split
from src.models.common import align_series_forecasts

logger = logging.getLogger(__name__)


def croston_forecast_1d(
    y: np.ndarray,
    horizon: int,
    alpha: float = 0.1,
    variant: str = "sba",
) -> np.ndarray:
    """Forecast intermittent demand using classic Croston or SBA bias-corrected Croston."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}.")
    if variant not in {"classic", "sba"}:
        raise ValueError(f"variant must be 'classic' or 'sba', got '{variant}'.")

    arr = np.asarray(y, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros(horizon, dtype=np.float32)

    nz_idx = np.flatnonzero(arr > 0)
    if len(nz_idx) == 0:
        return np.zeros(horizon, dtype=np.float32)

    first = int(nz_idx[0])
    z = float(arr[first])
    p = float(first + 1)
    q = 1

    for t in range(first + 1, len(arr)):
        if arr[t] > 0:
            z = alpha * float(arr[t]) + (1.0 - alpha) * z
            p = alpha * float(q) + (1.0 - alpha) * p
            q = 1
        else:
            q += 1

    rate = z / max(p, 1e-12)
    if variant == "sba":
        rate *= 1.0 - alpha / 2.0
    rate = max(0.0, rate)
    return np.full(horizon, rate, dtype=np.float32)


def tsb_forecast_1d(
    y: np.ndarray,
    horizon: int,
    alpha_d: float = 0.1,
    alpha_p: float = 0.1,
) -> np.ndarray:
    """Forecast intermittent demand using Teunter-Syntetos-Babai (TSB) probability smoothing."""
    if not (0.0 < alpha_d <= 1.0) or not (0.0 < alpha_p <= 1.0):
        raise ValueError(f"alpha_d and alpha_p must be in (0, 1], got ({alpha_d}, {alpha_p}).")

    arr = np.asarray(y, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros(horizon, dtype=np.float32)

    nz_idx = np.flatnonzero(arr > 0)
    if len(nz_idx) == 0:
        return np.zeros(horizon, dtype=np.float32)

    first = int(nz_idx[0])
    z = float(arr[first])
    p = 1.0 / float(first + 1)

    for t in range(first + 1, len(arr)):
        if arr[t] > 0:
            p = alpha_p * 1.0 + (1.0 - alpha_p) * p
            z = alpha_d * float(arr[t]) + (1.0 - alpha_d) * z
        else:
            p = (1.0 - alpha_p) * p

    rate = max(0.0, p * z)
    return np.full(horizon, rate, dtype=np.float32)


def _run_per_series_intermittent(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    forecast_fn,
) -> np.ndarray:
    if len(val_df) == 0:
        return np.empty(0, dtype=np.float32)

    ordered_train = train_df.sort_values(["id", "date"])
    train_max = pd.to_datetime(ordered_train["date"]).max()
    max_horizon = int(max(1, (pd.to_datetime(val_df["date"]).max() - train_max).days))

    series_forecasts: dict[str, np.ndarray] = {}
    for sid, grp in ordered_train.groupby("id", observed=True, sort=False):
        vals = grp[target_col].to_numpy(dtype=np.float64)
        series_forecasts[str(sid)] = forecast_fn(vals, max_horizon)

    return align_series_forecasts(ordered_train, val_df, series_forecasts, default_value=0.0)


def croston_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    alpha: float = 0.1,
    variant: str = "sba",
    target_col: str = "sales",
) -> np.ndarray:
    """Generate Croston/SBA forecasts aligned to val_df."""
    return _run_per_series_intermittent(
        train_df=train_df,
        val_df=val_df,
        target_col=target_col,
        forecast_fn=lambda y, h: croston_forecast_1d(y, horizon=h, alpha=alpha, variant=variant),
    )


def tsb_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    alpha_d: float = 0.1,
    alpha_p: float = 0.1,
    target_col: str = "sales",
) -> np.ndarray:
    """Generate TSB forecasts aligned to val_df."""
    return _run_per_series_intermittent(
        train_df=train_df,
        val_df=val_df,
        target_col=target_col,
        forecast_fn=lambda y, h: tsb_forecast_1d(y, horizon=h, alpha_d=alpha_d, alpha_p=alpha_p),
    )


def run_croston_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, Path]:
    """Run Croston (classic + SBA) and TSB on cleaned data and save metrics/forecasts."""
    config = load_config(config_path)
    paths_cfg = config["paths"]
    forecast_cfg = config.get("forecast", {})
    croston_cfg = config.get("models", {}).get("croston", {})

    val_days = int(forecast_cfg.get("val_days", 28))
    horizons = tuple(int(h) for h in forecast_cfg.get("horizons", [7, 14, 28]))
    alpha = float(croston_cfg.get("alpha", 0.1))
    tsb_alpha_d = float(croston_cfg.get("tsb_alpha_d", 0.1))
    tsb_alpha_p = float(croston_cfg.get("tsb_alpha_p", 0.1))

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    segments_path = resolve_path(paths_cfg.get("segments_file", str(results_dir / "segments.parquet")))
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(clean_path)
    train_df, val_df = time_train_val_split(df, val_days=val_days)

    forecasts_df = val_df[["id", "item_id", "cat_id", "store_id", "date", "sales"]].copy()
    if segments_path.exists():
        seg_df = pd.read_parquet(segments_path, columns=["id", "segment"])
        forecasts_df = forecasts_df.merge(seg_df, on="id", how="left")

    forecasts_df["pred_croston"] = croston_forecast(
        train_df, val_df, alpha=alpha, variant="classic", target_col="sales"
    )
    forecasts_df["pred_croston_sba"] = croston_forecast(
        train_df, val_df, alpha=alpha, variant="sba", target_col="sales"
    )
    forecasts_df["pred_tsb"] = tsb_forecast(
        train_df, val_df, alpha_d=tsb_alpha_d, alpha_p=tsb_alpha_p, target_col="sales"
    )

    metrics_df = evaluate_predictions(
        val_df=forecasts_df,
        train_df=train_df,
        model_cols={
            "croston": "pred_croston",
            "croston_sba": "pred_croston_sba",
            "tsb": "pred_tsb",
        },
        target_col="sales",
        horizons=horizons,
        seasonality=7,
    )
    logger.info(
        "=== Croston / TSB Evaluation (Overall) ===\n%s",
        metrics_df[metrics_df["scope"] == "overall"].sort_values(["horizon", "mae"]).to_string(index=False),
    )

    metrics_path = results_dir / "croston_metrics.parquet"
    forecasts_path = results_dir / "croston_forecasts.parquet"
    metrics_df.to_parquet(metrics_path, engine="pyarrow", index=False)
    forecasts_df.to_parquet(forecasts_path, engine="pyarrow", index=False)
    return metrics_path, forecasts_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Croston/SBA and TSB intermittent-demand models.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_croston_pipeline(args.config)
