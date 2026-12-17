"""Step 6: Global LightGBM forecasting model with recursive multi-horizon rollout."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.data.features import DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS, create_features
from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path
from src.evaluation.metrics import evaluate_predictions
from src.models.baselines import time_train_val_split
from src.models.common import recursive_tabular_rollout

logger = logging.getLogger(__name__)


def train_gbm_model(
    train_df: pd.DataFrame,
    target_col: str = "sales_clean",
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    max_days_to_event: int = 30,
    gbm_params: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[LGBMRegressor, list[str], dict[str, dict[str, int]]]:
    """Train a global LightGBM regressor on causal lag, rolling, calendar, and price features."""
    featured_df, feature_cols, encoders = create_features(
        df=train_df,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
        max_days_to_event=max_days_to_event,
    )
    train_ready = featured_df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    if train_ready.empty:
        raise ValueError("No training rows remain after dropping warmup NaNs for GBM.")

    params: dict[str, Any] = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 20,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    if gbm_params:
        params.update(gbm_params)
    params.setdefault("random_state", seed)
    params.setdefault("verbose", -1)

    model = LGBMRegressor(**params)
    model.fit(train_ready[feature_cols], train_ready[target_col].to_numpy(dtype=np.float32))
    return model, feature_cols, encoders


def gbm_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str = "sales_clean",
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    max_days_to_event: int = 30,
    gbm_params: dict[str, Any] | None = None,
    seed: int = 42,
    clip_non_negative: bool = True,
) -> tuple[np.ndarray, LGBMRegressor, list[str], dict[str, dict[str, int]]]:
    """Train LightGBM on train_df and generate recursive forecasts over val_df."""
    model, feature_cols, encoders = train_gbm_model(
        train_df=train_df,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
        max_days_to_event=max_days_to_event,
        gbm_params=gbm_params,
        seed=seed,
    )
    preds = recursive_tabular_rollout(
        train_df=train_df,
        val_df=val_df,
        predict_fn=lambda X: model.predict(X),
        feature_cols=feature_cols,
        encoders=encoders,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
        max_days_to_event=max_days_to_event,
        clip_non_negative=clip_non_negative,
    )
    return preds, model, feature_cols, encoders


def run_gbm_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, Path]:
    """Run global LightGBM training + recursive validation and save metrics/forecasts."""
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    paths_cfg = config["paths"]
    feat_cfg = config.get("features", {})
    forecast_cfg = config.get("forecast", {})
    gbm_cfg = dict(config.get("models", {}).get("gbm", {}))

    val_days = int(forecast_cfg.get("val_days", 28))
    horizons = tuple(int(h) for h in forecast_cfg.get("horizons", [7, 14, 28]))
    lags = tuple(int(x) for x in feat_cfg.get("lags", DEFAULT_LAGS))
    rolling_windows = tuple(int(x) for x in feat_cfg.get("rolling_windows", DEFAULT_ROLLING_WINDOWS))
    max_days_to_event = int(feat_cfg.get("max_days_to_event", 30))
    target_col = str(feat_cfg.get("target_col", "sales_clean"))

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    segments_path = resolve_path(paths_cfg.get("segments_file", str(results_dir / "segments.parquet")))
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(clean_path)
    train_df, val_df = time_train_val_split(df, val_days=val_days)

    preds, _, _, _ = gbm_forecast(
        train_df=train_df,
        val_df=val_df,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
        max_days_to_event=max_days_to_event,
        gbm_params=gbm_cfg,
        seed=seed,
    )

    forecasts_df = val_df[["id", "item_id", "cat_id", "store_id", "date", "sales"]].copy()
    if segments_path.exists():
        seg_df = pd.read_parquet(segments_path, columns=["id", "segment"])
        forecasts_df = forecasts_df.merge(seg_df, on="id", how="left")
    forecasts_df["pred_lgbm"] = preds

    metrics_df = evaluate_predictions(
        val_df=forecasts_df,
        train_df=train_df,
        model_cols={"lightgbm": "pred_lgbm"},
        target_col="sales",
        horizons=horizons,
        seasonality=7,
    )
    logger.info(
        "=== LightGBM Evaluation (Overall) ===\n%s",
        metrics_df[metrics_df["scope"] == "overall"].sort_values("horizon").to_string(index=False),
    )

    metrics_path = results_dir / "gbm_metrics.parquet"
    forecasts_path = results_dir / "gbm_forecasts.parquet"
    metrics_df.to_parquet(metrics_path, engine="pyarrow", index=False)
    forecasts_df.to_parquet(forecasts_path, engine="pyarrow", index=False)
    return metrics_path, forecasts_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run global LightGBM model.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_gbm_pipeline(args.config)
