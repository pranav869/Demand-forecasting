"""Step 6: Hybrid forecasting model (base forecast + residual GBM or Random Forest)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

from src.data.features import DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS, create_features
from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path
from src.evaluation.metrics import evaluate_predictions
from src.models.baselines import (
    moving_average_forecast,
    seasonal_naive_forecast,
    ses_forecast,
    tes_forecast,
    time_train_val_split,
)
from src.models.common import recursive_tabular_rollout

logger = logging.getLogger(__name__)


def _compute_base_train_and_val_preds(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    base_model: str = "seasonal_naive",
    target_col: str = "sales_clean",
    seasonality: int = 7,
    ma_window: int = 28,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal in-sample base predictions on train_df and out-of-sample on val_df."""
    ordered_train = train_df.sort_values(["id", "date"], kind="mergesort")
    grouped = ordered_train.groupby("id", observed=True)[target_col]

    if base_model == "seasonal_naive":
        train_base = grouped.shift(seasonality).to_numpy(dtype=np.float64)
        val_base = seasonal_naive_forecast(
            ordered_train, val_df, seasonality=seasonality, target_col=target_col
        )
        return train_base, val_base

    if base_model == "moving_avg":
        shifted = grouped.shift(1)
        train_base = (
            shifted.groupby(ordered_train["id"], observed=True, sort=False)
            .rolling(ma_window, min_periods=ma_window)
            .mean()
            .reset_index(level=0, drop=True)
            .reindex(ordered_train.index)
            .to_numpy(dtype=np.float64)
        )
        val_base = moving_average_forecast(
            ordered_train, val_df, window=ma_window, target_col=target_col
        )
        return train_base, val_base

    if base_model in {"ses", "tes"}:
        # Use causal trailing mean as in-sample base approximation and statsmodels on val_df
        shifted = grouped.shift(1)
        train_base = (
            shifted.groupby(ordered_train["id"], observed=True, sort=False)
            .rolling(seasonality, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .reindex(ordered_train.index)
            .to_numpy(dtype=np.float64)
        )
        if base_model == "ses":
            val_base = ses_forecast(ordered_train, val_df, target_col=target_col)
        else:
            val_base = tes_forecast(
                ordered_train, val_df, seasonality=seasonality, target_col=target_col
            )
        return train_base, val_base

    raise ValueError(
        f"Unsupported base_model '{base_model}'. Choose from 'seasonal_naive', 'moving_avg', 'ses', 'tes'."
    )


def hybrid_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    base_model: str = "seasonal_naive",
    residual_estimator: str = "gbm",
    target_col: str = "sales_clean",
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    max_days_to_event: int = 30,
    estimator_params: dict[str, Any] | None = None,
    seed: int = 42,
    clip_non_negative: bool = True,
) -> tuple[np.ndarray, np.ndarray, Any, list[str], dict[str, dict[str, int]]]:
    """Train a residual GBM or Random Forest on base forecast errors and roll out recursively."""
    ordered_train = train_df.sort_values(["id", "date"], kind="mergesort").reset_index(drop=True)
    base_train_preds, base_val_preds = _compute_base_train_and_val_preds(
        train_df=ordered_train,
        val_df=val_df,
        base_model=base_model,
        target_col=target_col,
    )

    train_with_res = ordered_train.copy()
    train_with_res["_residual"] = (
        train_with_res[target_col].to_numpy(dtype=np.float64) - base_train_preds
    )

    featured_df, feature_cols, encoders = create_features(
        df=train_with_res,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
        max_days_to_event=max_days_to_event,
    )
    train_ready = featured_df.dropna(subset=feature_cols + ["_residual"]).reset_index(drop=True)
    if train_ready.empty:
        raise ValueError("No training rows remain after dropping warmup NaNs for hybrid model.")

    params = dict(estimator_params or {})
    if residual_estimator == "gbm":
        gbm_defaults: dict[str, Any] = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        gbm_defaults.update(params)
        model: Any = LGBMRegressor(**gbm_defaults)
    elif residual_estimator == "rf":
        rf_defaults: dict[str, Any] = {
            "n_estimators": 100,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "random_state": seed,
            "n_jobs": -1,
        }
        rf_defaults.update(params)
        model = RandomForestRegressor(**rf_defaults)
    else:
        raise ValueError("residual_estimator must be 'gbm' or 'rf'.")

    model.fit(train_ready[feature_cols], train_ready["_residual"].to_numpy(dtype=np.float32))

    final_preds = recursive_tabular_rollout(
        train_df=ordered_train,
        val_df=val_df,
        predict_fn=lambda X: model.predict(X),
        feature_cols=feature_cols,
        encoders=encoders,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
        max_days_to_event=max_days_to_event,
        base_val_preds=base_val_preds,
        clip_non_negative=clip_non_negative,
    )
    return final_preds, base_val_preds.astype(np.float32), model, feature_cols, encoders


def run_hybrid_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, Path]:
    """Run hybrid (base + residual GBM/RF) pipeline and save metrics/forecasts."""
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    paths_cfg = config["paths"]
    feat_cfg = config.get("features", {})
    forecast_cfg = config.get("forecast", {})
    hybrid_cfg = dict(config.get("models", {}).get("hybrid", {}))

    val_days = int(forecast_cfg.get("val_days", 28))
    horizons = tuple(int(h) for h in forecast_cfg.get("horizons", [7, 14, 28]))
    lags = tuple(int(x) for x in feat_cfg.get("lags", DEFAULT_LAGS))
    rolling_windows = tuple(int(x) for x in feat_cfg.get("rolling_windows", DEFAULT_ROLLING_WINDOWS))
    max_days_to_event = int(feat_cfg.get("max_days_to_event", 30))
    target_col = str(feat_cfg.get("target_col", "sales_clean"))

    base_model = str(hybrid_cfg.pop("base_model", "seasonal_naive"))
    residual_estimator = str(hybrid_cfg.pop("residual_estimator", "gbm"))

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    segments_path = resolve_path(paths_cfg.get("segments_file", str(results_dir / "segments.parquet")))
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(clean_path)
    train_df, val_df = time_train_val_split(df, val_days=val_days)

    final_preds, base_preds, _, _, _ = hybrid_forecast(
        train_df=train_df,
        val_df=val_df,
        base_model=base_model,
        residual_estimator=residual_estimator,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
        max_days_to_event=max_days_to_event,
        estimator_params=hybrid_cfg,
        seed=seed,
    )

    forecasts_df = val_df[["id", "item_id", "cat_id", "store_id", "date", "sales"]].copy()
    if segments_path.exists():
        seg_df = pd.read_parquet(segments_path, columns=["id", "segment"])
        forecasts_df = forecasts_df.merge(seg_df, on="id", how="left")
    forecasts_df["pred_hybrid_base"] = base_preds
    forecasts_df["pred_hybrid"] = final_preds

    metrics_df = evaluate_predictions(
        val_df=forecasts_df,
        train_df=train_df,
        model_cols={"hybrid": "pred_hybrid"},
        target_col="sales",
        horizons=horizons,
        seasonality=7,
    )
    logger.info(
        "=== Hybrid (%s + residual %s) Evaluation (Overall) ===\n%s",
        base_model,
        residual_estimator,
        metrics_df[metrics_df["scope"] == "overall"].sort_values("horizon").to_string(index=False),
    )

    metrics_path = results_dir / "hybrid_metrics.parquet"
    forecasts_path = results_dir / "hybrid_forecasts.parquet"
    metrics_df.to_parquet(metrics_path, engine="pyarrow", index=False)
    forecasts_df.to_parquet(forecasts_path, engine="pyarrow", index=False)
    return metrics_path, forecasts_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hybrid base + residual model.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_hybrid_pipeline(args.config)
