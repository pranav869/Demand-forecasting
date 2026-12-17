"""Step 7: Unified time-split evaluation across all models, demand segments, and horizons."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.data.features import DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS
from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path
from src.evaluation.metrics import evaluate_predictions, to_long_metrics_table
from src.models.baselines import (
    des_forecast,
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
    ses_forecast,
    tes_forecast,
    time_train_val_split,
)
from src.models.croston import croston_forecast, tsb_forecast
from src.models.gbm import gbm_forecast
from src.models.hybrid import hybrid_forecast
from src.models.lstm import _train_and_rollout_seq_model
from src.models.prophet_model import prophet_forecast
from src.models.sarima import sarima_forecast
from src.segmentation import DEFAULT_ADI_THRESHOLD, DEFAULT_CV2_THRESHOLD, segment_series

logger = logging.getLogger(__name__)

ALL_MODELS: tuple[str, ...] = (
    "naive",
    "seasonal_naive",
    "moving_avg",
    "ses",
    "des",
    "tes",
    "croston",
    "croston_sba",
    "tsb",
    "sarima",
    "prophet",
    "lightgbm",
    "lstm",
    "mlp",
    "hybrid",
)


def _merge_subset_predictions(
    forecasts_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    src_col: str,
    dst_col: str,
) -> pd.DataFrame:
    """Left-merge subset model predictions onto forecasts_df by (id, date)."""
    work = pred_df[["id", "date", src_col]].copy()
    work["id"] = work["id"].astype(str)
    work["date"] = pd.to_datetime(work["date"])
    work = work.rename(columns={src_col: dst_col})

    out = forecasts_df.copy()
    out["_id_str"] = out["id"].astype(str)
    out["date"] = pd.to_datetime(out["date"])
    out = out.merge(
        work.rename(columns={"id": "_id_str"}),
        on=["_id_str", "date"],
        how="left",
    )
    return out.drop(columns=["_id_str"])


def _load_or_compute_segments(
    train_df: pd.DataFrame,
    segments_path: Path,
    config: dict,
) -> pd.DataFrame:
    """Load precomputed segments or compute them strictly on train_df."""
    if segments_path.exists():
        seg_df = pd.read_parquet(segments_path)
        if {"id", "segment"}.issubset(seg_df.columns):
            return seg_df

    seg_cfg = config.get("segmentation", {})
    seg_df = segment_series(
        df=train_df,
        target_col=str(seg_cfg.get("target_col", "sales")),
        adi_threshold=float(seg_cfg.get("adi_threshold", DEFAULT_ADI_THRESHOLD)),
        cv2_threshold=float(seg_cfg.get("cv2_threshold", DEFAULT_CV2_THRESHOLD)),
    )
    segments_path.parent.mkdir(parents=True, exist_ok=True)
    seg_df.to_parquet(segments_path, engine="pyarrow", index=False)
    logger.info("Computed and saved segments on train split to %s", segments_path)
    return seg_df


def run_evaluation_pipeline(
    config_path: Path = DEFAULT_CONFIG_PATH,
    models: Sequence[str] | None = None,
) -> tuple[Path, Path, Path]:
    """Run all configured models on identical time splits and save results/metrics.parquet."""
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    np.random.seed(seed)

    paths_cfg = config["paths"]
    forecast_cfg = config.get("forecast", {})
    base_cfg = config.get("baselines", {})
    feat_cfg = config.get("features", {})
    models_cfg = config.get("models", {})
    eval_cfg = config.get("evaluation", {})

    val_days = int(forecast_cfg.get("val_days", 28))
    horizons = tuple(int(h) for h in forecast_cfg.get("horizons", [7, 14, 28]))
    seasonality = int(base_cfg.get("seasonality", 7))
    ma_window = int(base_cfg.get("ma_window", 28))
    damped_trend = bool(base_cfg.get("damped_trend", True))
    clip_non_negative = bool(base_cfg.get("clip_non_negative", True))

    lags = tuple(int(x) for x in feat_cfg.get("lags", DEFAULT_LAGS))
    rolling_windows = tuple(int(x) for x in feat_cfg.get("rolling_windows", DEFAULT_ROLLING_WINDOWS))
    max_days_to_event = int(feat_cfg.get("max_days_to_event", 30))
    ml_target_col = str(feat_cfg.get("target_col", "sales_clean"))

    selected_models = list(models) if models is not None else list(eval_cfg.get("include_models", ALL_MODELS))
    unknown = set(selected_models) - set(ALL_MODELS)
    if unknown:
        raise ValueError(f"Unknown model(s) requested: {sorted(unknown)}. Valid: {ALL_MODELS}")

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    segments_path = resolve_path(paths_cfg.get("segments_file", str(results_dir / "segments.parquet")))
    metrics_out_path = resolve_path(eval_cfg.get("metrics_file", str(results_dir / "metrics.parquet")))
    summary_csv_path = resolve_path(
        eval_cfg.get("metrics_summary_csv", str(results_dir / "metrics_summary.csv"))
    )
    val_forecasts_path = resolve_path(
        eval_cfg.get("val_forecasts_file", str(results_dir / "val_forecasts.parquet"))
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(clean_path)
    train_df, val_df = time_train_val_split(df, val_days=val_days)
    assert pd.to_datetime(train_df["date"]).max() < pd.to_datetime(val_df["date"]).min()

    logger.info(
        "Unified Step 7 Split | Train: %s..%s (%s rows) | Val: %s..%s (%s rows)",
        train_df["date"].min().strftime("%Y-%m-%d"),
        train_df["date"].max().strftime("%Y-%m-%d"),
        f"{len(train_df):,}",
        val_df["date"].min().strftime("%Y-%m-%d"),
        val_df["date"].max().strftime("%Y-%m-%d"),
        f"{len(val_df):,}",
    )

    segments_df = _load_or_compute_segments(train_df, segments_path, config)
    seg_lookup = segments_df[["id", "segment"]].drop_duplicates().copy()
    seg_lookup["id"] = seg_lookup["id"].astype(str)

    keep_cols = [c for c in ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "date", "sales", "sales_clean") if c in val_df.columns]
    forecasts_df = val_df[keep_cols].copy()
    forecasts_df["_id_str"] = forecasts_df["id"].astype(str)
    forecasts_df = forecasts_df.merge(
        seg_lookup.rename(columns={"id": "_id_str"}), on="_id_str", how="left"
    ).drop(columns=["_id_str"])
    forecasts_df["segment"] = forecasts_df["segment"].fillna("unknown")

    model_col_map: dict[str, str] = {}

    if "naive" in selected_models:
        logger.info("Running model: naive")
        forecasts_df["pred_naive"] = naive_forecast(train_df, val_df, target_col="sales")
        model_col_map["naive"] = "pred_naive"

    if "seasonal_naive" in selected_models:
        logger.info("Running model: seasonal_naive")
        forecasts_df["pred_seasonal_naive"] = seasonal_naive_forecast(
            train_df, val_df, seasonality=seasonality, target_col="sales"
        )
        model_col_map["seasonal_naive"] = "pred_seasonal_naive"

    if "moving_avg" in selected_models:
        logger.info("Running model: moving_avg_%d", ma_window)
        ma_col = f"pred_ma{ma_window}"
        forecasts_df[ma_col] = moving_average_forecast(
            train_df, val_df, window=ma_window, target_col="sales"
        )
        model_col_map[f"moving_avg_{ma_window}"] = ma_col

    if "ses" in selected_models:
        logger.info("Running model: ses")
        forecasts_df["pred_ses"] = ses_forecast(
            train_df, val_df, target_col="sales", clip_non_negative=clip_non_negative
        )
        model_col_map["ses"] = "pred_ses"

    if "des" in selected_models:
        logger.info("Running model: des")
        forecasts_df["pred_des"] = des_forecast(
            train_df,
            val_df,
            damped_trend=damped_trend,
            target_col="sales",
            clip_non_negative=clip_non_negative,
        )
        model_col_map["des"] = "pred_des"

    if "tes" in selected_models:
        logger.info("Running model: tes")
        forecasts_df["pred_tes"] = tes_forecast(
            train_df,
            val_df,
            seasonality=seasonality,
            damped_trend=damped_trend,
            target_col="sales",
            clip_non_negative=clip_non_negative,
        )
        model_col_map["tes"] = "pred_tes"

    croston_cfg = models_cfg.get("croston", {})
    if "croston" in selected_models:
        logger.info("Running model: croston")
        forecasts_df["pred_croston"] = croston_forecast(
            train_df,
            val_df,
            alpha=float(croston_cfg.get("alpha", 0.1)),
            variant="classic",
            target_col="sales",
        )
        model_col_map["croston"] = "pred_croston"

    if "croston_sba" in selected_models:
        logger.info("Running model: croston_sba")
        forecasts_df["pred_croston_sba"] = croston_forecast(
            train_df,
            val_df,
            alpha=float(croston_cfg.get("alpha", 0.1)),
            variant="sba",
            target_col="sales",
        )
        model_col_map["croston_sba"] = "pred_croston_sba"

    if "tsb" in selected_models:
        logger.info("Running model: tsb")
        forecasts_df["pred_tsb"] = tsb_forecast(
            train_df,
            val_df,
            alpha_d=float(croston_cfg.get("tsb_alpha_d", 0.1)),
            alpha_p=float(croston_cfg.get("tsb_alpha_p", 0.1)),
            target_col="sales",
        )
        model_col_map["tsb"] = "pred_tsb"

    if "sarima" in selected_models:
        sarima_cfg = models_cfg.get("sarima", {})
        max_s = sarima_cfg.get("max_series", 30)
        logger.info("Running model: sarima (max_series=%s)", max_s)
        sarima_df = sarima_forecast(
            train_df=train_df,
            val_df=val_df,
            max_series=int(max_s) if max_s is not None else None,
            segments_df=segments_df,
            order=tuple(int(x) for x in sarima_cfg.get("order", [1, 1, 1])),  # type: ignore[arg-type]
            seasonal_order=tuple(int(x) for x in sarima_cfg.get("seasonal_order", [1, 0, 1, 7])),  # type: ignore[arg-type]
            maxiter=int(sarima_cfg.get("maxiter", 50)),
            target_col=ml_target_col,
            seed=seed,
        )
        forecasts_df = _merge_subset_predictions(forecasts_df, sarima_df, "pred_sarima", "pred_sarima")
        model_col_map["sarima"] = "pred_sarima"

    if "prophet" in selected_models:
        prophet_cfg = models_cfg.get("prophet", {})
        max_s = prophet_cfg.get("max_series", 30)
        logger.info("Running model: prophet (max_series=%s)", max_s)
        prophet_df = prophet_forecast(
            train_df=train_df,
            val_df=val_df,
            max_series=int(max_s) if max_s is not None else None,
            segments_df=segments_df,
            weekly_seasonality=bool(prophet_cfg.get("weekly_seasonality", True)),
            yearly_seasonality=bool(prophet_cfg.get("yearly_seasonality", True)),
            daily_seasonality=bool(prophet_cfg.get("daily_seasonality", False)),
            target_col=ml_target_col,
            seed=seed,
        )
        forecasts_df = _merge_subset_predictions(forecasts_df, prophet_df, "pred_prophet", "pred_prophet")
        model_col_map["prophet"] = "pred_prophet"

    if "lightgbm" in selected_models:
        logger.info("Running model: lightgbm")
        gbm_cfg = dict(models_cfg.get("gbm", {}))
        lgbm_preds, _, _, _ = gbm_forecast(
            train_df=train_df,
            val_df=val_df,
            target_col=ml_target_col,
            lags=lags,
            rolling_windows=rolling_windows,
            max_days_to_event=max_days_to_event,
            gbm_params=gbm_cfg,
            seed=seed,
            clip_non_negative=clip_non_negative,
        )
        forecasts_df["pred_lgbm"] = lgbm_preds
        model_col_map["lightgbm"] = "pred_lgbm"

    lstm_cfg = models_cfg.get("lstm", {})
    for seq_model in ("lstm", "mlp"):
        if seq_model in selected_models:
            max_s = lstm_cfg.get("max_series", 40)
            logger.info("Running model: %s (max_series=%s)", seq_model, max_s)
            seq_df, _ = _train_and_rollout_seq_model(
                model_type=seq_model,
                train_df=train_df,
                val_df=val_df,
                max_series=int(max_s) if max_s is not None else None,
                segments_df=segments_df,
                target_col=ml_target_col,
                lookback=int(lstm_cfg.get("lookback", 28)),
                epochs=int(lstm_cfg.get("epochs", 15)),
                batch_size=int(lstm_cfg.get("batch_size", 256)),
                patience=int(lstm_cfg.get("patience", 3)),
                lstm_units=int(lstm_cfg.get("lstm_units", 32)),
                seed=seed,
                clip_non_negative=clip_non_negative,
            )
            col_name = f"pred_{seq_model}"
            forecasts_df = _merge_subset_predictions(forecasts_df, seq_df, col_name, col_name)
            model_col_map[seq_model] = col_name

    if "hybrid" in selected_models:
        hybrid_cfg = dict(models_cfg.get("hybrid", {}))
        base_model = str(hybrid_cfg.pop("base_model", "seasonal_naive"))
        residual_est = str(hybrid_cfg.pop("residual_estimator", "gbm"))
        logger.info("Running model: hybrid (%s + residual %s)", base_model, residual_est)
        hyb_preds, _, _, _, _ = hybrid_forecast(
            train_df=train_df,
            val_df=val_df,
            base_model=base_model,
            residual_estimator=residual_est,
            target_col=ml_target_col,
            lags=lags,
            rolling_windows=rolling_windows,
            max_days_to_event=max_days_to_event,
            estimator_params=hybrid_cfg,
            seed=seed,
            clip_non_negative=clip_non_negative,
        )
        forecasts_df["pred_hybrid"] = hyb_preds
        model_col_map["hybrid"] = "pred_hybrid"

    wide_frames: list[pd.DataFrame] = []
    for model_name, pred_col in model_col_map.items():
        valid_val = forecasts_df[forecasts_df[pred_col].notna()].copy()
        if valid_val.empty:
            continue
        evaluated_ids = valid_val["id"].unique()
        sub_train = train_df[train_df["id"].isin(evaluated_ids)]
        m_df = evaluate_predictions(
            val_df=valid_val,
            train_df=sub_train,
            model_cols={model_name: pred_col},
            target_col="sales",
            horizons=horizons,
            seasonality=seasonality,
            group_cols=("segment",),
        )
        m_df["n_series"] = int(len(evaluated_ids))
        wide_frames.append(m_df)

    if not wide_frames:
        raise RuntimeError("No evaluation metrics were generated; check selected models and data.")

    wide_df = pd.concat(wide_frames, ignore_index=True)
    wide_df["segment"] = np.where(
        wide_df["scope"] == "overall",
        "overall",
        wide_df["scope"].astype(str).str.replace("segment=", "", regex=False),
    )
    wide_df["bias_tendency"] = np.where(
        wide_df["bias"] > 0,
        "over-forecast",
        np.where(wide_df["bias"] < 0, "under-forecast", "unbiased"),
    )

    long_metrics_df = to_long_metrics_table(wide_df)

    overall_summary = (
        wide_df[wide_df["segment"] == "overall"]
        .sort_values(["horizon", "mae"])[
            ["model", "horizon", "n_series", "mae", "rmse", "wape", "mase", "bias", "bias_tendency"]
        ]
    )
    logger.info("=== Step 7 Model Comparison (Overall) ===\n%s", overall_summary.to_string(index=False))

    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    long_metrics_df.to_parquet(metrics_out_path, engine="pyarrow", index=False)
    wide_df[
        ["model", "segment", "horizon", "n_series", "mae", "rmse", "wape", "mase", "bias", "bias_tendency"]
    ].sort_values(["horizon", "segment", "mae"]).to_csv(summary_csv_path, index=False)
    forecasts_df.to_parquet(val_forecasts_path, engine="pyarrow", index=False)

    logger.info("Saved Step 7 long metrics (%d rows) to %s", len(long_metrics_df), metrics_out_path)
    logger.info("Saved wide summary CSV to %s and validation forecasts to %s", summary_csv_path, val_forecasts_path)
    return metrics_out_path, summary_csv_path, val_forecasts_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 7 unified model evaluation.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(ALL_MODELS),
        default=None,
        help="Optional subset of models to evaluate (defaults to evaluation.include_models in config.yaml).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_evaluation_pipeline(args.config, models=args.models)
