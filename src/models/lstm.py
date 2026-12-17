"""Step 6: Sequence neural models (LSTM and small MLP) with recursive rollout."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from src.data.features import prepare_exogenous_features
from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path
from src.evaluation.metrics import evaluate_predictions
from src.models.baselines import time_train_val_split
from src.models.common import select_series_ids

logger = logging.getLogger(__name__)

SEQ_EXOG_COLS: tuple[str, ...] = (
    "sell_price",
    "snap",
    "has_event",
    "is_weekend",
    "weekday_num",
    "month",
)


def build_sequence_windows(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    lookback: int = 28,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal sliding windows (X: [N, lookback, F], y: [N]) across series."""
    ordered = df.sort_values(["id", "date"], kind="mergesort")
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    for _, grp in ordered.groupby("id", observed=True, sort=False):
        feats = grp[list(feature_cols)].to_numpy(dtype=np.float32)
        targets = grp[target_col].to_numpy(dtype=np.float32)
        n = len(grp)
        if n <= lookback:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(feats[:-1], window_shape=lookback, axis=0)
        # sliding_window_view puts window axis last -> transpose to (N_windows, lookback, F)
        windows = np.moveaxis(windows, -1, 1)
        x_list.append(windows)
        y_list.append(targets[lookback:])

    if not x_list:
        return (
            np.empty((0, lookback, len(feature_cols)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return np.concatenate(x_list, axis=0), np.concatenate(y_list, axis=0)


def build_lstm_model(lookback: int, n_features: int, lstm_units: int = 32) -> tf.keras.Model:
    """Create a compact single-layer LSTM regressor."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(lookback, n_features)),
            tf.keras.layers.LSTM(lstm_units),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def build_mlp_model(lookback: int, n_features: int) -> tf.keras.Model:
    """Create a compact flattened MLP regressor over sequence windows."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(lookback, n_features)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def _train_and_rollout_seq_model(
    model_type: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    series_ids: Sequence[str] | None = None,
    max_series: int | None = 40,
    segments_df: pd.DataFrame | None = None,
    target_col: str = "sales_clean",
    lookback: int = 28,
    epochs: int = 15,
    batch_size: int = 256,
    patience: int = 3,
    lstm_units: int = 32,
    seed: int = 42,
    clip_non_negative: bool = True,
) -> tuple[pd.DataFrame, tf.keras.Model]:
    """Train LSTM or MLP on a series subset and roll out recursively over val_df."""
    tf.keras.utils.set_random_seed(seed)

    if series_ids is None:
        selected = select_series_ids(
            train_df, max_series=max_series, segments_df=segments_df, seed=seed
        )
    else:
        selected = sorted({str(s) for s in series_ids})

    sub_train = train_df[train_df["id"].astype(str).isin(selected)].copy()
    sub_val = val_df[val_df["id"].astype(str).isin(selected)].copy()
    sub_val["date"] = pd.to_datetime(sub_val["date"])
    sub_val = sub_val.sort_values(["id", "date"], kind="mergesort").reset_index(drop=True)

    pred_col = f"pred_{model_type}"
    if len(sub_val) == 0 or len(sub_train) == 0:
        sub_val[pred_col] = np.empty(len(sub_val), dtype=np.float32)
        dummy = build_mlp_model(lookback, len(SEQ_EXOG_COLS) + 1)
        return sub_val, dummy

    sub_train_exog, encoders = prepare_exogenous_features(sub_train)
    sub_val_exog, _ = prepare_exogenous_features(sub_val, encoders=encoders)

    seq_cols = [target_col, *[c for c in SEQ_EXOG_COLS if c in sub_train_exog.columns]]
    scaler = StandardScaler()
    scaled_train = sub_train_exog.copy()
    scaled_train[seq_cols] = scaler.fit_transform(
        sub_train_exog[seq_cols].to_numpy(dtype=np.float32)
    )

    X_all, y_all = build_sequence_windows(
        scaled_train, feature_cols=seq_cols, target_col=target_col, lookback=lookback
    )
    if len(X_all) < 10:
        mean_map = sub_train.groupby("id", observed=True)[target_col].mean()
        sub_val[pred_col] = sub_val["id"].map(mean_map).fillna(0.0).to_numpy(dtype=np.float32)
        dummy = build_mlp_model(lookback, len(seq_cols))
        return sub_val, dummy

    # Chronological internal validation split (tail 15% of windows) for early stopping
    val_split_idx = max(1, int(len(X_all) * 0.85))
    X_tr, y_tr = X_all[:val_split_idx], y_all[:val_split_idx]
    X_es, y_es = X_all[val_split_idx:], y_all[val_split_idx:]

    if model_type == "lstm":
        model = build_lstm_model(lookback=lookback, n_features=len(seq_cols), lstm_units=lstm_units)
    elif model_type == "mlp":
        model = build_mlp_model(lookback=lookback, n_features=len(seq_cols))
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'lstm' or 'mlp'.")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss" if len(X_es) > 0 else "loss",
            patience=patience,
            restore_best_weights=True,
        )
    ]
    fit_kwargs: dict[str, object] = {
        "epochs": epochs,
        "batch_size": batch_size,
        "callbacks": callbacks,
        "verbose": 0,
    }
    if len(X_es) > 0:
        fit_kwargs["validation_data"] = (X_es, y_es)
    model.fit(X_tr, y_tr, **fit_kwargs)

    target_mean = float(scaler.mean_[0])
    target_scale = float(scaler.scale_[0]) if scaler.scale_[0] > 0 else 1.0

    val_series = sorted(sub_val_exog["id"].astype(str).unique().tolist())
    series_to_row = {sid: idx for idx, sid in enumerate(val_series)}
    window_buf = np.zeros((len(val_series), lookback, len(seq_cols)), dtype=np.float32)

    for sid, grp in scaled_train.groupby("id", observed=True, sort=False):
        s_key = str(sid)
        if s_key not in series_to_row:
            continue
        arr = grp[seq_cols].to_numpy(dtype=np.float32)
        take = min(len(arr), lookback)
        if take > 0:
            window_buf[series_to_row[s_key], lookback - take :] = arr[-take:]

    scaled_val_exog = sub_val_exog.copy()
    exog_only_cols = seq_cols[1:]
    if exog_only_cols:
        exog_means = scaler.mean_[1:]
        exog_scales = np.where(scaler.scale_[1:] > 0, scaler.scale_[1:], 1.0)
        scaled_val_exog[exog_only_cols] = (
            sub_val_exog[exog_only_cols].to_numpy(dtype=np.float32) - exog_means
        ) / exog_scales

    scaled_val_exog["_orig_pos"] = np.arange(len(scaled_val_exog), dtype=np.int64)
    val_dates = np.sort(scaled_val_exog["date"].unique())
    preds = np.zeros(len(sub_val_exog), dtype=np.float32)

    for current_date in val_dates:
        step_df = scaled_val_exog[scaled_val_exog["date"] == current_date]
        s_rows = step_df["id"].astype(str).map(series_to_row).to_numpy(dtype=np.int64)

        X_step = window_buf[s_rows]
        raw_step_pred = model.predict(X_step, verbose=0).reshape(-1)
        if clip_non_negative:
            raw_step_pred = np.clip(raw_step_pred, 0.0, None)

        orig_positions = step_df["_orig_pos"].to_numpy(dtype=np.int64)
        preds[orig_positions] = raw_step_pred.astype(np.float32)

        scaled_pred_target = ((raw_step_pred - target_mean) / target_scale).astype(np.float32)
        next_row = np.zeros((len(s_rows), len(seq_cols)), dtype=np.float32)
        next_row[:, 0] = scaled_pred_target
        if exog_only_cols:
            next_row[:, 1:] = step_df[exog_only_cols].to_numpy(dtype=np.float32)

        window_buf[s_rows, :-1, :] = window_buf[s_rows, 1:, :]
        window_buf[s_rows, -1, :] = next_row

    # sub_val_exog was sorted by ["id", "date"] matching sub_val
    sub_val[pred_col] = preds
    return sub_val, model


def lstm_and_mlp_forecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    series_ids: Sequence[str] | None = None,
    max_series: int | None = 40,
    segments_df: pd.DataFrame | None = None,
    target_col: str = "sales_clean",
    lookback: int = 28,
    epochs: int = 15,
    batch_size: int = 256,
    patience: int = 3,
    lstm_units: int = 32,
    seed: int = 42,
) -> pd.DataFrame:
    """Train both LSTM and small MLP on the selected subset and return aligned val predictions."""
    lstm_df, _ = _train_and_rollout_seq_model(
        model_type="lstm",
        train_df=train_df,
        val_df=val_df,
        series_ids=series_ids,
        max_series=max_series,
        segments_df=segments_df,
        target_col=target_col,
        lookback=lookback,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        lstm_units=lstm_units,
        seed=seed,
    )
    mlp_df, _ = _train_and_rollout_seq_model(
        model_type="mlp",
        train_df=train_df,
        val_df=val_df,
        series_ids=series_ids,
        max_series=max_series,
        segments_df=segments_df,
        target_col=target_col,
        lookback=lookback,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        lstm_units=lstm_units,
        seed=seed,
    )
    lstm_df["pred_mlp"] = mlp_df["pred_mlp"].to_numpy(dtype=np.float32)
    return lstm_df


def run_lstm_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, Path]:
    """Run LSTM and small MLP on configured subset and save metrics/forecasts."""
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    paths_cfg = config["paths"]
    forecast_cfg = config.get("forecast", {})
    lstm_cfg = config.get("models", {}).get("lstm", {})

    val_days = int(forecast_cfg.get("val_days", 28))
    horizons = tuple(int(h) for h in forecast_cfg.get("horizons", [7, 14, 28]))
    max_series = lstm_cfg.get("max_series", 40)

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    segments_path = resolve_path(paths_cfg.get("segments_file", str(results_dir / "segments.parquet")))
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(clean_path)
    segments_df = pd.read_parquet(segments_path) if segments_path.exists() else None
    train_df, val_df = time_train_val_split(df, val_days=val_days)

    forecasts_df = lstm_and_mlp_forecast(
        train_df=train_df,
        val_df=val_df,
        max_series=int(max_series) if max_series is not None else None,
        segments_df=segments_df,
        target_col="sales_clean",
        lookback=int(lstm_cfg.get("lookback", 28)),
        epochs=int(lstm_cfg.get("epochs", 15)),
        batch_size=int(lstm_cfg.get("batch_size", 256)),
        patience=int(lstm_cfg.get("patience", 3)),
        lstm_units=int(lstm_cfg.get("lstm_units", 32)),
        seed=seed,
    )
    if segments_df is not None and "segment" not in forecasts_df.columns:
        forecasts_df = forecasts_df.merge(segments_df[["id", "segment"]], on="id", how="left")

    sub_train = train_df[train_df["id"].isin(forecasts_df["id"].unique())]
    metrics_df = evaluate_predictions(
        val_df=forecasts_df,
        train_df=sub_train,
        model_cols={"lstm": "pred_lstm", "mlp": "pred_mlp"},
        target_col="sales",
        horizons=horizons,
        seasonality=7,
    )
    logger.info(
        "=== LSTM & MLP Evaluation (%d series | Overall) ===\n%s",
        forecasts_df["id"].nunique(),
        metrics_df[metrics_df["scope"] == "overall"].sort_values(["horizon", "mae"]).to_string(index=False),
    )

    metrics_path = results_dir / "lstm_metrics.parquet"
    forecasts_path = results_dir / "lstm_forecasts.parquet"
    metrics_df.to_parquet(metrics_path, engine="pyarrow", index=False)
    forecasts_df.to_parquet(forecasts_path, engine="pyarrow", index=False)
    return metrics_path, forecasts_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LSTM and small MLP sequence models.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_lstm_pipeline(args.config)
