from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import evaluate_predictions, to_long_metrics_table
from src.evaluation.run_eval import ALL_MODELS, run_evaluation_pipeline


def _make_eval_dataset(n_days: int = 56) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    smooth_pattern = [2.0, 2.0, 3.0, 3.0, 4.0, 6.0, 5.0]
    intermittent_pattern = [2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0]

    series_specs = [
        ("SMOOTH_CA_1", "SMOOTH", "CA_1", smooth_pattern),
        ("INTER_TX_1", "INTER", "TX_1", intermittent_pattern),
    ]
    rows = []
    for sid, item, store, pat in series_specs:
        vals = np.tile(pat, n_days // 7 + 1)[:n_days]
        for idx, dt in enumerate(dates):
            rows.append(
                {
                    "id": sid,
                    "item_id": item,
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "store_id": store,
                    "state_id": store[:2],
                    "date": dt,
                    "sales": float(vals[idx]),
                    "sales_clean": float(vals[idx]),
                    "sell_price": 2.5,
                    "snap": int(idx % 10 == 0),
                    "event_name_1": "None",
                    "event_type_1": "None",
                    "event_name_2": "None",
                    "event_type_2": "None",
                    "has_event": int(idx % 14 == 0),
                }
            )
    return pd.DataFrame(rows)


def test_to_long_metrics_table_schema() -> None:
    dates = pd.date_range("2020-01-01", periods=21, freq="D")
    train_df = pd.DataFrame(
        {
            "id": ["A"] * 14,
            "date": dates[:14],
            "sales": [2.0] * 14,
        }
    )
    val_df = pd.DataFrame(
        {
            "id": ["A"] * 7,
            "segment": ["smooth"] * 7,
            "date": dates[14:],
            "sales": [3.0] * 7,
            "pred_m": [2.0] * 7,
        }
    )
    wide = evaluate_predictions(
        val_df=val_df,
        train_df=train_df,
        model_cols={"m1": "pred_m"},
        horizons=(7,),
        group_cols=("segment",),
    )
    long_df = to_long_metrics_table(wide)
    assert list(long_df.columns) == ["model", "segment", "horizon", "metric", "value"]
    assert set(long_df["segment"].unique()) == {"overall", "smooth"}
    assert set(long_df["metric"].unique()) == {"mae", "rmse", "wape", "mase", "bias"}
    bias_val = long_df[(long_df["segment"] == "overall") & (long_df["metric"] == "bias")]["value"].iloc[0]
    assert bias_val == -1.0  # pred 2.0 vs true 3.0 -> under-forecast


def test_run_evaluation_pipeline_all_models_identical_split(tmp_path: Path) -> None:
    df = _make_eval_dataset(n_days=56)
    clean_path = tmp_path / "sales_clean.parquet"
    df.to_parquet(clean_path, index=False)

    segments_path = tmp_path / "segments.parquet"
    metrics_path = tmp_path / "metrics.parquet"
    summary_csv_path = tmp_path / "metrics_summary.csv"
    val_forecasts_path = tmp_path / "val_forecasts.parquet"

    cfg = {
        "seed": 42,
        "paths": {
            "cleaned_sales_file": str(clean_path),
            "results_dir": str(tmp_path),
            "segments_file": str(segments_path),
        },
        "segmentation": {
            "adi_threshold": 1.32,
            "cv2_threshold": 0.49,
            "target_col": "sales",
            "use_train_only": True,
        },
        "baselines": {
            "seasonality": 7,
            "ma_window": 14,
            "damped_trend": True,
            "clip_non_negative": True,
        },
        "features": {
            "lags": [1, 7, 14, 28],
            "rolling_windows": [7, 14, 28],
            "max_days_to_event": 30,
            "target_col": "sales_clean",
        },
        "models": {
            "croston": {"alpha": 0.1, "tsb_alpha_d": 0.1, "tsb_alpha_p": 0.1},
            "sarima": {"order": [1, 0, 0], "seasonal_order": [0, 0, 0, 0], "max_series": 2, "maxiter": 15},
            "prophet": {"max_series": 2, "weekly_seasonality": True, "yearly_seasonality": False, "daily_seasonality": False},
            "gbm": {"n_estimators": 15, "num_leaves": 7, "min_child_samples": 2},
            "lstm": {"max_series": 2, "lookback": 7, "epochs": 2, "batch_size": 16, "patience": 2, "lstm_units": 8},
            "hybrid": {"base_model": "seasonal_naive", "residual_estimator": "gbm", "n_estimators": 10, "min_child_samples": 2},
        },
        "forecast": {
            "horizons": [7, 14],
            "val_days": 14,
        },
        "evaluation": {
            "metrics_file": str(metrics_path),
            "metrics_summary_csv": str(summary_csv_path),
            "val_forecasts_file": str(val_forecasts_path),
            "include_models": list(ALL_MODELS),
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out_metrics, out_csv, out_fc = run_evaluation_pipeline(cfg_path)
    assert out_metrics.exists()
    assert out_csv.exists()
    assert out_fc.exists()
    assert segments_path.exists()

    metrics_df = pd.read_parquet(out_metrics)
    assert list(metrics_df.columns) == ["model", "segment", "horizon", "metric", "value"]
    assert set(metrics_df["horizon"].unique()) == {7, 14}
    assert {"overall", "smooth", "intermittent"}.issubset(set(metrics_df["segment"].unique()))
    assert set(metrics_df["metric"].unique()) == {"mae", "rmse", "wape", "mase", "bias"}
    expected_models = {
        "naive",
        "seasonal_naive",
        "moving_avg_14",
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
    }
    assert set(metrics_df["model"].unique()) == expected_models
    assert np.isfinite(metrics_df["value"]).all()

    val_fc_df = pd.read_parquet(out_fc)
    assert val_fc_df["date"].nunique() == 14
