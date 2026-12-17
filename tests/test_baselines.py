from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.models.baselines import (
    des_forecast,
    moving_average_forecast,
    naive_forecast,
    run_baseline_pipeline,
    ses_forecast,
    tes_forecast,
    time_train_val_split,
)


def _make_series_df(series_map: dict[str, list[float]], n_days: int) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    frames = []
    for sid, vals in series_map.items():
        frames.append(
            pd.DataFrame(
                {
                    "id": [sid] * n_days,
                    "item_id": [sid] * n_days,
                    "cat_id": ["FOODS"] * n_days,
                    "store_id": ["CA_1"] * n_days,
                    "date": dates,
                    "sales": vals,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_ses_des_tes_patterns_and_clipping() -> None:
    n_train = 35
    n_val = 7
    n_total = n_train + n_val

    const_vals = [4.0] * n_total
    trend_vals = [float(i + 1) for i in range(n_total)]
    weekly = [1.0, 1.0, 2.0, 2.0, 3.0, 6.0, 5.0]
    seasonal_vals = weekly * (n_total // 7)
    down_vals = [float(max(0, 40 - 2 * i)) for i in range(n_total)]

    df = _make_series_df(
        {
            "CONST": const_vals,
            "TREND": trend_vals,
            "SEASONAL": seasonal_vals,
            "DOWN": down_vals,
        },
        n_days=n_total,
    )
    train_df, val_df = time_train_val_split(df, val_days=n_val)

    ses_preds = ses_forecast(train_df, val_df)
    des_preds = des_forecast(train_df, val_df, damped_trend=False)
    tes_preds = tes_forecast(train_df, val_df, seasonality=7, damped_trend=False)

    const_mask = (val_df["id"] == "CONST").to_numpy()
    assert np.allclose(ses_preds[const_mask], 4.0)
    assert np.allclose(des_preds[const_mask], 4.0)
    assert np.allclose(tes_preds[const_mask], 4.0)

    trend_mask = (val_df["id"] == "TREND").to_numpy()
    trend_true = val_df.loc[trend_mask, "sales"].to_numpy()
    assert np.mean(np.abs(des_preds[trend_mask] - trend_true)) < 1.0

    seas_mask = (val_df["id"] == "SEASONAL").to_numpy()
    seas_true = val_df.loc[seas_mask, "sales"].to_numpy()
    assert np.allclose(tes_preds[seas_mask], seas_true, atol=0.5)

    assert float(des_preds.min()) >= 0.0
    assert float(tes_preds.min()) >= 0.0


def test_exp_smoothing_short_and_zero_series_fallbacks() -> None:
    df = _make_series_df(
        {
            "SHORT": [1.0, 3.0, 2.0, 4.0, 5.0, 6.0],
            "ZEROS": [0.0] * 6,
            "ONE": [7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
        },
        n_days=6,
    )
    train_df, val_df = time_train_val_split(df, val_days=2)

    for fn in (ses_forecast, des_forecast, tes_forecast):
        preds = fn(train_df, val_df)
        assert len(preds) == len(val_df)
        assert np.isfinite(preds).all()
        zero_mask = (val_df["id"] == "ZEROS").to_numpy()
        assert np.allclose(preds[zero_mask], 0.0)


def test_run_baseline_pipeline_end_to_end(tmp_path: Path) -> None:
    n_days = 42
    weekly = [2.0, 2.0, 3.0, 3.0, 4.0, 7.0, 6.0]
    df = _make_series_df(
        {
            "ITEM_1_CA_1": weekly * 6,
            "ITEM_2_CA_1": [1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0] * 6,
        },
        n_days=n_days,
    )
    clean_path = tmp_path / "sales_clean.parquet"
    df.to_parquet(clean_path, index=False)

    segments_path = tmp_path / "segments.parquet"
    pd.DataFrame(
        {"id": ["ITEM_1_CA_1", "ITEM_2_CA_1"], "segment": ["smooth", "intermittent"]}
    ).to_parquet(segments_path, index=False)

    cfg = {
        "seed": 42,
        "paths": {
            "cleaned_sales_file": str(clean_path),
            "results_dir": str(tmp_path),
            "segments_file": str(segments_path),
        },
        "baselines": {
            "seasonality": 7,
            "ma_window": 14,
            "damped_trend": True,
            "clip_non_negative": True,
        },
        "forecast": {
            "horizons": [7, 14],
            "val_days": 14,
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    metrics_path, forecasts_path = run_baseline_pipeline(cfg_path)
    assert metrics_path.exists()
    assert forecasts_path.exists()

    metrics_df = pd.read_parquet(metrics_path)
    forecasts_df = pd.read_parquet(forecasts_path)

    expected_models = {"seasonal_naive", "naive", "moving_avg_14", "ses", "des", "tes"}
    assert set(metrics_df["model"].unique()) == expected_models
    assert "segment=smooth" in set(metrics_df["scope"].unique())
    assert "segment=intermittent" in set(metrics_df["scope"].unique())
    for col in ("pred_seasonal_naive", "pred_naive", "pred_ma14", "pred_ses", "pred_des", "pred_tes"):
        assert col in forecasts_df.columns
        assert np.isfinite(forecasts_df[col]).all()
