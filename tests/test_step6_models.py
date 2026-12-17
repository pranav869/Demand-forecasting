from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import time_train_val_split
from src.models.croston import (
    croston_forecast,
    croston_forecast_1d,
    tsb_forecast,
    tsb_forecast_1d,
)
from src.models.gbm import gbm_forecast
from src.models.hybrid import hybrid_forecast
from src.models.lstm import lstm_and_mlp_forecast
from src.models.prophet_model import prophet_forecast
from src.models.sarima import sarima_forecast, sarima_forecast_1d


def _make_synthetic_panel(n_days: int = 70) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    weekly = np.array([1.0, 1.5, 2.0, 2.0, 3.0, 6.0, 5.0], dtype=np.float32)

    frames = []
    for sid, item, store, scale in [
        ("ITEM_1_CA_1", "ITEM_1", "CA_1", 1.0),
        ("ITEM_2_TX_1", "ITEM_2", "TX_1", 2.0),
    ]:
        sales = np.tile(weekly, n_days // 7 + 1)[:n_days] * scale
        frames.append(
            pd.DataFrame(
                {
                    "id": [sid] * n_days,
                    "item_id": [item] * n_days,
                    "dept_id": ["FOODS_1"] * n_days,
                    "cat_id": ["FOODS"] * n_days,
                    "store_id": [store] * n_days,
                    "state_id": [store[:2]] * n_days,
                    "date": dates,
                    "sales": sales,
                    "sales_clean": sales,
                    "sell_price": [3.0] * n_days,
                    "snap": [1 if i % 15 == 0 else 0 for i in range(n_days)],
                    "event_name_1": ["None"] * n_days,
                    "event_type_1": ["None"] * n_days,
                    "event_name_2": ["None"] * n_days,
                    "event_type_2": ["None"] * n_days,
                    "has_event": [1 if i % 20 == 0 else 0 for i in range(n_days)],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_croston_sba_and_tsb_behavior() -> None:
    assert np.allclose(croston_forecast_1d(np.zeros(20), horizon=5), 0.0)
    assert np.allclose(tsb_forecast_1d(np.zeros(20), horizon=5), 0.0)

    intermittent = np.array([4.0, 0.0] * 25)
    classic = croston_forecast_1d(intermittent, horizon=7, alpha=0.2, variant="classic")
    sba = croston_forecast_1d(intermittent, horizon=7, alpha=0.2, variant="sba")
    assert classic[0] == pytest.approx(2.0, abs=0.05)
    assert sba[0] == pytest.approx(classic[0] * (1.0 - 0.2 / 2.0), rel=1e-5)

    # Obsolescence: 10 active days followed by 30 zeros -> TSB decays below Croston
    obsolete = np.concatenate([np.full(10, 5.0), np.zeros(30)])
    croston_obs = croston_forecast_1d(obsolete, horizon=5, alpha=0.1, variant="classic")
    tsb_obs = tsb_forecast_1d(obsolete, horizon=5, alpha_d=0.1, alpha_p=0.1)
    assert tsb_obs[0] < croston_obs[0] * 0.1

    df = _make_synthetic_panel(42)
    train_df, val_df = time_train_val_split(df, val_days=7)
    assert len(croston_forecast(train_df, val_df)) == len(val_df)
    assert len(tsb_forecast(train_df, val_df)) == len(val_df)


def test_sarima_and_prophet_forecasts() -> None:
    weekly = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 6.0, 5.0] * 6)
    fc, low, up = sarima_forecast_1d(weekly, horizon=7, maxiter=25)
    assert len(fc) == 7
    assert np.isfinite(fc).all()
    assert np.all(fc >= 0.0)
    assert np.all(low <= fc + 1e-5)
    assert np.all(fc <= up + 1e-5)

    df = _make_synthetic_panel(56)
    train_df, val_df = time_train_val_split(df, val_days=7)

    sarima_df = sarima_forecast(train_df, val_df, max_series=2, maxiter=25)
    assert len(sarima_df) == len(val_df)
    assert np.isfinite(sarima_df["pred_sarima"]).all()
    assert float(sarima_df["pred_sarima"].min()) >= 0.0

    prophet_df = prophet_forecast(
        train_df,
        val_df,
        max_series=2,
        yearly_seasonality=False,
    )
    assert len(prophet_df) == len(val_df)
    assert np.isfinite(prophet_df["pred_prophet"]).all()
    assert float(prophet_df["pred_prophet"].min()) >= 0.0
    assert np.all(prophet_df["prophet_lower"] <= prophet_df["prophet_upper"] + 1e-5)


def test_gbm_and_hybrid_recursive_rollout() -> None:
    df = _make_synthetic_panel(63)
    train_df, val_df = time_train_val_split(df, val_days=7)

    gbm_preds, _, feat_cols, _ = gbm_forecast(
        train_df=train_df,
        val_df=val_df,
        gbm_params={"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5},
        seed=42,
    )
    assert len(gbm_preds) == len(val_df)
    assert "lag_28" in feat_cols
    assert np.isfinite(gbm_preds).all()
    assert float(gbm_preds.min()) >= 0.0

    for est in ("gbm", "rf"):
        hyb_preds, base_preds, _, _, _ = hybrid_forecast(
            train_df=train_df,
            val_df=val_df,
            base_model="seasonal_naive",
            residual_estimator=est,
            estimator_params={"n_estimators": 15, "min_child_samples": 5}
            if est == "gbm"
            else {"n_estimators": 10, "max_depth": 5},
            seed=42,
        )
        assert len(hyb_preds) == len(val_df)
        assert len(base_preds) == len(val_df)
        assert np.isfinite(hyb_preds).all()
        assert float(hyb_preds.min()) >= 0.0


def test_lstm_and_mlp_sequence_models() -> None:
    df = _make_synthetic_panel(63)
    train_df, val_df = time_train_val_split(df, val_days=7)

    seq_df = lstm_and_mlp_forecast(
        train_df=train_df,
        val_df=val_df,
        max_series=2,
        lookback=7,
        epochs=2,
        batch_size=16,
        patience=2,
        lstm_units=8,
        seed=42,
    )
    assert len(seq_df) == len(val_df)
    assert np.isfinite(seq_df["pred_lstm"]).all()
    assert np.isfinite(seq_df["pred_mlp"]).all()
    assert float(seq_df["pred_lstm"].min()) >= 0.0
    assert float(seq_df["pred_mlp"].min()) >= 0.0
