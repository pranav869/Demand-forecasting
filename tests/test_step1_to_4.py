from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.clean import clean_sales_data
from src.evaluation.metrics import bias, mae, mase, rmse, wape
from src.models.baselines import seasonal_naive_forecast, time_train_val_split


def test_clean_sales_data_causal_stockouts_and_outliers() -> None:
    dates = pd.date_range("2020-01-01", periods=20, freq="D")
    sales = [0, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0, 100, 5, 5, 5, 5, 5, 5, 5, 5]
    sell_price = [np.nan, np.nan] + [2.5] * 18
    df = pd.DataFrame(
        {
            "id": ["ITEM_1_CA_1"] * 20,
            "date": dates,
            "sales": sales,
            "sell_price": sell_price,
            "event_name_1": pd.Categorical([None] * 20),
            "event_type_1": pd.Categorical([None] * 20),
            "event_name_2": pd.Categorical([None] * 20),
            "event_type_2": pd.Categorical([None] * 20),
        }
    )

    cleaned = clean_sales_data(df, stockout_run_threshold=7, outlier_quantile=0.90, drop_pre_launch=True)

    assert len(cleaned) == 18
    assert int(cleaned["is_stockout"].sum()) == 7
    assert np.allclose(cleaned.loc[cleaned["is_stockout"], "sales_clean"].to_numpy(), 5.0)
    assert bool(cleaned["is_outlier_capped"].any())
    assert float(cleaned["sales_clean"].max()) < 100.0


def test_metrics_with_zeros() -> None:
    y_true = np.array([0.0, 2.0, 0.0, 6.0])
    y_pred = np.array([1.0, 2.0, 0.0, 5.0])

    assert mae(y_true, y_pred) == pytest.approx(0.5)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(0.5))
    assert wape(y_true, y_pred) == pytest.approx(2.0 / 8.0)
    assert bias(y_true, y_pred) == pytest.approx(0.0)


def test_mase_calculation() -> None:
    dates = pd.date_range("2020-01-01", periods=14, freq="D")
    train_df = pd.DataFrame(
        {
            "id": ["A"] * 14,
            "date": dates,
            "sales": [1, 2, 1, 2, 1, 2, 1, 3, 4, 3, 4, 3, 4, 3],
        }
    )
    val_df = pd.DataFrame(
        {
            "id": ["A"] * 2,
            "date": pd.date_range("2020-01-15", periods=2, freq="D"),
            "sales": [5, 6],
            "pred": [3, 4],
        }
    )
    assert mase(val_df, pred_col="pred", train_df=train_df, seasonality=7) == pytest.approx(1.0)


def test_time_split_and_seasonal_naive() -> None:
    dates = pd.date_range("2020-01-01", periods=21, freq="D")
    sales = list(range(1, 22))
    df = pd.DataFrame({"id": ["S1"] * 21, "date": dates, "sales": sales})

    train_df, val_df = time_train_val_split(df, val_days=14)
    assert train_df["date"].max() < val_df["date"].min()
    assert len(train_df) == 7
    assert len(val_df) == 14

    preds = seasonal_naive_forecast(train_df, val_df, seasonality=7, target_col="sales")
    expected = np.array([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7], dtype=np.float32)
    assert np.array_equal(preds, expected)
