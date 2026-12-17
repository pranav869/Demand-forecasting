from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import compute_days_to_next_event, create_features


def _make_feature_test_df(n_days: int = 45) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    events = ["None"] * n_days
    ev_types = ["None"] * n_days
    events[35] = "SuperBowl"
    ev_types[35] = "Sporting"
    events[40] = "MemorialDay"
    ev_types[40] = "National"

    rows = []
    for sid, item, store, offset in [
        ("ITEM_1_CA_1", "ITEM_1", "CA_1", 0.0),
        ("ITEM_2_TX_1", "ITEM_2", "TX_1", 10.0),
    ]:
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
                    "sales_clean": float(idx % 7) + offset + 1.0,
                    "sell_price": 2.0 if idx < 20 else 1.5,
                    "snap": int(idx % 10 == 0),
                    "event_name_1": events[idx],
                    "event_type_1": ev_types[idx],
                    "event_name_2": "None",
                    "event_type_2": "None",
                }
            )
    return pd.DataFrame(rows)


def test_feature_columns_and_days_to_next_event() -> None:
    df = _make_feature_test_df(45)
    feat_df, feature_cols, encoders = create_features(df, max_days_to_event=30)

    expected_cols = {
        "id_code",
        "item_id_code",
        "store_id_code",
        "weekday_num",
        "month",
        "is_weekend",
        "has_event",
        "is_holiday",
        "snap",
        "days_to_next_event",
        "sell_price",
        "price_change_7d",
        "price_change_pct_7d",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_std_7",
        "rolling_mean_14",
        "rolling_std_14",
        "rolling_mean_28",
        "rolling_std_28",
    }
    assert expected_cols.issubset(set(feature_cols))
    assert "ITEM_1_CA_1" in encoders["id"]

    s1 = feat_df[feat_df["id"] == "ITEM_1_CA_1"].sort_values("date").reset_index(drop=True)
    # Event at index 35 -> index 33 is 2 days before, index 35 is 0, index 40 is 0, index 44 is capped at 30
    assert s1.loc[33, "days_to_next_event"] == 2
    assert s1.loc[35, "days_to_next_event"] == 0
    assert s1.loc[35, "is_holiday"] == 0  # Sporting
    assert s1.loc[40, "is_holiday"] == 1  # National
    assert s1.loc[44, "days_to_next_event"] == 30

    # Price drop from 2.0 to 1.5 at idx 20
    assert np.isclose(s1.loc[20, "price_change_7d"], -0.5)
    assert np.isclose(s1.loc[20, "price_change_pct_7d"], -0.25)


def test_no_target_leakage_in_features() -> None:
    df_orig = _make_feature_test_df(45)
    df_perturbed = df_orig.copy()

    cutoff = pd.Timestamp("2020-02-04")  # day index 34
    # Perturb target values at and after cutoff
    mask_future = df_perturbed["date"] >= cutoff
    df_perturbed.loc[mask_future, "sales_clean"] = 9999.0

    feat_orig, feature_cols, _ = create_features(df_orig)
    feat_pert, _, _ = create_features(df_perturbed)

    # All feature columns on rows <= cutoff MUST be strictly identical (no future leakage,
    # and date == cutoff itself must not leak target into its own features!)
    orig_le = feat_orig[feat_orig["date"] <= cutoff].reset_index(drop=True)
    pert_le = feat_pert[feat_pert["date"] <= cutoff].reset_index(drop=True)

    pd.testing.assert_frame_equal(orig_le[feature_cols], pert_le[feature_cols])

    # Sanity check: rows strictly AFTER cutoff DO reflect the changed lag_1
    orig_after = feat_orig[feat_orig["date"] > cutoff].reset_index(drop=True)
    pert_after = feat_pert[feat_pert["date"] > cutoff].reset_index(drop=True)
    assert not orig_after["lag_1"].equals(pert_after["lag_1"])


def test_compute_days_to_next_event_no_events() -> None:
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    has_event = pd.Series([0, 0, 0, 0, 0])
    out = compute_days_to_next_event(pd.Series(dates), has_event, max_days=30)
    assert np.array_equal(out, np.array([30, 30, 30, 30, 30], dtype=np.int16))
