"""Step 6: Leakage-free feature engineering for global ML, neural, and hybrid models."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_LAGS: tuple[int, ...] = (1, 7, 14, 28)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 28)
CATEGORICAL_ID_COLS: tuple[str, ...] = (
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "event_type_1",
)
HOLIDAY_EVENT_TYPES: frozenset[str] = frozenset({"National", "Religious", "Cultural"})


def compute_days_to_next_event(
    dates: pd.Series,
    has_event: pd.Series,
    max_days: int = 30,
) -> np.ndarray:
    """Compute days until the next known calendar event (0 on event days), capped at max_days."""
    cal = (
        pd.DataFrame({"date": pd.to_datetime(dates), "has_event": has_event.to_numpy(dtype=np.int8)})
        .groupby("date", as_index=False)["has_event"]
        .max()
        .sort_values("date")
        .reset_index(drop=True)
    )
    unique_dates = cal["date"].to_numpy()
    event_mask = cal["has_event"].to_numpy() > 0
    event_dates = unique_dates[event_mask]

    days_map: dict[pd.Timestamp, int] = {}
    if len(event_dates) == 0:
        for dt in unique_dates:
            days_map[pd.Timestamp(dt)] = int(max_days)
    else:
        idx = np.searchsorted(event_dates, unique_dates, side="left")
        for dt, pos in zip(unique_dates, idx):
            if pos >= len(event_dates):
                diff = max_days
            else:
                delta_days = int((pd.Timestamp(event_dates[pos]) - pd.Timestamp(dt)).days)
                diff = min(delta_days, int(max_days))
            days_map[pd.Timestamp(dt)] = diff

    return pd.to_datetime(dates).map(days_map).fillna(max_days).to_numpy(dtype=np.int16)


def fit_categorical_encoders(
    df: pd.DataFrame,
    cols: Sequence[str] = CATEGORICAL_ID_COLS,
) -> dict[str, dict[str, int]]:
    """Fit deterministic string->int category mappings from training data."""
    encoders: dict[str, dict[str, int]] = {}
    for col in cols:
        if col not in df.columns:
            continue
        unique_vals = sorted(df[col].astype(str).unique().tolist())
        encoders[col] = {val: idx for idx, val in enumerate(unique_vals)}
    return encoders


def apply_categorical_encoders(
    df: pd.DataFrame,
    encoders: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Apply fitted string->int category mappings, using -1 for unseen values."""
    out = df.copy()
    for col, mapping in encoders.items():
        if col in out.columns:
            out[f"{col}_code"] = (
                out[col].astype(str).map(mapping).fillna(-1).astype(np.int32)
            )
    return out


def prepare_exogenous_features(
    df: pd.DataFrame,
    encoders: dict[str, dict[str, int]] | None = None,
    max_days_to_event: int = 30,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Build calendar, event, SNAP, price, and identifier features without touching target."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["id", "date"], kind="mergesort").reset_index(drop=True)

    if encoders is None:
        encoders = fit_categorical_encoders(out)
    out = apply_categorical_encoders(out, encoders)

    out["weekday_num"] = out["date"].dt.day_of_week.astype(np.int8)
    out["month"] = out["date"].dt.month.astype(np.int8)
    out["day_of_month"] = out["date"].dt.day.astype(np.int8)
    out["is_weekend"] = (out["weekday_num"] >= 5).astype(np.int8)

    if "has_event" not in out.columns:
        if "event_name_1" in out.columns:
            e1 = out["event_name_1"].astype(str) != "None"
            e2 = (
                out["event_name_2"].astype(str) != "None"
                if "event_name_2" in out.columns
                else False
            )
            out["has_event"] = (e1 | e2).astype(np.int8)
        else:
            out["has_event"] = np.zeros(len(out), dtype=np.int8)
    else:
        out["has_event"] = out["has_event"].astype(np.int8)

    if "event_type_1" in out.columns:
        is_hol = out["event_type_1"].astype(str).isin(HOLIDAY_EVENT_TYPES)
        if "event_type_2" in out.columns:
            is_hol = is_hol | out["event_type_2"].astype(str).isin(HOLIDAY_EVENT_TYPES)
        out["is_holiday"] = is_hol.astype(np.int8)
    else:
        out["is_holiday"] = out["has_event"].astype(np.int8)

    if "snap" in out.columns:
        out["snap"] = out["snap"].fillna(0).astype(np.int8)
    else:
        out["snap"] = np.zeros(len(out), dtype=np.int8)

    out["days_to_next_event"] = compute_days_to_next_event(
        out["date"], out["has_event"], max_days=max_days_to_event
    )

    if "sell_price" in out.columns:
        out["sell_price"] = out["sell_price"].astype(np.float32)
        prev_price_7d = out.groupby("id", observed=True)["sell_price"].shift(7)
        out["price_change_7d"] = (out["sell_price"] - prev_price_7d).fillna(0.0).astype(np.float32)
        denom = prev_price_7d.replace(0.0, np.nan)
        out["price_change_pct_7d"] = (
            ((out["sell_price"] - prev_price_7d) / denom)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype(np.float32)
        )
    else:
        out["sell_price"] = np.zeros(len(out), dtype=np.float32)
        out["price_change_7d"] = np.zeros(len(out), dtype=np.float32)
        out["price_change_pct_7d"] = np.zeros(len(out), dtype=np.float32)

    return out, encoders


def add_target_lag_rolling_features(
    df: pd.DataFrame,
    target_col: str = "sales_clean",
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Add strictly causal (shifted >= 1 day) lag and rolling statistics of target_col."""
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["id", "date"], kind="mergesort").reset_index(drop=True)

    grouped = out.groupby("id", observed=True)[target_col]
    for lag in lags:
        out[f"lag_{int(lag)}"] = grouped.shift(int(lag)).astype(np.float32)

    shifted = grouped.shift(1)
    for win in rolling_windows:
        w = int(win)
        roll = shifted.groupby(out["id"], observed=True, sort=False).rolling(w, min_periods=w)
        out[f"rolling_mean_{w}"] = (
            roll.mean().reset_index(level=0, drop=True).reindex(out.index).astype(np.float32)
        )
        out[f"rolling_std_{w}"] = (
            roll.std(ddof=1)
            .fillna(0.0)
            .reset_index(level=0, drop=True)
            .reindex(out.index)
            .astype(np.float32)
        )

    return out


def get_feature_columns(
    df: pd.DataFrame,
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
) -> list[str]:
    """Return ordered list of model feature columns present in df."""
    candidates = [
        *[f"{col}_code" for col in CATEGORICAL_ID_COLS],
        "weekday_num",
        "month",
        "day_of_month",
        "is_weekend",
        "has_event",
        "is_holiday",
        "snap",
        "days_to_next_event",
        "sell_price",
        "price_change_7d",
        "price_change_pct_7d",
        *[f"lag_{int(lag)}" for lag in lags],
        *[f"rolling_mean_{int(w)}" for w in rolling_windows],
        *[f"rolling_std_{int(w)}" for w in rolling_windows],
    ]
    return [col for col in candidates if col in df.columns]


def create_features(
    df: pd.DataFrame,
    target_col: str = "sales_clean",
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    encoders: dict[str, dict[str, int]] | None = None,
    max_days_to_event: int = 30,
) -> tuple[pd.DataFrame, list[str], dict[str, dict[str, int]]]:
    """Build full leakage-free feature matrix, feature column list, and category encoders."""
    exog, fitted_encoders = prepare_exogenous_features(
        df=df,
        encoders=encoders,
        max_days_to_event=max_days_to_event,
    )
    featured = add_target_lag_rolling_features(
        df=exog,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
    )
    feature_cols = get_feature_columns(featured, lags=lags, rolling_windows=rolling_windows)
    return featured, feature_cols, fitted_encoders
