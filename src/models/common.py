"""Shared helpers for series selection, forecast alignment, and recursive rollout."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from src.data.features import (
    DEFAULT_LAGS,
    DEFAULT_ROLLING_WINDOWS,
    prepare_exogenous_features,
)


def select_series_ids(
    train_df: pd.DataFrame,
    max_series: int | None = None,
    segments_df: pd.DataFrame | None = None,
    seed: int = 42,
) -> list[str]:
    """Select all series or a deterministic stratified subset across segments/categories."""
    all_ids = sorted(train_df["id"].astype(str).unique().tolist())
    if max_series is None or max_series >= len(all_ids):
        return all_ids
    if max_series <= 0:
        return []

    rng = np.random.default_rng(seed)
    meta = train_df[["id"]].drop_duplicates().copy()
    meta["id"] = meta["id"].astype(str)

    strat_col: str | None = None
    if segments_df is not None and {"id", "segment"}.issubset(segments_df.columns):
        seg_map = segments_df[["id", "segment"]].drop_duplicates().copy()
        seg_map["id"] = seg_map["id"].astype(str)
        meta = meta.merge(seg_map, on="id", how="left")
        meta["segment"] = meta["segment"].fillna("unknown")
        strat_col = "segment"
    elif "cat_id" in train_df.columns:
        cat_map = train_df[["id", "cat_id"]].drop_duplicates().copy()
        cat_map["id"] = cat_map["id"].astype(str)
        meta = meta.merge(cat_map, on="id", how="left")
        strat_col = "cat_id"

    if strat_col is None:
        chosen = rng.choice(np.asarray(all_ids), size=max_series, replace=False)
        return sorted(chosen.tolist())

    selected: list[str] = []
    groups = [
        (key, sorted(grp["id"].tolist()))
        for key, grp in meta.groupby(strat_col, observed=True, sort=True)
    ]
    total = len(meta)
    remaining_budget = max_series

    for idx, (_, group_ids) in enumerate(groups):
        if idx == len(groups) - 1:
            take = min(remaining_budget, len(group_ids))
        else:
            share = max(1, int(round(max_series * len(group_ids) / total)))
            take = min(share, len(group_ids), remaining_budget)
        if take > 0:
            picked = rng.choice(np.asarray(group_ids), size=take, replace=False).tolist()
            selected.extend(picked)
            remaining_budget -= len(picked)

    if remaining_budget > 0:
        leftover = sorted(set(all_ids) - set(selected))
        extra = rng.choice(
            np.asarray(leftover), size=min(remaining_budget, len(leftover)), replace=False
        ).tolist()
        selected.extend(extra)

    return sorted(selected[:max_series])


def align_series_forecasts(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    series_forecasts: dict[str, np.ndarray],
    default_value: float = np.nan,
) -> np.ndarray:
    """Align per-series 1..H forecast vectors onto val_df rows by (id, horizon)."""
    if len(val_df) == 0:
        return np.empty(0, dtype=np.float32)

    train_max_date = pd.to_datetime(train_df["date"]).max()
    val_dates = pd.to_datetime(val_df["date"])
    horizons = (val_dates - train_max_date).dt.days.to_numpy()
    series_ids = val_df["id"].astype(str).to_numpy()

    preds = np.full(len(val_df), default_value, dtype=np.float32)
    for i, (sid, h) in enumerate(zip(series_ids, horizons)):
        fc = series_forecasts.get(sid)
        if fc is None or len(fc) == 0 or h < 1:
            continue
        idx = min(int(h) - 1, len(fc) - 1)
        preds[i] = fc[idx]
    return preds


def recursive_tabular_rollout(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    feature_cols: Sequence[str],
    encoders: dict[str, dict[str, int]],
    target_col: str = "sales_clean",
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    max_days_to_event: int = 30,
    base_val_preds: np.ndarray | None = None,
    clip_non_negative: bool = True,
) -> np.ndarray:
    """Perform vectorized day-by-day recursive multi-horizon rollout over val_df."""
    if len(val_df) == 0:
        return np.empty(0, dtype=np.float32)

    max_lookback = max([*lags, *rolling_windows, 7])

    ordered_train = train_df.copy()
    ordered_train["date"] = pd.to_datetime(ordered_train["date"])
    ordered_train = ordered_train.sort_values(["id", "date"], kind="mergesort")

    val_work = val_df.copy()
    val_work["date"] = pd.to_datetime(val_work["date"])
    val_work["_orig_pos"] = np.arange(len(val_work), dtype=np.int64)
    if base_val_preds is not None:
        val_work["_base_pred"] = np.asarray(base_val_preds, dtype=np.float64)

    train_tail = ordered_train.groupby("id", observed=True, sort=False).tail(max_lookback).copy()
    train_tail["_orig_pos"] = -1
    if base_val_preds is not None:
        train_tail["_base_pred"] = 0.0

    combined = pd.concat([train_tail, val_work], ignore_index=True)
    combined_exog, _ = prepare_exogenous_features(
        combined,
        encoders=encoders,
        max_days_to_event=max_days_to_event,
    )
    val_exog = combined_exog[combined_exog["_orig_pos"] >= 0].copy()

    val_series = sorted(val_work["id"].astype(str).unique().tolist())
    series_to_row = {sid: idx for idx, sid in enumerate(val_series)}
    val_dates = np.sort(val_exog["date"].unique())

    history_buf = np.zeros((len(val_series), max_lookback + len(val_dates)), dtype=np.float64)
    for sid, grp in train_tail.groupby("id", observed=True, sort=False):
        s_key = str(sid)
        if s_key not in series_to_row:
            continue
        vals = grp[target_col].to_numpy(dtype=np.float64)
        take = min(len(vals), max_lookback)
        if take > 0:
            history_buf[series_to_row[s_key], max_lookback - take : max_lookback] = vals[-take:]

    preds = np.zeros(len(val_work), dtype=np.float32)

    for step_idx, current_date in enumerate(val_dates):
        step_df = val_exog[val_exog["date"] == current_date].copy()
        s_rows = step_df["id"].astype(str).map(series_to_row).to_numpy(dtype=np.int64)
        t = max_lookback + step_idx

        for lag in lags:
            step_df[f"lag_{int(lag)}"] = history_buf[s_rows, t - int(lag)].astype(np.float32)

        for win in rolling_windows:
            w = int(win)
            window_vals = history_buf[s_rows, t - w : t]
            step_df[f"rolling_mean_{w}"] = window_vals.mean(axis=1).astype(np.float32)
            if w > 1:
                step_df[f"rolling_std_{w}"] = window_vals.std(axis=1, ddof=1).astype(np.float32)
            else:
                step_df[f"rolling_std_{w}"] = np.zeros(len(step_df), dtype=np.float32)

        step_pred = np.asarray(predict_fn(step_df[list(feature_cols)]), dtype=np.float64)
        if base_val_preds is not None:
            step_pred = step_df["_base_pred"].to_numpy(dtype=np.float64) + step_pred
        if clip_non_negative:
            step_pred = np.clip(step_pred, 0.0, None)

        history_buf[s_rows, t] = step_pred
        orig_positions = step_df["_orig_pos"].to_numpy(dtype=np.int64)
        preds[orig_positions] = step_pred.astype(np.float32)

    return preds
