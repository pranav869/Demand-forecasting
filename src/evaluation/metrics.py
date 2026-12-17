from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return 0.0 if float(np.sum(np.abs(y_pred))) == 0.0 else float("inf")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_pred - y_true))


def compute_series_mase_scales(
    train_df: pd.DataFrame,
    target_col: str = "sales",
    seasonality: int = 7,
) -> pd.Series:
    ordered = train_df.sort_values(["id", "date"])
    scales: dict[str, float] = {}
    for series_id, grp in ordered.groupby("id", observed=True, sort=False):
        vals = grp[target_col].to_numpy(dtype=np.float64)
        if len(vals) > seasonality:
            denom = float(np.mean(np.abs(vals[seasonality:] - vals[:-seasonality])))
        elif len(vals) > 1:
            denom = float(np.mean(np.abs(np.diff(vals))))
        else:
            denom = 0.0
        scales[str(series_id)] = denom if denom > 0.0 else 1.0
    return pd.Series(scales, name="mase_scale")


def mase(
    val_df: pd.DataFrame,
    pred_col: str,
    target_col: str = "sales",
    scales: pd.Series | None = None,
    train_df: pd.DataFrame | None = None,
    seasonality: int = 7,
) -> float:
    if scales is None:
        if train_df is None:
            raise ValueError("Provide either scales or train_df to compute MASE.")
        scales = compute_series_mase_scales(train_df, target_col=target_col, seasonality=seasonality)

    per_series_mae = (
        val_df.assign(_abs_err=np.abs(val_df[target_col].to_numpy(dtype=np.float64) - val_df[pred_col].to_numpy(dtype=np.float64)))
        .groupby("id", observed=True)["_abs_err"]
        .mean()
    )
    aligned_scales = scales.reindex(per_series_mae.index.astype(str)).fillna(1.0).to_numpy()
    return float(np.mean(per_series_mae.to_numpy() / aligned_scales))


def evaluate_predictions(
    val_df: pd.DataFrame,
    train_df: pd.DataFrame,
    model_cols: dict[str, str],
    target_col: str = "sales",
    horizons: tuple[int, ...] = (7, 14, 28),
    seasonality: int = 7,
    group_cols: tuple[str, ...] = ("store_id", "cat_id", "segment"),
) -> pd.DataFrame:
    scales = compute_series_mase_scales(train_df, target_col=target_col, seasonality=seasonality)
    val_dates = np.sort(val_df["date"].unique())
    records: list[dict[str, object]] = []
    active_group_cols = [col for col in group_cols if col in val_df.columns]

    for h in horizons:
        if h > len(val_dates):
            continue
        cutoff_date = val_dates[h - 1]
        sub = val_df[val_df["date"] <= cutoff_date]
        y_true = sub[target_col].to_numpy(dtype=np.float64)

        for model_name, pred_col in model_cols.items():
            y_pred = sub[pred_col].to_numpy(dtype=np.float64)
            records.append(
                {
                    "model": model_name,
                    "scope": "overall",
                    "horizon": int(h),
                    "mae": mae(y_true, y_pred),
                    "rmse": rmse(y_true, y_pred),
                    "wape": wape(y_true, y_pred),
                    "mase": mase(sub, pred_col=pred_col, target_col=target_col, scales=scales),
                    "bias": bias(y_true, y_pred),
                }
            )

        for group_col in active_group_cols:
            for group_val, grp in sub.groupby(group_col, observed=True):
                y_g_true = grp[target_col].to_numpy(dtype=np.float64)
                for model_name, pred_col in model_cols.items():
                    y_g_pred = grp[pred_col].to_numpy(dtype=np.float64)
                    records.append(
                        {
                            "model": model_name,
                            "scope": f"{group_col}={group_val}",
                            "horizon": int(h),
                            "mae": mae(y_g_true, y_g_pred),
                            "rmse": rmse(y_g_true, y_g_pred),
                            "wape": wape(y_g_true, y_g_pred),
                            "mase": mase(grp, pred_col=pred_col, target_col=target_col, scales=scales),
                            "bias": bias(y_g_true, y_g_pred),
                        }
                    )

    return pd.DataFrame.from_records(records)


def to_long_metrics_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Convert wide evaluation metrics into (model, segment, horizon, metric, value) format."""
    metric_cols = ["mae", "rmse", "wape", "mase", "bias"]
    if metrics_df.empty:
        return pd.DataFrame(columns=["model", "segment", "horizon", "metric", "value"])

    seg_mask = (metrics_df["scope"] == "overall") | metrics_df["scope"].astype(str).str.startswith("segment=")
    filtered = metrics_df.loc[seg_mask].copy()
    filtered["segment"] = np.where(
        filtered["scope"] == "overall",
        "overall",
        filtered["scope"].astype(str).str.replace("segment=", "", regex=False),
    )

    present_metrics = [m for m in metric_cols if m in filtered.columns]
    long_df = filtered.melt(
        id_vars=["model", "segment", "horizon"],
        value_vars=present_metrics,
        var_name="metric",
        value_name="value",
    )
    long_df["horizon"] = long_df["horizon"].astype(int)
    long_df["value"] = long_df["value"].astype(float)
    return long_df.sort_values(["horizon", "segment", "model", "metric"]).reset_index(drop=True)
