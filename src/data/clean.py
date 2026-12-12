from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path

logger = logging.getLogger(__name__)

EVENT_COLS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]


def handle_missing_values(df: pd.DataFrame, drop_pre_launch: bool = True) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["id", "date"], kind="mergesort").reset_index(drop=True)

    n_before = len(out)
    n_missing_price = int(out["sell_price"].isna().sum())
    if drop_pre_launch:
        out = out[out["sell_price"].notna()].reset_index(drop=True)
        logger.info(
            "Dropped %s pre-launch rows with missing sell_price (%s -> %s rows).",
            f"{n_missing_price:,}",
            f"{n_before:,}",
            f"{len(out):,}",
        )
    else:
        out["sell_price"] = out.groupby("id", observed=True)["sell_price"].ffill().bfill()
        logger.info("Filled %s missing sell_price rows within series.", f"{n_missing_price:,}")

    for col in EVENT_COLS:
        if col in out.columns:
            if isinstance(out[col].dtype, pd.CategoricalDtype):
                if "None" not in out[col].cat.categories:
                    out[col] = out[col].cat.add_categories(["None"])
                out[col] = out[col].fillna("None")
            else:
                out[col] = out[col].fillna("None").astype("category")

    out["has_event"] = (
        (out["event_name_1"].astype(str) != "None")
        | (out["event_name_2"].astype(str) != "None")
    ).astype(np.int8)
    return out


def _detect_long_zero_runs(sales_arr: np.ndarray, threshold: int) -> np.ndarray:
    n = len(sales_arr)
    is_stockout = np.zeros(n, dtype=bool)
    nonzero_idx = np.flatnonzero(sales_arr > 0)
    if len(nonzero_idx) == 0:
        return is_stockout

    first_sale = int(nonzero_idx[0])
    run_start = -1
    for i in range(first_sale, n):
        if sales_arr[i] == 0:
            if run_start == -1:
                run_start = i
        else:
            if run_start != -1 and (i - run_start) >= threshold:
                is_stockout[run_start:i] = True
            run_start = -1
    if run_start != -1 and (n - run_start) >= threshold:
        is_stockout[run_start:n] = True
    return is_stockout


def handle_stockouts(df: pd.DataFrame, threshold: int = 14) -> pd.DataFrame:
    out = df.copy()
    out["sales_clean"] = out["sales"].astype(np.float32)

    stockout_flags = np.zeros(len(out), dtype=bool)
    imputed_vals = out["sales_clean"].to_numpy(copy=True)

    for _, idx in out.groupby("id", observed=True, sort=False).groups.items():
        pos = np.asarray(idx)
        vals = out["sales"].to_numpy()[pos]
        mask = _detect_long_zero_runs(vals, threshold=threshold)
        if not mask.any():
            continue
        stockout_flags[pos[mask]] = True

        pos_sales = np.where(vals > 0, vals.astype(np.float64), np.nan)
        past_pos_mean = (
            pd.Series(pos_sales).expanding(min_periods=1).mean().shift(1).fillna(0.0).to_numpy()
        )
        imputed_vals[pos[mask]] = past_pos_mean[mask].astype(np.float32)

    out["is_stockout"] = stockout_flags
    out["sales_clean"] = imputed_vals.astype(np.float32)
    logger.info(
        "Flagged and imputed %s stockout rows (zero-run >= %d days).",
        f"{int(stockout_flags.sum()):,}",
        threshold,
    )
    return out


def cap_outliers(df: pd.DataFrame, quantile: float = 0.995) -> pd.DataFrame:
    out = df.copy()
    caps = (
        out.groupby("id", observed=True)["sales_clean"]
        .quantile(quantile)
        .rename("_upper_cap")
    )
    out = out.merge(caps, on="id", how="left")
    capped_mask = (out["sales_clean"] > out["_upper_cap"]) & (out["_upper_cap"] > 0)
    out["is_outlier_capped"] = capped_mask.to_numpy(dtype=bool)
    out.loc[capped_mask, "sales_clean"] = out.loc[capped_mask, "_upper_cap"].astype(np.float32)
    out = out.drop(columns=["_upper_cap"])
    logger.info(
        "Capped %s outlier rows above per-series %.3f quantile.",
        f"{int(capped_mask.sum()):,}",
        quantile,
    )
    return out


def clean_sales_data(
    df: pd.DataFrame,
    stockout_run_threshold: int = 14,
    outlier_quantile: float = 0.995,
    drop_pre_launch: bool = True,
) -> pd.DataFrame:
    cleaned = handle_missing_values(df, drop_pre_launch=drop_pre_launch)
    cleaned = handle_stockouts(cleaned, threshold=stockout_run_threshold)
    cleaned = cap_outliers(cleaned, quantile=outlier_quantile)
    return cleaned


def run_clean_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> Path:
    config = load_config(config_path)
    paths_cfg = config["paths"]
    clean_cfg = config.get("cleaning", {})

    input_path = resolve_path(paths_cfg["processed_sales_file"])
    output_path = resolve_path(paths_cfg["cleaned_sales_file"])

    logger.info("Loading processed long sales from %s", input_path)
    df = pd.read_parquet(input_path)

    cleaned = clean_sales_data(
        df=df,
        stockout_run_threshold=int(clean_cfg.get("stockout_run_threshold", 14)),
        outlier_quantile=float(clean_cfg.get("outlier_quantile", 0.995)),
        drop_pre_launch=bool(clean_cfg.get("drop_pre_launch", True)),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(output_path, engine="pyarrow", index=False)
    logger.info(
        "Saved cleaned dataset (%s rows, %d series) to %s",
        f"{len(cleaned):,}",
        cleaned["id"].nunique(),
        output_path,
    )
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean M5 long sales dataset.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_clean_pipeline(args.config)
