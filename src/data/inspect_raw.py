from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, read_calendar, resolve_path

logger = logging.getLogger(__name__)


def inspect_raw_datasets(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, object]:
    config = load_config(config_path)
    paths_cfg = config["paths"]

    sales_path = resolve_path(paths_cfg["sales_file"])
    calendar_path = resolve_path(paths_cfg["calendar_file"])
    prices_path = resolve_path(paths_cfg["sell_prices_file"])

    sales_meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    sales_header = pd.read_csv(sales_path, nrows=0).columns.tolist()
    day_cols = [c for c in sales_header if c.startswith("d_")]
    sales_meta = pd.read_csv(sales_path, usecols=sales_meta_cols)

    calendar_df = read_calendar(calendar_path)
    calendar_df["date"] = pd.to_datetime(calendar_df["date"])

    prices_df = pd.read_csv(prices_path)

    summary = {
        "sales_rows": len(sales_meta),
        "sales_total_cols": len(sales_header),
        "sales_day_range": (day_cols[0], day_cols[-1], len(day_cols)),
        "unique_items": int(sales_meta["item_id"].nunique()),
        "unique_depts": sorted(sales_meta["dept_id"].unique().tolist()),
        "unique_cats": sorted(sales_meta["cat_id"].unique().tolist()),
        "unique_stores": sorted(sales_meta["store_id"].unique().tolist()),
        "unique_states": sorted(sales_meta["state_id"].unique().tolist()),
        "calendar_rows": len(calendar_df),
        "calendar_cols": calendar_df.columns.tolist(),
        "calendar_date_range": (
            calendar_df["date"].min().strftime("%Y-%m-%d"),
            calendar_df["date"].max().strftime("%Y-%m-%d"),
        ),
        "prices_rows": len(prices_df),
        "prices_cols": prices_df.columns.tolist(),
        "prices_week_range": (int(prices_df["wm_yr_wk"].min()), int(prices_df["wm_yr_wk"].max())),
        "prices_nulls": int(prices_df.isna().sum().sum()),
    }

    logger.info("=== Raw M5 Dataset Inspection ===")
    logger.info("sales_train_validation: %d series x %d columns (%s .. %s, %d days)",
                summary["sales_rows"], summary["sales_total_cols"],
                day_cols[0], day_cols[-1], len(day_cols))
    logger.info("Unique product IDs: %d | Categories: %s | Departments: %s",
                summary["unique_items"], summary["unique_cats"], summary["unique_depts"])
    logger.info("Unique store IDs (%d): %s | States: %s",
                len(summary["unique_stores"]), summary["unique_stores"], summary["unique_states"])
    logger.info("calendar: %d rows | columns=%s | date range=%s to %s",
                summary["calendar_rows"], summary["calendar_cols"],
                summary["calendar_date_range"][0], summary["calendar_date_range"][1])
    logger.info("sell_prices: %d rows | columns=%s | wm_yr_wk=%d..%d | nulls=%d",
                summary["prices_rows"], summary["prices_cols"],
                summary["prices_week_range"][0], summary["prices_week_range"][1], summary["prices_nulls"])
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect raw M5 CSV files.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    inspect_raw_datasets(args.config)
