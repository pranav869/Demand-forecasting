"""Step 1: Load raw M5 CSVs, filter to the configured subset, melt to long, and save to parquet."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CALENDAR_COLS = [
    "d",
    "date",
    "wm_yr_wk",
    "weekday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]
CATEGORY_COLS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "d",
    "weekday",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
]


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging to stream INFO+ messages cleanly."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path_value: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve relative config paths against the project root."""
    path = Path(path_value)
    return path if path.is_absolute() else base_dir / path


def filter_sales_subset(
    sales_df: pd.DataFrame,
    store_ids: list[str] | None,
    sample_items: int | None,
    seed: int,
) -> pd.DataFrame:
    """Filter wide sales DataFrame by store_ids and a deterministic item sample before melting."""
    filtered = sales_df
    if store_ids:
        filtered = filtered[filtered["store_id"].isin(store_ids)]
        logger.info("Filtered stores %s -> %d series rows.", store_ids, len(filtered))

    if sample_items is not None:
        unique_items = np.sort(filtered["item_id"].unique())
        if sample_items < len(unique_items):
            rng = np.random.default_rng(seed)
            selected_items = rng.choice(unique_items, size=sample_items, replace=False)
            filtered = filtered[filtered["item_id"].isin(selected_items)]
            logger.info(
                "Sampled %d items (seed=%d) -> %d series rows.",
                sample_items,
                seed,
                len(filtered),
            )
        else:
            logger.info(
                "Requested sample_items=%d >= available=%d; keeping all items.",
                sample_items,
                len(unique_items),
            )

    return filtered.copy()


def melt_sales(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Melt wide daily sales columns (d_1 ... d_N) into long format."""
    day_cols = [col for col in sales_df.columns if col.startswith("d_")]
    if not day_cols:
        raise ValueError("No daily 'd_*' columns found in sales DataFrame.")

    melted = sales_df.melt(
        id_vars=ID_COLS,
        value_vars=day_cols,
        var_name="d",
        value_name="sales",
    )
    logger.info("Melted %d day columns -> %d long rows.", len(day_cols), len(melted))
    return melted


def read_calendar(calendar_path: Path) -> pd.DataFrame:
    """Read calendar CSV and normalize whitespace-padded headers and values."""
    df = pd.read_csv(calendar_path)
    df.columns = df.columns.str.strip()
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
    return df


def join_calendar(sales_long: pd.DataFrame, calendar_df: pd.DataFrame) -> pd.DataFrame:
    """Join calendar attributes onto long sales and select the matching state's SNAP flag."""
    cal_subset = calendar_df[CALENDAR_COLS].copy()
    merged = sales_long.merge(cal_subset, on="d", how="left", validate="many_to_one")

    snap = np.zeros(len(merged), dtype=np.int8)
    for state in merged["state_id"].dropna().unique():
        snap_col = f"snap_{state}"
        if snap_col not in merged.columns:
            raise KeyError(f"Expected calendar column '{snap_col}' for state '{state}'.")
        mask = merged["state_id"] == state
        snap[mask.to_numpy()] = merged.loc[mask, snap_col].to_numpy(dtype=np.int8)

    merged["snap"] = snap
    merged = merged.drop(columns=["snap_CA", "snap_TX", "snap_WI"])
    return merged


def join_sell_prices(sales_long: pd.DataFrame, prices_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join weekly sell prices onto long sales without filling missing prices."""
    stores = sales_long["store_id"].unique()
    items = sales_long["item_id"].unique()
    prices_subset = prices_df[
        prices_df["store_id"].isin(stores) & prices_df["item_id"].isin(items)
    ]
    merged = sales_long.merge(
        prices_subset,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
        validate="many_to_one",
    )
    return merged


def _safe_int_downcast(series: pd.Series) -> pd.Series:
    """Downcast an integer series to int8, int16, or int32 based on observed range."""
    min_val = int(series.min())
    max_val = int(series.max())
    if -128 <= min_val and max_val <= 127:
        return series.astype(np.int8)
    if -32768 <= min_val and max_val <= 32767:
        return series.astype(np.int16)
    return series.astype(np.int32)


def downcast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric, date, and categorical columns to minimize memory usage."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    for col in CATEGORY_COLS:
        if col in out.columns:
            out[col] = out[col].astype("category")

    for col in ["sales", "wm_yr_wk", "year", "month", "snap"]:
        if col in out.columns:
            out[col] = _safe_int_downcast(out[col])

    if "sell_price" in out.columns:
        out["sell_price"] = out["sell_price"].astype(np.float32)

    out = out.sort_values(["id", "date"], kind="mergesort").reset_index(drop=True)
    return out


def log_summary_checks(df: pd.DataFrame) -> None:
    """Log dataset shape, date coverage, memory footprint, and missing price diagnostics."""
    n_rows = len(df)
    n_series = df["id"].nunique()
    min_date = df["date"].min().strftime("%Y-%m-%d")
    max_date = df["date"].max().strftime("%Y-%m-%d")
    mem_mb = df.memory_usage(deep=True).sum() / (1024**2)
    missing_prices = int(df["sell_price"].isna().sum())
    missing_pct = (missing_prices / n_rows * 100.0) if n_rows else 0.0

    logger.info("=== Step 1 Dataset Summary Checks ===")
    logger.info("Total rows: %s", f"{n_rows:,}")
    logger.info("Unique series (id): %s", f"{n_series:,}")
    logger.info("Date range: %s to %s", min_date, max_date)
    logger.info("Memory usage (deep): %.2f MB", mem_mb)
    logger.info(
        "Missing sell_price rows: %s (%.2f%%) — occurs because the item was not yet "
        "on sale in that store during that week (left un-imputed for Step 2).",
        f"{missing_prices:,}",
        missing_pct,
    )
    logger.info("Column dtypes:\n%s", df.dtypes.to_string())


def run_load_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Execute Step 1 loading pipeline and write sales_long.parquet."""
    config = load_config(config_path)
    seed = int(config["seed"])
    paths_cfg = config["paths"]
    subset_cfg = config["subset"]

    sales_path = resolve_path(paths_cfg["sales_file"])
    calendar_path = resolve_path(paths_cfg["calendar_file"])
    prices_path = resolve_path(paths_cfg["sell_prices_file"])
    output_path = resolve_path(paths_cfg["processed_sales_file"])

    logger.info("Reading raw CSV files from %s", resolve_path(paths_cfg["raw_dir"]))
    sales_df = pd.read_csv(sales_path)
    calendar_df = read_calendar(calendar_path)
    prices_df = pd.read_csv(prices_path)

    sales_subset = filter_sales_subset(
        sales_df=sales_df,
        store_ids=subset_cfg.get("store_ids"),
        sample_items=subset_cfg.get("sample_items"),
        seed=seed,
    )
    sales_long = melt_sales(sales_subset)
    sales_long = join_calendar(sales_long, calendar_df)
    sales_long = join_sell_prices(sales_long, prices_df)
    sales_long = downcast_dtypes(sales_long)

    log_summary_checks(sales_long)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sales_long.to_parquet(output_path, engine="pyarrow", index=False)
    logger.info("Saved processed dataset to %s", output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the data loader."""
    parser = argparse.ArgumentParser(description="Load and melt M5 subset to parquet.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config.yaml",
    )
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_load_pipeline(args.config)
