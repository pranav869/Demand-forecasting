"""Step 4: Demand segmentation using Syntetos-Boylan ADI and CV^2 thresholds."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import DEFAULT_CONFIG_PATH, configure_logging, load_config, resolve_path
from src.models.baselines import time_train_val_split

logger = logging.getLogger(__name__)

DEFAULT_ADI_THRESHOLD = 1.32
DEFAULT_CV2_THRESHOLD = 0.49
VALID_SEGMENTS: tuple[str, ...] = ("smooth", "erratic", "intermittent", "lumpy")
META_COLS: tuple[str, ...] = ("item_id", "dept_id", "cat_id", "store_id", "state_id")


def compute_adi_cv2(sales: np.ndarray | pd.Series) -> tuple[float, float]:
    """Compute Average Demand Interval (ADI) and squared CV (CV^2) of non-zero demand."""
    arr = np.asarray(sales, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D sales array, got shape {arr.shape}.")
    n_days = len(arr)
    if n_days == 0:
        raise ValueError("Cannot compute ADI/CV^2 on an empty series.")

    nonzero = arr[arr > 0]
    n_nonzero = len(nonzero)
    if n_nonzero == 0:
        return float("inf"), 0.0

    adi = float(n_days / n_nonzero)
    mean_nonzero = float(np.mean(nonzero))
    if n_nonzero == 1 or mean_nonzero <= 0.0:
        return adi, 0.0

    std_nonzero = float(np.std(nonzero, ddof=0))
    cv2 = float((std_nonzero / mean_nonzero) ** 2)
    return adi, cv2


def classify_demand_pattern(
    adi: float,
    cv2: float,
    adi_threshold: float = DEFAULT_ADI_THRESHOLD,
    cv2_threshold: float = DEFAULT_CV2_THRESHOLD,
) -> str:
    """Classify a demand series into smooth, erratic, intermittent, or lumpy."""
    if np.isnan(adi) or np.isnan(cv2):
        raise ValueError(f"ADI and CV^2 must not be NaN (got adi={adi}, cv2={cv2}).")

    if adi < adi_threshold and cv2 < cv2_threshold:
        return "smooth"
    if adi < adi_threshold and cv2 >= cv2_threshold:
        return "erratic"
    if adi >= adi_threshold and cv2 < cv2_threshold:
        return "intermittent"
    return "lumpy"


def segment_series(
    df: pd.DataFrame,
    target_col: str = "sales",
    adi_threshold: float = DEFAULT_ADI_THRESHOLD,
    cv2_threshold: float = DEFAULT_CV2_THRESHOLD,
) -> pd.DataFrame:
    """Compute ADI, CV^2, and demand segment for every product-store series."""
    required = {"id", target_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Input DataFrame missing required columns: {sorted(missing)}")

    present_meta = [col for col in META_COLS if col in df.columns]
    records: list[dict[str, object]] = []

    for series_id, grp in df.groupby("id", observed=True, sort=True):
        vals = grp[target_col].to_numpy(dtype=np.float64)
        adi, cv2 = compute_adi_cv2(vals)
        nonzero = vals[vals > 0]
        n_days = int(len(vals))
        n_nonzero = int(len(nonzero))

        row: dict[str, object] = {"id": str(series_id)}
        for col in present_meta:
            row[col] = str(grp[col].iloc[0])

        row.update(
            {
                "n_days": n_days,
                "n_nonzero": n_nonzero,
                "zero_pct": float((n_days - n_nonzero) / n_days * 100.0),
                "mean_sales": float(np.mean(vals)),
                "mean_nonzero": float(np.mean(nonzero)) if n_nonzero > 0 else 0.0,
                "adi": adi,
                "cv2": cv2,
                "segment": classify_demand_pattern(
                    adi=adi,
                    cv2=cv2,
                    adi_threshold=adi_threshold,
                    cv2_threshold=cv2_threshold,
                ),
            }
        )
        records.append(row)

    columns = (
        ["id"]
        + present_meta
        + [
            "n_days",
            "n_nonzero",
            "zero_pct",
            "mean_sales",
            "mean_nonzero",
            "adi",
            "cv2",
            "segment",
        ]
    )
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame.from_records(records, columns=columns)


def summarize_segments(segments_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize series counts, shares, and median ADI/CV^2 per demand segment."""
    total = len(segments_df)
    rows: list[dict[str, object]] = []
    for seg in VALID_SEGMENTS:
        sub = segments_df[segments_df["segment"] == seg]
        count = int(len(sub))
        finite_adi = sub["adi"].replace([np.inf, -np.inf], np.nan).dropna()
        rows.append(
            {
                "segment": seg,
                "series_count": count,
                "share_pct": float(count / total * 100.0) if total else 0.0,
                "median_adi": float(finite_adi.median()) if len(finite_adi) else float("nan"),
                "median_cv2": float(sub["cv2"].median()) if count else float("nan"),
            }
        )
    return pd.DataFrame.from_records(rows)


def run_segmentation_pipeline(config_path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Execute Step 4 demand segmentation and save results/segments.parquet."""
    config = load_config(config_path)
    paths_cfg = config["paths"]
    seg_cfg = config.get("segmentation", {})
    forecast_cfg = config.get("forecast", {})

    adi_threshold = float(seg_cfg.get("adi_threshold", DEFAULT_ADI_THRESHOLD))
    cv2_threshold = float(seg_cfg.get("cv2_threshold", DEFAULT_CV2_THRESHOLD))
    target_col = str(seg_cfg.get("target_col", "sales"))
    use_train_only = bool(seg_cfg.get("use_train_only", True))
    val_days = int(forecast_cfg.get("val_days", 28))

    clean_path = resolve_path(paths_cfg["cleaned_sales_file"])
    results_dir = resolve_path(paths_cfg["results_dir"])
    output_path = resolve_path(paths_cfg.get("segments_file", str(results_dir / "segments.parquet")))

    logger.info("Loading cleaned sales data from %s", clean_path)
    df = pd.read_parquet(clean_path)

    if use_train_only:
        seg_input, _ = time_train_val_split(df, val_days=val_days)
        logger.info(
            "Using training window only (%s to %s, %s rows) for segmentation.",
            seg_input["date"].min().strftime("%Y-%m-%d"),
            seg_input["date"].max().strftime("%Y-%m-%d"),
            f"{len(seg_input):,}",
        )
    else:
        seg_input = df
        logger.info("Using full dataset (%s rows) for segmentation.", f"{len(seg_input):,}")

    segments_df = segment_series(
        df=seg_input,
        target_col=target_col,
        adi_threshold=adi_threshold,
        cv2_threshold=cv2_threshold,
    )
    summary_df = summarize_segments(segments_df)

    logger.info(
        "=== Step 4 Demand Segmentation (%d series | ADI=%.2f, CV^2=%.2f) ===\n%s",
        len(segments_df),
        adi_threshold,
        cv2_threshold,
        summary_df.to_string(index=False),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    segments_df.to_parquet(output_path, engine="pyarrow", index=False)
    logger.info("Saved demand segments to %s", output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for demand segmentation."""
    parser = argparse.ArgumentParser(description="Run Step 4 demand segmentation (ADI / CV^2).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    run_segmentation_pipeline(args.config)
