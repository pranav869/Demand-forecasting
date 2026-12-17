from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.segmentation import (
    classify_demand_pattern,
    compute_adi_cv2,
    run_segmentation_pipeline,
    segment_series,
    summarize_segments,
)


def test_compute_adi_cv2_values_and_edge_cases() -> None:
    adi_smooth, cv2_smooth = compute_adi_cv2(np.array([2, 2, 2, 2]))
    assert adi_smooth == pytest.approx(1.0)
    assert cv2_smooth == pytest.approx(0.0)

    adi_int, cv2_int = compute_adi_cv2(np.array([4, 0, 4, 0]))
    assert adi_int == pytest.approx(2.0)
    assert cv2_int == pytest.approx(0.0)

    adi_zero, cv2_zero = compute_adi_cv2(np.array([0, 0, 0, 0]))
    assert np.isinf(adi_zero)
    assert cv2_zero == pytest.approx(0.0)

    adi_one, cv2_one = compute_adi_cv2(np.array([0, 5, 0, 0]))
    assert adi_one == pytest.approx(4.0)
    assert cv2_one == pytest.approx(0.0)

    with pytest.raises(ValueError):
        compute_adi_cv2(np.array([]))


def test_classify_demand_pattern_thresholds() -> None:
    assert classify_demand_pattern(1.0, 0.1) == "smooth"
    assert classify_demand_pattern(1.0, 0.49) == "erratic"
    assert classify_demand_pattern(1.32, 0.2) == "intermittent"
    assert classify_demand_pattern(1.32, 0.49) == "lumpy"
    assert classify_demand_pattern(float("inf"), 0.0) == "intermittent"

    with pytest.raises(ValueError):
        classify_demand_pattern(float("nan"), 0.2)


def test_segment_series_all_four_quadrants() -> None:
    dates = pd.date_range("2020-01-01", periods=10, freq="D")
    series_data = {
        "S_SMOOTH": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        "S_ERRATIC": [1, 1, 1, 1, 1, 1, 1, 1, 1, 20],
        "S_INTERMITTENT": [3, 0, 0, 3, 0, 0, 3, 0, 0, 3],
        "S_LUMPY": [1, 0, 0, 1, 0, 0, 1, 0, 0, 20],
    }

    frames = []
    for sid, vals in series_data.items():
        frames.append(
            pd.DataFrame(
                {
                    "id": [sid] * 10,
                    "item_id": [sid] * 10,
                    "cat_id": ["FOODS"] * 10,
                    "store_id": ["CA_1"] * 10,
                    "date": dates,
                    "sales": vals,
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)

    seg_df = segment_series(df, target_col="sales")
    seg_map = dict(zip(seg_df["id"], seg_df["segment"]))

    assert seg_map == {
        "S_SMOOTH": "smooth",
        "S_ERRATIC": "erratic",
        "S_INTERMITTENT": "intermittent",
        "S_LUMPY": "lumpy",
    }

    summary = summarize_segments(seg_df)
    assert summary["series_count"].tolist() == [1, 1, 1, 1]
    assert summary["share_pct"].sum() == pytest.approx(100.0)


def test_run_segmentation_pipeline_uses_train_only(tmp_path: Path) -> None:
    dates = pd.date_range("2020-01-01", periods=12, freq="D")
    # Train window (first 10 days): smooth (all 2s); Val window (last 2 days): extreme spikes
    df = pd.DataFrame(
        {
            "id": ["A_CA_1"] * 12,
            "item_id": ["A"] * 12,
            "cat_id": ["FOODS"] * 12,
            "store_id": ["CA_1"] * 12,
            "date": dates,
            "sales": [2] * 10 + [100, 200],
        }
    )
    clean_path = tmp_path / "sales_clean.parquet"
    out_path = tmp_path / "segments.parquet"
    df.to_parquet(clean_path, index=False)

    cfg = {
        "seed": 42,
        "paths": {
            "cleaned_sales_file": str(clean_path),
            "results_dir": str(tmp_path),
            "segments_file": str(out_path),
        },
        "segmentation": {
            "adi_threshold": 1.32,
            "cv2_threshold": 0.49,
            "target_col": "sales",
            "use_train_only": True,
        },
        "forecast": {"val_days": 2},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    saved = run_segmentation_pipeline(cfg_path)
    assert saved == out_path
    assert out_path.exists()

    result = pd.read_parquet(out_path)
    assert len(result) == 1
    assert result.loc[0, "n_days"] == 10
    assert result.loc[0, "segment"] == "smooth"
