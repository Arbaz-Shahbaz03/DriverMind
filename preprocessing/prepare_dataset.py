"""End-to-end NGSIM preprocessing pipeline for DriveMind (Phase 2).

Runs:
    1. Load raw CSV from data/raw/ (never overwrites raw files).
    2. Clean data & convert imperial units to metric.
    3. Extract 15 prediction-time traffic features.
    4. Generate 3-class manoeuvre labels (KEEP_LANE / LEFT / RIGHT).
    5. Split strictly by `vehicle_id` into train / val / test (zero overlap).
    6. Fit StandardScaler statistics ONLY on training features.
    7. Save processed datasets, scaler stats, and preprocessing metadata in data/processed/.

Usage:
    python -m preprocessing.prepare_dataset
    python -m preprocessing.prepare_dataset --input data/raw/ngsim_us101_raw.csv
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from preprocessing.clean_data import clean_ngsim_dataframe
from preprocessing.feature_engineering import (
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    MAX_SENSOR_DIST_M,
    extract_traffic_features,
)
from preprocessing.generate_labels import LABEL_MAP, generate_manoeuvre_labels
from preprocessing.inspect_dataset import find_raw_csv
from utils.config_loader import PROJECT_ROOT


DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VALID_US101_LANES = (1, 2, 3, 4, 5)


def split_by_vehicle(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train/val/test sets grouped strictly by vehicle_id."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be in (0, 1) and sum to < 1.")

    unique_vehicles = df["vehicle_id"].unique().copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_vehicles)

    n_total = len(unique_vehicles)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))

    train_ids = set(unique_vehicles[:n_train])
    val_ids = set(unique_vehicles[n_train : n_train + n_val])
    test_ids = set(unique_vehicles[n_train + n_val :])

    # Explicit zero-leakage assertion.
    assert len(train_ids & val_ids) == 0, "Vehicle leakage between train and val!"
    assert len(train_ids & test_ids) == 0, "Vehicle leakage between train and test!"
    assert len(val_ids & test_ids) == 0, "Vehicle leakage between val and test!"

    train_df = df[df["vehicle_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["vehicle_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["vehicle_id"].isin(test_ids)].reset_index(drop=True)
    return train_df, val_df, test_df


def fit_standard_scaler(x_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and std strictly from training data."""
    mean = x_train.mean(axis=0).astype(np.float32)
    std = x_train.std(axis=0).astype(np.float32)
    # Guard against division by zero for constant features.
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def apply_standard_scaler(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply saved standardization statistics."""
    return ((x - mean) / std).astype(np.float32)


def class_distribution(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Return exact counts and percentages for each manoeuvre class."""
    total = len(df)
    dist: Dict[str, Dict[str, Any]] = {}
    for cls_id, cls_name in LABEL_MAP.items():
        cnt = int((df["label"] == cls_id).sum())
        pct = round(100.0 * cnt / total, 3) if total > 0 else 0.0
        dist[cls_name] = {"class_id": cls_id, "count": cnt, "percent": pct}
    return dist


def run_prepare_pipeline(
    input_path: str | Path | None = None,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
    horizon_frames: int = 20,
    confirm_frames: int = 5,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute the full NGSIM preparation pipeline and save artifacts."""
    csv_path = find_raw_csv(input_path)
    print(f"Loading raw NGSIM dataset: {csv_path}")
    raw_df = pd.read_csv(csv_path, na_values=["NA", "na", "N/A", ""])

    cleaned_df, clean_stats = clean_ngsim_dataframe(raw_df, valid_lanes=VALID_US101_LANES)
    print(
        f"Cleaned: {clean_stats['cleaned_rows']:,} / {clean_stats['raw_rows']:,} rows "
        f"({clean_stats['unique_vehicles_cleaned']} vehicles, "
        f"{clean_stats['dropped_duplicates']:,} duplicates removed)."
    )

    feature_df = extract_traffic_features(
        cleaned_df,
        valid_lanes=VALID_US101_LANES,
        max_sensor_dist_m=MAX_SENSOR_DIST_M,
    )
    print(f"Extracted {len(FEATURE_COLUMNS)} prediction-time features for {len(feature_df):,} rows.")

    labelled_df, label_stats = generate_manoeuvre_labels(
        feature_df,
        horizon_frames=horizon_frames,
        confirm_frames=confirm_frames,
    )
    print(
        f"Labelled: {label_stats['valid_labelled_rows']:,} valid rows | "
        f"KEEP_LANE={label_stats['keep_lane_count']:,}, "
        f"LEFT={label_stats['change_lane_left_count']:,}, "
        f"RIGHT={label_stats['change_lane_right_count']:,}"
    )

    train_df, val_df, test_df = split_by_vehicle(
        labelled_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    # Fit scaler strictly on training features.
    x_train_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    x_val_raw = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    x_test_raw = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    scaler_mean, scaler_std = fit_standard_scaler(x_train_raw)

    y_train = train_df["label"].to_numpy(dtype=np.int64)
    y_val = val_df["label"].to_numpy(dtype=np.int64)
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save unscaled CSV splits (human-inspectable) and numpy bundle (fast CPU training).
    keep_cols = ["vehicle_id", "frame_id", "global_time"] + FEATURE_COLUMNS + ["label"]
    train_df[keep_cols].to_csv(output_dir / "train.csv", index=False)
    val_df[keep_cols].to_csv(output_dir / "val.csv", index=False)
    test_df[keep_cols].to_csv(output_dir / "test.csv", index=False)

    np.savez_compressed(
        output_dir / "dataset_arrays.npz",
        X_train=apply_standard_scaler(x_train_raw, scaler_mean, scaler_std),
        y_train=y_train,
        X_val=apply_standard_scaler(x_val_raw, scaler_mean, scaler_std),
        y_val=y_val,
        X_test=apply_standard_scaler(x_test_raw, scaler_mean, scaler_std),
        y_test=y_test,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
    )

    # Feature ranges (unscaled metric units) for Phase 4 domain-shift comparison against MetaDrive.
    feature_ranges: Dict[str, Dict[str, float]] = {}
    for i, col in enumerate(FEATURE_COLUMNS):
        vals = x_train_raw[:, i]
        feature_ranges[col] = {
            "min": round(float(vals.min()), 4),
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std()), 4),
            "p05": round(float(np.percentile(vals, 5)), 4),
            "p95": round(float(np.percentile(vals, 95)), 4),
            "max": round(float(vals.max()), 4),
        }

    metadata: Dict[str, Any] = {
        "source_file": str(csv_path),
        "valid_lanes": list(VALID_US101_LANES),
        "max_sensor_dist_m": MAX_SENSOR_DIST_M,
        "horizon_frames": horizon_frames,
        "horizon_seconds": round(horizon_frames * 0.1, 2),
        "confirm_frames": confirm_frames,
        "split_method": "vehicle_id_grouped_random_split",
        "split_ratios": {"train": train_ratio, "val": val_ratio, "test": round(1.0 - train_ratio - val_ratio, 4)},
        "random_seed": seed,
        "feature_columns": FEATURE_COLUMNS,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "scaler": {
            "type": "standard_zscore",
            "fit_on": "train_split_only",
            "mean": [round(float(v), 6) for v in scaler_mean],
            "std": [round(float(v), 6) for v in scaler_std],
        },
        "cleaning_stats": clean_stats,
        "label_stats": label_stats,
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "vehicles": int(train_df["vehicle_id"].nunique()),
                "class_distribution": class_distribution(train_df),
            },
            "val": {
                "rows": int(len(val_df)),
                "vehicles": int(val_df["vehicle_id"].nunique()),
                "class_distribution": class_distribution(val_df),
            },
            "test": {
                "rows": int(len(test_df)),
                "vehicles": int(test_df["vehicle_id"].nunique()),
                "class_distribution": class_distribution(test_df),
            },
        },
        "overall_class_distribution": class_distribution(labelled_df),
        "train_feature_ranges": feature_ranges,
        "leakage_verified_zero_vehicle_overlap": True,
    }

    with (output_dir / "preprocessing_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved processed data and metadata to {output_dir}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare NGSIM dataset for DriveMind ANN training.")
    parser.add_argument("--input", default=None, help="Path to raw NGSIM CSV in data/raw/.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="Output directory.")
    parser.add_argument("--horizon-frames", type=int, default=20, help="Lookahead frames for labels (10 Hz).")
    parser.add_argument("--confirm-frames", type=int, default=5, help="Consecutive stable frames required.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for vehicle-level split.")
    args = parser.parse_args()

    run_prepare_pipeline(
        input_path=args.input,
        output_dir=args.output_dir,
        horizon_frames=args.horizon_frames,
        confirm_frames=args.confirm_frames,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
