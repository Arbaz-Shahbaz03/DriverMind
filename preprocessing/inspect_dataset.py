"""Inspect raw NGSIM dataset files in data/raw/ and report schema & quality metrics.

Usage:
    python -m preprocessing.inspect_dataset
    python -m preprocessing.inspect_dataset --input data/raw/ngsim_us101_raw.csv
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from utils.config_loader import PROJECT_ROOT


DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "logs" / "dataset_inspection.json"


def find_raw_csv(input_path: str | Path | None = None) -> Path:
    """Locate the raw NGSIM CSV file in data/raw/."""
    if input_path is not None:
        path = Path(input_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Raw dataset file not found: {path}")
        return path

    csv_files = sorted(DEFAULT_RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {DEFAULT_RAW_DIR}. "
            "Run `python -m preprocessing.download_ngsim` or manually place the official NGSIM CSV in data/raw/."
        )
    return csv_files[0]


def inspect_ngsim_file(csv_path: Path) -> Dict[str, Any]:
    """Read and inspect a raw NGSIM CSV file without modifying it."""
    df = pd.read_csv(csv_path, na_values=["NA", "na", "N/A", ""])
    cols_lower = {c: c.strip().lower() for c in df.columns}
    df_norm = df.rename(columns=cols_lower)

    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    dtypes = {col: str(df[col].dtype) for col in df.columns}

    dedup_subset = [c for c in ["location", "vehicle_id", "global_time"] if c in df_norm.columns]
    dup_count = int(df_norm.duplicated(subset=dedup_subset).sum()) if dedup_subset else int(df_norm.duplicated().sum())

    lane_convention: Dict[str, Any] = {}
    if {"lane_id", "local_x"}.issubset(df_norm.columns):
        lane_stats = (
            df_norm.groupby("lane_id")["local_x"]
            .agg(["count", "mean", "min", "max"])
            .sort_index()
        )
        lane_convention = {
            str(int(lane)): {
                "count": int(row["count"]),
                "local_x_mean_ft": round(float(row["mean"]), 3),
                "local_x_min_ft": round(float(row["min"]), 3),
                "local_x_max_ft": round(float(row["max"]), 3),
            }
            for lane, row in lane_stats.iterrows()
        }

    numeric_ranges: Dict[str, Dict[str, float]] = {}
    for col in ["local_x", "local_y", "v_vel", "v_acc", "v_length", "v_width", "space_headway", "time_headway"]:
        if col in df_norm.columns:
            series = pd.to_numeric(df_norm[col], errors="coerce").dropna()
            if not series.empty:
                numeric_ranges[col] = {
                    "min": round(float(series.min()), 3),
                    "mean": round(float(series.mean()), 3),
                    "max": round(float(series.max()), 3),
                }

    report: Dict[str, Any] = {
        "file": str(csv_path),
        "file_size_mb": round(csv_path.stat().st_size / (1024 * 1024), 3),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "dtypes": dtypes,
        "missing_counts": missing_counts,
        "duplicate_rows_on_key": dup_count,
        "duplicate_key_columns": dedup_subset,
        "unique_vehicles": int(df_norm["vehicle_id"].nunique()) if "vehicle_id" in df_norm.columns else None,
        "unique_frames": int(df_norm["frame_id"].nunique()) if "frame_id" in df_norm.columns else None,
        "locations": df_norm["location"].dropna().unique().tolist() if "location" in df_norm.columns else [],
        "global_time_min_ms": int(df_norm["global_time"].min()) if "global_time" in df_norm.columns else None,
        "global_time_max_ms": int(df_norm["global_time"].max()) if "global_time" in df_norm.columns else None,
        "lane_convention_by_local_x_ft": lane_convention,
        "numeric_ranges": numeric_ranges,
    }
    return report


def print_report(report: Dict[str, Any]) -> None:
    """Print a concise human-readable inspection summary."""
    print(f"File: {report['file']} ({report['file_size_mb']} MB)")
    print(f"Rows: {report['row_count']:,} | Columns: {report['column_count']}")
    print(f"Unique vehicles: {report['unique_vehicles']} | Unique frames: {report['unique_frames']}")
    print(f"Locations: {report['locations']}")
    print(f"Duplicate rows on {report['duplicate_key_columns']}: {report['duplicate_rows_on_key']:,}")
    if report["global_time_min_ms"] is not None and report["global_time_max_ms"] is not None:
        dur_s = (report["global_time_max_ms"] - report["global_time_min_ms"]) / 1000.0
        print(f"Time span: {dur_s:.1f} s ({report['global_time_min_ms']} .. {report['global_time_max_ms']} ms)")
    print("\nColumns & Missing Counts:")
    for col in report["columns"]:
        print(f"  - {col:<16} dtype={report['dtypes'][col]:<10} missing={report['missing_counts'][col]:,}")
    print("\nLane Convention (lane_id -> local_x in ft):")
    for lane, stats in report["lane_convention_by_local_x_ft"].items():
        print(
            f"  Lane {lane}: count={stats['count']:>7,} | "
            f"mean={stats['local_x_mean_ft']:>6.2f} ft [{stats['local_x_min_ft']:.2f}, {stats['local_x_max_ft']:.2f}]"
        )
    print("\nNumeric Ranges (raw NGSIM units):")
    for col, stats in report["numeric_ranges"].items():
        print(f"  {col:<16} min={stats['min']:>9.2f}  mean={stats['mean']:>9.2f}  max={stats['max']:>9.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a raw NGSIM CSV file.")
    parser.add_argument("--input", default=None, help="Path to raw NGSIM CSV (defaults to first CSV in data/raw/).")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH, help="Where to save JSON report.")
    args = parser.parse_args()

    csv_path = find_raw_csv(args.input)
    report = inspect_ngsim_file(csv_path)
    print_report(report)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved inspection report to {args.report}")


if __name__ == "__main__":
    main()
