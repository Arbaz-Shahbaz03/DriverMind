"""Phase 4 integration probe: live ANN inference + NGSIM vs MetaDrive domain-shift analysis.

Usage:
    python -m simulator.domain_shift_check
    python -m simulator.domain_shift_check --checkpoint models/checkpoints/ann_v3_strong_weights.pt --steps 120
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from models.model_loader import load_checkpoint
from preprocessing.feature_engineering import FEATURE_COLUMNS
from simulator.environment import create_environment, reset_environment
from simulator.observation_extractor import (
    extract_live_feature_dict,
    feature_dict_to_vector,
    predict_manoeuvre,
)
from utils.config_loader import PROJECT_ROOT


DEFAULT_CKPT = PROJECT_ROOT / "models" / "checkpoints" / "ann_v3_strong_weights.pt"
DEFAULT_PREP_META = PROJECT_ROOT / "data" / "processed" / "preprocessing_metadata.json"
DEFAULT_LOGS_DIR = PROJECT_ROOT / "outputs" / "logs"


def run_domain_shift_check(
    checkpoint_path: Path | str = DEFAULT_CKPT,
    num_steps: int = 120,
    traffic_density: float = 0.2,
    logs_dir: Path = DEFAULT_LOGS_DIR,
) -> Dict[str, Any]:
    """Run live MetaDrive rollout, collect ANN predictions, and compare feature ranges."""
    model, ckpt = load_checkpoint(checkpoint_path, expected_features=FEATURE_COLUMNS, device="cpu")
    with DEFAULT_PREP_META.open("r", encoding="utf-8") as f:
        prep_meta = json.load(f)
    ngsim_ranges = prep_meta["train_feature_ranges"]

    env, raw_cfg = create_environment(config_path="config/simulation.yaml", use_render=False)
    # Increase density slightly for this probe so adjacent lanes contain traffic.
    env.config["traffic_density"] = traffic_density
    dt = float(raw_cfg.get("simulation", {}).get("physics_world_step_size", 0.02)) * float(
        raw_cfg.get("simulation", {}).get("decision_repeat", 5)
    )

    vectors: List[np.ndarray] = []
    predictions_log: List[Dict[str, Any]] = []
    pred_counts: Dict[str, int] = {}

    try:
        reset_environment(env)
        prev_speed = None
        for step in range(1, num_steps + 1):
            # Gentle forward throttle for observation collection (full controller comes in Phase 5).
            _, _, terminated, truncated, _ = env.step([0.0, 0.35])
            feat_dict, ego_state, _ = extract_live_feature_dict(env, prev_speed_mps=prev_speed, dt_seconds=dt)
            prev_speed = ego_state["speed_mps"]
            vec = feature_dict_to_vector(feat_dict, FEATURE_COLUMNS)
            pred = predict_manoeuvre(model, ckpt, vec)

            vectors.append(vec)
            pred_counts[pred["label"]] = pred_counts.get(pred["label"], 0) + 1
            predictions_log.append({
                "step": step,
                "speed_mps": round(ego_state["speed_mps"], 3),
                "lane_id": ego_state["ngsim_lane_id"],
                "lead_dist_m": round(feat_dict["lead_dist_m"], 2),
                "prediction": pred["label"],
                "confidence": pred["confidence"],
                "probabilities": pred["probabilities"],
            })

            if terminated or truncated:
                break
    finally:
        env.close()

    mat = np.vstack(vectors)
    comparison: Dict[str, Dict[str, Any]] = {}
    shifted_features: List[str] = []

    print(f"\n=== Domain Shift Report (MetaDrive {len(vectors)} steps vs NGSIM train) ===")
    print(f"{'Feature':<26} {'NGSIM Mean':>10} {'MD Mean':>10} {'NGSIM Range':>18} {'MD Range':>18} {'Shift?'}")
    print("-" * 96)

    for i, col in enumerate(FEATURE_COLUMNS):
        ng = ngsim_ranges[col]
        vals = mat[:, i]
        md_min, md_mean, md_std, md_max = float(vals.min()), float(vals.mean()), float(vals.std()), float(vals.max())

        # Flag shift if MetaDrive mean is > 1.0 NGSIM std away or falls outside NGSIM [min, max].
        ng_std = max(float(ng["std"]), 1e-6)
        z_shift = abs(md_mean - float(ng["mean"])) / ng_std
        out_of_range = (md_min < float(ng["min"])) or (md_max > float(ng["max"]))
        is_shifted = bool(z_shift > 1.0 or out_of_range)
        if is_shifted:
            shifted_features.append(col)

        comparison[col] = {
            "ngsim": {"min": ng["min"], "mean": ng["mean"], "std": ng["std"], "max": ng["max"]},
            "metadrive": {
                "min": round(md_min, 4),
                "mean": round(md_mean, 4),
                "std": round(md_std, 4),
                "max": round(md_max, 4),
            },
            "mean_z_shift": round(z_shift, 3),
            "out_of_ngsim_range": out_of_range,
            "flagged_shift": is_shifted,
        }

        print(
            f"{col:<26} {ng['mean']:>10.2f} {md_mean:>10.2f} "
            f"[{ng['min']:>6.1f}, {ng['max']:>6.1f}] [{md_min:>6.1f}, {md_max:>6.1f}] "
            f"{'YES' if is_shifted else 'no'}"
        )

    print(f"\nLive ANN prediction distribution ({ckpt.get('model_name')}): {pred_counts}")
    print(f"Features flagged for domain shift ({len(shifted_features)}/{len(FEATURE_COLUMNS)}): {shifted_features}")

    logs_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model_name": ckpt.get("model_name"),
        "checkpoint_path": str(checkpoint_path),
        "steps_collected": len(vectors),
        "traffic_density": traffic_density,
        "prediction_counts": pred_counts,
        "shifted_features_count": len(shifted_features),
        "shifted_features": shifted_features,
        "feature_comparison": comparison,
    }
    report_path = logs_dir / "domain_shift_report.json"
    pred_path = logs_dir / "phase4_live_predictions.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with pred_path.open("w", encoding="utf-8") as f:
        json.dump(predictions_log, f, indent=2)

    print(f"Saved domain-shift report: {report_path}")
    print(f"Saved live predictions log: {pred_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 MetaDrive-to-NGSIM domain-shift probe.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--traffic-density", type=float, default=0.2)
    args = parser.parse_args()

    run_domain_shift_check(
        checkpoint_path=args.checkpoint,
        num_steps=args.steps,
        traffic_density=args.traffic_density,
    )


if __name__ == "__main__":
    main()
