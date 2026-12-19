"""Structured logging utilities for DriveMind simulation runs."""

import json
from pathlib import Path
from typing import Any, Dict, List


class EpisodeLogger:
    """Records per-step ANN predictions, safety overrides, and telemetry to disk."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []

    def log_step(self, record: Dict[str, Any]) -> None:
        self.records.append(record)

    def save_json(self, output_path: Path | str) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=2)
        return path

    def summarize(self) -> Dict[str, Any]:
        if not self.records:
            return {"steps": 0, "overrides": 0, "emergency_brakes": 0, "collisions": 0}
        return {
            "steps": len(self.records),
            "overrides": sum(1 for r in self.records if r.get("override")),
            "emergency_brakes": sum(1 for r in self.records if r.get("emergency_brake")),
            "collisions": sum(1 for r in self.records if r.get("collision")),
            "final_speed_kmh": self.records[-1].get("speed_kmh", 0.0),
            "final_route_progress": self.records[-1].get("route_progress", 0.0),
        }
