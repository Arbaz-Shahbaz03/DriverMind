"""Post-run telemetry visualization for DriveMind demonstration recordings."""

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_episode_telemetry(
    records: List[Dict[str, Any]],
    output_path: Path | str,
    title: str = "DriveMind Episode Telemetry",
) -> Path:
    """Save a 3-panel engineering telemetry plot from actual recorded steps."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("Cannot plot telemetry from empty records list.")

    steps = [r["step"] for r in records]
    speeds = [r["speed_kmh"] for r in records]
    lead_dists = [r["lead_dist_m"] for r in records]
    lanes = [r["lane_id"] for r in records]
    overrides = [r["step"] for r in records if r.get("override")]

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 6.8), sharex=True)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, alpha=0.2, color="#94a3b8")

    axes[0].plot(steps, speeds, color="#38bdf8", linewidth=2, label="Ego Speed (km/h)")
    axes[0].set_ylabel("Speed (km/h)", color="#e2e8f0")
    axes[0].set_title(title, color="#f8fafc", fontsize=12, fontweight="bold")
    axes[0].legend(loc="upper right")

    axes[1].plot(steps, lead_dists, color="#22c55e", linewidth=2, label="Lead Gap (m)")
    for ov in overrides:
        axes[1].axvline(ov, color="#ef4444", alpha=0.35, linewidth=1)
    axes[1].set_ylabel("Lead Dist (m)", color="#e2e8f0")
    axes[1].legend(loc="upper right")

    axes[2].step(steps, lanes, where="post", color="#facc15", linewidth=2, label="Lane ID (1=Left)")
    axes[2].set_ylabel("Lane ID", color="#e2e8f0")
    axes[2].set_xlabel("Simulation Step", color="#e2e8f0")
    axes[2].set_yticks([1, 2, 3])
    axes[2].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
