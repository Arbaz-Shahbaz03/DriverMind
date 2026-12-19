"""Lightweight dark-navy Tkinter engineering dashboard for DriveMind."""

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Dict, List, Optional


BG_DARK = "#0f172a"
BG_CARD = "#1e293b"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"
SAFE_GREEN = "#22c55e"
WARN_RED = "#ef4444"
ACCENT_BLUE = "#38bdf8"


class DriveMindDashboard:
    """Live telemetry & model-switching dashboard complementing the 3D MetaDrive window."""

    def __init__(
        self,
        available_models: List[str],
        active_model: str,
        on_model_select: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.on_model_select = on_model_select
        self.root = tk.Tk()
        self.root.title("DriveMind — Live Telemetry & Safety Monitor")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("460x640")
        self.root.resizable(False, False)

        self._vars: Dict[str, tk.StringVar] = {}
        self._status_labels: Dict[str, tk.Label] = {}
        self._build_ui(available_models, active_model)

    def _make_card(self, parent: tk.Frame, title: str) -> tk.Frame:
        card = tk.Frame(parent, bg=BG_CARD, padx=12, pady=8, highlightbackground="#334155", highlightthickness=1)
        card.pack(fill="x", padx=12, pady=6)
        tk.Label(
            card, text=title, bg=BG_CARD, fg=ACCENT_BLUE,
            font=("Segoe UI", 10, "bold"), anchor="w"
        ).pack(fill="x", pady=(0, 4))
        return card

    def _add_row(self, card: tk.Frame, key: str, label_text: str, default: str = "-") -> tk.Label:
        row = tk.Frame(card, bg=BG_CARD)
        row.pack(fill="x", pady=1)
        tk.Label(
            row, text=label_text, bg=BG_CARD, fg=TEXT_MUTED,
            font=("Segoe UI", 9), width=20, anchor="w"
        ).pack(side="left")
        var = tk.StringVar(value=default)
        self._vars[key] = var
        val_lbl = tk.Label(
            row, textvariable=var, bg=BG_CARD, fg=TEXT_PRIMARY,
            font=("Consolas", 9, "bold"), anchor="e"
        )
        val_lbl.pack(side="right", fill="x", expand=True)
        self._status_labels[key] = val_lbl
        return val_lbl

    def _build_ui(self, available_models: List[str], active_model: str) -> None:
        header = tk.Frame(self.root, bg=BG_DARK, padx=12, pady=8)
        header.pack(fill="x")
        tk.Label(
            header, text="DRIVEMIND TELEMETRY", bg=BG_DARK, fg=TEXT_PRIMARY,
            font=("Segoe UI", 13, "bold"), anchor="w"
        ).pack(side="left")
        self._vars["step"] = tk.StringVar(value="Step 0")
        tk.Label(
            header, textvariable=self._vars["step"], bg=BG_DARK, fg=TEXT_MUTED,
            font=("Consolas", 10), anchor="e"
        ).pack(side="right")

        # Model switcher bar
        model_bar = tk.Frame(self.root, bg=BG_CARD, padx=12, pady=8, highlightbackground="#334155", highlightthickness=1)
        model_bar.pack(fill="x", padx=12, pady=(0, 6))
        tk.Label(
            model_bar, text="Active ANN Checkpoint:", bg=BG_CARD, fg=TEXT_MUTED,
            font=("Segoe UI", 9), anchor="w"
        ).pack(side="left")
        self.model_var = tk.StringVar(value=active_model)
        combo = ttk.Combobox(
            model_bar, textvariable=self.model_var,
            values=available_models, state="readonly", width=26
        )
        combo.pack(side="right")
        combo.bind("<<ComboboxSelected>>", self._handle_model_change)

        # Card 1: Vehicle Information
        c1 = self._make_card(self.root, "VEHICLE INFORMATION")
        self._add_row(c1, "speed", "Speed:")
        self._add_row(c1, "lane", "Current Lane:")
        self._add_row(c1, "position", "Position (m):")
        self._add_row(c1, "progress", "Route Progress:")

        # Card 2: ANN Information
        c2 = self._make_card(self.root, "ANN PREDICTION")
        self._add_row(c2, "model_name", "Model Version:")
        self._add_row(c2, "ann_pred", "Predicted Manoeuvre:")
        self._add_row(c2, "ann_conf", "Confidence:")
        self._add_row(c2, "ann_probs", "Probabilities:")
        self._add_row(c2, "input_status", "Input Status:")

        # Card 3: Traffic Information
        c3 = self._make_card(self.root, "TRAFFIC INFORMATION")
        self._add_row(c3, "lead_dist", "Lead Distance:")
        self._add_row(c3, "lead_rel", "Lead Rel Speed:")
        self._add_row(c3, "left_avail", "Left Lane:")
        self._add_row(c3, "right_avail", "Right Lane:")
        self._add_row(c3, "nearby", "Nearby Objects:")

        # Card 4: Safety & Control
        c4 = self._make_card(self.root, "SAFETY & EXECUTION")
        self._add_row(c4, "obstacle", "Obstacle Detected:")
        self._add_row(c4, "brake", "Emergency Braking:")
        self._add_row(c4, "override", "Safety Override:")
        self._add_row(c4, "override_reason", "Override Reason:")
        self._add_row(c4, "final_act", "Final Manoeuvre:")
        self._add_row(c4, "collision", "Collision Status:")

    def _handle_model_change(self, _event: Any = None) -> None:
        if self.on_model_select is not None:
            self.on_model_select(self.model_var.get())

    def update(self, rec: Dict[str, Any]) -> None:
        """Refresh dashboard widgets with live telemetry values."""
        self._vars["step"].set(f"Step {rec['step']}")
        self._vars["speed"].set(f"{rec['speed_kmh']:.1f} km/h ({rec['speed_mps']:.1f} m/s)")
        self._vars["lane"].set(f"Lane {rec['lane_id']}")
        self._vars["position"].set(f"({rec['position_x']:.1f}, {rec['position_y']:.1f})")
        self._vars["progress"].set(f"{rec['route_progress']:.1f}%")

        self._vars["model_name"].set(rec["model_name"])
        self._vars["ann_pred"].set(rec["ann_prediction"])
        self._vars["ann_conf"].set(f"{rec['ann_confidence']:.1f}%")
        probs = rec["ann_probabilities"]
        self._vars["ann_probs"].set(
            f"K:{probs.get('KEEP_LANE', 0):.2f} L:{probs.get('CHANGE_LANE_LEFT', 0):.2f} R:{probs.get('CHANGE_LANE_RIGHT', 0):.2f}"
        )
        self._vars["input_status"].set(rec["input_status"])

        self._vars["lead_dist"].set(f"{rec['lead_dist_m']:.1f} m")
        self._vars["lead_rel"].set(f"{rec['lead_rel_speed_mps']:+.2f} m/s")
        self._vars["left_avail"].set("Available" if rec["left_lane_available"] else "Unavailable")
        self._vars["right_avail"].set("Available" if rec["right_lane_available"] else "Unavailable")
        self._vars["nearby"].set(str(rec["nearby_count"]))

        self._vars["obstacle"].set("YES" if rec["obstacle_detected"] else "No")
        self._vars["brake"].set("ACTIVE" if rec["emergency_brake"] else "Off")
        self._vars["override"].set("ACTIVE" if rec["override"] else "None")
        self._vars["override_reason"].set(rec["override_reason"] or "—")
        self._vars["final_act"].set(rec["final_manoeuvre"])
        self._vars["collision"].set("COLLISION" if rec["collision"] else "Clear")

        self._status_labels["brake"].config(fg=WARN_RED if rec["emergency_brake"] else SAFE_GREEN)
        self._status_labels["override"].config(fg=WARN_RED if rec["override"] else SAFE_GREEN)
        self._status_labels["collision"].config(fg=WARN_RED if rec["collision"] else SAFE_GREEN)

        self.root.update_idletasks()
        self.root.update()

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass
