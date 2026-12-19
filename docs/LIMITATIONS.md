# DriveMind — Known Limitations

1. **Educational Prototype Only:** DriveMind is a university simulation project for demonstrating supervised learning + rule-based safety. It is not certified or suitable for real-world autonomous driving.
2. **Dataset Size & Class Imbalance:** The processed US-101 extract (`80,382` raw rows → `72,119` valid labelled rows) is heavily imbalanced (`98.67%` `KEEP_LANE`, `0.91%` left, `0.42%` right). In the held-out test split (`47` right-lane-change samples), `CHANGE_LANE_RIGHT` test recall is `0.00%` across all three trained checkpoints.
3. **NGSIM-to-MetaDrive Domain Shift:** Live MetaDrive rollouts differ significantly from NGSIM US-101 on `7 / 15` features (e.g., sparser traffic gaps, lower initial speeds from standing start, absent rear vehicles). Because of this domain shift, ANN predictions are always supervised by the rule-based `SafetyController`.
4. **No Temporal Sequence Memory:** The MLP takes a single-step (`t`) 15-feature vector rather than a temporal history window, which limits its ability to infer multi-second intent without future-horizon smoothing.
5. **Simplified Safety & Physics Model:** `SafetyController` uses longitudinal gap, TTC, and bounding-box lane offsets on standard MetaDrive roads; it does not model occluded sensors, wet-road friction, or complex multi-agent negotiation.
6. **Hardware Constraints:** Tuned for CPU-only execution (`7.53 GB` RAM, integrated graphics) with low traffic density and compact `960x540` rendering.
