# DriveMind — Project Overview

**Full Title:** Traffic-Aware 3D Autonomous Driving Simulation Using Supervised Learning  
**Category:** Artificial Intelligence / Machine Learning / Autonomous Driving Simulation  
**Type:** University AI Research Prototype (Three-Member Team)

> **Educational Simulation Notice:** DriveMind is an educational simulation prototype demonstrating supervised-learning decision-making paired with rule-based safety control. It is not a production-ready or real-world autonomous vehicle system.

## 1. Problem Statement

Autonomous vehicles must continuously observe surrounding traffic (leading vehicles, adjacent-lane gaps, relative speeds) and decide whether to stay in lane or change lanes safely. End-to-end black-box steering models are hard to inspect and unsafe without explicit constraints.

## 2. Objectives

1. Process real-world vehicle trajectory data (**NGSIM US-101**) without trajectory leakage.
2. Train a lightweight **PyTorch Multilayer Perceptron (MLP)** to predict three high-level manoeuvres (`KEEP_LANE`, `CHANGE_LANE_LEFT`, `CHANGE_LANE_RIGHT`) from 15 numerical traffic features.
3. Map live **MetaDrive 3D** simulator observations into the exact same 15-feature metric schema.
4. Separate ANN manoeuvre prediction from continuous vehicle control (`VehicleController`).
5. Enforce a rule-based **SafetyController** with strict priority over ANN decisions (emergency braking, obstacle response, unsafe lane-change rejection).
6. Provide a lightweight live engineering **Dashboard** displaying real telemetry, ANN probabilities, safety overrides, and real-time checkpoint switching.

## 3. Scope & Expected Outcomes

- Runs smoothly on a standard laptop CPU (`Intel Core i7-1355U`, `7.53 GB RAM`, integrated graphics, no CUDA GPU required).
- Demonstrates: normal lane following, traffic awareness, safe overtaking of slower vehicles, rejected unsafe lane changes, obstacle emergency braking, and model comparison/switching.
