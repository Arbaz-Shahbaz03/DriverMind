"""One-click GUI launcher for DriveMind (Tkinter)."""

import argparse
import subprocess
import sys
import tkinter as tk
from tkinter import ttk
from pathlib import Path

from models.model_loader import list_available_checkpoints
from simulator.traffic_manager import SUPPORTED_SCENARIOS
from utils.config_loader import PROJECT_ROOT


BG_DARK = "#0f172a"
BG_CARD = "#1e293b"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"
ACCENT_BLUE = "#38bdf8"
BTN_GREEN = "#16a34a"


def get_python_exe() -> str:
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    return str(venv_py) if venv_py.exists() else sys.executable


class DriveMindLauncher:
    """Simple desktop launcher for running DriveMind simulations and tools."""

    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("DriveMind Launcher")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("440x430")
        self.root.resizable(False, False)

        ckpts = [p.stem for p in list_available_checkpoints()]
        default_ckpt = "ann_v3_strong_weights" if "ann_v3_strong_weights" in ckpts else (ckpts[0] if ckpts else "")

        tk.Label(
            self.root, text="DRIVEMIND LAUNCHER", bg=BG_DARK, fg=TEXT_PRIMARY,
            font=("Segoe UI", 14, "bold")
        ).pack(pady=(14, 2))
        tk.Label(
            self.root, text="Traffic-Aware 3D Autonomous Driving Simulation",
            bg=BG_DARK, fg=TEXT_MUTED, font=("Segoe UI", 9)
        ).pack(pady=(0, 10))

        card = tk.Frame(self.root, bg=BG_CARD, padx=16, pady=14, highlightbackground="#334155", highlightthickness=1)
        card.pack(fill="x", padx=18, pady=4)

        # Scenario
        tk.Label(card, text="Scenario:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w", pady=5)
        self.scenario_var = tk.StringVar(value="slow_leader")
        ttk.Combobox(card, textvariable=self.scenario_var, values=list(SUPPORTED_SCENARIOS), state="readonly", width=26).grid(row=0, column=1, sticky="e", pady=5)

        # Checkpoint
        tk.Label(card, text="ANN Checkpoint:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).grid(row=1, column=0, sticky="w", pady=5)
        self.ckpt_var = tk.StringVar(value=default_ckpt)
        ttk.Combobox(card, textvariable=self.ckpt_var, values=ckpts, state="readonly", width=26).grid(row=1, column=1, sticky="e", pady=5)

        # Steps
        tk.Label(card, text="Simulation Steps:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).grid(row=2, column=0, sticky="w", pady=5)
        self.steps_var = tk.StringVar(value="150")
        tk.Entry(card, textvariable=self.steps_var, width=29, bg="#0f172a", fg=TEXT_PRIMARY, insertbackground=TEXT_PRIMARY, relief="flat").grid(row=2, column=1, sticky="e", pady=5)

        card.grid_columnconfigure(0, weight=1)
        card.grid_columnconfigure(1, weight=1)

        # Options
        opts = tk.Frame(self.root, bg=BG_DARK)
        opts.pack(fill="x", padx=20, pady=8)
        self.render_var = tk.BooleanVar(value=True)
        self.dash_var = tk.BooleanVar(value=True)
        self.save_var = tk.BooleanVar(value=True)
        for text, var in (
            ("3D Render", self.render_var),
            ("Live Dashboard", self.dash_var),
            ("Save Log & Plot", self.save_var),
        ):
            tk.Checkbutton(
                opts, text=text, variable=var, bg=BG_DARK, fg=TEXT_PRIMARY,
                selectcolor=BG_CARD, activebackground=BG_DARK, activeforeground=TEXT_PRIMARY,
                font=("Segoe UI", 9)
            ).pack(side="left", padx=6)

        # Launch button
        tk.Button(
            self.root, text="Start DriveMind Simulation", command=self.launch_sim,
            bg=BTN_GREEN, fg="white", font=("Segoe UI", 11, "bold"),
            relief="flat", padx=16, pady=8, cursor="hand2"
        ).pack(fill="x", padx=22, pady=(8, 6))

        # Utility buttons
        util_row = tk.Frame(self.root, bg=BG_DARK)
        util_row.pack(fill="x", padx=22, pady=4)
        tk.Button(
            util_row, text="Compare ANN Models", command=self.compare_models,
            bg=BG_CARD, fg=ACCENT_BLUE, font=("Segoe UI", 9, "bold"),
            relief="flat", pady=6, cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        tk.Button(
            util_row, text="Run Automated Tests", command=self.run_tests,
            bg=BG_CARD, fg=ACCENT_BLUE, font=("Segoe UI", 9, "bold"),
            relief="flat", pady=6, cursor="hand2"
        ).pack(side="right", fill="x", expand=True, padx=(4, 0))

        self.status_var = tk.StringVar(value="Ready.")
        tk.Label(self.root, textvariable=self.status_var, bg=BG_DARK, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(pady=(10, 4))

    def _spawn_terminal(self, cmd_args: list[str], title: str) -> None:
        py = get_python_exe()
        full_cmd = [py] + cmd_args
        subprocess.Popen(full_cmd, cwd=str(PROJECT_ROOT), creationflags=subprocess.CREATE_NEW_CONSOLE)
        self.status_var.set(f"Launched: {title}")

    def launch_sim(self) -> None:
        steps = self.steps_var.get().strip() or "150"
        args = ["-m", "simulator.main", "--scenario", self.scenario_var.get(), "--steps", steps]
        if self.ckpt_var.get():
            ckpt_path = str(Path("models") / "checkpoints" / f"{self.ckpt_var.get()}.pt")
            args.extend(["--checkpoint", ckpt_path])
        if self.render_var.get():
            args.append("--render")
        if self.dash_var.get():
            args.append("--dashboard")
        if self.save_var.get():
            args.append("--save-log")
        self._spawn_terminal(args, f"Simulation ({self.scenario_var.get()})")

    def compare_models(self) -> None:
        ps_cmd = f"& '{get_python_exe()}' -m training.compare_models; Read-Host 'Press Enter to close'"
        subprocess.Popen(["powershell", "-NoExit", "-Command", ps_cmd], cwd=str(PROJECT_ROOT), creationflags=subprocess.CREATE_NEW_CONSOLE)
        self.status_var.set("Launched: Model Comparison")

    def run_tests(self) -> None:
        ps_cmd = f"& '{get_python_exe()}' -m pytest -v; Read-Host 'Press Enter to close'"
        subprocess.Popen(["powershell", "-NoExit", "-Command", ps_cmd], cwd=str(PROJECT_ROOT), creationflags=subprocess.CREATE_NEW_CONSOLE)
        self.status_var.set("Launched: Automated Test Suite")

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="DriveMind Desktop Launcher")
    parser.add_argument("--check", action="store_true", help="Verify launcher config without opening GUI.")
    args = parser.parse_args()

    if args.check:
        ckpts = [p.stem for p in list_available_checkpoints()]
        print(f"Python: {get_python_exe()}")
        print(f"Checkpoints: {ckpts}")
        print(f"Scenarios: {SUPPORTED_SCENARIOS}")
        return

    DriveMindLauncher().run()


if __name__ == "__main__":
    main()
