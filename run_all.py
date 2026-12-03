"""Run the whole project from raw data to figures: python run_all.py"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["01_prepare_data.py", "02_risk_correlation.py", "03_efficient_frontier.py", "04_backtest.py"]

for step in STEPS:
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, str(SRC / step)], check=True)
print("\nAll steps finished. Figures are in figures/, tables in results/.")
