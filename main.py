"""
main.py  —  One-click project runner
-------------------------------------
Runs all pipeline steps in order:
  1. Generate dataset
  2. Train model
  3. Launch Streamlit dashboard

Usage:  python main.py
"""

import subprocess
import sys
import os

def run(cmd, cwd=None):
    print(f"\n{'='*55}")
    print(f"  ▶  {cmd}")
    print(f"{'='*55}")
    result = subprocess.run(cmd, shell=True, cwd=cwd)
    if result.returncode != 0:
        print(f"❌  Command failed: {cmd}")
        sys.exit(1)

if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))

    print("\n🚀  AI Predictive Maintenance — Full Pipeline")
    print("=" * 55)

    # Step 1: Generate dataset
    if not os.path.exists(os.path.join(base, "data", "iot_sensor_data.csv")):
        run(f"{sys.executable} generate_dataset.py", cwd=base)
    else:
        print("✅  Dataset already exists — skipping generation.")

    # Step 2: Train model
    if not os.path.exists(os.path.join(base, "models", "predictive_maintenance_model.pkl")):
        run(f"{sys.executable} train_model.py", cwd=base)
    else:
        print("✅  Model already trained — skipping training.")

    # Step 3: Launch dashboard
    print("\n🌐  Starting Streamlit dashboard …")
    print("    Open: http://localhost:8501\n")
    run("streamlit run dashboard.py", cwd=base)
