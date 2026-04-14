"""
generate_dataset.py
-------------------
Generates a synthetic IoT sensor dataset that simulates real industrial
machine data (temperature, vibration, pressure, current, RPM).

Run this FIRST before any other script.
"""

import numpy as np
import pandas as pd
import os

# Reproducibility
np.random.seed(42)

N_NORMAL  = 4000   # healthy machine readings
N_FAILURE = 1000   # pre-failure / failure readings

def generate_normal():
    return pd.DataFrame({
        "temperature":  np.random.normal(65,  8,  N_NORMAL),   # °C
        "vibration":    np.random.normal(0.3, 0.05, N_NORMAL), # g
        "pressure":     np.random.normal(30,  3,  N_NORMAL),   # PSI
        "current":      np.random.normal(5.0, 0.5, N_NORMAL),  # Amps
        "rpm":          np.random.normal(1500, 50, N_NORMAL),  # RPM
        "failure":      0
    })

def generate_failure():
    return pd.DataFrame({
        "temperature":  np.random.normal(95,  12, N_FAILURE),  # overheating
        "vibration":    np.random.normal(1.2, 0.3, N_FAILURE), # high vibration
        "pressure":     np.random.normal(45,  6,  N_FAILURE),  # high pressure
        "current":      np.random.normal(9.5, 1.5, N_FAILURE), # current spike
        "rpm":          np.random.normal(1800, 120, N_FAILURE),# RPM spike
        "failure":      1
    })

def main():
    df = pd.concat([generate_normal(), generate_failure()], ignore_index=True)

    # Add timestamps (simulate 1 reading every 30 seconds)
    start = pd.Timestamp("2024-01-01 00:00:00")
    df.insert(0, "timestamp", pd.date_range(start, periods=len(df), freq="30s"))

    # Shuffle rows
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Clip physically impossible values
    df["temperature"] = df["temperature"].clip(20, 130)
    df["vibration"]   = df["vibration"].clip(0.0, 5.0)
    df["pressure"]    = df["pressure"].clip(0, 80)
    df["current"]     = df["current"].clip(0, 20)
    df["rpm"]         = df["rpm"].clip(500, 3000)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/iot_sensor_data.csv", index=False)
    print(f"✅  Dataset saved → data/iot_sensor_data.csv  ({len(df)} rows)")
    print(df.head())
    print(f"\nFailure rate: {df['failure'].mean()*100:.1f}%")

if __name__ == "__main__":
    main()
