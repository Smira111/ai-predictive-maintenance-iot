"""
preprocess.py
-------------
Loads raw sensor CSV, cleans it, engineers features, and returns
train/test splits ready for model training.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

FEATURE_COLS = ["temperature", "vibration", "pressure", "current", "rpm",
                "temp_rolling_mean", "vib_rolling_std", "temp_vib_ratio"]
TARGET_COL   = "failure"


def load_and_clean(path: str = "data/iot_sensor_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Drop duplicates
    df = df.drop_duplicates(subset="timestamp")

    # Fill missing with forward-fill then median
    num_cols = ["temperature", "vibration", "pressure", "current", "rpm"]
    df[num_cols] = df[num_cols].ffill().fillna(df[num_cols].median())

    print(f"✅  Loaded & cleaned: {len(df)} rows, {df['failure'].mean()*100:.1f}% failure rate")
    return df


def engineer_features(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Add rolling statistics that mimic real sensor feature engineering."""
    df = df.copy()
    df["temp_rolling_mean"] = df["temperature"].rolling(window, min_periods=1).mean()
    df["vib_rolling_std"]   = df["vibration"].rolling(window, min_periods=1).std().fillna(0)
    df["temp_vib_ratio"]    = df["temperature"] / (df["vibration"] + 1e-5)
    return df


def get_splits(df: pd.DataFrame, test_size: float = 0.2):
    df = engineer_features(df)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    print("✅  Scaler saved → models/scaler.pkl")

    return X_train_sc, X_test_sc, y_train.values, y_test.values, scaler


if __name__ == "__main__":
    df = load_and_clean()
    X_train, X_test, y_train, y_test, _ = get_splits(df)
    print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
