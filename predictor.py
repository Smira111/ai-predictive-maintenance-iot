"""
predictor.py
------------
Loads a trained model + scaler and exposes a predict() function
used by both the Flask API and the Streamlit dashboard.
"""

import numpy as np
import pandas as pd
import joblib
import os

MODEL_PATH  = "models/predictive_maintenance_model.pkl"
SCALER_PATH = "models/scaler.pkl"

FEATURE_COLS = ["temperature", "vibration", "pressure", "current", "rpm",
                "temp_rolling_mean", "vib_rolling_std", "temp_vib_ratio"]


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run src/train_model.py first.")
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def build_features(temperature: float, vibration: float,
                   pressure: float, current: float, rpm: float) -> np.ndarray:
    """
    Construct the full feature vector expected by the model.
    For single-point prediction, rolling stats degrade to the raw value.
    """
    temp_rolling_mean = temperature          # best approximation for single point
    vib_rolling_std   = 0.0
    temp_vib_ratio    = temperature / (vibration + 1e-5)

    row = [temperature, vibration, pressure, current, rpm,
           temp_rolling_mean, vib_rolling_std, temp_vib_ratio]
    return np.array(row).reshape(1, -1)


def predict(temperature: float, vibration: float,
            pressure: float, current: float, rpm: float) -> dict:
    """
    Returns a dict with:
      - label        : "FAILURE" or "NORMAL"
      - probability  : float (0–1) probability of failure
      - alert_level  : "CRITICAL" / "WARNING" / "SAFE"
      - message      : human-readable explanation
    """
    model, scaler = load_model()
    features = build_features(temperature, vibration, pressure, current, rpm)
    features_sc = scaler.transform(features)

    label_int = model.predict(features_sc)[0]
    prob      = model.predict_proba(features_sc)[0][1]

    label = "FAILURE" if label_int == 1 else "NORMAL"

    if prob >= 0.75:
        alert_level = "CRITICAL"
        message = "⚠️  CRITICAL: Immediate shutdown recommended. Multiple sensors in danger zone."
    elif prob >= 0.50:
        alert_level = "WARNING"
        message = "🔶  WARNING: Anomalous sensor readings detected. Schedule maintenance soon."
    else:
        alert_level = "SAFE"
        message = "✅  SAFE: Machine operating within normal parameters."

    return {
        "label":       label,
        "probability": round(float(prob), 4),
        "alert_level": alert_level,
        "message":     message,
        "inputs": {
            "temperature": temperature, "vibration": vibration,
            "pressure": pressure,       "current":   current,
            "rpm": rpm
        }
    }


if __name__ == "__main__":
    # Quick smoke-test
    print(predict(temperature=95, vibration=1.5, pressure=48, current=10, rpm=1850))
    print(predict(temperature=62, vibration=0.3, pressure=29, current=5.1, rpm=1502))
