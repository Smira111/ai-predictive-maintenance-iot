"""
api.py  —  Flask REST API for real-time predictions
----------------------------------------------------
POST /predict
  Body: { "temperature": float, "vibration": float,
          "pressure": float, "current": float, "rpm": float }
  Returns: { "label", "probability", "alert_level", "message" }

GET /health  → basic health-check
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, request, jsonify
from predictor import predict

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    data = request.get_json(force=True)

    required = ["temperature", "vibration", "pressure", "current", "rpm"]
    missing  = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        result = predict(
            temperature = float(data["temperature"]),
            vibration   = float(data["vibration"]),
            pressure    = float(data["pressure"]),
            current     = float(data["current"]),
            rpm         = float(data["rpm"]),
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🚀  API running on http://127.0.0.1:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
