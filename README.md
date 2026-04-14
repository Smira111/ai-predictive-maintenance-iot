# ⚙️ AI-Powered Predictive Maintenance for IoT Devices

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?style=flat-square&logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Market](https://img.shields.io/badge/Market-$60.13B%20by%202030-blueviolet?style=flat-square)

> An end-to-end AI system that predicts industrial machine failures from IoT sensor data before they happen — preventing costly downtime, extending equipment life, and enabling smart manufacturing.

---

## 📌 Problem Statement

Traditional maintenance is **reactive** — engineers fix machines *after* they break, causing expensive unplanned downtime (average cost: **$260,000/hour** in manufacturing).

This project builds a **predictive maintenance system** that:
- Continuously monitors sensor readings (temperature, vibration, pressure, current, RPM)
- Detects early warning signs of failure
- Alerts operators **before** breakdown occurs

---

## 🏭 Industry Relevance

| Company | Use Case |
|---------|----------|
| **Siemens** | Factory floor equipment health monitoring |
| **GE Aviation** | Jet engine sensor analysis |
| **Air France-KLM** | Aircraft maintenance prediction via Google Cloud |
| **U.S. Navy** | USS Fitzgerald — 10,000 sensor reads/second |
| **McDonald's** | Ice cream machine failure prediction (43,000+ locations) |

**Market:** $7.85B (2022) → **$60.13B by 2030** (CAGR 29.5%)

---

## 🧠 Architecture

```
📡 IoT Sensor Data (CSV / real-time stream)
         ↓
🧹 Data Preprocessing  (cleaning, normalisation, rolling stats)
         ↓
🔧 Feature Engineering (temp_rolling_mean, vib_rolling_std, temp_vib_ratio)
         ↓
🤖 Random Forest Classifier  (+ Logistic Regression, Gradient Boosting compared)
         ↓
📈 Failure Probability Score (0–100%)
         ↓
🚨 Alert Engine  →  SAFE | WARNING | CRITICAL
         ↓
📊 Streamlit Dashboard  +  🔌 Flask REST API
```

---

## 🛠️ Tech Stack

| Layer | Tool |
|-------|------|
| Language | Python 3.10+ |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (Random Forest, Gradient Boosting, Logistic Regression) |
| Visualisation | Matplotlib, Seaborn |
| Dashboard | **Streamlit** |
| API | Flask |
| Model persistence | Joblib |

---

## 📂 Project Structure

```
AI-Predictive-Maintenance-IoT/
│
├── data/                         # Generated sensor dataset (CSV)
├── models/                       # Trained model + scaler (.pkl)
├── outputs/                      # Plots: confusion matrix, ROC, feature importance
├── src/
│   ├── generate_dataset.py       # Synthetic IoT data generator
│   ├── preprocess.py             # Cleaning + feature engineering
│   ├── train_model.py            # Model training + evaluation + plots
│   ├── predictor.py              # Prediction logic (used by API + dashboard)
│   └── api.py                    # Flask REST API
├── dashboard.py                  # ⭐ Streamlit dashboard (5 pages)
├── main.py                       # One-click full pipeline runner
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quickstart

### 1. Clone & setup

```bash
git clone https://github.com/YOUR_USERNAME/AI-Predictive-Maintenance-IoT.git
cd AI-Predictive-Maintenance-IoT

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### 2. One-click run (recommended)

```bash
python main.py
```

This will: generate dataset → train model → open dashboard at **http://localhost:8501**

### 3. Step-by-step (manual)

```bash
# Step 1 — Generate synthetic dataset
python src/generate_dataset.py

# Step 2 — Train ML model
python src/train_model.py

# Step 3 — Launch Streamlit dashboard
streamlit run dashboard.py

# (Optional) Step 4 — Start Flask API
python src/api.py
```

---

## 🔌 API Usage

```bash
# Start API
python src/api.py

# Test with curl
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature": 95, "vibration": 1.5, "pressure": 48, "current": 10, "rpm": 1850}'
```

**Response:**
```json
{
  "label": "FAILURE",
  "probability": 0.91,
  "alert_level": "CRITICAL",
  "message": "⚠️ CRITICAL: Immediate shutdown recommended."
}
```

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | Project summary, market stats, workflow |
| 🔬 Live Prediction | Real-time slider-based failure prediction |
| 📊 Data Explorer | Raw data, time series, distributions |
| 🤖 Model Performance | Accuracy, F1, ROC curves, confusion matrix |
| 🕐 Simulation | Watch machine gradually enter failure state |

---

## 🎯 Results

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|----|-----|
| Logistic Regression | ~87% | ~85% | ~82% | ~83% | ~92% |
| **Random Forest** | **~97%** | **~96%** | **~96%** | **~96%** | **~99%** |
| Gradient Boosting | ~96% | ~95% | ~95% | ~95% | ~99% |

*Exact numbers vary slightly per run due to randomness.*

---

## 📚 Learning Outcomes

- Built a full ML pipeline from raw data to deployed API
- Understood IoT sensor data patterns and feature engineering
- Compared multiple classification models with proper evaluation
- Created a production-style Streamlit dashboard
- Practiced GitHub workflow: structured commits, README, clean repo

---

## 👨‍💻 Author

**[Your Name]** — [LinkedIn](https://linkedin.com) | [GitHub](https://github.com)

> Built as proof-of-work for placements and internship applications.
> Aligned with real industry use cases at Siemens, GE, IBM Watson IoT.

---

## 📄 License

MIT — free to use, modify, and distribute.
