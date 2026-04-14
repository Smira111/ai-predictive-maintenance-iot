"""
dashboard.py  —  Streamlit Dashboard for AI Predictive Maintenance
------------------------------------------------------------------
Run:  streamlit run dashboard.py
"""

import sys, os
sys.path.insert(0, "src")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import json
import time
import random
from datetime import datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

/* Dark industrial background */
.stApp { background: #0a0e1a; color: #e2e8f0; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0f1729;
    border-right: 1px solid #1e2d4a;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #111827 0%, #1a2744 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}
.metric-value { font-size: 2.2rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
.metric-label { font-size: 0.78rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.1em; margin-top: 4px; }
.metric-unit  { font-size: 0.85rem; color: #94a3b8; }

/* Alert cards */
.alert-critical { border-left: 4px solid #ef4444; background: #1a0a0a; padding: 16px; border-radius: 8px; }
.alert-warning  { border-left: 4px solid #f59e0b; background: #1a150a; padding: 16px; border-radius: 8px; }
.alert-safe     { border-left: 4px solid #22c55e; background: #0a1a0e; padding: 16px; border-radius: 8px; }

/* Section headers */
.section-header {
    font-size: 1.1rem; font-weight: 600; color: #60a5fa;
    text-transform: uppercase; letter-spacing: 0.08em;
    border-bottom: 1px solid #1e3a5f; padding-bottom: 8px; margin-bottom: 16px;
}

/* Probability bar */
.prob-bar-wrapper { background: #1e293b; border-radius: 100px; height: 10px; overflow: hidden; margin-top: 6px; }
.prob-bar-fill { height: 100%; border-radius: 100px; transition: width 0.5s ease; }

/* Status badge */
.badge-critical { background: #ef4444; color: white; padding: 4px 12px; border-radius: 100px; font-size: 0.8rem; font-weight: 700; }
.badge-warning  { background: #f59e0b; color: #1a1a1a; padding: 4px 12px; border-radius: 100px; font-size: 0.8rem; font-weight: 700; }
.badge-safe     { background: #22c55e; color: #1a1a1a; padding: 4px 12px; border-radius: 100px; font-size: 0.8rem; font-weight: 700; }

/* Override streamlit button */
.stButton > button {
    background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
    color: white; border: none; border-radius: 8px;
    font-weight: 600; padding: 10px 24px; width: 100%;
    transition: all 0.2s ease;
}
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 15px rgba(59,130,246,0.5); }

/* Slider accent */
.stSlider [data-baseweb="slider"] div { background: #3b82f6 !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
@st.cache_data
def load_dataset():
    path = "data/iot_sensor_data.csv"
    if not os.path.exists(path):
        # Auto-generate if missing
        from generate_dataset import main as gen
        gen()
    return pd.read_csv(path, parse_dates=["timestamp"])


@st.cache_resource
def load_model_resources():
    try:
        from predictor import load_model
        model, scaler = load_model()
        return model, scaler, True
    except Exception:
        return None, None, False


def run_prediction(temperature, vibration, pressure, current, rpm):
    try:
        from predictor import predict
        return predict(temperature, vibration, pressure, current, rpm)
    except Exception as e:
        return {"label": "ERROR", "probability": 0, "alert_level": "SAFE",
                "message": f"Model not loaded: {e}", "inputs": {}}


def color_for_level(level):
    return {"CRITICAL": "#ef4444", "WARNING": "#f59e0b", "SAFE": "#22c55e"}.get(level, "#64748b")


def simulate_live_reading():
    """Generate a plausible random sensor reading (could be normal or pre-failure)."""
    if random.random() < 0.25:  # 25% chance of anomaly
        return {
            "temperature": round(random.uniform(85, 115), 1),
            "vibration":   round(random.uniform(0.9, 2.0), 3),
            "pressure":    round(random.uniform(40, 58), 1),
            "current":     round(random.uniform(8.0, 13.0), 2),
            "rpm":         round(random.uniform(1700, 2100), 0),
        }
    return {
        "temperature": round(random.uniform(55, 75), 1),
        "vibration":   round(random.uniform(0.2, 0.45), 3),
        "pressure":    round(random.uniform(27, 35), 1),
        "current":     round(random.uniform(4.5, 6.0), 2),
        "rpm":         round(random.uniform(1450, 1560), 0),
    }


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️  Predictive Maintenance")
    st.markdown("**AI-Powered IoT Failure Detection**")
    st.markdown("---")

    page = st.radio("Navigation", [
        "🏠  Overview",
        "🔬  Live Prediction",
        "📊  Data Explorer",
        "🤖  Model Performance",
        "🕐  Simulation",
    ])

    st.markdown("---")
    st.markdown("**Dataset Info**")
    try:
        df_info = load_dataset()
        st.metric("Total Readings", f"{len(df_info):,}")
        st.metric("Failure Rate",   f"{df_info['failure'].mean()*100:.1f}%")
        st.metric("Features", "8 engineered")
    except Exception:
        st.warning("Dataset not found. Run generate_dataset.py")

    st.markdown("---")
    _, _, model_ready = load_model_resources()
    if model_ready:
        st.success("✅  Model loaded")
    else:
        st.error("❌  Model not found\nRun: `python src/train_model.py`")


# ── Page: Overview ─────────────────────────────────────────────────────────────
if "Overview" in page:
    st.markdown("# ⚙️  AI-Powered Predictive Maintenance")
    st.markdown("### Industrial IoT Failure Detection System")
    st.markdown("")

    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    kpis = [
        ("$60.13B", "Market Size by 2030", "#3b82f6"),
        ("29.5%",   "CAGR Growth Rate",    "#8b5cf6"),
        ("15%",     "Downtime Reduction",  "#22c55e"),
        ("5–10%",   "Cost Savings",        "#f59e0b"),
    ]
    for col, (val, label, color) in zip([col1, col2, col3, col4], kpis):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:{color}">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")
    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">🏭 What is Predictive Maintenance?</div>', unsafe_allow_html=True)
        st.markdown("""
**Traditional maintenance** is reactive — you fix a machine *after* it breaks.
That causes expensive unplanned downtime.

**Predictive maintenance** uses AI to analyse continuous sensor data (temperature,
vibration, pressure, current) and flag machines that are *about to fail* — before
they actually do.

**Industries using it today:**
- ⚡ Power plants (turbine health monitoring)
- 🚗 Automotive (engine & transmission sensors)
- ✈️ Aviation (Air France-KLM × Google Cloud)
- 🏭 Manufacturing (Siemens, Bosch, GE)
- 🚢 Navy (USS Fitzgerald — 10,000 sensor reads/sec)
        """)

    with col_b:
        st.markdown('<div class="section-header">🔄 System Workflow</div>', unsafe_allow_html=True)
        st.markdown("""
```
📡 IoT Sensors (Temp / Vibration / Pressure / Current / RPM)
        ↓
🧹 Data Preprocessing (cleaning, normalization)
        ↓
🔧 Feature Engineering (rolling stats, ratios)
        ↓
🤖 AI Model (Random Forest Classifier)
        ↓
📈 Failure Probability Score  (0 – 100%)
        ↓
🚨 Alert System  → SAFE / WARNING / CRITICAL
        ↓
📊 Dashboard Visualisation + 🔌 Flask REST API
```
        """)

    st.markdown("---")
    st.markdown('<div class="section-header">🧱 Tech Stack</div>', unsafe_allow_html=True)
    tcols = st.columns(4)
    for col, (tool, purpose) in zip(tcols, [
        ("Python 3.10", "Core language"),
        ("Scikit-learn", "ML models"),
        ("Pandas / NumPy", "Data processing"),
        ("Streamlit", "This dashboard"),
    ]):
        col.info(f"**{tool}**\n\n{purpose}")


# ── Page: Live Prediction ──────────────────────────────────────────────────────
elif "Live Prediction" in page:
    st.markdown("# 🔬  Live Sensor Prediction")
    st.markdown("Enter or simulate sensor readings to get instant AI prediction.")
    st.markdown("")

    col_inputs, col_result = st.columns([1, 1], gap="large")

    with col_inputs:
        st.markdown('<div class="section-header">📡 Sensor Inputs</div>', unsafe_allow_html=True)

        # Auto-fill button
        if st.button("🎲  Randomise sensor reading"):
            sim = simulate_live_reading()
            for k, v in sim.items():
                st.session_state[k] = v

        temperature = st.slider("🌡️  Temperature (°C)",  20.0, 130.0,
                                 st.session_state.get("temperature", 65.0), 0.5)
        vibration   = st.slider("📳  Vibration (g)",      0.0,  5.0,
                                 st.session_state.get("vibration", 0.3), 0.01)
        pressure    = st.slider("💨  Pressure (PSI)",     0.0,  80.0,
                                 st.session_state.get("pressure", 30.0), 0.5)
        current     = st.slider("⚡  Current (Amps)",     0.0,  20.0,
                                 st.session_state.get("current", 5.0), 0.1)
        rpm         = st.slider("🔄  RPM",                500,  3000,
                                 int(st.session_state.get("rpm", 1500)), 10)

        predict_btn = st.button("🤖  Predict Failure Risk")

    with col_result:
        st.markdown('<div class="section-header">🎯 Prediction Result</div>', unsafe_allow_html=True)

        if predict_btn or "last_result" in st.session_state:
            if predict_btn:
                with st.spinner("Running AI model…"):
                    result = run_prediction(temperature, vibration, pressure, current, rpm)
                    st.session_state["last_result"] = result
            else:
                result = st.session_state["last_result"]

            level = result["alert_level"]
            prob  = result["probability"]
            color = color_for_level(level)

            # Big probability gauge
            st.markdown(f"""
            <div class="metric-card" style="border-color:{color}">
                <div class="metric-value" style="color:{color}">{prob*100:.1f}%</div>
                <div class="metric-label">Failure Probability</div>
                <div class="prob-bar-wrapper" style="margin-top:12px">
                    <div class="prob-bar-fill" style="width:{prob*100:.1f}%;background:{color}"></div>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("")
            # Alert message
            css_class = f"alert-{level.lower()}"
            st.markdown(f'<div class="{css_class}">{result["message"]}</div>', unsafe_allow_html=True)

            st.markdown("")
            st.markdown(f"**Status:** `{result['label']}`  |  **Alert level:** `{level}`")

            # Radar-style bar chart of sensor values vs thresholds
            labels     = ["Temp\n(°C)", "Vibr.\n(g×10)", "Press.\n(PSI/2)", "Curr.\n(A×2)", "RPM\n(/100)"]
            normal_max = [75,   4,    32,   6,   16]   # scaled for display
            actual     = [temperature, vibration*10, pressure/2, current*2, rpm/100]

            fig, ax = plt.subplots(figsize=(5.5, 3), facecolor="#111827")
            x = np.arange(len(labels))
            ax.bar(x - 0.18, normal_max, 0.35, label="Normal max",  color="#1e3a5f", alpha=0.9)
            ax.bar(x + 0.18, actual,     0.35, label="Current reading", color=color, alpha=0.9)
            ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9, color="#94a3b8")
            ax.set_facecolor("#111827"); ax.tick_params(colors="#64748b")
            for spine in ax.spines.values(): spine.set_color("#1e3a5f")
            ax.yaxis.label.set_color("#94a3b8")
            ax.legend(fontsize=8, labelcolor="#94a3b8", facecolor="#111827", edgecolor="#1e3a5f")
            ax.set_title("Sensor vs Normal Range", color="#94a3b8", fontsize=10)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Adjust sliders and click **Predict Failure Risk**.")


# ── Page: Data Explorer ────────────────────────────────────────────────────────
elif "Data Explorer" in page:
    st.markdown("# 📊  Data Explorer")
    df = load_dataset()

    # Stats
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows",   f"{len(df):,}")
    col2.metric("Normal",       f"{(df['failure']==0).sum():,}")
    col3.metric("Failure",      f"{(df['failure']==1).sum():,}")

    st.markdown("")

    tab1, tab2, tab3 = st.tabs(["📋 Raw Data", "📈 Time Series", "📉 Distributions"])

    with tab1:
            st.dataframe(df.head(200).style.map(
                some_function
            ), use_container_width=True)
            

    with tab2:
        feature = st.selectbox("Select sensor", ["temperature", "vibration", "pressure", "current", "rpm"])
        sample  = df.sample(min(500, len(df)), random_state=1).sort_values("timestamp")

        fig, ax = plt.subplots(figsize=(10, 3.5), facecolor="#111827")
        normal  = sample[sample["failure"]==0]
        failure = sample[sample["failure"]==1]
        ax.scatter(normal["timestamp"],  normal[feature],  s=4,  alpha=0.5, color="#3b82f6", label="Normal")
        ax.scatter(failure["timestamp"], failure[feature], s=8,  alpha=0.8, color="#ef4444", label="Failure")
        ax.set_facecolor("#111827"); ax.tick_params(colors="#64748b")
        for spine in ax.spines.values(): spine.set_color("#1e3a5f")
        ax.set_ylabel(feature, color="#94a3b8")
        ax.legend(fontsize=9, labelcolor="#94a3b8", facecolor="#111827", edgecolor="#1e3a5f")
        ax.set_title(f"{feature} over time", color="#94a3b8")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab3:
        fig, axes = plt.subplots(1, 5, figsize=(14, 3.5), facecolor="#111827")
        sensors = ["temperature", "vibration", "pressure", "current", "rpm"]
        for ax, s in zip(axes, sensors):
            for label, color in [(0, "#3b82f6"), (1, "#ef4444")]:
                subset = df[df["failure"]==label][s]
                ax.hist(subset, bins=30, alpha=0.6, color=color, density=True,
                        label="Normal" if label==0 else "Failure")
            ax.set_title(s, color="#94a3b8", fontsize=9)
            ax.set_facecolor("#111827"); ax.tick_params(colors="#64748b", labelsize=7)
            for spine in ax.spines.values(): spine.set_color("#1e3a5f")
        axes[0].legend(fontsize=7, labelcolor="#94a3b8", facecolor="#111827", edgecolor="#1e3a5f")
        fig.suptitle("Sensor Value Distributions", color="#94a3b8", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig); plt.close()


# ── Page: Model Performance ────────────────────────────────────────────────────
elif "Model Performance" in page:
    st.markdown("# 🤖  Model Performance")

    metrics_path = "outputs/metrics.json"
    if not os.path.exists(metrics_path):
        st.warning("⚠️  No metrics found. Run `python src/train_model.py` first.")
    else:
        with open(metrics_path) as f:
            metrics = json.load(f)

        # Metrics table
        rows = []
        for name, m in metrics.items():
            rows.append({"Model": name, **m})
        mdf = pd.DataFrame(rows).set_index("Model")
        st.markdown('<div class="section-header">📊 Comparison Table</div>', unsafe_allow_html=True)
        st.dataframe(mdf.style.background_gradient(cmap="Blues", axis=0), use_container_width=True)

        # Bar chart
        fig, ax = plt.subplots(figsize=(9, 3.5), facecolor="#111827")
        x = np.arange(len(rows))
        width = 0.18
        colors = ["#3b82f6", "#8b5cf6", "#22c55e", "#f59e0b", "#ef4444"]
        metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        for i, (key, color) in enumerate(zip(metric_keys, colors)):
            vals = [r[key] for r in rows]
            ax.bar(x + i*width, vals, width, label=key.capitalize(), color=color, alpha=0.85)
        ax.set_xticks(x + width*2); ax.set_xticklabels([r["Model"] for r in rows], color="#94a3b8", fontsize=9)
        ax.set_ylabel("%", color="#94a3b8"); ax.set_ylim(0, 110)
        ax.set_facecolor("#111827"); ax.tick_params(colors="#64748b")
        for spine in ax.spines.values(): spine.set_color("#1e3a5f")
        ax.legend(fontsize=8, labelcolor="#94a3b8", facecolor="#111827", edgecolor="#1e3a5f")
        ax.set_title("Model Metrics (%)", color="#94a3b8")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown("")
        col1, col2 = st.columns(2)
        for fname, title, col in [
            ("outputs/confusion_matrix.png", "Confusion Matrix",   col1),
            ("outputs/feature_importance.png", "Feature Importance", col2),
        ]:
            if os.path.exists(fname):
                with col:
                    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
                    st.image(fname, use_column_width=True)

        if os.path.exists("outputs/roc_curves.png"):
            st.markdown('<div class="section-header">ROC Curves</div>', unsafe_allow_html=True)
            st.image("outputs/roc_curves.png", use_column_width=True)


# ── Page: Simulation ──────────────────────────────────────────────────────────
elif "Simulation" in page:
    st.markdown("# 🕐  Live IoT Stream Simulation")
    st.markdown("Simulates a machine gradually overheating and entering failure territory.")

    n_steps   = st.slider("Simulation steps", 20, 100, 50)
    run_sim   = st.button("▶️  Run simulation")

    if run_sim:
        placeholder = st.empty()
        history = []

        for i in range(n_steps):
            # Gradually increase temperature & vibration after midpoint
            progress = i / n_steps
            if progress > 0.55:
                temp  = 65  + (progress - 0.55) * 200 + random.gauss(0, 3)
                vib   = 0.3 + (progress - 0.55) * 5   + random.gauss(0, 0.05)
                curr  = 5.0 + (progress - 0.55) * 20  + random.gauss(0, 0.3)
                rpm   = 1500 + (progress - 0.55) * 1000 + random.gauss(0, 20)
                pres  = 30  + (progress - 0.55) * 80  + random.gauss(0, 2)
            else:
                temp  = random.gauss(65, 4)
                vib   = random.gauss(0.3, 0.04)
                curr  = random.gauss(5.0, 0.3)
                rpm   = random.gauss(1500, 40)
                pres  = random.gauss(30, 2)

            reading = {
                "step": i+1,
                "temperature": round(np.clip(temp,  20, 130), 1),
                "vibration":   round(np.clip(vib,   0,  5.0), 3),
                "pressure":    round(np.clip(pres,  0,  80),  1),
                "current":     round(np.clip(curr,  0,  20),  2),
                "rpm":         round(np.clip(rpm,  500, 3000), 0),
            }
            result = run_prediction(**{k: reading[k] for k in
                                       ["temperature","vibration","pressure","current","rpm"]})
            reading["probability"]  = result["probability"]
            reading["alert_level"]  = result["alert_level"]
            history.append(reading)

            with placeholder.container():
                hdf = pd.DataFrame(history)
                level = reading["alert_level"]
                color = color_for_level(level)

                c1, c2, c3 = st.columns(3)
                c1.metric("Step",        f"{i+1}/{n_steps}")
                c2.metric("Temperature", f"{reading['temperature']} °C")
                c3.metric("Failure Prob", f"{reading['probability']*100:.1f}%")

                # Running probability line chart
                fig, axes = plt.subplots(2, 1, figsize=(10, 5), facecolor="#111827")

                axes[0].plot(hdf["step"], hdf["probability"]*100, color="#3b82f6", lw=2)
                axes[0].axhline(75, color="#ef4444", lw=1, ls="--", label="Critical (75%)")
                axes[0].axhline(50, color="#f59e0b", lw=1, ls="--", label="Warning (50%)")
                axes[0].fill_between(hdf["step"], hdf["probability"]*100, alpha=0.15, color="#3b82f6")
                axes[0].set_ylabel("Failure %", color="#94a3b8")
                axes[0].set_facecolor("#111827"); axes[0].tick_params(colors="#64748b")
                for spine in axes[0].spines.values(): spine.set_color("#1e3a5f")
                axes[0].legend(fontsize=8, labelcolor="#94a3b8", facecolor="#111827", edgecolor="#1e3a5f")
                axes[0].set_title("Failure Probability over Simulation Steps", color="#94a3b8")

                axes[1].plot(hdf["step"], hdf["temperature"], color="#ef4444",  lw=1.5, label="Temp °C")
                axes[1].plot(hdf["step"], hdf["vibration"]*50, color="#8b5cf6", lw=1.5, label="Vibr×50")
                axes[1].plot(hdf["step"], hdf["current"]*10,  color="#f59e0b",  lw=1.5, label="Current×10")
                axes[1].set_ylabel("Scaled value", color="#94a3b8")
                axes[1].set_facecolor("#111827"); axes[1].tick_params(colors="#64748b")
                for spine in axes[1].spines.values(): spine.set_color("#1e3a5f")
                axes[1].legend(fontsize=8, labelcolor="#94a3b8", facecolor="#111827", edgecolor="#1e3a5f")
                axes[1].set_title("Sensor Trends", color="#94a3b8")

                plt.tight_layout()
                st.pyplot(fig); plt.close()

            time.sleep(0.08)

        # Final summary
        st.markdown("---")
        critical_steps = sum(1 for h in history if h["alert_level"] == "CRITICAL")
        st.markdown(f"""
        **Simulation complete.** {critical_steps}/{n_steps} steps were in **CRITICAL** state.
        The machine began showing anomalous behaviour around step {int(n_steps*0.55)}.
        """)
