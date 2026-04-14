"""
train_model.py
--------------
Trains a Random Forest classifier for failure prediction,
evaluates it, and saves the model + metrics.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score, roc_curve
)
import joblib
import os
import json

from preprocess import load_and_clean, get_splits

os.makedirs("outputs", exist_ok=True)
os.makedirs("models",  exist_ok=True)


def train_all_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    trained = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        trained[name] = clf
        print(f"  ✔  {name} trained")
    return trained


def evaluate(models: dict, X_test, y_test):
    results = {}
    for name, clf in models.items():
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        results[name] = {
            "accuracy":  round(accuracy_score(y_test, y_pred)  * 100, 2),
            "precision": round(precision_score(y_test, y_pred) * 100, 2),
            "recall":    round(recall_score(y_test, y_pred)    * 100, 2),
            "f1":        round(f1_score(y_test, y_pred)        * 100, 2),
            "roc_auc":   round(roc_auc_score(y_test, y_prob)   * 100, 2),
        }
    return results


def plot_confusion_matrix(clf, X_test, y_test, name="Random Forest"):
    y_pred = clf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Failure"],
                yticklabels=["Normal", "Failure"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    path = "outputs/confusion_matrix.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅  Confusion matrix saved → {path}")


def plot_roc(models, X_test, y_test):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, clf in models.items():
        y_prob = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    plt.tight_layout()
    path = "outputs/roc_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅  ROC curves saved → {path}")


def plot_feature_importance(clf, feature_names):
    imp = pd.Series(clf.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.plot(kind="barh", ax=ax, color="#3B82F6")
    ax.set_title("Feature Importance — Random Forest")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    path = "outputs/feature_importance.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅  Feature importance saved → {path}")


def main():
    print("\n🔧  Loading & preprocessing data …")
    df = load_and_clean()
    X_train, X_test, y_train, y_test, scaler = get_splits(df)

    from preprocess import FEATURE_COLS

    print("\n🤖  Training models …")
    trained = train_all_models(X_train, y_train)

    print("\n📊  Evaluating …")
    results = evaluate(trained, X_test, y_test)
    for name, m in results.items():
        print(f"  {name:25s} → Acc:{m['accuracy']}%  F1:{m['f1']}%  AUC:{m['roc_auc']}%")

    # Save metrics as JSON (used by dashboard)
    with open("outputs/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("✅  Metrics saved → outputs/metrics.json")

    # Save best model (Random Forest)
    best = trained["Random Forest"]
    joblib.dump(best, "models/predictive_maintenance_model.pkl")
    print("✅  Best model saved → models/predictive_maintenance_model.pkl")

    # Plots
    print("\n🎨  Generating plots …")
    plot_confusion_matrix(best, X_test, y_test)
    plot_roc(trained, X_test, y_test)
    plot_feature_importance(best, FEATURE_COLS)

    print("\n🎉  Training complete!")


if __name__ == "__main__":
    main()
