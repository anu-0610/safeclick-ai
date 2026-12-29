"""Train and evaluate phishing URL classifiers.

Usage:
    python train.py                      # uses data/urls.csv
    python train.py --data path/to.csv   # any CSV with URL + Label columns

Label values accepted: good/bad, benign/phishing, 0/1 (1 = phishing).
"""
import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, features_as_list

PHISH_LABELS = {"bad", "phishing", "malicious", "1", "-1", "phish"}


def load_data(path):
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    url_col = cols.get("url")
    label_col = cols.get("label") or cols.get("type") or cols.get("result")
    if url_col is None or label_col is None:
        raise SystemExit("CSV needs a URL column and a Label column.")
    df = df[[url_col, label_col]].dropna().drop_duplicates()
    df.columns = ["url", "label"]
    df["y"] = df["label"].astype(str).str.lower().isin(PHISH_LABELS).astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/urls.csv")
    ap.add_argument("--max-rows", type=int, default=100000,
                    help="cap rows for faster training")
    args = ap.parse_args()

    df = load_data(args.data)
    if len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=42)
    print(f"Loaded {len(df)} URLs | phishing: {df['y'].sum()} | legitimate: {(df['y'] == 0).sum()}")

    X = pd.DataFrame([features_as_list(u) for u in df["url"]], columns=FEATURE_NAMES)
    y = df["y"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=6, eval_metric="logloss")
    except ImportError:
        print("xgboost not installed, skipping it.")

    os.makedirs("outputs", exist_ok=True)
    results, best_name, best_f1, best_model = {}, None, -1, None
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        res = {
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
        }
        results[name] = res
        print(f"\n=== {name} ===")
        print(classification_report(y_te, pred, target_names=["Legitimate", "Phishing"]))

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_te, pred, display_labels=["Legitimate", "Phishing"], cmap="Blues", ax=ax)
        ax.set_title(f"Confusion Matrix - {name}")
        fig.tight_layout()
        fig.savefig(f"outputs/confusion_{name.replace(' ', '_').lower()}.png", dpi=150)
        plt.close(fig)

        if res["f1"] > best_f1:
            best_name, best_f1, best_model = name, res["f1"], model

    # Model comparison chart
    comp = pd.DataFrame(results).T
    ax = comp.plot(kind="bar", figsize=(8, 4.5), ylim=(0, 1.05))
    ax.set_title("Model Comparison")
    ax.set_ylabel("Score")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png", dpi=150)
    plt.close()

    # Feature importance (tree models)
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=FEATURE_NAMES).sort_values()
        imp.tail(12).plot(kind="barh", figsize=(7, 5), title=f"Top Features - {best_name}")
        plt.tight_layout()
        plt.savefig("outputs/feature_importance.png", dpi=150)
        plt.close()

    joblib.dump(best_model, "model.pkl")
    with open("outputs/metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)
    print(f"\nBest model: {best_name} (F1 = {best_f1:.4f}) saved to model.pkl")


if __name__ == "__main__":
    main()
