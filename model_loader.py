"""Load model.pkl, or train a small model from data/urls.csv if the file is missing
or was saved with a different scikit-learn version (useful on cloud hosting)."""
import os

import joblib
import pandas as pd

from features import FEATURE_NAMES, features_as_list

PHISH_LABELS = {"bad", "phishing", "malicious", "1", "-1", "phish"}


def train_from_csv(data_path="data/urls.csv"):
    from sklearn.ensemble import RandomForestClassifier
    df = pd.read_csv(data_path)
    cols = {c.lower(): c for c in df.columns}
    df = df[[cols["url"], cols.get("label") or cols.get("type") or cols.get("result")]].dropna()
    df.columns = ["url", "label"]
    y = df["label"].astype(str).str.lower().isin(PHISH_LABELS).astype(int)
    X = pd.DataFrame([features_as_list(u) for u in df["url"]], columns=FEATURE_NAMES)
    model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    model.fit(X, y)
    return model


def load_or_train(model_path="model.pkl", data_path="data/urls.csv"):
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception:
            pass  # wrong scikit-learn version or damaged file: train again below
    if os.path.exists(data_path):
        return train_from_csv(data_path)
    return None
