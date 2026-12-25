import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

FEATURE_COLS = ["rainfall", "wind", "temp", "humidity", "frp", "spectral_delta"]
DATA_PATH = Path("data/training_data.csv")
MODEL_PATH = Path("models/risk_model.joblib")
METRICS_PATH = Path("models/metrics.json")


def train():
    # Load DATA_PATH with pd.read_csv()
    # Fill any missing numeric values with column medians: df.fillna(df.median(numeric_only=True))
    # Then split into X (using FEATURE_COLS) and y (the "risk_level" column)
    df = pd.read_csv(DATA_PATH)
    df = df.fillna(df.median(numeric_only=True))
    X = df[FEATURE_COLS]
    y = df["risk_level"]

    # Split X and y into X_train, X_test, y_train, y_test
    # Use test_size=0.2, random_state=42, stratify=y
    X_train, X_test, y_train, y_test = train_test_split(X , y , test_size=0.2, random_state=42 , stratify=y)

    # Create a RandomForestClassifier with:
    # n_estimators=150, max_depth=12, class_weight="balanced", random_state=42
    # Then train it with .fit()
    model = RandomForestClassifier(n_estimators=150, max_depth=12, class_weight="balanced", random_state=42)
    model.fit(X_train,y_train)

    # TODO 4: Predict on X_test, print classification_report(y_test, preds)
    preds = model.predict(X_test)
    print("=== Project Vyoma Risk Model Evaluation ===")
    print(classification_report(y_test,preds))

    # Collect metrics & feature importances so Dev 2 can show them on the dashboard
    report_dict = classification_report(y_test, preds, output_dict=True)
    importances = {
        col: round(float(score), 4)
        for col, score in zip(FEATURE_COLS, model.feature_importances_)
    }

    metrics = {
        "accuracy": round(float(report_dict["accuracy"]), 4),
        "critical_recall": round(float(report_dict["Critical"]["recall"]), 4),
        "high_recall": round(float(report_dict["High"]["recall"]), 4),
        "feature_importances": importances,
    }

    # Make sure models/ folder exists, save model with joblib.dump(),
    # and write metrics to METRICS_PATH using json.dump(..., indent=2)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model , MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model -> {MODEL_PATH}")
    print("Metrics summary:", metrics)


if __name__ == "__main__":
    train()
