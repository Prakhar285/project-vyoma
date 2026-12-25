from pathlib import Path

import joblib
import pandas as pd

FEATURE_COLS = ["rainfall", "wind", "temp", "humidity", "frp", "spectral_delta"]
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "risk_model.joblib"

# Cache the model in memory so Streamlit doesn't reload the file on every slider move
_MODEL = None


def load_model():
    """Load the trained Random Forest model once and reuse it."""
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. Run 'python src/train_model.py' first."
            )
        # Load MODEL_PATH using joblib.load() and assign it to _MODEL
        _MODEL = joblib.load(MODEL_PATH)
    return _MODEL


def predict_risk(features_dict: dict) -> dict:
    """
    Predict multi-hazard disaster risk from live weather + satellite features.
    Matches the Dev 1 <-> Dev 2 data contract.
    """
    model = load_model()

    # Build a 1-row DataFrame in the exact FEATURE_COLS order (defaults missing keys to 0.0)
    # Create a 1-row pd.DataFrame using FEATURE_COLS
    row = pd.DataFrame([{col: float(features_dict.get(col, 0.0)) for col in FEATURE_COLS}])

    # Get class probabilities for this single row using model.predict_proba(row)[0]
    # Then find the index of the highest probability with int(probs.argmax())
    # Use that index to grab risk_level from model.classes_ and probability from probs
    probs = model.predict_proba(row)[0]
    best_idx = int(probs.argmax())
    risk_level = model.classes_[best_idx]
    probability = probs[best_idx]

    # TODO 4: Build top_factors mapping each feature name in FEATURE_COLS to its
    # rounded importance score (4 decimals), sorted from highest to lowest importance
    # Hint: dict(sorted(..., key=lambda item: item[1], reverse=True))
    raw_factors = {col : round(float(score),4) for col, score in zip(FEATURE_COLS, model.feature_importances_)}
    top_factors = dict(sorted(raw_factors.items(),key=lambda item : item[1],reverse=True))

    return {
        "risk_level": str(risk_level),
        "probability": round(float(probability), 4),  # 0.0 to 1.0 confidence score
        "top_factors": top_factors,
    }


if __name__ == "__main__":
    calm = {"rainfall": 4, "wind": 10, "temp": 24, "humidity": 55, "frp": 0, "spectral_delta": 0.03}
    flood = {"rainfall": 195, "wind": 65, "temp": 22, "humidity": 94, "frp": 0, "spectral_delta": 0.48}
    fire = {"rainfall": 0, "wind": 70, "temp": 45, "humidity": 12, "frp": 210, "spectral_delta": 0.55}

    print("CALM  ->", predict_risk(calm))
    print("FLOOD ->", predict_risk(flood))
    print("FIRE  ->", predict_risk(fire))
