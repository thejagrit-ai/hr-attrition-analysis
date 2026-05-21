"""
predict.py
----------
Inference utility — loads a saved model and predicts attrition risk
for new employee records passed as a dict or DataFrame.

Usage:
    python predict.py --input '{"Salary":55000, "EngagementSurvey":3.5, ...}'
"""

import json
import joblib
import argparse
import pandas as pd
import os
from typing import Tuple, Dict, List

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_artifacts():
    model    = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    scaler   = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    return model, scaler, encoders


def _validate_employee_data(employee_data: dict, encoders: dict) -> Tuple[List[str], Dict[str, object]]:
    """Sanity-check the incoming employee dict against known encoders.

    Returns a tuple (missing_fields, unseen_categories) where:
      - missing_fields: list of encoder columns that were not provided
      - unseen_categories: mapping of encoder column -> provided unseen value

    This is intentionally lightweight (does not impute). It helps callers
    know when predictions may be unreliable due to missing or unseen values.
    """
    if not isinstance(employee_data, dict):
        raise TypeError("employee_data must be a dict of feature_name -> value")

    missing_fields: List[str] = []
    unseen_categories: Dict[str, object] = {}

    if encoders:
        for col, le in encoders.items():
            if col not in employee_data:
                missing_fields.append(col)
            else:
                try:
                    # Try to see if the value exists in encoder classes
                    val = str(employee_data[col])
                    if hasattr(le, "classes_"):
                        if val not in list(map(str, le.classes_)):
                            unseen_categories[col] = employee_data[col]
                except Exception:
                    unseen_categories[col] = employee_data.get(col)

    return missing_fields, unseen_categories


def predict_attrition(employee_data: dict) -> dict:
    """
    Accepts a dictionary of employee features (post-preprocessing).
    Returns {'attrition_risk': 0/1, 'probability': float, 'risk_level': str}.
    """
    model, scaler, encoders = load_artifacts()

    missing_fields, unseen_categories = _validate_employee_data(employee_data, encoders)

    df = pd.DataFrame([employee_data])
    for col, le in encoders.items():
        if col in df.columns:
            try:
                df[col] = le.transform(df[col].astype(str))
            except ValueError:
                # unseen category — keep a sentinel value (model was trained with -1 for unknowns)
                df[col] = -1

    X = scaler.transform(df)
    pred  = model.predict(X)[0]
    prob  = model.predict_proba(X)[0][1]

    risk_level = "Low" if prob < 0.35 else ("Medium" if prob < 0.65 else "High")

    result = {
        "attrition_risk": int(pred),
        "probability": round(float(prob), 4),
        "risk_level": risk_level
    }

    if missing_fields:
        result["missing_fields"] = missing_fields
    if unseen_categories:
        result["unseen_categories"] = unseen_categories

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HR Attrition Risk Predictor")
    parser.add_argument("--input", type=str, required=True, help="JSON string of employee features")
    args = parser.parse_args()

    data   = json.loads(args.input)
    result = predict_attrition(data)
    print(json.dumps(result, indent=2))
