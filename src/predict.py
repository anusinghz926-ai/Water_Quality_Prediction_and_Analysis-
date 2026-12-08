"""Reusable inference script for Water Quality Potability Prediction.

Loads the saved best scikit-learn Pipeline (median imputer + model) and predicts
Potability (0 = Non-Potable, 1 = Potable) for a water sample reading.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_water_potability_model.joblib"

FEATURE_COLS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]


def predict_sample(
    reading: dict[str, float | None],
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Run potability prediction on a single dictionary of water measurements."""
    model = joblib.load(model_path)
    sample_df = pd.DataFrame([reading], columns=FEATURE_COLS)
    pred = int(model.predict(sample_df)[0])
    probs = model.predict_proba(sample_df)[0]
    return {
        "reading": reading,
        "predicted_potability": pred,
        "label": "Potable (1)" if pred == 1 else "Non-Potable (0)",
        "probability_non_potable": round(float(probs[0]), 4),
        "probability_potable": round(float(probs[1]), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict water potability from 9 chemical/physical measurements."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--ph", type=float, default=7.1)
    parser.add_argument("--hardness", type=float, default=185.0)
    parser.add_argument("--solids", type=float, default=19500.0)
    parser.add_argument("--chloramines", type=float, default=7.2)
    parser.add_argument("--sulfate", type=float, default=330.0)
    parser.add_argument("--conductivity", type=float, default=410.0)
    parser.add_argument("--organic-carbon", type=float, default=12.5)
    parser.add_argument("--trihalomethanes", type=float, default=65.0)
    parser.add_argument("--turbidity", type=float, default=3.2)
    args = parser.parse_args()

    reading = {
        "ph": args.ph,
        "Hardness": args.hardness,
        "Solids": args.solids,
        "Chloramines": args.chloramines,
        "Sulfate": args.sulfate,
        "Conductivity": args.conductivity,
        "Organic_carbon": args.organic_carbon,
        "Trihalomethanes": args.trihalomethanes,
        "Turbidity": args.turbidity,
    }
    result = predict_sample(reading, model_path=args.model)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
