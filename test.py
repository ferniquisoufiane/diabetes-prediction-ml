"""Predict diabetes for new respondents with the saved best model.

Runs independently of training: it only loads models/best_model.joblib.

Usage (from the project root):
    python test.py
    python test.py --input my_file.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import FEATURES


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DEFAULT_INPUT = PROJECT_ROOT / "data" / "new_samples.csv"


def main():
    parser = argparse.ArgumentParser(description="Predict diabetes status.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="CSV file with the raw BRFSS feature columns.")
    args = parser.parse_args()

    # Only load model files produced by this project (joblib can run code).
    model = joblib.load(MODEL_PATH)

    # New samples use raw BRFSS codes; the saved pipeline cleans them itself.
    new_data = pd.read_csv(args.input)

    predictions = model.predict(new_data[FEATURES])
    probabilities = model.predict_proba(new_data[FEATURES])[:, 1]

    results = pd.DataFrame({
        "Probability": probabilities.round(3),
        "Prediction": ["Diabetes" if p == 1 else "No diabetes" for p in predictions],
    })

    print(results.to_string())


if __name__ == "__main__":
    main()
