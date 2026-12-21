"""Evaluation and comparison of the trained models."""

import shutil
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures to files, no window needed

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data import load_data
from .preprocessing import FEATURES, prepare_data, split_data


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_NAMES = ["logistic_regression", "knn", "decision_tree"]


# ==========================================
# 1. LOAD TEST SET AND MODELS
# ==========================================

def load_test_set():
    """Rebuild the same test set used during training (same random seed).

    Returns raw survey values, because the saved pipelines clean them.
    """
    df = load_data()
    X, y = prepare_data(df)
    _, X_test, _, y_test = split_data(X, y)

    return df.loc[X_test.index, FEATURES], y_test


def load_models():
    """Load the trained pipelines saved by src/train.py."""
    return {
        name: joblib.load(MODELS_DIR / f"{name}.joblib")
        for name in MODEL_NAMES
    }


# ==========================================
# 2. METRICS
# ==========================================

def compute_metrics(model, X_test, y_test):
    """Return Accuracy, Precision, Recall, F1-score and ROC-AUC."""
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_score),
    }


# ==========================================
# 3. FIGURES
# ==========================================

def plot_confusion_matrices(models, X_test, y_test):
    """Save one confusion matrix per model in a single figure."""
    fig, axes = plt.subplots(1, len(models), figsize=(15, 4))

    for ax, (name, model) in zip(axes, models.items()):
        ConfusionMatrixDisplay.from_estimator(
            model, X_test, y_test,
            display_labels=["No diabetes", "Diabetes"],
            cmap="Blues", colorbar=False, ax=ax,
        )
        ax.set_title(name)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_roc_curves(models, X_test, y_test):
    """Save the ROC curves of all models on the same plot."""
    fig, ax = plt.subplots(figsize=(6, 5))

    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)

    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set_title("ROC curves")
    ax.legend()

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)


# ==========================================
# 4. COMPARISON AND BEST MODEL
# ==========================================

def save_best_model():
    """Copy the model with the best cross-validation F1-score
    (from src/train.py) to models/best_model.joblib.

    Choosing with the CV score keeps the test set out of the decision.
    """
    training_results = pd.read_csv(MODELS_DIR / "model_results.csv")
    best_name = training_results.loc[
        training_results["CV F1-score"].idxmax(), "Model"
    ]
    shutil.copyfile(
        MODELS_DIR / f"{best_name}.joblib",
        MODELS_DIR / "best_model.joblib",
    )
    return best_name


def run_evaluation():
    """Evaluate all models, save the figures and the comparison table."""
    RESULTS_DIR.mkdir(exist_ok=True)

    X_test, y_test = load_test_set()
    models = load_models()

    results = pd.DataFrame({
        name: compute_metrics(model, X_test, y_test)
        for name, model in models.items()
    }).T
    results.index.name = "Model"

    results.round(4).to_csv(RESULTS_DIR / "evaluation_results.csv")
    plot_confusion_matrices(models, X_test, y_test)
    plot_roc_curves(models, X_test, y_test)

    best_name = save_best_model()

    print("\n===== MODEL COMPARISON (TEST SET) =====")
    print(results.round(3).to_string())
    print("\nBest model:", best_name, "-> saved to models/best_model.joblib")
    print("Figures and table saved in:", RESULTS_DIR.name + "/")

    return results


if __name__ == "__main__":
    run_evaluation()
