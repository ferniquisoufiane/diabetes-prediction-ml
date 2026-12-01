
from pathlib import Path

import joblib
import pandas as pd

from .data import load_data
from .preprocessing import (
    prepare_data,
    split_data,
    build_model_pipeline,
    clean_data,
    FEATURES
)
from .utils import display_class_distribution

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import FunctionTransformer

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


RANDOM_STATE = 42

MODELS_DIR = (
    Path(__file__).resolve().parent.parent
    / "models"
)


def main():

    # 1. Load and prepare dataset
    df = load_data()
    X, y = prepare_data(df)

    # 2. Stratified Train/Test Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("===== DATASET INFORMATION =====")
    print("Total samples:", len(X))
    print("Training set:", X_train.shape)
    print("Testing set:", X_test.shape)

    print("\nTraining distribution:")
    print(display_class_distribution(y_train))

    print("\nTesting distribution:")
    print(display_class_distribution(y_test))

    # 3. Define models and hyperparameters
    models = {
        "logistic_regression": (
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            ),
            {
                "model__C": [0.01, 0.1, 1, 10, 100]
            }
        ),

        "knn": (
            KNeighborsClassifier(),
            {
                "model__n_neighbors": [3, 5, 7, 9, 11, 15],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"]
            }
        ),

        "decision_tree": (
            DecisionTreeClassifier(
                random_state=RANDOM_STATE
            ),
            {
                "model__max_depth": [3, 5, 7, 10, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 5],
                "model__criterion": ["gini", "entropy"]
            }
        )
    }

    # 4. Stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Create models directory
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    # 5. Optimize and train each model
    for name, (model, params) in models.items():

        print(f"\n===== TRAINING {name.upper()} =====")

        pipeline = build_model_pipeline(model)

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=params,
            scoring="f1",
            cv=cv,
            n_jobs=1,
            verbose=1,
            refit=True,
            error_score="raise"
        )

        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_

        print("Best parameters:")
        print(grid_search.best_params_)

        print("Best CV F1-score:",
              round(grid_search.best_score_, 4))

        # 6. Evaluate on the test set
        y_pred = best_model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))

        # 7. Include raw-data cleaning for prediction
        best_model.steps.insert(
            0,
            ("cleaning", FunctionTransformer(
                clean_data,
                validate=False
            ))
        )

        # Verify predictions from raw survey features
        raw_test = df.loc[X_test.index, FEATURES]

        assert (
            best_model.predict(raw_test) == y_pred
        ).all()

        # 8. Save complete trained pipeline
        model_path = MODELS_DIR / f"{name}.joblib"

        joblib.dump(best_model, model_path)

        # Verify saved model can be loaded
        loaded_model = joblib.load(model_path)

        assert (
            loaded_model.predict(raw_test) == y_pred
        ).all()

        print("Model saved to:", model_path)

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "CV F1-score": grid_search.best_score_,
            "Best Parameters": str(
                grid_search.best_params_
            )
        })

    # 9. Save model comparison
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        MODELS_DIR / "model_results.csv",
        index=False
    )

    print("\n===== FINAL MODEL COMPARISON =====")
    print(results_df.round(4).to_string(index=False))

    best = results_df.loc[
        results_df["CV F1-score"].idxmax()
    ]

    print("\nBest model based on cross-validation:")
    print(best["Model"])

    print("\nAll models trained and saved successfully!")


if __name__ == "__main__":
    main()
