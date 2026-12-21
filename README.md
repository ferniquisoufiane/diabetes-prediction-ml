# Diabetes Prediction from BRFSS 2025 Survey Data

Predicting whether a respondent reports having diabetes from raw CDC BRFSS 2025 survey answers, with Logistic Regression, KNN and Decision Tree.

## Project structure

```
├── main.py                 # Training entry point (full pipeline)
├── test.py                 # Prediction on new data
├── requirements.txt
├── data/
│   ├── BRFSS_2025.xlsx     # Raw dataset
│   └── new_samples.csv     # Example new respondents for test.py
├── notebooks/
│   └── data_analysis.ipynb
├── src/
│   ├── data.py             # Data loading
│   ├── preprocessing.py    # Cleaning and preprocessing pipeline
│   ├── train.py            # Training and hyperparameter tuning
│   ├── evaluate.py         # Metrics, confusion matrices, ROC curves
│   └── utils.py
├── models/                 # Saved models (best_model.joblib = selected model)
└── results/                # Evaluation table, figures and analysis
```

## Installation

```bash
git clone https://github.com/ferniquisoufiane/diabetes-prediction-ml.git
cd diabetes-prediction-ml
pip install -r requirements.txt
```

## Train the models

```bash
python main.py
```

This loads the data, preprocesses it, trains and tunes the three models, saves them in `models/`, then evaluates them and saves the results in `results/`.

## Predict on new data

```bash
python test.py
```

This uses `models/best_model.joblib` to predict the respondents in `data/new_samples.csv`. To use another file with the same raw BRFSS columns:

```bash
python test.py --input my_file.csv
```

## Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.775 | 0.351 | 0.714 | 0.471 | 0.793 |
| KNN | 0.690 | 0.242 | 0.571 | 0.340 | 0.704 |
| Decision Tree | 0.625 | 0.236 | 0.750 | 0.359 | 0.718 |

See `results/analysis.md` for the interpretation.
