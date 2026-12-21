# Results analysis

Test set: 200 respondents, 28 with diabetes (14 %).

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.775 | 0.351 | 0.714 | **0.471** | **0.793** |
| KNN | 0.690 | 0.242 | 0.571 | 0.340 | 0.704 |
| Decision Tree | 0.625 | 0.236 | **0.750** | 0.359 | 0.718 |

## Interpretation

- **Accuracy alone is misleading.** The classes are imbalanced: predicting "no diabetes" for everyone would give 86 % accuracy but find no diabetic. That is why we compare models on F1-score, recall and ROC-AUC.
- **Logistic Regression is the best model.** It has the best F1-score and ROC-AUC, and also had the best cross-validation F1-score during training. It finds 20 of 28 diabetics with 37 false alarms (confusion matrix).
- **Decision Tree** finds the most diabetics (21 / 28) but makes the most false alarms (68), so its precision is the lowest.
- **KNN** is the weakest model (lowest F1 and ROC-AUC). It finds 16 of 28 diabetics.
- **Precision is low for every model.** Most respondents flagged as diabetic are not. This is expected with few positive cases and oversampling, which pushes the models to predict "diabetes" more often.
- **Limitation:** the test set has only 28 diabetics, so the scores can change noticeably with a different split.
