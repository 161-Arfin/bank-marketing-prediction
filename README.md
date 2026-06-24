# Bank Marketing Campaign Prediction

This project builds a machine learning model to predict whether a bank client will subscribe to a term deposit after a marketing campaign.

The project focuses on a practical ML workflow: data cleaning, exploratory data analysis, leakage handling, preprocessing pipeline, model comparison, cross validation, class imbalance handling, and final model evaluation.

## Dataset

Dataset: Bank Marketing Dataset  
Source: UCI Machine Learning Repository  
File used in this project: `data/bank.csv`

The target column is `y`:

- `yes`: client subscribed to a term deposit
- `no`: client did not subscribe

## Problem

The bank wants to prioritize clients who are more likely to subscribe. This is a binary classification problem with an imbalanced target: most clients do not subscribe, while only a small portion subscribe.

Because of this imbalance, accuracy is not enough. The project focuses on F1 macro and the model performance on the minority class, `yes`.

## Important Note About Data Leakage

The `duration` feature is not used in the final model.

Although `duration` is highly predictive, it represents the length of the last phone call and is only known after the call ends. Since the goal is to prioritize clients before a campaign call, using `duration` would leak future information into the model.

## Approach

1. Load and clean the dataset
2. Perform exploratory data analysis
3. Analyze class imbalance
4. Remove `duration` from final modeling features
5. Build preprocessing pipelines for numerical and categorical features
6. Compare multiple models using 5-fold cross validation
7. Use `f1_macro` to account for class imbalance
8. Evaluate the selected model on the test set
9. Analyze feature importance

## Models Compared

- Logistic Regression
- Logistic Regression with balanced class weight
- Decision Tree
- Decision Tree with balanced class weight
- Random Forest
- Random Forest with balanced class weight

## Final Model

The final model is:

```text
Random Forest Classifier with class_weight="balanced"
```

It was selected because it achieved the best cross-validation score using `f1_macro`.

## Final Test Result

Baseline Logistic Regression:

```text
Accuracy: 88.7%
Recall for yes: 0.15
F1-score for yes: 0.24
```

Final Random Forest Balanced model:

```text
Accuracy: 86.4%
Recall for yes: 0.27
F1-score for yes: 0.31
```

The final model has lower accuracy, but it detects more clients who actually subscribe. This trade-off is more useful for a marketing campaign where the goal is to find more potential subscribers.

## Business Recommendation

The model can help the bank prioritize clients who are more likely to subscribe to a term deposit.

The balanced Random Forest model is more suitable than the baseline if the business goal is to capture more potential subscribers, even if it means contacting more clients who may not subscribe.

## Project Structure

```text
bank-marketing-prediction/
|-- data/
|   `-- bank.csv
|-- notebooks/
|   `-- bank.ipynb
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook notebooks/bank.ipynb
```

Then run all cells from top to bottom.
