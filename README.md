# CM2604 Machine Learning Coursework: Telco Customer Churn Prediction

Binary classification to predict whether a telecom customer will **churn** (cancel their service), using the public [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset (7,043 customers, 21 attributes).

## Models
- K-Nearest Neighbours
- Logistic Regression
- Random Forest

Each model is evaluated in two experimental settings: **default hyperparameters** and **tuned** (GridSearchCV, 5-fold stratified cross-validation, optimising F1).

## Results (test set)
| Model | F1 (default → tuned) | ROC-AUC (tuned) |
|---|---|---|
| KNN | 0.547 → 0.583 | 0.832 |
| Logistic Regression | 0.597 → 0.626 | 0.835 |
| **Random Forest** | 0.554 → **0.641** | **0.845** |

The tuned Random Forest is the final model. A fairness audit by gender and age group is included in the notebook.

## Contents
| File | Description |
|---|---|
| `CM2604_ML_CW_churn_prediction.ipynb` | Full workflow: EDA, preprocessing, modelling, evaluation, fairness audit |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset |
| `requirements.txt` | Python dependencies |

## How to run
**Google Colab:** open the notebook from this repo and choose *Runtime → Run all*. The dataset loads directly from this repository.

**Locally:**
```bash
pip install -r requirements.txt
jupyter notebook CM2604_ML_CW_churn_prediction.ipynb
```

Results are reproducible with `random_state = 42` (Random Forest scores may differ very slightly between scikit-learn versions).

## Author
Vinuka Liyanage
