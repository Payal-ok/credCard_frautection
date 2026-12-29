# Credit Card Fraud Detection

A machine learning model that flags fraudulent card payments and explains why.

## Problem
Fraud is very rare (473 of 283,726 payments, 0.167%), so accuracy is misleading. This project measures precision, recall and PR-AUC instead.

## Dataset

[Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) Detection, published on Kaggle by the Machine Learning Group of ULB (Université Libre de Bruxelles).

It has 284,807 transactions made by European cardholders in September 2013. The file is not included in this repository because it is larger than GitHub's 100 MB limit.

## Approach
- Removed duplicate rows
- Split the data 60/20/20 (train, validation, test), keeping the fraud share equal
- Compared logistic regression and XGBoost, giving extra weight to fraud
- Chose the cutoff with the best F1 score on validation data
- Explained predictions with SHAP

## Results
| Model | Validation PR-AUC |
|---|---|
| Logistic regression | 0.692 |
| XGBoost | **0.778** |

XGBoost on the test set (56,746 payments, 95 frauds):

- Precision: 96.1%
- Recall: 77.9%
- PR-AUC: 0.830
- 74 frauds caught, 21 missed, 3 false alarms

## Explanations
Which features matter most:

![SHAP summary](shap_summary.png)

Why one payment was flagged:

![SHAP for one payment](shap_one_payment.png)

## How to run
1. Download the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and put `creditcard.csv` in this folder.
2. Install the libraries: `pip install -r requirements.txt`
3. Train the model: `python train.py`
4. Create the explanation plots: `python explain.py`

## Limitations
- Features V1 to V28 are anonymised, so their meaning is unknown.
- The split is random, not by time, so real-world performance may be lower.
- The data is from European cardholders over two days in 2013.
- Model scores are not true probabilities.
