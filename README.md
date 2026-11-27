# AIE322 — E-Commerce Customer Churn Classification (Model A)

**Course:** AIE322 — Advanced Machine Learning (New Mansoura University — Faculty of Computer Science & Engineering)  
**Student:** Mohamed Esmail  
**Notebook:** [`Esmail_Mohamed_AIE322_Ecommerce_Churn.ipynb`](./Esmail_Mohamed_AIE322_Ecommerce_Churn.ipynb)

## Overview

This repository contains a complete, reproducible, leakage-free `scikit-learn` classification pipeline for predicting E-Commerce customer churn (`Churn`: `0` = Retained, `1` = Churned), covering:

1. **Data Cleaning, EDA & Reproducible Splitting:** Dropping `CustomerID`, standardizing synonymous category labels, removing duplicate customer profiles (`557` rows) and extreme `WarehouseToHome > 100` data-entry anomalies (`2` rows), exploratory visualizations, and stratified 80/20 splitting (`random_state=42`).
2. **Preprocessing Pipelines (`ColumnTransformer` & `Pipeline`):** Numerical imputation (`median`) + `MinMaxScaler`, categorical imputation (`most_frequent`) + `OneHotEncoder(handle_unknown="ignore")`, inspection of `.statistics_`, CSR sparse matrix output, and internal `.fit()` execution flow.
3. **Model Complexity, Bias-Variance & Regularization:** Complexity sweep (`max_depth` 1–20), learning curves for underfitting vs. higher-complexity trees, and `LogisticRegression` (`solver="saga"`, `max_iter=2000`) comparing $L_2$ (Ridge), $L_1$ (Lasso), and Elastic Net (`l1_ratio=0.5`).
4. **Ensemble Learning:** Bagging (`bootstrap=True`, `oob_score=True`, `oob_score_=0.9576`) vs. Pasting (`bootstrap=False`), `AdaBoostClassifier`, and `VotingClassifier` (`voting="hard"` vs. `voting="soft"` combining `LogisticRegression`, `RandomForestClassifier`, and `SVC(probability=True)`).

## Repository Contents

- [`Esmail_Mohamed_AIE322_Ecommerce_Churn.ipynb`](./Esmail_Mohamed_AIE322_Ecommerce_Churn.ipynb) — Fully executed Jupyter Notebook with code, plots, outputs, and analytical Markdown answers.
- [`E Commerce Dataset.xlsx`](./E%20Commerce%20Dataset.xlsx) — Source dataset (`5,630` raw rows, `20` columns; sheet `"E Comm"`).
- [`.gitignore`](./.gitignore) — Standard Python/Jupyter ignores.

## Key Test Results (`n = 1,015` test samples)

| Model | Train Acc | Test Acc | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bagging (`bootstrap=True`)** | 1.0000 | **0.9704** | 0.9259 | 0.8929 | **0.9091** | **0.9925** |
| **Pasting (`bootstrap=False`)** | 1.0000 | 0.9655 | 0.8982 | 0.8929 | 0.8955 | 0.9502 |
| **Decision Tree (`max_depth=None`)** | 1.0000 | 0.9586 | 0.8621 | 0.8929 | 0.8772 | 0.9323 |
| **VotingClassifier (`soft`)** | 0.9435 | 0.9163 | 0.9029 | 0.5536 | 0.6863 | 0.9746 |
| **VotingClassifier (`hard`)** | 0.9216 | 0.9143 | 0.9451 | 0.5119 | 0.6641 | — |
| **AdaBoostClassifier** | 0.8962 | 0.8857 | 0.7063 | 0.5298 | 0.6054 | 0.9049 |
| **Decision Tree (`max_depth=6`)** | 0.9147 | 0.8946 | 0.7961 | 0.4881 | 0.6052 | 0.8989 |
| **Logistic Regression (`L1`, `C=1.0`)** | 0.8950 | 0.8897 | 0.7642 | 0.4821 | 0.5912 | 0.8838 |
| **Logistic Regression (`ElasticNet`, `C=1.0`)** | 0.8928 | 0.8877 | 0.7700 | 0.4583 | 0.5746 | 0.8805 |
| **Logistic Regression (`L2`, `C=1.0`)** | 0.8913 | 0.8897 | 0.7979 | 0.4464 | 0.5725 | 0.8775 |
| **Decision Tree (`max_depth=1`)** | 0.8412 | 0.8335 | 0.4977 | 0.6488 | 0.5633 | 0.7595 |

*Bagging Out-of-Bag (`oob_score_`) Accuracy:* **0.9576** (vs. Test Accuracy **0.9704**).

## Running Locally

```bash
pip install numpy pandas scikit-learn scipy matplotlib seaborn openpyxl jupyter
jupyter notebook Esmail_Mohamed_AIE322_Ecommerce_Churn.ipynb
```
