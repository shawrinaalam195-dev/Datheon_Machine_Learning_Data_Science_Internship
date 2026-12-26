# Datheon Machine Learning & Data Science Internship

Three machine learning projects completed as part of the Datheon ML & Data Science Internship, covering classification, regression and imbalanced-class prediction.

## Projects

| Task | Folder | Topic |
|---|---|---|
| Task 1 | [task1_iris_classification](task1_iris_classification) | Iris classification (Logistic Regression, Decision Tree) |
| Task 2 | [task2_housing_regression](task2_housing_regression) | California housing price prediction (OLS, Ridge, Lasso) |
| Task 3 | [task3_churn_prediction](task3_churn_prediction) | Customer churn prediction (Random Forest, XGBoost) |

## Repository Structure
    task1_iris_classification/    data, images, notebooks
    task2_housing_regression/     data, images, notebooks
    task3_churn_prediction/       data, images, notebooks
    requirements.txt
    README.md

---

## Task 1: Iris Classification

Supervised classification on the Iris dataset. Features were scaled with StandardScaler, the data was split 80/20 (stratified), and Logistic Regression and Decision Tree models were compared.

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.93 |
| Decision Tree | 0.97 |

![Pairplot](task1_iris_classification/images/pairplot.png)
![Confusion Matrix](task1_iris_classification/images/confusion_matrix.png)
![Decision Boundary](task1_iris_classification/images/decision_boundary.png)

---

## Task 2: Housing Price Prediction (Ridge & Lasso)

Compared OLS, Ridge (L2) and Lasso (L1) regression on the California Housing dataset. Missing values were imputed with the median, `ocean_proximity` was one-hot encoded, interaction features were engineered, and alpha for Ridge and Lasso was tuned with GridSearchCV (5-fold).

| Model | RMSE | MAE | R2 |
|---|---|---|---|
| OLS | 72977.495 | 51116.283 | 0.594 |
| Ridge (alpha=10) | 72929.199 | 51095.909 | 0.594 |
| Lasso (alpha=100) | 72742.445 | 50999.661 | 0.596 |

Lasso performed slightly better than OLS and Ridge on this test split.

![Correlation](task2_housing_regression/images/task2_correlation_heatmap.png)
![Predicted vs Actual](task2_housing_regression/images/task2_predicted_vs_actual.png)
![Residuals](task2_housing_regression/images/task2_residuals.png)
![Coefficients](task2_housing_regression/images/task2_coefficients.png)

---

## Task 3: Customer Churn Prediction (Random Forest & XGBoost)

Predicted telecom customer churn on the Telco Customer Churn dataset. Categorical features were encoded with OneHotEncoder, TotalCharges was converted to numeric, and the class imbalance (about 27% churn) was handled with SMOTE inside an imbalanced-learn pipeline, so oversampling is applied to training data only. Models were validated with 5-fold stratified cross-validation and evaluated on a held-out 20% test set.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.768 | 0.550 | 0.695 | 0.614 | 0.837 |
| XGBoost | 0.778 | 0.577 | 0.612 | 0.594 | 0.839 |

Both models exceeded the target ROC-AUC of 0.80.

![Class Distribution](task3_churn_prediction/images/task3_class_distribution.png)
![Churn by Contract](task3_churn_prediction/images/task3_churn_by_contract.png)
![ROC Curve](task3_churn_prediction/images/task3_roc_curve.png)
![Confusion Matrix](task3_churn_prediction/images/task3_confusion_matrix.png)
![Feature Importance](task3_churn_prediction/images/task3_feature_importance.png)

---

## How to run
    pip install -r requirements.txt
    jupyter notebook task1_iris_classification/notebooks/task1_iris_classification.ipynb
    jupyter notebook task2_housing_regression/notebooks/task2_housing_regression.ipynb
    jupyter notebook task3_churn_prediction/notebooks/task3_churn_prediction.ipynb

## Tools
Python, Pandas, NumPy, Scikit-Learn, XGBoost, imbalanced-learn, Seaborn, Matplotlib