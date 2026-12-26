# Datheon Machine Learning & Data Science Internship

Projects completed as part of the Datheon ML & Data Science Internship.

## Projects

| Task | Folder | Topic |
|---|---|---|
| Task 1 | [task1_iris_classification](task1_iris_classification) | Iris classification (Logistic Regression, Decision Tree) |
| Task 2 | [task2_housing_regression](task2_housing_regression) | California housing price prediction (OLS, Ridge, Lasso) |

---

## Task 1: Iris Classification

Supervised classification on the Iris dataset using Logistic Regression and Decision Tree.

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

## How to run
    pip install -r requirements.txt
    jupyter notebook task1_iris_classification/notebooks/task1_iris_classification.ipynb
    jupyter notebook task2_housing_regression/notebooks/task2_housing_regression.ipynb