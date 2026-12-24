# Task 1: Iris Classification (Datheon ML & Data Science Internship)

## Objective
Supervised classification on the Iris dataset using Logistic Regression and Decision Tree.

## What I did
1. Loaded and explored the dataset (Pandas)
2. Pairplot visualization (Seaborn)
3. Feature scaling with StandardScaler
4. 80/20 train/test split
5. Trained Logistic Regression and Decision Tree
6. Evaluated: accuracy, precision, recall, F1-score
7. Confusion matrix heatmap and decision boundary plots

## Results
| Model | Accuracy |
|---|---|
| Logistic Regression | 0.93 |
| Decision Tree | 0.97 |

## Visuals
![Pairplot](images/pairplot.png)
![Confusion Matrix](images/confusion_matrix.png)
![Decision Boundary](images/decision_boundary.png)

## How to run
    pip install -r requirements.txt
    jupyter notebook notebooks/task1_iris_classification.ipynb