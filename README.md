# Traditional Machine Learning Visual Lab

Documented taxonomy, pure-Python implementations, and an interactive visual playground covering **Traditional Machine Learning**: Supervised Regression, Supervised Classification, Tree Ensembles, Unsupervised Clustering & PCA, and Evaluation Metrics.

**Live Interactive Visual Lab:** https://amirthaganeshp.github.io/traditional-ml-visual-lab/

## Modules

| Module | Concepts Covered | Code / Guide |
|---|---|---|
| `00_ml_taxonomy_and_workflow` | Visual classification of all 5 ML types (Supervised, Unsupervised, Reinforcement, Semi-Supervised, Self-Supervised), 17 algorithms, examples & when-to-use guide | [README.md](00_ml_taxonomy_and_workflow/README.md) |
| `01_supervised_ml` | OLS/Ridge (`L₂`) Regression, Logistic Regression (GD), k-NN, Gaussian Naive Bayes, Decision Stump (Gini), Bagged Trees | [supervised.py](src/ml_lab/supervised.py) |
| `02_unsupervised_ml` | K-Means + Silhouette Score, DBSCAN (core/border/noise), 2D PCA principal direction & variance explained | [unsupervised.py](src/ml_lab/unsupervised.py) |
| `03_model_evaluation` | Disjoint Train/Val/Test split, K-Fold CV, Confusion Matrix (`TP/FP/TN/FN`), Precision/Recall/F1, ROC-AUC | [evaluation.py](src/ml_lab/evaluation.py) |
| `docs/` | Interactive browser visualizer: Documented Algorithm Taxonomy Classifier, Polynomial + Ridge Bias-Variance Lab, Classifier Boundary + Confusion Matrix, Bagging vs Boosting, K-Means/DBSCAN/PCA, and ROC/K-Fold CV | [index.html](docs/index.html) |

## Quickstart

```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run ml-lab summary
```
