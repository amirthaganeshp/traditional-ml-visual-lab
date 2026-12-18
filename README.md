# Traditional Machine Learning Visual Lab

Documented taxonomy, segmented Markdown handbooks, pure-Python reference implementations, and an interactive **GitHub Pages Visual Lab** covering **Traditional Machine Learning**: the 5 ML Paradigms, Supervised Regression (`OLS / Ridge L₂ / Lasso L₁`) & Bias-Variance, Classification Boundaries & Confusion Matrix, Ensembles, **Unsupervised Learning (6 interactive real-world applications)**, and Leakage-Free Evaluation.

**Live Interactive Visual Lab:** https://amirthaganeshp.github.io/traditional-ml-visual-lab/

## Modules & Handbooks

| Module | Concepts Covered | Guide / Code |
|---|---|---|
| `00_ml_taxonomy_and_workflow` | 5 ML Paradigms diagram, 23-algorithm classification matrix, OLS vs Ridge (`L₂`) vs Lasso (`L₁`) & Bias-Variance overfitting guide | [README.md](00_ml_taxonomy_and_workflow/README.md) · [01_5_ml_paradigms_and_regression_regularization.md](00_ml_taxonomy_and_workflow/01_5_ml_paradigms_and_regression_regularization.md) |
| `01_unsupervised_learning_playbook` | **Association Rule Mining** (`Apriori`, `FP-Growth`, `Eclat`), **Customer Segmentation** (`RFM + K-Means`), **Anomaly Detection** (Fraud, Cyber, Equipment), **Recommendation Systems**, **Image/Text Clustering**, **Social Network Analysis**, & **PCA Covariance Ellipse** | [README.md](01_unsupervised_learning_playbook/README.md) |
| `src/ml_lab/supervised.py` | OLS / Ridge (`L₂`) Regression, Logistic Regression (GD), k-NN, Gaussian Naive Bayes, Decision Stump (Gini), Bagged Trees | [supervised.py](src/ml_lab/supervised.py) |
| `src/ml_lab/unsupervised.py` | K-Means (+ Silhouette), DBSCAN, 2D PCA, Apriori Association Rules, Z-Score Anomaly Detection, Cosine Collaborative Recommendations, Social Network Communities | [unsupervised.py](src/ml_lab/unsupervised.py) |
| `src/ml_lab/evaluation.py` | Disjoint Train/Val/Test split, K-Fold CV, Confusion Matrix (`TP/FP/TN/FN`), Precision/Recall/F1, ROC-AUC | [evaluation.py](src/ml_lab/evaluation.py) |
| `docs/` | Interactive browser playground for every topic above | [index.html](docs/index.html) |

## Quickstart

```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run ml-lab summary
```
