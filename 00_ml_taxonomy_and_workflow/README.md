# 00 · Traditional Machine Learning Taxonomy, Explanations & Workflow

## 1. Documented Classification of Traditional ML Algorithms

Every classical Machine Learning algorithm fits into **Supervised**, **Unsupervised**, or **Evaluation / Model Selection**:

| Family | Algorithm | Mathematical Mechanism | Key Hyperparameters | Strengths | Watch-Outs / Failure Modes | Typical Use Case |
|---|---|---|---|---|---|---|
| **Supervised · Regression** | **Linear Regression (OLS)** | Minimize `Σ(yᵢ − wᵀxᵢ − b)²` | None (or Polynomial degree) | Fast, closed-form, interpretable weights | Sensitive to outliers & collinearity | Housing price baseline |
| **Supervised · Regression** | **Ridge (`L₂`) / Lasso (`L₁`) / ElasticNet** | Add `λΣwⱼ²` (`L₂`) or `λΣ|wⱼ|` (`L₁`) penalty | Regularization strength `λ` | Prevents overfitting; `L₁` zeros weak features | Requires feature standardization | Wide tabular regression |
| **Supervised · Classification** | **Logistic Regression** | Sigmoid `σ(wᵀx + b)` minimizing log-loss | `C` / `λ`, threshold `τ` | Well-calibrated probabilities, fast | Linear decision boundary only | Churn, spam, credit default |
| **Supervised · Classification** | **k-Nearest Neighbors (k-NN)** | Majority vote / avg of `k` closest points | `k`, distance metric (`L₂`/`L₁`) | Non-linear, zero training cost | Slow inference at scale; curse of dimensionality | Similarity search, baseline |
| **Supervised · Classification** | **Gaussian Naive Bayes** | `P(y|x) ∝ P(y) Π P(xⱼ|y)` | Variance smoothing | Very fast, handles high-dim sparse text | Assumes conditional independence | Spam filtering, NLP baseline |
| **Supervised · Classification** | **Support Vector Machine (SVM)** | Maximize margin `2/‖w‖` (+ RBF kernel trick) | Margin `C`, kernel `γ` | Strong generalization in high dims | Slow on `n > 100k`; uncalibrated probs | Text & bioinformatics margins |
| **Supervised · Classification/Reg** | **Decision Tree (CART)** | Recursive greedy splits minimizing Gini/Entropy or MSE | `max_depth`, `min_samples_leaf` | Interpretable rules, handles mixed types | High variance; easily overfits noise | Rule extraction, non-linear splits |
| **Supervised · Ensemble (Bagging)** | **Random Forest** | Average `B` bootstrap trees with feature subsampling | `n_estimators`, `max_features` | Drastically lowers variance; robust defaults | Large memory footprint | General tabular benchmark |
| **Supervised · Ensemble (Boosting)** | **Gradient Boosting (GBM)** | Sequentially fit shallow trees on pseudo-residuals | `learning_rate`, `n_estimators`, `depth` | Highest accuracy on structured tabular data | Can overfit noisy labels without early stop | Pricing, fraud, Kaggle tabular |
| **Unsupervised · Partition** | **K-Means Clustering** | Alternate assign nearest centroid & update cluster means | `k` (Elbow + Silhouette) | Fast `O(n·k·iter)`, crisp spherical clusters | Assumes convex equal-size clusters; scale-sensitive | Customer segmentation |
| **Unsupervised · Density** | **DBSCAN** | Expand dense neighborhoods (`≥ min_pts` within `ε`) | `eps (ε)`, `min_samples` | Discovers arbitrary shapes + labels Noise (`-1`) | Struggles with varying cluster densities | Geo anomalies, spatial bursts |
| **Unsupervised · Hierarchy** | **Agglomerative Clustering** | Bottom-up merging by single/complete/Ward linkage | `n_clusters`, `linkage` | Produces full Dendrogram hierarchy | `O(n²)`–`O(n³)` memory & time | Taxonomy discovery |
| **Unsupervised · Dim. Reduction** | **PCA (Principal Components)** | Orthogonal directions maximizing captured variance | `n_components` | Decorrelates features, compresses & denoise data | Linear projections only; requires scaling | Visualization, compression |
| **Unsupervised · Anomaly** | **Isolation Forest / Z-Score** | Shorter random split path = easier-to-isolate anomaly | `contamination` | Linear scaling without labeled anomalies | Must tune threshold cleanly | Fraud/sensor anomaly flags |

---

## 2. Leakage-Free Traditional ML Workflow

1. **Schema & Integrity Check:** Inspect missingness, duplicates, target availability, and leaky post-outcome columns.
2. **Split First (`Train / Val / Test`):** Always split (or chronological split for time series) **before** scaling, imputing, or target encoding.
3. **Fit Preprocessors Only on Train:** Fit standard scalers (`(x - μ)/σ`), ordinal/one-hot encoders, and imputers on `Train`, then `.transform()` `Val` and `Test`.
4. **Baseline First:** Compare every complex ensemble against a naive baseline + Linear/Logistic Regression using identical splits & `k`-fold CV.
5. **Align Metrics with Business Cost:**
   - Regression: `MAE`, `RMSE`, `R²` + residual inspection.
   - Classification: **Confusion Matrix** (`TP, FP, TN, FN`), Precision, Recall, `F1`, and **ROC-AUC / PR-AUC**.
6. **Diagnose Fit:** High train error + high val error = **Underfitting (High Bias)** → add polynomial features or depth. Low train error + high val error = **Overfitting (High Variance)** → add `L₁`/`L₂` penalty, prune depth, or ensemble.
