# 00.1 · The 5 ML Paradigms, OLS vs Ridge ($L_2$) vs Lasso ($L_1$) & Overfitting

## 1. Visual Decision Map: Which ML Paradigm Fits Your Problem?

```mermaid
flowchart TD
  Q{"Do you have target labels y?"}
  Q -- "Yes: every row has (X, y)" --> SUP["1. Supervised Learning\nPredict numbers (Regression) or classes"]
  Q -- "Only 1-10% labeled + huge raw X" --> SEMI["4. Semi-Supervised Learning\nPseudo-labeling & Label Propagation"]
  Q -- "No labels y at all" --> Q2{"Sequential actions w/ delayed rewards?"}
  Q2 -- "Yes (Game, Bandits, Robotics)" --> RL["3. Reinforcement Learning\nMaximize cumulative reward rₜ"]
  Q2 -- "No: raw static X" --> Q3{"Pretraining embeddings vs finding groups?"}
  Q3 -- "Group / Flag / Compress now" --> UNSUP["2. Unsupervised Learning\nClusters, Rules, Anomalies, Recs, PCA"]
  Q3 -- "Massive unlabeled text/images" --> SELF["5. Self-Supervised Learning\nMasked tokens / Contrastive views"]
```

---

## 2. OLS vs Ridge ($L_2$) vs Lasso ($L_1$) & The Overfitting Curve

| Method | Loss Function | Effect on Weights $w_j$ | When to Choose |
|---|---|---|---|
| **OLS (Linear Regression)** | $\sum (y_i - \hat{y}_i)^2$ | Unconstrained weights; can explode on correlated or high-degree features | Clean low-dimensional baselines (`p ≪ n`) |
| **Ridge ($L_2$)** | $\text{MSE} + \lambda \sum w_j^2$ | Shrinks *all* correlated weights smoothly toward zero (never hits exact `0`) | Multicollinear features where every predictor carries signal |
| **Lasso ($L_1$)** | $\text{MSE} + \lambda \sum \|w_j\|$ | Forces weak/noisy weights to **exact zero** (built-in feature selection!) | Wide datasets where only a subset of features matter |
| **Elastic Net** | $\text{MSE} + \lambda_1 \|w\|_1 + \lambda_2 \|w\|_2^2$ | Combines sparse feature selection ($L_1$) + group stability ($L_2$) | Correlated groups of wide features (`genomics`, `TF-IDF`) |

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Always scale features before L1/L2 penalties!
ridge_pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
lasso_pipe = make_pipeline(StandardScaler(), Lasso(alpha=0.1))
enet_pipe = make_pipeline(StandardScaler(), ElasticNet(alpha=0.2, l1_ratio=0.5))
```

### Reading the Bias–Variance (Overfitting) Curve
- **Underfitting (High Bias, e.g., Degree = 1):** Both **Train error** and **Val error** stay high because the model is too simple to bend with the signal.
- **Balanced Sweet Spot:** **Val error reaches its minimum**—the model captures real pattern without chasing noise.
- **Overfitting (High Variance, e.g., high polynomial degree with $\lambda = 0$):** **Train error drops near zero**, while **Val error spikes upward**. Increase **$\lambda$** (Ridge/Lasso) or reduce complexity to restore generalization!
