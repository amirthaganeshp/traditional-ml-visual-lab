# 01.2 · Anomaly Detection & Recommendation Systems

---

## 1. Anomaly Detection (Fraud, Cybersecurity & Equipment Failure)

**Why unsupervised?** Frauds, zero-day cyber intrusions, and bearing failures are **rare (< 0.5%)** and constantly morph into unseen patterns—so static supervised labels always lag behind attackers.

```mermaid
flowchart LR
  IN["Live Telemetry / Transactions"] --> MODEL{"Detector Family"}
  MODEL --> IF["Isolation Forest\nRandom splits isolate weird points fast (short path)"]
  MODEL --> LOF["Local Outlier Factor (LOF)\nFlags points sparse vs local neighbors"]
  MODEL --> ZS["Z-Score / Elliptic Envelope\nFlags points > τ σ from normal center"]
  IF --> ACT["Block Card / Alert SOC / Schedule Maintenance"]
  LOF --> ACT
  ZS --> ACT
```

| Domain | Typical Anomaly Signal | Preferred Algorithm | Real-World Action |
|---|---|---|---|
| **Credit Card Fraud** | `$4,800` at 3 AM from new country vs `$45` local baseline | **Isolation Forest** + Robust Z-Score | Hold transaction + SMS verification |
| **Cybersecurity** | `400` failed SSH attempts or abnormal `3 AM` data exfiltration | **Local Outlier Factor (LOF)** / One-Class SVM | Rate-limit IP / revoke session token |
| **Equipment Failure** | Bearing vibration + temperature drifting outside normal operating cluster | **PCA Reconstruction Error** / Elliptic Envelope | Trigger predictive maintenance *before* breakdown |

```python
from sklearn.ensemble import IsolationForest
from ml_lab.unsupervised import zscore_anomaly_scores

# 1. Pure-Python centroid distance Z-score check
points = [(1.0, 1.0), (1.2, 0.9), (0.8, 1.1), (12.0, 12.0)]
print(zscore_anomaly_scores(points, threshold=1.5)["anomalies"])  # -> [3]

# 2. Production scikit-learn Isolation Forest (contamination = expected outlier fraction)
iso = IsolationForest(contamination=0.02, random_state=42)
preds = iso.fit_predict(points)  # -1 = Anomaly, +1 = Normal
```

---

## 2. Recommendation Systems (Collaborative, Matrix Factorization & Content-Based)

**What it does:** Predicts which unseen movies, songs, or products a user will enjoy next based on historical behavior or item attributes.

| Approach | How It Works | Strengths | Limitation (Watch-Out) |
|---|---|---|---|
| **User-Based Collaborative Filtering** | Finds users with high **Cosine Similarity** to Alice and weights their unseen ratings | Zero item metadata needed; captures unexpected tastes | Struggles on **cold-start** new users |
| **Item-Based Collaborative Filtering** | Compares item rating columns ("Users who liked Inception also loved Interstellar") | More stable than user similarity; powers Amazon cross-sell | Needs historical clicks/ratings per item |
| **Matrix Factorization (SVD / ALS)** | Decomposes sparse `Users × Items` matrix into compact latent taste vectors ($U \cdot V^T$) | Handles huge sparse catalogs accurately | Harder to explain ("why recommended?") |
| **Content-Based Filtering** | Matches item tags/embeddings (`Sci-Fi + Nolan`) against a user's past liked profile | Solves **new-item cold start** immediately! | Filter bubble (less serendipity) |

```python
from ml_lab.unsupervised import cosine_item_recommendations

ratings = {
    "Alice": {"Sci-Fi": 5.0, "Tech Book": 4.0},
    "Bob": {"Sci-Fi": 5.0, "Tech Book": 4.5, "GPU Guide": 5.0},
    "Carol": {"Romance": 5.0, "Comedy": 4.0},
}
print(cosine_item_recommendations(ratings, target_user="Alice", top_k=2))
# -> [{'item': 'GPU Guide', 'predicted_score': 5.0}]
```
