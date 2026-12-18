# 01.1 · Association Rule Mining & Customer Segmentation

---

## 1. Association Rule Mining (Market Basket "If-Then" Discovery)

**What it does:** Scans large transaction logs (shopping carts, clickstreams, medical prescriptions) to discover strong **co-occurrence rules**:
> **Rule:** `{Bread, Milk} ──▶ {Butter}` ("If a customer buys Bread and Milk, how much more likely are they to buy Butter?")

### The 3 Core Metrics
1. **Support (`Support(A ∪ B)`):** Fraction of *all* baskets containing both $A$ and $B$. Filters out rare coincidences.
2. **Confidence (`P(B | A)`):** Among baskets containing $A$, what fraction also contain $B$? (`Support(A ∪ B) / Support(A)`).
3. **Lift (`Confidence(A → B) / Support(B)`):** True surprise factor!
   - **Lift > 1.0:** Positive association (items genuinely boost each other!).
   - **Lift = 1.0:** Independent (pure coincidence).
   - **Lift < 1.0:** Substitutes (buying A makes B *less* likely).

### Comparing the 3 Major Algorithms (`Apriori` vs `FP-Growth` vs `Eclat`)

```mermaid
flowchart LR
  TX["Transaction Log"] --> AP["Apriori\nLevel-by-level candidate generation\n(Many DB scans; simple baseline)"]
  TX --> FP["FP-Growth\nCompresses baskets into FP-Tree\n(Only 2 DB scans; fastest at scale)"]
  TX --> EC["Eclat\nVertical {Item: Basket IDs} format\n(Fast set intersections in RAM)"]
```

| Algorithm | Data Layout | Speed & Memory | Best When |
|---|---|---|---|
| **Apriori** | Horizontal (`Basket → Items`) | Slowest on wide catalogs (generates huge candidate sets + scans DB repeatedly) | Small teaching datasets / simple interpretability |
| **FP-Growth** | Prefix tree (`FP-Tree`) | **Fastest & most scalable** (`2` scans total, zero candidate generation) | Real retail & e-commerce scale (millions of carts) |
| **Eclat** | Vertical (`Item → Set of TIDs`) | Very fast depth-first TID intersections; TID lists grow in RAM | Dense transaction logs that fit comfortably in memory |

```python
from ml_lab.unsupervised import apriori_association_rules

baskets = [
    ["Bread", "Milk", "Butter"],
    ["Bread", "Milk"],
    ["Bread", "Butter"],
    ["Coffee", "Sugar"],
    ["Bread", "Milk", "Coffee"],
]
for rule in apriori_association_rules(baskets, min_support=0.4, min_confidence=0.6):
    print(f"{rule['antecedent']} -> {rule['consequent']} | sup={rule['support']} conf={rule['confidence']} lift={rule['lift']}")
```

---

## 2. Customer Segmentation (RFM + K-Means & Hierarchical Clustering)

**Why we need it:** Sending one generic coupon to every shopper wastes discount budget. Clustering segments buyers by **demographics** and **RFM purchasing behavior**:
- **Recency (R):** Days since last order
- **Frequency (F):** Orders per year
- **Monetary (M):** Total annual spend

### Workflow: From Raw Orders to Targeted Marketing

```mermaid
flowchart LR
  RAW["Order History\n(User, Date, Amount)"] --> RFM["Scale RFM Features\nStandardScaler((x - μ)/σ)"]
  RFM --> KM["K-Means / Hierarchical\nChoose k via Elbow + Silhouette"]
  KM --> S1["VIP Champions\nEarly Access / Loyalty"]
  KM --> S2["Loyal Regulars\nBundle Cross-Sells"]
  KM --> S3["At-Risk / Lapsing\nWin-Back Discounts"]
```

```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# X_rfm columns: [recency_days, frequency, annual_spend]
X_scaled = StandardScaler().fit_transform(X_rfm)
km = KMeans(n_clusters=3, n_init="auto", random_state=42).fit(X_scaled)
print("Cluster Quality (Silhouette):", round(silhouette_score(X_scaled, km.labels_), 3))
```
> **Rule of thumb:** Always standardize (`StandardScaler`) before K-Means! Otherwise `$1,000` spend completely overwhelms `3` orders/year in Euclidean distance.
