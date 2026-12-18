# 01.3 · Image & Text Clustering, Social Network Analysis & 2D PCA

---

## 1. Image & Text Clustering (Grouping Unlabeled Documents & Photos)

Raw words or pixels cannot go directly into K-Means—first turn them into dense or sparse numeric vectors, then group using **Cosine Similarity**!

```mermaid
flowchart LR
  TXT["Raw Text Docs\n(Tickets, News, Reviews)"] --> TF["TF-IDF or Sentence Embeddings"]
  IMG["Raw Images\n(Product Photos, Scans)"] --> CNN["Pretrained Vision Embeddings\n(ResNet / CLIP vectors)"]
  TF --> CLU["Cosine K-Means / HDBSCAN\nGroup Similar Topics or Visual Styles"]
  CNN --> CLU
```

- **Why Cosine Distance instead of plain Euclidean for text?** A 50-word ticket and a 500-word article on *"Kubernetes pod OOM"* point in the **same vector direction** (small angle $\theta$, high cosine similarity $\approx 1.0$) even though raw Euclidean magnitudes differ wildly.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

docs = [
    "GPU cluster training neural net speed",
    "Docker build cache optimization layers",
    "Kubernetes pod restart memory limit",
    "PyTorch transformer attention loss",
]
X_tfidf = TfidfVectorizer(stop_words="english").fit_transform(docs)
labels = KMeans(n_clusters=2, n_init="auto", random_state=42).fit_predict(X_tfidf)
```

---

## 2. Social Network Analysis (SNA: Communities & Influencers)

**What it does:** Models people, accounts, or servers as **Nodes** and interactions (`follows`, `retweets`, `messages`, `money transfers`) as **Edges** to uncover tightly knit **communities** and **key connectors**.

| Metric / Algorithm | What It Measures | Real-World Use |
|---|---|---|
| **Degree Centrality** | Count of direct connections a node has | Find obvious high-follower broadcasters |
| **Betweenness Centrality** | How often a node lies on the *shortest path* between others | Spot **bridge brokers** connecting separate groups |
| **PageRank / Eigenvector** | Importance based on *who* connects to you | Rank authoritative accounts or web pages |
| **Louvain / Modularity** | Groups nodes that talk **densely inside** and **sparsely outside** | Detect social echo chambers, fraud rings, or team silos |

```python
from ml_lab.unsupervised import social_network_degree_communities

edges = [("Ada", "Grace"), ("Ada", "Alan"), ("Grace", "Alan"), ("Linus", "Ken")]
print(social_network_degree_communities(edges))
# -> top_influencer='Ada', 2 disconnected communities!
```

---

## 3. Geometric PCA & the 2D Covariance Ellipse

**PCA (Principal Component Analysis)** rotates your coordinate axes onto the orthogonal **eigenvectors** of the covariance matrix $\Sigma$:
- **PC1 (Major axis of the 2D covariance ellipse):** Direction of **maximum variance** ($\lambda_1$) across correlated features.
- **PC2 (Minor perpendicular axis):** Remaining orthogonal spread ($\lambda_2$), uncorrelated with PC1 (`Cov(PC1, PC2) = 0`).
- **Explained Variance Ratio:** $\frac{\lambda_1}{\lambda_1 + \lambda_2}$ tells you how much signal survives when compressing 2D (or 100D) down to fewer components!
