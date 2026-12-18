# 01 · Unsupervised Learning Playbook

Unsupervised Learning discovers structure directly from **unlabeled data $X$** (no ground-truth `y` needed). Every major real-world unsupervised application maps cleanly into three practical handbooks below:

| Guide | Core Problem & Algorithms | Real-World Applications |
|---|---|---|
| [01_association_rules_and_customer_segmentation.md](01_association_rules_and_customer_segmentation.md) | **Association Rule Mining** (`Apriori`, `FP-Growth`, `Eclat`) & **Customer Segmentation** (`RFM + K-Means`, `Hierarchical`, `Silhouette`) | Market basket cross-sell rules, VIP vs At-Risk marketing tiers |
| [02_anomaly_detection_and_recommendations.md](02_anomaly_detection_and_recommendations.md) | **Anomaly Detection** (`Isolation Forest`, `LOF`, `Z-Score`, `One-Class SVM`) & **Recommendation Systems** (`Collaborative Filtering`, `SVD`, `Content-Based`) | Credit-card fraud alerts, server DDoS spikes, equipment failure, movie/product recommendations |
| [03_text_image_clustering_and_social_networks.md](03_text_image_clustering_and_social_networks.md) | **Image & Text Clustering** (`TF-IDF + Cosine K-Means`), **Social Network Analysis** (`Louvain Communities`, `Degree / Betweenness / PageRank`), & **2D Covariance Ellipse + PCA** | Topic & photo album grouping, social influencer & community detection, dimensionality reduction |

See [src/ml_lab/unsupervised.py](../src/ml_lab/unsupervised.py) for clean pure-Python implementations tested by `pytest`.
