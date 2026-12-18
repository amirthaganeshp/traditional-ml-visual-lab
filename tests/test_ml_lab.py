"""Unit tests covering Supervised, Unsupervised & Evaluation components of Traditional ML."""

from __future__ import annotations

from ml_lab.cli import main
from ml_lab.evaluation import (
    confusion_matrix_metrics,
    kfold_indices,
    roc_auc_curve,
    train_val_test_split,
)
from ml_lab.supervised import (
    DecisionStumpClassifier,
    GaussianNaiveBayes,
    KNNClassifier,
    LogisticRegressionGD,
    bagged_stumps_predict,
    fit_ridge_1d,
    gini_impurity,
)
from ml_lab.unsupervised import (
    apriori_association_rules,
    cosine_item_recommendations,
    dbscan,
    kmeans,
    pca_2d,
    silhouette_score,
    social_network_degree_communities,
    zscore_anomaly_scores,
)


def test_supervised_regression_classification_and_ensemble() -> None:
    ols = fit_ridge_1d([1.0, 2.0, 3.0, 4.0], [3.0, 5.0, 7.0, 9.0], alpha=0.0)
    assert round(ols["slope"], 4) == 2.0
    assert round(ols["intercept"], 4) == 1.0
    assert ols["r2"] == 1.0

    ridge = fit_ridge_1d([1.0, 2.0, 3.0, 4.0], [3.0, 5.0, 7.0, 9.0], alpha=5.0)
    assert ridge["slope"] < ols["slope"]

    X = [[0.5, 0.8], [1.0, 1.1], [1.3, 0.9], [4.2, 4.5], [4.8, 4.9], [5.1, 4.4]]
    y = [0, 0, 0, 1, 1, 1]

    logreg = LogisticRegressionGD().fit(X, y)
    assert logreg.predict(X) == y
    assert KNNClassifier(k=3).fit(X, y).predict(X) == y
    assert GaussianNaiveBayes().fit(X, y).predict(X) == y

    assert round(gini_impurity([0, 0, 1, 1]), 4) == 0.5
    assert DecisionStumpClassifier().fit(X, y).predict(X) == y
    assert bagged_stumps_predict(X, y, X, n_estimators=5)["predictions"] == y


def test_unsupervised_kmeans_dbscan_and_pca() -> None:
    pts = [(0.5, 0.8), (0.8, 1.0), (1.1, 0.7), (5.0, 5.2), (5.3, 4.9), (5.2, 5.4)]
    km = kmeans(pts, k=2)
    assert len(km["centroids"]) == 2
    assert km["silhouette"] > 0.7
    assert silhouette_score(pts, km["labels"]) == km["silhouette"]

    db_pts = [*pts, (14.0, 14.0)]
    db = dbscan(db_pts, eps=1.0, min_samples=2)
    assert db["n_clusters"] == 2
    assert db["noise_count"] == 1

    pca = pca_2d([(float(i), float(2 * i)) for i in range(6)])
    assert round(pca["explained_ratio_pc1"], 4) == 1.0
    assert len(pca["scores"]) == 6


def test_evaluation_splits_kfold_cm_and_roc() -> None:
    splits = train_val_test_split(20, train_frac=0.6, val_frac=0.2, seed=7)
    all_idx = sorted(splits["train"] + splits["val"] + splits["test"])
    assert all_idx == list(range(20))

    folds = kfold_indices(15, k=5)
    assert len(folds) == 5
    assert sum(len(val) for _, val in folds) == 15

    cm = confusion_matrix_metrics([1, 1, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0])
    assert cm["tp"] == 2 and cm["fp"] == 1 and cm["tn"] == 2 and cm["fn"] == 1
    assert cm["accuracy"] == round(4 / 6, 4)

    roc = roc_auc_curve([0, 0, 1, 1], [0.1, 0.35, 0.75, 0.9])
    assert roc["auc"] == 1.0
    assert main(["summary"]) == 0


def test_unsupervised_applications_rules_anomalies_recs_and_sna() -> None:
    txs = [
        ["Bread", "Milk", "Butter"],
        ["Bread", "Milk"],
        ["Bread", "Butter"],
        ["Coffee", "Sugar"],
        ["Bread", "Milk", "Coffee"],
    ]
    rules = apriori_association_rules(txs, min_support=0.4, min_confidence=0.6)
    assert any(r["antecedent"] == "Milk" and r["consequent"] == "Bread" for r in rules)

    pts = [(1.0, 1.0), (1.2, 0.9), (0.8, 1.1), (1.1, 1.2), (12.0, 12.0)]
    anom = zscore_anomaly_scores(pts, threshold=1.5)
    assert 4 in anom["anomalies"]

    ratings = {
        "Alice": {"Sci-Fi": 5.0, "Tech Book": 4.0},
        "Bob": {"Sci-Fi": 5.0, "Tech Book": 4.5, "GPU Guide": 5.0},
        "Carol": {"Romance": 5.0, "Comedy": 4.0},
    }
    recs = cosine_item_recommendations(ratings, "Alice", top_k=1)
    assert recs and recs[0]["item"] == "GPU Guide"

    sna = social_network_degree_communities(
        [("Ada", "Grace"), ("Ada", "Alan"), ("Grace", "Alan"), ("Linus", "Ken")]
    )
    assert sna["top_influencer"] == "Ada"
    assert len(sna["communities"]) == 2
