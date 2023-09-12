"""CLI entrypoint printing Traditional ML model taxonomy and benchmark metrics."""

from __future__ import annotations

import argparse
import json

from ml_lab.evaluation import confusion_matrix_metrics, kfold_indices, roc_auc_curve
from ml_lab.supervised import (
    DecisionStumpClassifier,
    GaussianNaiveBayes,
    KNNClassifier,
    LogisticRegressionGD,
    bagged_stumps_predict,
    fit_ridge_1d,
)
from ml_lab.unsupervised import dbscan, kmeans, pca_2d


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml-lab")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("summary", help="Print sample Traditional ML fit & clustering summaries.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "summary":
        ridge = fit_ridge_1d([1.0, 2.0, 3.0, 4.0, 5.0], [2.1, 3.9, 6.2, 7.8, 10.1], alpha=0.5)
        X = [[0.5, 0.8], [1.0, 1.1], [1.3, 0.9], [4.2, 4.5], [4.8, 4.9], [5.1, 4.4]]
        y = [0, 0, 0, 1, 1, 1]
        logreg = LogisticRegressionGD().fit(X, y)
        probs = logreg.predict_proba(X)
        cm = confusion_matrix_metrics(y, logreg.predict(X))
        roc = roc_auc_curve(y, probs)
        knn_preds = KNNClassifier(k=3).fit(X, y).predict(X)
        nb_preds = GaussianNaiveBayes().fit(X, y).predict(X)
        stump_preds = DecisionStumpClassifier().fit(X, y).predict(X)
        bag = bagged_stumps_predict(X, y, X, n_estimators=5)

        pts = [(0.5, 0.8), (0.8, 1.0), (1.1, 0.7), (5.0, 5.2), (5.3, 4.9), (9.0, 1.0)]
        km = kmeans(pts[:5], k=2)
        db = dbscan(pts, eps=1.0, min_samples=2)
        pca = pca_2d([(float(i), float(2 * i + (i % 2))) for i in range(6)])
        print(
            json.dumps(
                {
                    "ridge": ridge,
                    "logreg_cm": cm,
                    "roc_auc": roc["auc"],
                    "knn_match": knn_preds == y,
                    "nb_match": nb_preds == y,
                    "stump_match": stump_preds == y,
                    "bagging_match": bag["predictions"] == y,
                    "kmeans_silhouette": round(km["silhouette"], 3),
                    "dbscan_noise": db["noise_count"],
                    "pca_pc1_var": round(pca["explained_ratio_pc1"], 3),
                    "kfold_count": len(kfold_indices(10, 5)),
                },
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
