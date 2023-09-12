"""Supervised ML models: Linear/Ridge Regression, Logistic Regression, k-NN, Naive Bayes & Tree."""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any


def fit_ridge_1d(
    xs: list[float],
    ys: list[float],
    alpha: float = 0.0,
) -> dict[str, float]:
    """Closed-form 1D Ridge regression minimizing sum(r^2) + alpha * w1^2."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    slope = sxy / (sxx + alpha) if (sxx + alpha) > 0 else 0.0
    intercept = my - slope * mx
    preds = [intercept + slope * x for x in xs]
    mse = sum((y - yh) ** 2 for y, yh in zip(ys, preds, strict=True)) / n
    tss = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - (mse * n / tss) if tss > 0 else 1.0
    return {"intercept": intercept, "slope": slope, "mse": mse, "r2": r2}


class LogisticRegressionGD:
    """Binary Logistic Regression trained via gradient descent with L2 regularization."""

    def __init__(self, lr: float = 0.15, epochs: int = 400, l2: float = 0.01) -> None:
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.weights: list[float] = []
        self.bias = 0.0

    @staticmethod
    def _sigmoid(z: float) -> float:
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def fit(self, X: list[list[float]], y: list[int]) -> LogisticRegressionGD:
        n, d = len(X), len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        for _ in range(self.epochs):
            dw = [0.0] * d
            db = 0.0
            for xi, yi in zip(X, y, strict=True):
                z = self.bias + sum(w * x for w, x in zip(self.weights, xi, strict=True))
                err = self._sigmoid(z) - yi
                db += err
                for j in range(d):
                    dw[j] += err * xi[j]
            self.bias -= self.lr * (db / n)
            for j in range(d):
                self.weights[j] -= self.lr * (dw[j] / n + self.l2 * self.weights[j])
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [
            self._sigmoid(self.bias + sum(w * x for w, x in zip(self.weights, xi, strict=True)))
            for xi in X
        ]

    def predict(self, X: list[list[float]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


class KNNClassifier:
    """k-Nearest Neighbors classifier using Euclidean distance."""

    def __init__(self, k: int = 3) -> None:
        self.k = k
        self._X: list[list[float]] = []
        self._y: list[int] = []

    def fit(self, X: list[list[float]], y: list[int]) -> KNNClassifier:
        self._X = [list(row) for row in X]
        self._y = list(y)
        return self

    def predict(self, X: list[list[float]]) -> list[int]:
        out: list[int] = []
        for q in X:
            dists = sorted(
                (math.dist(q, row), lbl) for row, lbl in zip(self._X, self._y, strict=True)
            )
            votes = Counter(lbl for _, lbl in dists[: self.k])
            out.append(votes.most_common(1)[0][0])
        return out


class GaussianNaiveBayes:
    """Gaussian Naive Bayes assuming class-conditional independence across features."""

    def __init__(self) -> None:
        self.priors: dict[int, float] = {}
        self.stats: dict[int, list[tuple[float, float]]] = {}

    def fit(self, X: list[list[float]], y: list[int]) -> GaussianNaiveBayes:
        n, d = len(X), len(X[0])
        classes = sorted(set(y))
        self.priors = {}
        self.stats = {}
        for cls in classes:
            rows = [row for row, lbl in zip(X, y, strict=True) if lbl == cls]
            self.priors[cls] = len(rows) / n
            col_stats: list[tuple[float, float]] = []
            for j in range(d):
                col = [r[j] for r in rows]
                mu = sum(col) / len(col)
                var = max(1e-6, sum((v - mu) ** 2 for v in col) / len(col))
                col_stats.append((mu, var))
            self.stats[cls] = col_stats
        return self

    def predict(self, X: list[list[float]]) -> list[int]:
        preds: list[int] = []
        for row in X:
            best_cls = -1
            best_logp = -math.inf
            for cls, prior in self.priors.items():
                logp = math.log(prior)
                for xj, (mu, var) in zip(row, self.stats[cls], strict=True):
                    logp += -0.5 * math.log(2.0 * math.pi * var) - ((xj - mu) ** 2) / (2.0 * var)
                if logp > best_logp:
                    best_logp = logp
                    best_cls = cls
            preds.append(best_cls)
        return preds


def gini_impurity(labels: list[int]) -> float:
    """Compute Gini impurity 1 - sum(p_c^2) for a node's label slice."""
    if not labels:
        return 0.0
    n = len(labels)
    counts = Counter(labels)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


class DecisionStumpClassifier:
    """Best single Gini-impurity axis-aligned split (building block of CART & Ensembles)."""

    def __init__(self) -> None:
        self.feature_idx = 0
        self.threshold = 0.0
        self.left_label = 0
        self.right_label = 1
        self.best_gini = 1.0

    def fit(self, X: list[list[float]], y: list[int]) -> DecisionStumpClassifier:
        n, d = len(X), len(X[0])
        best_g = float("inf")
        for j in range(d):
            vals = sorted({row[j] for row in X})
            mids = [0.5 * (vals[k] + vals[k + 1]) for k in range(len(vals) - 1)]
            for thr in mids:
                left = [lbl for row, lbl in zip(X, y, strict=True) if row[j] <= thr]
                right = [lbl for row, lbl in zip(X, y, strict=True) if row[j] > thr]
                if not left or not right:
                    continue
                weighted_g = (
                    len(left) * gini_impurity(left) + len(right) * gini_impurity(right)
                ) / n
                if weighted_g < best_g:
                    best_g = weighted_g
                    self.best_gini = best_g
                    self.feature_idx = j
                    self.threshold = thr
                    self.left_label = Counter(left).most_common(1)[0][0]
                    self.right_label = Counter(right).most_common(1)[0][0]
        return self

    def predict(self, X: list[list[float]]) -> list[int]:
        return [
            self.left_label if row[self.feature_idx] <= self.threshold else self.right_label
            for row in X
        ]


def bagged_stumps_predict(
    X_train: list[list[float]],
    y_train: list[int],
    X_test: list[list[float]],
    n_estimators: int = 9,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap-aggregated ensemble of Decision Stumps demonstrating variance reduction."""
    rng = random.Random(seed)
    n = len(X_train)
    all_preds: list[list[int]] = []
    for _ in range(n_estimators):
        idxs = [rng.randrange(n) for _ in range(n)]
        bx = [X_train[i] for i in idxs]
        by = [y_train[i] for i in idxs]
        stump = DecisionStumpClassifier().fit(bx, by)
        all_preds.append(stump.predict(X_test))

    final = []
    for col_i in range(len(X_test)):
        votes = Counter(tree_p[col_i] for tree_p in all_preds)
        final.append(votes.most_common(1)[0][0])
    return {"predictions": final, "n_estimators": n_estimators}
