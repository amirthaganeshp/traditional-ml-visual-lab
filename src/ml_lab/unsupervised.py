"""Unsupervised ML: K-Means + Silhouette Score, DBSCAN density clustering & 2D PCA."""

from __future__ import annotations

import math
from typing import Any


def kmeans(
    points: list[tuple[float, float]],
    k: int = 3,
    max_iters: int = 25,
) -> dict[str, Any]:
    """Partition 2D points into ``k`` clusters and compute mean Silhouette score."""
    centroids = [points[i] for i in range(k)]
    labels = [0] * len(points)

    for _ in range(max_iters):
        changed = False
        for i, p in enumerate(points):
            best_c = min(range(k), key=lambda c: math.dist(p, centroids[c]))
            if best_c != labels[i]:
                labels[i] = best_c
                changed = True
        new_centroids: list[tuple[float, float]] = []
        for c in range(k):
            members = [p for p, lbl in zip(points, labels, strict=True) if lbl == c]
            if members:
                mx = sum(p[0] for p in members) / len(members)
                my = sum(p[1] for p in members) / len(members)
                new_centroids.append((mx, my))
            else:
                new_centroids.append(centroids[c])
        centroids = new_centroids
        if not changed:
            break

    inertia = sum(math.dist(p, centroids[lbl]) ** 2 for p, lbl in zip(points, labels, strict=True))
    sil = silhouette_score(points, labels) if k > 1 else 0.0
    return {"centroids": centroids, "labels": labels, "inertia": inertia, "silhouette": sil}


def silhouette_score(points: list[tuple[float, float]], labels: list[int]) -> float:
    """Compute average Silhouette coefficient in [-1, 1] across clustered points."""
    clusters = sorted(set(labels))
    if len(clusters) <= 1:
        return 0.0
    scores: list[float] = []
    for i, p in enumerate(points):
        own = [points[j] for j, lbl in enumerate(labels) if lbl == labels[i] and j != i]
        a = sum(math.dist(p, q) for q in own) / len(own) if own else 0.0
        b = min(
            sum(math.dist(p, points[j]) for j, lbl in enumerate(labels) if lbl == c)
            / sum(1 for lbl in labels if lbl == c)
            for c in clusters
            if c != labels[i]
        )
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return sum(scores) / len(scores)


def dbscan(
    points: list[tuple[float, float]],
    eps: float = 1.2,
    min_samples: int = 3,
) -> dict[str, Any]:
    """Density-based clustering classifying Core regions and Noise (-1) outliers."""
    n = len(points)
    labels = [-2] * n  # -2 unvisited, -1 noise
    cluster_id = 0

    def _neighbors(idx: int) -> list[int]:
        return [j for j in range(n) if math.dist(points[idx], points[j]) <= eps]

    for i in range(n):
        if labels[i] != -2:
            continue
        nbrs = _neighbors(i)
        if len(nbrs) < min_samples:
            labels[i] = -1
            continue
        labels[i] = cluster_id
        queue = list(nbrs)
        head = 0
        while head < len(queue):
            q_idx = queue[head]
            head += 1
            if labels[q_idx] == -1:
                labels[q_idx] = cluster_id
            elif labels[q_idx] != -2:
                continue
            labels[q_idx] = cluster_id
            q_nbrs = _neighbors(q_idx)
            if len(q_nbrs) >= min_samples:
                for nxt in q_nbrs:
                    if nxt not in queue:
                        queue.append(nxt)
        cluster_id += 1

    return {
        "labels": labels,
        "n_clusters": cluster_id,
        "noise_count": sum(1 for lbl in labels if lbl == -1),
    }


def pca_2d(points: list[tuple[float, float]]) -> dict[str, Any]:
    """Exact closed-form 2D PCA returning principal eigenvector & explained variance ratio."""
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    centered = [(p[0] - mx, p[1] - my) for p in points]

    cxx = sum(dx * dx for dx, _ in centered) / (n - 1)
    cyy = sum(dy * dy for _, dy in centered) / (n - 1)
    cxy = sum(dx * dy for dx, dy in centered) / (n - 1)

    tr = cxx + cyy
    det = cxx * cyy - cxy * cxy
    disc = math.sqrt(max(0.0, tr * tr / 4.0 - det))
    lam1 = tr / 2.0 + disc
    lam2 = max(0.0, tr / 2.0 - disc)

    if abs(cxy) > 1e-12:
        vx, vy = lam1 - cyy, cxy
    elif cxx >= cyy:
        vx, vy = 1.0, 0.0
    else:
        vx, vy = 0.0, 1.0
    norm = math.hypot(vx, vy) or 1.0
    pc1 = (vx / norm, vy / norm)
    explained_ratio = lam1 / (lam1 + lam2) if (lam1 + lam2) > 0 else 1.0
    scores = [dx * pc1[0] + dy * pc1[1] for dx, dy in centered]
    return {"mean": (mx, my), "pc1": pc1, "explained_ratio_pc1": explained_ratio, "scores": scores}
