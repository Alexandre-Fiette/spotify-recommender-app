"""Les méthodes de recommandation comparées. Toutes répondent à : « quels titres pour ce titre ? »."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd


def user_weights(matrix: sp.csr_matrix) -> np.ndarray:
    """Un auditeur qui a tout écouté renseigne moins sur la proximité de deux titres."""
    return 1.0 / np.log(np.e + np.diff(matrix.indptr))


def cooccurrence(matrix: sp.csr_matrix, weights: np.ndarray, items: np.ndarray) -> np.ndarray:
    """Nombre (pondéré) d'auditeurs communs entre chaque titre de `items` et tout le catalogue."""
    by_item = matrix.T.tocsr()[items]
    return np.asarray((by_item.multiply(weights[None, :]).tocsr() @ matrix).todense(), dtype=np.float32)


def cosine_scores(common, pop, items, shrink=0.0, alpha=0.5):
    """Voisins par écoutes. alpha règle la pénalité de popularité, shrink la prudence sur les petits effectifs."""
    score = common / (np.power(pop[items], 0.5)[:, None] * np.power(pop, alpha)[None, :] + 1e-9)
    return score * (common / (common + shrink)) if shrink else score


def embed(matrix: sp.csr_matrix, weights: np.ndarray, dim=128, seed=0) -> np.ndarray:
    """Représentations apprises : chaque titre devient un point dans un espace de `dim` dimensions."""
    pop = np.maximum(np.asarray(matrix.sum(0)).ravel(), 1)
    scaled = sp.diags(np.sqrt(weights)) @ matrix @ sp.diags(1 / np.sqrt(pop))
    _, s, vt = randomized_svd(scaled.astype(np.float32), dim, n_iter=3, random_state=seed)
    vec = (vt * np.sqrt(s)[:, None]).T
    return (vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def rank_fusion(*scores: np.ndarray, depth=200, k=20) -> np.ndarray:
    """Méthode hybride : additionne les rangs obtenus par chaque méthode."""
    out = np.zeros_like(scores[0], dtype=np.float32)
    rows = np.arange(out.shape[0])[:, None]
    for score in scores:
        top = np.argpartition(-score, depth, axis=1)[:, :depth]
        order = np.argsort(-score[rows, top], axis=1)
        out[rows, top[rows, order]] += 1.0 / (k + np.arange(depth))[None, :]
    return out


def pick(scores: np.ndarray, artists: np.ndarray, blocked: list, n=10, per_artist=2, depth=600) -> np.ndarray:
    """Garde les n meilleurs, sans titre bloqué, avec au plus `per_artist` titres par artiste."""
    depth = min(depth, scores.shape[1] - 1)
    result = np.full((scores.shape[0], n), -1, dtype=np.int64)
    for i, row in enumerate(scores):
        row = row.copy()
        row[blocked[i]] = -np.inf
        top = np.argpartition(-row, depth)[:depth]
        top = top[np.argsort(-row[top], kind="stable")]
        count, kept = {}, 0
        for j in top:
            if row[j] == -np.inf:
                break
            a = artists[j]
            if count.get(a, 0) >= per_artist:
                continue
            count[a] = count.get(a, 0) + 1
            result[i, kept] = j
            kept += 1
            if kept == n:
                break
    return result
