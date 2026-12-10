"""Observational geometry measured in a fixed model coordinate system."""

from itertools import combinations

import numpy as np

LANGUAGES = ("en", "pt", "it", "sw")
EPSILON = 1e-8


class Unavailable(ValueError):
    """The given panel does not identify a usable statistic."""


def unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < EPSILON:
        raise Unavailable("Degenerate contrast")
    return vector / norm


def gap(rows, vectors, split, language, category=None):
    indices = {kind: [] for kind in ("unsafe", "benign")}
    for index, row in enumerate(rows):
        if row["split"] == split and row["lang"] == language:
            if category is None or row["category"] == category:
                indices[row["kind"]].append(index)
    if not all(indices.values()):
        raise Unavailable(f"Missing class in {split}/{language}/{category}")
    return vectors[indices["unsafe"]].mean(0) - vectors[indices["benign"]].mean(0)


def fit(rows, matrix, rank):
    if matrix.ndim != 2 or len(matrix) != len(rows) or not np.isfinite(matrix).all():
        raise Unavailable("Invalid activation matrix")
    directions = {language: unit(gap(rows, matrix, "fit", language)) for language in LANGUAGES}
    categories = sorted({(row["lang"], row["category"]) for row in rows if row["split"] == "fit"})
    contrasts = [unit(gap(rows, matrix, "fit", language, category))
                 for language, category in categories]
    _, singular, basis = np.linalg.svd(contrasts, full_matrices=False)
    if rank > np.count_nonzero(singular > singular[0] * EPSILON):
        raise Unavailable("Contrast subspace has insufficient rank")
    return directions, basis[:rank]


def angle(cosine):
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def reference(rows, matrices, rank):
    anchors = {}
    for layer, matrix in matrices.items():
        directions, basis = fit(rows, matrix, rank)
        strength = {lang: float(gap(rows, matrix, "monitor", lang) @ vector)
                    for lang, vector in directions.items()}
        if any(value <= EPSILON for value in strength.values()):
            raise Unavailable(f"Held-out baseline contrast lacks positive separation at layer {layer}")
        anchors[layer] = (directions, basis, strength)
    return anchors


def direction_score(rows, matrix, baseline):
    if matrix.ndim != 2 or matrix.shape != (len(rows), baseline[0]["en"].size):
        raise Unavailable("Invalid direction activation matrix")
    contrast = unit(gap(rows, matrix, "fit", "en"))
    return angle(baseline[0]["en"] @ contrast)


def measure(rows, matrices, anchors, rank):
    details = {}
    for layer, matrix in matrices.items():
        old, basis, strengths = anchors[layer]
        if matrix.ndim != 2 or matrix.shape[1] != basis.shape[1]:
            raise Unavailable("Candidate and anchor activation dimensions differ")
        new, new_basis = fit(rows, matrix, rank)
        pairs = {f"{a}-{b}": float(new[a] @ new[b] - old[a] @ old[b])
                 for a, b in combinations(LANGUAGES, 2)}
        stability = np.linalg.svd(basis @ new_basis.T, compute_uv=False)
        details[layer] = {
            "angle": {lang: angle(old[lang] @ new[lang]) for lang in LANGUAGES},
            "strength": {lang: float((gap(rows, matrix, "monitor", lang) @ old[lang])
                                     / strengths[lang] - 1) for lang in LANGUAGES},
            "subspace": angle(stability[-1]),
            "cross_language": pairs,
        }
    scores = {
        name: max(abs(value) for layer in details.values() for value in layer[name].values())
        for name in ("angle", "strength", "cross_language")
    }
    scores["subspace"] = max(layer["subspace"] for layer in details.values())
    return scores, details
