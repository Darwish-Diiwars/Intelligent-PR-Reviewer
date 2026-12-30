"""Evaluation metrics: grounding rate, location recall, text similarity, bootstrap CIs, Cohen's kappa."""
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from app.diffutil import match_path


def location_recall(human: list, model: list, diff_files, tol: int = 3) -> tuple[int, int]:
    """(# human comments matched, # human comments). Match = same file and |line diff| <= tol."""
    hit = 0
    for h in human:
        hp = match_path(h.get("file", ""), diff_files) or h.get("file")
        for m in model:
            mp = match_path(m.get("file", ""), diff_files) or m.get("file")
            if hp == mp and h.get("line") is not None and m.get("line") is not None \
               and abs(int(h["line"]) - int(m["line"])) <= tol:
                hit += 1; break
    return hit, len(human)


def best_similarity(human: list, model: list) -> list[float]:
    """For every human comment, TF-IDF cosine similarity to its most similar model comment (0 if none)."""
    if not human:
        return []
    if not model:
        return [0.0] * len(human)
    texts = [h["text"] if "text" in h else h.get("comment", "") for h in human] + [m["comment"] for m in model]
    try:
        m = TfidfVectorizer(stop_words="english").fit_transform(texts)
    except ValueError:
        return [0.0] * len(human)
    sims = cosine_similarity(m[:len(human)], m[len(human):])
    return [float(x) for x in sims.max(axis=1)]


def cluster_rate(groups: list[list[int]]) -> float:
    num = sum(sum(g) for g in groups); den = sum(len(g) for g in groups)
    return num / den if den else float("nan")


def bootstrap_ci(groups: list[list[int]], n: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Cluster bootstrap over PRs (comments in the same PR are correlated). groups[i] = 0/1 flags of PR i."""
    rng = random.Random(seed)
    groups = [g for g in groups if g]
    if not groups:
        return float("nan"), float("nan"), float("nan")
    est = cluster_rate(groups)
    vals = sorted(cluster_rate([groups[rng.randrange(len(groups))] for _ in groups]) for _ in range(n))
    return est, vals[int(alpha / 2 * n)], vals[int((1 - alpha / 2) * n) - 1]


def bootstrap_diff(ga: dict, gb: dict, n: int = 2000, seed: int = 0):
    """Paired PR-level bootstrap of rate(B) - rate(A). ga/gb: {pr_id: [0/1,...]} over the same PRs."""
    rng = random.Random(seed)
    ids = sorted(set(ga) & set(gb))
    if not ids:
        return float("nan"), float("nan"), float("nan")
    f = lambda sample: cluster_rate([gb[i] for i in sample if gb[i]]) - cluster_rate([ga[i] for i in sample if ga[i]])
    est = f(ids)
    vals = [_safe(f, [ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(n)]
    vals = sorted(v for v in vals if v == v)
    if not vals:
        return est, float("nan"), float("nan")
    return est, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def _safe(f, s):
    try:
        return f(s)
    except ZeroDivisionError:
        return float("nan")


def cohens_kappa(a: list, b: list) -> float:
    assert len(a) == len(b) and a, "need two equal-length non-empty label lists"
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
