"""Lightweight RAG: chunk changed files (+ optional guidelines) and rank chunks by TF-IDF similarity to the diff."""
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .config import TOP_K_CHUNKS


def _chunks(path, text, size=40, overlap=5):
    lines = text.splitlines()
    step = size - overlap
    for s in range(0, max(len(lines), 1), step):
        body = "\n".join(lines[s:s + size])
        if body.strip():
            yield path, s + 1, min(s + size, len(lines)), body


def retrieve_context(pr: dict, top_k: int = TOP_K_CHUNKS) -> str:
    files = dict(pr.get("files") or {})
    g = os.path.join("data", "guidelines", pr.get("repo", "").replace("/", "_") + ".md")
    if os.path.exists(g):
        files["GUIDELINES.md"] = open(g, encoding="utf-8").read()
    chunks = [c for p, t in files.items() for c in _chunks(p, t)]
    if not chunks:
        return ""
    added = "\n".join(l[1:] for l in pr["diff"].splitlines() if l.startswith("+") and not l.startswith("+++"))
    query = added or pr["diff"]
    try:
        vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]+", lowercase=True)
        m = vec.fit_transform([c[3] for c in chunks] + [query])
        sims = cosine_similarity(m[-1], m[:-1]).ravel()
    except ValueError:
        return ""
    best = sims.argsort()[::-1][:top_k]
    out = []
    for i in sorted(best):
        p, a, b, body = chunks[i]
        out.append(f"--- {p} (lines {a}-{b}) ---\n{body}")
    return "\n\n".join(out)
