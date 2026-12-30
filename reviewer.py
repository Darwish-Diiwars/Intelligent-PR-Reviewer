"""Review pipeline for the three variants.
A = plain LLM, B = LLM + retrieved context (RAG), C = B + validator agent."""
import time
from . import llm
from .config import MAX_DIFF_CHARS
from .diffutil import number_diff
from .prompts import REVIEW_SYSTEM, VALIDATOR_SYSTEM, build_review_prompt, build_validator_prompt
from .retriever import retrieve_context

VARIANTS = ("A", "B", "C")


def _norm(c: dict) -> dict | None:
    if not isinstance(c, dict) or not c.get("comment"):
        return None
    line = c.get("line")
    try:
        line = int(line) if line is not None else None
    except (TypeError, ValueError):
        line = None
    return {"file": str(c.get("file", "")).strip(), "line": line,
            "severity": str(c.get("severity", "medium")).lower(), "comment": str(c["comment"]).strip()}


# ---- pipeline steps (also reused by the optional LangGraph workflow) ----
def step_prepare(state: dict) -> dict:
    nd = number_diff(state["pr"]["diff"])
    state["truncated"] = len(nd) > MAX_DIFF_CHARS
    state["numbered"] = nd[:MAX_DIFF_CHARS]
    state.setdefault("usage", {"in": 0, "out": 0}); state.setdefault("context", "")
    return state


def step_retrieve(state: dict) -> dict:
    state["context"] = retrieve_context(state["pr"]) if state["variant"] in ("B", "C") else ""
    return state


def _add_usage(state, r):
    state["usage"]["in"] += r["usage"].get("in", 0); state["usage"]["out"] += r["usage"].get("out", 0)


def step_review(state: dict) -> dict:
    r = llm.chat(REVIEW_SYSTEM, build_review_prompt(state["pr"].get("title", ""), state["numbered"], state["context"]))
    _add_usage(state, r)
    raw = llm.parse_json(r["text"]).get("comments", [])
    state["drafts"] = [c for c in (_norm(x) for x in raw) if c]
    state["comments"] = list(state["drafts"]); state["dropped"] = []
    return state


def step_validate(state: dict) -> dict:
    if state["variant"] != "C" or not state["drafts"]:
        return state
    r = llm.chat(VALIDATOR_SYSTEM, build_validator_prompt(
        state["pr"].get("title", ""), state["numbered"], state["context"], state["drafts"]))
    _add_usage(state, r)
    verdicts = {v.get("id"): v for v in llm.parse_json(r["text"]).get("verdicts", []) if isinstance(v, dict)}
    kept, dropped = [], []
    for i, d in enumerate(state["drafts"]):
        v = verdicts.get(i)
        if v is not None and v.get("supported") is True:
            kept.append(d)
        else:  # unsupported OR missing verdict -> drop (conservative)
            dropped.append({**d, "reason": (v or {}).get("reason", "no verdict")})
    state["comments"], state["dropped"] = kept, dropped
    return state


def review_pr(pr: dict, variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    t0 = time.time()
    state = {"pr": pr, "variant": variant}
    for step in (step_prepare, step_retrieve, step_review, step_validate):
        state = step(state)
    return {"variant": variant, "comments": state["comments"], "dropped": state["dropped"],
            "n_draft": len(state["drafts"]), "truncated": state["truncated"],
            "context_used": bool(state["context"]), "usage": state["usage"],
            "latency_s": round(time.time() - t0, 2)}
