"""FastAPI service. Run: uvicorn app.main:app --reload   -> docs at http://127.0.0.1:8000/docs"""
import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .reviewer import review_pr, VARIANTS
from .llm import LLMError

app = FastAPI(title="Intelligent PR Reviewer", version="0.1.0")


class ReviewRequest(BaseModel):
    repo: str = Field("", description="owner/name")
    title: str = ""
    diff: str = Field(..., description="Unified diff of the PR")
    files: Optional[dict] = Field(None, description="Optional {path: content} of changed files, used for RAG")
    variant: str = Field("C", description="A=plain LLM, B=+RAG, C=+validator agent")


class Comment(BaseModel):
    file: str
    line: Optional[int] = None
    severity: str = "medium"
    comment: str


class ReviewResponse(BaseModel):
    variant: str
    comments: list[Comment]
    meta: dict


@app.get("/health")
def health():
    return {"status": "ok", "provider": os.getenv("LLM_PROVIDER", "mock"), "model": os.getenv("LLM_MODEL", "")}


@app.post("/review", response_model=ReviewResponse)
def review(req: ReviewRequest):
    if req.variant not in VARIANTS:
        raise HTTPException(400, f"variant must be one of {VARIANTS}")
    if not req.diff.strip():
        raise HTTPException(400, "diff is empty")
    pr = {"repo": req.repo, "title": req.title, "diff": req.diff, "files": req.files}
    try:
        use_graph = os.getenv("USE_LANGGRAPH") == "1" and req.variant == "C"
        if use_graph:
            from .graph import review_pr_graph
            res = review_pr_graph(pr, "C")
        else:
            res = review_pr(pr, req.variant)
    except LLMError as e:
        raise HTTPException(502, f"LLM error: {e}")
    meta = {k: res[k] for k in ("n_draft", "truncated", "context_used", "usage", "latency_s")}
    meta["dropped_by_validator"] = len(res["dropped"])
    return {"variant": res["variant"], "comments": res["comments"], "meta": meta}
