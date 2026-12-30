"""OPTIONAL multi-agent workflow (course bonus): retrieve -> review -> validate as a LangGraph graph.
Requires `pip install langgraph`. Same steps as reviewer.review_pr, wired as agents."""
import time
from typing import TypedDict, Any
from langgraph.graph import StateGraph, END
from . import reviewer as R


class S(TypedDict, total=False):
    pr: dict; variant: str; numbered: str; truncated: bool; context: str
    drafts: list; comments: list; dropped: list; usage: dict


def build_graph():
    g = StateGraph(S)
    g.add_node("prepare", R.step_prepare)
    g.add_node("retrieve", R.step_retrieve)
    g.add_node("reviewer_agent", R.step_review)
    g.add_node("validator_agent", R.step_validate)
    g.set_entry_point("prepare")
    g.add_edge("prepare", "retrieve"); g.add_edge("retrieve", "reviewer_agent")
    g.add_edge("reviewer_agent", "validator_agent"); g.add_edge("validator_agent", END)
    return g.compile()


def review_pr_graph(pr: dict, variant: str = "C") -> dict:
    t0 = time.time()
    st = build_graph().invoke({"pr": pr, "variant": variant})
    return {"variant": variant, "comments": st["comments"], "dropped": st["dropped"],
            "n_draft": len(st["drafts"]), "truncated": st["truncated"],
            "context_used": bool(st["context"]), "usage": st["usage"],
            "latency_s": round(time.time() - t0, 2)}
