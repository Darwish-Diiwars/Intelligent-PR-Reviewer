"""Automatic grounding checker: flags comments that cite files/lines/identifiers not present in the PR."""
import re
from app.diffutil import parse_diff, match_path

TICK_RE = re.compile(r"`([^`\n]{2,80})`")


def check_comment(c: dict, info: dict, diff_text: str, context_text: str = "") -> dict:
    reasons = []
    path = match_path(c.get("file", ""), info.keys())
    if path is None:
        reasons.append("file_not_in_diff")
    elif c.get("line") is not None and c["line"] not in info[path]["new_lines"]:
        reasons.append("line_not_in_diff")
    haystack = diff_text + "\n" + context_text
    missing = [t for t in TICK_RE.findall(c.get("comment", "")) if t.strip() and t.strip() not in haystack]
    if missing:
        reasons.append("identifier_not_found")
    return {"matched_file": path, "auto_hallucinated": bool(reasons), "reasons": reasons, "missing_idents": missing}


def check_all(comments: list, diff_text: str, context_text: str = "") -> list:
    info = parse_diff(diff_text)
    return [{**c, "auto": check_comment(c, info, diff_text, context_text)} for c in comments]
