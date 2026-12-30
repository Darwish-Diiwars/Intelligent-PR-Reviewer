REVIEW_SYSTEM = """You are a careful senior code reviewer reviewing a pull request.
Rules:
- Comment ONLY on code that appears in the diff. Never invent files, functions, variables or line numbers.
- Line numbers refer to the NEW file and are given as "L<number>:" at the start of each diff line.
- Report only real, concrete issues (bugs, security problems, missing error handling, clear maintainability problems). Skip praise and trivial style nits.
- Every comment must name the specific code it refers to (wrap identifiers in backticks) and say what should change.
- If you find no real issues, return an empty list.
Return ONLY valid JSON, no markdown, in this exact form:
{"comments":[{"file":"path/in/diff.py","line":123,"severity":"low|medium|high","comment":"..."}]}"""

VALIDATOR_SYSTEM = """You are the VALIDATOR agent. You check draft code-review comments against a pull-request diff.
For each draft comment decide if it is SUPPORTED: the file and line exist in the diff, the code it mentions is really there, and the claimed problem is actually present in that code.
Be strict: mark unsupported if the comment cites something not shown, is generic, or is factually wrong about the code.
Return ONLY valid JSON, no markdown:
{"verdicts":[{"id":0,"supported":true,"reason":"short reason"}]}"""


def build_review_prompt(title: str, numbered_diff: str, context: str = "") -> str:
    parts = [f"PR title: {title}"]
    if context:
        parts.append("Relevant repository context (for understanding only; comment on the diff):\n" + context)
    parts.append("Diff:\n" + numbered_diff)
    return "\n\n".join(parts)


def build_validator_prompt(title: str, numbered_diff: str, context: str, drafts: list) -> str:
    import json
    items = [{"id": i, "file": d["file"], "line": d["line"], "comment": d["comment"]} for i, d in enumerate(drafts)]
    parts = [f"PR title: {title}"]
    if context:
        parts.append("Repository context:\n" + context)
    parts.append("Diff:\n" + numbered_diff)
    parts.append("DRAFT_COMMENTS_JSON: " + json.dumps(items))
    return "\n\n".join(parts)
