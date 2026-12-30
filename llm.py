"""Provider-agnostic chat client (no SDKs; plain HTTP). Set LLM_PROVIDER in .env:
ollama | openai (any OpenAI-compatible API) | anthropic | mock (offline tests only)."""
import json, os, re, time
import requests


class LLMError(Exception):
    pass


def _post(url, headers, payload, timeout=180, tries=4):
    last = None
    for i in range(tries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 529):
                last = f"HTTP {r.status_code}: {r.text[:200]}"; time.sleep(2 ** i * 2); continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:400]}")
            return r.json()
        except requests.RequestException as e:
            last = str(e); time.sleep(2 ** i)
    raise LLMError(f"LLM request failed after retries: {last}")


def chat(system: str, user: str, temperature: float = 0.0, max_tokens: int = 2000) -> dict:
    """Return {"text": str, "usage": {"in": int, "out": int}}."""
    provider = os.getenv("LLM_PROVIDER", "mock").lower()
    model = os.getenv("LLM_MODEL", "")
    if provider == "mock":
        return _mock(system, user)
    if not model:
        raise LLMError("Set LLM_MODEL in .env")
    if provider == "ollama":
        base = os.getenv("OLLAMA_URL", "http://localhost:11434")
        d = _post(f"{base}/api/chat", {}, {
            "model": model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "num_predict": max_tokens,
                        "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "8192"))}}, timeout=600)
        return {"text": d["message"]["content"],
                "usage": {"in": d.get("prompt_eval_count", 0), "out": d.get("eval_count", 0)}}
    if provider == "openai":
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        key = os.getenv("OPENAI_API_KEY", "")
        tok = os.getenv("OPENAI_TOKEN_PARAM", "max_tokens")  # some newer models need max_completion_tokens
        d = _post(f"{base}/chat/completions", {"Authorization": f"Bearer {key}"}, {
            "model": model, tok: max_tokens, "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        u = d.get("usage", {})
        return {"text": d["choices"][0]["message"]["content"],
                "usage": {"in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0)}}
    if provider == "anthropic":
        d = _post("https://api.anthropic.com/v1/messages",
                  {"x-api-key": os.getenv("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01"},
                  {"model": model, "max_tokens": max_tokens, "temperature": temperature,
                   "system": system, "messages": [{"role": "user", "content": user}]})
        text = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
        u = d.get("usage", {})
        return {"text": text, "usage": {"in": u.get("input_tokens", 0), "out": u.get("output_tokens", 0)}}
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}'")


def parse_json(text: str) -> dict:
    """Robustly extract the first JSON object from a model reply."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return json.loads(t)
    except Exception:
        pass
    s, depth, start = t, 0, None
    for i, ch in enumerate(s):
        if ch == "{":
            if depth == 0: start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(s[start:i + 1])
                except Exception:
                    start = None
    raise LLMError("Model did not return valid JSON")


def _mock(system: str, user: str) -> dict:
    """Deterministic offline stub used ONLY for tests: one grounded and one hallucinated comment."""
    if "VALIDATOR" in system:
        m = re.search(r"DRAFT_COMMENTS_JSON: (.*)", user)
        items = json.loads(m.group(1)) if m else []
        v = [{"id": it["id"], "supported": it["file"].split("/")[-1] in user.split("DRAFT_COMMENTS_JSON")[0],
              "reason": "mock check"} for it in items]
        return {"text": json.dumps({"verdicts": v}), "usage": {"in": 0, "out": 0}}
    fm = re.search(r"=== FILE: (.+?) ===", user)
    lm = re.search(r"^L(\d+): \+(.*)$", user, flags=re.M)
    comments = []
    if fm and lm:
        ident = (re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", lm.group(2)) or ["value"])[0]
        comments.append({"file": fm.group(1), "line": int(lm.group(1)), "severity": "medium",
                         "comment": f"Consider validating `{ident}` before use."})
    comments.append({"file": "src/does_not_exist.py", "line": 999, "severity": "high",
                     "comment": "`ghost_function` leaks a file handle."})
    return {"text": json.dumps({"comments": comments}), "usage": {"in": 0, "out": 0}}
