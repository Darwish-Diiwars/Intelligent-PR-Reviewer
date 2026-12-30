"""Unified-diff utilities: parsing, line-numbered rendering, path matching."""
import re

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_diff(diff: str) -> dict:
    """Return {path: {"new_lines": set, "added": set, "old_lines": set}} for a unified diff.

    new_lines = new-file line numbers visible in the diff (added + context lines).
    """
    files, cur, old_no, new_no = {}, None, 0, 0
    old_path = None
    for raw in diff.splitlines():
        if raw.startswith("--- "):
            p = raw[4:].strip()
            old_path = None if p == "/dev/null" else re.sub(r"^a/", "", p)
            cur = None
            continue
        if raw.startswith("+++ "):
            p = raw[4:].strip()
            path = old_path if p == "/dev/null" else re.sub(r"^b/", "", p)
            if path:
                cur = files.setdefault(path, {"new_lines": set(), "added": set(), "old_lines": set()})
            continue
        m = HUNK_RE.match(raw)
        if m:
            old_no, new_no = int(m.group(1)), int(m.group(3))
            continue
        if cur is None:
            continue
        if raw.startswith("\\"):  # "\ No newline at end of file"
            continue
        if raw.startswith("+"):
            cur["new_lines"].add(new_no); cur["added"].add(new_no); new_no += 1
        elif raw.startswith("-"):
            cur["old_lines"].add(old_no); old_no += 1
        else:  # context line
            cur["new_lines"].add(new_no); cur["old_lines"].add(old_no)
            old_no += 1; new_no += 1
    return files


def number_diff(diff: str) -> str:
    """Render the diff with new-file line numbers so the model can cite exact lines."""
    out, cur, old_no, new_no, in_hunk = [], None, 0, 0, False
    old_path = None
    for raw in diff.splitlines():
        if raw.startswith("--- "):
            p = raw[4:].strip(); old_path = None if p == "/dev/null" else re.sub(r"^a/", "", p)
            in_hunk = False; continue
        if raw.startswith("+++ "):
            p = raw[4:].strip()
            path = old_path if p == "/dev/null" else re.sub(r"^b/", "", p)
            out.append(f"=== FILE: {path} ==="); in_hunk = False; continue
        m = HUNK_RE.match(raw)
        if m:
            old_no, new_no = int(m.group(1)), int(m.group(3)); in_hunk = True
            out.append(raw); continue
        if not in_hunk or raw.startswith("diff --git") or raw.startswith("index "):
            continue
        if raw.startswith("\\"):
            continue
        if raw.startswith("+"):
            out.append(f"L{new_no}: +{raw[1:]}"); new_no += 1
        elif raw.startswith("-"):
            out.append(f"  -: -{raw[1:]}"); old_no += 1
        else:
            out.append(f"L{new_no}:  {raw[1:] if raw.startswith(' ') else raw}"); old_no += 1; new_no += 1
    return "\n".join(out)


def match_path(path: str, known_paths) -> str | None:
    """Match a model-cited path to a real path in the diff (exact, suffix, or unique basename)."""
    if not path:
        return None
    p = path.strip().lstrip("./").replace("\\", "/")
    p = re.sub(r"^[ab]/", "", p)
    known = list(known_paths)
    if p in known:
        return p
    suf = [k for k in known if k.endswith("/" + p) or p.endswith("/" + k)]
    if len(suf) == 1:
        return suf[0]
    base = p.split("/")[-1]
    bn = [k for k in known if k.split("/")[-1] == base]
    return bn[0] if len(bn) == 1 else None
