import hashlib, re


def item_key(pr_id, file, line, comment) -> str:
    text = re.sub(r"\s+", " ", comment).strip().lower()
    s = "%s|%s|%s|%s" % (pr_id, file, line, text)
    return hashlib.sha1(s.encode()).hexdigest()[:12]
