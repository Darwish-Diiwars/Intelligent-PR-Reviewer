"""Collect real PRs + human inline review comments from a GitHub repo (use permissive-license repos!).
Usage: python data/fetch_prs.py --repo owner/name --max-prs 25 --out data/prs.jsonl
Set GITHUB_TOKEN in .env (strongly recommended: 5000 requests/hour instead of 60)."""
import argparse, hashlib, json, os, sys, time, base64
import requests
try:
    from dotenv import load_dotenv; load_dotenv()
except Exception:
    pass

API = "https://api.github.com"
H = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
if os.getenv("GITHUB_TOKEN"):
    H["Authorization"] = f"Bearer {os.getenv('GITHUB_TOKEN')}"


def get(url, params=None, accept=None):
    h = dict(H)
    if accept:
        h["Accept"] = accept
    for i in range(4):
        r = requests.get(url, headers=h, params=params, timeout=60)
        if r.status_code == 403 and r.headers.get("X-RateLimit-Remaining") == "0":
            wait = max(int(r.headers.get("X-RateLimit-Reset", time.time() + 60)) - int(time.time()), 5)
            sys.exit(f"Rate limit hit. Add GITHUB_TOKEN to .env or retry in {wait}s.")
        if r.status_code in (502, 503):
            time.sleep(2 ** i); continue
        r.raise_for_status()
        return r
    raise RuntimeError("GitHub request failed: " + url)


def split_of(pr_id: str, tune_frac=0.3) -> str:
    return "tune" if int(hashlib.sha1(pr_id.encode()).hexdigest(), 16) % 100 < tune_frac * 100 else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--max-prs", type=int, default=25)
    ap.add_argument("--max-diff-chars", type=int, default=20000)
    ap.add_argument("--max-files", type=int, default=5)
    ap.add_argument("--out", default="data/prs.jsonl")
    a = ap.parse_args()

    lic = get(f"{API}/repos/{a.repo}").json().get("license") or {}
    print(f"{a.repo}: license = {lic.get('spdx_id', 'UNKNOWN')}  <- record this in your report")
    seen = set()
    if os.path.exists(a.out):
        seen = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    n_new, page = 0, 1
    with open(a.out, "a", encoding="utf-8") as fo:
        while n_new < a.max_prs and page <= 20:
            prs = get(f"{API}/repos/{a.repo}/pulls", {"state": "closed", "per_page": 30, "page": page,
                                                       "sort": "updated", "direction": "desc"}).json()
            if not prs:
                break
            for pr in prs:
                if n_new >= a.max_prs:
                    break
                pid = f"{a.repo}#{pr['number']}"
                if not pr.get("merged_at") or pid in seen:
                    continue
                rc = get(f"{API}/repos/{a.repo}/pulls/{pr['number']}/comments", {"per_page": 100}).json()
                human = [{"file": c["path"], "line": c.get("line") or c.get("original_line"), "text": c["body"]}
                         for c in rc if c.get("user", {}).get("type") != "Bot" and c.get("in_reply_to_id") is None
                         and c.get("path") and (c.get("line") or c.get("original_line")) and len(c["body"]) >= 15]
                if not human:
                    continue
                diff = get(f"{API}/repos/{a.repo}/pulls/{pr['number']}",
                           accept="application/vnd.github.v3.diff").text
                if len(diff) > a.max_diff_chars:
                    continue  # keep PRs that fit the model context
                files = {}
                for f in get(f"{API}/repos/{a.repo}/pulls/{pr['number']}/files", {"per_page": 100}).json():
                    if len(files) >= a.max_files or f["status"] == "removed" or not f.get("contents_url"):
                        continue
                    try:
                        c = get(f["contents_url"]).json()
                        if c.get("encoding") == "base64" and c.get("size", 0) < 60000:
                            files[f["filename"]] = base64.b64decode(c["content"]).decode("utf-8", "ignore")
                    except Exception:
                        pass
                rec = {"id": pid, "repo": a.repo, "title": pr["title"], "diff": diff, "files": files,
                       "human_comments": human, "license": lic.get("spdx_id"), "split": split_of(pid),
                       "url": pr["html_url"]}
                fo.write(json.dumps(rec) + "\n"); fo.flush(); n_new += 1
                print(f"  + {pid} ({len(human)} human comments, {len(files)} files, split={rec['split']})")
            page += 1
    print(f"added {n_new} PRs -> {a.out}")


if __name__ == "__main__":
    main()
