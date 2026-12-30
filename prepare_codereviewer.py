"""Convert the CodeReviewer comment-generation data (Zenodo, ESEC/FSE'22) into our PR jsonl format.
Download Comment_Generation.zip from the CodeReviewer Zenodo record, unzip, then:
  python data/prepare_codereviewer.py --inp path/to/msg-test.jsonl --out data/cr_prs.jsonl --max 100
The record field names are detected automatically; if detection fails the script prints the keys it found.
NOTE: these items are single diff hunks with one review comment, so there is no line number: they are
evaluated by text similarity only (location recall is not defined). Use them as the *baseline-comparison* set."""
import argparse, hashlib, json

DIFF_KEYS = ("patch", "diff", "hunk")
MSG_KEYS = ("msg", "comment", "review", "comment_text")


def pick(d, keys):
    for k in keys:
        if k in d and isinstance(d[k], str) and d[k].strip():
            return k
    return None


def to_unified(patch: str, idx: int) -> str:
    """CodeReviewer patches are hunk text; wrap into a minimal unified diff for our tooling."""
    if patch.lstrip().startswith("@@"):
        body = patch
    else:
        body = "@@ -1,1 +1,1 @@\n" + patch
    return f"--- a/file_{idx}\n+++ b/file_{idx}\n{body}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True); ap.add_argument("--out", default="data/cr_prs.jsonl")
    ap.add_argument("--max", type=int, default=100)
    a = ap.parse_args()
    n = 0
    with open(a.inp, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as fo:
        for i, line in enumerate(f):
            if n >= a.max:
                break
            d = json.loads(line)
            dk, mk = pick(d, DIFF_KEYS), pick(d, MSG_KEYS)
            if not dk or not mk:
                raise SystemExit(f"Could not find diff/comment fields. Keys in your file: {list(d.keys())}. "
                                 "Edit DIFF_KEYS / MSG_KEYS at the top of this script.")
            pid = f"cr#{i}"
            fo.write(json.dumps({"id": pid, "repo": d.get("repo", "codereviewer"), "title": "",
                                 "diff": to_unified(d[dk], i), "files": {},
                                 "human_comments": [{"file": f"file_{i}", "line": None, "text": d[mk]}],
                                 "license": "see CodeReviewer dataset", "split": "test"}) + "\n")
            n += 1
    print(f"wrote {n} items -> {a.out}")


if __name__ == "__main__":
    main()
