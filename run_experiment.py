"""Run variants A/B/C on a PR dataset (jsonl). Resumable and cached.
Usage: python -m eval.run_experiment --data data/prs.jsonl --split test --variants A B C --name run1"""
import argparse, json, os, sys, time, traceback
from app.reviewer import review_pr
from app.config import PROMPT_VERSION
from eval.checker import check_all
from eval.metrics import location_recall, best_similarity
from app.diffutil import parse_diff


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", choices=["tune", "test", "all"], default="all")
    ap.add_argument("--variants", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default=time.strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args(argv)

    prs = [p for p in load(a.data) if a.split == "all" or p.get("split") == a.split]
    if a.limit:
        prs = prs[:a.limit]
    os.makedirs(a.outdir, exist_ok=True)
    out_path = os.path.join(a.outdir, f"{a.name}.jsonl")
    log_path = os.path.join(a.outdir, f"{a.name}.log")
    done = set()
    if os.path.exists(out_path):
        done = {(r["pr_id"], r["variant"]) for r in load(out_path)}
    model = f"{os.getenv('LLM_PROVIDER', 'mock')}:{os.getenv('LLM_MODEL', '')}"
    print(f"{len(prs)} PRs x {a.variants} | model={model} | out={out_path}")
    with open(out_path, "a", encoding="utf-8") as fo, open(log_path, "a", encoding="utf-8") as fl:
        for pr in prs:
            for v in a.variants:
                if (pr["id"], v) in done:
                    continue
                row = {"pr_id": pr["id"], "variant": v, "model": model, "prompt_version": PROMPT_VERSION}
                try:
                    res = review_pr(pr, v)
                    ctx = "\n".join((pr.get("files") or {}).values()) if res["context_used"] else ""
                    comments = check_all(res["comments"], pr["diff"], ctx)
                    dropped = check_all(res["dropped"], pr["diff"], ctx) if res["dropped"] else []
                    hum = pr.get("human_comments", [])
                    hit, tot = location_recall(hum, comments, parse_diff(pr["diff"]).keys())
                    row.update({"comments": comments, "dropped": dropped, "n_draft": res["n_draft"],
                                "truncated": res["truncated"], "context_used": res["context_used"],
                                "usage": res["usage"], "latency_s": res["latency_s"],
                                "human_hit": hit, "human_total": tot,
                                "best_sims": best_similarity(hum, comments), "error": None})
                except Exception as e:
                    row.update({"comments": [], "dropped": [], "error": f"{type(e).__name__}: {e}"})
                    fl.write(f"{pr['id']} {v}\n{traceback.format_exc()}\n"); fl.flush()
                fo.write(json.dumps(row) + "\n"); fo.flush()
                print(f"  {pr['id']} {v}: {len(row['comments'])} comments" + (f" ERROR {row['error']}" if row["error"] else ""))
    print("done ->", out_path)


if __name__ == "__main__":
    sys.exit(main())
