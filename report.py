"""Aggregate results (+ optional manual labels) into per-variant tables. Used by analyze.py and the dashboard."""
import csv, json, os, glob
import numpy as np
from eval.labels import item_key
from eval.metrics import bootstrap_ci, bootstrap_diff, cohens_kappa


def load_results(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return rows


def load_labels(path):
    if not path or not os.path.exists(path):
        return {}
    return {r["item_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def auto_table(rows):
    out = {}
    for v in sorted({r["variant"] for r in rows}):
        rv = [r for r in rows if r["variant"] == v]
        ok = [r for r in rv if not r.get("error")]
        groups = [[int(c["auto"]["auto_hallucinated"]) for c in r["comments"]] for r in ok]
        est, lo, hi = bootstrap_ci(groups)
        hh, ht = sum(r.get("human_hit", 0) for r in ok), sum(r.get("human_total", 0) for r in ok)
        sims = [s for r in ok for s in r.get("best_sims", [])]
        reasons = {}
        for r in ok:
            for c in r["comments"]:
                for x in c["auto"]["reasons"]:
                    reasons[x] = reasons.get(x, 0) + 1
        out[v] = {"prs": len(ok), "errors": len(rv) - len(ok),
                  "comments": sum(len(g) for g in groups),
                  "comments_per_pr": round(sum(len(g) for g in groups) / max(len(ok), 1), 2),
                  "auto_halluc_rate": est, "auto_ci": (lo, hi),
                  "location_recall": hh / ht if ht else float("nan"),
                  "mean_best_similarity": float(np.mean(sims)) if sims else float("nan"),
                  "mean_latency_s": float(np.mean([r["latency_s"] for r in ok])) if ok else float("nan"),
                  "tokens_in": sum(r["usage"]["in"] for r in ok), "tokens_out": sum(r["usage"]["out"] for r in ok),
                  "dropped_by_validator": sum(len(r.get("dropped", [])) for r in ok),
                  "reasons": reasons}
    return out


def manual_table(rows, labels):
    out, per_variant_groups = {}, {}
    for v in sorted({r["variant"] for r in rows}):
        g_valid, g_hall, g_unh, act, per_pr = {}, {}, {}, [], {}
        for r in rows:
            if r["variant"] != v or r.get("error"):
                continue
            fl, hl, ul = [], [], []
            for c in r["comments"]:
                lab = labels.get(item_key(r["pr_id"], c["file"], c["line"], c["comment"]), {})
                l = (lab.get("label") or "").strip().lower()
                if l not in ("valid", "hallucinated", "unhelpful"):
                    continue
                fl.append(int(l == "valid")); hl.append(int(l == "hallucinated")); ul.append(int(l == "unhelpful"))
                if (lab.get("actionability") or "").strip().isdigit():
                    act.append(int(lab["actionability"]))
            g_valid[r["pr_id"]], g_hall[r["pr_id"]], g_unh[r["pr_id"]] = fl, hl, ul
        per_variant_groups[v] = (g_valid, g_hall)
        n = sum(len(x) for x in g_valid.values())
        if n:
            out[v] = {"labeled_comments": n,
                      "precision_valid": bootstrap_ci(list(g_valid.values())),
                      "halluc_rate_manual": bootstrap_ci(list(g_hall.values())),
                      "unhelpful_rate": bootstrap_ci(list(g_unh.values())),
                      "actionability_mean": float(np.mean(act)) if act else float("nan")}
    return out, per_variant_groups


def kappa_from_labels(labels):
    a, b = [], []
    for r in labels.values():
        if (r.get("label") or "").strip() and (r.get("label_pass2") or "").strip():
            a.append(r["label"].strip().lower()); b.append(r["label_pass2"].strip().lower())
    return (cohens_kappa(a, b), len(a)) if a else (float("nan"), 0)


def latest_results(results_dir="results"):
    fs = sorted(glob.glob(os.path.join(results_dir, "*.jsonl")), key=os.path.getmtime)
    return fs[-1] if fs else None
