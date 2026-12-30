"""Create a BLINDED manual-labeling sheet (variant hidden, identical comments merged, shuffled).
Usage: python -m eval.make_label_sheet --results results/run1.jsonl --data data/prs.jsonl --out results/label_sheet.csv"""
import argparse, csv, json, random
from app.diffutil import number_diff, parse_diff, match_path
from eval.labels import item_key


def snippet(numbered: str, path: str, line, radius=4) -> str:
    if line is None or not path:
        return ""
    lines, out, in_file = numbered.splitlines(), [], False
    for l in lines:
        if l.startswith("=== FILE:"):
            in_file = l == f"=== FILE: {path} ==="
        elif in_file and l.startswith("L"):
            try:
                n = int(l[1:l.index(":")])
            except ValueError:
                continue
            if abs(n - line) <= radius:
                out.append(l)
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/label_sheet.csv"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--relabel_frac", type=float, default=0.2)
    a = ap.parse_args(argv)
    prs = {p["id"]: p for p in map(json.loads, open(a.data, encoding="utf-8")) if p}
    items = {}
    for r in map(json.loads, open(a.results, encoding="utf-8")):
        pr = prs.get(r["pr_id"])
        for c in r.get("comments", []):
            k = item_key(r["pr_id"], c["file"], c["line"], c["comment"])
            if k not in items:
                path = match_path(c["file"], parse_diff(pr["diff"]).keys()) or c["file"]
                items[k] = {"item_id": k, "pr_id": r["pr_id"], "file": c["file"], "line": c["line"],
                            "comment": c["comment"], "diff_context": snippet(number_diff(pr["diff"]), path, c["line"]),
                            "auto_flag": ";".join(c["auto"]["reasons"]) if "auto" in c else ""}
    rows = list(items.values()); rnd = random.Random(a.seed); rnd.shuffle(rows)
    relabel = set(rnd.sample(range(len(rows)), int(len(rows) * a.relabel_frac)))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["item_id", "pr_id", "file", "line", "comment", "diff_context", "auto_flag",
                               "label", "actionability", "notes", "relabel_later", "label_pass2"])
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({**r, "label": "", "actionability": "", "notes": "",
                        "relabel_later": "yes" if i in relabel else "", "label_pass2": ""})
    print(f"{len(rows)} unique comments -> {a.out}  (fill 'label' = valid|hallucinated|unhelpful, 'actionability' = 1-5)")
    print("Rows with relabel_later=yes: label them again after >=3 days in 'label_pass2' (for intra-rater kappa).")


if __name__ == "__main__":
    main()
