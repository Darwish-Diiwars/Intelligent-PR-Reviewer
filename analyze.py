"""Summarize an experiment. Usage: python -m eval.analyze --results results/run1.jsonl --labels results/label_sheet.csv"""
import argparse, json
from eval.report import load_results, load_labels, auto_table, manual_table, kappa_from_labels
from eval.metrics import bootstrap_diff


def f(x):
    return "n/a" if x != x else f"{x:.3f}"


def ci(t):
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--labels", default="results/label_sheet.csv")
    ap.add_argument("--out", default="results/summary.json")
    a = ap.parse_args(argv)
    rows = load_results(a.results); labels = load_labels(a.labels)
    at = auto_table(rows)
    print("\n== Automatic metrics (no human labels needed) ==")
    for v, m in at.items():
        print(f"Variant {v}: PRs={m['prs']} errors={m['errors']} comments={m['comments']} ({m['comments_per_pr']}/PR) "
              f"auto-halluc={ci((m['auto_halluc_rate'],)+m['auto_ci'])} loc-recall={f(m['location_recall'])} "
              f"sim={f(m['mean_best_similarity'])} latency={f(m['mean_latency_s'])}s "
              f"tokens={m['tokens_in']}/{m['tokens_out']} validator-dropped={m['dropped_by_validator']} reasons={m['reasons']}")
    mt, groups = manual_table(rows, labels)
    if mt:
        print("\n== Manual-label metrics (estimate [95% PR-level bootstrap CI]) ==")
        for v, m in mt.items():
            print(f"Variant {v}: n={m['labeled_comments']} precision={ci(m['precision_valid'])} "
                  f"hallucination={ci(m['halluc_rate_manual'])} unhelpful={ci(m['unhelpful_rate'])} actionability={f(m['actionability_mean'])}")
        vs = list(mt)
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                d = bootstrap_diff(groups[vs[i]][1], groups[vs[j]][1])
                print(f"Hallucination-rate difference {vs[j]} - {vs[i]}: {ci(d)}  (CI excluding 0 suggests a real difference)")
        k, n = kappa_from_labels(labels)
        print(f"Intra-rater Cohen's kappa (pass1 vs pass2, n={n}): {f(k)}")
    else:
        print("\n(No manual labels yet: fill results/label_sheet.csv, then re-run.)")
    json.dump({"auto": at, "manual": mt}, open(a.out, "w"), indent=2, default=str)
    print("\nsaved ->", a.out)


if __name__ == "__main__":
    main()
