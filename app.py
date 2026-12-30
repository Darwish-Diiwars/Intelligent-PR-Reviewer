"""Streamlit dashboard. Run: streamlit run dashboard/app.py"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import streamlit as st
from eval.report import load_results, load_labels, auto_table, manual_table, kappa_from_labels

st.set_page_config(page_title="PR Reviewer Evaluation", layout="wide")
st.title("Intelligent PR Reviewer: evaluation dashboard")

files = sorted(glob.glob("results/*.jsonl"), key=os.path.getmtime, reverse=True)
if not files:
    st.warning("No results yet. Run: python -m eval.run_experiment --data data/prs.jsonl --name run1"); st.stop()
path = st.sidebar.selectbox("Results file", files)
label_path = st.sidebar.text_input("Label sheet (CSV)", "results/label_sheet.csv")
rows = load_results(path); labels = load_labels(label_path)
at = auto_table(rows)

st.header("Automatic metrics")
df = pd.DataFrame({v: {k: m[k] for k in ("prs", "errors", "comments", "comments_per_pr", "auto_halluc_rate",
                                         "location_recall", "mean_best_similarity", "mean_latency_s",
                                         "tokens_in", "tokens_out", "dropped_by_validator")}
                   for v, m in at.items()}).T
st.dataframe(df.style.format(precision=3), use_container_width=True)
c1, c2 = st.columns(2)
c1.subheader("Auto-flagged hallucination rate"); c1.bar_chart(df["auto_halluc_rate"])
c2.subheader("Location recall of human-flagged issues"); c2.bar_chart(df["location_recall"])
rs = pd.DataFrame({v: m["reasons"] for v, m in at.items()}).fillna(0).T
if not rs.empty:
    st.subheader("Why comments were flagged"); st.bar_chart(rs)

st.header("Manual-label metrics")
mt, _ = manual_table(rows, labels)
if mt:
    mdf = pd.DataFrame({v: {"labeled": m["labeled_comments"], "precision": m["precision_valid"][0],
                            "precision_lo": m["precision_valid"][1], "precision_hi": m["precision_valid"][2],
                            "halluc_manual": m["halluc_rate_manual"][0], "halluc_lo": m["halluc_rate_manual"][1],
                            "halluc_hi": m["halluc_rate_manual"][2], "unhelpful": m["unhelpful_rate"][0],
                            "actionability": m["actionability_mean"]} for v, m in mt.items()}).T
    st.dataframe(mdf.style.format(precision=3), use_container_width=True)
    k, n = kappa_from_labels(labels); st.caption(f"Intra-rater Cohen's kappa: {k:.3f} (n={n})")
else:
    st.info("No manual labels found. Create the sheet with eval.make_label_sheet and fill it in.")

st.header("Comments, errors and logs")
v = st.selectbox("Variant", sorted(at))
flat = [{"pr": r["pr_id"], "file": c["file"], "line": c["line"], "comment": c["comment"],
         "flagged": c["auto"]["auto_hallucinated"], "reasons": ",".join(c["auto"]["reasons"])}
        for r in rows if r["variant"] == v for c in r["comments"]]
only = st.checkbox("Only auto-flagged comments", True)
cdf = pd.DataFrame(flat)
st.dataframe(cdf[cdf["flagged"]] if only and not cdf.empty else cdf, use_container_width=True)
errs = [{"pr": r["pr_id"], "variant": r["variant"], "error": r["error"]} for r in rows if r.get("error")]
st.subheader("Errors"); st.dataframe(pd.DataFrame(errs) if errs else pd.DataFrame({"errors": ["none"]}))
