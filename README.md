# Intelligent PR Reviewer (SW403 course project, Fall 2026)

Author: Mohamed Darwish (ID 202201273). Studies how often LLM-written pull-request review comments are valid vs.
hallucinated, and whether repository context (RAG) and a validator agent reduce hallucination.

| Variant | Pipeline |
|---|---|
| A | plain LLM prompt on the diff |
| B | A + retrieved repository context (TF-IDF RAG over changed files / guidelines) |
| C | B + second **validator agent** that drops unsupported comments (optional LangGraph wiring) |

Only pre-trained models are used (no training).

## 1. Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then edit .env (see below)
python -m unittest tests.test_core -v                   # core logic tests (no LLM needed)
pytest tests/test_api.py                                # API tests (mock LLM)
```
Pick an LLM in `.env`: free local **Ollama** (`ollama pull qwen2.5-coder:7b`), or any OpenAI-compatible API, or Anthropic.
`LLM_PROVIDER=mock` is an offline stub for tests only. **Never use mock results in your report.**

## 2. Run the API (FastAPI)
```bash
uvicorn app.main:app --reload       # docs: http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/review -H "Content-Type: application/json" \
  -d '{"title":"t","variant":"C","diff":"<unified diff>"}'
```
Response: `{variant, comments:[{file,line,severity,comment}], meta:{latency_s, usage, dropped_by_validator,...}}`.

## 3. Build the dataset
```bash
# real PRs with human inline review comments (use permissive-license repos; the script prints the license)
python data/fetch_prs.py --repo owner/name --max-prs 30 --out data/prs.jsonl     # repeat for 3-4 repos
# optional: CodeReviewer benchmark (Zenodo, Comment_Generation) as extra/baseline data
python data/prepare_codereviewer.py --inp msg-test.jsonl --out data/cr_prs.jsonl --max 100
```
Each PR gets a deterministic `split` (`tune` ~30% / `test` ~70%). Tune prompts on `tune` only; report on `test`.
`data/sample_prs.jsonl` is a tiny **synthetic** smoke-test set, not for results.

## 4. Run the experiment (resumable, logs errors)
```bash
python -m eval.run_experiment --data data/prs.jsonl --split test --variants A B C --name run1
```
Outputs `results/run1.jsonl` (+ `.log`). Auto-checker flags comments citing missing files, lines outside the diff,
or backticked identifiers not present in the PR/context.

## 5. Manual labeling (blinded) and analysis
```bash
python -m eval.make_label_sheet --results results/run1.jsonl --data data/prs.jsonl --out results/label_sheet.csv
# fill 'label' (valid | hallucinated | unhelpful) and 'actionability' (1-5); variant is hidden to avoid bias
# after >= 3 days re-label rows marked relabel_later=yes in 'label_pass2'
python -m eval.analyze --results results/run1.jsonl --labels results/label_sheet.csv
```
Metrics: precision of valid comments, manual and automatic hallucination rate, location recall of human-flagged issues
(same file, +-3 lines), TF-IDF similarity to human comments, actionability, token/latency cost, PR-level bootstrap 95% CIs,
paired bootstrap differences between variants, intra-rater Cohen's kappa.

## 6. Dashboard
```bash
streamlit run dashboard/app.py
```

## 7. Multi-agent workflow (optional bonus)
`USE_LANGGRAPH=1` in `.env` runs variant C through `app/graph.py` (LangGraph: prepare -> retrieve -> reviewer agent -> validator agent).

## Notes on validity (state these in the paper)
- Human comments are not an exhaustive list of issues: "recall" is recall of *human-flagged* issues; precision comes from manual labels.
- Auto-flags are a heuristic; manual labels are the reference. Single labeler: agreement between two passes is reported.
- Long diffs are truncated (`MAX_DIFF_CHARS`); PRs above the fetch limit are skipped.
- Record the model name, temperature (0), prompt version (`app/config.py`), and dataset licenses.

## AI tools declaration
Claude (Anthropic) helped generate the initial project scaffold and documentation; the author reviewed and tested it.
