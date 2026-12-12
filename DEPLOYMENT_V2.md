# Multi-Agent Research Platform v2 — setup and limits

## Local setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
streamlit run frontend/streamlit_app.py
```

Set `GEMINI_API_KEY` and a **currently available** `GEMINI_MODEL` in `.env`. Check models in AI Studio if you receive a 404. Set `TAVILY_API_KEY` for web search. FAISS uses the Gemini embedding model `gemini-embedding-001` (override with `GEMINI_EMBEDDING_MODEL`). Set `MAX_RESEARCH_RETRIES=0` to disable extra LLM calls. `MIN_SUPPORTED_RATIO=0.65` is an LLM-judged threshold, not a calibrated accuracy measure.

## Deployment

Push to GitHub excluding `.env` and use Streamlit Community Cloud with main file `frontend/streamlit_app.py`, Python 3.11, and the same environment variables as TOML secrets. Local index and sessions are temporary and may disappear on restart. Avoid confidential PDFs in a public demo; uploaded content is sent to the embedding API.

## Evaluation

Run `python -m benchmarks.run` from project root to create `benchmarks/results.csv`. It consumes API calls. The included three questions are smoke tests, **not** a 50–100 question benchmark. Build a gold set with 50–100 diverse questions and human-annotated source passages, claim labels and citation references. Report precision@k / recall@k for retrieval, human-reviewed claim support, citation precision, p50/p95 latency and token-based costs. Never claim improvement without measuring against a matched single-agent baseline. The automated support ratio is an LLM judgment, not validated factual accuracy.

## Known limitations

- Claim extraction and evidence entailment are LLM-judged and can be wrong.
- Only a limited number of source passages are inspected; citation labels do not guarantee correctness.
- The benchmark runner currently measures the multi-agent path only; a comparable single-agent baseline and labeled dataset remain to be implemented.
- Cost estimates require collecting API usage metadata and pricing, which is not implemented.
- The FAISS index is in memory; it is not isolated across users if the orchestrator is shared.
- Web source snippets may be short; no full-page verification is performed.
