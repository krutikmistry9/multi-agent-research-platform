# Streamlit Community Cloud deployment

1. Create a GitHub repository and upload this folder (not the ZIP itself).
2. In Streamlit Community Cloud, select the repository, branch `main`, and main file `frontend/streamlit_app.py`.
3. Select Python 3.11 if available.
4. Under Advanced settings -> Secrets, paste:

```toml
GEMINI_API_KEY = "REPLACE_WITH_REAL_KEY"
GEMINI_MODEL = "gemini-3-flash-preview"
# TAVILY_API_KEY = "OPTIONAL_KEY"
```

5. Deploy and test a short research query. Never commit `.env` or secrets.

Local run:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run frontend/streamlit_app.py
```

Notes: document retrieval is currently basic in-memory retrieval, not FAISS similarity search. Local documents and session files are ephemeral on Community Cloud. Model availability and API quota depend on your Gemini account.
