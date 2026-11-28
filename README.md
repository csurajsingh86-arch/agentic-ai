# Hindi RAG

A small Streamlit app that answers questions using PDF and TXT documents in the `data` folder. It uses Groq for chat and Cohere's multilingual embedding API. The vector index is built in memory when the app starts. No documents are included yet.

## Run locally

Requires Python 3.14 or newer. In Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your keys to `.env`, place PDF or TXT files in `data`, then start the app:

```powershell
streamlit run app.py
```

## Environment variables

- `GROQ_API_KEY`: Groq chat access.
- `COHERE_API_KEY`: Cohere multilingual embeddings. Using an API keeps a large embedding model off Render's limited memory.

## Render

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Python: 3.14, matching `.python-version` and `pyproject.toml`.

Add `GROQ_API_KEY` and `COHERE_API_KEY` as Render environment variables. Include only documents you are allowed to publish in the repository; the app reads files from `data` relative to the project root.
