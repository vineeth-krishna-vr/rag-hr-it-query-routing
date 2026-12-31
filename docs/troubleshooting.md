# Troubleshooting

Common setup issues and how to fix them.

## "No API key" / authentication errors

- Copy `.env.example` to `.env` and set `GROQ_API_KEY` (or
  `GEMINI_API_KEY`) in it. The Streamlit app reads the key from `.env`.
- If you use `agent_core.py` directly, pass the key from your environment
  (`os.environ["GROQ_API_KEY"]`) — never hard-code it in source.
- Restart Streamlit after editing `.env`; a running app keeps the old
  environment.

## Empty or irrelevant answers from retrieval

- Run the one-time seed first: `python data_setup.py`. Without it, ChromaDB
  has no policy documents to retrieve from.
- Check the reasoning trace and KPIs in the UI: low retrieval confidence
  usually means the question is outside the seeded policies, or your own
  documents were not ingested yet.
- Try one of the sample questions in `docs/example-queries.md` to confirm
  the pipeline itself is working before debugging your own data.

## ChromaDB errors or a corrupted local database

- The local database lives in a `chroma_db/` folder next to
  `agent_core.py` and is not committed to this repository.
- If it gets into a bad state, stop the app, delete the `chroma_db/`
  folder, then re-run `python data_setup.py` to recreate it from scratch.

## Dependency install problems

- Install into a fresh virtual environment:
  `python -m venv .venv`, activate it, then
  `pip install -r requirements.txt`.
- SentenceTransformers downloads the `all-MiniLM-L6-v2` model on first use,
  so the first run needs internet access and takes longer than later runs.

## Streamlit app does not start

- Run it from the repository root so `app.py` can find `agent_core.py`:
  `streamlit run app.py`.
- If the port is already in use, pick another one:
  `streamlit run app.py --server.port 8502`.
