# Movie Buddy

Vibe-based movie and series finder for India, grounded strictly in `data/movie_buddy_starter_3000.xlsx` and built with free tools (`Python 3.11`, `FastEmbed` ONNX `BAAI/bge-small-en-v1.5`, `ChromaDB`, `Groq` free tier, and `FastAPI`).

## Project Structure

```text
moviebuddy/
├── data/                # Source workbook (movie_buddy_starter_3000.xlsx) and local artifacts
├── docs/                # Problem statement, architecture, and phased implementation plan
├── src/
│   ├── ingest/          # Offline ingestion, cleaning, chunking, and vector indexing
│   ├── retrieval/       # Query parsing, hybrid ChromaDB search, and ranking
│   ├── guardrails/      # Scope, anti-piracy, prompt injection, and grounding checks
│   └── app/             # FastAPI web app and chat UI
├── tests/               # Smoke tests and 20-question evaluation suite
├── .env.example         # Environment variable template (copy to .env; never commit .env)
├── .gitignore           # Excludes .env, .venv/, caches, and generated vector DB artifacts
├── .python-version      # Pinned Python 3.11
└── requirements.txt     # Free, lightweight dependencies (no PyTorch)
```

## Setup (Windows PowerShell)

1. Create and activate the Python 3.11 virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```powershell
   Copy-Item .env.example .env
   # Add your GROQ_API_KEY in .env
   ```
4. Run the Phase 0 smoke test:
   ```powershell
   python -m unittest tests.test_phase0_setup -v
   ```

## Attribution

> This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability by JustWatch.
