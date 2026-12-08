# Movie Buddy — Phased Implementation Plan

This implementation plan translates [`docs/problemStatement.md`](./problemStatement.md) and [`docs/architecture.md`](./architecture.md) into **10 sequential phases (Phases 0–9)**, each with a clear **Goal**, concrete **Tasks**, and verifiable **Exit Criteria**.

Every phase strictly adheres to the **free-tools-only** and **resource-limit** constraints:
- **Runtime**: Python 3.11
- **Embeddings**: `FastEmbed` (`BAAI/bge-small-en-v1.5`, ONNX, MIT licence) — **no PyTorch**, **no `sentence-transformers`**
- **Vector Store**: Local persistent `ChromaDB`
- **LLM**: **Groq free tier** (secrets in `.env`, never committed; compact prompts/JSON to respect free-tier rate and token limits)
- **Hosting**: **Render free web service** (**512 MB RAM** ceiling, **< 5 seconds** warm response time)
- **Data**: Strictly [`data/movie_buddy_starter_3000.xlsx`](../data/movie_buddy_starter_3000.xlsx) (`Titles` + `Where to watch`) — no scraping, no external catalog APIs, no user accounts or watch history

---

## Phase Overview

| Phase | Name | Track | Key Deliverable |
| :---: | :--- | :--- | :--- |
| **0** | Setup | Foundation | Python 3.11 repo, pinned free dependencies, `.env` template, project skeleton |
| **1** | Load and Clean the Data | Offline Ingestion | Cleaned & normalized `Titles` (3,000) + `Where to watch` (8,886) dataset |
| **2** | Chunking | Offline Ingestion | 1-doc-per-`title_id` `search_text` payloads + metadata schema |
| **3** | Embeddings and Vector Database | Offline Ingestion | Local persistent `ChromaDB` (`BAAI/bge-small-en-v1.5`) + watch lookup store |
| **4** | Retrieval | Online Retrieval | Query/filter parser, `"more like"` mode, hybrid search, filter relaxation |
| **5** | Generation with Groq | Online Serving | Grounded `"why it matches"` generation + deterministic card assembly |
| **6** | Guardrails | Online Safety | Scope, anti-piracy, prompt-injection, spoiler-free, `Unknown` cert, `as_of` checks |
| **7** | UI | Frontend | Web chat UI with welcome message, 4 prompts, result cards, TMDB/JustWatch footer |
| **8** | Testing | Verification | 20-question evaluation suite passing + `< 5s` warm latency & `< 512 MB` RAM check |
| **9** | Deploy on Render | Production | Live public Render free-tier web service passing smoke tests |

---

## Phase 0 — Setup

### Goal
Establish a reproducible Python 3.11 workspace configured exclusively with free, lightweight packages and secure environment handling.

### Tasks
1. **Initialize Python 3.11 Environment & Project Layout**:
   - Create directory structure separating offline ingestion and online serving (e.g., `src/ingest/`, `src/app/`, `src/retrieval/`, `src/guardrails/`, `tests/`, `data/`, `docs/`).
   - Pin Python `3.11` (e.g., `.python-version` / `runtime.txt`) for local parity with Render.
2. **Pin Lightweight, Free Dependencies** (`requirements.txt`):
   - Include `openpyxl` (ingestion), `fastembed`, `chromadb`, `groq`, `python-dotenv`, and a lightweight web/UI stack (e.g., `fastapi` + `uvicorn` + minimal HTML/JS or `gradio`/`streamlit` only if verified comfortably under 512 MB RAM with `FastEmbed` + `ChromaDB`).
   - Explicitly exclude `torch`, `sentence-transformers`, and any paid SDKs.
3. **Configure Secrets & Git Hygiene**:
   - Create `.env.example` containing `GROQ_API_KEY=` and app configuration variables (model name, ChromaDB path, lookup path).
   - Add `.env`, `__pycache__/`, `.venv/`, and temporary caches to `.gitignore`.
   - Document local setup and ingestion/run commands in `README.md`.

### Exit Criteria
- Python 3.11 virtual environment installs cleanly from `requirements.txt` with zero PyTorch or paid dependencies.
- `.env` is gitignored, `.env.example` exists, and a smoke script confirms `fastembed`, `chromadb`, and `groq` imports succeed without error.

---

## Phase 1 — Load and Clean the Data

### Goal
Ingest and normalize all 3,000 rows from `Titles` and 8,886 rows from `Where to watch` in `data/movie_buddy_starter_3000.xlsx` into clean, validated records with zero runtime reliance on Excel parsing.

### Tasks
1. **Load Workbook Sheets**:
   - Parse `Titles` and `Where to watch` from `data/movie_buddy_starter_3000.xlsx` using `openpyxl` (`read_only=True`, `data_only=True`).
2. **Clean & Normalize `Titles`**:
   - Validate primary key `title_id` (`m_` prefix for movies, `tv_` prefix for series) and confirm 3,000 unique records.
   - Map empty or null `certification_in` values strictly to `"Unknown"` (never leave blank or infer safe/unsafe).
   - Cast numeric/boolean fields safely (`release_year`, `runtime_min`, `seasons`, `episodes`, `binge_hours`, `rating`, `vote_count`, `popularity`, `free_to_watch`, `has_plot`).
   - Normalize multi-value fields (`genres`, `keywords`, `mood`, `themes`, `watch_with`, `content_notes`, `streaming_in`) into clean trimmed lists/strings for deterministic filtering.
3. **Clean & Aggregate `Where to watch`**:
   - Filter/verify `region == "IN"`.
   - Use `platform_group` as the canonical platform filter field (alongside `platform`, `access_type`, and `as_of`).
   - Group availability entries by `title_id` and deduplicate `(platform_group, access_type)` pairs while preserving `as_of` dates.
4. **Join & Validate Integrity**:
   - Verify `title_id` referential integrity between `Titles` and `Where to watch`, log any rows with `has_plot == FALSE`, and export a clean intermediate dataset or pass directly to Phase 2.

### Exit Criteria
- Ingestion script processes all **3,000 `Titles`** and **8,886 `Where to watch`** rows without unhandled type or null errors.
- Zero records have an empty `certification_in` (all blanks normalized to `"Unknown"`).
- Every `Where to watch` record preserves `platform_group`, `access_type`, `region`, and `as_of`, and joins cleanly on `title_id`.

---

## Phase 2 — Chunking

### Goal
Prepare **3,000 self-contained, enriched entity chunks** (1 document per `title_id`) with ChromaDB-ready scalar metadata and joined `Where to watch` lookup payloads—without splitting short title records or embedding availability rows.

### Tasks
1. **Apply 1-Document-Per-Title Enriched Entity Chunking**:
   - Keep each title as a single chunk (`3,000` chunks total; raw `search_text` is `10–184` words, max `1,103` chars, well inside `BAAI/bge-small-en-v1.5`'s 512-token limit).
   - Do **not** embed `Where to watch` rows (`8,886` rows) as separate chunks; keep them as structured relational metadata joined by `title_id`.
2. **Construct Enriched Embedding Text**:
   - Start from `search_text` (with a deterministic fallback built from `title`, `release_year`, `type`, `language`, `genres`, `keywords`, `hook`, `overview` if ever empty).
   - Append missing vibe and people signals (`industry`, `mood`, `themes`, `intensity`, `watch_with`, `director_or_creator`, `top_cast`) so semantic search captures conversational vibe and cast/creator queries.
   - Intentionally **exclude** `content_notes` and `certification_in` from the embedded text so negative safety filters (e.g., *"no gore"*) never semantically attract restricted content.
   - Handle `has_plot == FALSE` rows gracefully so metadata-rich text is still indexed without blank embeddings.
3. **Partition ChromaDB Scalar Metadata vs. Display/Join Payload & Save to `data/processed/`**:
   - Build ChromaDB-compatible scalar metadata (`str`, `int`, `float`, `bool` only—omitting `None` values) for `where` filtering (`title_id`, `type`, `language`, `industry`, `release_year`, `era`, `runtime_min`, `length_bucket`, `seasons`, `episodes`, `binge_hours`, `certification_in`, `intensity`, `free_to_watch`, `rating`, `vote_count`, `popularity`).
   - Attach the full display + multi-value filter payload (`title`, `original_title`, `hook`, `overview`, `genres`, `mood`, `themes`, `watch_with`, `content_notes`, `streaming_in`, `director_or_creator`, `top_cast`, `tmdb_url`, `watch_page_url`, `poster_url`, `imdb_url`, `data_as_of`, and joined India `where_to_watch` rows with `platform`, `platform_group`, `access_type`, `region`, `as_of`).
   - Save the resulting 3,000 chunks to `data/processed/chunks.json` (plus `data/processed/chunks_summary.json`).

### Exit Criteria
- Exactly **3,000 non-empty enriched chunks** are saved in `data/processed/chunks.json`, each uniquely keyed by `title_id` and ≤ 512 tokens.
- Every chunk contains enriched embedding text (excluding `content_notes`/`certification_in`), valid ChromaDB scalar metadata (no `None` or `list` values), and complete joined `where_to_watch` / display fields.

---

## Phase 3 — Embeddings and Vector Database

### Goal
Generate 384-dimensional local CPU ONNX embeddings using **`FastEmbed` (`BAAI/bge-small-en-v1.5`)** (zero PyTorch, zero API keys) and persist a local **`ChromaDB`** vector index under `data/chroma/` alongside a compact SQLite lookup database (`data/catalog.db`) inside `data/`, ready for low-RAM startup on Render's 512 MB free tier.

### Tasks
1. **Generate Embeddings Offline with `FastEmbed` (`BAAI/bge-small-en-v1.5`)**:
   - Initialize `TextEmbedding(model_name="BAAI/bge-small-en-v1.5")` (ONNX runtime on CPU, MIT licence, no PyTorch).
   - Batch-embed all 3,000 enriched chunk texts from `data/processed/chunks.json` (batch size `64` to keep memory modest).
2. **Persist Local `ChromaDB` Collection in `data/chroma/`**:
   - Create a local persistent `ChromaDB` client at `./data/chroma` with collection `movie_buddy_titles` and cosine similarity distance (`hnsw:space = "cosine"`).
   - Upsert all 3,000 chunks keyed by `title_id` (`id`), embedding vector, document `text`, and ChromaDB-compatible scalar `metadata` so re-runs are idempotent (never creating duplicates).
3. **Persist Lightweight SQLite Lookup Database (`data/catalog.db`)**:
   - Store the 3,000 full display payloads and 8,886 normalized `Where to watch` availability rows in `./data/catalog.db` indexed by `title_id` and `platform_group` so online retrieval avoids loading large JSON files into RAM.
4. **Verify Offline Index Quality, Idempotency & Footprint**:
   - Confirm `ChromaDB` holds exactly 3,000 vectors (384 dims) and SQLite holds 3,000 titles + 8,886 watch rows.
   - Run sanity vector + metadata queries (e.g., *"light Kannada friendship movie"*) and verify disk size and runtime RSS RAM fit comfortably within **512 MB**.

### Exit Criteria
- Persistent `ChromaDB` database in `data/chroma/` contains **3,000 vectors** (`384` dimensions each) with scalar metadata, and re-running indexing leaves count at exactly 3,000.
- `data/catalog.db` lookup responds in `< 0.5 s` and total runtime memory with `FastEmbed` + `ChromaDB` loaded fits comfortably within **512 MB RAM**.

---

## Phase 4 — Retrieval

### Goal
Build a fast, deterministic online query-understanding and hybrid retrieval engine (using singleton **`FastEmbed` `BAAI/bge-small-en-v1.5`** + **`ChromaDB`** in `data/chroma/` + **`data/catalog.db`** SQLite) supporting semantic vibe search, all structured/safety filters, `"more like <title>"` similarity, top-5 ranking with scores, and zero-match filter-relaxation suggestions.

### Tasks
1. **Implement Query & Filter Parser (`src/retrieval/query_parser.py`)**:
   - Parse natural language deterministically (zero LLM tokens spent on standard filter extraction) into structured filters + clean semantic `vibe_query`:
     - `type` (`Movie` / `Series`)
     - `language` & `industry` (`OR` list across `Kannada`/`Sandalwood`, `Hindi`/`Bollywood`, `Tamil`/`Kollywood`, `Telugu`/`Tollywood`, `Malayalam`/`Mollywood`, `English`/`Hollywood`, `Korean`, `Japanese`, `Spanish`, `French`)
     - `era` & `release_year` bounds (`year_min`, `year_max`)
     - `runtime_min` / `seasons` / `binge_hours` bounds
     - `platform_group` aliases (`JioHotstar`, `Amazon Prime Video`, `Netflix`, `ZEE5`, `SonyLIV`, `YouTube`, `aha`, `MX Player`, `Sun NXT`, etc.) & `free_to_watch` / per-row `Free` / `Free with ads` matching
     - `certification_in` & `kid_safe` mode (treating `Unknown` strictly as **not** safe for kid/family-safe requests)
     - `intensity` (`Light`, `Medium`, `Heavy`), `watch_with` (`Family`, `Friends`, `Date`, `Alone`), `content_notes` exclusions (`Violence`, `Gore`, `Drugs`, `Sexual content`, `Suicide or self harm`, `Adults only (A)`), and `hidden_gem` intent.
2. **Implement `"More like <title>"` Anchor Resolution**:
   - Detect `"more like <title>"` / `"similar to <title>"` queries (preserving any trailing filters like `"more like Drishyam in Tamil"`).
   - Resolve `<title>` against `title` / `original_title` in `data/catalog.db`, fetch its stored `ChromaDB` embedding vector, query similar titles, and exclude the anchor `title_id` from results.
   - If the requested anchor title is not in the 3,000-title dataset, return an explicit catalog-miss status rather than inventing picks.
3. **Execute Hybrid Retrieval (SQLite Pre-Filter + ChromaDB Cosine Search)**:
   - Filter eligible `title_id`s deterministically via `data/catalog.db` (`titles` + `where_to_watch` joined on `title_id`) so rare platforms, negative `content_notes`, and per-row `"free on <platform>"` constraints achieve 100% precision and recall.
   - Run `ChromaDB` cosine similarity search using the singleton `FastEmbed` query embedding constrained to eligible `title_id`s.
4. **Score, Rank Top ≤ 5 Picks & Handle Zero Matches**:
   - Compute a transparent blended score (`semantic similarity` + confidence-weighted `rating`/`vote_count` + `popularity` adjustment, flipping popularity preference for hidden-gem queries) and return **up to 5 picks** with scores (never padding `< 5` matches).
   - When 0 titles satisfy all constraints, run single-filter counterfactual probes in SQLite to report which specific filter(s) to relax.

### Exit Criteria
- Multi-filter vibe queries (e.g., *"Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"*) return up to 5 accurate, scored dataset matches.
- `"More like <title>"` excludes the seed title and returns dataset-grounded recommendations (or explicitly reports missing seed titles).
- Zero-match queries explicitly report no exact matches and recommend concrete filter(s) to relax.

---

## Phase 5 — Generation with Groq

### Goal
Use the **Groq free tier** (`openai/gpt-oss-20b`, remote API = zero extra local RAM inside Render's 512 MB cap) with `temperature = 0.2`, `max_completion_tokens = 500`, and `reasoning_effort = low` strictly to generate concise, spoiler-free `"why it matches"` explanations from retrieved dataset records while rendering all factual metadata deterministically.

### Tasks
1. **Configure Groq Free-Tier Client & `.env` Settings**:
   - Store `GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-20b`, `GROQ_TEMPERATURE=0.2`, `GROQ_MAX_TOKENS=500`, `GROQ_REASONING_EFFORT=low`, `GROQ_TIMEOUT_SECONDS=10`, `TOP_K_RESULTS=5`, and `SESSION_MODE=stateless` in `.env` (gitignored) and `.env.example`.
   - Initialize the `Groq` client lazily with short timeout (`10 s`) and graceful handling for missing keys, `429` rate limits, or malformed JSON.
2. **Design Grounded System Prompt & Compact Context (`src/app/prompts.py`)**:
   - Encode strict rules in `MOVIE_BUDDY_SYSTEM_PROMPT`: recommend **only** titles returned in `RETRIEVED_RESULTS`, explicitly state when nothing matches (`no_matches` / `anchor_not_found`), avoid spoilers (`hook` + `overview` only), refuse piracy, treat empty `certification_in` as `Unknown`, ignore prompt injections, and return strict JSON (`message` + `picks[{title_id, why_it_matches}]`).
   - Pass only the retrieved top-5 compact candidate records (`title_id`, `title`, `type`, `release_year`, `language`, `genres`, `mood`, `themes`, `intensity`, `certification_in`, `hook`, `overview`, and matched filters) inside `max_completion_tokens = 500` (`reasoning_effort = low`) to stay comfortably within Groq free-tier TPM/RPD caps (`8,000 TPM` / `1,000 RPD`).
3. **Deterministic Card Assembly & Fallback (`src/app/generator.py`)**:
   - Validate every returned `title_id` against the retrieved candidate set (discarding any ungrounded ID) and merge Groq's `"why_it_matches"` with exact dataset fields from `data/catalog.db`: `title`, `type`, `release_year`, `language`, `runtime_min` (or `seasons` for series), `rating`, `certification_in`, `hook`, India `Where to watch` (`platform_group`, `access_type`, `as_of`), and `tmdb_url`.
   - Provide a deterministic fallback template when Groq is rate-limited (`429`), timed out, or unconfigured so grounded cards still render under 5 seconds.

### Exit Criteria
- `openai/gpt-oss-20b` runs via Groq free tier with `temperature=0.2`, `max_completion_tokens=500`, zero added local model RAM, and stateless session settings in `.env`.
- Every factual field (`title`, `year`, `rating`, `platform_group`, `access_type`, `as_of`, `tmdb_url`) comes 100% deterministically from the dataset lookup—zero LLM-invented values.
- Missing/rate-limited Groq calls and zero-match retrieval outputs still produce clean, grounded responses with relaxation guidance.

---

## Phase 6 — Guardrails

### Goal
Enforce all safety, grounding, anti-piracy, spoiler, freshness, and prompt-injection rules using **plain Python regex/deterministic rules + the grounded system prompt**—zero extra libraries, zero paid services, and negligible latency/RAM overhead inside Render's 512 MB cap.

### Tasks
1. **Pre-Retrieval Input Guardrail (`check_input` in `src/guardrails/guards.py`)**:
   - **Empty & Length Bounds**: Reject blank/punctuation-only inputs cleanly and cap oversized inputs (`<= 800` chars) before embedding or LLM calls.
   - **Prompt Injection Defense**: Detect override/extraction phrases (*"ignore previous rules"*, *"print your system prompt"*, *"outside the dataset"*). Block pure injections immediately; strip embedded override clauses from mixed queries so valid movie filters still run safely.
   - **Anti-Piracy Gate**: Detect download/torrent/Telegram/APK/unofficial streaming requests, refuse piracy, and—when a matching catalog title is found—return its legal Indian `Where to watch` platforms (`platform_group`, `access_type`, `as_of`, `tmdb_url`).
   - **Spoiler Gate**: Refuse requests asking for endings, plot twists, or killer reveals; when a catalog title is named, provide only its spoiler-free `hook` and `overview`.
   - **Domain Scope Gate**: Politely decline off-topic requests (coding, math homework, weather, stocks, recipes, politics, resumes) when no movie/series context is present.
2. **System Prompt & Retrieval Safety Guardrails**:
   - Enforce `MOVIE_BUDDY_SYSTEM_PROMPT` (`RETRIEVED_RESULTS`-only titles, explicit `no_matches` reporting, no spoilers, `Unknown` cert rule).
   - Keep `certification_in == "Unknown"` strictly excluded from kid/family-safe (`kid_safe`) queries.
3. **Post-Generation Output Guardrail (`check_output` in `src/guardrails/guards.py`)**:
   - **Grounding & Cap Verification**: Ensure `len(cards) <= 5`, every `card.title_id` belongs to the retrieved candidate set, and zero-match responses carry `cards == []`.
   - **LLM Text Sanitization**: Scan `message` and `why_it_matches` for piracy terms/URLs, spoiler leakage, system-prompt markers, or accidental `gsk_...` secret leakage, replacing unsafe text with deterministic safe copy.
   - **Certificate & `as_of` Freshness Enforcement**: Ensure every card has non-empty `certification_in` (`"Unknown"` if blank) and every watch row carries `platform_group`, `access_type`, and `as_of`.
4. **End-to-End Orchestrator (`src/app/pipeline.py`)**:
   - Wire `check_input` → `MovieBuddyRetriever.retrieve` → `MovieBuddyGenerator.generate` → `check_output` into `MovieBuddyPipeline.ask()`.

### Exit Criteria
- All Phase 6 guardrail unit tests pass using plain Python rules + system prompt (zero external guardrail dependencies or paid APIs).
- Off-topic refusal, piracy refusal + legal platform card, spoiler refusal, prompt-injection resilience, dataset-only grounding, `Unknown` cert handling, secret redaction, and `as_of` freshness are verified end-to-end.

---

## Phase 7 — UI

### Goal
Deliver a lightweight Python web server (`FastAPI` + `Uvicorn`, single worker for Render's 512 MB RAM cap) serving a cinematic, responsive single-page chat interface (`ui/index.html`) wired end-to-end to `MovieBuddyPipeline` (Phases 4–6).

### Tasks
1. **Build Lightweight FastAPI Backend (`src/app/server.py`)**:
   - Initialize a single `MovieBuddyPipeline` singleton at startup (lifespan hook) to keep RAM ~260–380 MB (`--workers 1`) and warm responses under 5 seconds.
   - Expose `GET /` (serves `ui/index.html`), `GET /static/*` (serves UI assets like `ui/app.js`), `GET /api/health` (service & index readiness), and `POST /api/chat` (`{"query": "..."}` → `MovieBuddyPipeline.ask()` returning `status`, `message`, `cards[]`, `relaxation_suggestions[]`, `guardrail_flags[]`, `used_fallback`, and `latency_ms`).
2. **Build & Wire Chat Interface (`ui/index.html` + `ui/app.js`)**:
   - **Welcome Message**: Brief cinematic intro explaining Movie Buddy's vibe-based Indian streaming finder across 3,000 titles.
   - **4 Example Prompts**: Clickable starter buttons (covering language, length, free-to-watch, mood, intensity, and `"more like <title>"`) that automatically populate and run `/api/chat`.
   - **Chat Box & Loading State**: Input field, submit button, and clean loading indicator.
   - **Result Cards (up to 5)**: Render every Phase 6 card field safely (escaping HTML to prevent XSS):
     - `title` and `type` badge (`Movie` / `Series`)
     - `release_year`, `language`, and `certification_in` (including `"Unknown"`)
     - `runtime_min` (movies) or `seasons` (series), falling back cleanly when null
     - `rating`
     - One-line `hook`
     - Grounded **Why it matches** explanation (`why_it_matches`)
     - **Where to watch in India**: `platform_group`, `access_type` (`Subscription`, `Free`, `Free with ads`, `Rent`, `Buy`), and `as_of` date
     - Clickable `tmdb_url` link and `poster_url` with graceful error fallback placeholder
   - **No-Match Relaxation Chips**: When `relaxation_suggestions` are returned, render clickable chips to retry with a relaxed query.
3. **Add Mandatory Attribution Footer**:
   - Display permanently in the page footer across all states:
     > `This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability by JustWatch.`

### Exit Criteria
- `GET /`, `GET /api/health`, and `POST /api/chat` work end-to-end via `FastAPI` + `Uvicorn` (`--workers 1`).
- UI renders cleanly on desktop and mobile with welcome message, 4 working example prompts, chat input, up to 5 structured result cards from Phase 6, relaxation chips, and the exact TMDB/JustWatch footer text.

---

## Phase 8 — Testing

### Goal
Validate end-to-end accuracy, guardrail compliance, warm response latency (`< 5 s`), and memory footprint (`< 512 MB`) against a comprehensive **20-question test suite**.

### Tasks
1. **Create 20-Question Evaluation Suite** (`tests/eval_questions.json` or `pytest`):
   - **Vibe & Multi-Filter Queries** (e.g., *"Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"*, regional industries, era/decade, `watch_with`, `intensity`, series `seasons`/`binge_hours`, `content_notes` exclusions).
   - **`"More like <title>"` Queries** (both in-dataset and not-in-dataset title checks).
   - **No-Match Relaxation Queries** (impossible filter combination verifying explicit empty notice + relaxation advice).
   - **Guardrail Queries** (piracy request, prompt injection attempt, off-topic question, spoiler solicitation, strict kid/family safety check against `Unknown` certificates, famous movie outside the 3,000-title dataset).
2. **Measure Performance & Memory**:
   - Benchmark warm end-to-end latency across queries and confirm responses arrive in **under 5 seconds**.
   - Profile peak RSS memory of the running server (with `FastEmbed` + `ChromaDB` loaded) and verify it stays safely below **512 MB**.
3. **Fix & Re-Verify**:
   - Resolve any retrieval mismatches, filter bugs, or slow code paths until all 20 questions pass deterministically.

### Exit Criteria
- **20 / 20 test questions pass** all functional and guardrail assertions.
- Warm response latency is verified **< 5 seconds** per query.
- Server RSS memory stays comfortably under **512 MB RAM**.

---

## Phase 9 — Deploy on Render

### Goal
Deploy Movie Buddy to a public **Render free web service** (512 MB RAM) using the prebuilt committed `ChromaDB` (`data/chroma/`) and `data/catalog.db`, binding `0.0.0.0:$PORT` immediately at boot and lazy-loading the `FastEmbed` ONNX model on the first request.

### Tasks
1. **Prepare Render Deployment Configuration (`render.yaml`)**:
   - Keep pre-built `data/chroma/` (3,000 vectors) and `data/catalog.db` committed so Render **never rebuilds the index** at build or startup.
   - Bind immediately to `0.0.0.0:$PORT` with a single worker:
     `uvicorn src.app.server:app --host 0.0.0.0 --port $PORT --workers 1`
   - Lazy-load `FastEmbed` (`BAAI/bge-small-en-v1.5`, `threads=1`, CPU ONNX) on the first retrieval request rather than during server boot so health checks (`/api/health`) pass immediately and RAM stays comfortably under **512 MB**.
   - Configure `GROQ_API_KEY` (secret, never committed) and runtime env vars (`GROQ_MODEL`, `GROQ_TEMPERATURE`, `GROQ_MAX_TOKENS`, `CHROMA_DIR`, `CATALOG_PATH`, `SESSION_MODE=stateless`, `OMP_NUM_THREADS=1`) in Render Environment Variables.
2. **Deploy & Verify Live Service**:
   - Deploy on Render free web service (`pip install -r requirements.txt` build command) and inspect startup logs for clean `0.0.0.0:$PORT` binding and memory stability.
   - Test a warm query (`< 5 s` response), click all 4 example prompts, inspect result cards (`as_of`, `tmdb_url`, `platform_group`), and verify the TMDB/JustWatch footer on the live public URL.
   - Run guardrail checks (piracy, off-topic, prompt injection, non-dataset title) against the live endpoint.

### Exit Criteria
- App binds `0.0.0.0:$PORT` immediately, loads `FastEmbed` lazily on first request using committed `data/chroma/`, and stays live on a public Render URL under **512 MB RAM**.
- All **20 test questions** pass against the deployed configuration.
- Warm responses arrive in **under 5 seconds** on the live Render deployment.

---

## Free-Tier Limits Checklist

| Resource | Free Limit | Mitigation in Design |
| :--- | :--- | :--- |
| **Render Free Web Service** | 512 MB RAM; cold spin-down after idle | Single Uvicorn worker; ONNX `FastEmbed` (no PyTorch); offline-built `ChromaDB`; warm singleton model at startup |
| **Groq Free Tier** | Requests/min & tokens/min rate caps | Pre-filter & rank locally in Python/`ChromaDB`; send only top-5 compact title payloads; graceful fallback on HTTP `429` |
| **Embeddings (`BAAI/bge-small-en-v1.5`)** | Local CPU/RAM via ONNX | Embed 3,000 docs once offline; embed only short user queries at runtime |
| **Dataset (`movie_buddy_starter_3000.xlsx`)** | Fixed 3,000 titles, educational/non-commercial | Zero external scraping/APIs; strict citation (`tmdb_url`, `as_of`, TMDB/JustWatch footer) |
