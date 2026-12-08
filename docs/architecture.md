# Movie Buddy — System Architecture

This document translates [`docs/problemStatement.md`](./problemStatement.md) into an end-to-end system architecture split into **Offline Ingestion** and **Online Retrieval & Serving**, designed to run entirely on **free tools** within **Render's 512 MB RAM** free web service limit and **< 5 seconds** warm response latency.

---

## 1. High-Level Architecture Overview

Movie Buddy separates heavy data preparation from lightweight runtime inference:

1. **Offline Ingestion** reads the single source workbook (`data/movie_buddy_starter_3000.xlsx`), cleans and normalizes all 3,000 titles and 8,886 India availability rows, generates ONNX embeddings via `FastEmbed`, and persists a local `ChromaDB` vector store alongside a fast metadata/availability lookup.
2. **Online Retrieval & Serving** loads the pre-built `ChromaDB` index and `FastEmbed` ONNX model once at startup, validates user queries against safety guardrails, extracts structured filters + vibe intent, runs hybrid vector/metadata retrieval, generates grounded explanations via the **Groq free tier**, and renders structured UI cards.

```mermaid
flowchart LR
    subgraph OFFLINE["Offline Ingestion Pipeline"]
        XLSX["Source Workbook<br/>movie_buddy_starter_3000.xlsx"] --> CLEAN["Clean & Normalize<br/>Titles + Where to Watch"]
        CLEAN --> EMB["FastEmbed ONNX<br/>BAAI/bge-small-en-v1.5"]
        EMB --> STORE["Persist Local Artifacts<br/>ChromaDB + Lookup Store"]
    end

    STORE -->|"Packaged / Mounted<br/>at Startup"| RUNTIME

    subgraph ONLINE["Online Retrieval & Serving (Render 512 MB RAM)"]
        USER["User Chat UI<br/>Welcome + 4 Prompts + Cards"] --> GUARD["Input Guardrails<br/>Scope, Anti-Piracy, Injection"]
        GUARD --> RUNTIME["Query Parser + Hybrid Retriever<br/>FastEmbed + ChromaDB"]
        RUNTIME --> GROQ["Groq LLM (Free Tier)<br/>Grounded 'Why It Matches'"]
        GROQ --> CARDS["Card Assembler & Output Checks<br/>Facts + Where to Watch + TMDB URL"]
        CARDS --> USER
    end
```

### Architectural Constraints (from Problem Statement)

- **Single Data Source**: Only `data/movie_buddy_starter_3000.xlsx` (`Titles` + `Where to watch`); zero scraping or external catalog APIs.
- **Free Tools Only**: Python 3.11, `FastEmbed` (`BAAI/bge-small-en-v1.5` ONNX, no PyTorch / `sentence-transformers`), local persistent `ChromaDB`, Groq free tier, Render free web service (512 MB RAM).
- **Strict Grounding & Safety**: Dataset-only picks (max 5), empty `certification_in` = `Unknown`, `platform_group` for platform filters, `as_of` freshness dates, anti-piracy, spoiler-free (`hook` + `overview` only), prompt injection defense.

---

## 2. Part 1 — Offline Ingestion Architecture

Offline ingestion executes during **Phases 1–3** (locally or during the build step) so the runtime web server never parses the `.xlsx` file or computes bulk embeddings for 3,000 titles under the 512 MB RAM cap.

```mermaid
flowchart TD
    A["Load Excel Workbook<br/>data/movie_buddy_starter_3000.xlsx"] --> B["Read Sheet: Titles<br/>3,000 rows, 39 columns"]
    A --> C["Read Sheet: Where to watch<br/>8,886 rows, 7 columns"]

    B --> D["Clean & Normalize Titles<br/>Empty certification_in → Unknown<br/>Cast numeric & boolean fields<br/>Validate title_id and has_plot"]
    C --> E["Clean & Aggregate Availability<br/>Filter region = IN<br/>Group by title_id & platform_group<br/>Preserve access_type & as_of"]

    D --> F["Build Document Payloads<br/>1 document per title_id<br/>Text = search_text<br/>Metadata = filter & display fields"]
    E --> F

    F --> G["Generate 384-dim Embeddings<br/>FastEmbed ONNX<br/>BAAI/bge-small-en-v1.5"]
    G --> H["Persist Vector Index<br/>Local ChromaDB Collection"]
    E --> I["Persist Watch Lookup<br/>Normalized availability by title_id"]
    D --> I
```

### 2.1 Data Loading & Cleaning (Phase 1)

1. **Read Source Sheets**:
   - `Titles` (3,000 rows): `title_id` (`m_` for movies, `tv_` for series), format (`type`), language/industry, release year/era, runtime/seasons/episodes/`binge_hours`, `certification_in`, vibe fields (`genres`, `keywords`, `mood`, `themes`, `intensity`, `watch_with`, `content_notes`), narrative fields (`hook`, `overview`, `search_text`, `has_plot`), ranking signals (`rating`, `vote_count`, `popularity`), and links (`tmdb_url`, `watch_page_url`, `poster_url`, `imdb_url`).
   - `Where to watch` (8,886 rows): `title_id`, `platform`, `platform_group`, `access_type` (`Subscription`, `Free`, `Free with ads`, `Rent`, `Buy`), `region` (`IN`), and `as_of`.
2. **Normalization Rules**:
   - **Certificates**: Map missing/blank `certification_in` values strictly to `"Unknown"`. Never infer safety or age-appropriateness from an empty value.
   - **Platform Names**: Normalize platform filtering on `platform_group` (e.g., `Netflix`, `Amazon Prime Video`, `JioHotstar`, `ZEE5`, `SonyLIV`, `aha`, `Sun NXT`, `YouTube`, `Prime Video add on`).
   - **Types & Missing Values**: Parse numeric fields (`release_year`, `runtime_min`, `seasons`, `episodes`, `binge_hours`, `rating`, `vote_count`, `popularity`), normalize `free_to_watch` to boolean, and standardize multi-value string fields (`genres`, `themes`, `watch_with`, `content_notes`, `streaming_in`) for deterministic filtering.
   - **Freshness & Quality**: Retain `data_as_of` and per-row `as_of` dates; flag `has_plot == FALSE` rows so retrieval still handles metadata filters cleanly without crashing on empty overviews.

### 2.2 Document Representation / Chunking (Phase 2)

- **Granularity**: **1 document per `title_id`** (3,000 total documents). Because each title's `search_text` is already a compact, curated representation combining title, year, language, genres, keywords, `hook`, and `overview`, splitting into smaller chunks would fragment title context and hurt vibe matching.
- **Embedding Input**: Use the pre-built `search_text` column directly (falling back to a formatted concatenation of `title`, `type`, `language`, `genres`, `keywords`, `hook`, and `overview` if ever blank).
- **Attached Metadata**: Store filterable scalar/normalized fields in ChromaDB metadata (e.g., `title_id`, `type`, `language`, `industry`, `release_year`, `era`, `runtime_min`, `length_bucket`, `seasons`, `binge_hours`, `certification_in`, `intensity`, `free_to_watch`, `rating`, `popularity`) and store the complete display + `Where to watch` records in a lightweight keyed lookup (e.g., SQLite or JSON indexed by `title_id`) so multi-value fields (`content_notes`, `watch_with`, `platform_group` + `access_type` + `as_of`) can be filtered and joined deterministically.

### 2.3 Embeddings & Vector Store Persistence (Phase 3)

- **Embedding Model**: `FastEmbed` running `BAAI/bge-small-en-v1.5` via ONNX Runtime (MIT licence, 384 dimensions). Avoids PyTorch and `sentence-transformers` entirely to stay well below Render's 512 MB RAM ceiling.
- **Vector Store**: `ChromaDB` configured in local persistent mode (cosine similarity space) storing embeddings, `search_text`, and filter metadata.
- **Idempotency**: Key each ChromaDB record by `title_id` so re-running ingestion updates cleanly without duplicating any of the 3,000 titles.

---

## 3. Part 2 — Online Retrieval & Serving Architecture

Online retrieval handles each user chat message at runtime within a **< 5 second** warm latency budget.

```mermaid
flowchart TD
    Q["User Message<br/>Natural Language Query"] --> G1["Pre-Retrieval Guardrails<br/>1. Prompt injection check<br/>2. Movies/series scope check<br/>3. Piracy request check"]

    G1 -->|"Off-topic / Injection"| REFUSE["Polite Refusal<br/>Stay within movie/series scope"]
    G1 -->|"Piracy intent"| PIRACY["Anti-Piracy Refusal<br/>Offer legal Indian platforms<br/>from dataset if title found"]
    G1 -->|"Valid query"| PARSE["Query Understanding<br/>Extract structured filters,<br/>avoided content, vibe text,<br/>and 'more like' anchor"]

    PARSE -->|"Standard vibe query"| EMBQ["Embed Vibe Query<br/>FastEmbed ONNX"]
    PARSE -->|"'More like title' query"| LOOKUP["Resolve Anchor Title<br/>Fetch anchor embedding & traits<br/>Exclude anchor from results"]

    EMBQ --> RET["Hybrid Retrieval<br/>ChromaDB vector search +<br/>metadata & Where-to-watch filters"]
    LOOKUP --> RET

    RET --> CHECK{"At least 1<br/>match found?"}
    CHECK -->|"Yes (1 to 5 picks)"| RANK["Rank & Select Top <= 5<br/>Semantic similarity +<br/>rating / vote_count / popularity"]
    CHECK -->|"No (0 matches)"| RELAX["Filter Relaxation Probe<br/>Identify tightest constraint<br/>Suggest filter(s) to relax"]

    RANK --> LLM["Groq Free-Tier LLM<br/>Generate 'why it matches'<br/>Strictly from hook + overview"]
    LLM --> POST["Post-Generation Grounding<br/>Verify title_ids in retrieved set<br/>Attach exact watch options & as_of<br/>Inject TMDB URL"]
    POST --> UI["Render Result Cards<br/>+ TMDB / JustWatch Footer"]
    RELAX --> UI
```

### 3.1 Request Sequence & Component Boundaries

```mermaid
sequenceDiagram
    participant U as User Web UI
    participant G as Guardrail Gate
    participant P as Query & Filter Parser
    participant R as ChromaDB & Watch Store
    participant L as Groq LLM Free Tier

    U->>G: Send chat prompt
    G->>G: Check scope, piracy, prompt injection
    alt Blocked request
        G-->>U: Polite refusal / legal platform guidance
    else Allowed request
        G->>P: Forward sanitized query
        P->>P: Extract filters, exclusions, vibe, more-like anchor
        P->>R: Embed query with FastEmbed & apply filters
        R-->>P: Return up to 5 candidates & watch rows
        alt 0 matches
            P-->>U: No exact match & suggested filter to relax
        else 1 to 5 matches
            P->>L: Send retrieved facts (hook, overview, filters)
            L-->>P: Return grounded why-it-matches per title_id
            P-->>U: Render up to 5 cards, as_of & TMDB link
        end
    end
```

### 3.2 Online Components Detail

#### A. Guardrails & Policy Enforcement (Phase 6)
- **Pre-Retrieval Gate**:
  - **Scope Filter**: Reject non-entertainment queries (coding, general trivia, politics, etc.).
  - **Anti-Piracy Filter**: Detect requests for torrents, Telegram links, APK downloads, or unofficial free streams of paid titles; refuse and, when a title exists in the dataset, point to its legal Indian `Where to watch` platforms.
  - **Prompt Injection Defense**: Isolate user text inside strict delimiters and treat it purely as search input—never allow user text to modify system instructions, reveal prompts, or bypass dataset-only rules.
- **Data & Output Guardrails**:
  - **Dataset-Only Guarantee**: The LLM never chooses titles from parametric memory; it only receives the retrieved `title_id` payloads from `ChromaDB` and a post-check rejects any ungrounded `title_id`.
  - **Spoiler-Free**: Only `hook` and `overview` are supplied to the LLM—no plot twists or endings.
  - **Unknown Certificate Safety**: Titles with `certification_in == "Unknown"` are never assumed safe when the user requests kid/family-safe filtering; only explicit safe certificates (`U`, `UA` as appropriate) satisfy strict safety requests.
  - **Freshness**: Every streaming availability line includes the `as_of` date from `Where to watch`.

#### B. Query Understanding & Filter Extraction (Phase 4)
- **Structured Filters**: Maps natural-language cues to dataset columns:
  - `language` / `industry` (e.g., `"Kannada or Hindi"` → `language in ["Kannada", "Hindi"]`)
  - `type` (`Movie` vs `Series`)
  - `era` / `release_year` (e.g., `"90s"` → `era == "1990s"`)
  - `runtime_min` / `length_bucket` / `seasons` / `binge_hours` (e.g., `"under 2 hours"` → `runtime_min <= 120`)
  - `platform_group` (e.g., `"Netflix"`, `"JioHotstar"`, `"Amazon Prime Video"`)
  - `free_to_watch` / `access_type` (`"free to watch"` → `free_to_watch == True` or `access_type in ["Free", "Free with ads"]`)
  - `certification_in`, `intensity` (`Light`, `Medium`, `Heavy`), `watch_with` (`Alone`, `Friends`, `Family`, `Date`)
  - Negative constraints mapped to `content_notes` exclusions (e.g., `"no gore or violence"` → exclude matching `content_notes`)
- **`"More like <title>"` Mode**: Matches `<title>` against `Titles` (`title` / `original_title`), retrieves its stored vector/traits as the search query, applies any additional user filters, and excludes the seed title from the output.

#### C. Hybrid Retrieval, Re-Ranking & Filter Relaxation (Phase 4)
1. **Vector Search**: Embed the semantic vibe phrase with the singleton `FastEmbed` instance and query `ChromaDB` (fetching a candidate pool, e.g., top 25–40 matches passing scalar metadata filters).
2. **Deterministic Post-Filtering**: Join `Where to watch` on `title_id` to verify `platform_group` and `access_type` constraints, and apply multi-value exclusions (`content_notes`, `watch_with`, `themes`).
3. **Scoring & Selection**: Combine semantic similarity with dataset quality signals (`rating`, `vote_count`, `popularity`) and cap results at **5 picks**.
4. **No-Match Relaxation**: If 0 candidates survive, run lightweight counterfactual checks removing one constraint at a time (e.g., `platform_group`, `free_to_watch`, `runtime_min`, or `language`) to tell the user explicitly that nothing matched and recommend the exact filter(s) to relax.

#### D. Grounded Generation with Groq (Phase 5)
- Uses the **Groq free tier** solely for:
  1. Optional structured filter extraction (fast JSON mode) when regex/rule parsing needs disambiguation.
  2. Generating a concise, spoiler-free **"why it matches"** explanation for each of the retrieved picks (up to 5).
- **Deterministic Fact Rendering**: Display fields (`title`, `type`, `release_year`, `language`, `runtime_min`/`seasons`, `rating`, `hook`, `Where to watch` platform + `access_type` + `as_of`, and `tmdb_url`) are populated directly from the verified dataset records rather than regenerated by the LLM, eliminating fabricated ratings, years, or links.

#### E. Web UI & Card Output (Phase 7)
- **Welcome Message**: Explains Movie Buddy's vibe-based Indian streaming search across 3,000 titles.
- **4 Example Prompts**: One-click starter queries showcasing language, length, free-to-watch, mood, and `"more like"` capabilities.
- **Chat Box & Result Cards**: Displays up to 5 cards containing title, Movie/Series badge, year, language, runtime or seasons, rating, one-line hook, why it matches, India legal watch options (`platform_group`, `access_type`, `as_of`), and clickable `tmdb_url`.
- **Mandatory Footer**:
  > This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability by JustWatch.

---

## 4. Runtime Resource, Latency & Deployment Architecture (Phases 8–9)

### 4.1 Memory Budget (Render Free Tier — 512 MB RAM)

| Component | Strategy | Expected Memory Profile |
| :--- | :--- | :--- |
| **Python 3.11 + Web Framework** | Lightweight ASGI/WSGI app (e.g., FastAPI or Flask) | ~50–70 MB |
| **Embeddings (`FastEmbed` ONNX)** | Single global model instance (`BAAI/bge-small-en-v1.5`), no PyTorch | ~130–180 MB |
| **Vector Store (`ChromaDB`)** | Pre-built persistent index (3,000 vectors × 384 dims) | ~60–100 MB |
| **Metadata & Watch Store** | Compact indexed SQLite / JSON lookup | ~15–30 MB |
| **Total Steady-State RAM** | Leaves headroom inside 512 MB limit | **~255–380 MB** |

### 4.2 Warm Latency Budget (< 5 Seconds Target)

| Stage | Target Latency |
| :--- | :---: |
| Input guardrails + rule/LLM filter extraction | ~0.1–0.6 s |
| Query embedding (`FastEmbed` ONNX, warm singleton) | ~0.05–0.15 s |
| `ChromaDB` query + deterministic `Where to watch` join | ~0.05–0.15 s |
| Groq free-tier grounded explanation generation | ~0.8–2.0 s |
| Card assembly + post-check validation | < 0.05 s |
| **Total Warm End-to-End Response** | **~1.1–3.0 s (< 5 s target)** |

### 4.3 Security, Secrets & Verification

- **Secrets Management**: Store `GROQ_API_KEY` in local `.env` (gitignored) and configure via Render environment variables—never commit secrets.
- **Verification Gate (Phase 8–9)**:
  - Automated/manual evaluation suite of **20 test questions** covering vibe matching, multi-filter queries, `"more like <title>"`, empty-match filter relaxation, anti-piracy, spoiler protection, `Unknown` certificate handling, off-topic rejection, and prompt injection.
  - Deployed and verified live on a public Render URL with warm responses under 5 seconds.
