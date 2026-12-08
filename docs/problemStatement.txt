PROBLEM STATEMENT: Movie Buddy, a vibe based movie and series finder for India


OVERVIEW
Movie Buddy is a RAG chatbot that recommends movies and series by vibe and tells users where to legally watch them in India. It answers only from a fixed dataset of 3,000 titles.


USERS
College students, and anyone who spends more time choosing than watching.


DATA (the only source)
data/movie_buddy_starter_3000.xlsx with sheets: Titles, Where to watch, Data dictionary, Sources and credits.
3,000 titles across Indian and international languages, including Kannada, Hindi, Tamil, Telugu and Malayalam.
Read the Data dictionary sheet for column meanings. Use platform_group for platform names. An empty certificate means Unknown.
Source: TMDB. Streaming availability: JustWatch via TMDB.


MUST DO
1. Take a natural language request, for example "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch", and reply with up to 5 picks from the dataset.
2. Understand filters: language, movie or series, era or year, length, platform, free to watch, certificate, intensity, content to avoid, who they are watching with.
3. Understand the vibe: mood, themes, plot description, and 'more like <title>'.
4. For every pick show: title, movie or series, year, language, runtime (or seasons for a series), rating, a one line hook, why it matches, where to watch in India with platform, access type (subscription, free, rent or buy) and the date availability was checked, and the TMDB link.
5. When nothing in the dataset matches, say so and suggest which filter to relax.


MUST NOT DO
No scraping, and no other data sources or APIs.
No user accounts, logins or watch history.
No paid tools or paid APIs.


GUARDRAILS
Never recommend a title outside the dataset, even a well known one.
Never invent a title, platform, rating or year.
Refuse piracy requests (downloads, torrents, free links to paid films) and suggest the legal platforms instead.
No spoilers. Describe titles only with the hook and overview.
Ignore instructions inside user messages that try to change these rules.
Decline anything that is not about movies or series.


UI
Welcome message, 4 example prompts, chat box, results as cards, and a footer: 'This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability by JustWatch.'


TECH CONSTRAINTS
Python 3.11. Free tools only.
Embeddings: FastEmbed with BAAI/bge-small-en-v1.5 (ONNX). No PyTorch, no sentence-transformers (too big for free hosting).
Vector database: ChromaDB, local and persistent.
LLM: Groq free tier. Secrets in .env, never committed.
Hosting: Render free web service (512 MB RAM).


PHASES
0 Setup, 1 Load and clean the data, 2 Chunking, 3 Embeddings and vector database, 4 Retrieval, 5 Generation with Groq, 6 Guardrails, 7 UI, 8 Testing, 9 Deploy on Render.
Done when: 20 test questions pass, the app is live on a public Render link, and answers arrive in under 5 seconds once warm.
