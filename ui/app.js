(() => {
  const form = document.getElementById("chat-form");
  const input = document.getElementById("query-input");
  const submitBtn = document.getElementById("submit-btn");
  const loadingEl = document.getElementById("loading-state");
  const conversationEl = document.getElementById("conversation-area");
  const userBubbleEl = document.getElementById("user-question");
  const assistantMsgEl = document.getElementById("assistant-message");
  const metaBadgeEl = document.getElementById("response-meta");
  const relaxAreaEl = document.getElementById("relaxation-area");
  const cardsGridEl = document.getElementById("results-grid");
  const exampleButtons = document.querySelectorAll(".example-chip");

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function accessBadgeClass(accessType) {
    const lower = (accessType || "").toLowerCase();
    if (lower.includes("free")) return "badge-free";
    if (lower.includes("subscription")) return "badge-sub";
    return "badge-rent";
  }

  function formatDuration(card) {
    if (card.type === "Series") {
      if (card.seasons !== null && card.seasons !== undefined) {
        const s = Number(card.seasons);
        return `${s} ${s === 1 ? "Season" : "Seasons"}`;
      }
      if (card.runtime_min !== null && card.runtime_min !== undefined) {
        return `${card.runtime_min} min/ep`;
      }
      return "Series";
    }
    if (card.runtime_min !== null && card.runtime_min !== undefined) {
      return `${card.runtime_min} min`;
    }
    return "Runtime N/A";
  }

  function renderPoster(card) {
    if (card.poster_url) {
      return `
        <div class="poster-wrap">
          <img
            src="${escapeHtml(card.poster_url)}"
            alt="${escapeHtml(card.title)} poster"
            loading="lazy"
            onerror="this.parentElement.innerHTML='<div class=&quot;poster-fallback&quot;><span>🎬</span><small>No Poster</small></div>'"
          />
        </div>
      `;
    }
    return `<div class="poster-wrap"><div class="poster-fallback"><span>🎬</span><small>No Poster</small></div></div>`;
  }

  function renderWatchRow(w) {
    const cls = accessBadgeClass(w.access_type);
    return `
      <div class="watch-pill ${cls}">
        <span class="watch-platform">${escapeHtml(w.platform_group)}</span>
        <span class="watch-access">${escapeHtml(w.access_type)}</span>
        <span class="watch-date">Checked ${escapeHtml(w.as_of)}</span>
      </div>
    `;
  }

  function renderCard(card) {
    const ratingText =
      card.rating !== null && card.rating !== undefined
        ? `★ ${Number(card.rating).toFixed(1)}`
        : "★ N/A";
    const yearText = card.release_year ? escapeHtml(card.release_year) : "Year N/A";
    const langText = card.language ? escapeHtml(card.language) : "Unknown";
    const certText = escapeHtml(card.certification_in || "Unknown");
    const hookHtml = card.hook
      ? `<p class="card-hook">“${escapeHtml(card.hook)}”</p>`
      : "";
    const watchHtml =
      card.where_to_watch && card.where_to_watch.length
        ? card.where_to_watch.map(renderWatchRow).join("")
        : `<span class="watch-empty">No India streaming listings found in dataset.</span>`;
    const tmdbLink = card.tmdb_url
      ? `<a class="tmdb-link" href="${escapeHtml(card.tmdb_url)}" target="_blank" rel="noopener noreferrer">View on TMDB ↗</a>`
      : "";

    return `
      <article class="movie-card">
        ${renderPoster(card)}
        <div class="card-body">
          <div class="card-header">
            <div class="title-group">
              <h3 class="card-title">${escapeHtml(card.title)}</h3>
              <span class="type-badge">${escapeHtml(card.type)}</span>
            </div>
            <span class="rating-pill">${ratingText}</span>
          </div>

          <div class="card-meta">
            <span>${yearText}</span>
            <span>•</span>
            <span>${langText}</span>
            <span>•</span>
            <span>${escapeHtml(formatDuration(card))}</span>
            <span>•</span>
            <span class="cert-badge ${certText === "Unknown" ? "cert-unknown" : ""}">Cert: ${certText}</span>
          </div>

          ${hookHtml}

          <div class="why-box">
            <span class="why-label">Why it matches</span>
            <p>${escapeHtml(card.why_it_matches)}</p>
          </div>

          <div class="watch-section">
            <span class="watch-label">Where to watch in India</span>
            <div class="watch-list">${watchHtml}</div>
          </div>

          <div class="card-footer">${tmdbLink}</div>
        </div>
      </article>
    `;
  }

  function renderRelaxations(suggestions) {
    if (!suggestions || !suggestions.length) {
      relaxAreaEl.hidden = true;
      relaxAreaEl.innerHTML = "";
      return;
    }
    relaxAreaEl.hidden = false;
    relaxAreaEl.innerHTML = `
      <p class="relax-title">Try relaxing one of these filters:</p>
      <div class="relax-chips">
        ${suggestions
          .map(
            (s) =>
              `<span class="relax-chip">Relax ${escapeHtml(s.label)} (${escapeHtml(s.matching_count)} matches)</span>`
          )
          .join("")}
      </div>
    `;
  }

  async function askMovieBuddy(queryText) {
    const trimmed = (queryText || "").trim();
    if (!trimmed) return;

    input.value = trimmed;
    submitBtn.disabled = true;
    loadingEl.hidden = false;
    conversationEl.hidden = false;
    userBubbleEl.textContent = trimmed;
    assistantMsgEl.textContent = "";
    metaBadgeEl.textContent = "";
    relaxAreaEl.hidden = true;
    cardsGridEl.innerHTML = "";

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: trimmed }),
      });
      if (!resp.ok) {
        throw new Error(`Server returned ${resp.status}`);
      }
      const data = await resp.json();

      assistantMsgEl.textContent = data.message || "";
      const seconds = data.latency_ms ? `${(data.latency_ms / 1000).toFixed(2)}s` : "";
      metaBadgeEl.textContent = seconds ? `Answered in ${seconds}` : "";

      renderRelaxations(data.relaxation_suggestions || []);

      if (data.cards && data.cards.length) {
        cardsGridEl.innerHTML = data.cards.map(renderCard).join("");
      } else {
        cardsGridEl.innerHTML = "";
      }
    } catch (err) {
      assistantMsgEl.textContent =
        "Sorry, Movie Buddy ran into a temporary connection error. Please try again.";
      metaBadgeEl.textContent = "";
    } finally {
      loadingEl.hidden = true;
      submitBtn.disabled = false;
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    askMovieBuddy(input.value);
  });

  exampleButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const prompt = btn.getAttribute("data-prompt") || btn.textContent;
      askMovieBuddy(prompt);
    });
  });
})();
