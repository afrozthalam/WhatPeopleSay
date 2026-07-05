// frontend/src/App.jsx
import React, { useState, useEffect, useRef } from "react";
import "./styles.css";

/**
 * App.jsx
 * - Minimalistic, colorful UI
 * - Hybrid search (calls /search)
 * - Automatically creates a single AI summary for the top results
 * - Keeps conversation history and sends it to /summarize for follow-ups
 *
 * Important: backend must be running at http://localhost:8000
 */

export default function App() {
  const [q, setQ] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [summary, setSummary] = useState(null);
  const [sources, setSources] = useState([]);
  const [selectedPostIds, setSelectedPostIds] = useState([]);
  const [chatHistory, setChatHistory] = useState([]); // [{role, content}, ...]
  const [followup, setFollowup] = useState("");
  const [error, setError] = useState(null);
  const [perPage] = useState(30);
  const [limitSummaryTo] = useState(10); // top N posts to include in automatic summary
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  function sanitizeForUrl(s) {
    return encodeURIComponent(s || "");
  }

  async function runSearch() {
    if (!q || q.trim().length === 0) return;
    setLoading(true);
    setError(null);
    setSummary(null);
    setSources([]);
    try {
      const res = await fetch(`/search?q=${sanitizeForUrl(q)}&mode=${mode}&limit=${perPage}`);
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(`Search failed: ${res.status} ${txt}`);
      }
      const js = await res.json();
      const items = js.results || [];
      setResults(items);
      // select top N by default
      const top = items.slice(0, limitSummaryTo).map(it => it.post_id);
      setSelectedPostIds(top);
      // auto-run summary on top N results (this is the "AI summarizer on front page" behavior you wanted)
      if (top.length > 0) {
        await runSummarize(top, q, []); // no history on initial search
      }
    } catch (e) {
      console.error(e);
      setError(String(e));
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }

  // runSummarize: sends selected post_ids + question + history
  async function runSummarize(postIds, question, history) {
    setLoading(true);
    setError(null);
    try {
      const payload = { post_ids: postIds, question: question, history: history || chatHistory };
      const res = await fetch("/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(`Summarize failed: ${res.status} ${txt}`);
      }
      const js = await res.json();
      setSummary(js.summary);
      setSources(js.sources || []);
      // Append to history: user question + assistant response
      const newHist = [...(history && history.length ? history : chatHistory)];
      newHist.push({ role: "user", content: question });
      newHist.push({ role: "assistant", content: js.summary });
      setChatHistory(newHist);
    } catch (e) {
      console.error(e);
      setError(String(e));
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }

  // When the user clicks Summarize button manually (or follow-up)
  async function onSummarizeClick() {
    if (!selectedPostIds.length) {
      setError("No posts selected for summarization.");
      return;
    }
    await runSummarize(selectedPostIds, q || "Please summarize selected posts", chatHistory);
  }

  async function onFollowupSubmit(e) {
    e && e.preventDefault();
    if (!followup || followup.trim().length === 0) return;
    // send followup as new question, include chatHistory to maintain context
    const newHistory = [...chatHistory, { role: "user", content: followup }];
    setChatHistory(newHistory); // optimistic push
    setFollowup("");
    await runSummarize(selectedPostIds.length ? selectedPostIds : results.slice(0, limitSummaryTo).map(r => r.post_id), followup, newHistory);
  }

  function toggleSelect(postId) {
    setSelectedPostIds(prev => {
      if (prev.includes(postId)) return prev.filter(x => x !== postId);
      return [...prev, postId];
    });
  }

  return (
    <div className="app-shell">
      <header className="header">
        <h1 className="brand">ConvoLens</h1>
        <p className="tag">Search people's conversations. Summarize what real people actually said — fast.</p>
      </header>

      <section className="search-pane">
        <div className="search-row">
          <input value={q} onChange={e => setQ(e.target.value)} placeholder="Ask something... (e.g. 'is teenage life happy')" className="search-input" />
          <select value={mode} onChange={e => setMode(e.target.value)} className="mode-select">
            <option value="hybrid">Hybrid</option>
            <option value="vector">Semantic</option>
            <option value="keyword">Keyword</option>
          </select>
          <button className="btn-primary" onClick={runSearch} disabled={loading}>{loading ? "Working…" : "Search"}</button>
          <button className="btn-ghost" onClick={() => { setQ(""); setResults([]); setSummary(null); setSources([]); setChatHistory([]); }}>Reset</button>
        </div>
        {error && <div className="error">{error}</div>}
      </section>

      <main className="content">
        <aside className="results-column">
          <div className="results-header">
            <h2>Results ({results.length})</h2>
            <div className="results-actions">
              <button className="btn-small" onClick={() => setSelectedPostIds(results.map(r => r.post_id))}>Select all</button>
              <button className="btn-small" onClick={() => setSelectedPostIds([])}>Clear</button>
              <button className="btn-small" onClick={onSummarizeClick}>Summarize Selected</button>
            </div>
          </div>

          <div className="results-list">
            {results.map(r => (
              <div key={r.post_id} className={`result-card ${selectedPostIds.includes(r.post_id) ? "selected" : ""}`}>
                <div className="result-top">
                  <input type="checkbox" checked={selectedPostIds.includes(r.post_id)} onChange={() => toggleSelect(r.post_id)} />
                  <h3 className="result-title">{r.title}</h3>
                </div>
                <p className="result-snippet" dangerouslySetInnerHTML={{ __html: r.snippet || (r.selftext || "").slice(0, 300) }} />
                <div className="result-meta">
                  <span className="meta-pill">score: { (r.rscore || r.score || 0).toFixed ? (Number(r.rscore || r.score || 0).toFixed(0)) : r.rscore }</span>
                  <a className="meta-link" href={r.permalink} target="_blank" rel="noreferrer">view</a>
                </div>
              </div>
            ))}
            {results.length === 0 && <div className="empty">No results. Try another query.</div>}
          </div>
        </aside>

        <section className="summary-column">
          <div className="summary-header">
            <h2>AI Summarizer</h2>
            <div className="summary-controls">
              <span className="hint">Default summary uses top {limitSummaryTo} results. Select posts to customize.</span>
            </div>
          </div>

          <div className="summary-box">
            {loading && <div className="loading-large">Generating summary…</div>}
            {!loading && summary && (
              <div className="summary-content">
                <div className="ai-badge">★ AI SUMMARY</div>
                <div className="ai-text" dangerouslySetInnerHTML={{ __html: formatSummaryForDisplay(summary) }} />
                <div className="sources-row">
                  {sources.map(s => (
                    <a key={s.post_id} className="source-pill" href={s.permalink} target="_blank" rel="noreferrer">{shortenId(s.post_id)}</a>
                  ))}
                </div>
              </div>
            )}

            {!loading && !summary && (
              <div className="empty summary-empty">
                Ask a question and the AI will summarize related conversations here.
              </div>
            )}
          </div>

          <form className="followup-form" onSubmit={onFollowupSubmit}>
            <input className="followup-input" value={followup} onChange={e => setFollowup(e.target.value)} placeholder="Ask a follow-up (context preserved)..." />
            <button className="btn-primary" type="submit">Follow up</button>
          </form>

          <div className="history">
            <h4>Conversation history (keeps context)</h4>
            {chatHistory.length === 0 && <div className="hint">No history yet.</div>}
            {chatHistory.map((h, idx) => (
              <div key={idx} className={`history-item ${h.role === "assistant" ? "assistant" : "user"}`}>
                <div className="history-role">{h.role}</div>
                <div className="history-content">{h.content}</div>
              </div>
            ))}
          </div>
        </section>
      </main>

      <footer className="footer">
        <div>ConvoLens — human conversation search & summarization</div>
      </footer>
    </div>
  );
}

/* Helper UI functions (kept in component file for single-file simplicity) */

function shortenId(id) {
  if (!id) return "";
  if (id.length > 12) return id.slice(0, 10) + "…";
  return id;
}

function formatSummaryForDisplay(raw) {
  // The backend returns rich text with headings and bold. Convert plain newlines to paragraphs if needed.
  if (!raw) return "";
  let s = raw;
  // basic sanitization: convert \n\n into paragraphs
  s = s.replace(/\n\n+/g, "</p><p>");
  s = "<p>" + s + "</p>";
  // allow existing markup (the backend is asked to use ** for bold, but Groq may return plain text)
  // Replace **bold** with <strong>
  s = s.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  // Replace lines starting with "- " with list items
  s = s.replace(/<p>- /g, "<ul><li>").replace(/<\/p>\s*<p>- /g, "</li><li>");
  s = s.replace(/<\/p>\s*<p>/g, "</p><p>");
  // close list if present
  if (s.includes("<ul><li>") && !s.includes("</li></ul>")) s = s.replace(/<\/p>$/,"</li></ul></p>");
  return s;
}
