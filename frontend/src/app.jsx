// frontend/src/App.jsx
import React, { useState, useEffect, useRef } from "react";
import "./styles.css";

/**
 * App.jsx - Refined Light Mode & Green Accent.
 * Fix: Follow-up logic ensures context is preserved and sent correctly.
 * UI: Add hasSearched state for cleaner initial view.
 */

export default function App() {
  const [q, setQ] = useState("");
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [summary, setSummary] = useState(null);
  const [sources, setSources] = useState([]);
  const [selectedPostIds, setSelectedPostIds] = useState([]);
  
  // chatHistory stores the invisible context for the AI
  const [chatHistory, setChatHistory] = useState([]); 
  
  const [followup, setFollowup] = useState("");
  const [error, setError] = useState(null);
  const [hasSearched, setHasSearched] = useState(false);
  const [perPage] = useState(30);
  const [limitSummaryTo] = useState(10);
  const mountedRef = useRef(true);
  const summaryRef = useRef(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  async function runSearch() {
    if (!q || q.trim().length === 0) return;
    setHasSearched(true);
    setLoading(true);
    setError(null);
    setSummary(null);
    setSources([]);
    setChatHistory([]); // Reset history on new search
    
    try {
      const res = await fetch(`/search?q=${encodeURIComponent(q)}&mode=hybrid&limit=${perPage}`);
      if (!res.ok) throw new Error("Search failed");
      
      const js = await res.json();
      const items = js.results || [];
      setResults(items);
      
      // Select top results for the AI context
      const top = items.slice(0, limitSummaryTo).map(it => it.post_id);
      setSelectedPostIds(top);
      
      if (top.length > 0) {
        await runSummarize(top, q, []);
      }
    } catch (e) {
      setError("Unable to complete search.");
      console.error(e);
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }

  // Core AI Function
  async function runSummarize(postIds, question, history) {
    setLoading(true);
    setError(null);
    try {
      // Prepare payload: include current question and PAST history
      const payload = { 
        post_ids: postIds, 
        question: question, 
        history: history 
      };

      const res = await fetch("/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error("Summarization failed");
      
      const js = await res.json();
      
      // Update UI with new answer
      setSummary(js.summary);
      setSources(js.sources || []);
      
      // IMPORTANT: Update history state so NEXT follow-up remembers this interaction
      // We append the question we just asked + the answer we just got.
      const updatedHistory = [...history];
      updatedHistory.push({ role: "user", content: question });
      updatedHistory.push({ role: "assistant", content: js.summary });
      
      setChatHistory(updatedHistory);
      
    } catch (e) {
      setError("AI generation failed.");
      console.error(e);
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }

  async function onFollowupSubmit(e) {
    e && e.preventDefault();
    if (!followup.trim()) return;
    
    const userQ = followup;
    setFollowup(""); // Clear input
    
    // We do NOT clear summary here, so the old text stays until new one arrives (or use a loader overlay)
    setLoading(true);
    
    // Use currently selected IDs or fallback to top N
    const ids = selectedPostIds.length ? selectedPostIds : results.slice(0, limitSummaryTo).map(r => r.post_id);
    
    // Pass the CURRENT chatHistory to the backend
    await runSummarize(ids, userQ, chatHistory);
  }

  function toggleSelect(postId) {
    setSelectedPostIds(prev => {
      if (prev.includes(postId)) return prev.filter(x => x !== postId);
      return [...prev, postId];
    });
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter') runSearch();
  };

  return (
    <div className="app-shell">
      <header className="header-minimal">
        <div className="brand-title">
          x<span className="dot">.</span>CHAT
        </div>
        <div className="search-container">
          <div className="search-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line>
            </svg>
          </div>
          <input 
            className="search-input" 
            placeholder="Search topic..." 
            value={q}
            onChange={e => setQ(e.target.value)}
            onKeyDown={handleKeyDown}
          />
          <button className="search-btn" onClick={runSearch} disabled={loading}>
            {loading ? (
              <div className="loader"></div>
            ) : (
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                <line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline>
              </svg>
            )}
          </button>
        </div>
        {error && <div className="error-banner">{error}</div>}
      </header>

      <div className="main-view">
        <aside className="results-pane">
          {hasSearched ? (
            <>
              <div className="pane-header">
                <span className="pane-title">Context Sources ({results.length})</span>
                <div>
                  <button className="action-link" onClick={() => setSelectedPostIds(results.map(r => r.post_id))}>All</button>
                  <button className="action-link" onClick={() => setSelectedPostIds([])}>None</button>
                </div>
              </div>
              
              <div className="results-scroll">
                {results.map(r => (
                  <div 
                    key={r.post_id} 
                    className={`thread-card ${selectedPostIds.includes(r.post_id) ? "active" : ""}`}
                    onClick={() => toggleSelect(r.post_id)}
                  >
                    <div className="card-top">
                      <input 
                        type="checkbox" 
                        className="checkbox-custom" 
                        checked={selectedPostIds.includes(r.post_id)} 
                        readOnly 
                      />
                      <div className="card-content">
                        <div className="card-title">{r.title}</div>
                        <div className="card-snippet" dangerouslySetInnerHTML={{ __html: r.snippet || "" }} />
                      </div>
                    </div>
                  </div>
                ))}
                {results.length === 0 && !loading && (
                  <div className="no-results-message">
                    No context found for your query.
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="results-placeholder">
              <div className="placeholder-icon">📄</div>
              <div>Search results will appear here</div>
            </div>
          )}
        </aside>

        <section className="ai-pane">
          <div className="ai-scroll-area" ref={summaryRef}>
            {!summary && !loading && (
              <div className="ai-placeholder">
                <div className="placeholder-icon">✦</div>
                <div>Search to generate insights.</div>
              </div>
            )}
            
            {(summary || (loading && hasSearched)) && (
              <div className="ai-output">
                {loading ? (
                  <div style={{color: '#10b981', fontWeight:600, marginTop: 20}}>Processing...</div>
                ) : (
                  <>
                    <div dangerouslySetInnerHTML={{ __html: formatSummary(summary) }} />
                    
                    {sources.length > 0 && (
                      <div className="capsule-container">
                        {sources.map((s, i) => (
                          <a 
                            key={s.post_id} 
                            className="source-capsule" 
                            href={s.permalink} 
                            target="_blank" 
                            rel="noreferrer"
                          >
                            Source {i+1}
                          </a>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </div>
            )}
          </div>

          {summary && (
            <div className="followup-bar">
              <form className="followup-input-wrapper" onSubmit={onFollowupSubmit}>
                <input 
                  className="followup-input"
                  placeholder="Ask a follow-up..." 
                  value={followup} 
                  onChange={e => setFollowup(e.target.value)}
                />
                <button type="submit" className="send-btn">
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                    <line x1="22" y1="2" x2="11" y2="13"></line>
                    <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
                  </svg>
                </button>
              </form>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

// Helper: Markdown to HTML
function formatSummary(text) {
  if (!text) return "";

  // 1. Process block-level elements
  let html = text
    .split(/\n\n+/)
    .map(block => {
      // Headings
      if (block.startsWith("# ")) return `<h1>${block.substring(2)}</h1>`;
      if (block.startsWith("## ")) return `<h2>${block.substring(3)}</h2>`;
      if (block.startsWith("### ")) return `<h3>${block.substring(4)}</h3>`;
      
      // Unordered Lists
      if (block.match(/^[-*] .*/)) {
        const items = block.split('\n').map(line => {
          const itemContent = line.replace(/^[-*] /, '').trim();
          // Apply inline formatting within list items here
          return `<li>${itemContent}</li>`;
        }).join('');
        return `<ul>${items}</ul>`;
      }
      
      // Default to paragraph
      return `<p>${block}</p>`;
    })
    .join('');

  // 2. Process inline elements across the whole HTML
  // Bold
  html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  // Italics (underscores and single stars) - be careful not to match the bold
  html = html.replace(/(?<!\*)\*(?!\*)(.*?)(?<!\*)\*(?!\*)/g, "<em>$1</em>");
  html = html.replace(/_(.*?)_/g, "<em>$1</em>");

  // 3. Handle single newlines inside paragraphs as <br>
  html = html.replace(/<p>(.*?)<\/p>/g, (match, content) => {
    return `<p>${content.replace(/\n/g, '<br />')}</p>`;
  });

  return html;
}