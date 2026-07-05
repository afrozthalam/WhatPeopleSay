# backend/app.py
import os
import math
import json
import sqlite3
import threading
import time
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
import uvicorn
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.responses import JSONResponse

import requests
import torch
from transformers import AutoTokenizer, AutoModel

# -----------------------
# Config (env)
# -----------------------
DB_PATH = os.environ.get("DB_PATH", "/app/data/confessions.db")
FAISS_INDEX_PATH = os.environ.get("FAISS_INDEX_PATH", "/app/data/faiss.index")
EMBEDDINGS_NPY = os.environ.get("EMBEDDINGS_NPY", "/app/data/embeddings.npy")

# Groq / LLM settings - configure these in compose.env
GROQ_API_URL = os.environ.get("GROQ_API_URL", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_TIMEOUT = int(os.environ.get("GROQ_TIMEOUT", "30"))

# Hybrid weighting (0..1) where 0 => pure FTS, 1 => pure vector
HYBRID_ALPHA = float(os.environ.get("HYBRID_ALPHA", "0.65"))

# How many vector candidates to fetch before final ranking
VECTOR_CANDIDATES = int(os.environ.get("VECTOR_CANDIDATES", "200"))

# Embedding model name (must match db_loader used)
MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Defaults for paging
DEFAULT_PAGE = 1
DEFAULT_PER_PAGE = 20
MAX_PER_PAGE = 100

# -----------------------
# FastAPI app & CORS
# -----------------------
app = FastAPI(title="Human Conversation Search")

# Allow frontend dev server + local origins
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "*",  # If you want to lock down later, replace '*' with exact origins
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Load embedding model
# -----------------------
print("[backend] Loading tokenizer/model:", MODEL_NAME, "on", DEVICE)
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
MODEL = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
MODEL.eval()

def embed_texts(texts: List[str]) -> np.ndarray:
    """Return normalized embeddings for a list of texts."""
    with torch.no_grad():
        inputs = TOKENIZER(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        outputs = MODEL(**inputs)
        # pooling: mean of last_hidden_state
        last = outputs.last_hidden_state
        emb = last.mean(dim=1)
        emb = emb.cpu().numpy()
    # L2 normalize
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    return emb / norms

# -----------------------
# Load FAISS + embeddings
# -----------------------
faiss_index = None
embeddings_array = None
emb_dim = None
faiss_lock = threading.Lock()

def load_faiss_and_embeddings():
    global faiss_index, embeddings_array, emb_dim
    if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(EMBEDDINGS_NPY):
        raise FileNotFoundError("FAISS index or embeddings not found. Run db_loader first.")
    print("[backend] Loading embeddings from", EMBEDDINGS_NPY)
    embeddings_array = np.load(EMBEDDINGS_NPY)
    emb_dim = embeddings_array.shape[1]
    print("[backend] Loading FAISS index from", FAISS_INDEX_PATH)
    idx = faiss.read_index(FAISS_INDEX_PATH)
    faiss_index = idx
    print("[backend] FAISS and embeddings loaded. dim=", emb_dim)

try:
    load_faiss_and_embeddings()
except Exception as e:
    print("[backend] Warning: failed to load faiss/embeddings at startup:", str(e))
    faiss_index = None
    embeddings_array = None

# -----------------------
# SQLite helpers
# -----------------------
def get_db_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def fts_search_raw(query: str, limit: int = 100):
    """
    Search posts_fts and return only fields stored in FTS.
    Other metadata will be fetched later from `posts` table.
    """
    q = query.replace('"', ' ')
    sql = """
    SELECT
        rowid,
        post_id,
        title,
        selftext,
        comments_blob,
        snippet(posts_fts, '<b>', '</b>', '...', -1, 64) AS snippet
    FROM posts_fts
    WHERE posts_fts MATCH ?
    LIMIT ?;
    """
    conn = get_db_conn()
    try:
        cur = conn.execute(sql, (q, limit))
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

def fetch_posts_by_rowids(rowids: List[int]) -> List[Dict[str,Any]]:
    if not rowids:
        return []
    placeholders = ",".join(["?"] * len(rowids))
    sql = f"SELECT rowid, post_id, title, selftext, comments_blob, author, created_utc, score, num_comments, flair, permalink FROM posts WHERE rowid IN ({placeholders})"
    conn = get_db_conn()
    try:
        cur = conn.execute(sql, tuple(rowids))
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

def fetch_post_by_post_id(post_id: str) -> Dict[str,Any]:
    conn = get_db_conn()
    try:
        cur = conn.execute("SELECT rowid, post_id, title, selftext, comments_blob, author, created_utc, score, num_comments, flair, permalink FROM posts WHERE post_id = ? LIMIT 1", (post_id,))
        r = cur.fetchone()
        return dict(r) if r else {}
    finally:
        conn.close()

def fetch_comments_for_post(rowid: int) -> List[Dict[str,Any]]:
    conn = get_db_conn()
    try:
        cur = conn.execute("SELECT comments_blob FROM posts WHERE rowid = ?", (rowid,))
        r = cur.fetchone()
        if not r:
            return []
        blob = r["comments_blob"] or ""
        return [{"body": s} for s in blob.split("\n") if s.strip()]
    finally:
        conn.close()

# -----------------------
# Ranking helpers
# -----------------------
def vector_search(query_emb: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
    """
    Return list of (rowid, score) from FAISS. Assumes embeddings are normalized and index uses IP.
    """
    global faiss_index, faiss_lock
    if faiss_index is None:
        raise RuntimeError("FAISS index not loaded")
    with faiss_lock:
        D, I = faiss_index.search(query_emb.astype(np.float32), top_k)
    results = []
    for idx, score in zip(I[0].tolist(), D[0].tolist()):
        if idx < 0:
            continue
        rowid = int(idx) + 1
        results.append((rowid, float(score)))
    return results

def normalize_metrics(scores: List[float]) -> List[float]:
    if not scores:
        return []
    arr = np.array(scores, dtype=np.float32)
    minv, maxv = arr.min(), arr.max()
    if maxv - minv < 1e-9:
        return [0.0 for _ in arr]
    norm = (arr - minv) / (maxv - minv)
    return norm.tolist()

def combine_and_rank(fts_rows: List[Dict], vector_pairs: List[Tuple[int,float]], limit: int, alpha: float, use_metadata_reweight: bool = True) -> List[Dict]:
    """
    Combine FTS hits + vector pairs, re-rank using metadata.
    - alpha: weight for vector (0..1). (1-alpha) is keyword weight.
    - use_metadata_reweight: incorporate reddit score and num_comments into final score.
    """
    fts_map = {r["rowid"]: r for r in fts_rows}
    vec_map = {rid: s for rid, s in vector_pairs}
    cand_ids = list(dict.fromkeys([*vec_map.keys(), *fts_map.keys()]))
    # fetch posts metadata
    posts = fetch_posts_by_rowids(cand_ids)
    # collect raw metadata for normalization
    raw_scores = [float(p.get("score") or 0.0) for p in posts]
    raw_comments = [int(p.get("num_comments") or 0) for p in posts]
    norm_scores = normalize_metrics(raw_scores)
    norm_comments = normalize_metrics(raw_comments)
    # map rowid->meta normalized
    meta_map = {}
    for p, ns, nc in zip(posts, norm_scores, norm_comments):
        meta_map[p["rowid"]] = {"norm_score": ns, "norm_comments": nc}

    out = []
    for p in posts:
        rid = p["rowid"]
        vec_score = vec_map.get(rid, 0.0)
        keyword_presence = 1.0 if rid in fts_map else 0.0
        combined = alpha * vec_score + (1.0 - alpha) * keyword_presence
        # metadata reweight: boost by normalized score and comment count (small contribution)
        if use_metadata_reweight:
            meta = meta_map.get(rid, {"norm_score":0.0, "norm_comments":0.0})
            combined = combined * (1.0 + 0.2 * meta["norm_score"] + 0.1 * meta["norm_comments"])
        snippet = fts_map.get(rid, {}).get("snippet") or (p.get("selftext") or "")[:300]
        out.append({
            "rowid": rid,
            "post_id": p.get("post_id"),
            "title": p.get("title"),
            "selftext": p.get("selftext"),
            "permalink": p.get("permalink"),
            "score": float(combined),
            "vec_score": float(vec_score),
            "flair": p.get("flair"),
            "rscore": float(p.get("score") or 0),
            "num_comments": int(p.get("num_comments") or 0),
            "snippet": snippet
        })
    out.sort(key=lambda x: x["score"], reverse=True)
    return out[:limit]

# -----------------------
# Request models (updated)
# -----------------------
class SummarizeRequest(BaseModel):
    post_ids: List[str]
    question: str = ""
    # conversation history list of {"role":"user"|"assistant", "content": "..."}
    history: List[Dict[str, str]] = []

# -----------------------
# Routes
# -----------------------
@app.get("/health")
def health():
    return {"ok": True, "db": os.path.exists(DB_PATH), "faiss": os.path.exists(FAISS_INDEX_PATH)}

@app.get("/post/{post_id}")
def get_post(post_id: str):
    post = fetch_post_by_post_id(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="post not found")
    comments = fetch_comments_for_post(post["rowid"])
    return JSONResponse({"post": post, "comments": comments})

@app.get("/search")
def search(
    q: str = Query(..., min_length=1),
    mode: str = Query("hybrid"),
    limit: int = Query(20, ge=1, le=MAX_PER_PAGE),
    page: int = Query(DEFAULT_PAGE, ge=1),
    subreddit: str = Query(None),
    flair: str = Query(None),
    min_score: int = Query(None),
    sort: str = Query("combined")  # options: combined, score, rscore
):
    """
    mode: 'keyword', 'vector', 'hybrid'
    Supports pagination, flair/subreddit filtering on results.
    """
    q = q.strip()
    if not q:
        raise HTTPException(status_code=400, detail="empty query")

    # vector/search part
    if mode == "keyword":
        fts_rows = fts_search_raw(q, limit*3)
        results = []
        for r in fts_rows:
            # apply basic subreddit/flair/min_score filters on DB values
            if subreddit and r.get("permalink") and f"/r/{subreddit}/" not in r.get("permalink"):
                continue
            if flair and (not r.get("flair") or flair.lower() not in (r.get("flair") or "").lower()):
                continue
            if min_score and int(r.get("score") or 0) < min_score:
                continue
            results.append({
                "rowid": r["rowid"],
                "post_id": r["post_id"],
                "title": r["title"],
                "selftext": r["selftext"],
                "permalink": r.get("permalink"),
                "score": float(r.get("score") or 0),
                "flair": r.get("flair"),
                "snippet": r.get("snippet") or (r.get("selftext") or "")[:200]
            })
        # simple sorting
        if sort == "rscore":
            results.sort(key=lambda x: x["score"], reverse=True)
        start = (page-1)*limit
        return JSONResponse({"results": results[start:start+limit], "total": len(results)})

    # vector mode
    emb = embed_texts([q])
    vec_pairs = vector_search(emb, top_k=max(limit*2, VECTOR_CANDIDATES))
    if mode == "vector":
        posts = fetch_posts_by_rowids([rid for rid, _ in vec_pairs])
        post_map = {p["rowid"]: p for p in posts}
        results = []
        for rid, sc in vec_pairs:
            p = post_map.get(rid)
            if not p: continue
            if subreddit and (not p.get("permalink") or f"/r/{subreddit}/" not in p.get("permalink")):
                continue
            if flair and (not p.get("flair") or flair.lower() not in (p.get("flair") or "").lower()):
                continue
            if min_score and int(p.get("score") or 0) < min_score:
                continue
            results.append({
                "rowid": rid,
                "post_id": p.get("post_id"),
                "title": p.get("title"),
                "selftext": p.get("selftext"),
                "permalink": p.get("permalink"),
                "score": float(sc),
                "flair": p.get("flair"),
                "rscore": float(p.get("score") or 0),
                "num_comments": int(p.get("num_comments") or 0),
                "snippet": (p.get("selftext") or "")[:200]
            })
        start = (page-1)*limit
        return JSONResponse({"results": results[start:start+limit], "total": len(results)})

    # hybrid
    vec_pairs = vector_search(emb, top_k=VECTOR_CANDIDATES)
    fts_rows = fts_search_raw(q, limit=limit*3)
    combined = combine_and_rank(fts_rows, vec_pairs, limit=limit*3, alpha=HYBRID_ALPHA)
    filtered = []
    for item in combined:
        if subreddit and (not item.get("permalink") or f"/r/{subreddit}/" not in item.get("permalink")):
            continue
        if flair and (not item.get("flair") or flair.lower() not in (item.get("flair") or "").lower()):
            continue
        if min_score and int(item.get("rscore") or 0) < min_score:
            continue
        filtered.append(item)
    if sort == "rscore":
        filtered.sort(key=lambda x: x["rscore"], reverse=True)
    start = (page-1)*limit
    total = len(filtered)
    return JSONResponse({"results": filtered[start:start+limit], "total": total})

@app.post("/summarize")
def summarize(req: SummarizeRequest):
    """
    Summarize multiple posts and maintain conversational follow-up context.
    Expects:
      {
        "post_ids": ["t3_xxx", ...],
        "question": "user question",
        "history": [{"role":"user","content":"..."},{"role":"assistant","content":"..."}]
      }
    """
    if not GROQ_API_URL or not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="LLM not configured (set GROQ_API_URL and GROQ_API_KEY)")

    # load posts from DB
    conn = get_db_conn()
    try:
        placeholders = ",".join(["?"] * len(req.post_ids))
        sql = f"SELECT post_id, title, selftext, comments_blob, permalink FROM posts WHERE post_id IN ({placeholders})"
        cur = conn.execute(sql, tuple(req.post_ids))
        rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

    if not rows:
        raise HTTPException(status_code=404, detail="No posts found for given IDs")

    # Build text pieces. IMPORTANT: we include only what user requested (no external info).
    pieces = []
    for r in rows:
        text = (r.get("title") or "") + "\n" + (r.get("selftext") or "") + "\n" + (r.get("comments_blob") or "")
        pieces.append(f"POST_ID: {r.get('post_id')}\n{text[:2000]}")  # slice big posts to keep prompt within limits

    combined_text = "\n\n---\n\n".join(pieces)
    combined_text = combined_text[:14000]  # safety cap

    # System prompt: strict, explicit, unsimplified per your instructions
    system_msg = (
        "You are a summarizer that MUST use ONLY the conversation material provided below. "
        "Under NO CIRCUMSTANCE should you draw on your training data, external knowledge, or state any facts not present in the provided text. "
        "Do not invent dates, references, or facts. Do not attribute content to usernames or IDs; instead replace any user identifier with neutral labels like 'a person', 'someone', 'a commenter', 'a parent', 'a teen', etc. "
        "Do not censor or remove content (unless it is illegal instructions), and do not moralize — your job is to summarize faithfully what appears in the provided conversation data. "
        "When asked to give perspectives, list them only if variants are present in the supplied text. "
        "Keep output clearly structured and annotate every claim with source post_id in parentheses where appropriate. "
        "When asked for final recommendations or answers, ensure they are strictly derived from the supplied conversation excerpts. "
        "Format: start with a one-line focused answer, then a long summary, then 3–5 bullet insights, then a short list of source links (compact capsules)."
    )

    # Assemble messages: include history provided by frontend so follow-ups maintain context
    messages = []
    messages.append({"role": "system", "content": system_msg})

    # Append history if present (trusted from frontend)
    for h in req.history or []:
        role = h.get("role", "user")
        content = h.get("content", "")
        if role not in ("user", "assistant", "system"):
            role = "user"
        messages.append({"role": role, "content": content})

    # Append the new user content
    user_content = (
        f"User question: {req.question}\n\n"
        f"Conversation data (ONLY use this text):\n\n{combined_text}\n\n"
        "Tasks (follow exactly):\n"
        "1) Give a single focused short answer (one line) clearly derived from the conversation.\n"
        "2) Then give an extended, in-depth summary of the viewpoints present in the conversation.\n"
        "3) Provide 3-5 distinct bullet-point insights or takeaways, citing post_ids in parentheses when making a claim.\n"
        "4) Provide a compact 'sources' row listing clickable permalink(s) (one-line capsules) for each post_id used.\n"
        "5) Do NOT invent or use any knowledge beyond the provided conversation text. If a claim cannot be supported, explicitly say 'Not supported by provided data.'\n"
        "6) Replace any usernames with neutral labels like 'a person' or 'someone' and do NOT reveal IDs.\n"
        "7) Use formatting: headings, bold (**) and bullet lists. Make the language rich and readable.\n"
    )
    messages.append({"role": "user", "content": user_content})

    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    body = {"model": "llama-3.3-70b-versatile", "messages": messages, "max_tokens": 900, "temperature": 0.0}

    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=body, timeout=GROQ_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        # try several formats to extract assistant content
        summary = None
        if isinstance(data, dict):
            if "choices" in data and len(data["choices"]) > 0:
                # OpenAI-style chat
                summary = data["choices"][0].get("message", {}).get("content")
            if not summary:
                summary = data.get("text") or data.get("summary")
        if summary is None:
            summary = json.dumps(data)  # fallback
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM call failed: {e}")

    # Build compact sources list: map post_id -> permalink when possible
    sources = []
    for r in rows:
        sources.append({"post_id": r.get("post_id"), "permalink": r.get("permalink")})

    return JSONResponse({"summary": summary, "sources": sources})

# -----------------------
# Run by uvicorn if executed directly
# -----------------------
if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=False)
