# backend/app.py
import os
from dotenv import load_dotenv

# Explicitly load .env file from the root directory
load_dotenv()

import math
import json
import sqlite3
import threading
import time
import uvicorn
import re
from typing import List, Dict, Any, Tuple
import numpy as np
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.responses import JSONResponse, HTMLResponse
from starlette.requests import Request
from fastapi.templating import Jinja2Templates

import requests
import socket

# Direct resolution cache
HF_IPS_CACHE = {}

def resolve_hf_via_doh(hostname: str) -> str:
    # Use Google's DoH API to fetch A records for the hostname
    # Map api-inference.huggingface.co to router.huggingface.co since the router has valid A records
    target_host = "router.huggingface.co" if hostname == "api-inference.huggingface.co" else hostname
    url = f"https://dns.google/resolve?name={target_host}&type=A"
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            data = r.json()
            for ans in data.get("Answer", []):
                if ans.get("type") == 1:  # A record
                    return ans.get("data")
    except Exception as e:
        print(f"[backend] DNS-over-HTTPS fallback resolution failed: {e}")
    return None

# Hook into Python's system socket creation process to transparently resolve hostnames via DoH.
# This preserves the original Host/SNI header value so SSL negotiation completes successfully.
orig_getaddrinfo = socket.getaddrinfo

def patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if host and "huggingface.co" in host:
        if host not in HF_IPS_CACHE:
            resolved_ip = resolve_hf_via_doh(host)
            if resolved_ip:
                print(f"[backend] DoH DNS override: {host} -> {resolved_ip}")
                HF_IPS_CACHE[host] = resolved_ip
            else:
                # Fallback to main huggingface.co domain resolved IP if DoH fails
                HF_IPS_CACHE[host] = "13.35.20.30"
        return orig_getaddrinfo(HF_IPS_CACHE[host], port, family, type, proto, flags)
    return orig_getaddrinfo(host, port, family, type, proto, flags)

socket.getaddrinfo = patched_getaddrinfo

# -----------------------
# Config (env)
# -----------------------
# Resolve paths relative to project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.environ.get("DB_PATH", os.path.join(BASE_DIR, "data", "confessions.db"))
EMBEDDINGS_NPY = os.environ.get("EMBEDDINGS_NPY", os.path.join(BASE_DIR, "data", "embeddings.npy"))

# Groq / LLM settings
GROQ_API_URL = os.environ.get("GROQ_API_URL", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_TIMEOUT = int(os.environ.get("GROQ_TIMEOUT", "30"))

# Hugging Face Settings
HF_API_KEY = os.environ.get("HF_API_KEY", "").strip() or os.environ.get("HF_TOKEN", "").strip()

# Hybrid weighting (0..1) where 0 => pure FTS, 1 => pure vector
HYBRID_ALPHA = float(os.environ.get("HYBRID_ALPHA", "0.65"))

# How many vector candidates to fetch before final ranking
VECTOR_CANDIDATES = int(os.environ.get("VECTOR_CANDIDATES", "200"))

# Embedding model name (must match db_loader used)
MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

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
    "*", 
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Template Setup & HTML Route
# -----------------------
templates = Jinja2Templates(directory="backend/templates")

@app.get("/", response_class=HTMLResponse)
def serve_ui(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# -----------------------
# Load embedding model (HF API Client)
# -----------------------
def embed_texts(texts: List[str]) -> np.ndarray:
    """Return normalized embeddings for a list of texts using Hugging Face Inference API."""
    api_url = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}/pipeline/feature-extraction"
    headers = {}
    if HF_API_KEY:
        headers["Authorization"] = f"Bearer {HF_API_KEY}"
        
    payload = {"inputs": texts, "options": {"wait_for_model": True}}
    
    last_err = None
    for attempt in range(4):
        try:
            resp = requests.post(api_url, headers=headers, json=payload, timeout=25)
            if resp.status_code == 200:
                emb = np.array(resp.json())
                if len(texts) == 1 and len(emb.shape) == 1:
                    emb = np.expand_dims(emb, axis=0)
                # L2 normalize
                norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
                return emb / norms
            elif resp.status_code == 503:
                # Model is loading
                err_data = resp.json()
                wait_time = err_data.get("estimated_time", 10.0)
                print(f"[backend] Model loading on Hugging Face. Waiting {wait_time}s (attempt {attempt + 1})...")
                time.sleep(min(wait_time, 15.0))
            else:
                last_err = f"HTTP {resp.status_code}: {resp.text}"
                print(f"[backend] HF API error (attempt {attempt + 1}): {last_err}")
                time.sleep(2)
        except Exception as e:
            last_err = str(e)
            print(f"[backend] Connection error to HF API: {last_err}")
            time.sleep(2)
            
    raise RuntimeError(f"Failed to generate embeddings via Hugging Face Inference API: {last_err}")

# -----------------------
# SQLite Database connection
# -----------------------
def get_db_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

# -----------------------
# Load Embeddings & DB rowids
# -----------------------
embeddings_array = None
emb_dim = None
DB_ROWIDS = []

def load_embeddings_and_rowids():
    global embeddings_array, emb_dim, DB_ROWIDS
    if not os.path.exists(EMBEDDINGS_NPY):
        raise FileNotFoundError("Embeddings array not found. Run db_loader first.")
    print("[backend] Loading embeddings from", EMBEDDINGS_NPY)
    embeddings_array = np.load(EMBEDDINGS_NPY)
    emb_dim = embeddings_array.shape[1]
    
    # Load rowids to align NumPy index -> DB rowid
    conn = get_db_conn()
    try:
        cur = conn.execute("SELECT rowid FROM posts ORDER BY rowid")
        DB_ROWIDS = [r[0] for r in cur.fetchall()]
    finally:
        conn.close()
        
    print(f"[backend] Embeddings loaded. dim={emb_dim}, rowids count={len(DB_ROWIDS)}")
    if len(embeddings_array) != len(DB_ROWIDS):
        print(f"[backend] WARNING: Embeddings count ({len(embeddings_array)}) does not match DB rowids ({len(DB_ROWIDS)})!")

try:
    load_embeddings_and_rowids()
except Exception as e:
    print("[backend] Warning: failed to load embeddings/rowids at startup:", str(e))
    embeddings_array = None
    DB_ROWIDS = []

# -----------------------
# SQLite helpers
# -----------------------

def sanitize_fts_query(query: str) -> str:
    # Replace all non-alphanumeric (excluding space and *) with a space
    clean = re.sub(r'[^\w\s\*]', ' ', query)
    # Remove stand-alone wildcards or wildcards at the start of a word
    clean = re.sub(r'(?<!\w)\*', '', clean)
    # Remove multiple spaces
    clean = re.sub(r'\s+', ' ', clean).strip()
    return clean

STOPWORDS = {"i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
             "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
             "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
             "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
             "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
             "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
             "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
             "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
             "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", 
             "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", 
             "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", 
             "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"}

def fts_search_raw(query: str, limit: int = 100):
    """
    Search posts_fts using a tiered strategy:
    1. Strict: terms joined by AND
    2. Lenient: terms (excluding stopwords) joined by OR
    """
    q = sanitize_fts_query(query)
    if not q:
        return []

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
    
    words = [w for w in q.split() if w]
    if not words:
        return []
        
    strict_q = " AND ".join(words)
    
    conn = get_db_conn()
    try:
        # First tier: Try strict AND matching
        cur = conn.execute(sql, (strict_q, limit))
        results = [dict(r) for r in cur.fetchall()]
        
        # If we got enough results, return them
        if len(results) >= limit:
            return results
            
        # Second tier: Try lenient OR matching to get more related items
        non_stop = [w for w in words if w.lower() not in STOPWORDS]
        target_words = non_stop if non_stop else words
        lenient_q = " OR ".join(target_words)
        
        if lenient_q and lenient_q != strict_q:
            cur = conn.execute(sql, (lenient_q, limit * 2))
            or_results = [dict(r) for r in cur.fetchall()]
            
            seen_rowids = {r["rowid"] for r in results}
            for r in or_results:
                if r["rowid"] not in seen_rowids:
                    results.append(r)
                    seen_rowids.add(r["rowid"])
                    if len(results) >= limit:
                           break
                           
        return results[:limit]
    except sqlite3.OperationalError as e:
        print(f"[backend] FTS error on '{q}': {e}. Falling back to simple term OR matching.")
        simple_q = " OR ".join(words)
        try:
            cur = conn.execute(sql, (simple_q, limit))
            return [dict(r) for r in cur.fetchall()]
        except Exception as ee:
            print(f"[backend] Secondary FTS failure: {ee}")
            return []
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
    Return list of (rowid, score) using NumPy dot product similarity.
    """
    global embeddings_array, DB_ROWIDS
    if embeddings_array is None or not DB_ROWIDS:
        raise RuntimeError("Embeddings or rowid mapping not loaded")
        
    # Flatten query embedding to 1D
    q_vec = query_emb.flatten()
    
    # Calculate cosine similarity (dot product on normalized vectors)
    scores = np.dot(embeddings_array, q_vec)
    
    # Sort and retrieve indices of the highest scores
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        if idx >= len(DB_ROWIDS):
            continue
        rowid = DB_ROWIDS[idx]
        score = float(scores[idx])
        results.append((rowid, score))
        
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
    Combine FTS hits + vector pairs, re-rank using Reciprocal Rank Fusion (RRF) and metadata.
    - alpha: weight for vector ranking. (1-alpha) is weight for FTS ranking.
    - use_metadata_reweight: incorporates reddit score and comment count.
    """
    fts_rank = {r["rowid"]: idx for idx, r in enumerate(fts_rows)}
    vec_rank = {rid: idx for idx, (rid, _) in enumerate(vector_pairs)}
    
    cand_ids = list(dict.fromkeys([*vec_rank.keys(), *fts_rank.keys()]))
    if not cand_ids:
        return []
        
    posts = fetch_posts_by_rowids(cand_ids)
    post_map = {p["rowid"]: p for p in posts}
    fts_map = {r["rowid"]: r for r in fts_rows}
    vec_scores = {rid: s for rid, s in vector_pairs}
    
    # Collect raw metadata for normalization
    raw_scores = [float(p.get("score") or 0.0) for p in posts]
    raw_comments = [int(p.get("num_comments") or 0) for p in posts]
    norm_scores = normalize_metrics(raw_scores)
    norm_comments = normalize_metrics(raw_comments)
    
    meta_map = {}
    for p, ns, nc in zip(posts, norm_scores, norm_comments):
        meta_map[p["rowid"]] = {"norm_score": ns, "norm_comments": nc}
        
    K = 60
    
    out = []
    for p in posts:
        rid = p["rowid"]
        
        # Calculate RRF components
        rrf_vec = 1.0 / (K + vec_rank[rid]) if rid in vec_rank else 0.0
        rrf_fts = 1.0 / (K + fts_rank[rid]) if rid in fts_rank else 0.0
        
        # Combine FTS and Vector ranks using alpha weighting
        rrf_score = alpha * rrf_vec + (1.0 - alpha) * rrf_fts
        
        # Add metadata boost
        if use_metadata_reweight:
            meta = meta_map.get(rid, {"norm_score": 0.0, "norm_comments": 0.0})
            rrf_score = rrf_score * (1.0 + 0.2 * meta["norm_score"] + 0.1 * meta["norm_comments"])
            
        vec_score = vec_scores.get(rid, 0.0)
        snippet = fts_map.get(rid, {}).get("snippet") or (p.get("selftext") or "")[:300]
        
        out.append({
            "rowid": rid,
            "post_id": p.get("post_id"),
            "title": p.get("title"),
            "selftext": p.get("selftext"),
            "permalink": p.get("permalink"),
            "score": float(rrf_score),
            "vec_score": float(vec_score),
            "flair": p.get("flair"),
            "rscore": float(p.get("score") or 0),
            "num_comments": int(p.get("num_comments") or 0),
            "snippet": snippet,
            "author": p.get("author")
        })
        
    out.sort(key=lambda x: x["score"], reverse=True)
    return out[:limit]

# -----------------------
# Request models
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
    return {"ok": True, "db": os.path.exists(DB_PATH), "embeddings": os.path.exists(EMBEDDINGS_NPY)}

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
    fallback_to_keyword = False
    emb = None
    
    if mode in ("vector", "hybrid"):
        try:
            emb = embed_texts([q])
        except Exception as e:
            print(f"[backend] Warning: embedding failed ({e}). Falling back to keyword search.")
            fallback_to_keyword = True

    if mode == "keyword" or fallback_to_keyword:
        fts_rows = fts_search_raw(q, limit*3)
        rowids = [r["rowid"] for r in fts_rows]
        posts = fetch_posts_by_rowids(rowids)
        post_map = {p["rowid"]: p for p in posts}
        
        results = []
        # Maintain original FTS match score order (by matching fts_rows order)
        for rank, r in enumerate(fts_rows):
            rid = r["rowid"]
            p = post_map.get(rid, {})
            if subreddit and p.get("permalink") and f"/r/{subreddit}/" not in p.get("permalink"):
                continue
            if flair and (not p.get("flair") or flair.lower() not in (p.get("flair") or "").lower()):
                continue
            if min_score and int(p.get("score") or 0) < min_score:
                continue
            results.append({
                "rowid": rid,
                "post_id": r["post_id"],
                "title": r["title"],
                "selftext": r["selftext"],
                "permalink": p.get("permalink") or r.get("permalink"),
                "score": float(len(fts_rows) - rank), # Match score based on FTS rank order
                "flair": p.get("flair"),
                "rscore": float(p.get("score") or 0),
                "num_comments": int(p.get("num_comments") or 0),
                "snippet": r.get("snippet") or (r.get("selftext") or "")[:200],
                "author": p.get("author")
            })
        if sort == "rscore":
            results.sort(key=lambda x: x["rscore"], reverse=True)
        elif sort == "combined" or fallback_to_keyword:
            results.sort(key=lambda x: x["score"], reverse=True)
        start = (page-1)*limit
        return JSONResponse({"results": results[start:start+limit], "total": len(results)})

    # vector mode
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
                "snippet": (p.get("selftext") or "")[:200],
                "author": p.get("author")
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
    UPDATED PROMPT: "Book/Report" persona, no Reddit refs, no citation keys.
    """
    if not GROQ_API_URL or not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="LLM not configured (set GROQ_API_URL and GROQ_API_KEY)")

    # load posts from DB
    conn = get_db_conn()
    try:
        placeholders = ",".join(["?"] * len(req.post_ids))
        sql = f"SELECT post_id, title, selftext, comments_blob, permalink, author FROM posts WHERE post_id IN ({placeholders})"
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
        
        summary = None
        if isinstance(data, dict):
            if "choices" in data and len(data["choices"]) > 0:
                summary = data["choices"][0].get("message", {}).get("content")
            if not summary:
                summary = data.get("text") or data.get("summary")
        if summary is None:
            summary = json.dumps(data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM call failed: {e}")

    # Build compact sources list for frontend capsules
    sources = []
    for r in rows:
        sources.append({"post_id": r.get("post_id"), "permalink": r.get("permalink"), "author": r.get("author")})

    return JSONResponse({"summary": summary, "sources": sources})

if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=False)