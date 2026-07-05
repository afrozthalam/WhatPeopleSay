#!/usr/bin/env python3
"""
db_loader.py — Full-featured loader for subreddit JSON -> SQLite + embeddings + FAISS

Behavior:
- Auto-discovers JSON files named "*_full.json" in data directory (or load one file).
- Merges posts from multiple JSON files.
- Adds posts to SQLite 'posts' table and 'posts_fts' FTS5 table.
- Skips posts already in DB (idempotent) unless --force-insert.
- Produces embeddings.npy (normalized) and faiss.index (IndexFlatIP).
- Use --append to only add missing posts and skip rebuilding embeddings/index unless --force-rebuild-faiss.
- Provides robust logging and safety checks.

Usage examples:
  # default: auto-detect data/*_full.json, write data/confessions.db + embeddings/faiss.
  python scripts/db_loader.py --data-dir data --out data/confessions.db --emb-out data/embeddings.npy --faiss-out data/faiss.index

  # load a single json
  python scripts/db_loader.py --json data/confessions_full.json --out data/confessions.db

  # append only new posts (do not rebuild embeddings/index unless --force-rebuild-faiss)
  python scripts/db_loader.py --data-dir data --out data/confessions.db --append

Note: this script expects each JSON to be either:
- a list of post objects
- or an object with key "posts" mapping to a list
Each post should contain a unique 'post_id' string. If absent, a best-effort id will be constructed.
"""

import argparse
import json
import os
import shutil
import sqlite3
import time
from glob import glob
from typing import List, Dict, Any

import numpy as np
import faiss
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import fnmatch
import logging

_logger = logging.getLogger("db_loader")

# ---------------------
# Configuration / Defaults
# ---------------------
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH = 32

# ---------------------
# Helpers: Logging
# ---------------------
def info(msg: str):
    print(f"[INFO] {msg}")

def warn(msg: str):
    print(f"[WARN] {msg}")

def err(msg: str):
    print(f"[ERROR] {msg}")

# ---------------------
# Embedding: load model once (lazy)
# ---------------------
def load_embedding_model(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info(f"Loading embedding model '{model_name}' on {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model, device

def embed_texts_batch(tokenizer, model, device, texts: List[str], max_length=256):
    """Return numpy array of embeddings (not yet normalized) for given texts list."""
    # Tokenize
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )
    # Move to device
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        outputs = model(**encoded)
        # mean pooling on last_hidden_state
        last = outputs.last_hidden_state  # (B, L, D)
        # mean pooling (mask aware)
        if "attention_mask" in encoded:
            mask = encoded["attention_mask"].unsqueeze(-1)  # (B, L, 1)
            masked = last * mask
            summed = masked.sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            emb = summed / counts
        else:
            emb = last.mean(dim=1)
    emb = emb.cpu().numpy()
    return emb

def l2_normalize(a: np.ndarray, eps: float = 1e-12):
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return a / norms

# ---------------------
# Comments flattening
# ---------------------
def flatten_comments(comments):
    """Recursively join 'body' fields from nested comments into a single blob."""
    texts = []
    def walk(lst):
        if not isinstance(lst, list):
            return
        for c in lst:
            if not c or not isinstance(c, dict):
                continue
            body = c.get("body") or ""
            if isinstance(body, str) and body.strip():
                texts.append(body.strip())
            # replies could be list or dict (depending on scraper shape)
            replies = c.get("replies")
            if isinstance(replies, dict) and replies.get("data") and isinstance(replies["data"].get("children"), list):
                # reddit JSON nested
                walk([child.get("data") for child in replies["data"]["children"] if child.get("data")])
            elif isinstance(replies, list):
                walk(replies)
    walk(comments or [])
    return "\n".join(texts)

# ---------------------
# SQLite schema + helpers
# ---------------------
SCHEMA_POSTS = """
CREATE TABLE IF NOT EXISTS posts (
    rowid INTEGER PRIMARY KEY,
    post_id TEXT UNIQUE,
    title TEXT,
    selftext TEXT,
    comments_blob TEXT,
    author TEXT,
    created_utc INTEGER,
    score INTEGER,
    num_comments INTEGER,
    flair TEXT,
    permalink TEXT
);
"""

SCHEMA_POSTS_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS posts_fts USING fts5(
    post_id UNINDEXED,
    title,
    selftext,
    comments_blob,
    content='posts',
    content_rowid='rowid'
);
"""

def create_schema(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute(SCHEMA_POSTS)
    cur.execute(SCHEMA_POSTS_FTS)
    conn.commit()

def get_existing_post_ids(conn: sqlite3.Connection) -> set:
    cur = conn.cursor()
    try:
        cur.execute("SELECT post_id FROM posts WHERE post_id IS NOT NULL;")
        rows = cur.fetchall()
        return set([r[0] for r in rows if r and r[0]])
    except sqlite3.DatabaseError as e:
        warn(f"Failed to query existing post_ids: {e}")
        return set()

def safe_connect(db_path: str) -> sqlite3.Connection:
    # ensure directory exists
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    # connect
    conn = sqlite3.connect(db_path, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")  # better concurrency / safety
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

def index_post(conn: sqlite3.Connection, post: Dict[str, Any]):
    cur = conn.cursor()
    cur.execute("""INSERT OR IGNORE INTO posts
        (post_id, title, selftext, comments_blob, author, created_utc, score, num_comments, flair, permalink)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        post.get('post_id'),
        post.get('title'),
        post.get('selftext'),
        post.get('comments_blob'),
        post.get('author'),
        int(post.get('created_utc') or 0),
        int(post.get('score') or 0),
        int(post.get('num_comments') or 0),
        post.get('flair'),
        post.get('permalink')
    ))
    # insert into FTS table explicitly (link by last_insert_rowid())
    cur.execute("""
        INSERT OR REPLACE INTO posts_fts (rowid, post_id, title, selftext, comments_blob)
        VALUES (last_insert_rowid(), ?, ?, ?, ?)
    """, (
        post.get('post_id'),
        post.get('title') or "",
        post.get('selftext') or "",
        post.get('comments_blob') or ""
    ))
    conn.commit()

# ---------------------
# JSON loading/merge logic
# ---------------------
def load_posts_from_file(path: str) -> List[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf8") as f:
            raw = json.load(f)
    except Exception as e:
        warn(f"Failed to load JSON {path}: {e}")
        return []

    # Accept either list or {"posts": [...]}
    if isinstance(raw, dict) and "posts" in raw and isinstance(raw["posts"], list):
        posts = raw["posts"]
    elif isinstance(raw, list):
        posts = raw
    else:
        # try to find a top-level list in rough structure
        # fallback: try to extract 'data.children' like reddit export
        if isinstance(raw, dict) and raw.get("data") and isinstance(raw["data"].get("children"), list):
            posts = [c.get("data") for c in raw["data"]["children"] if c.get("data")]
        else:
            warn(f"JSON format not recognized for {path}, skipping.")
            return []

    # Normalize and ensure post_id exists
    normalized = []
    for p in posts:
        if not isinstance(p, dict):
            continue
        # create post_id if missing using permalink or title+created_utc fallback
        pid = p.get("post_id") or p.get("id") or p.get("name")
        if not pid:
            # fallback: permalink or title+created
            if p.get("permalink"):
                pid = p.get("permalink")
            else:
                pid = f"gen_{hash((p.get('title') or '') + str(p.get('created_utc') or ''))}"
        p['post_id'] = str(pid)
        # comments_blob generation will be done later
        normalized.append(p)
    return normalized

def discover_json_files(data_dir: str) -> List[str]:
    """
    Robust discovery of JSON files to ingest:
      - Prefer files that end with '_full.json' (stable dataset exports).
      - Also include other '*.json' files (but list _full ones first).
      - Ignore hidden files (names starting with .).
      - Return absolute paths, deduplicated and sorted for determinism.
      - Log discovered files for debugging.
    """
    out = []

    if not os.path.isdir(data_dir):
        _logger.warning(f"Data directory not found: {data_dir}")
        return []

    # list all entries once (avoid glob quirks across platforms)
    try:
        all_names = sorted(os.listdir(data_dir))
    except Exception as e:
        _logger.warning(f"Failed to list data dir {data_dir}: {e}")
        return []

    # helper to join and check
    def fullpath(name):
        return os.path.join(data_dir, name)

    # pick *_full.json first
    full_matches = [n for n in all_names if not n.startswith('.') and fnmatch.fnmatch(n, '*_full.json')]
    other_jsons = [n for n in all_names if not n.startswith('.') and fnmatch.fnmatch(n, '*.json') and n not in full_matches]

    chosen = full_matches + other_jsons

    # convert to absolute normalized paths and ensure files exist
    resolved = []
    for n in chosen:
        p = fullpath(n)
        if os.path.isfile(p):
            resolved.append(os.path.normpath(p))
        else:
            _logger.debug(f"Skipping non-file: {p}")

    # dedupe while preserving order
    seen = set()
    deduped = []
    for p in resolved:
        if p not in seen:
            seen.add(p)
            deduped.append(p)

    if not deduped:
        _logger.info(f"No JSON files discovered in {data_dir}")
    else:
        _logger.info(f"Discovered {len(deduped)} JSON files to load:")
        for p in deduped:
            _logger.info(f"  - {p}")

    return deduped
# ---------------------
# FAISS builder
# ---------------------
def build_faiss_index(embeddings: np.ndarray, out_index_path: str):
    dim = embeddings.shape[1]
    info(f"Building FAISS index (dim={dim})")
    index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors -> cosine
    index.add(embeddings.astype(np.float32))
    faiss.write_index(index, out_index_path)
    info(f"FAISS index saved to {out_index_path}")
    return index

# ---------------------
# Main flow
# ---------------------
def parse_args():
    ap = argparse.ArgumentParser(description="db_loader: ingest JSON -> SQLite + embeddings + FAISS")
    ap.add_argument("--json", help="Single JSON file to load (overrides --data-dir)", default=None)
    ap.add_argument("--data-dir", help="Directory to auto-discover JSON files (default: data)", default="data")
    ap.add_argument("--out", help="SQLite DB output path", default="data/confessions.db")
    ap.add_argument("--emb-out", help="Numpy embeddings output path", default="data/embeddings.npy")
    ap.add_argument("--faiss-out", help="FAISS index output path", default="data/faiss.index")
    ap.add_argument("--model", help="Embedding model name", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--append", action="store_true", help="Append only new posts to existing DB; do not rebuild embeddings/index unless --force-rebuild-faiss")
    ap.add_argument("--force-rebuild-faiss", action="store_true", help="Force rebuilding FAISS and embeddings even in append mode")
    ap.add_argument("--force-insert", action="store_true", help="Force insert posts even if post_id exists (overwrites) -- USE WITH CAUTION")
    ap.add_argument("--backup-db", action="store_true", help="If DB exists and appears corrupted, back it up before recreating")
    return ap.parse_args()

def safe_backup_db(db_path: str):
    if os.path.exists(db_path):
        ts = int(time.time())
        bak = f"{db_path}.bak.{ts}"
        shutil.copy2(db_path, bak)
        info(f"Backed up existing DB to {bak}")

def main():
    args = parse_args()

    # Determine files to load
    files = []
    if args.json:
        if os.path.exists(args.json):
            files = [args.json]
        else:
            err(f"Specified JSON does not exist: {args.json}")
            return
    else:
        files = discover_json_files(args.data_dir)
    if not files:
        err("No JSON files found to ingest. Exiting.")
        return

    info(f"Discovered {len(files)} JSON files to load.")
    for f in files:
        info(f"  - {f}")

    # Load and merge posts
    merged_posts = []
    for fpath in files:
        loaded = load_posts_from_file(fpath)
        info(f"Loaded {len(loaded)} posts from {fpath}")
        merged_posts.extend(loaded)

    info(f"Total merged posts (pre-dedup): {len(merged_posts)}")

    # Normalize comments_blob for each post
    for p in merged_posts:
        p["comments_blob"] = flatten_comments(p.get("comments", [])) if p.get("comments") else p.get("comments_blob", "") or ""

    # Connect to DB (safely)
    try:
        conn = safe_connect(args.out)
    except Exception as e:
        err(f"Failed to open DB {args.out}: {e}")
        return

    # Create schema if needed
    try:
        create_schema(conn)
    except sqlite3.DatabaseError as e:
        err(f"Database error during schema creation: {e}")
        if args.backup_db:
            safe_backup_db(args.out)
            info("Attempting to recreate DB after backup...")
            try:
                os.remove(args.out)
                conn = safe_connect(args.out)
                create_schema(conn)
            except Exception as ee:
                err(f"Failed to recreate DB: {ee}")
                return
        else:
            return

    existing_ids = get_existing_post_ids(conn)
    info(f"Existing posts in DB: {len(existing_ids)}")

    # Build list of posts to insert (skip duplicates unless --force-insert)
    if args.force_insert:
        to_insert = merged_posts
    else:
        seen = set()
        to_insert = []
        for p in merged_posts:
            pid = str(p.get("post_id"))
            if pid in seen:
                continue
            seen.add(pid)
            if pid in existing_ids:
                continue
            to_insert.append(p)

    info(f"Posts to insert: {len(to_insert)} (skipped {len(merged_posts) - len(to_insert)} duplicates/existing)")

    # Insert posts
    if to_insert:
        info("Indexing posts into SQLite...")
        for post in tqdm(to_insert, desc="Index posts"):
            try:
                index_post(conn, post)
            except sqlite3.DatabaseError as e:
                warn(f"Failed to insert post {post.get('post_id')}: {e}")
        info("Post ingestion complete.")
    else:
        info("No new posts to insert.")

    # If append and no force rebuild, skip embeddings / faiss rebuild
    do_build_embeddings = True
    if args.append and not args.force_rebuild_faiss:
        # if embeddings/faiss files exist, skip rebuilding
        if os.path.exists(args.emb_out) and os.path.exists(args.faiss_out):
            info("Append mode and embeddings/faiss exist -> skipping embedding rebuild. Use --force-rebuild-faiss to override.")
            do_build_embeddings = False
        else:
            info("Append mode but embeddings/faiss not found -> will build embeddings/index.")

    # Build text list (full DB or just newly inserted?)
    # For simplicity and correctness we will rebuild embeddings for ALL DB posts when building.
    if do_build_embeddings:
        info("Building text list from DB for embedding...")
        cur = conn.cursor()
        cur.execute("SELECT rowid, title, selftext, comments_blob FROM posts ORDER BY rowid;")
        rows = cur.fetchall()
        texts = []
        rowids = []
        for r in rows:
            rowid = r[0]
            title = r[1] or ""
            selftext = r[2] or ""
            comments_blob = r[3] or ""
            text = f"{title}\n{selftext}\n{comments_blob}"
            texts.append(text[:1600])  # truncate to limit
            rowids.append(rowid)

        info(f"Generating embeddings for {len(texts)} documents (batch_size={args.batch_size})")
        tokenizer, model, device = load_embedding_model(args.model)
        all_embs = []
        for i in tqdm(range(0, len(texts), args.batch_size), desc="Embedding"):
            batch = texts[i:i + args.batch_size]
            emb = embed_texts_batch(tokenizer, model, device, batch)
            all_embs.append(emb)
        if not all_embs:
            err("No embeddings generated; aborting FAISS build.")
            return
        embeddings = np.vstack(all_embs)
        # normalize
        embeddings = l2_normalize(embeddings)
        info(f"Saving embeddings numpy to {args.emb_out}")
        np.save(args.emb_out, embeddings)
        info("Building FAISS index...")
        build_faiss_index(embeddings, args.faiss_out)
    else:
        info("Skipping embeddings/faiss rebuild as requested.")

    conn.close()
    info("[DONE] Database, embeddings, and FAISS index created/updated.")

if __name__ == "__main__":
    main()
