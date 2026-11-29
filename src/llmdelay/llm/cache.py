"""Disk cache for LLM replies and query embeddings (sqlite, WAL; safe across processes and threads).

Key = sha256(backend key + model + messages JSON + extra_body + generation params). Identical
prompts never cost twice and any run can be replayed offline. Path: $LLM_CACHE_PATH, else
llm_cache/cache.sqlite in the repo. One connection per (process, thread).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(os.environ.get("LLMDELAY_ROOT", Path(__file__).resolve().parents[3]))


def default_cache_path() -> Path:
    return Path(os.environ.get("LLM_CACHE_PATH", REPO_ROOT / "llm_cache" / "cache.sqlite"))


def cache_key(backend: str, model: str, messages: list[dict], extra_body: dict | None, params: dict) -> str:
    blob = json.dumps({"backend": backend, "model": model, "messages": messages,
                       "extra_body": extra_body or {}, "params": params},
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def text_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()


class LLMCache:
    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, backend TEXT, model TEXT,
        response TEXT NOT NULL, created REAL);
    CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, model TEXT, vec BLOB NOT NULL);
    """

    def __init__(self, path: str | Path | None = None, readonly: bool = False):
        self.path = Path(path) if path else default_cache_path()
        self.readonly = readonly
        self._local = threading.local()
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)

            def _init():
                con = self._con()
                con.executescript(self._SCHEMA)
                con.commit()
            self._retry(_init)

    def _con(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None or getattr(self._local, "pid", None) != os.getpid():
            if self.readonly:
                con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=60, check_same_thread=False)
            else:
                con = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
                try:
                    # Switching to WAL needs an exclusive lock and ignores the busy timeout, so
                    # many processes opening a new file at once can get "database is locked".
                    if con.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                        con.execute("PRAGMA journal_mode=WAL")
                    con.execute("PRAGMA synchronous=NORMAL")
                except sqlite3.OperationalError:
                    con.close()
                    raise
            self._local.con, self._local.pid = con, os.getpid()
        return con

    def _retry(self, fn, tries: int = 60):
        for i in range(tries):
            try:
                return fn()
            except sqlite3.OperationalError as e:  # "database is locked" under heavy contention
                if "locked" not in str(e) and "busy" not in str(e):
                    raise
                time.sleep(min(1.0, 0.05 * (i + 1)) * (0.5 + random.random()))
        return fn()

    # --- chat replies ---
    def get(self, key: str) -> dict | None:
        try:
            row = self._retry(lambda: self._con().execute(
                "SELECT response FROM calls WHERE key=?", (key,)).fetchone())
        except sqlite3.OperationalError:
            if self.readonly:
                return None
            raise
        return json.loads(row[0]) if row else None

    def put(self, key: str, backend: str, model: str, response: dict) -> None:
        if self.readonly:
            return
        def _w():
            con = self._con()
            con.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?)",
                        (key, backend, model, json.dumps(response, ensure_ascii=False), time.time()))
            con.commit()
        self._retry(_w)

    # --- embeddings ---
    def get_emb(self, key: str) -> np.ndarray | None:
        try:
            row = self._retry(lambda: self._con().execute("SELECT vec FROM emb WHERE key=?", (key,)).fetchone())
        except sqlite3.OperationalError:
            if self.readonly:
                return None
            raise
        return np.frombuffer(row[0], dtype=np.float32).copy() if row else None

    def put_emb(self, key: str, model: str, vec: np.ndarray) -> None:
        if self.readonly:
            return
        def _w():
            con = self._con()
            con.execute("INSERT OR REPLACE INTO emb VALUES (?,?,?)",
                        (key, model, np.asarray(vec, dtype=np.float32).tobytes()))
            con.commit()
        self._retry(_w)

    def count(self) -> int:
        return self._con().execute("SELECT COUNT(*) FROM calls").fetchone()[0]

    def checkpoint(self) -> None:
        """Fold the WAL into the main file (call at the end of a job, before syncing)."""
        if not self.readonly:
            self._con().execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def close(self) -> None:
        con = getattr(self._local, "con", None)
        if con is not None:
            con.close()
            self._local.con = None


def merge_caches(dst: str | Path, srcs: list[str | Path]) -> int:
    """Copy all rows of the source cache files into dst (INSERT OR IGNORE). Returns rows added."""
    out = LLMCache(dst)
    con = out._con()
    before = out.count()
    for s in srcs:
        con.execute("ATTACH DATABASE ? AS src", (str(s),))
        con.execute("INSERT OR IGNORE INTO calls SELECT * FROM src.calls")
        con.execute("INSERT OR IGNORE INTO emb SELECT * FROM src.emb")
        con.commit()
        con.execute("DETACH DATABASE src")
    return out.count() - before
