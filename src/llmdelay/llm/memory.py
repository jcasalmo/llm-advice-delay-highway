"""DiLu's 20-memory few-shot store (memories/20_mem, Apache-2.0), with local embeddings.

DiLu (vectorStore.py) embeds the full scenario description with OpenAI ada-002 and returns the
top-k memories by Chroma similarity. Here the 21 stored documents are re-embedded with
BAAI/bge-small-en-v1.5 on CPU (normalized; cosine = dot product), so no run depends on an API.
The query is the full `describe()` text, as in DiLu's retriveMemory().

Files (third_party/dilu/): memories_20.jsonl (document, human_question, LLM_response, action, ada
embedding is dropped) and memory_bge.npz (bge vectors). Built once by `python -m llmdelay.llm.memory`.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

from llmdelay.llm.cache import REPO_ROOT, LLMCache, text_key

DILU_DIR = REPO_ROOT / "third_party" / "dilu"
MEM_FILE = DILU_DIR / "memories_20.jsonl"
BGE_FILE = DILU_DIR / "memory_bge.npz"
PARQUET = DILU_DIR / "memories" / "20_mem" / "chroma-embeddings.parquet"
EMBED_MODEL = os.environ.get("LLMDELAY_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

_model = None
_model_lock = threading.Lock()


def embed_model():
    """Process-wide sentence-transformers model (CPU), loaded lazily."""
    global _model
    with _model_lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(EMBED_MODEL, device="cpu")
        return _model


_encode_lock = threading.Lock()


def embed(texts: list[str]) -> np.ndarray:
    m = embed_model()
    with _encode_lock:  # SentenceTransformer.encode is not guaranteed thread-safe
        v = m.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return v.astype(np.float32)


def build(force: bool = False) -> None:
    """Export the chroma parquet to jsonl and embed the documents with bge."""
    if MEM_FILE.exists() and BGE_FILE.exists() and not force:
        return
    import pandas as pd
    d = pd.read_parquet(PARQUET)
    rows = []
    for _, r in d.iterrows():
        md = json.loads(r["metadata"])
        rows.append({"id": r["id"], "document": r["document"], "human_question": md["human_question"],
                     "LLM_response": md["LLM_response"], "action": int(md["action"])})
    with open(MEM_FILE, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    vecs = embed([r["document"] for r in rows])
    ada = np.stack([np.asarray(e, dtype=np.float32) for e in d["embedding"]])
    np.savez(BGE_FILE, bge=vecs, ada=ada, ids=np.array([r["id"] for r in rows]), model=EMBED_MODEL)


class DrivingMemory:
    """retrieve(description, k) -> the k most similar memories (dicts with human_question,
    LLM_response, action, id), most similar first."""

    def __init__(self, cache: LLMCache | None = None):
        build()
        self.items = [json.loads(line) for line in open(MEM_FILE)]
        z = np.load(BGE_FILE)
        self.vecs = z["bge"]
        assert len(self.items) == len(self.vecs)
        self.cache = cache

    def query_vec(self, text: str) -> np.ndarray:
        key = text_key(EMBED_MODEL, text)
        if self.cache is not None:
            v = self.cache.get_emb(key)
            if v is not None:
                return v
        v = embed([text])[0]
        if self.cache is not None:
            self.cache.put_emb(key, EMBED_MODEL, v)
        return v

    def retrieve(self, description: str, k: int = 3) -> list[dict]:
        sims = self.vecs @ self.query_vec(description)
        order = np.argsort(-sims, kind="stable")[:k]
        return [dict(self.items[i], score=float(sims[i])) for i in order]


if __name__ == "__main__":
    build(force=True)
    print(f"wrote {MEM_FILE} and {BGE_FILE}")
