"""Temporal memory: SQLite (authoritative, ordered) + vector index (semantic recall).

Every memory row has a level:
  caption  – one VLM description of a clip
  event    – a discrete happening (enter, jump, fall, VLM-reported change ...), merged over time
  segment  – a ~30 s summary
  session  – a rolling summary of many segments

SQLite answers "what happened, in order, between t1 and t2" exactly; the vector index answers
"when did someone look at their phone?". Texts are embedded *with* their timestamp and the
preceding event so that vectors carry sequence/motion context.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

LEVELS = ("caption", "event", "segment", "session")


@dataclass
class Memory:
    session_id: str
    level: str
    type: str
    text: str
    t_start: float
    t_end: float
    wall_start: float
    wall_end: float
    tracks: list[str] = field(default_factory=list)
    confidence: float = 0.7
    source: str = "vlm"
    thumb: str | None = None
    data: dict = field(default_factory=dict)
    id: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def fmt_ts(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def fmt_wall(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


# ----------------------------------------------------------------------------------------------
# Embedders
# ----------------------------------------------------------------------------------------------
class Embedder:
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class STEmbedder(Embedder):
    """sentence-transformers (bge-small-en-v1.5, 33M params) – fast enough on CPU, tiny on GPU."""

    def __init__(self, model_id: str, device: str = "cpu", cache_dir: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_id, device=device, cache_folder=cache_dir)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim() or 384)
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32,
                                                show_progress_bar=False), dtype=np.float32)


class HashEmbedder(Embedder):
    """Dependency-free bag-of-words hashing embedder (tests / offline fallback)."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            for tok in _tokens(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-6)


def _tokens(text: str) -> list[str]:
    import re

    return re.findall(r"[a-z0-9]+", text.lower())


# ----------------------------------------------------------------------------------------------
# Vector indexes
# ----------------------------------------------------------------------------------------------
class VectorIndex:
    def add(self, ids: list[int], vecs: np.ndarray, metas: list[dict], docs: list[str]) -> None: ...
    def search(self, vec: np.ndarray, k: int, session_id: str, t_from: float | None, t_to: float | None,
               levels: list[str] | None) -> list[tuple[int, float]]: ...
    def update_meta(self, mid: int, meta: dict) -> None: ...


class NumpyIndex(VectorIndex):
    def __init__(self):
        self.ids: list[int] = []
        self.vecs: list[np.ndarray] = []
        self.metas: dict[int, dict] = {}

    def add(self, ids, vecs, metas, docs):
        for i, v, m in zip(ids, vecs, metas):
            if i in self.metas:
                self.vecs[self.ids.index(i)] = v
            else:
                self.ids.append(i)
                self.vecs.append(v)
            self.metas[i] = m

    def update_meta(self, mid, meta):
        self.metas.setdefault(mid, {}).update(meta)

    def search(self, vec, k, session_id, t_from, t_to, levels):
        if not self.ids:
            return []
        M = np.stack(self.vecs)
        sims = M @ vec
        res = []
        for j in np.argsort(-sims):
            m = self.metas[self.ids[j]]
            if m["session_id"] != session_id:
                continue
            if levels and m["level"] not in levels:
                continue
            if t_from is not None and m["t_end"] < t_from:
                continue
            if t_to is not None and m["t_start"] > t_to:
                continue
            res.append((self.ids[j], float(sims[j])))
            if len(res) >= k:
                break
        return res


class ChromaIndex(VectorIndex):
    def __init__(self, path: Path):
        import chromadb
        from chromadb.config import Settings as CSettings

        self.client = chromadb.PersistentClient(path=str(path), settings=CSettings(anonymized_telemetry=False))
        self.col = self.client.get_or_create_collection("memories", metadata={"hnsw:space": "cosine"})

    def add(self, ids, vecs, metas, docs):
        self.col.upsert(ids=[str(i) for i in ids], embeddings=vecs.tolist(), metadatas=metas, documents=docs)

    def update_meta(self, mid, meta):
        try:
            self.col.update(ids=[str(mid)], metadatas=[meta])
        except Exception as e:  # pragma: no cover
            log.debug("chroma meta update failed: %s", e)

    def search(self, vec, k, session_id, t_from, t_to, levels):
        conds: list[dict] = [{"session_id": session_id}]
        if t_from is not None:
            conds.append({"t_end": {"$gte": float(t_from)}})
        if t_to is not None:
            conds.append({"t_start": {"$lte": float(t_to)}})
        if levels:
            conds.append({"level": {"$in": list(levels)}})
        where = conds[0] if len(conds) == 1 else {"$and": conds}
        try:
            r = self.col.query(query_embeddings=[vec.tolist()], n_results=k, where=where)
        except Exception as e:
            log.warning("chroma query failed: %s", e)
            return []
        ids = r.get("ids", [[]])[0]
        dists = r.get("distances", [[]])[0]
        return [(int(i), 1.0 - float(d)) for i, d in zip(ids, dists)]


# ----------------------------------------------------------------------------------------------
# Store
# ----------------------------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, kind TEXT, source TEXT, created REAL, start_wall REAL,
  status TEXT, watch_list TEXT, info TEXT
);
CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, level TEXT, type TEXT, text TEXT,
  t_start REAL, t_end REAL, wall_start REAL, wall_end REAL, tracks TEXT, confidence REAL,
  source TEXT, thumb TEXT, data TEXT
);
CREATE INDEX IF NOT EXISTS ix_mem_time ON memories(session_id, t_start);
CREATE INDEX IF NOT EXISTS ix_mem_level ON memories(session_id, level, t_start);
"""


class MemoryStore:
    def __init__(self, db_path: Path | str, embedder: Embedder, index: VectorIndex | None = None):
        self.db_path = str(db_path)
        self.embedder = embedder
        self.index = index or NumpyIndex()
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self._version: dict[str, int] = {}  # bumps on every write -> BM25 cache invalidation

    # ---------------- sessions ----------------
    def create_session(self, sid: str, kind: str, source: str, start_wall: float, watch_list: list[str],
                       info: dict | None = None) -> None:
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?,?,?)",
                              (sid, kind, source, time.time(), start_wall, "running", json.dumps(watch_list),
                               json.dumps(info or {})))
            self.conn.commit()

    def set_session_status(self, sid: str, status: str) -> None:
        with self._lock:
            self.conn.execute("UPDATE sessions SET status=? WHERE id=?", (status, sid))
            self.conn.commit()

    def mark_interrupted(self) -> int:
        """Called at server start: sessions still 'running'/'starting' in the DB died with the previous process."""
        with self._lock:
            n = self.conn.execute("UPDATE sessions SET status='interrupted' WHERE status IN ('running','starting')").rowcount
            self.conn.commit()
        return n

    def sessions(self) -> list[dict]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM sessions ORDER BY created DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["watch_list"] = json.loads(d["watch_list"] or "[]")
            d["info"] = json.loads(d["info"] or "{}")
            d["n_memories"] = self.count(d["id"])
            out.append(d)
        return out

    def session(self, sid: str) -> dict | None:
        return next((s for s in self.sessions() if s["id"] == sid), None)

    # ---------------- memories ----------------
    def embed_text(self, m: Memory) -> str:
        tr = f" [{', '.join(m.tracks)}]" if m.tracks else ""
        prev = m.data.get("prev")
        ctx = f" (after: {prev})" if prev else ""
        return f"[{fmt_ts(m.t_start)}-{fmt_ts(m.t_end)}] {m.level}/{m.type}{tr}: {m.text}{ctx}"

    def add(self, m: Memory) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO memories (session_id,level,type,text,t_start,t_end,wall_start,wall_end,tracks,"
                "confidence,source,thumb,data) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (m.session_id, m.level, m.type, m.text, m.t_start, m.t_end, m.wall_start, m.wall_end,
                 json.dumps(m.tracks), m.confidence, m.source, m.thumb, json.dumps(m.data)))
            self.conn.commit()
            m.id = int(cur.lastrowid)
            self._version[m.session_id] = self._version.get(m.session_id, 0) + 1
        vec = self.embedder.encode([self.embed_text(m)])
        self.index.add([m.id], vec, [self._meta(m)], [m.text])
        return m.id

    def extend(self, mid: int, t_end: float, wall_end: float, text: str | None = None) -> None:
        with self._lock:
            if text is None:
                self.conn.execute("UPDATE memories SET t_end=?, wall_end=? WHERE id=?", (t_end, wall_end, mid))
            else:
                self.conn.execute("UPDATE memories SET t_end=?, wall_end=?, text=? WHERE id=?",
                                  (t_end, wall_end, text, mid))
            self.conn.commit()
            row = self.conn.execute("SELECT session_id FROM memories WHERE id=?", (mid,)).fetchone()
            if row:
                self._version[row[0]] = self._version.get(row[0], 0) + 1
        self.index.update_meta(mid, {"t_end": float(t_end)})

    def fuse(self, mid: int, t_end: float, text: str, boost: float = 0.2) -> None:
        """Mark an event as confirmed by a second modality (motion + VLM) and re-embed its text."""
        with self._lock:
            self.conn.execute(
                "UPDATE memories SET text=?, source='both', confidence=MIN(0.95, confidence+?), "
                "t_end=MAX(t_end, ?), wall_end=wall_start + (MAX(t_end, ?) - t_start) WHERE id=?",
                (text, boost, t_end, t_end, mid))
            self.conn.commit()
        m = self.get([mid])
        if m:
            self._version[m[0].session_id] = self._version.get(m[0].session_id, 0) + 1
            self.index.add([mid], self.embedder.encode([self.embed_text(m[0])]), [self._meta(m[0])], [m[0].text])

    @staticmethod
    def _meta(m: Memory) -> dict:
        return {"session_id": m.session_id, "level": m.level, "type": m.type, "t_start": float(m.t_start),
                "t_end": float(m.t_end), "tracks": ",".join(m.tracks)}

    @staticmethod
    def _row(r: sqlite3.Row) -> Memory:
        return Memory(id=r["id"], session_id=r["session_id"], level=r["level"], type=r["type"], text=r["text"],
                      t_start=r["t_start"], t_end=r["t_end"], wall_start=r["wall_start"], wall_end=r["wall_end"],
                      tracks=json.loads(r["tracks"] or "[]"), confidence=r["confidence"], source=r["source"],
                      thumb=r["thumb"], data=json.loads(r["data"] or "{}"))

    def get(self, ids: list[int]) -> list[Memory]:
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        with self._lock:
            rows = self.conn.execute(f"SELECT * FROM memories WHERE id IN ({q})", ids).fetchall()
        return [self._row(r) for r in rows]

    def list(self, session_id: str, levels: list[str] | None = None, t_from: float | None = None,
             t_to: float | None = None, limit: int | None = None, desc: bool = False) -> list[Memory]:
        sql = "SELECT * FROM memories WHERE session_id=?"
        args: list = [session_id]
        if levels:
            sql += f" AND level IN ({','.join('?' * len(levels))})"
            args += list(levels)
        if t_from is not None:
            sql += " AND t_end >= ?"
            args.append(t_from)
        if t_to is not None:
            sql += " AND t_start <= ?"
            args.append(t_to)
        sql += f" ORDER BY t_start {'DESC' if desc else 'ASC'}, id {'DESC' if desc else 'ASC'}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._lock:
            rows = self.conn.execute(sql, args).fetchall()
        return [self._row(r) for r in rows]

    def neighbors(self, m: Memory, k: int = 1, levels: list[str] | None = None) -> list[Memory]:
        levels = levels or [m.level]
        lv = ",".join("?" * len(levels))
        with self._lock:
            before = self.conn.execute(
                f"SELECT * FROM memories WHERE session_id=? AND level IN ({lv}) AND t_start < ? "
                f"ORDER BY t_start DESC LIMIT ?", [m.session_id, *levels, m.t_start, k]).fetchall()
            after = self.conn.execute(
                f"SELECT * FROM memories WHERE session_id=? AND level IN ({lv}) AND t_start > ? "
                f"ORDER BY t_start ASC LIMIT ?", [m.session_id, *levels, m.t_start, k]).fetchall()
        return [self._row(r) for r in [*before, *after]]

    def count(self, session_id: str, level: str | None = None) -> int:
        with self._lock:
            if level:
                return self.conn.execute("SELECT COUNT(*) FROM memories WHERE session_id=? AND level=?",
                                         (session_id, level)).fetchone()[0]
            return self.conn.execute("SELECT COUNT(*) FROM memories WHERE session_id=?", (session_id,)).fetchone()[0]

    def version(self, session_id: str) -> int:
        return self._version.get(session_id, 0)

    def dense_search(self, query: str, session_id: str, k: int, t_from=None, t_to=None, levels=None):
        vec = self.embedder.encode([query])[0]
        return self.index.search(vec, k, session_id, t_from, t_to, levels)

    def delete_session(self, sid: str) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM memories WHERE session_id=?", (sid,))
            self.conn.execute("DELETE FROM sessions WHERE id=?", (sid,))
            self.conn.commit()
        if isinstance(self.index, ChromaIndex):
            try:
                self.index.col.delete(where={"session_id": sid})
            except Exception:
                pass
