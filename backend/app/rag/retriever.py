"""Hybrid temporal retriever.

1. parse the question for time constraints / event anchors / ordinals
2. resolve event anchors ("after the person fell") into a time bound via a dense lookup
3. dense (vector) + sparse (BM25) search inside the time window, fused with reciprocal-rank fusion
4. expand each hit with its neighbouring events (motion = what came before/after)
5. for chronology questions, include the full ordered event log of the window (compressed with
   segment summaries when it is long)
6. return everything sorted by time -> the LLM always reads evidence in temporal order
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from ..memory.store import Memory, MemoryStore
from .time_parser import QueryPlan, parse_query

_STOP = set("the a an is are was were be been of to in on at and or for with what who when where why how did do does "
            "it this that there their they he she his her them i you me my".split())


_TYPE_PATTERNS = {
    "jump": re.compile(r"\b(jump|hop|leap)"),
    "fall": re.compile(r"\b(fall|fell|collaps|trip|slip)"),
    "enter": re.compile(r"\b(enter|arriv|came in|come in|walk(ed)? in|appear)"),
    "exit": re.compile(r"\b(exit|leav|left|walk(ed)? out|disappear)"),
    "get_up": re.compile(r"\b(get|got|getting|stood|stand) up\b"),
    "lying": re.compile(r"\b(lying|lay|lie|on the (floor|ground))\b"),
}


def _tok(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP]


@dataclass
class Retrieval:
    plan: QueryPlan
    items: list[Memory]
    anchor: Memory | None = None
    window: tuple[float | None, float | None] = (None, None)
    debug: dict = field(default_factory=dict)


class TemporalRetriever:
    def __init__(self, store: MemoryStore, top_k: int = 8, max_chrono_events: int = 60):
        self.store = store
        self.top_k = top_k
        self.max_chrono_events = max_chrono_events
        self._bm25_cache: dict[str, tuple[int, BM25Okapi | None, list[Memory]]] = {}

    def _bm25(self, sid: str) -> tuple[BM25Okapi | None, list[Memory]]:
        ver = self.store.version(sid)
        cached = self._bm25_cache.get(sid)
        if cached and cached[0] == ver:
            return cached[1], cached[2]
        mems = self.store.list(sid, levels=["caption", "event", "segment"])
        corpus = [_tok(m.text + " " + m.type + " " + " ".join(m.tracks)) or ["_"] for m in mems]
        bm = BM25Okapi(corpus) if corpus else None
        self._bm25_cache[sid] = (ver, bm, mems)
        return bm, mems

    def _span(self, sid: str) -> float:
        last = self.store.list(sid, limit=1, desc=True)
        return last[0].t_end if last else 0.0

    def retrieve(self, question: str, sid: str, start_wall: float | None = None) -> Retrieval:
        duration = self._span(sid)
        plan = parse_query(question, start_wall, duration)
        t_from, t_to = plan.t_from, plan.t_to
        if plan.recency_s is not None:
            t_from = max(0.0, duration - plan.recency_s)

        anchor = None
        if plan.anchor_text:
            hits = self._hybrid(plan.anchor_text, sid, None, None, ["event", "caption"], k=3)
            if hits:
                anchor = hits[0]
                if plan.anchor_dir == "after":
                    t_from = anchor.t_start
                elif plan.anchor_dir == "before":
                    t_to = anchor.t_end
                else:
                    t_from, t_to = max(0.0, anchor.t_start - 15), anchor.t_end + 15

        k = self.top_k
        hits = self._hybrid(question, sid, t_from, t_to, ["caption", "event", "segment"], k=k)

        if plan.ordinal == "first":
            hits = self.store.list(sid, ["event", "caption"], t_from, t_to, limit=4) + hits
        elif plan.ordinal == "last":
            hits = self.store.list(sid, ["event", "caption"], t_from, t_to, limit=4, desc=True) + hits

        if plan.chronological or anchor is not None:
            events = self.store.list(sid, ["event"], t_from, t_to)
            if len(events) > self.max_chrono_events:
                segs = self.store.list(sid, ["segment"], t_from, t_to)
                keep = [e for e in events if e.type in ("enter", "exit", "fall", "jump", "get_up") or e.source == "both"]
                events = segs + keep[: self.max_chrono_events]
            hits = hits + events

        # event-type questions ("how many times did he jump?", "when did anyone fall?") need EVERY
        # event of that type in the window, not just the top-k most similar ones
        types = {t for t, pat in _TYPE_PATTERNS.items() if pat.search(question.lower())}
        typed: list[Memory] = []
        if types:
            typed = [e for e in self.store.list(sid, ["event"], t_from, t_to) if e.type in types]
            hits = hits + typed[: self.max_chrono_events]

        # neighbour expansion: what happened right before / after each top hit
        expanded: list[Memory] = list(hits)
        for h in hits[: max(3, k // 2)]:
            if h.level in ("event", "caption"):
                expanded += [n for n in self.store.neighbors(h, 1, ["event"])
                             if (t_from is None or n.t_end >= t_from) and (t_to is None or n.t_start <= t_to)]

        seen, items = set(), []
        for m in expanded:
            if m.id in seen:
                continue
            seen.add(m.id)
            items.append(m)
        if not items:  # nothing in window -> fall back to session-level summary
            items = self.store.list(sid, ["session", "segment"], limit=5, desc=True)
        if anchor is not None and anchor.id not in seen:
            items.append(anchor)
        items.sort(key=lambda m: (m.t_start, {"session": 0, "segment": 1, "event": 2, "caption": 3}[m.level]))
        return Retrieval(plan, items, anchor, (t_from, t_to), {"duration": duration, "typed": typed})

    def _hybrid(self, query: str, sid: str, t_from, t_to, levels: list[str], k: int) -> list[Memory]:
        dense = self.store.dense_search(query, sid, k * 3, t_from, t_to, levels)
        rank: dict[int, float] = {}
        for r, (mid, _s) in enumerate(dense):
            rank[mid] = rank.get(mid, 0.0) + 1.0 / (60 + r)
        bm, mems = self._bm25(sid)
        if bm is not None:
            q = _tok(query)
            if q:
                scores = bm.get_scores(q)
                cand = [(s, m) for s, m in zip(scores, mems) if s > 0 and m.level in levels
                        and (t_from is None or m.t_end >= t_from) and (t_to is None or m.t_start <= t_to)]
                cand.sort(key=lambda x: -x[0])
                for r, (_s, m) in enumerate(cand[: k * 3]):
                    rank[m.id] = rank.get(m.id, 0.0) + 1.0 / (60 + r)
        best = sorted(rank.items(), key=lambda x: -x[1])[:k]
        by_id = {m.id: m for m in self.store.get([i for i, _ in best])}
        return [by_id[i] for i, _ in best if i in by_id]
