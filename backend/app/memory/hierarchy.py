"""Hierarchical memory: captions -> segment summaries -> session summary.

Keeps both the RAG context and the VLM's rolling-summary prompt bounded for arbitrarily long
streams. Summaries are produced by the same Qwen model in text-only mode at background priority.
"""
from __future__ import annotations

import logging

from .store import Memory, MemoryStore, fmt_ts

log = logging.getLogger(__name__)

SEG_SYS = ("Summarise these timestamped video observations into 1-3 sentences describing what happened in this "
           "time span, in chronological order, mentioning who did what and any movement. Keep timestamps like "
           "[hh:mm:ss] for key moments. Do not invent details.")
ROLL_SYS = ("Merge these consecutive segment summaries of a video into one short paragraph (max 5 sentences) "
            "capturing the overall story so far in chronological order with key timestamps.")


class HierarchicalMemory:
    def __init__(self, store: MemoryStore, sid: str, llm, segment_s: float = 30.0, per_rollup: int = 10):
        self.store = store
        self.sid = sid
        self.llm = llm
        self.segment_s = segment_s
        self.per_rollup = per_rollup
        self.seg_start = 0.0
        self.seg_wall = 0.0
        self.segments_since_rollup = 0
        self.rolling_summary = ""  # fed back to the VLM as long-term context

    def maybe_close_segment(self, t_now: float, wall_now: float, force: bool = False) -> Memory | None:
        if not force and t_now - self.seg_start < self.segment_s:
            return None
        t0, w0 = self.seg_start, self.seg_wall
        self.seg_start, self.seg_wall = t_now, wall_now
        caps = self.store.list(self.sid, ["caption", "event"], t0, t_now)
        caps = [c for c in caps if c.t_start >= t0 - 0.5]
        if not caps:
            return None
        lines = "\n".join(f"[{fmt_ts(c.t_start)}] {c.text}" for c in caps[:40])
        if self.llm is not None:
            try:
                text = self.llm.chat(SEG_SYS, lines + "\n\nSummary:", 140, priority=2).strip()
            except Exception as e:  # pragma: no cover
                log.warning("segment summary failed: %s", e)
                text = caps[-1].text
        else:
            text = "; ".join(c.text for c in caps if c.level == "event")[:400] or caps[-1].text
        seg = Memory(self.sid, "segment", "summary", text, t0, t_now, w0 or caps[0].wall_start, wall_now,
                     sorted({t for c in caps for t in c.tracks}), 0.8, "summary", caps[len(caps) // 2].thumb)
        self.store.add(seg)
        self.segments_since_rollup += 1
        self._update_rolling(seg)
        if self.segments_since_rollup >= self.per_rollup:
            self._rollup(t_now, wall_now)
        return seg

    def _update_rolling(self, seg: Memory) -> None:
        recent = self.store.list(self.sid, ["segment"], limit=3, desc=True)[::-1]
        sess = self.store.list(self.sid, ["session"], limit=1, desc=True)
        parts = ([f"Earlier: {sess[0].text}"] if sess else []) + [f"[{fmt_ts(s.t_start)}] {s.text}" for s in recent]
        self.rolling_summary = " ".join(parts)[-900:]

    def _rollup(self, t_now: float, wall_now: float) -> None:
        self.segments_since_rollup = 0
        segs = self.store.list(self.sid, ["segment"], limit=self.per_rollup, desc=True)[::-1]
        prev = self.store.list(self.sid, ["session"], limit=1, desc=True)
        body = (f"Story before: {prev[0].text}\n" if prev else "") + "\n".join(
            f"[{fmt_ts(s.t_start)}-{fmt_ts(s.t_end)}] {s.text}" for s in segs)
        if self.llm is not None:
            try:
                text = self.llm.chat(ROLL_SYS, body + "\n\nMerged summary:", 220, priority=2).strip()
            except Exception as e:  # pragma: no cover
                log.warning("rollup failed: %s", e)
                return
        else:
            text = body[-600:]
        t0 = prev[0].t_start if prev else (segs[0].t_start if segs else 0.0)
        w0 = prev[0].wall_start if prev else (segs[0].wall_start if segs else wall_now)
        self.store.add(Memory(self.sid, "session", "summary", text, t0, t_now, w0, wall_now, [], 0.8, "summary"))
