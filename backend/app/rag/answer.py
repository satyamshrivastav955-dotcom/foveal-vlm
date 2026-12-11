"""Grounded question answering over the temporal memory."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from ..memory.store import Memory, MemoryStore, fmt_ts, fmt_wall
from .retriever import Retrieval, TemporalRetriever


class TextLLM(Protocol):
    def chat(self, system: str, user: str, max_new_tokens: int = 256, priority: int = 0) -> str: ...


SYSTEM = (
    "You are the memory of a video-surveillance assistant. You answer questions ONLY from the "
    "timestamped observations provided. Observations are in chronological order. Rules:\n"
    "1. Cite timestamps in square brackets exactly as given, e.g. [00:01:05].\n"
    "2. When the user asks what happened, narrate events in time order with timestamps.\n"
    "3. Mention durations when an event spans time (e.g. 'from [00:01:05] to [00:02:10]').\n"
    "4. Observations marked 'motion+vlm' are confirmed by two sensors; 'motion' only means it was inferred from "
    "movement; treat lower-confidence items with hedged language.\n"
    "5. If the observations do not contain the answer, say you did not observe it. Never invent events.\n"
    "Be concise and specific."
)


def evidence_line(m: Memory, show_wall: bool = True) -> str:
    span = f"[{fmt_ts(m.t_start)}]" if m.t_end - m.t_start < 1.5 else f"[{fmt_ts(m.t_start)}]→[{fmt_ts(m.t_end)}]"
    wall = f" (clock {fmt_wall(m.wall_start)})" if show_wall and m.wall_start else ""
    src = {"both": "motion+vlm"}.get(m.source, m.source)
    who = f" {', '.join(m.tracks)}" if m.tracks else ""
    return f"{span}{wall} {m.level}/{m.type}{who} <{src}, conf {m.confidence:.2f}>: {m.text}"


@dataclass
class Answer:
    answer: str
    citations: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    plan: dict = field(default_factory=dict)


def citations_for(text: str, items: list[Memory]) -> list[dict]:
    cited = set(re.findall(r"\[(\d{2}:\d{2}:\d{2})\]", text))
    out = []
    for m in items:
        ts = fmt_ts(m.t_start)
        if ts in cited or fmt_ts(m.t_end) in cited:
            out.append({"id": m.id, "t": m.t_start, "ts": ts, "wall": fmt_wall(m.wall_start), "text": m.text,
                        "thumb": m.thumb, "type": m.type})
            cited.discard(ts)
    return out


class QAEngine:
    def __init__(self, store: MemoryStore, llm: TextLLM | None, top_k: int = 8, max_new_tokens: int = 320):
        self.store = store
        self.llm = llm
        self.retriever = TemporalRetriever(store, top_k=top_k)
        self.max_new_tokens = max_new_tokens

    def ask(self, question: str, sid: str, start_wall: float | None = None) -> Answer:
        r: Retrieval = self.retriever.retrieve(question, sid, start_wall)
        items = r.items[:80]
        if not items:
            return Answer("I have not observed anything yet in this session.", [], [], {})
        ev = "\n".join(evidence_line(m) for m in items)
        hint = ""
        if r.anchor is not None:
            hint = f"\nThe question refers to this anchor event: {evidence_line(r.anchor)}\n"
        if r.window != (None, None):
            a = fmt_ts(r.window[0]) if r.window[0] is not None else "start"
            b = fmt_ts(r.window[1]) if r.window[1] is not None else "now"
            hint += f"\nTime window considered: {a} to {b}.\n"
        typed = r.debug.get("typed") or []
        if typed:  # exact counts straight from the event log; small LLMs miscount otherwise
            by: dict[str, list[str]] = {}
            for e in typed:
                by.setdefault(e.type, []).append(f"[{fmt_ts(e.t_start)}]")
            hint += "\nExact counts from the event log: " + "; ".join(
                f"{len(v)} '{k}' event(s) at {', '.join(v)}" for k, v in by.items()) + ".\n"
        user = f"Observations:\n{ev}\n{hint}\nQuestion: {question}\nAnswer:"
        if self.llm is None:
            text = extractive_answer(items)
        else:
            text = self.llm.chat(SYSTEM, user, self.max_new_tokens, priority=0).strip()
        return Answer(text, citations_for(text, items),
                      [{"id": m.id, "line": evidence_line(m), "t": m.t_start, "thumb": m.thumb} for m in items],
                      {"t_from": r.window[0], "t_to": r.window[1], "anchor": r.anchor.text if r.anchor else None,
                       "chronological": r.plan.chronological, "ordinal": r.plan.ordinal})


def extractive_answer(items: list[Memory]) -> str:
    """No-LLM fallback: list the most relevant observations in order."""
    lines = [f"[{fmt_ts(m.t_start)}] {m.text}" for m in items if m.level in ("event", "segment")][:15]
    if not lines:
        lines = [f"[{fmt_ts(m.t_start)}] {m.text}" for m in items][:10]
    return "Relevant observations in order:\n" + "\n".join(lines)
