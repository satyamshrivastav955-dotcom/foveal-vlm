"""Timestamped storyline of everything that was observed.

Two outputs:
* ``timeline`` – deterministic, straight from the SQLite event log (exact timestamps, never
  hallucinated); key events are flagged.
* ``narrative`` – map-reduce prose: each chunk of ~40 events is condensed by the LLM into
  timestamped bullets, then the bullets are merged into one story.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..memory.store import Memory, MemoryStore, fmt_ts, fmt_wall
from .answer import TextLLM

KEY_TYPES = {"enter", "exit", "fall", "jump", "get_up", "lying", "start_moving", "stop", "scene"}

MAP_SYS = ("You convert timestamped observations from a video into a concise chronological list of what "
           "happened. Output one bullet per meaningful happening, formatted '- [hh:mm:ss] description'. Merge "
           "repetitive observations into one bullet with a time span. Keep every enter/exit/fall/jump. Do not invent.")
REDUCE_SYS = ("You are writing the final report of what a camera observed, for a human reader. Using the "
              "chronological notes, write:\n"
              "1) 'Summary:' one short paragraph telling the story in order (who, what, how it developed).\n"
              "2) 'Timeline:' 4-12 bullets '- [hh:mm:ss] what happened', merging repetitive notes into one bullet with "
              "a time span, keeping every entry/exit/jump/fall/get-up, in time order.\n"
              "Use only the notes; keep their timestamps exactly; do not invent anything.")


@dataclass
class Story:
    narrative: str
    timeline: list[dict] = field(default_factory=list)
    n_events: int = 0


def story_line(m: Memory) -> str:
    span = f"[{fmt_ts(m.t_start)}]" if m.t_end - m.t_start < 1.5 else f"[{fmt_ts(m.t_start)}–{fmt_ts(m.t_end)}]"
    clock = f" ({fmt_wall(m.wall_start)})" if m.wall_start else ""
    tag = " (confirmed by motion + vision)" if m.source == "both" else ""
    return f"- {span}{clock} {m.text}{tag}"


def _timeline(events: list[Memory]) -> list[dict]:
    out = []
    for e in events:
        out.append({"id": e.id, "t": e.t_start, "t_end": e.t_end, "ts": fmt_ts(e.t_start), "ts_end": fmt_ts(e.t_end),
                    "wall": fmt_wall(e.wall_start) if e.wall_start else None, "type": e.type, "text": e.text,
                    "tracks": e.tracks, "source": e.source, "confidence": e.confidence, "thumb": e.thumb,
                    "key": e.type in KEY_TYPES or e.source == "both"})
    return out


class StoryTeller:
    def __init__(self, store: MemoryStore, llm: TextLLM | None, chunk: int = 40, max_new_tokens: int = 500):
        self.store = store
        self.llm = llm
        self.chunk = chunk
        self.max_new_tokens = max_new_tokens

    def tell(self, sid: str, t_from: float | None = None, t_to: float | None = None) -> Story:
        events = self.store.list(sid, ["event"], t_from, t_to)
        timeline = _timeline(events)
        if not events:
            caps = self.store.list(sid, ["caption"], t_from, t_to)
            if not caps:
                return Story("Nothing has been observed yet.", [], 0)
            events = caps
        if self.llm is None:
            lines = [f"- [{t['ts']}]" + (f" ({t['wall']})" if t["wall"] else "") + f" {t['text']}" for t in timeline]
            return Story("Timeline:\n" + "\n".join(lines), timeline, len(events))

        # drop low-information VLM chatter; keep key events, actions and changes
        events = [e for e in events if e.type != "scene" or e is events[0]]
        # MAP: chunk the log (use segment summaries for very long sessions)
        if len(events) > self.chunk * 6:
            segs = self.store.list(sid, ["segment"], t_from, t_to)
            keys = [e for e in events if e.type in KEY_TYPES or e.source == "both"]
            events = sorted(segs + keys, key=lambda m: m.t_start)
        bullets: list[str] = []
        for i in range(0, len(events), self.chunk):
            part = events[i: i + self.chunk]
            ev = "\n".join(story_line(m) for m in part)
            if len(events) <= self.chunk:  # small enough: single pass
                bullets = [ev]
                break
            bullets.append(self.llm.chat(MAP_SYS, f"Observations:\n{ev}\n\nChronological bullets:", 350, priority=1))
        # REDUCE
        body = "\n".join(bullets)
        narrative = self.llm.chat(REDUCE_SYS, f"Chronological notes:\n{body}\n\nFinal report:", self.max_new_tokens,
                                  priority=1).strip()
        return Story(narrative, timeline, len(events))
