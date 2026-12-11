"""Parse temporal intent out of a natural-language question.

Handles:
  * absolute stream time  – "at 1:05", "at 00:02:30", "around 90 seconds", "at 2 min"
  * wall-clock time       – "at 1 pm", "at 13:05", "at 1:05 pm" (resolved against the session start)
  * ranges                – "between 0:30 and 1:10", "from 13:00 to 13:10"
  * relative to a time    – "after 2:00", "before 1:30"
  * relative to an event  – "after the person fell", "before he entered"  (anchor resolved later)
  * recency               – "in the last 5 minutes", "recently", "just now"
  * ordinals              – "first", "last", "at the beginning", "at the end"
  * chronology requests   – "what happened", "sequence", "timeline", "story", "in order"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

_T = r"(\d{1,2}(?::\d{2}){1,2}(?:\s*[ap]\.?m\.?)?|\d{1,2}\s*[ap]\.?m\.?|\d+(?:\.\d+)?\s*(?:s|sec|secs|seconds?|m|min|mins|minutes?|h|hrs?|hours?))"


@dataclass
class QueryPlan:
    text: str
    t_from: float | None = None
    t_to: float | None = None
    anchor_text: str | None = None
    anchor_dir: str | None = None  # after | before
    ordinal: str | None = None  # first | last
    chronological: bool = False
    recency_s: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def has_time(self) -> bool:
        return self.t_from is not None or self.t_to is not None


def _unit_seconds(num: float, unit: str) -> float:
    u = unit.lower()
    if u.startswith("h"):
        return num * 3600
    if u.startswith("m"):
        return num * 60
    return num


def parse_time_token(tok: str, start_wall: float | None, duration: float | None) -> float | None:
    """Return seconds since session start."""
    tok = tok.strip().lower().replace(".", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?|m|min|mins|minutes?|h|hrs?|hours?)", tok)
    if m:
        return _unit_seconds(float(m.group(1)), m.group(2))
    ampm = None
    m = re.search(r"\s*([ap])m$", tok)
    if m:
        ampm = m.group(1)
        tok = tok[: m.start()].strip()
    parts = [int(p) for p in tok.split(":")]
    if ampm:  # definitely wall clock
        h = parts[0] % 12 + (12 if ampm == "p" else 0)
        mm = parts[1] if len(parts) > 1 else 0
        ss = parts[2] if len(parts) > 2 else 0
        return _wall_to_rel(h, mm, ss, start_wall)
    if len(parts) == 3:
        rel = parts[0] * 3600 + parts[1] * 60 + parts[2]
        wall = _wall_to_rel(parts[0], parts[1], parts[2], start_wall)
    else:
        rel = parts[0] * 60 + parts[1]  # mm:ss
        wall = _wall_to_rel(parts[0], parts[1], 0, start_wall) if parts[0] < 24 else None
    # prefer the interpretation that lands inside the recorded span
    span = (duration or 0) + 60
    if wall is not None and 0 <= wall <= span and not (0 <= rel <= span):
        return wall
    return rel


def _wall_to_rel(h: int, m: int, s: int, start_wall: float | None) -> float | None:
    if start_wall is None or h > 23 or m > 59:
        return None
    d = datetime.fromtimestamp(start_wall)
    target = d.replace(hour=h, minute=m, second=s, microsecond=0).timestamp()
    return target - start_wall


def parse_query(q: str, start_wall: float | None = None, duration: float | None = None) -> QueryPlan:
    plan = QueryPlan(text=q)
    ql = q.lower()

    if re.search(r"\b(what happened|sequence|timeline|story|in order|chronolog|step by step|summar|overview|"
                 r"everything|walk me through)\b", ql):
        plan.chronological = True

    m = re.search(rf"\b(?:between|from)\s+{_T}\s+(?:and|to|-|until|till)\s+{_T}", ql)
    if m:
        a = parse_time_token(m.group(1), start_wall, duration)
        b = parse_time_token(m.group(2), start_wall, duration)
        if a is not None and b is not None:
            plan.t_from, plan.t_to = min(a, b), max(a, b)
            plan.notes.append("range")
    if not plan.has_time:
        m = re.search(rf"\b(after|since|before|until|till|by)\s+{_T}", ql)
        if m:
            t = parse_time_token(m.group(2), start_wall, duration)
            if t is not None:
                if m.group(1) in ("after", "since"):
                    plan.t_from = t
                else:
                    plan.t_to = t
                plan.notes.append(m.group(1))
    if not plan.has_time:
        m = re.search(rf"\b(?:at|around|about|near)\s+{_T}", ql)
        if m:
            t = parse_time_token(m.group(1), start_wall, duration)
            if t is not None:
                plan.t_from, plan.t_to = max(0.0, t - 10), t + 10
                plan.notes.append("at")

    m = re.search(r"\b(?:in the |during the )?(?:last|past|previous)\s+(\d+(?:\.\d+)?)\s*"
                  r"(s|sec|secs|seconds?|m|min|mins|minutes?|h|hrs?|hours?)\b", ql)
    if m:
        plan.recency_s = _unit_seconds(float(m.group(1)), m.group(2))
    elif re.search(r"\b(just now|recently|right now|currently|at the moment|latest)\b", ql):
        plan.recency_s = 30.0

    if not plan.has_time:
        m = re.search(r"\b(after|before|once|when)\s+(?:the |a |he |she |they |someone |somebody )?(.{3,60}?)"
                      r"(?:[?.!,]|$| what| who| how| did| does| and)", ql)
        if m and not re.match(r"\d", m.group(2)):
            plan.anchor_dir = "after" if m.group(1) in ("after", "once") else ("before" if m.group(1) == "before"
                                                                                else "when")
            plan.anchor_text = m.group(2).strip()

    if re.search(r"\b(first|initially|at the (?:beginning|start)|earliest)\b", ql):
        plan.ordinal = "first"
    elif re.search(r"\b(last|finally|at the end|most recent(?:ly)?|latest)\b", ql) and plan.recency_s is None:
        plan.ordinal = "last"
    return plan
