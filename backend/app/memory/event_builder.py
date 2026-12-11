"""Turns raw VLM captions + tracker motion events into a clean, merged, timestamped event log.

* Every VLM call becomes a ``caption`` memory (dense description).
* Per-entity actions reported by the VLM become ``event`` memories. If the action is unchanged
  since the previous call, the existing event's ``t_end`` is extended instead of inserting a
  duplicate, so "person_1 is sitting" for 20 minutes is ONE event spanning 20 minutes.
* Kinematic events (enter/exit/jump/fall...) from the motion analyser are inserted directly; when
  the VLM independently reports the same thing within a few seconds, the two are fused
  (source="both", confidence boosted, VLM wording appended).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .motion import MotionEvent
from .store import Memory, MemoryStore

KEYWORDS = {
    "fall": [r"\bfalls?\b", r"\bfell\b", r"\bfalling\b", r"\bcollaps", r"\btrips?\b", r"\bslips?\b"],
    "jump": [r"\bjump", r"\bhops?\b", r"\bleap"],
    "enter": [r"\benter", r"\bwalks? in\b", r"\bappears?\b", r"\barriv", r"\bcomes? in"],
    "exit": [r"\bleav", r"\bexit", r"\bwalks? out\b", r"\bdisappear", r"\bno longer visible\b", r"\bout of (the )?frame"],
    "lying": [r"\blying\b", r"\bon the (ground|floor)\b"],
}
# phrases that refer back to an earlier happening ("after a fall", "previously jumped") are not new events
_BACKREF = re.compile(r"\b(after|previously|earlier|already|had|has|have|was|were|from the|since|following|recover|resum|"
                      r"get(s|ting)? up|got up|stopped)\b")
_NONE = {"", "none", "no", "n/a", "nothing", "no change", "null", "no notable change"}
_NOOP = re.compile(r"^(the )?(scene|frame|person\w*|they|no\b)?.*\b(no (significant |notable )?(change|movement|"
                   r"entities|people|one|action)|remains? (stationary|still|the same|unchanged|in)|nothing (new|happens)|"
                   r"not visible in the current|is static|unchanged)\b", re.I)


def _toks(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower())) - {"the", "a", "an", "is", "are", "and", "of", "to", "in", "on",
                                                    "with", "his", "her", "their", "while"}


def similar(a: str, b: str, thr: float = 0.5) -> bool:
    ta, tb = _toks(a), _toks(b)
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= thr


def keyword_type(text: str) -> str | None:
    """Classify a VLM phrase into a canonical event type, ignoring back-references to past events."""
    t = text.lower()
    for k, pats in KEYWORDS.items():
        for p in pats:
            m = re.search(p, t)
            if not m:
                continue
            before = t[max(0, m.start() - 30): m.start()]
            if k != "lying" and _BACKREF.search(before):
                continue  # "...walking after a fall" is not a fall
            return k
    return None


def is_noop(text: str) -> bool:
    return text.lower().strip(". ") in _NONE or bool(_NOOP.search(text))


@dataclass
class _Open:
    mem_id: int
    text: str
    t_end: float


class EventBuilder:
    def __init__(self, store: MemoryStore, session_id: str, merge_gap_s: float = 8.0, fuse_window_s: float = 4.0):
        self.store = store
        self.sid = session_id
        self.merge_gap_s = merge_gap_s
        self.fuse_window_s = fuse_window_s
        self.open_actions: dict[str, _Open] = {}  # track/entity -> currently running action event
        self.recent_motion: list[tuple[MotionEvent, int]] = []
        self.last_event_text: str | None = None
        self.last_scene: _Open | None = None

    def _add(self, m: Memory) -> int:
        if self.last_event_text and m.level == "event":
            m.data.setdefault("prev", self.last_event_text)
        mid = self.store.add(m)
        if m.level == "event":
            self.last_event_text = f"{m.text}"
        return mid

    # ------------------------------------------------------------------ motion
    def add_motion(self, ev: MotionEvent, wall: float, thumb: str | None = None) -> Memory:
        m = Memory(self.sid, "event", ev.type, ev.text, ev.t, ev.t, wall, wall, [ev.track], ev.confidence,
                   "motion", thumb, dict(ev.data))
        mid = self._add(m)
        self.recent_motion.append((ev, mid))
        self.recent_motion = [(e, i) for e, i in self.recent_motion if ev.t - e.t < 30]
        if ev.type == "exit":
            self.open_actions.pop(ev.track, None)
        return m

    # ------------------------------------------------------------------ VLM
    def add_description(self, desc: dict, t0: float, t1: float, w0: float, w1: float,
                        thumb: str | None, track_names: list[str], reasons: list[str],
                        postures: dict[str, str] | None = None) -> list[Memory]:
        """``postures`` (track -> upright|lying, from the motion analyser) is the authority for kinematic
        claims: a VLM "lying"/"fell" claim about a track the sensor sees upright is a hallucination
        (typically echoing an earlier fall from the context) and is not logged as an event."""
        out: list[Memory] = []
        postures = postures or {}

        def contradicted(kt: str | None, who: str | None) -> bool:
            if kt not in ("lying", "fall") or not postures:
                return False
            if who is not None and who in postures:
                return postures[who] == "upright"
            return all(p == "upright" for p in postures.values())

        summary = (desc.get("summary") or "").strip()
        looks = [f"{e.get('id', 'someone')}: {e.get('description')}" for e in desc.get("entities", []) or []
                 if isinstance(e, dict) and e.get("description")]
        if summary:
            text = summary + (f" Appearance — {'; '.join(looks)}." if looks else "")
            cap = Memory(self.sid, "caption", "description", text, t0, t1, w0, w1, track_names, 0.8, "vlm", thumb,
                         {"entities": desc.get("entities", []), "reasons": reasons,
                          "interactions": desc.get("interactions", ""), "scene": desc.get("scene", "")})
            self.store.add(cap)
            out.append(cap)

        # scene/setting: a long-lived event that is only re-emitted when the setting changes
        scene = (desc.get("scene") or "").strip()
        if scene and scene.lower() not in _NONE:
            if self.last_scene and similar(self.last_scene.text, scene, 0.35) and t0 - self.last_scene.t_end < 60:
                self.store.extend(self.last_scene.mem_id, t1, w1)
                self.last_scene.t_end = t1
            else:
                m = Memory(self.sid, "event", "scene", f"Scene: {scene}", t0, t1, w0, w1, [], 0.6, "vlm", thumb)
                self.last_scene = _Open(self._add(m), scene, t1)
                out.append(m)

        for ent in desc.get("entities", []) or []:
            if not isinstance(ent, dict):
                continue
            who = str(ent.get("id") or ent.get("track_id") or ent.get("name") or "someone").strip()
            action = str(ent.get("action") or "").strip().rstrip(".")
            if not action or action.lower() in _NONE:
                continue
            action = action[0].lower() + action[1:]
            look = str(ent.get("description") or "").strip()
            text = f"{who} {action}" if not action.lower().startswith(who.lower()) else action
            cur = self.open_actions.get(who)
            if cur and similar(cur.text, action) and t0 - cur.t_end <= self.merge_gap_s:
                self.store.extend(cur.mem_id, t1, w1)
                cur.t_end = t1
                continue
            kt = keyword_type(action)
            fused = self._fuse(kt, who, t0, t1, action)
            if fused or contradicted(kt, who):
                continue
            if kt in ("jump", "fall"):
                kt = "action"  # unconfirmed by the motion sensor: keep the wording, not the key-event type
            m = Memory(self.sid, "event", kt or "action", text, t0, t1, w0, w1, [who], 0.7, "vlm", thumb,
                       {"appearance": look, "location": ent.get("location", "")})
            self.open_actions[who] = _Open(self._add(m), action, t1)
            out.append(m)

        change = str(desc.get("notable_change") or "").strip()
        recorded = [m.text for m in out if m.level == "event"]
        if change and not is_noop(change) and not any(similar(change, r, 0.45) for r in recorded):
            kt = keyword_type(change)
            if not contradicted(kt, None) and not self._fuse(kt, None, t0, t1, change):
                if kt in ("jump", "fall"):
                    kt = "change"  # unconfirmed by the motion sensor
                m = Memory(self.sid, "event", kt or "change", change, t0, t1, w0, w1, track_names, 0.65, "vlm", thumb)
                self._add(m)
                out.append(m)
        return out

    def _fuse(self, kt: str | None, who: str | None, t0: float, t1: float, vlm_text: str) -> bool:
        """If a motion event of the same kind happened just before/within this clip, merge into it."""
        if not kt:
            return False
        for ev, mid in reversed(self.recent_motion):
            if ev.type == kt and (t0 - self.fuse_window_s) <= ev.t <= (t1 + 0.5) and (who is None or who == ev.track
                                                                                      or kt in ("fall", "jump")):
                self.store.fuse(mid, max(ev.t, t1), f"{ev.text} — VLM confirms: {vlm_text}")
                return True
        return False
