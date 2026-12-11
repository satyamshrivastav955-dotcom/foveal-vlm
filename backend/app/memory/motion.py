"""Trajectory-based motion understanding.

The VLM sees only a few keyframes per call, so fast actions (a jump, a fall) can slip between
calls. The tracker, however, sees every processed frame, so we derive kinematic events from
track trajectories and fuse them with VLM descriptions. All quantities are normalised by the
person's own box height, making the heuristics resolution- and distance-independent.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..perception.tracker import Track, TrackPoint


@dataclass
class MotionEvent:
    t: float
    type: str  # enter | exit | start_moving | stop | jump | fall | lying | get_up
    track: str
    text: str
    confidence: float = 0.7
    data: dict = field(default_factory=dict)


@dataclass
class TrackMotionState:
    moving: bool = False
    posture: str = "upright"  # upright | lying
    lying_since: float = -1e9
    fell: bool = False
    last_event_t: dict = field(default_factory=dict)
    speed: float = 0.0
    direction: str = "still"


def _window(hist: list[TrackPoint], t_now: float, span: float) -> list[TrackPoint]:
    return [p for p in hist if t_now - p.t <= span]


def kinematics(points: list[TrackPoint]) -> dict:
    """Speed in box-heights/s, dominant direction, aspect ratio and box-height change."""
    if len(points) < 2:
        return {"speed": 0.0, "direction": "still", "aspect": points[-1].h / max(points[-1].w, 1) if points else 1.0}
    a, b = points[0], points[-1]
    dt = max(b.t - a.t, 1e-3)
    ref_h = max(np.median([p.h for p in points]), 1.0)
    dx, dy = (b.cx - a.cx) / ref_h, (b.cy - a.cy) / ref_h
    dh = (b.h - a.h) / ref_h
    speed = float(np.hypot(dx, dy) / dt)
    if speed < 0.15 and abs(dh) / dt < 0.15:
        direction = "still"
    elif abs(dh) / dt > max(abs(dx), abs(dy)) / dt:
        direction = "towards camera" if dh > 0 else "away from camera"
    elif abs(dx) >= abs(dy):
        direction = "right" if dx > 0 else "left"
    else:
        direction = "down" if dy > 0 else "up"
    return {"speed": speed, "direction": direction, "aspect": b.h / max(b.w, 1)}


def detect_jump(points: list[TrackPoint]) -> bool:
    """Up-and-back-down of the centroid by >=12% of body height within ~1.5 s, posture stays upright."""
    if len(points) < 4:
        return False
    hs = np.array([p.h for p in points])
    if hs.max() / max(hs.min(), 1) > 1.6:  # big box-height change = posture change, not a jump
        return False
    cys = np.array([p.cy for p in points])
    ref_h = float(np.median(hs))
    i_min = int(np.argmin(cys))  # apex (image y grows downwards)
    if i_min == 0 or i_min == len(cys) - 1:
        return False
    rise = cys[:i_min].max() - cys[i_min]  # went up from a lower point...
    back = cys[i_min + 1:].max() - cys[i_min]  # ...and came back down
    upright = all(p.h / max(p.w, 1) > 1.1 for p in points)
    return bool(upright and rise > 0.12 * ref_h and back > 0.6 * rise)


def detect_fall(points: list[TrackPoint]) -> bool:
    """Aspect ratio flips from upright (>1.2) to lying (<0.9) within the window and the centroid drops."""
    if len(points) < 3:
        return False
    first = points[: max(1, len(points) // 3)]
    last = points[-max(1, len(points) // 3):]
    a0 = np.median([p.h / max(p.w, 1) for p in first])
    a1 = np.median([p.h / max(p.w, 1) for p in last])
    h0 = np.median([p.h for p in first])
    drop = (np.median([p.cy + p.h / 2 for p in last]) - np.median([p.cy + p.h / 2 for p in first]))
    cy_drop = np.median([p.cy for p in last]) - np.median([p.cy for p in first])
    return bool(a0 > 1.2 and a1 < 0.9 and cy_drop > 0.15 * h0 and drop > -0.25 * h0)


class MotionAnalyzer:
    def __init__(self, cooldown_s: float = 2.0):
        self.state: dict[int, TrackMotionState] = {}
        self.cooldown_s = cooldown_s

    def _emit(self, st: TrackMotionState, ev: MotionEvent, out: list[MotionEvent]) -> None:
        last = st.last_event_t.get(ev.type, -1e9)
        if ev.t - last >= self.cooldown_s:
            st.last_event_t[ev.type] = ev.t
            out.append(ev)

    def on_enter(self, tr: Track, frame_w: int) -> MotionEvent:
        self.state.setdefault(tr.id, TrackMotionState())
        x = (tr.box[0] + tr.box[2]) / 2 / max(frame_w, 1)
        side = "left" if x < 0.33 else "right" if x > 0.66 else "centre"
        return MotionEvent(tr.first_seen, "enter", tr.name, f"{tr.name} appeared ({side} of frame)", 0.9,
                           {"side": side})

    def on_exit(self, tr: Track, frame_w: int) -> MotionEvent:
        self.state.pop(tr.id, None)
        x = (tr.box[0] + tr.box[2]) / 2 / max(frame_w, 1)
        side = "left" if x < 0.33 else "right" if x > 0.66 else "centre"
        dur = tr.last_seen - tr.first_seen
        return MotionEvent(tr.last_seen, "exit", tr.name,
                           f"{tr.name} left the view ({side} side) after {dur:.0f}s", 0.85, {"side": side})

    def update(self, tracks: list[Track], t: float) -> list[MotionEvent]:
        out: list[MotionEvent] = []
        for tr in tracks:
            st = self.state.setdefault(tr.id, TrackMotionState())
            hist = list(tr.history)
            w1 = _window(hist, t, 1.0)
            w2 = _window(hist, t, 2.0)
            k = kinematics(w1)
            st.speed, st.direction = k["speed"], k["direction"]
            jumping = st.posture == "upright" and detect_jump(_window(hist, t, 2.5))
            if jumping:
                self._emit(st, MotionEvent(t, "jump", tr.name, f"{tr.name} jumped", 0.7), out)
            # vertical-only displacement of an upright person is jumping/bobbing, not walking
            moving = k["speed"] > 0.35 and k["direction"] not in ("up", "down")
            aspects = [p.h / max(p.w, 1) for p in w1]
            # box reshaping (falling / getting up) shifts the centroid -> not locomotion
            reshaping = bool(aspects) and max(aspects) / max(min(aspects), 1e-3) > 1.5
            if reshaping:
                pass
            elif moving and not st.moving:
                pace = "running" if k["speed"] > 1.5 else "walking"
                self._emit(st, MotionEvent(t, "start_moving", tr.name, f"{tr.name} started {pace} {k['direction']}",
                                           0.6, {"speed": round(k["speed"], 2)}), out)
            elif not moving and st.moving and k["speed"] < 0.15:
                self._emit(st, MotionEvent(t, "stop", tr.name, f"{tr.name} stopped moving", 0.6), out)
            if moving or k["speed"] < 0.15:
                st.moving = moving
            # a fall may be recognised slightly after the posture already flipped to "lying"
            recent_lying = st.posture == "lying" and t - st.lying_since < 2.0 and not st.fell
            if (st.posture == "upright" or recent_lying) and detect_fall(w2):
                self._emit(st, MotionEvent(t, "fall", tr.name, f"{tr.name} appears to have fallen down", 0.75), out)
                if st.posture != "lying":
                    st.lying_since = t
                st.posture, st.fell = "lying", True
            if st.posture == "lying" and k["aspect"] > 1.3 and len(w1) >= 2:
                st.posture, st.fell = "upright", False
                self._emit(st, MotionEvent(t, "get_up", tr.name, f"{tr.name} got back up", 0.6), out)
            elif st.posture == "upright" and len(w1) >= 3 and all(p.h / max(p.w, 1) < 0.75 for p in w1):
                st.posture, st.lying_since, st.fell = "lying", t, False
                self._emit(st, MotionEvent(t, "lying", tr.name, f"{tr.name} is lying down / on the ground", 0.55), out)
        return out

    def snapshot(self, tracks: list[Track]) -> list[dict]:
        res = []
        for tr in tracks:
            st = self.state.get(tr.id)
            if st:
                res.append({"track": tr.name, "speed": round(st.speed, 2), "direction": st.direction,
                            "posture": st.posture, "moving": st.moving})
        return res
