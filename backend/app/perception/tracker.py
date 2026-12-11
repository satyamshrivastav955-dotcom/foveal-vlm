"""Lightweight multi-object tracker (IoU association + constant-velocity prediction).

DINO runs only every N frames; between detections the tracker coasts boxes forward with their
velocity so the fovea follows moving people smoothly. Each track keeps a bounded trajectory that
the motion analyser uses to recognise entering, leaving, jumping, falling, etc.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .detector import Detection


@dataclass
class TrackPoint:
    t: float
    cx: float
    cy: float
    w: float
    h: float


@dataclass
class Track:
    id: int
    label: str
    box: np.ndarray  # x1 y1 x2 y2
    score: float
    first_seen: float
    last_seen: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    hits: int = 1
    score_sum: float = 0.0
    misses: int = 0
    confirmed: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=300))

    @property
    def name(self) -> str:
        return f"{self.label}_{self.id}"

    def as_dict(self) -> dict:
        x1, y1, x2, y2 = (float(v) for v in self.box)
        return {"id": self.id, "name": self.name, "label": self.label, "box": [x1, y1, x2, y2],
                "score": round(self.score, 3), "first_seen": self.first_seen, "last_seen": self.last_seen}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def center_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Centroid distance normalised by the larger box diagonal (shape-change tolerant: a person
    falling turns a tall box into a wide one, which has ~0 IoU but a nearby centroid)."""
    ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2])
    cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    diag = max(np.hypot(a[2] - a[0], a[3] - a[1]), np.hypot(b[2] - b[0], b[3] - b[1]), 1.0)
    return float(np.linalg.norm(ca - cb) / diag)


class IoUTracker:
    def __init__(self, iou_thresh: float = 0.25, max_misses: int = 6, min_hits: int = 2, smooth: float = 0.6,
                 confirm_score: float = 0.5, dist_thresh: float = 0.8, revive_s: float = 3.0):
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses  # in *detection* rounds
        self.min_hits = min_hits
        self.smooth = smooth
        self.confirm_score = confirm_score  # mean detection score needed to confirm a new track
        self.dist_thresh = dist_thresh
        self.revive_s = revive_s  # re-identify a just-lost track instead of minting a new ID
        self.tracks: list[Track] = []
        self.graveyard: list[Track] = []
        self._next_id = 1
        self._last_t: float | None = None

    def predict(self, t: float) -> list[Track]:
        """Coast tracks to time t (called on frames without detections)."""
        if self._last_t is not None:
            dt = t - self._last_t
            for tr in self.tracks:
                tr.box = tr.box + tr.velocity * dt
        self._last_t = t
        return self.active()

    def update(self, dets: list[Detection], t: float) -> tuple[list[Track], list[Track], list[Track]]:
        """Associate detections. Returns (active, newly_confirmed, lost)."""
        dt = (t - self._last_t) if self._last_t is not None else 0.0
        for tr in self.tracks:
            tr.box = tr.box + tr.velocity * dt
        self._last_t = t

        unmatched = list(range(len(dets)))
        pairs = sorted(((iou(tr.box, np.array(d.box)), ti, di)
                        for ti, tr in enumerate(self.tracks) for di, d in enumerate(dets)
                        if tr.label == d.label), reverse=True)
        matches: list[tuple[int, int]] = []
        used_t, used_d = set(), set()
        for score, ti, di in pairs:
            if score < self.iou_thresh or ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((ti, di))
        # second pass: centroid distance for fast motion / posture changes
        dpairs = sorted((center_dist(tr.box, np.array(d.box)), ti, di)
                        for ti, tr in enumerate(self.tracks) for di, d in enumerate(dets)
                        if tr.label == d.label and ti not in used_t and di not in used_d)
        for dist, ti, di in dpairs:
            if dist > self.dist_thresh or ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((ti, di))
        for ti, di in matches:
            tr, d = self.tracks[ti], dets[di]
            new_box = np.array(d.box, dtype=float)
            prev_obs = tr.history[-1] if tr.history else None
            if prev_obs is not None and t > prev_obs.t:
                old = np.array([prev_obs.cx - prev_obs.w / 2, prev_obs.cy - prev_obs.h / 2,
                                prev_obs.cx + prev_obs.w / 2, prev_obs.cy + prev_obs.h / 2])
                v = (new_box - old) / (t - prev_obs.t)
                tr.velocity = self.smooth * v + (1 - self.smooth) * tr.velocity
            tr.box = new_box
            tr.score = d.score
            tr.score_sum += d.score
            tr.hits += 1
            tr.misses = 0
            tr.last_seen = t
            self._record(tr, t)
        unmatched = [i for i in unmatched if i not in used_d]

        newly_confirmed: list[Track] = []
        for tr in self.tracks:
            if not tr.confirmed and tr.hits >= self.min_hits and tr.score_sum / tr.hits >= self.confirm_score:
                tr.confirmed = True
                newly_confirmed.append(tr)

        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.misses += 1
                tr.velocity *= 0.5

        self.graveyard = [g for g in self.graveyard if t - g.last_seen <= self.revive_s]
        for di in unmatched:
            d = dets[di]
            box = np.array(d.box, dtype=float)
            ghost = min((g for g in self.graveyard if g.label == d.label and center_dist(g.box, box) < 1.5),
                        key=lambda g: center_dist(g.box, box), default=None)
            if ghost is not None:  # same person re-detected after a short gap -> keep the identity
                self.graveyard.remove(ghost)
                ghost.box, ghost.score, ghost.misses, ghost.last_seen = box, d.score, 0, t
                ghost.hits += 1
                ghost.score_sum += d.score
                self._record(ghost, t)
                self.tracks.append(ghost)
                continue
            tr = Track(self._next_id, d.label, box, d.score, t, t, score_sum=d.score)
            self._next_id += 1
            self._record(tr, t)
            if self.min_hits <= 1 and d.score >= self.confirm_score:
                tr.confirmed = True
                newly_confirmed.append(tr)
            self.tracks.append(tr)

        dead = [tr for tr in self.tracks if tr.misses > self.max_misses]
        lost = [tr for tr in dead if tr.confirmed]
        self.graveyard += lost
        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_misses]
        return self.active(), newly_confirmed, lost

    def active(self) -> list[Track]:
        return [tr for tr in self.tracks if tr.confirmed]

    @staticmethod
    def _record(tr: Track, t: float) -> None:
        x1, y1, x2, y2 = tr.box
        tr.history.append(TrackPoint(t, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))

    def reset(self) -> None:
        self.tracks.clear()
        self._last_t = None
