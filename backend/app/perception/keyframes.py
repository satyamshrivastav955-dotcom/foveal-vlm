"""Keyframe selection and VLM-trigger gating.

The VLM is the expensive part (~1 s per call on a laptop GPU), so for an infinite stream we must
describe only when something meaningful may have changed:

* a watched object appeared / disappeared (tracker events)
* a motion spike (e.g. sudden vertical velocity -> possible fall/jump)
* a global scene change (downscaled frame difference)
* a heartbeat (so slow continuous activity is still narrated)

Between triggers, frames are sampled into a small ring buffer; when a trigger fires the buffer is
reduced to ``clip_frames`` evenly-spaced keyframes and sent to the VLM as a short video clip.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


def frame_signature(img: np.ndarray) -> np.ndarray:
    small = cv2.resize(img, (32, 18), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def scene_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


@dataclass
class ClipFrame:
    image: np.ndarray  # foveated BGR
    pts_s: float
    wall_clock: float
    crops: list
    tracks: list[dict]


class KeyframeGate:
    def __init__(self, clip_frames: int = 4, heartbeat_s: float = 3.0, idle_heartbeat_s: float = 15.0,
                 scene_thresh: float = 0.12, buffer_s: float = 6.0):
        self.clip_frames = clip_frames
        self.heartbeat_s = heartbeat_s
        self.idle_heartbeat_s = idle_heartbeat_s
        self.scene_thresh = scene_thresh
        self.buffer_s = buffer_s
        self.buf: deque[ClipFrame] = deque()
        self.last_fire_t: float | None = None
        self.last_sig: np.ndarray | None = None
        self.pending_reasons: set[str] = set()
        self.fired = 0
        self.seen = 0

    def push(self, cf: ClipFrame, raw: np.ndarray, reasons: set[str] | None = None) -> None:
        self.seen += 1
        self.buf.append(cf)
        while self.buf and cf.pts_s - self.buf[0].pts_s > self.buffer_s:
            self.buf.popleft()
        sig = frame_signature(raw)
        if self.last_sig is not None and scene_diff(sig, self.last_sig) > self.scene_thresh:
            self.pending_reasons.add("scene_change")
        if self.last_sig is None:
            self.pending_reasons.add("start")
        self.last_sig = sig if self.last_sig is None or "scene_change" in self.pending_reasons else \
            0.9 * self.last_sig + 0.1 * sig
        if reasons:
            self.pending_reasons |= reasons

    def should_fire(self, now_pts: float, watching: bool) -> tuple[bool, set[str]]:
        if not self.buf:
            return False, set()
        since = now_pts - self.last_fire_t if self.last_fire_t is not None else 1e9
        min_gap = 0.8  # never more than ~1 call/0.8 s of stream time
        if self.pending_reasons and since >= min_gap:
            return True, set(self.pending_reasons)
        hb = self.heartbeat_s if watching else self.idle_heartbeat_s
        if since >= hb:
            return True, {"heartbeat"}
        return False, set()

    def take_clip(self, now_pts: float) -> list[ClipFrame]:
        frames = list(self.buf)
        if self.last_fire_t is not None:
            frames = [f for f in frames if f.pts_s > self.last_fire_t] or frames[-1:]
        n = self.clip_frames
        if len(frames) > n:
            idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
            frames = [frames[i] for i in idx]
        self.last_fire_t = now_pts
        self.pending_reasons.clear()
        self.fired += 1
        return frames
