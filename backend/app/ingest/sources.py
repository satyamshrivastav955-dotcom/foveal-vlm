"""Frame sources for unbounded streams.

* ``VideoFileSource`` – analysis mode: every sampled frame is delivered (no drops), timestamps come
  from the media clock (PTS) offset by a wall-clock start time.
* ``WebcamSource``    – live mode: a reader thread keeps only the freshest frames in a bounded
  queue so latency never grows, no matter how long the stream runs.

Both yield :class:`Frame` objects and can be iterated forever (``loop=True`` replays a file, which
is handy for "infinite" demos).
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray  # BGR uint8
    pts_s: float  # seconds since stream start (media clock)
    wall_clock: float  # unix seconds of the observed moment
    index: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def iso(self) -> str:
        return datetime.fromtimestamp(self.wall_clock).isoformat(timespec="seconds")


class FrameSource:
    kind = "base"
    live = False

    def __iter__(self) -> Iterator[Frame]:  # pragma: no cover - interface
        raise NotImplementedError

    def stop(self) -> None:
        pass

    def info(self) -> dict:
        return {"kind": self.kind, "live": self.live}


class VideoFileSource(FrameSource):
    kind = "file"
    live = False

    def __init__(self, path: str, sample_fps: float = 10.0, start_wall_clock: float | None = None,
                 loop: bool = False, max_side: int = 1280):
        self.path = str(path)
        self.sample_fps = sample_fps
        self.start_wall_clock = start_wall_clock if start_wall_clock is not None else time.time()
        self.loop = loop
        self.max_side = max_side
        self._stop = threading.Event()
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        self.native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.native_fps if self.native_fps else 0.0

    def info(self) -> dict:
        return {**super().info(), "path": self.path, "fps": self.native_fps, "duration_s": self.duration_s}

    def __iter__(self) -> Iterator[Frame]:
        step = max(1, round(self.native_fps / self.sample_fps))
        offset = 0.0
        idx = 0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.path)
            n = 0
            last_pts = 0.0
            while not self._stop.is_set():
                ok, img = cap.read()
                if not ok:
                    break
                if n % step == 0:
                    pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    pts = (pts_ms / 1000.0) if pts_ms > 0 else n / self.native_fps
                    last_pts = pts
                    yield Frame(_resize(img, self.max_side), offset + pts, self.start_wall_clock + offset + pts, idx)
                    idx += 1
                n += 1
            cap.release()
            if not self.loop:
                return
            offset += last_pts + 1.0 / self.native_fps

    def stop(self) -> None:
        self._stop.set()


class WebcamSource(FrameSource):
    kind = "webcam"
    live = True

    def __init__(self, index: int = 0, sample_fps: float = 10.0, max_side: int = 1280, queue_size: int = 2):
        self.index = index
        self.sample_fps = sample_fps
        self.max_side = max_side
        self._q: queue.Queue[Frame] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.t0 = time.time()
        self.dropped = 0

    def _open(self) -> cv2.VideoCapture:
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open webcam {self.index}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _reader(self, cap: cv2.VideoCapture) -> None:
        period = 1.0 / self.sample_fps
        idx = 0
        next_t = time.time()
        while not self._stop.is_set():
            ok, img = cap.read()
            now = time.time()
            if not ok:
                time.sleep(0.05)
                continue
            if now < next_t:
                continue
            next_t = now + period
            fr = Frame(_resize(img, self.max_side), now - self.t0, now, idx)
            idx += 1
            # drop-oldest: keep latency bounded forever
            while True:
                try:
                    self._q.put_nowait(fr)
                    break
                except queue.Full:
                    try:
                        self._q.get_nowait()
                        self.dropped += 1
                    except queue.Empty:
                        pass
        cap.release()

    def __iter__(self) -> Iterator[Frame]:
        cap = self._open()
        self.t0 = time.time()
        self._thread = threading.Thread(target=self._reader, args=(cap,), daemon=True)
        self._thread.start()
        while not self._stop.is_set():
            try:
                yield self._q.get(timeout=0.5)
            except queue.Empty:
                continue

    def stop(self) -> None:
        self._stop.set()

    def info(self) -> dict:
        return {**super().info(), "index": self.index, "dropped": self.dropped}


def _resize(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    r = max_side / s
    return cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)
