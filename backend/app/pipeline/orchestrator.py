"""Session pipeline: capture -> detect/track -> foveate -> gate -> VLM -> memory.

One ``Session`` per stream. The perception loop runs on its own thread (Grounding DINO + tracker
+ foveation are cheap); VLM calls are serialised through the shared ``GPUWorker``.

* live sources (webcam): at most one description in flight; frames keep flowing, the keyframe
  buffer simply accumulates until the VLM is free -> latency stays bounded forever.
* file sources (analysis mode): no frame is skipped. Perception of the next clip overlaps the
  in-flight VLM call; before firing the next clip the loop waits for the previous one
  (back-pressure), so every part of the video is described as fast as the GPU allows.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..config import Settings
from ..ingest.sources import FrameSource
from ..memory.event_builder import EventBuilder
from ..memory.hierarchy import HierarchicalMemory
from ..memory.motion import MotionAnalyzer, MotionEvent
from ..memory.store import Memory, MemoryStore, fmt_ts, fmt_wall
from ..perception.foveation import FoveaParams, acuity_overlay, draw_tracks, foveate, visual_tokens
from ..perception.keyframes import ClipFrame, KeyframeGate
from ..perception.tracker import IoUTracker
from ..vlm.gpu_worker import GPUWorker

log = logging.getLogger(__name__)


@dataclass
class SessionMetrics:
    frames: int = 0
    fps: float = 0.0
    det_ms: float = 0.0
    fov_ms: float = 0.0
    vlm_calls: int = 0
    vlm_ms: float = 0.0
    vlm_tok_s: float = 0.0
    prompt_tokens: int = 0
    gen_tokens: int = 0
    visual_tokens_foveated: int = 0
    visual_tokens_full: int = 0  # what an un-foveated, full-res clip would have cost
    kv_bytes: int = 0
    kv_bytes_fp16: int = 0
    fovea_fraction: float = 0.0
    stream_t: float = 0.0
    lag_s: float = 0.0
    history: list = field(default_factory=list)  # rolling chart points

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "history"}
        d["history"] = self.history[-120:]
        return d


class Session:
    def __init__(self, sid: str, source: FrameSource, settings: Settings, store: MemoryStore, vlm, detector,
                 gpu: GPUWorker, watch_list: list[str], fovea: FoveaParams):
        self.id = sid
        self.source = source
        self.s = settings
        self.store = store
        self.vlm = vlm
        self.detector = detector
        self.gpu = gpu
        self.watch_list = list(watch_list)
        self.fovea = fovea
        self.tracker = IoUTracker()
        self.motion = MotionAnalyzer()
        self.gate = KeyframeGate(settings.clip_frames, settings.heartbeat_s, settings.idle_heartbeat_s,
                                 settings.scene_diff_thresh)
        self.events = EventBuilder(store, sid)
        self._ev_lock = threading.Lock()  # EventBuilder is shared by perception + VLM threads
        self.hier = HierarchicalMemory(store, sid, vlm if vlm is not None and hasattr(vlm, "chat") else None,
                                       settings.segment_seconds, settings.segments_per_rollup)
        self.metrics = SessionMetrics()
        self.status = "starting"
        self.error: str | None = None
        self.latest: dict[str, bytes] = {}
        self.latest_seq = 0
        self.latest_tracks: list[dict] = []
        self.subscribers: set[queue.Queue] = set()
        self._sub_lock = threading.Lock()
        self._inflight: Future | None = None
        self._seg_job: Future | None = None
        self._stop = threading.Event()
        self.thumb_dir = settings.thumbs_dir / sid
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        self.start_wall = getattr(source, "start_wall_clock", None) or time.time()
        self._thread = threading.Thread(target=self._run, name=f"session-{sid}", daemon=True)
        self._last_pub = 0.0
        self._last_frame_size = (0, 0)

    # ------------------------------------------------------------------ pub/sub
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=200)
        with self._sub_lock:
            self.subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._sub_lock:
            self.subscribers.discard(q)

    def publish(self, msg: dict) -> None:
        with self._sub_lock:
            subs = list(self.subscribers)
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.source.stop()

    def info(self) -> dict:
        return {"id": self.id, "status": self.status, "error": self.error, "watch_list": self.watch_list,
                "source": self.source.info(), "start_wall": self.start_wall, "fovea": self.fovea.__dict__,
                "stream_t": self.metrics.stream_t}

    # ------------------------------------------------------------------ main loop
    def _run(self) -> None:
        self.status = "running"
        self.publish({"type": "status", "status": "running"})
        fps_t0, fps_n = time.perf_counter(), 0
        last_frame = None
        try:
            for frame in self.source:
                if self._stop.is_set():
                    break
                last_frame = frame
                self._process(frame)
                fps_n += 1
                now = time.perf_counter()
                if now - fps_t0 >= 1.0:
                    self.metrics.fps = fps_n / (now - fps_t0)
                    fps_t0, fps_n = now, 0
            # end of file: flush the last clip, close segment
            if last_frame is not None and not self._stop.is_set():
                self._wait_inflight()
                if self.gate.buf:
                    self._fire(last_frame.pts_s, {"end"}, block=True)
                for tr in self.tracker.active():
                    self._on_motion(self.motion.on_exit(tr, self._last_frame_size[1]), last_frame.wall_clock)
                self.hier.maybe_close_segment(last_frame.pts_s, last_frame.wall_clock, force=True)
            self.status = "finished" if not self._stop.is_set() else "stopped"
        except Exception as e:  # noqa: BLE001
            log.exception("session %s crashed", self.id)
            self.status, self.error = "error", str(e)
        self.store.set_session_status(self.id, self.status)
        self.publish({"type": "status", "status": self.status, "error": self.error})

    def _process(self, frame) -> None:
        m = self.metrics
        img = frame.image
        h, w = img.shape[:2]
        self._last_frame_size = (h, w)
        m.frames += 1
        m.stream_t = frame.pts_s
        m.lag_s = (time.time() - frame.wall_clock) if self.source.live else 0.0

        # 1. detection (every N frames) + tracking
        reasons: set[str] = set()
        if self.detector is not None and self.watch_list and frame.index % self.s.detect_every_n == 0:
            t0 = time.perf_counter()
            dets = self.detector.detect(img, self.watch_list)
            m.det_ms = 0.8 * m.det_ms + 0.2 * (time.perf_counter() - t0) * 1000 if m.det_ms else \
                (time.perf_counter() - t0) * 1000
            tracks, new, lost = self.tracker.update(dets, frame.pts_s)
            for tr in new:
                reasons.add("enter")
                self._on_motion(self.motion.on_enter(tr, w), frame.wall_clock, img)
            for tr in lost:
                reasons.add("exit")
                self._on_motion(self.motion.on_exit(tr, w), frame.wall_clock, img)
        else:
            tracks = self.tracker.predict(frame.pts_s)
        for ev in self.motion.update(tracks, frame.pts_s):
            reasons.add(ev.type)
            self._on_motion(ev, frame.wall_clock, img)

        # 2. foveation
        t0 = time.perf_counter()
        tdicts = [t.as_dict() for t in tracks]
        fov = foveate(img, [t["box"] for t in tdicts], self.fovea)
        m.fov_ms = (time.perf_counter() - t0) * 1000
        m.fovea_fraction = fov.fovea_fraction
        self.latest_tracks = tdicts

        # 3. live preview
        self._publish_frame(img, fov, tdicts, frame)

        # 4. keyframe gating -> VLM
        self.gate.push(ClipFrame(fov.frame, frame.pts_s, frame.wall_clock, fov.crops, tdicts), img, reasons)
        fire, why = self.gate.should_fire(frame.pts_s, watching=bool(tracks))
        if fire:
            if self._inflight is not None and not self._inflight.done():
                if not self.source.live:
                    self._wait_inflight()
                else:
                    return  # live: keep buffering; fire when the VLM is free
            # file mode: never block here -> perception of the next clip overlaps the VLM call;
            # back-pressure is applied above (wait before the *next* fire)
            self._fire(frame.pts_s, why, block=False)
        self.hier_tick(frame)

    def hier_tick(self, frame) -> None:
        if self._seg_job is not None and not self._seg_job.done():
            return
        if frame.pts_s - self.hier.seg_start >= self.s.segment_seconds:
            if self.hier.seg_wall == 0:
                self.hier.seg_wall = self.start_wall
            self._seg_job = self.gpu.submit(self._segment_job, frame.pts_s, frame.wall_clock, priority=2,
                                            label="segment")

    def _segment_job(self, t: float, wall: float) -> None:
        seg = self.hier.maybe_close_segment(t, wall)
        if seg is not None:
            self.publish({"type": "segment", "memory": _mem_json(seg)})

    def _wait_inflight(self) -> None:
        if self._inflight is not None:
            try:
                self._inflight.result(timeout=300)
            except Exception:  # noqa: BLE001
                pass

    def _fire(self, now_pts: float, why: set[str], block: bool) -> None:
        clip = self.gate.take_clip(now_pts)
        if not clip or self.vlm is None:
            return
        motion = self.motion.snapshot(self.tracker.active())
        self._inflight = self.gpu.submit(self._describe_job, clip, sorted(why), motion, priority=3, label="describe")
        if block:
            self._wait_inflight()

    def _describe_job(self, clip: list[ClipFrame], why: list[str], motion: list[dict]) -> None:
        m = self.metrics
        t_a, t_b = clip[0].pts_s - 1.0, clip[-1].pts_s + 0.5
        with self._ev_lock:
            events = [f"[{fmt_ts(e.t)}] {e.text}" for e, _ in self.events.recent_motion if t_a <= e.t <= t_b]
        desc = self.vlm.describe(clip, self.watch_list, self.hier.rolling_summary or self._recent_context(), motion,
                                 events)
        st = desc.stats
        m.vlm_calls += 1
        m.vlm_ms = st.get("latency_ms", 0.0)
        m.vlm_tok_s = st.get("tok_s", 0.0)
        m.prompt_tokens = st.get("prompt_tokens", 0)
        m.gen_tokens = st.get("gen_tokens", 0)
        m.kv_bytes = st.get("kv_bytes", 0)
        m.kv_bytes_fp16 = st.get("kv_bytes_fp16", 0)
        h, w = clip[0].image.shape[:2]
        m.visual_tokens_foveated = st.get("visual_tokens", 0) or (
            len(clip) * visual_tokens(h, w, self.s.frame_max_pixels) +
            sum(visual_tokens(*c.shape[:2], self.s.crop_max_pixels) for c in clip[-1].crops[: self.s.max_crops]))
        m.visual_tokens_full = len(clip) * visual_tokens(h, w, 16384 * 32 * 32)
        m.history.append({"t": round(clip[-1].pts_s, 1), "vlm_ms": round(m.vlm_ms), "fps": round(m.fps, 1),
                          "tok_fov": m.visual_tokens_foveated, "tok_full": m.visual_tokens_full,
                          "kv": m.kv_bytes, "kv16": m.kv_bytes_fp16, "vram": _vram_mb()})
        m.history = m.history[-300:]

        thumb = self._save_thumb(clip[-1].image, clip[-1].pts_s)
        t0, t1 = clip[0].pts_s, clip[-1].pts_s
        names = sorted({t["name"] for f in clip for t in f.tracks})
        with self._ev_lock:
            mems = self.events.add_description(desc.data, t0, t1, clip[0].wall_clock, clip[-1].wall_clock, thumb,
                                               names, why, {d["track"]: d["posture"] for d in motion})
        for mem in mems:
            self.publish({"type": "caption" if mem.level == "caption" else "event", "memory": _mem_json(mem)})
        self.publish({"type": "metrics", "metrics": self.metrics_dict()})

    def _recent_context(self) -> str:
        recent = self.store.list(self.id, ["caption"], limit=2, desc=True)[::-1]
        return " ".join(f"[{fmt_ts(c.t_start)}] {c.text}" for c in recent)[-600:]

    def _on_motion(self, ev: MotionEvent, wall: float, img: np.ndarray | None = None) -> None:
        thumb = self._save_thumb(img, ev.t) if img is not None else None
        with self._ev_lock:
            mem = self.events.add_motion(ev, wall, thumb)
        self.publish({"type": "event", "memory": _mem_json(mem)})

    def _save_thumb(self, img: np.ndarray, t: float) -> str:
        name = f"{int(t * 1000):010d}.jpg"
        path = self.thumb_dir / name
        if not path.exists():
            h, w = img.shape[:2]
            r = 360 / max(h, w)
            small = cv2.resize(img, (int(w * r), int(h * r))) if r < 1 else img
            cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return f"/thumbs/{self.id}/{name}"

    def _publish_frame(self, raw: np.ndarray, fov, tracks: list[dict], frame) -> None:
        now = time.time()
        if now - self._last_pub < 1.0 / self.s.ws_fps:
            return
        self._last_pub = now
        q = [cv2.IMWRITE_JPEG_QUALITY, self.s.ws_jpeg_q]
        views = {"foveated": draw_tracks(fov.frame, tracks), "raw": draw_tracks(raw, tracks),
                 "acuity": acuity_overlay(raw, fov.acuity)}
        out = {}
        for k, v in views.items():
            ok, enc = cv2.imencode(".jpg", v, q)
            if ok:
                out[k] = enc.tobytes()
        self.latest = out
        self.latest_seq += 1
        self.publish({"type": "tick", "seq": self.latest_seq, "t": frame.pts_s, "ts": fmt_ts(frame.pts_s),
                      "wall": fmt_wall(frame.wall_clock), "tracks": tracks,
                      "motion": self.motion.snapshot(self.tracker.active())})

    def metrics_dict(self) -> dict:
        d = self.metrics.to_dict()
        d.update({"vram_mb": _vram_mb(), "vram_peak_mb": _vram_mb(peak=True), "gpu_queue": self.gpu.pending(),
                  "gpu_busy_s": round(self.gpu.busy_s, 1), "memories": self.store.count(self.id),
                  "events": self.store.count(self.id, "event"), "captions": self.store.count(self.id, "caption"),
                  "segments": self.store.count(self.id, "segment"), "keyframes_seen": self.gate.seen,
                  "clips_fired": self.gate.fired, "dropped": getattr(self.source, "dropped", 0)})
        return d


def _mem_json(m: Memory) -> dict:
    d = m.to_dict()
    d["ts"] = fmt_ts(m.t_start)
    d["ts_end"] = fmt_ts(m.t_end)
    d["wall"] = fmt_wall(m.wall_start) if m.wall_start else None
    return d


def _vram_mb(peak: bool = False) -> float:
    try:
        import torch

        if torch.cuda.is_available():
            v = torch.cuda.max_memory_allocated() if peak else torch.cuda.memory_allocated()
            return round(v / 2**20, 1)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


class SessionManager:
    def __init__(self, settings: Settings, store: MemoryStore, vlm, detector, gpu: GPUWorker):
        self.s = settings
        self.store = store
        self.vlm = vlm
        self.detector = detector
        self.gpu = gpu
        self.sessions: dict[str, Session] = {}

    def create(self, source: FrameSource, watch_list: list[str], fovea: FoveaParams, label: str) -> Session:
        sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        sess = Session(sid, source, self.s, self.store, self.vlm, self.detector, self.gpu, watch_list, fovea)
        self.store.create_session(sid, source.kind, label, sess.start_wall, watch_list, source.info())
        self.sessions[sid] = sess
        sess.start()
        return sess

    def get(self, sid: str) -> Session | None:
        return self.sessions.get(sid)

    def stop_all(self) -> None:
        for s in self.sessions.values():
            s.stop()


def thumbs_root(settings: Settings) -> Path:
    return settings.thumbs_dir
