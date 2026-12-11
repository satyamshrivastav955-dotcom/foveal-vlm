"""Headless CLI: analyse a video (or webcam) end-to-end, then print the timeline / story / answers.

    python scripts/analyze.py data/demo_story.mp4
    python scripts/analyze.py data/demo_story.mp4 --mock -q "what happened after the person fell?"
    python scripts/analyze.py --webcam 0 --seconds 60
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import get_settings  # noqa: E402
from app.ingest.sources import VideoFileSource, WebcamSource  # noqa: E402
from app.memory.store import ChromaIndex, MemoryStore, STEmbedder  # noqa: E402
from app.perception.detector import GroundingDinoDetector  # noqa: E402
from app.perception.foveation import FoveaParams  # noqa: E402
from app.pipeline.orchestrator import SessionManager  # noqa: E402
from app.rag.answer import QAEngine  # noqa: E402
from app.rag.story import StoryTeller  # noqa: E402
from app.vlm.gpu_worker import GPUWorker  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--webcam", type=int)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--mock", action="store_true", help="skip Qwen (pipeline test)")
    ap.add_argument("--watch", nargs="+")
    ap.add_argument("-q", "--question", action="append", default=[])
    ap.add_argument("--metrics-out", help="write pipeline metrics + key events as JSON (for bench/make_report.py)")
    a = ap.parse_args()

    s = get_settings()
    gpu = GPUWorker()
    store = MemoryStore(s.db_path, STEmbedder(s.resolve(s.embed_model_id)), ChromaIndex(s.chroma_dir))
    det = GroundingDinoDetector(s.resolve(s.detector_model_id), s.device, s.box_threshold, s.text_threshold,
                               short_edge=s.detector_short_edge)
    if a.mock:
        from app.vlm.engine import MockVLM

        vlm = MockVLM(gpu)
    else:
        from app.vlm.engine import QwenVLM

        vlm = QwenVLM(s, gpu)
    mgr = SessionManager(s, store, vlm, det, gpu)
    src = WebcamSource(a.webcam, s.process_fps) if a.webcam is not None else VideoFileSource(a.video, s.process_fps)
    t0 = time.time()
    sess = mgr.create(src, a.watch or s.watch_list, FoveaParams(), a.video or f"webcam {a.webcam}")
    q = sess.subscribe()
    while sess.status in ("starting", "running"):
        time.sleep(0.5)
        while not q.empty():
            msg = q.get()
            if msg["type"] in ("event", "caption", "segment"):
                m = msg["memory"]
                print(f"  [{m['ts']}] {m['level']:<7} {m['type']:<12} {m['text'][:110]}")
        if a.webcam is not None and time.time() - t0 > a.seconds:
            sess.stop()
    print(f"\nsession {sess.id} {sess.status} in {time.time() - t0:.1f}s ({sess.metrics.frames} frames, "
          f"{sess.metrics.vlm_calls} VLM calls, avg VLM {sess.metrics.vlm_ms:.0f} ms)")
    if sess.error:
        print("ERROR:", sess.error)
    wall_s = time.time() - t0
    if a.metrics_out:
        import json

        md = {k: v for k, v in sess.metrics_dict().items() if k != "history"}
        md.update({"wall_s": round(wall_s, 1), "stream_s": round(sess.metrics.stream_t, 1), "source": a.video,
                   "key_events": [{"ts": e["ts"], "type": e["type"], "text": e["text"], "source": e["source"]}
                                  for e in StoryTeller(store, None).tell(sess.id).timeline if e["key"]
                                  and e["type"] != "scene"]})
        Path(a.metrics_out).write_text(json.dumps(md, indent=2), encoding="utf-8")
    story = StoryTeller(store, vlm).tell(sess.id)
    print("\n=== STORY ===\n" + story.narrative)
    qa = QAEngine(store, vlm)
    for question in a.question:
        ans = qa.ask(question, sess.id, sess.start_wall)
        print(f"\nQ: {question}\nA: {ans.answer}")
    gpu.stop()
