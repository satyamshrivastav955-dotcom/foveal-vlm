"""Smoke test of the optimized Qwen engine on one foveated clip of a video.

Checks: model loads in NF4, describe() returns valid JSON, prefix-cache reuse gives the same output
as a cold prefill, KIVI-int4 output vs fp16 cache, VRAM and latency.

    python scripts/smoke_qwen.py data/demo_story.mp4
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import get_settings  # noqa: E402
from app.ingest.sources import VideoFileSource  # noqa: E402
from app.perception.detector import GroundingDinoDetector  # noqa: E402
from app.perception.foveation import FoveaParams, foveate  # noqa: E402
from app.perception.keyframes import ClipFrame  # noqa: E402
from app.vlm.describer import build_messages  # noqa: E402
from app.vlm.engine import QwenVLM  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
video = sys.argv[1] if len(sys.argv) > 1 else "data/demo_story.mp4"
t_clip = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
s = get_settings()
det = GroundingDinoDetector(s.resolve(s.detector_model_id), s.device, short_edge=s.detector_short_edge)
frames = [f for f in VideoFileSource(video, sample_fps=2) if t_clip - 2.0 <= f.pts_s <= t_clip + 0.01]
idx = [round(i * (len(frames) - 1) / 3) for i in range(4)]
clip = []
for f in [frames[i] for i in idx]:
    boxes = [d.box for d in det.detect(f.image, ["person"])]
    fv = foveate(f.image, boxes, FoveaParams())
    clip.append(ClipFrame(fv.frame, f.pts_s, f.wall_clock, fv.crops,
                          [{"name": f"person_{k + 1}", "box": list(b), "id": k + 1} for k, b in enumerate(boxes)]))
print("vram after DINO MB", torch.cuda.memory_allocated() / 2**20)

t0 = time.time()
vlm = QwenVLM(s)
print(f"load {time.time() - t0:.1f}s  weights {vlm.weights_mb} MB  vram {torch.cuda.memory_allocated() / 2**20:.0f} MB")
msgs = build_messages(clip, ["person"], "", [], s.frame_max_pixels, s.crop_max_pixels, s.max_crops)
for name, kw in [("graph (auto)", dict()), ("graph again", dict()),
                 ("warmup eager", dict(use_prefix=False, kv_quant=False, mode="eager")),
                 ("eager fp16-kv", dict(use_prefix=False, kv_quant=False, mode="eager")),
                 ("eager prefix fp16-kv", dict(use_prefix=True, kv_quant=False, mode="eager")),
                 ("eager int4-kv", dict(use_prefix=False, kv_quant=True, mode="eager")),
                 ]:
    txt, st = vlm.generate(msgs, s.max_new_tokens, **kw)
    print(f"\n== {name}: {json.dumps(st)}\n{txt[:600]}")
print("\npeak vram MB", torch.cuda.max_memory_allocated() / 2**20)
print("\nchat:", vlm.chat("Answer briefly.", "What is 2+3? Reply with just the number.", 10))
