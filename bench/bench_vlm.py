"""VLM clip benchmark: weight quantization x foveation x prefix cache.

Runs the real describe() path on clips cut from a video (or synthetic frames) and records latency,
prompt/visual tokens, VRAM and the generated description for qualitative comparison.

Configurations:
  A  fp16 weights, full-res frames,       no prefix cache   (naive baseline)
  B  NF4 weights,  full-res frames,       no prefix cache
  C  NF4 weights,  foveated + pixel cap,  no prefix cache
  D  NF4 weights,  foveated + pixel cap,  prefix cache + KIVI int4   (long-context regime)
  E  NF4 weights,  foveated + pixel cap,  CUDA-graph decode            (= FovealVLM streaming default)

    python bench/bench_vlm.py --video data/uploads/clip.mp4 [--skip-fp16]
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import get_settings  # noqa: E402
from app.ingest.sources import VideoFileSource  # noqa: E402
from app.perception.detector import GroundingDinoDetector  # noqa: E402
from app.perception.foveation import FoveaParams, foveate  # noqa: E402
from app.perception.keyframes import ClipFrame  # noqa: E402
from app.vlm.describer import build_messages, parse_json  # noqa: E402
from app.vlm.engine import QwenVLM, load_qwen  # noqa: E402

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def clips_from_video(path: str, det, n_clips: int, frames_per_clip: int = 4):
    src = VideoFileSource(path, sample_fps=2.0)
    frames = list(src)
    step = max(1, len(frames) // (n_clips * frames_per_clip))
    frames = frames[::step][: n_clips * frames_per_clip]
    raw, fov = [], []
    params = FoveaParams()
    for i in range(0, len(frames) - frames_per_clip + 1, frames_per_clip):
        r, f = [], []
        for fr in frames[i:i + frames_per_clip]:
            dets = det.detect(fr.image, ["person"])
            boxes = [d.box for d in dets]
            tracks = [{"name": f"person_{k + 1}", "box": list(b), "id": k + 1} for k, b in enumerate(boxes)]
            fv = foveate(fr.image, boxes, params)
            r.append(ClipFrame(fr.image, fr.pts_s, fr.wall_clock, [], tracks))
            f.append(ClipFrame(fv.frame, fr.pts_s, fr.wall_clock, fv.crops, tracks))
        raw.append(r)
        fov.append(f)
    return raw, fov


def run_cfg(name: str, vlm: QwenVLM, clips, max_pixels: int, crops: int, prefix: bool, kvq: bool,
            mode: str = "eager") -> dict:
    s = vlm.s
    lat, ptok, vtok, outs, tps, pre, gen = [], [], [], [], [], [], []
    torch.cuda.reset_peak_memory_stats()
    for i, clip in enumerate(clips):
        msgs = build_messages(clip, ["person"], "", [], max_pixels, s.crop_max_pixels, crops)
        try:
            raw, st = vlm.generate(msgs, s.max_new_tokens, use_prefix=prefix, kv_quant=kvq, mode=mode)
        except torch.OutOfMemoryError:
            return {"config": name, "oom": True}
        if i == 0:  # warm-up excluded from latency
            continue
        lat.append(st["latency_ms"]); ptok.append(st["prompt_tokens"]); vtok.append(st["visual_tokens"])
        tps.append(st.get("tok_s", 0)); pre.append(st.get("prefill_ms", 0)); gen.append(st.get("gen_tokens", 0))
        outs.append(parse_json(raw).get("summary", raw)[:300])
    r = {"config": name, "latency_ms": float(np.mean(lat)), "latency_p95_ms": float(np.percentile(lat, 95)),
         "prompt_tokens": float(np.mean(ptok)), "visual_tokens": float(np.mean(vtok)),
         "decode_tok_s": float(np.mean(tps)), "prefill_ms": float(np.mean(pre)), "gen_tokens": float(np.mean(gen)),
         "mode": mode,
         "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20, "weights_mb": vlm.weights_mb,
         "samples": outs[:3]}
    print(json.dumps(r), flush=True)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--clips", type=int, default=6)
    ap.add_argument("--skip-fp16", action="store_true")
    a = ap.parse_args()
    s = get_settings()
    det = GroundingDinoDetector(s.resolve(s.detector_model_id), s.device)
    raw, fov = clips_from_video(a.video, det, a.clips)
    del det
    gc.collect(); torch.cuda.empty_cache()
    FULL = 1280 * 720 + 1  # no cap -> native 1280x720 frames
    results = []
    if not a.skip_fp16:
        m, p = load_qwen(s.resolve(s.vlm_model_id), "none", str(s.models_dir))
        v = QwenVLM(s, None, m, p)
        results.append(run_cfg("A fp16 + full-res", v, raw, FULL, 0, False, False))
        del v, m, p
        gc.collect(); torch.cuda.empty_cache()
    m, p = load_qwen(s.resolve(s.vlm_model_id), "nf4", str(s.models_dir))
    v = QwenVLM(s, None, m, p)
    results.append(run_cfg("B nf4 + full-res", v, raw, FULL, 0, False, False))
    results.append(run_cfg("C nf4 + foveated", v, fov, s.frame_max_pixels, s.max_crops, False, False))
    results.append(run_cfg("D nf4 + foveated + prefix + KIVI-int4 (FovealVLM)", v, fov, s.frame_max_pixels,
                           s.max_crops, True, True))
    results.append(run_cfg("E nf4 + foveated + CUDA-graph decode (FovealVLM)", v, fov, s.frame_max_pixels,
                           s.max_crops, False, False, mode="graph"))
    (OUT / "vlm.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "video": a.video,
                                               "runs": results}, indent=2))
    print("saved", OUT / "vlm.json")
