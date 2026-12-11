"""Turns a clip of foveated keyframes into a structured dense description."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from ..memory.store import fmt_ts
from ..perception.keyframes import ClipFrame

SYSTEM_PROMPT = """You are the vision module of a real-time video understanding system.
You receive consecutive keyframes of a live video with timestamps. The frames are FOVEATED: regions containing
watched objects are sharp, everything else is deliberately pixelated/blurred (that is not a camera defect - do not
mention it). Extra sharp close-up crops of the watched objects may follow the frames.
Tracker IDs (e.g. person_1) are provided; use them to refer to individuals consistently.
Describe what happens ACROSS the frames, paying close attention to motion and changes over time (walking, entering,
leaving, jumping, falling, sitting down, picking something up, interacting). Compare the frames: if a person's feet
are off the ground in some frames they are jumping; if they go from upright to horizontal they fell or lay down.

Reply with ONLY a compact JSON object, no markdown, no code fences:
{"summary": "<1-2 dense sentences describing what happens during these frames, in order>",
 "scene": "<short description of the setting>",
 "entities": [{"id": "<tracker id or short name>", "description": "<appearance: clothing, colours, items>",
               "action": "<what they are doing in these frames, present tense>", "location": "<where in frame/scene>"}],
 "interactions": "<interactions between entities/objects, or none>",
 "notable_change": "<the most important change since the previous observation, or none>"}"""


@dataclass
class Description:
    data: dict
    raw: str
    stats: dict = field(default_factory=dict)


def to_pil(img_bgr: np.ndarray, max_pixels: int) -> Image.Image:
    h, w = img_bgr.shape[:2]
    if h * w > max_pixels:
        r = (max_pixels / (h * w)) ** 0.5
        img_bgr = cv2.resize(img_bgr, (max(32, int(w * r)), max(32, int(h * r))), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def build_messages(clip: list[ClipFrame], watch_list: list[str], previous: str, motion: list[dict],
                   frame_max_pixels: int, crop_max_pixels: int, max_crops: int,
                   events: list[str] | None = None) -> list[dict]:
    content: list[dict] = []
    t0, t1 = clip[0].pts_s, clip[-1].pts_s
    last_tracks = clip[-1].tracks
    track_desc = "; ".join(
        f"{t['name']} at x={((t['box'][0] + t['box'][2]) / 2):.0f},y={((t['box'][1] + t['box'][3]) / 2):.0f}"
        for t in last_tracks) or "none detected"
    motion_desc = "; ".join(f"{m['track']}: {'moving ' + m['direction'] if m['moving'] else 'still'}, "
                            f"posture {m['posture']}" for m in motion) or "n/a"
    header = (f"Watched objects: {', '.join(watch_list) or 'anything'}.\n"
              f"Clip time: {fmt_ts(t0)} to {fmt_ts(t1)}.\n"
              f"Tracker: {track_desc}.\nMotion sensor: {motion_desc}.\n"
              + (f"Motion events detected by the tracker during this clip (reliable, use them): "
                 f"{'; '.join(events)}.\n" if events else "")
              + f"Previously observed: {previous or 'nothing yet (stream just started)'}\n")
    content.append({"type": "text", "text": header})
    for i, f in enumerate(clip):
        content.append({"type": "text", "text": f"Frame {i + 1} [{fmt_ts(f.pts_s)}]:"})
        content.append({"type": "image", "image": to_pil(f.image, frame_max_pixels)})
    crops = clip[-1].crops[:max_crops]
    names = [t["name"] for t in last_tracks]
    for i, c in enumerate(crops):
        nm = names[i] if i < len(names) else f"object {i + 1}"
        content.append({"type": "text", "text": f"Close-up of {nm} at {fmt_ts(t1)}:"})
        content.append({"type": "image", "image": to_pil(c, crop_max_pixels)})
    content.append({"type": "text", "text": "Return the JSON now."})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content}]


def parse_json(raw: str) -> dict:
    txt = raw.strip()
    txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.M).strip()
    m = re.search(r"\{.*\}", txt, flags=re.S)
    cand = m.group(0) if m else txt
    for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
        try:
            d = json.loads(attempt)
            if isinstance(d, dict):
                d.setdefault("summary", "")
                d.setdefault("entities", [])
                if not isinstance(d["entities"], list):
                    d["entities"] = []
                return d
        except json.JSONDecodeError:
            continue
    # truncated JSON: salvage the summary field
    s = re.search(r'"summary"\s*:\s*"([^"]+)', txt)
    return {"summary": s.group(1) if s else txt[:400], "entities": [], "parse_error": True}
