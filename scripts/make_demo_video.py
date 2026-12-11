"""Render a deterministic synthetic test video with a scripted storyline:

  00:00  empty room
  00:03  a person enters from the left and walks right
  00:10  the person jumps three times
  00:16  the person falls and lies on the floor
  00:23  the person gets up
  00:27  the person walks out to the right
  00:32  end

Useful as a reproducible end-to-end test of detection, tracking, motion events, VLM description
and the timestamped story (no real footage needed).

    python scripts/make_demo_video.py data/demo_story.mp4
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 1280, 720, 25
FLOOR = 600


def room() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:FLOOR] = (205, 210, 215)
    img[FLOOR:] = (95, 120, 150)
    cv2.rectangle(img, (900, 180), (1120, 380), (230, 200, 150), -1)  # window
    cv2.rectangle(img, (900, 180), (1120, 380), (90, 90, 90), 6)
    cv2.line(img, (1010, 180), (1010, 380), (90, 90, 90), 4)
    cv2.rectangle(img, (120, 470), (330, 600), (60, 80, 120), -1)  # sofa
    cv2.rectangle(img, (120, 430), (330, 480), (70, 95, 140), -1)
    cv2.rectangle(img, (560, 520), (720, 540), (40, 70, 110), -1)  # table
    cv2.rectangle(img, (575, 540), (590, 600), (40, 70, 110), -1)
    cv2.rectangle(img, (690, 540), (705, 600), (40, 70, 110), -1)
    rng = np.random.default_rng(1)
    noise = rng.integers(-6, 6, img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def person(img, x, foot_y, angle_deg=0.0, phase=0.0, arms_up=False):
    """Draw a person standing at (x, foot_y); angle rotates the body around the feet (90 = lying)."""
    layer = np.zeros_like(img)
    mask = np.zeros(img.shape[:2], np.uint8)
    cx, cy = 400, 400  # draw upright on a canvas then rotate+translate
    canvas = np.zeros((800, 800, 3), np.uint8)
    cmask = np.zeros((800, 800), np.uint8)
    skin, shirt, pants, shoe = (150, 180, 225), (40, 40, 190), (90, 60, 40), (30, 30, 30)
    swing = math.sin(phase) * 25
    for c, m in ((canvas, None), (cmask, 255)):
        col = lambda v: m if m is not None else v  # noqa: E731
        cv2.line(c, (cx, cy - 90), (cx - 18 + int(swing), cy), col(pants), 22)  # legs
        cv2.line(c, (cx, cy - 90), (cx + 18 - int(swing), cy), col(pants), 22)
        cv2.ellipse(c, (cx - 18 + int(swing) + 6, cy), (16, 7), 0, 0, 360, col(shoe), -1)
        cv2.ellipse(c, (cx + 18 - int(swing) + 6, cy), (16, 7), 0, 0, 360, col(shoe), -1)
        cv2.rectangle(c, (cx - 30, cy - 230), (cx + 30, cy - 85), col(shirt), -1)  # torso
        if arms_up:
            cv2.line(c, (cx - 26, cy - 220), (cx - 55, cy - 300), col(shirt), 16)
            cv2.line(c, (cx + 26, cy - 220), (cx + 55, cy - 300), col(shirt), 16)
        else:
            cv2.line(c, (cx - 28, cy - 220), (cx - 40 - int(swing), cy - 120), col(shirt), 16)
            cv2.line(c, (cx + 28, cy - 220), (cx + 40 + int(swing), cy - 120), col(shirt), 16)
        cv2.rectangle(c, (cx - 9, cy - 250), (cx + 9, cy - 228), col(skin), -1)  # neck
        cv2.circle(c, (cx, cy - 278), 30, col(skin), -1)  # head
        cv2.ellipse(c, (cx, cy - 292), (31, 18), 0, 180, 360, col((30, 40, 60)), -1)  # hair
    M = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    M[0, 2] += x - cx
    M[1, 2] += foot_y - cy
    layer = cv2.warpAffine(canvas, M, (W, H))
    mask = cv2.warpAffine(cmask, M, (W, H))
    img[mask > 0] = layer[mask > 0]


def frame_at(t: float, bg: np.ndarray) -> np.ndarray:
    img = bg.copy()
    if t < 3:
        pass
    elif t < 10:  # enter + walk to centre
        x = -60 + (t - 3) / 7 * 640
        person(img, int(x), FLOOR, 0, phase=t * 9)
    elif t < 16:  # 3 jumps
        k = (t - 10) / 2
        h = max(0.0, math.sin((k % 1) * math.pi)) * 140 if (k % 1) < 1 else 0
        person(img, 580, FLOOR - int(h), 0, arms_up=h > 40)
    elif t < 17.2:  # falling (rotate to the floor)
        a = min(90, (t - 16) / 1.0 * 90)
        person(img, 580, FLOOR, a)
    elif t < 23:  # lying
        person(img, 580, FLOOR - 10, 90)
    elif t < 25:  # getting up
        a = 90 - (t - 23) / 2 * 90
        person(img, 580, FLOOR, a)
    elif t < 32:  # walk out right
        x = 580 + (t - 25) / 7 * 800
        person(img, int(x), FLOOR, 0, phase=t * 9)
    cv2.putText(img, "CAM-01", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 60), 2)
    return img


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/demo_story.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    bg = room()
    for i in range(int(34 * FPS)):
        vw.write(frame_at(i / FPS, bg))
    vw.release()
    print("wrote", out)
