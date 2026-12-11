"""Foveated rendering: high acuity on watched objects, degraded periphery.

Three acuity levels, blended with a smooth distance-based alpha (no hard seams):

* fovea      – padded detection boxes, original pixels
* parafovea  – a ``parafovea_px`` wide ring, Gaussian blur
* periphery  – pixelated (downscale x ``pixelate_factor`` + nearest upscale) and JPEG-crushed

Besides the composite frame we return high-resolution crops of the fovea regions (the VLM gets the
cheap low-res context frame *plus* sharp crops) and an acuity map for visualisation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class FoveaParams:
    pad: float = 0.15
    parafovea_px: int = 60
    pixelate_factor: int = 8
    periphery_jpeg_q: int = 30
    parafovea_blur: int = 9
    max_crops: int = 2


@dataclass
class FoveatedFrame:
    frame: np.ndarray  # BGR composite
    acuity: np.ndarray  # float32 HxW in [0,1]; 1 = full resolution
    crops: list[np.ndarray] = field(default_factory=list)
    crop_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    fovea_fraction: float = 0.0  # share of pixels at full acuity


def pad_box(box, pad: float, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh)),
            int(min(w, x2 + pad * bw)), int(min(h, y2 + pad * bh)))


def pixelate(img: np.ndarray, factor: int, jpeg_q: int) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    if jpeg_q < 100:
        ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else None
        if dec is not None:
            small = dec
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def acuity_map(shape: tuple[int, int], boxes: list[tuple[int, int, int, int]], parafovea_px: int) -> np.ndarray:
    """1 inside fovea, linear falloff to 0.5 across the parafovea, to 0 across a second band."""
    h, w = shape
    if not boxes:
        return np.zeros((h, w), np.float32)
    outside = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        outside[y1:y2, x1:x2] = 0
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
    p = float(max(1, parafovea_px))
    return np.clip(1.0 - dist / (2 * p), 0.0, 1.0).astype(np.float32)


def foveate(img: np.ndarray, boxes: list, params: FoveaParams) -> FoveatedFrame:
    h, w = img.shape[:2]
    periph = pixelate(img, params.pixelate_factor, params.periphery_jpeg_q)

    if not boxes:  # nothing watched: mildly degraded everywhere (cheap scene context)
        mild = pixelate(img, max(2, params.pixelate_factor // 2), max(params.periphery_jpeg_q, 50))
        return FoveatedFrame(mild, np.zeros((h, w), np.float32), [], [], 0.0)

    padded = [pad_box(b, params.pad, w, h) for b in boxes]
    # Everything farther than 2*parafovea from any fovea is pure periphery, so all blending work is
    # confined to the ROI around the boxes (~10x cheaper than full-frame float blending).
    m = 2 * params.parafovea_px
    rx1 = max(0, min(b[0] for b in padded) - m)
    ry1 = max(0, min(b[1] for b in padded) - m)
    rx2 = min(w, max(b[2] for b in padded) + m)
    ry2 = min(h, max(b[3] for b in padded) + m)
    local = [(x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1) for x1, y1, x2, y2 in padded]
    a_roi = acuity_map((ry2 - ry1, rx2 - rx1), local, params.parafovea_px)

    roi = img[ry1:ry2, rx1:rx2]
    k = params.parafovea_blur | 1
    f = roi.astype(np.float32)
    b = cv2.GaussianBlur(roi, (k, k), 0).astype(np.float32)
    p = periph[ry1:ry2, rx1:rx2].astype(np.float32)
    # piecewise blend == b + hi*(f-b) + (1-lo)*(p-b):  a in [0.5,1] sharp..blur, a in [0,0.5] blur..periphery
    hi = np.clip((a_roi - 0.5) * 2, 0, 1)[..., None]
    lo = np.clip(a_roi * 2, 0, 1)[..., None]
    comp = periph.copy()
    comp[ry1:ry2, rx1:rx2] = (b + hi * (f - b) + (1 - lo) * (p - b)).clip(0, 255).astype(np.uint8)
    a = np.zeros((h, w), np.float32)
    a[ry1:ry2, rx1:rx2] = a_roi

    # largest regions first for crops
    order = sorted(range(len(padded)), key=lambda i: -(padded[i][2] - padded[i][0]) * (padded[i][3] - padded[i][1]))
    crop_boxes = [padded[i] for i in order[: params.max_crops]]
    crops = [img[y1:y2, x1:x2].copy() for x1, y1, x2, y2 in crop_boxes if x2 - x1 > 8 and y2 - y1 > 8]
    return FoveatedFrame(comp, a, crops, crop_boxes, float((a >= 0.999).mean()))


def acuity_overlay(img: np.ndarray, acuity: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap((acuity * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.addWeighted(img, 1 - alpha, heat, alpha, 0)


def visual_tokens(h: int, w: int, max_pixels: int, factor: int = 32, min_pixels: int = 64 * 32 * 32) -> int:
    """Estimate Qwen3-VL visual tokens for an image after its smart_resize (patch 16 x merge 2 = 32 px)."""
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = (h * w / max_pixels) ** 0.5
        hb = max(factor, int(h / beta // factor) * factor)
        wb = max(factor, int(w / beta // factor) * factor)
    elif hb * wb < min_pixels:
        beta = (min_pixels / (h * w)) ** 0.5
        hb = int(np.ceil(h * beta / factor)) * factor
        wb = int(np.ceil(w * beta / factor)) * factor
    return (hb // factor) * (wb // factor)


def draw_tracks(img: np.ndarray, tracks: list[dict]) -> np.ndarray:
    out = img.copy()
    for t in tracks:
        x1, y1, x2, y2 = (int(v) for v in t["box"])
        color = _color(t["id"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{t['name']} {t.get('score', 0):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _color(i: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(i * 7919)
    c = rng.integers(60, 255, 3)
    return int(c[0]), int(c[1]), int(c[2])
