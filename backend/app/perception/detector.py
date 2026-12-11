"""Open-vocabulary detection with Grounding DINO ("DINO" in the brief).

The watch list (e.g. ["person", "dog"]) is turned into the Grounding DINO text prompt
"person . dog ." and every detection is returned with its matched label.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    score: float
    label: str


class GroundingDinoDetector:
    def __init__(self, model_id: str, device: str = "cuda", box_threshold: float = 0.35,
                 text_threshold: float = 0.25, cache_dir: str | None = None, short_edge: int = 544):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, cache_dir=cache_dir, dtype=self.dtype, use_kernels=False).to(self.device).eval()
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.short_edge = short_edge
        # Own non-blocking CUDA stream: on the shared default stream every one of DINO's small kernels
        # would queue behind a whole VLM decode step (CUDA-graph replay) -> 2 s per detection while
        # Qwen is busy. On a separate stream the two models' kernels interleave on the GPU.
        self.stream = torch.cuda.Stream(device=self.device) if self.device == "cuda" else None
        log.info("Grounding DINO loaded on %s (%s)", self.device, self.dtype)

    @staticmethod
    def prompt(watch_list: list[str]) -> str:
        return " ".join(f"{w.strip().lower()} ." for w in watch_list if w.strip())

    def detect(self, image_bgr: np.ndarray, watch_list: list[str], short_edge: int | None = None) -> list[Detection]:
        if self.stream is None:
            return self._detect(image_bgr, watch_list, short_edge)
        with torch.cuda.stream(self.stream):
            return self._detect(image_bgr, watch_list, short_edge)

    @torch.inference_mode()
    def _detect(self, image_bgr: np.ndarray, watch_list: list[str], short_edge: int | None = None) -> list[Detection]:
        """``short_edge``: model input resolution. DINO's default (800) upsamples 720p frames to 750x1333;
        544 is ~1.8x faster on a laptop GPU and also suppresses weak false positives (see bench notes)."""
        if not watch_list:
            return []
        se = short_edge or self.short_edge
        h, w = image_bgr.shape[:2]
        scale = se / min(h, w)
        small = cv2.resize(image_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) \
            if scale < 1 else image_bgr
        pil = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=pil, text=self.prompt(watch_list), return_tensors="pt",
                                size={"shortest_edge": se, "longest_edge": int(se * 1.78)}).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        outputs = self.model(**inputs)
        kwargs = dict(text_threshold=self.text_threshold, target_sizes=[(h, w)])
        try:
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_threshold, **kwargs)[0]
        except TypeError:  # older transformers
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=self.box_threshold, **kwargs)[0]
        labels = res.get("text_labels", res.get("labels"))
        dets: list[Detection] = []
        for box, score, label in zip(res["boxes"].float().cpu().numpy(), res["scores"].float().cpu().numpy(), labels):
            label = str(label).strip() or watch_list[0]
            # map partial phrase back to the closest watch-list item
            label = next((wl for wl in watch_list if wl.lower() in label.lower() or label.lower() in wl.lower()), label)
            x1, y1, x2, y2 = (float(v) for v in box)
            dets.append(Detection((max(0, x1), max(0, y1), min(w, x2), min(h, y2)), float(score), label))
        return dets
