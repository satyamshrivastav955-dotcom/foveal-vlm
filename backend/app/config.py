"""Central configuration. Every knob can be overridden with an env var prefixed FOVEAL_
(e.g. FOVEAL_VLM_MODEL_ID, FOVEAL_KV_BITS=2) or a .env file in the project root."""
from __future__ import annotations

import os
from functools import lru_cache

# Fully local & reproducible: never fetch/execute kernels or telemetry from the Hub at runtime.
# (transformers 5.x enables Hub kernels by default; they need Triton, unavailable on Windows.)
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FOVEAL_", env_file=ROOT / ".env", extra="ignore")

    # ---------------- paths ----------------
    data_dir: Path = ROOT / "data"
    models_dir: Path = ROOT / "models"

    # ---------------- models ----------------
    vlm_model_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    detector_model_id: str = "IDEA-Research/grounding-dino-tiny"
    embed_model_id: str = "BAAI/bge-small-en-v1.5"
    device: str = "cuda"
    load_vlm: bool = True  # set False for UI/dev work without a GPU
    weight_quant: str = "nf4"  # nf4 | int8 | none

    # ---------------- KV cache ----------------
    kv_quant: bool = True
    kv_bits: int = 4  # 4 or 2
    kv_group_size: int = 64
    kv_residual_length: int = 128  # most recent tokens kept in fp16
    kv_quant_min_tokens: int = 2560  # prompts at least this long use the KIVI cache (memory-bound regime)

    # ---------------- decoding ----------------
    cuda_graph: bool = True  # CUDA-graph decode for short prompts (launch-bound regime, ~5x faster)
    graph_max_len: int = 3072  # static KV slots for the graph decoder

    # ---------------- perception ----------------
    watch_list: list[str] = ["person"]
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    detect_every_n: int = 3
    detector_short_edge: int = 544
    process_fps: float = 10.0  # frames/s pulled from a source for perception

    # ---------------- foveation ----------------
    fovea_pad: float = 0.15
    parafovea_px: int = 60
    pixelate_factor: int = 8
    periphery_jpeg_q: int = 30
    parafovea_blur: int = 9

    # ---------------- VLM streaming ----------------
    clip_frames: int = 4  # keyframes per VLM call (sent as a short video)
    heartbeat_s: float = 3.0  # describe at least this often if anything is watched
    idle_heartbeat_s: float = 15.0  # describe at least this often when nothing is watched
    scene_diff_thresh: float = 0.12
    frame_max_pixels: int = 256 * 28 * 28  # full foveated frame budget
    crop_max_pixels: int = 192 * 28 * 28  # per high-res fovea crop
    max_crops: int = 2
    max_new_tokens: int = 220
    summary_max_chars: int = 600

    # ---------------- memory / RAG ----------------
    segment_seconds: float = 30.0
    segments_per_rollup: int = 10
    rag_top_k: int = 8
    answer_max_new_tokens: int = 320
    story_max_new_tokens: int = 500

    # ---------------- streaming UI ----------------
    ws_fps: float = 8.0
    ws_jpeg_q: int = 70

    @property
    def db_path(self) -> Path:
        return self.data_dir / "events.sqlite"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    def resolve(self, model_id: str) -> str:
        """Prefer a local copy made by scripts/download_models.py (works fully offline)."""
        local = self.models_dir / model_id.replace("/", "__")
        return str(local) if (local / ".complete").exists() else model_id

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.models_dir, self.chroma_dir, self.thumbs_dir, self.uploads_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
