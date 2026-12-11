"""One-time conversion: Qwen3-VL fp16 checkpoint -> pre-quantized NF4 checkpoint (small shards).

Why: loading the 4.3 GB fp16 file and quantizing on the fly needs several GB of host commit memory
(Windows pread backend) and ~40 s; the saved NF4 checkpoint is ~1.6 GB and loads in a few seconds.
The vision tower and lm_head stay fp16 (same as on-the-fly loading).

    python scripts/quantize_qwen.py            # -> models/Qwen__Qwen3-VL-2B-Instruct-nf4
"""
import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import get_settings  # noqa: E402
from app.vlm.engine import load_qwen, nf4_dir  # noqa: E402

if __name__ == "__main__":
    s = get_settings()
    src = s.resolve(s.vlm_model_id)
    out = nf4_dir(s)
    t0 = time.time()
    model, proc = load_qwen(src, "nf4", str(s.models_dir), allow_prequantized=False)
    print(f"quantized in {time.time() - t0:.0f}s, footprint {model.get_memory_footprint() / 2**20:.0f} MB")
    model.save_pretrained(out, max_shard_size="300MB", safe_serialization=True)
    proc.save_pretrained(out)
    (out / ".complete").write_text(time.ctime())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 2**20
    print(f"saved {out} ({size:.0f} MB)")
