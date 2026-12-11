"""KV-cache benchmark: fp16 DynamicCache vs KIVI int4 vs KIVI int2 on Qwen3-VL-2B (NF4 weights).

For each context length the prompt is ingested in 1024-token chunks (exactly how a streaming system
ingests), then 48 tokens are decoded greedily. Measured:
  * KV-cache bytes (exact) and peak VRAM
  * decode throughput (tokens/s)
  * fidelity: greedy-token agreement with the fp16 cache, and a needle-in-the-log retrieval test
  * max context that fits on this GPU (chunked ingestion until OOM)

    python bench/bench_kv_cache.py [--lengths 1024 4096 8192 16384] [--max-context]
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import get_settings  # noqa: E402
from app.vlm.engine import load_qwen  # noqa: E402
from app.vlm.kv_cache import QuantizedKVCache, cache_nbytes  # noqa: E402

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
ACTIONS = ["walks to the door", "sits on the sofa", "picks up a cup", "looks at a phone", "waves at the camera",
           "stands up", "opens a drawer", "talks to someone", "stretches arms", "turns on the light"]


def make_log(n_tokens: int, tok, needle_at: float = 0.37) -> tuple[str, str]:
    """A synthetic surveillance event log with one hidden needle event."""
    rng = random.Random(0)
    lines, t = [], 0
    while True:
        t += rng.randint(2, 9)
        lines.append(f"[{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}] person_{rng.randint(1, 4)} "
                     f"{rng.choice(ACTIONS)}.")
        if len(lines) % 50 == 0 and len(tok("\n".join(lines)).input_ids) > n_tokens:
            break
    i = int(len(lines) * needle_at)
    ts = lines[i][1:9]
    lines.insert(i, f"[{ts}] person_3 drops a GREEN UMBRELLA near the window.")
    return "\n".join(lines), ts


def new_cache(kind: str, model):
    from transformers import DynamicCache

    if kind == "fp16":
        return DynamicCache(config=model.config)
    bits = int(kind.replace("int", ""))
    s = get_settings()
    return QuantizedKVCache(model.config, bits, s.kv_group_size, s.kv_residual_length)


@torch.inference_mode()
def ingest(model, ids: torch.Tensor, cache, chunk: int = 1024):
    out = None
    for s in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, s:s + chunk], cache=cache, use_cache=True, logits_to_keep=1)
    return out


@torch.inference_mode()
def decode(model, first_logits, cache, n: int) -> tuple[list[int], float]:
    toks = []
    nxt = first_logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        toks.append(int(nxt))
        out = model(input_ids=nxt, cache=cache, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    return toks, n / (time.perf_counter() - t0)


def run(model, tok, length: int, kinds: list[str]) -> list[dict]:
    log, needle_ts = make_log(length, tok)
    q = "\n\nQuestion: At what timestamp was the green umbrella dropped, and by whom? Answer:"
    msgs = [{"role": "user", "content": "Here is a camera event log:\n" + log + q}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    res, ref = [], None
    for kind in kinds:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        cache = new_cache(kind, model)
        try:
            t0 = time.perf_counter()
            out = ingest(model, ids, cache)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0
            toks, tps = decode(model, out.logits, cache, 48)
        except torch.OutOfMemoryError:
            res.append({"length": int(ids.shape[1]), "kind": kind, "oom": True})
            del cache
            continue
        kvb, kv16 = cache_nbytes(cache)
        answer = tok.decode(toks, skip_special_tokens=True)
        if kind == "fp16":
            ref = toks
        agree = (sum(a == b for a, b in zip(toks, ref)) / len(ref)) if ref else None
        res.append({"length": int(ids.shape[1]), "kind": kind, "kv_mb": kvb / 2**20, "kv_fp16_mb": kv16 / 2**20,
                    "peak_extra_mb": (torch.cuda.max_memory_allocated() - base) / 2**20,
                    "prefill_s": prefill_s, "decode_tok_s": tps, "agree_vs_fp16": agree,
                    "needle_found": needle_ts in answer and "3" in answer, "answer": answer[:120]})
        print(json.dumps(res[-1]), flush=True)
        del cache, out
    return res


def max_context(model, tok, kind: str, step: int = 2048, limit: int = 262144) -> int:
    """Ingest filler in chunks until OOM; return the largest context that fitted."""
    gc.collect(); torch.cuda.empty_cache()
    cache = new_cache(kind, model)
    filler = tok(" ".join(f"[{i:05d}] person_{i % 4} {ACTIONS[i % 10]}." for i in range(600)),
                 return_tensors="pt").input_ids.to(model.device)
    n = 0
    try:
        while n < limit:
            chunk = filler[:, :step] if filler.shape[1] >= step else filler.repeat(1, step // filler.shape[1] + 1)[:, :step]
            ingest(model, chunk, cache, chunk=1024)
            n += step
    except torch.OutOfMemoryError:
        pass
    del cache
    gc.collect(); torch.cuda.empty_cache()
    print(f"max context {kind}: {n} tokens", flush=True)
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    ap.add_argument("--kinds", nargs="+", default=["fp16", "int4", "int2"])
    ap.add_argument("--max-context", action="store_true")
    a = ap.parse_args()
    s = get_settings()
    model, proc = load_qwen(s.resolve(s.vlm_model_id), "nf4", str(s.models_dir))
    tok = proc.tokenizer
    results = {"gpu": torch.cuda.get_device_name(0), "weights_mb": model.get_memory_footprint() / 2**20, "runs": []}
    for L in a.lengths:
        results["runs"] += run(model, tok, L, a.kinds)
    if a.max_context:
        results["max_context"] = {k: max_context(model, tok, k) for k in a.kinds}
    (OUT / "kv_cache.json").write_text(json.dumps(results, indent=2))
    print("saved", OUT / "kv_cache.json")
