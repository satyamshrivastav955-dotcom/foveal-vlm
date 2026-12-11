"""Qwen3-VL engine: 4-bit weights + quantized KV cache + system-prompt prefix cache.

Optimisations (each measurable in bench/):
  1. NF4 weight quantization (bitsandbytes, double-quant, fp16 compute); vision tower kept fp16.
  2. KIVI int4/int2 KV cache (``kv_cache.QuantizedKVCache``) -> longer context in the same VRAM.
  3. Prefix (attention-sink) cache: the system prompt's KV is computed once and cloned for every
     call instead of being re-encoded.
  4. Foveated inputs at a capped pixel budget -> far fewer visual tokens per clip.
  5. SDPA attention, greedy decoding, bounded max_new_tokens, single GPU worker.
"""
from __future__ import annotations

import logging
import threading
import time

import torch

from ..config import Settings
from .describer import SYSTEM_PROMPT, Description, build_messages, parse_json
from .gpu_worker import GPUWorker
from .kv_cache import QuantizedKVCache, cache_nbytes

log = logging.getLogger(__name__)


def nf4_dir(settings: Settings):
    return settings.models_dir / (settings.vlm_model_id.replace("/", "__") + "-nf4")


def load_qwen(model_id: str, weight_quant: str = "nf4", cache_dir: str | None = None, device: str = "cuda",
              allow_prequantized: bool = True):
    """Load Qwen-VL. With ``weight_quant="nf4"`` a pre-quantized checkpoint made by
    scripts/quantize_qwen.py is preferred (1.6 GB, loads in seconds, low host memory)."""
    from pathlib import Path

    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    kwargs: dict = {"dtype": torch.float16, "attn_implementation": "sdpa", "cache_dir": cache_dir,
                    "use_kernels": False}
    pre = Path(cache_dir or ".") / (Path(model_id).name if Path(model_id).exists() else
                                    model_id.replace("/", "__"))
    pre = pre.with_name(pre.name + "-nf4")
    if weight_quant == "nf4" and allow_prequantized and (pre / ".complete").exists():
        log.info("loading pre-quantized NF4 checkpoint %s", pre)
        model = AutoModelForImageTextToText.from_pretrained(str(pre), dtype=torch.float16,
                                                            attn_implementation="sdpa", device_map={"": 0},
                                                            use_kernels=False).eval()
        return model, AutoProcessor.from_pretrained(str(pre))
    if weight_quant == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=["visual", "lm_head"])
        kwargs["device_map"] = {"": 0}
    elif weight_quant == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["device_map"] = {"": 0} if device == "cuda" else None
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs).eval()
    processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
    return model, processor


class QwenVLM:
    def __init__(self, settings: Settings, gpu: GPUWorker | None = None, model=None, processor=None):
        self.s = settings
        self.gpu = gpu
        t0 = time.perf_counter()
        if model is None:
            model, processor = load_qwen(settings.resolve(settings.vlm_model_id), settings.weight_quant, str(settings.models_dir),
                                         settings.device)
        self.model, self.processor = model, processor
        self.tok = processor.tokenizer
        self.load_s = time.perf_counter() - t0
        self.weights_mb = round(self.model.get_memory_footprint() / 2**20)
        self._prefix: dict[str, tuple[torch.Tensor, object]] = {}
        self._lock = threading.Lock()
        self.last_stats: dict = {}
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) | {self.tok.convert_tokens_to_ids("<|im_end|>")}
        self.graph = None
        if settings.cuda_graph and torch.cuda.is_available():
            from .fast_decode import GraphDecoder

            try:
                self.graph = GraphDecoder(self.model, settings.graph_max_len)
                self.generate([{"role": "user", "content": [{"type": "text", "text": "Hi"}]}], 4, mode="graph")
            except Exception as e:  # noqa: BLE001
                log.warning("CUDA-graph decoding unavailable (%s); using eager decoding", e)
                self.graph = None
        log.info("Qwen loaded in %.1fs, weights %d MB, decode=%s, long-context kv=%s", self.load_s, self.weights_mb,
                 "cuda-graph" if self.graph else "eager", f"int{settings.kv_bits}" if settings.kv_quant else "fp16")

    def describe_model(self) -> dict:
        kv = (f"KIVI int{self.s.kv_bits} ≥{self.s.kv_quant_min_tokens} tok" if self.s.kv_quant else "fp16")
        return {"model": self.s.vlm_model_id, "weights": self.s.weight_quant, "weights_mb": self.weights_mb,
                "kv_cache": kv, "decode": "CUDA graph" if self.graph else "eager",
                "load_s": round(self.load_s, 1), "mock": False}

    # ------------------------------------------------------------------ caches
    def new_cache(self, kv_quant: bool | None = None, bits: int | None = None):
        from transformers import DynamicCache

        if kv_quant if kv_quant is not None else self.s.kv_quant:
            return QuantizedKVCache(self.model.config, bits or self.s.kv_bits, self.s.kv_group_size,
                                    self.s.kv_residual_length)
        return DynamicCache(config=self.model.config)

    def _prefix_cache(self, system: str, kv_quant: bool):
        """KV of the system-prompt prefix, computed once (attention sink / prompt cache)."""
        key = f"{hash(system)}:{kv_quant}:{self.s.kv_bits}"
        if key not in self._prefix:
            msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
            text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            ids = self.tok(text, return_tensors="pt").input_ids.to(self.model.device)
            cache = self.new_cache(kv_quant)
            with torch.inference_mode():
                self.model(input_ids=ids, cache=cache, use_cache=True)
            self._prefix[key] = (ids, cache)
        return self._prefix[key]

    # ------------------------------------------------------------------ core generate
    @torch.inference_mode()
    def generate(self, messages: list[dict], max_new_tokens: int, use_prefix: bool = True,
                 kv_quant: bool | None = None, mode: str = "auto") -> tuple[str, dict]:
        """mode: auto | graph | eager.
        auto: short prompts (streaming clips) -> CUDA-graph decode with a static fp16 cache (speed-bound regime);
              long prompts (RAG / story over long logs) -> eager decode with the KIVI quantized cache
              (memory-bound regime)."""
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        n_prompt = int(inputs["input_ids"].shape[1])
        n_vis = int((inputs.get("mm_token_type_ids", torch.zeros(1)) > 0).sum().item()) \
            if "mm_token_type_ids" in inputs else 0
        use_graph = self.graph is not None and self.graph.fits(n_prompt, max_new_tokens) and (
            mode == "graph" or (mode == "auto" and kv_quant is not True and
                                (not self.s.kv_quant or n_prompt < self.s.kv_quant_min_tokens)))
        if use_graph:
            t0 = time.perf_counter()
            gen, gst = self.graph.generate(dict(inputs), max_new_tokens, self.eos_ids)
            dt = time.perf_counter() - t0
            kv16 = (n_prompt + int(gen.shape[0])) * self._kv_bytes_per_token()
            stats = {"latency_ms": round(dt * 1000), "prompt_tokens": n_prompt, "visual_tokens": n_vis,
                     "gen_tokens": int(gen.shape[0]), "tok_s": gst["decode_tok_s"], "prefill_ms": gst["prefill_ms"],
                     "decode": "cuda-graph", "kv_mode": "static fp16", "prefix_reused": 0, "kv_bytes": kv16,
                     "kv_bytes_fp16": kv16, "vram_mb": round(torch.cuda.memory_allocated() / 2**20)}
            self.last_stats = stats
            return self.tok.decode(gen, skip_special_tokens=True), stats
        kv_quant = (self.s.kv_quant and n_prompt >= self.s.kv_quant_min_tokens) if kv_quant is None else kv_quant
        cache = None
        reused = 0
        if use_prefix and messages and messages[0]["role"] == "system":
            sys_text = "".join(c.get("text", "") for c in messages[0]["content"]) \
                if isinstance(messages[0]["content"], list) else messages[0]["content"]
            p_ids, p_cache = self._prefix_cache(sys_text, kv_quant)
            P = p_ids.shape[1]
            if n_prompt > P and torch.equal(inputs["input_ids"][0, :P], p_ids[0]):
                cache = p_cache.clone() if hasattr(p_cache, "clone") else __import__("copy").deepcopy(p_cache)
                reused = P
        if cache is None:
            cache = self.new_cache(kv_quant)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        out = self.model.generate(**inputs, cache=cache, max_new_tokens=max_new_tokens, do_sample=False,
                                  use_cache=True)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        dt = time.perf_counter() - t0
        gen = out[0, n_prompt:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        kvb, kv16 = cache_nbytes(cache)
        stats = {"latency_ms": round(dt * 1000), "prompt_tokens": n_prompt, "visual_tokens": n_vis,
                 "gen_tokens": int(gen.shape[0]), "tok_s": round(gen.shape[0] / max(dt, 1e-3), 1),
                 "decode": "eager", "kv_mode": f"KIVI int{self.s.kv_bits}" if kv_quant else "fp16 dynamic",
                 "prefix_reused": reused, "kv_bytes": kvb, "kv_bytes_fp16": kv16,
                 "vram_mb": round(torch.cuda.memory_allocated() / 2**20) if torch.cuda.is_available() else 0}
        self.last_stats = stats
        del cache, out
        return text, stats

    def _kv_bytes_per_token(self) -> int:
        c = self.model.config.get_text_config(decoder=True)
        head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        return 2 * c.num_hidden_layers * c.num_key_value_heads * head_dim * 2

    # ------------------------------------------------------------------ public API
    def describe(self, clip, watch_list, previous, motion, events: list[str] | None = None) -> Description:
        msgs = build_messages(clip, watch_list, previous[-self.s.summary_max_chars:], motion,
                              self.s.frame_max_pixels, self.s.crop_max_pixels, self.s.max_crops, events)
        raw, stats = self.generate(msgs, self.s.max_new_tokens)
        return Description(parse_json(raw), raw, stats)

    def chat(self, system: str, user: str, max_new_tokens: int = 256, priority: int = 0) -> str:
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "text", "text": user}]}]
        fn = lambda: self.generate(msgs, max_new_tokens)[0]  # noqa: E731
        text = self.gpu.call(fn, priority=priority, label="chat") if self.gpu else fn()
        return _strip_think(text)


def _strip_think(t: str) -> str:
    import re

    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()


class MockVLM:
    """No-GPU stand-in (FOVEAL_LOAD_VLM=false): builds descriptions from tracker + motion state so the
    UI, memory and RAG can be developed/tested without loading Qwen. Clearly labelled as mock."""

    def __init__(self, gpu: GPUWorker | None = None):
        self.gpu = gpu

    def describe_model(self) -> dict:
        return {"model": "mock (no VLM loaded)", "weights": "-", "weights_mb": 0, "kv_cache": "-", "mock": True}

    def describe(self, clip, watch_list, previous, motion, events=None) -> Description:
        tracks = clip[-1].tracks
        ents = []
        for t in tracks:
            mo = next((m for m in motion if m["track"] == t["name"]), None)
            act = "standing still"
            if mo:
                act = f"moving {mo['direction']}" if mo["moving"] else ("lying on the ground" if mo["posture"] == "lying"
                                                                       else "standing still")
            ents.append({"id": t["name"], "description": t["label"], "action": act, "location": "in view"})
        summ = (f"{len(tracks)} watched object(s) visible: " + ", ".join(f"{e['id']} {e['action']}" for e in ents)) \
            if ents else "No watched objects visible."
        return Description({"summary": summ, "scene": "camera view", "entities": ents, "notable_change": "none"},
                           summ, {"latency_ms": 1, "prompt_tokens": 0, "gen_tokens": 0})

    def chat(self, system: str, user: str, max_new_tokens: int = 256, priority: int = 0) -> str:
        import re

        lines = [ln for ln in user.splitlines() if re.match(r"^\[\d{2}:\d{2}:\d{2}\]", ln)]
        return "(mock LLM) Observations in order:\n" + "\n".join(lines[:20])


__all__ = ["QwenVLM", "MockVLM", "load_qwen", "SYSTEM_PROMPT"]
