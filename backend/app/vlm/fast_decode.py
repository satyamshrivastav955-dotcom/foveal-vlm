"""CUDA-graph greedy decoding for Qwen3-VL (no torch.compile / Triton needed).

Profiling showed batch-1 decoding on a Windows laptop GPU is *launch-bound*: one token of the
2B model issues ~1,650 small kernels (~17 us launch overhead each under WDDM) plus Python
overhead -> ~60 ms/token while the GPU itself only needs ~17 ms. Quantizing weights does not
help that. Capturing the whole one-token decode step in a CUDA graph turns ~1,650 launches into a
single ``graph.replay()``: ~5x faster decoding with bit-identical greedy output.

Mechanics:
  * a transformers ``StaticCache`` (pre-allocated K/V, write position kept in a device tensor that
    is advanced in-place) -> every replay writes the next KV slot without host involvement
  * static input buffers for the token id and the 4-row M-RoPE position ids
    (row 0 = text/cache position, rows 1-3 = position + rope_delta from the vision prefill)
  * prefill (with images) runs eagerly through the normal model; only decode is graphed
  * captured once with ``capture_error_mode="thread_local"`` so other threads (Grounding DINO)
    can keep using the GPU concurrently
"""
from __future__ import annotations

import logging
import time

import torch

log = logging.getLogger(__name__)


class GraphDecoder:
    def __init__(self, model, max_len: int = 3072, check_every: int = 8):
        from transformers import StaticCache

        self.model = model
        self.max_len = max_len
        self.check_every = check_every
        self.cache = StaticCache(config=model.config, max_cache_len=max_len)
        dev = model.device
        self.ids = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(4, 1, 1, dtype=torch.long, device=dev)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.out: torch.Tensor | None = None
        self.captures = 0

    # --------------------------------------------------------------------------------------------
    def _reset(self) -> None:
        for layer in self.cache.layers:
            if getattr(layer, "is_initialized", False):
                layer.cumulative_length.zero_()

    def _step(self) -> torch.Tensor:
        logits = self.model(input_ids=self.ids, position_ids=self.pos, cache=self.cache, use_cache=True).logits
        return logits[:, -1].argmax(-1, keepdim=True)

    def _capture(self) -> None:
        saved = [layer.cumulative_length.clone() for layer in self.cache.layers]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(side)
        for layer, c in zip(self.cache.layers, saved):
            layer.cumulative_length.copy_(c)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode="thread_local"):
            self.out = self._step()
        for layer, c in zip(self.cache.layers, saved):
            layer.cumulative_length.copy_(c)
        self.graph = g
        self.captures += 1
        log.info("CUDA graph captured for decode (max_len=%d)", self.max_len)

    # --------------------------------------------------------------------------------------------
    def fits(self, prompt_len: int, max_new: int) -> bool:
        return prompt_len + max_new + 4 <= self.max_len

    @torch.inference_mode()
    def generate(self, inputs: dict, max_new_tokens: int, eos_ids: set[int]) -> tuple[torch.Tensor, dict]:
        P = int(inputs["input_ids"].shape[1])
        self._reset()
        if hasattr(self.model.model, "rope_deltas"):
            self.model.model.rope_deltas = None  # recomputed by an image prefill; text-only -> delta 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model(**inputs, cache=self.cache, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        rd = getattr(self.model.model, "rope_deltas", None)
        delta = int(rd.reshape(-1)[0]) if rd is not None else 0
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        if self.graph is None:
            self.ids.copy_(nxt)
            self.pos[0].fill_(P)
            self.pos[1:].fill_(P + delta)
            self._capture()

        toks = [nxt]
        cur = nxt
        done = False
        for i in range(max_new_tokens - 1):
            self.ids.copy_(cur)
            self.pos[0].fill_(P + i)
            self.pos[1:].fill_(P + i + delta)
            self.graph.replay()
            cur = self.out.clone()
            toks.append(cur)
            if (i + 1) % self.check_every == 0:
                if eos_ids & set(torch.cat(toks[-self.check_every:], 1)[0].tolist()):
                    done = True
                    break
        torch.cuda.synchronize()
        seq = torch.cat(toks, 1)[0]
        lst = seq.tolist()
        cut = next((j for j, t in enumerate(lst) if t in eos_ids), len(lst))
        seq = seq[:cut]
        t_total = time.perf_counter() - t0
        n = int(seq.shape[0])
        return seq, {"prefill_ms": round(t_prefill * 1000), "decode_tok_s":
                     round(n / max(t_total - t_prefill, 1e-3), 1), "graph": True, "eos": done or cut < len(lst)}
