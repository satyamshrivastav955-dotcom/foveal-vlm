"""Turn bench/results/*.json into bench/report.md + PNG charts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
RES = HERE / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
COL = {"fp16": "#64748b", "int4": "#14b8a6", "int2": "#818cf8"}

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})


def kv_section(d: dict) -> list[str]:
    runs = [r for r in d["runs"] if not r.get("oom")]
    kinds = [k for k in ("fp16", "int4", "int2") if any(r["kind"] == k for r in runs)]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    for k in kinds:
        rr = sorted([r for r in runs if r["kind"] == k], key=lambda r: r["length"])
        xs = [r["length"] for r in rr]
        ax[0].plot(xs, [r["kv_mb"] for r in rr], "o-", color=COL[k], label=k)
        ax[1].plot(xs, [r["decode_tok_s"] for r in rr], "o-", color=COL[k], label=k)
        ax[2].plot(xs, [r["peak_extra_mb"] for r in rr], "o-", color=COL[k], label=k)
    for a, t in zip(ax, ["KV cache size (MB)", "Decode throughput (tok/s)", "Peak extra VRAM (MB)"]):
        a.set_title(t); a.set_xlabel("context tokens"); a.legend()
    fig.tight_layout(); fig.savefig(FIG / "kv_cache.png"); plt.close(fig)

    lines = ["## 1. Quantized KV cache (KIVI, pure PyTorch)", "",
             f"GPU: **{d['gpu']}** · Qwen3-VL-2B NF4 weights: **{d['weights_mb']:.0f} MB**", "",
             "![kv](figures/kv_cache.png)", "",
             "| context | cache | KV size | compression | decode tok/s | greedy agreement vs fp16 | needle found |",
             "|---:|---|---:|---:|---:|---:|:-:|"]
    for r in sorted(d["runs"], key=lambda r: (r["length"], r["kind"])):
        if r.get("oom"):
            lines.append(f"| {r['length']} | {r['kind']} | OOM | | | | |")
            continue
        comp = r["kv_fp16_mb"] / r["kv_mb"] if r["kv_mb"] else 0
        ag = f"{r['agree_vs_fp16'] * 100:.0f}%" if r["agree_vs_fp16"] is not None else "-"
        lines.append(f"| {r['length']} | {r['kind']} | {r['kv_mb']:.1f} MB | {comp:.2f}× | {r['decode_tok_s']:.1f} | "
                     f"{ag} | {'✅' if r['needle_found'] else '❌'} |")
    if "max_context" in d:
        mc = d["max_context"]
        lines += ["", "**Max context that fits in VRAM** (chunked streaming ingestion until OOM):", "",
                  "| cache | max tokens | vs fp16 |", "|---|---:|---:|"]
        for k, v in mc.items():
            lines.append(f"| {k} | {v:,} | {v / max(mc.get('fp16', v), 1):.2f}× |")
        fig, ax = plt.subplots(figsize=(4.5, 2.6))
        ax.bar(list(mc), list(mc.values()), color=[COL.get(k, "#999") for k in mc])
        ax.set_title("Max context on this GPU (tokens)")
        fig.tight_layout(); fig.savefig(FIG / "max_context.png"); plt.close(fig)
        lines += ["", "![maxctx](figures/max_context.png)"]
    return lines + [""]


def vlm_section(d: dict) -> list[str]:
    runs = [r for r in d["runs"] if not r.get("oom")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    names = [r["config"].split(" ", 1)[0] for r in runs]
    ax[0].bar(names, [r["latency_ms"] / 1000 for r in runs], color="#818cf8"); ax[0].set_title("Latency per clip (s)")
    ax[1].bar(names, [r["visual_tokens"] for r in runs], color="#14b8a6"); ax[1].set_title("Visual tokens per clip")
    ax[2].bar(names, [r["peak_vram_mb"] / 1024 for r in runs], color="#64748b"); ax[2].set_title("Peak VRAM (GB)")
    fig.tight_layout(); fig.savefig(FIG / "vlm.png"); plt.close(fig)
    lines = ["## 2. End-to-end VLM clip description", "", f"Video: `{d['video']}` · GPU: **{d['gpu']}**", "",
             "![vlm](figures/vlm.png)", "",
             "| config | latency/clip | p95 | prompt tokens | visual tokens | decode tok/s | weights | peak VRAM |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in d["runs"]:
        if r.get("oom"):
            lines.append(f"| {r['config']} | OOM | | | | | | |")
            continue
        lines.append(f"| {r['config']} | {r['latency_ms'] / 1000:.2f} s | {r['latency_p95_ms'] / 1000:.2f} s | "
                     f"{r['prompt_tokens']:.0f} | {r['visual_tokens']:.0f} | {r.get('decode_tok_s', 0):.1f} | "
                     f"{r['weights_mb']:.0f} MB | "
                     f"{r['peak_vram_mb'] / 1024:.2f} GB |")
    lines += ["", "Sample descriptions (first clip of each config):", ""]
    for r in runs:
        if r.get("samples"):
            lines.append(f"- **{r['config']}**: {r['samples'][0]}")
    return lines + [""]


def pipeline_section(d: dict) -> list[str]:
    rt = d["stream_s"] / max(d["wall_s"], 1e-3)
    lines = ["## 3. Full pipeline (real models, end to end)", "",
             f"Source: `{d['source']}` · {d['stream_s']:.0f} s of video processed in {d['wall_s']:.0f} s wall time "
             f"({rt:.2f}× real time) with every frame analysed and the VLM describing {d['vlm_calls']} clips.", "",
             "| stage | measured |", "|---|---:|",
             f"| Grounding DINO-tiny (544 px) | {d['det_ms']:.0f} ms / detection |",
             f"| Foveation (720p, ROI blend) | {d['fov_ms']:.0f} ms / frame |",
             f"| Qwen3-VL-2B clip description | {d['vlm_ms'] / 1000:.2f} s / clip at {d['vlm_tok_s']:.0f} tok/s |",
             f"| Visual tokens per clip | {d['visual_tokens_foveated']} (vs {d['visual_tokens_full']} full-res, "
             f"{d['visual_tokens_full'] / max(d['visual_tokens_foveated'], 1):.1f}× fewer) |",
             f"| Peak VRAM (DINO + Qwen + activations) | {d['vram_peak_mb'] / 1024:.2f} GB |",
             f"| Memories written | {d['memories']} ({d['events']} events, {d['captions']} captions, "
             f"{d['segments']} segments) |", "",
             "Key events recovered (motion sensor, fused with the VLM where `both`):", "",
             "| time | type | source | text |", "|---|---|---|---|"]
    for e in d.get("key_events", []):
        lines.append(f"| {e['ts']} | {e['type']} | {e['source']} | {e['text'][:90]} |")
    return lines + [""]


if __name__ == "__main__":
    md = ["# FovealVLM benchmark report", "",
          "Generated by `bench/make_report.py` from the JSON in `bench/results/`. All numbers measured on the "
          "machine that ran the benchmarks.", ""]
    if (RES / "kv_cache.json").exists():
        md += kv_section(json.loads((RES / "kv_cache.json").read_text()))
    if (RES / "vlm.json").exists():
        md += vlm_section(json.loads((RES / "vlm.json").read_text()))
    if (RES / "pipeline.json").exists():
        md += pipeline_section(json.loads((RES / "pipeline.json").read_text(encoding="utf-8")))
    (HERE / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", HERE / "report.md")
