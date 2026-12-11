# FovealVLM: foveated streaming VLM with temporal RAG memory

FovealVLM is a fully local system that watches an **infinite video stream** (an uploaded video or a live webcam) and works in five stages:

1. **Grounding DINO** finds the things you tell it to watch, e.g. `person`, `dog`, `backpack`.
2. **Foveation** keeps those regions sharp and pixelates and blurs everything else, the way a human eye does.
3. An **optimized Qwen3-VL-2B** turns it into dense, timestamped descriptions. It runs with 4-bit NF4 weights, **CUDA-graph decoding** (5× faster tokens on Windows) and a custom **KIVI int4 KV cache** for long contexts.
4. Those descriptions, fused with tracker-derived **motion events** (enter, exit, jump, fall, get up…), go into a **temporal vector memory**.
5. A **temporal RAG** answers your questions and tells the whole story in order:

   > [00:00:03] person_1 entered from the left, walking right → [00:00:12] jumped (three times, to [00:00:16]) → [00:00:17] fell to the floor and lay there → [00:00:24] got back up → [00:00:31] walked out on the right.

Built to run on a **6 GB laptop GPU** (developed on an RTX 4050 Laptop, Windows 11).

```
video/webcam ─► Grounding DINO ─► tracker ─► motion events ───────────────┐
                                     │                                     ▼
                                     └─► foveation ─► keyframe gate ─► Qwen3-VL-2B ─► event builder ─► SQLite + Chroma
                                                     (NF4 · CUDA graph · KIVI int4 KV)                          │
                                user question ─► time parser ─► hybrid temporal retriever ◄───────────────────────┘
                                                                     └─► Qwen (text) ─► timestamped answer / story
```

---

## Highlights

| | |
|---|---|
| **Foveated perception** | Three acuity levels with seamless distance-based blending. Sharp ROI crops plus a cheap low-res context frame give **~4–5× fewer visual tokens** per clip. |
| **Optimized VLM** | NF4 weights (vision tower kept fp16) from a pre-quantized checkpoint. **CUDA-graph decoding**: a decode step is ~1,650 tiny kernels, so on Windows it is launch-bound; replaying one captured graph per token gives ~5× faster decoding with identical output. A custom **KIVI int4/int2 KV cache** (keys per-channel, values per-token, bit-packed, append-only, fp16 recent window) takes over automatically for long prompts, together with a cached system-prompt prefix. |
| **Infinite streams** | Bounded queues and buffers, event-driven keyframe gating, one VLM call in flight, and hierarchical memory (captions → 30 s segments → session). VRAM stays flat for hours. |
| **Motion understanding** | An IoU/centroid tracker with re-identification, plus kinematics normalised by body height for enter/exit, walking/running, jumps, falls, lying and getting up. These are fused with the VLM's own observations (`source = motion+vlm`); the sensor overrules VLM hallucinations such as "still lying on the floor" after the person got up. |
| **Temporal RAG** | Understands "at 1:05", "at 1 pm", "between…", "in the last 5 min", "first/last" and **event anchors** ("after the person fell"). Uses hybrid dense + BM25 retrieval with neighbour expansion and chronological evidence. Answers cite `[hh:mm:ss]` with keyframe thumbnails. |
| **Dashboard** | A live foveated/raw/acuity view, editable watch list, fovea sliders, per-person event-timeline lanes, chat with citations, a "tell me the story" button, a caption feed and live optimization telemetry. |

## Quick start (Windows, PowerShell)

1. Create the Python environment. Python 3.12 is recommended.

   ```powershell
   uv venv --python 3.12 .venv
   ```

2. Install PyTorch with CUDA.

   ```powershell
   uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```

3. Install the remaining dependencies.

   ```powershell
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```

4. Download the models into `./models` (about 5 GB). The downloader is resumable and uses parallel connections.

   ```powershell
   .venv\Scripts\python.exe scripts\download_models.py
   ```

   Then save a pre-quantized NF4 copy of Qwen (1.5 GB). Loading it avoids reading the 4 GB fp16 shards every start, which also fails on Windows machines with a small pagefile (`OSError 1455`).

   ```powershell
   .venv\Scripts\python.exe scripts\quantize_qwen.py
   ```

5. Install the frontend dependencies.

   ```powershell
   cd frontend; npm install; cd ..
   ```

6. Run the backend (:8000) and the dashboard (:5173), then open http://localhost:5173.

   ```powershell
   .\scripts\run_dev.ps1
   ```

### Headless / CLI

Analyse a file and print the event log, the story and answers:

```powershell
.venv\Scripts\python.exe scripts\analyze.py data\demo_story.mp4 -q "What happened after the person fell?"
```

Generate the scripted synthetic test video (enter → walk → 3 jumps → fall → get up → leave):

```powershell
.venv\Scripts\python.exe scripts\make_demo_video.py data\demo_story.mp4
```

Analyse a webcam for 2 minutes:

```powershell
.venv\Scripts\python.exe scripts\analyze.py --webcam 0 --seconds 120
```

### Tests and benchmarks

Run the unit tests (foveation, tracker, motion, events, KV quantization, time parsing, retrieval, story):

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

Benchmark the KV cache (fp16 vs KIVI int4/int2: size, speed, fidelity and max context on your GPU):

```powershell
.venv\Scripts\python.exe bench\bench_kv_cache.py --max-context
```

Benchmark end-to-end clip description (fp16 vs NF4, full-res vs foveated, ± prefix/KV cache):

```powershell
.venv\Scripts\python.exe bench\bench_vlm.py --video data\demo_story.mp4
```

Build `bench/report.md` and its charts from the results:

```powershell
.venv\Scripts\python.exe bench\make_report.py
```

## Configuration

Every setting in [backend/app/config.py](backend/app/config.py) can be overridden with an env var or `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `FOVEAL_VLM_MODEL_ID` | `Qwen/Qwen3-VL-2B-Instruct` | Any Qwen-VL checkpoint (e.g. `Qwen/Qwen3-VL-4B-Instruct`) |
| `FOVEAL_WEIGHT_QUANT` | `nf4` | `nf4`, `int8` or `none` |
| `FOVEAL_KV_QUANT` / `FOVEAL_KV_BITS` | `true` / `4` | KIVI KV cache, 4 or 2 bits |
| `FOVEAL_KV_RESIDUAL_LENGTH` | `128` | Most recent tokens kept in fp16 |
| `FOVEAL_KV_QUANT_MIN_TOKENS` | `2560` | Prompts at least this long use eager decoding with the KIVI cache |
| `FOVEAL_CUDA_GRAPH` / `FOVEAL_GRAPH_MAX_LEN` | `true` / `3072` | CUDA-graph decoding for prompts that fit the static cache |
| `FOVEAL_WATCH_LIST` | `["person"]` | Default Grounding DINO prompt |
| `FOVEAL_CLIP_FRAMES` | `4` | Keyframes per VLM call |
| `FOVEAL_HEARTBEAT_S` | `3.0` | Describe at least every N s while something is watched |
| `FOVEAL_LOAD_VLM` | `true` | `false` runs a mock VLM (UI work without a GPU) |

## Repository layout

```
backend/app/
  ingest/      video file + webcam sources (timestamps, bounded queues)
  perception/  Grounding DINO, tracker, foveation, keyframe gating
  vlm/         Qwen loader/engine, KIVI KV cache, prompts, GPU worker
  memory/      motion analysis, event builder, SQLite+Chroma store, hierarchy
  rag/         time parser, hybrid temporal retriever, QA, story
  pipeline/    session orchestrator
  api/         FastAPI REST + WebSocket
frontend/      React + Vite + Tailwind dashboard
bench/         benchmarks + report generator
tests/         pytest suite
docs/          ARCHITECTURE.md (diagrams, design rationale)
scripts/       model download, dev runner, headless analysis, demo video
```

> **Note:** transformers 5.x downloads "hub kernels" by default. FovealVLM disables this (`USE_HUB_KERNELS=NO`, `use_kernels=False`), because the downloaded kernels need Triton, which is unavailable on Windows.

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full design, diagrams and the reasoning behind every optimization, and **[bench/report.md](bench/report.md)** for measured results.
