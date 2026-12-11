# FovealVLM: architecture

FovealVLM watches an **unbounded** video stream (an uploaded file or a webcam) and works in five stages:

1. **Grounding DINO** finds the objects the user asked to watch.
2. **Foveation** keeps those regions sharp and degrades everything else.
3. A locally-run, **optimized Qwen3-VL-2B** writes dense, timestamped descriptions.
4. Those descriptions, fused with tracker-derived motion events, go into a **temporal memory** (SQLite + vector index).
5. A **temporal RAG** answers questions and tells the whole story with timestamps.

Everything runs locally on a 6 GB laptop GPU (RTX 4050).

---

## 1. System overview

```mermaid
flowchart LR
    subgraph Ingest
        F[Video file<br/>analysis mode] --> S((FrameSource))
        W[Webcam<br/>live mode, drop-oldest] --> S
    end
    subgraph Perception["Perception (every frame, ~10 fps)"]
        S --> D[Grounding DINO-tiny<br/>every N frames]
        D --> T[IoU + velocity tracker<br/>stable track IDs]
        S --> T
        T --> M[Motion analyser<br/>enter/exit/jump/fall]
        T --> FV[Foveation<br/>fovea / parafovea / periphery]
        FV --> G[Keyframe gate<br/>events, scene change, heartbeat]
    end
    subgraph GPU["Single GPU worker (priority queue)"]
        G -->|clip of K keyframes + crops| Q[Qwen3-VL-2B NF4<br/>CUDA-graph decode<br/>KIVI int4 KV for long prompts]
        CH[RAG answer / story / summaries] --> Q
    end
    subgraph Memory["Temporal memory"]
        Q -->|JSON description| EB[Event builder<br/>merge + fuse]
        M --> EB
        EB --> SQL[(SQLite<br/>ordered event log)]
        EB --> VEC[(ChromaDB<br/>bge-small vectors)]
        SQL --> H[Hierarchy<br/>30 s segments → session]
        H --> SQL
        H -.rolling summary.-> Q
    end
    subgraph RAG
        UQ[User question] --> TP[Time parser]
        TP --> R[Hybrid retriever<br/>dense + BM25 + time + anchors]
        SQL --> R
        VEC --> R
        R --> CH
    end
    Q --> API[FastAPI + WebSocket] --> UI[React dashboard]
    SQL --> API
```

## 2. Data flow for one clip

```mermaid
sequenceDiagram
    participant Src as FrameSource
    participant P as Perception loop
    participant Gate as KeyframeGate
    participant GPU as GPUWorker
    participant VLM as Qwen3-VL
    participant EB as EventBuilder
    participant DB as SQLite + Chroma
    participant UI as Dashboard (WS)

    Src->>P: Frame(image, pts, wall_clock)
    P->>P: DINO (every 3rd frame) → tracker → motion
    P-->>EB: motion events (enter, fall, ...)
    P->>P: foveate(frame, tracks)
    P-->>UI: foveated JPEG + tracks (8 fps)
    P->>Gate: push(foveated frame, reasons)
    Gate-->>P: fire? (event / scene change / heartbeat)
    P->>GPU: submit describe(clip) [priority 3]
    GPU->>VLM: prefill K frames + crops, CUDA-graph decode
    VLM-->>GPU: JSON {summary, entities[action], notable_change}
    GPU->>EB: add_description
    EB->>DB: caption + merged/fused events
    EB-->>UI: caption / event messages
    Note over P,GPU: file mode: perception of the next clip overlaps this VLM call;<br/>the next fire waits for it (back-pressure, nothing skipped)
```

## 3. Modules

| Area | File | What it does |
|---|---|---|
| Config | `backend/app/config.py` | Every knob is an env var (`FOVEAL_*`). Model IDs resolve to local copies in `models/`. |
| Ingest | `ingest/sources.py` | `VideoFileSource` uses the media clock (PTS) plus a wall-clock start, with no drops and an optional loop. `WebcamSource` runs a reader thread with a 2-slot drop-oldest queue, so latency stays flat forever. |
| Detection | `perception/detector.py` | Grounding DINO-tiny in fp16. The watch list becomes the prompt `"person . dog ."`. Frames are resized to a 544 px short edge before the processor (its default upsamples to 800×1333): about 132 ms instead of 250 ms, and fewer false positives. |
| Tracking | `perception/tracker.py` | Greedy IoU association with a centroid-distance fallback, constant-velocity coasting between detections, a 3 s graveyard that re-identifies a briefly lost person under the same ID, and confirmation only after a mean detection score ≥ 0.5 (kills one-off false positives). Keeps a bounded trajectory per track. |
| Foveation | `perception/foveation.py` | Three acuity levels (sharp, Gaussian blur, pixelated + JPEG q30), blended with a distance-transform alpha so there are no seams. Blending runs only inside the ROI around the boxes (about 38 ms instead of 126 ms per 720p frame). Also emits sharp ROI crops and an acuity heat-map. |
| Gating | `perception/keyframes.py` | Fires the VLM on tracker events, motion spikes, scene change (32×18 frame diff) or a heartbeat. Picks K evenly spaced keyframes. |
| VLM | `vlm/engine.py`, `vlm/fast_decode.py` | Qwen3-VL-2B with NF4 weights (vision tower kept fp16, loaded from a pre-quantized checkpoint), SDPA, greedy decoding. Short prompts decode through a captured **CUDA graph**; long prompts use eager decoding with the KIVI cache and a prefix cache. |
| KV cache | `vlm/kv_cache.py`, `vlm/kv_quant.py` | KIVI int4/int2: keys per-channel, values per-token, bit-packed, append-only, fp16 residual window. |
| Prompting | `vlm/describer.py` | Timestamped frames, sharp crops, tracker IDs, motion state and a rolling summary go in. A strict JSON schema comes out, with a tolerant parser. |
| GPU scheduling | `vlm/gpu_worker.py` | One thread owns the GPU. Priorities: chat 0, story 1, summaries 2, descriptions 3. |
| Motion | `memory/motion.py` | Kinematics normalised by body height. Detects jumps (centroid up-and-down) and falls (aspect-ratio flip plus a drop). |
| Events | `memory/event_builder.py` | Merges repeated actions into one long event and fuses motion with VLM events (`source=both`, confidence boosted). The motion sensor is the authority for kinematics: VLM "fell/lying" claims about a person the tracker sees upright are dropped, unconfirmed VLM jumps and falls are stored as plain actions, back-references ("walking *after the fall*") and no-op changes are ignored. |
| Storage | `memory/store.py` | SQLite holds the authoritative, time-indexed log. ChromaDB holds vectors of timestamp-and-context-prefixed text. |
| Hierarchy | `memory/hierarchy.py` | Captions roll up into 30 s segments, which roll up into a session summary. This bounds both the RAG context and the VLM's rolling context. |
| RAG | `rag/time_parser.py` | Parses "at 1:05", "1 pm", "between…", "after X", "after the person fell" (anchor), "last 5 min", "first/last" and chronology cues. |
| | `rag/retriever.py` | Applies the time window, runs dense and BM25 search fused with RRF, adds **every** event of a type the question names ("how many times did she jump?"), expands with ±1 neighbouring events, and sorts chronologically. |
| | `rag/answer.py` | Grounded answers that must cite `[hh:mm:ss]`. Exact per-type counts from the log are given to the model (a 2B model miscounts otherwise). Citations link back to keyframe thumbnails. |
| | `rag/story.py` | A deterministic timeline (exact timestamps) plus a map-reduce narrative (Summary paragraph + merged Timeline bullets). |
| Serving | `pipeline/orchestrator.py`, `api/main.py` | Session lifecycle, pub/sub, REST and WebSocket. |
| UI | `frontend/src` | Live view (foveated, raw or acuity), editable watch list, fovea sliders, event-timeline lanes, chat with citations, story, caption feed and optimization telemetry. |

## 4. Why each optimization

### 4.1 Foveation (token budget)
Qwen3-VL turns each 32×32-pixel patch into one visual token. A 1280×720 frame costs about **920 tokens**, so 4 frames plus crops is about 3,700 tokens per clip. FovealVLM does three things:
- It sends the whole frame at a small pixel budget (`256·28·28` px, **about 196 tokens**). The degraded periphery loses nothing at that resolution.
- It adds up to 2 **sharp crops** of the watched objects (about 150 tokens each).
- It tells the model which IDs are in which crop.

That is roughly **4–5× fewer visual tokens per clip**, and the detail is kept exactly where the user asked for it. Fewer tokens means proportionally faster prefill, which dominates VLM latency.

### 4.2 NF4 weights
Weights shrink from about 4.2 GB (fp16) to about 1.6 GB. This is what lets DINO, Qwen, the embedder *and* a long KV cache share 6 GB. The vision encoder stays fp16, because quantizing it hurts fine visual detail far more than quantizing the LLM.

### 4.3 KIVI quantized KV cache
Qwen3-VL-2B has 28 layers × 8 KV heads × 128 dims, so **one token of KV costs 112 KB in fp16**.
- int4 with group 64 stores 0.5 B/elem plus 4 B of scale and zero per 64 elements. That is **about 3.5× smaller**; int2 is **about 6×**.
- Keys are quantized **per-channel** because key caches have outlier channels; values are quantized **per-token**. This is the KIVI finding, and `tests/test_kv_cache.py::test_per_channel_keys_handle_outlier_channels` checks it.
- The most recent 128 tokens stay fp16, which is where attention mass concentrates.
- It is append-only: the built-in transformers `QuantizedLayer` re-quantizes the whole history on every flush (O(T) work and compounding error), while ours quantizes each token exactly once.
- What it buys:
  - long RAG and story prompts over hours of events fit in VRAM;
  - the max-context benchmark shows how far each format goes on this GPU.

### 4.4 Prefix (attention-sink) cache
The roughly 330-token system prompt is identical for every clip. Its KV is computed once, and each call `clone()`s it and only prefills the new tokens. Transformers 5.x recomputes Qwen's 3-D M-RoPE positions over the full sequence when new vision tokens follow a cached prefix, so this is exact.

### 4.5 Infinite streaming
No state grows without bound. Each bounded piece and what bounds it:

| State | Bound |
|---|---|
| Webcam queue | 2 frames, drop-oldest |
| Keyframe buffer | 6 s |
| Track history | 300 points |
| VLM context | system prompt + rolling summary (≤900 chars) + K frames |
| KV cache per call | discarded after the call |
| Long-term memory | lives on disk (SQLite/Chroma), summarised hierarchically |
| Live sources | at most one VLM call in flight; the gate buffers while the GPU is busy |

## 5. Temporal memory model

```mermaid
erDiagram
    SESSION ||--o{ MEMORY : has
    SESSION { text id  text kind  real start_wall  text watch_list }
    MEMORY {
        int id
        text level "caption | event | segment | session"
        text type "enter exit jump fall action change scene summary"
        real t_start "seconds since stream start"
        real t_end
        real wall_start "unix time"
        text tracks "person_1, ..."
        real confidence
        text source "vlm | motion | both | summary"
        text thumb "keyframe jpeg"
    }
```

- **Motion is encoded three ways:**
  - Events have spans (`t_start → t_end`).
  - Each embedded text carries its predecessor ("…(after: person_1 entered)").
  - The retriever expands every hit with its neighbouring events.
- **Time questions never rely on embeddings.** The parser turns them into SQL time windows. Wall-clock questions ("at 1:05 pm") are resolved against the session's `start_wall`.

## 6. RAG query example

The question is *"What happened after the person fell?"*

1. The time parser sets `anchor_dir=after` and `anchor_text="person fell"`.
2. A hybrid search for the anchor finds `event/fall [00:10:00] person_1 appears to have fallen down — VLM confirms: falls to the floor`.
3. The window becomes `t_from = 600 s`.
4. Hybrid search runs inside that window, plus the full event log of the window (because it is a chronology question).
5. Neighbours are expanded and everything is sorted by time.
6. Qwen (text-only, same weights) answers, citing `[00:10:00]`, `[00:10:40]`, ….
7. The UI renders the citations as clickable thumbnails.

## 7. Running

See the [README](../README.md).
