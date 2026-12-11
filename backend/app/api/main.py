"""FastAPI app: session control, live WebSocket stream, RAG query, timeline and story."""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import ROOT, get_settings
from ..ingest.sources import VideoFileSource, WebcamSource
from ..memory.store import ChromaIndex, HashEmbedder, MemoryStore, NumpyIndex, STEmbedder
from ..perception.foveation import FoveaParams
from ..pipeline.orchestrator import SessionManager, _mem_json
from ..rag.answer import QAEngine
from ..rag.story import StoryTeller
from ..vlm.gpu_worker import GPUWorker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("foveal")


class State:
    settings = get_settings()
    gpu: GPUWorker
    store: MemoryStore
    vlm = None
    detector = None
    manager: SessionManager
    qa: QAEngine
    story: StoryTeller
    system: dict = {}


S = State()


def _build() -> None:
    s = S.settings
    S.gpu = GPUWorker()
    cache = str(s.models_dir)
    try:
        emb = STEmbedder(s.resolve(s.embed_model_id), device="cpu", cache_dir=cache)
    except Exception as e:  # noqa: BLE001
        log.warning("sentence-transformers unavailable (%s) -> hashing embedder", e)
        emb = HashEmbedder()
    try:
        index = ChromaIndex(s.chroma_dir)
    except Exception as e:  # noqa: BLE001
        log.warning("chromadb unavailable (%s) -> in-memory numpy index", e)
        index = NumpyIndex()
    S.store = MemoryStore(s.db_path, emb, index)
    S.store.mark_interrupted()

    try:
        from ..perception.detector import GroundingDinoDetector

        S.detector = GroundingDinoDetector(s.resolve(s.detector_model_id), s.device, s.box_threshold, s.text_threshold, cache,
                                          s.detector_short_edge)
    except Exception as e:  # noqa: BLE001
        log.error("Grounding DINO failed to load: %s", e)
        S.detector = None

    if s.load_vlm:
        from ..vlm.engine import QwenVLM

        S.vlm = QwenVLM(s, S.gpu)
    else:
        from ..vlm.engine import MockVLM

        S.vlm = MockVLM(S.gpu)
    S.manager = SessionManager(s, S.store, S.vlm, S.detector, S.gpu)
    S.qa = QAEngine(S.store, S.vlm, s.rag_top_k, s.answer_max_new_tokens)
    S.story = StoryTeller(S.store, S.vlm, max_new_tokens=s.story_max_new_tokens)
    S.system = {"vlm": getattr(S.vlm, "describe_model", lambda: {})(), "detector": s.detector_model_id
                if S.detector else None, "embedder": s.embed_model_id if isinstance(emb, STEmbedder) else "hash",
                "vector_index": type(index).__name__}


@asynccontextmanager
async def lifespan(app: FastAPI):
    await run_in_threadpool(_build)
    yield
    S.manager.stop_all()
    S.gpu.stop()


app = FastAPI(title="FovealVLM", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/thumbs", StaticFiles(directory=str(S.settings.thumbs_dir)), name="thumbs")


# --------------------------------------------------------------------------- models
class WebcamReq(BaseModel):
    index: int = 0
    watch_list: list[str] | None = None
    fovea: dict | None = None


class QueryReq(BaseModel):
    session_id: str
    question: str


class ConfigReq(BaseModel):
    watch_list: list[str] | None = None
    fovea: dict | None = None


def _fovea(d: dict | None) -> FoveaParams:
    s = S.settings
    p = FoveaParams(s.fovea_pad, s.parafovea_px, s.pixelate_factor, s.periphery_jpeg_q, s.parafovea_blur, s.max_crops)
    for k, v in (d or {}).items():
        if hasattr(p, k):
            setattr(p, k, type(getattr(p, k))(v))
    return p


# --------------------------------------------------------------------------- routes
@app.get("/api/system")
def system():
    import torch

    gpu = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu = {"name": p.name, "total_mb": round(p.total_memory / 2**20), "used_mb":
               round(torch.cuda.memory_allocated() / 2**20), "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
    s = S.settings
    return {**S.system, "gpu": gpu, "defaults": {"watch_list": s.watch_list, "fovea": _fovea(None).__dict__,
                                                 "kv_bits": s.kv_bits if s.kv_quant else 16,
                                                 "weight_quant": s.weight_quant}}


@app.get("/api/sessions")
def list_sessions():
    out = []
    for row in S.store.sessions():
        live = S.manager.get(row["id"])
        row["live"] = live is not None and live.status == "running"
        if live:
            row["status"] = live.status
        out.append(row)
    return out


@app.post("/api/sessions/upload")
async def upload(file: UploadFile = File(...), watch_list: str = Form("[\"person\"]"), fovea: str = Form("{}"),
                 start_wall: float | None = Form(None), loop: bool = Form(False)):
    dest = S.settings.uploads_dir / f"{int(time.time())}_{Path(file.filename or 'video.mp4').name}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        src = VideoFileSource(str(dest), S.settings.process_fps, start_wall or time.time(), loop=loop)
    except FileNotFoundError as e:
        raise HTTPException(400, str(e)) from e
    sess = S.manager.create(src, json.loads(watch_list), _fovea(json.loads(fovea)), file.filename or dest.name)
    return sess.info()


@app.post("/api/sessions/path")
def from_path(path: str, watch_list: list[str] | None = None, loop: bool = False):
    """Start a session from a video already on disk (handy for benchmarks / scripts)."""
    src = VideoFileSource(path, S.settings.process_fps, time.time(), loop=loop)
    sess = S.manager.create(src, watch_list or S.settings.watch_list, _fovea(None), Path(path).name)
    return sess.info()


@app.post("/api/sessions/webcam")
def webcam(req: WebcamReq):
    src = WebcamSource(req.index, S.settings.process_fps)
    sess = S.manager.create(src, req.watch_list or S.settings.watch_list, _fovea(req.fovea), f"webcam {req.index}")
    return sess.info()


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    live = S.manager.get(sid)
    if live:
        return {**live.info(), "metrics": live.metrics_dict()}
    row = S.store.session(sid)
    if not row:
        raise HTTPException(404, "unknown session")
    return row


@app.patch("/api/sessions/{sid}/config")
def configure(sid: str, req: ConfigReq):
    live = S.manager.get(sid)
    if not live:
        raise HTTPException(404, "session not running")
    if req.watch_list is not None:
        live.watch_list = [w for w in req.watch_list if w.strip()]
    if req.fovea:
        live.fovea = _fovea({**live.fovea.__dict__, **req.fovea})
    return live.info()


@app.delete("/api/sessions/{sid}")
def stop_session(sid: str, purge: bool = False):
    live = S.manager.get(sid)
    if live:
        live.stop()
    if purge:
        S.store.delete_session(sid)
        S.manager.sessions.pop(sid, None)
    return {"ok": True}


@app.get("/api/sessions/{sid}/memories")
def memories(sid: str, level: str | None = None, limit: int = 200):
    levels = [level] if level else None
    return [_mem_json(m) for m in S.store.list(sid, levels, limit=limit, desc=True)][::-1]


@app.get("/api/sessions/{sid}/timeline")
def timeline(sid: str):
    from ..rag.story import _timeline

    return _timeline(S.store.list(sid, ["event"]))


@app.get("/api/sessions/{sid}/story")
async def story(sid: str):
    st = await run_in_threadpool(S.story.tell, sid)
    return {"narrative": st.narrative, "timeline": st.timeline, "n_events": st.n_events}


@app.get("/api/sessions/{sid}/metrics")
def metrics(sid: str):
    live = S.manager.get(sid)
    if not live:
        raise HTTPException(404, "session not running")
    return live.metrics_dict()


@app.post("/api/query")
async def query(req: QueryReq):
    row = S.store.session(req.session_id)
    start_wall = row["start_wall"] if row else None
    t0 = time.perf_counter()
    ans = await run_in_threadpool(S.qa.ask, req.question, req.session_id, start_wall)
    return {"answer": ans.answer, "citations": ans.citations, "evidence": ans.evidence, "plan": ans.plan,
            "latency_ms": round((time.perf_counter() - t0) * 1000)}


@app.websocket("/ws/{sid}")
async def ws(websocket: WebSocket, sid: str):
    await websocket.accept()
    sess = S.manager.get(sid)
    if not sess:
        await websocket.send_json({"type": "status", "status": "not_running"})
        await websocket.close()
        return
    q = sess.subscribe()
    view = {"mode": "foveated"}
    last_seq = -1

    async def reader():
        try:
            while True:
                msg = await websocket.receive_json()
                if msg.get("view") in ("foveated", "raw", "acuity"):
                    view["mode"] = msg["view"]
        except Exception:  # noqa: BLE001
            pass

    rtask = asyncio.create_task(reader())
    try:
        await websocket.send_json({"type": "hello", "session": sess.info(), "metrics": sess.metrics_dict()})
        last_metrics = 0.0
        while True:
            drained = 0
            while drained < 50:
                try:
                    msg = q.get_nowait()
                except queue.Empty:
                    break
                drained += 1
                await websocket.send_json(msg)
            if sess.latest_seq != last_seq and sess.latest:
                last_seq = sess.latest_seq
                img = sess.latest.get(view["mode"]) or sess.latest.get("foveated")
                if img:
                    await websocket.send_bytes(img)
            now = time.time()
            if now - last_metrics > 1.0:
                last_metrics = now
                await websocket.send_json({"type": "metrics", "metrics": sess.metrics_dict(), "status": sess.status})
            if rtask.done():
                break
            await asyncio.sleep(0.03)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        sess.unsubscribe(q)
        rtask.cancel()


# --------------------------------------------------------------------------- frontend (built)
_dist = ROOT / "frontend" / "dist"
if _dist.exists():
    app.mount("/assets", StaticFiles(directory=str(_dist / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        f = _dist / full_path
        return FileResponse(f if f.is_file() else _dist / "index.html")
