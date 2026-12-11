"""Fast, resumable model downloader -> ./models/<org>__<name>/

Single connections to the HF CDN can be very slow on some networks; this splits every large file
into 8 MB ranges fetched by many parallel connections, retries failed ranges and resumes across
runs (progress kept in <file>.parts.json).

    python scripts/download_models.py            # all models
    python scripts/download_models.py qwen dino  # subset
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "dino": "IDEA-Research/grounding-dino-tiny",
    "embed": "BAAI/bge-small-en-v1.5",
    "qwen": "Qwen/Qwen3-VL-2B-Instruct",
}
SKIP_SUFFIX = (".bin", ".h5", ".onnx", ".ot", ".msgpack", ".md", ".gitattributes", ".png", ".jpg")
CHUNK = 8 * 2**20
WORKERS = int(os.environ.get("DL_WORKERS", "12"))
HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co")


def local_dir(repo: str) -> Path:
    return ROOT / "models" / repo.replace("/", "__")


def list_files(client: httpx.Client, repo: str) -> list[dict]:
    r = client.get(f"{HF}/api/models/{repo}/tree/main", params={"recursive": "true"}, timeout=60)
    r.raise_for_status()
    return [f for f in r.json() if f["type"] == "file" and not f["path"].endswith(SKIP_SUFFIX)
            and "onnx" not in f["path"] and "openvino" not in f["path"]]


def fetch_small(client: httpx.Client, repo: str, path: str, dest: Path) -> None:
    for attempt in range(6):
        try:
            r = client.get(f"{HF}/{repo}/resolve/main/{path}", follow_redirects=True, timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  retry {path}: {e}", flush=True)
            time.sleep(2 + attempt)
    raise RuntimeError(f"failed {path}")


def fetch_large(client: httpx.Client, repo: str, path: str, size: int, dest: Path) -> None:
    parts_file = dest.with_suffix(dest.suffix + ".parts.json")
    tmp = dest.with_suffix(dest.suffix + ".partial")
    n = (size + CHUNK - 1) // CHUNK
    done: set[int] = set(json.loads(parts_file.read_text())) if parts_file.exists() and tmp.exists() else set()
    if not tmp.exists() or tmp.stat().st_size != size:
        with open(tmp, "wb") as f:
            f.truncate(size)
        done = set()
    lock = threading.Lock()
    url = f"{HF}/{repo}/resolve/main/{path}"
    t0, got0 = time.time(), len(done) * CHUNK

    def get_chunk(i: int) -> int:
        start, end = i * CHUNK, min(size, (i + 1) * CHUNK) - 1
        for attempt in range(12):
            try:
                r = client.get(url, headers={"Range": f"bytes={start}-{end}"}, follow_redirects=True, timeout=45)
                if r.status_code not in (200, 206) or len(r.content) != end - start + 1:
                    raise RuntimeError(f"bad range response {r.status_code} len={len(r.content)}")
                with lock:
                    with open(tmp, "r+b") as f:
                        f.seek(start)
                        f.write(r.content)
                    done.add(i)
                    parts_file.write_text(json.dumps(sorted(done)))
                return i
            except Exception:  # noqa: BLE001
                time.sleep(min(10, 1 + attempt))
        raise RuntimeError(f"chunk {i} of {path} failed")

    todo = [i for i in range(n) if i not in done]
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(get_chunk, i) for i in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if k % 8 == 0 or k == len(futs):
                el = time.time() - t0
                mb = (len(done) * CHUNK - got0) / 2**20
                print(f"  {path}: {len(done)}/{n} chunks  {mb / max(el, 1e-3):.1f} MB/s", flush=True)
    tmp.replace(dest)
    parts_file.unlink(missing_ok=True)


def download(repo: str) -> Path:
    out = local_dir(repo)
    out.mkdir(parents=True, exist_ok=True)
    limits = httpx.Limits(max_connections=WORKERS + 4, max_keepalive_connections=WORKERS + 4)
    with httpx.Client(limits=limits, headers={"User-Agent": "foveal-vlm-downloader"}) as client:
        files = list_files(client, repo)
        for f in files:
            dest = out / f["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            size = int(f.get("lfs", {}).get("size") or f.get("size") or 0)
            if dest.exists() and dest.stat().st_size == size:
                continue
            print(f"[{repo}] {f['path']} ({size / 2**20:.1f} MB)", flush=True)
            if size > 4 * CHUNK:
                fetch_large(client, repo, f["path"], size, dest)
            else:
                fetch_small(client, repo, f["path"], dest)
    (out / ".complete").write_text(time.ctime())
    print(f"[ok] {repo} -> {out}", flush=True)
    return out


if __name__ == "__main__":
    for key in sys.argv[1:] or list(MODELS):
        download(MODELS.get(key, key))
