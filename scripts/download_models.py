# -*- coding: utf-8 -*-
"""下载 faster-whisper 模型到本地 models/ 目录。

数据源：ModelScope（仓库名与 HuggingFace 上同名，仓库自带每个文件的 sha256 便于校验）。
  - 实测 hf-mirror 在连续下载约 2.7GB 后会限速到几 KB/s，而 ModelScope 稳定可用；
  - hf-mirror 的 API 在连续请求时也容易 429，所以主数据源改为 ModelScope。

实现说明：
- 经实测，Python requests 走镜像跳转后的 CDN 单连接只有 ~120 KB/s，
  而系统自带的 curl.exe 单连接可达 1~2+ MB/s 且多连接并行可叠加，因此分块下载用 curl.exe；
- 大文件按 16MB 分块并行（默认 8 并发）Range 下载，每块失败自动重试；
- 已完成的块记录在 model.bin.done 中，中断后重跑脚本可续传；
- 下载完成后按 sha256 校验完整性，不一致则删除并报错。
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

MODELSCOPE_BASE = "https://modelscope.cn"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CURL = "curl.exe"

# local_dir_name -> ModelScope / HuggingFace 上的 repo id（两边同名）
REPOS = {
    "faster-whisper-large-v3": "Systran/faster-whisper-large-v3",
    "faster-whisper-large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "faster-whisper-small": "Systran/faster-whisper-small",
}

SKIP_FILES = {".gitattributes", "README.md", "configuration.json"}

CHUNK = 16 * 1024 * 1024
WORKERS = int(os.environ.get("VOICE_DL_WORKERS", "8"))
RETRIES = 6
UA = "voice-transcriber-downloader/1.0"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def list_repo_files(repo: str) -> list[dict]:
    """返回 [{path, size, sha256}]（来自 ModelScope 文件接口）。"""
    url = f"{MODELSCOPE_BASE}/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
    last = None
    for attempt in range(6):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": UA})
            if r.status_code == 200:
                files = r.json()["Data"]["Files"]
                out = []
                for f in files:
                    if f.get("Type") == "tree":
                        continue
                    out.append({"path": f["Path"], "size": int(f["Size"]), "sha256": (f.get("Sha256") or "").lower()})
                return out
            last = RuntimeError(f"status={r.status_code}")
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"list_repo_files({repo}) failed: {last}")


def resolve_url(repo: str, path: str) -> str:
    return f"{MODELSCOPE_BASE}/models/{repo}/resolve/master/{path}"


def curl_download(url: str, dst: Path, byte_range: str | None = None) -> None:
    cmd = [CURL, "-L", "-s", "-S", "--fail", "--connect-timeout", "15", "--max-time", "300", "-o", str(dst)]
    if byte_range:
        cmd += ["-r", byte_range]
    cmd.append(url)
    subprocess.run(cmd, check=True)


def fetch_range(url: str, start: int, end: int) -> bytes:
    last_err = None
    with tempfile.NamedTemporaryFile(delete=False, suffix=".chunk") as tf:
        tmp = Path(tf.name)
    try:
        for attempt in range(RETRIES):
            try:
                curl_download(url, tmp, f"{start}-{end}")
                data = tmp.read_bytes()
                if len(data) == end - start + 1:
                    return data
                last_err = RuntimeError(f"short read {len(data)} != {end - start + 1}")
            except Exception as e:  # noqa: BLE001
                last_err = e
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"range {start}-{end} failed after {RETRIES} retries: {last_err}")
    finally:
        tmp.unlink(missing_ok=True)


def download_small(url: str, dst: Path, size: int) -> None:
    for attempt in range(RETRIES):
        try:
            curl_download(url, dst)
            if dst.stat().st_size == size:
                return
        except Exception as e:  # noqa: BLE001
            log(f"  small file retry {attempt + 1}: {e}")
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to download {url}")


def download_big(url: str, dst: Path, size: int) -> None:
    part = dst.with_suffix(dst.suffix + ".part")
    done_marker = dst.with_suffix(dst.suffix + ".done")
    total_chunks = (size + CHUNK - 1) // CHUNK
    done: set[int] = set()
    if part.exists() and done_marker.exists() and part.stat().st_size == size:
        try:
            done = {int(x) for x in done_marker.read_text().split() if x.strip()}
        except ValueError:
            done = set()
    if not part.exists() or part.stat().st_size != size:
        with open(part, "wb") as f:
            f.truncate(size)
        done = set()

    todo = [i for i in range(total_chunks) if i not in done]
    log(f"  {dst.name}: {size / 1024 / 1024:.1f} MB, chunks {len(done)}/{total_chunks} already done, {len(todo)} to go")

    if todo:
        t0 = time.time()
        got = 0
        f = open(part, "r+b")
        try:
            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                futs = {}
                for i in todo:
                    s = i * CHUNK
                    e = min(size - 1, s + CHUNK - 1)
                    futs[ex.submit(fetch_range, url, s, e)] = (i, s)
                for fut in as_completed(futs):
                    i, s = futs[fut]
                    data = fut.result()
                    f.seek(s)
                    f.write(data)
                    f.flush()
                    done.add(i)
                    got += len(data)
                    done_marker.write_text(" ".join(map(str, sorted(done))))
                    if len(done) % 8 == 0 or len(done) == total_chunks:
                        el = time.time() - t0
                        log(f"  {dst.name}: {len(done)}/{total_chunks} chunks, {got / 1024 / 1024 / max(el, 0.1):.1f} MB/s")
        finally:
            f.close()

    part.replace(dst)
    done_marker.unlink(missing_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main(only: list[str] | None = None) -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    names = only or list(REPOS)
    for local_name in names:
        repo = REPOS[local_name]
        target_dir = MODELS_DIR / local_name
        target_dir.mkdir(parents=True, exist_ok=True)
        log(f"=== {repo} -> {target_dir}")
        for item in list_repo_files(repo):
            rel = item["path"]
            if rel in SKIP_FILES or rel.startswith("."):
                continue
            size = item["size"]
            expect = item["sha256"]
            dst = target_dir / rel
            if dst.exists() and dst.stat().st_size == size:
                if expect and sha256_file(dst) != expect:
                    log(f"  {rel} exists but sha256 mismatch, re-downloading")
                    dst.unlink()
                else:
                    log(f"  skip {rel} (exists, verified)")
                    continue
            url = resolve_url(repo, rel)
            if size > 8 * 1024 * 1024:
                download_big(url, dst, size)
            else:
                download_small(url, dst, size)
            if expect:
                got = sha256_file(dst)
                if got != expect:
                    log(f"  SHA256 MISMATCH for {rel}: {got} != {expect}; deleting")
                    dst.unlink(missing_ok=True)
                    return 1
                log(f"  ok {rel} ({size} bytes) sha256 verified")
            else:
                log(f"  ok {rel} ({size} bytes)")
    log("ALL MODELS DOWNLOADED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or None))