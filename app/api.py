"""FastAPI 后端：上传创建任务、查询进度、取消/恢复、下载字幕。

启动：python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
文档：http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import tempfile
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from . import __version__
from .audio import SUPPORTED_EXTS
from .config import get_settings
from .jobs import CANCELLED, COMPLETED, FAILED, QUEUED, RUNNING, JobStore
from .preprocess import denoise_available, vocal_separation_available
from .transcriber import ModelManager
from .translate import OllamaTranslator
from .utils import safe_stem
from .worker import JobQueue

logger = logging.getLogger("voice.api")

_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}_[0-9a-f]{8}$")
_DOWNLOAD_KINDS = ("source_srt", "bilingual_srt", "bilingual_vtt", "en_srt", "txt", "zip")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    store = JobStore(settings)
    manager = ModelManager(settings)
    jq = JobQueue(store, manager, max_workers=settings.workers)
    jq.start()
    # 服务重启后：把上次没跑完（queued/running）的任务重新入队，自动从 checkpoint 续传
    for job in store.recover_interrupted():
        jq.submit(job["id"])
    app.state.settings = settings
    app.state.store = store
    app.state.manager = manager
    app.state.queue = jq
    yield


app = FastAPI(title="离线语音转写与字幕生成 API", version=__version__, lifespan=lifespan)


# ============================================================ 工具函数
def _store() -> JobStore:
    return app.state.store


def _load_or_404(job_id: str) -> dict:
    if not _JOB_ID_RE.match(job_id or ""):
        raise HTTPException(status_code=404, detail="任务不存在")
    try:
        return app.state.store.load(job_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="任务不存在")


def _summary(job: dict) -> dict:
    """列表接口用：去掉体积较大的 result 字段，只保留精简 stats（RTF/段数等）。"""
    out = {k: v for k, v in job.items() if k != "result"}
    res = job.get("result") or {}
    out["stats"] = res.get("stats")
    return out


def _build_params(
    model: Optional[str],
    language: str,
    translate: bool,
    beam_size: Optional[int],
    hotwords: str = "",
    denoise: bool = False,
    vocal_separation: bool = False,
) -> dict:
    settings = app.state.settings
    names = [m["name"] for m in app.state.manager.available_models()]
    model_name = model or settings.default_model
    if model_name not in names:
        raise HTTPException(status_code=400, detail=f"模型不存在: {model_name}，可选: {names}")
    language = (language or "auto").strip()
    if not re.match(r"^(auto|[a-z]{2,3}(-[A-Za-z]{2,4})?)$", language):
        raise HTTPException(status_code=400, detail=f"非法语言参数: {language}")
    hotwords = (hotwords or "").strip()
    if len(hotwords) > 300:
        raise HTTPException(status_code=400, detail="术语提示过长（最多 300 字符），请只填写少量专有名词/术语")
    pre_opts = {"denoise": bool(denoise), "vocal_separation": bool(vocal_separation)}
    if pre_opts["denoise"] and not denoise_available():
        raise HTTPException(status_code=400, detail="降噪依赖未安装，请先执行: pip install noisereduce")
    if pre_opts["vocal_separation"] and not vocal_separation_available():
        raise HTTPException(status_code=400, detail="人声分离依赖未安装，请先执行: pip install demucs torch")
    if translate and not OllamaTranslator(settings.translate).is_available():
        # 提前拒绝，避免转写完成后在翻译阶段才失败
        raise HTTPException(
            status_code=400,
            detail=f"翻译模型不可用（Ollama 未运行或未安装 {settings.translate.model}），"
                   f"请关闭翻译（translate=false）或先启动 Ollama 并安装该模型",
        )
    return {
        "model": model_name,
        "language": language,
        "translate": bool(translate),
        "beam_size": int(beam_size or settings.beam_size),
        "vad": settings.vad.to_dict(),
        "translate_model": settings.translate.model if translate else None,
        "hotwords": hotwords,
        "preprocess": pre_opts,
    }


def _zip_jobs(jobs: list[dict]) -> bytes:
    """把若干已完成任务的输出文件打包成 zip 字节流。"""
    store = _store()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for job in jobs:
            stem = safe_stem(Path(job["filename"]).stem)
            folder = f"{stem}_{job['id'][:8]}"
            for rel in (job.get("outputs") or {}).values():
                p = store.outputs_dir / rel
                if p.exists():
                    zf.write(p, arcname=f"{folder}/{p.name}")
    return buf.getvalue()


# ============================================================ 基础信息
@app.get("/api/health")
def health():
    settings = app.state.settings
    manager = app.state.manager
    device, compute_type = manager.resolve_device()
    translator = OllamaTranslator(settings.translate)
    ollama_models = translator.list_models()  # 只请求一次 /api/tags：Ollama 未启动时 Windows 每次拒连约 2s
    return {
        "status": "ok",
        "version": __version__,
        "device": device,
        "compute_type": compute_type,
        "default_model": settings.default_model,
        "models": [m["name"] for m in manager.available_models()],
        "preprocess": {
            "denoise": {"available": denoise_available()},
            "vocal_separation": {"available": vocal_separation_available()},
        },
        "translation": {
            "provider": "ollama",
            "host": settings.translate.ollama_host,
            "model": settings.translate.model,
            "available": translator.is_available(ollama_models),
            "installed_models": ollama_models,
        },
    }


@app.get("/api/models")
def list_models():
    return {"models": app.state.manager.available_models()}


# ============================================================ 任务管理
@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    language: str = Form("auto"),
    translate: bool = Form(True),
    beam_size: Optional[int] = Form(None),
    hotwords: str = Form(""),
    denoise: bool = Form(False),
    vocal_separation: bool = Form(False),
):
    """上传一个音频文件创建任务。

    - 同一文件 + 同一参数重复上传：命中已有任务；若上次是 failed/cancelled 会自动重新入队续传；
    - 文件先流式写入 jobs 目录下的临时文件并同步计算 sha256（大文件不占内存）；
    - hotwords 可选术语提示；denoise / vocal_separation 可选音频预处理（默认关闭）。
    """
    store = _store()
    filename = Path(file.filename or "audio").name  # 防止路径穿越，只取文件名
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTS:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {suffix or '（无扩展名）'}，支持: {' '.join(sorted(SUPPORTED_EXTS))}",
        )
    params = _build_params(model, language, translate, beam_size, hotwords, denoise, vocal_separation)

    fd, tmp_name = tempfile.mkstemp(prefix="upload_", suffix=".upload" + suffix, dir=str(store.jobs_dir))
    os.close(fd)  # 立刻关闭句柄，否则 Windows 上后续 move/unlink 会报“文件被占用”
    tmp_path = Path(tmp_name)
    hasher = hashlib.sha256()
    size = 0
    try:
        with open(tmp_path, "wb") as out:
            while True:
                block = await file.read(1024 * 1024)
                if not block:
                    break
                hasher.update(block)
                size += len(block)
                out.write(block)
    except Exception as e:  # noqa: BLE001
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"保存上传文件失败: {e}")
    finally:
        await file.close()

    if size == 0:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="上传文件为空")

    job, created = store.create_or_get(tmp_path, filename, hasher.hexdigest(), params, size)
    tmp_path.unlink(missing_ok=True)

    resumed = False
    if created:
        app.state.queue.submit(job["id"])
    elif job["status"] in (FAILED, CANCELLED):
        job["status"] = QUEUED
        job["stage"] = QUEUED
        job["error"] = None
        store.save(job)
        app.state.queue.submit(job["id"])
        resumed = True
    return {"created": created, "resumed": resumed, "job": _summary(job)}


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": [_summary(j) for j in _store().list_jobs()]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _load_or_404(job_id)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    store = _store()
    job = _load_or_404(job_id)
    if job["status"] == COMPLETED:
        raise HTTPException(status_code=400, detail="任务已完成，无法取消")
    app.state.queue.cancel(job_id)
    if job["status"] == QUEUED:
        # 还在排队：直接标记取消，worker 之后取到也会跳过
        job["status"] = CANCELLED
        job["stage"] = CANCELLED
        store.save(job)
    return _summary(store.load(job_id))


@app.post("/api/jobs/{job_id}/resume")
def resume_job(job_id: str):
    store = _store()
    job = _load_or_404(job_id)
    if job["status"] == COMPLETED:
        return _summary(job)
    # 仅终态（failed / cancelled）需要重新入队；queued / running 说明任务已在排队或执行中，
    # 直接返回当前状态，避免同一任务被重复 submit / 并发执行。
    if job["status"] in (FAILED, CANCELLED):
        job["status"] = QUEUED
        job["stage"] = QUEUED
        job["error"] = None
        store.save(job)
        app.state.queue.submit(job_id)
    return _summary(store.load(job_id))


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job = _load_or_404(job_id)
    if job["status"] == RUNNING:
        raise HTTPException(status_code=409, detail="任务正在运行，请先取消，等待停止后再删除")
    app.state.queue.cancel(job_id)
    try:
        _store().delete(job_id)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    return {"deleted": job_id}


# ============================================================ 结果与下载
@app.get("/api/jobs/{job_id}/result")
def get_result(job_id: str):
    job = _load_or_404(job_id)
    if job.get("result") is None:
        raise HTTPException(status_code=404, detail="任务尚未完成，暂无结果")
    return job["result"]


@app.get("/api/jobs/{job_id}/download/{kind}")
def download(job_id: str, kind: str):
    if kind not in _DOWNLOAD_KINDS:
        raise HTTPException(status_code=400, detail=f"不支持的下载类型: {kind}")
    job = _load_or_404(job_id)
    store = _store()
    if kind == "zip":
        data = _zip_jobs([job])
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{job_id}.zip"'},
        )
    rel = (job.get("outputs") or {}).get(kind)
    if not rel:
        raise HTTPException(status_code=404, detail=f"输出文件不存在: {kind}")
    path = store.outputs_dir / rel
    if not path.exists():
        raise HTTPException(status_code=404, detail="输出文件已被删除")
    return FileResponse(str(path), filename=path.name, media_type="application/octet-stream")


@app.get("/api/download_zip")
def download_zip(ids: str = ""):
    """批量打包下载。ids 为逗号分隔的 job_id；不传则打包全部已完成任务。"""
    store = _store()
    if ids.strip():
        jobs = [_load_or_404(x.strip()) for x in ids.split(",") if x.strip()]
    else:
        jobs = [j for j in store.list_jobs() if j.get("status") == COMPLETED]
    jobs = [j for j in jobs if j.get("status") == COMPLETED]
    if not jobs:
        raise HTTPException(status_code=404, detail="没有已完成的任务可打包")
    return Response(
        content=_zip_jobs(jobs),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="transcripts.zip"'},
    )