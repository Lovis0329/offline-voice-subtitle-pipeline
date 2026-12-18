"""任务（Job）持久化存储。

一个任务 = 一个上传的音频文件 + 一组参数。job_id 由“文件内容 sha256 + 参数哈希”确定：
- 同一文件同一参数重复上传 → 命中同一个任务，已完成直接返回，失败/取消则自动续传；
- 不同参数（换模型/改语言等）→ 生成不同任务，互不干扰。

目录结构（data_dir 默认 <项目根>/data）：
    jobs/<job_id>/
        job.json           任务元数据与状态（原子写）
        source.<ext>       上传的原始文件
        audio16k.wav       预处理后的 16k 单声道 wav
        chunks.json        VAD 分段计划
        checkpoint.json    分段级转写进度（断点续传）
        translations.json  翻译缓存
outputs_dir/<job_id>/      导出的字幕与文本
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from .config import Settings
from .utils import atomic_write_json, now_iso, read_json

QUEUED = "queued"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"

ACTIVE_STATUSES = {QUEUED, RUNNING}
TERMINAL_STATUSES = {COMPLETED, FAILED, CANCELLED}

# 参与 config_hash 计算的参数（任何一项变化都会生成新任务）
_HASH_PARAM_KEYS = ("model", "language", "translate", "beam_size", "vad", "translate_model", "hotwords", "preprocess")


def initial_progress() -> dict:
    return {
        "percent": 0,
        "chunks_done": 0,
        "chunks_total": 0,
        "segments": 0,
        "translated": 0,
        "translate_total": 0,
    }


class JobStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.jobs_dir = settings.data_dir / "jobs"
        self.outputs_dir = settings.outputs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 路径 ----------
    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def job_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    # ---------- 读写 ----------
    def load(self, job_id: str) -> dict:
        data = read_json(self.job_path(job_id))
        if data is None:
            raise FileNotFoundError(f"任务不存在: {job_id}")
        return data

    def save(self, job: dict) -> None:
        job["updated_at"] = now_iso()
        atomic_write_json(self.job_path(job["id"]), job)

    def list_jobs(self) -> list[dict]:
        jobs: list[dict] = []
        if not self.jobs_dir.exists():
            return jobs
        for d in self.jobs_dir.iterdir():
            if d.is_dir() and (d / "job.json").exists():
                data = read_json(d / "job.json")
                if data:
                    jobs.append(data)
        jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
        return jobs

    def delete(self, job_id: str) -> None:
        """删除任务目录与输出目录。

        Windows 下文件可能被短暂占用（资源管理器预览、播放器、杀毒扫描等），rmtree 偶发
        PermissionError；这里重试几次，仍失败则抛 RuntimeError（不再用 ignore_errors 静默留下残留）。
        """
        errors: list[str] = []
        for path in (self.job_dir(job_id), self.outputs_dir / job_id):
            if not path.exists():
                continue
            last: OSError | None = None
            for attempt in range(6):
                try:
                    shutil.rmtree(path)
                    last = None
                    break
                except FileNotFoundError:
                    last = None
                    break
                except OSError as e:  # 文件被占用 / 只读等
                    last = e
                    time.sleep(0.05 * (attempt + 1))
            if last is not None and path.exists():
                errors.append(f"{path.name}: {last}")
        if errors:
            raise RuntimeError("部分文件未能删除（可能被其他程序占用，请关闭后重试）：" + "；".join(errors))

    # ---------- 创建 / 复用 ----------
    @staticmethod
    def config_hash(params: dict) -> str:
        payload = {k: params.get(k) for k in _HASH_PARAM_KEYS}
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]

    def create_or_get(
        self,
        tmp_file: Path,
        filename: str,
        sha256: str,
        params: dict,
        size: int,
    ) -> tuple[dict, bool]:
        """用已落盘的临时上传文件创建任务；若同 id 任务已存在则直接返回它。

        返回 (job, created)。created=False 表示命中了已有任务（可能是完成/失败/进行中）。
        """
        cfg_hash = self.config_hash(params)
        job_id = f"{sha256[:12]}_{cfg_hash}"
        if self.job_path(job_id).exists():
            return self.load(job_id), False

        d = self.job_dir(job_id)
        d.mkdir(parents=True, exist_ok=True)
        ext = Path(filename).suffix.lower() or ".bin"
        src = d / f"source{ext}"
        shutil.move(str(tmp_file), str(src))

        now = now_iso()
        job = {
            "id": job_id,
            "sha256": sha256,
            "config_hash": cfg_hash,
            "filename": filename,
            "source_file": src.name,
            "size": size,
            "duration": None,
            "created_at": now,
            "updated_at": now,
            "status": QUEUED,
            "stage": QUEUED,
            "progress": initial_progress(),
            "params": params,
            "detected_language": None,
            "error": None,
            "error_detail": None,
            "warnings": [],
            "result": None,
            "outputs": {},
        }
        self.save(job)
        return job, True

    # ---------- 重启恢复 ----------
    def recover_interrupted(self) -> list[dict]:
        """把上次服务退出时仍处于 queued/running 的任务重新置为 queued，由调用方重新入队。"""
        recovered: list[dict] = []
        for job in self.list_jobs():
            if job.get("status") in ACTIVE_STATUSES:
                job["status"] = QUEUED
                job["stage"] = QUEUED
                job["error"] = None
                self.save(job)
                recovered.append(job)
        return recovered