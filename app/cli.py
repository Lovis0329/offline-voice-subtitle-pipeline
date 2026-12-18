"""命令行入口（不依赖 FastAPI / Streamlit，直接在本进程跑流水线）。

用法示例（在项目根目录执行）：
    .venv\\Scripts\\python.exe -m app.cli models
    .venv\\Scripts\\python.exe -m app.cli transcribe samples\\sample_zh.wav samples\\sample_en.wav
    .venv\\Scripts\\python.exe -m app.cli transcribe 会议录音.mp3 --model faster-whisper-large-v3 --language zh
    .venv\\Scripts\\python.exe -m app.cli transcribe 讲座.wav --no-translate
    .venv\\Scripts\\python.exe -m app.cli jobs
    .venv\\Scripts\\python.exe -m app.cli resume <job_id>
    .venv\\Scripts\\python.exe -m app.cli delete <job_id> [<job_id> ...]
    .venv\\Scripts\\python.exe -m app.cli delete --all
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from .config import get_settings
from .jobs import CANCELLED, COMPLETED, FAILED, QUEUED, RUNNING, JobStore
from .pipeline import run_job
from .preprocess import denoise_available, vocal_separation_available
from .transcriber import ModelManager
from .utils import sha256_file


def _make_store_and_manager():
    settings = get_settings()
    return settings, JobStore(settings), ModelManager(settings)


def _build_params(settings, manager: ModelManager, args) -> dict:
    names = [m["name"] for m in manager.available_models()]
    model = args.model or settings.default_model
    if model not in names:
        raise SystemExit(f"模型不存在: {model}，可选: {names}")
    hotwords = (getattr(args, "hotwords", "") or "").strip()
    if len(hotwords) > 300:
        raise SystemExit("术语提示过长（最多 300 字符），请只填写少量专有名词/术语")
    pre_opts = {
        "denoise": bool(getattr(args, "denoise", False)),
        "vocal_separation": bool(getattr(args, "vocal_separation", False)),
    }
    if pre_opts["denoise"] and not denoise_available():
        raise SystemExit("降噪依赖未安装，请先执行: pip install noisereduce")
    if pre_opts["vocal_separation"] and not vocal_separation_available():
        raise SystemExit("人声分离依赖未安装，请先执行: pip install demucs torch")
    return {
        "model": model,
        "language": args.language,
        "translate": not args.no_translate,
        "beam_size": args.beam_size or settings.beam_size,
        "vad": settings.vad.to_dict(),
        "translate_model": settings.translate.model if not args.no_translate else None,
        "hotwords": hotwords,
        "preprocess": pre_opts,
    }


def cmd_models(_args) -> int:
    settings, _store, manager = _make_store_and_manager()
    device, compute_type = manager.resolve_device()
    print(f"device={device}  compute_type={compute_type}  default_model={settings.default_model}")
    for m in manager.available_models():
        mark = "*" if m["default"] else " "
        print(f" {mark} {m['name']:<36} {m['size_mb']:>8.1f} MB")
    return 0


def cmd_jobs(_args) -> int:
    _settings, store, _manager = _make_store_and_manager()
    jobs = store.list_jobs()
    if not jobs:
        print("暂无任务")
        return 0
    for j in jobs:
        p = j["progress"]
        tag = f"{p['percent']:5.1f}%"
        print(f"{j['id']}  {j['status']:<9} {j['stage']:<10} {tag}  chunks {p['chunks_done']}/{p['chunks_total']}  {j['filename']}")
    return 0


def cmd_delete(args) -> int:
    """删除任务（任务目录 + 输出字幕）。运行中的任务不会被删除，需先取消。"""
    _settings, store, _manager = _make_store_and_manager()
    rc = 0
    targets: list[dict] = []
    if args.all:
        for j in store.list_jobs():
            if j["status"] == RUNNING:
                print(f"跳过运行中的任务 {j['id']}（请先取消）")
            else:
                targets.append(j)
        if not targets:
            print("没有可删除的任务")
            return 0
    else:
        for jid in args.job_ids:
            try:
                targets.append(store.load(jid))
            except FileNotFoundError:
                print(f"任务不存在: {jid}")
                rc = 1
    for j in targets:
        if j["status"] == RUNNING:
            print(f"跳过运行中的任务 {j['id']}（请先取消）")
            rc = 1
            continue
        store.delete(j["id"])
        print(f"已删除 {j['id']}  {j['filename']}")
    return rc


def cmd_resume(args) -> int:
    settings, store, manager = _make_store_and_manager()
    job = store.load(args.job_id)
    if job["status"] == COMPLETED:
        print("任务已完成，无需恢复")
        return 0
    job["status"] = QUEUED
    job["stage"] = QUEUED
    store.save(job)
    return _run_one(store, manager, args.job_id, job["filename"])


def _run_one(store: JobStore, manager: ModelManager, job_id: str, filename: str) -> int:
    last = {"key": None}

    def on_update(job: dict) -> None:
        p = job["progress"]
        key = (job["status"], job["stage"], round(p["percent"], 1))
        if key == last["key"]:
            return
        last["key"] = key
        extra = ""
        if job["stage"] in ("transcribe", "translate", "vad"):
            extra = f"  chunks {p['chunks_done']}/{p['chunks_total']}"
            if p.get("translate_total"):
                extra += f"  translated {p['translated']}/{p['translate_total']}"
        print(f"  [{filename}] {job['status']:<9} {job['stage']:<10} {p['percent']:5.1f}%{extra}", flush=True)

    cancel = None  # CLI 同步执行时不处理 Ctrl+C 取消，进度已经落在 checkpoint 里，下次自动续传
    job = run_job(store, manager, job_id, cancel_event=cancel, on_update=on_update)
    if job["status"] == COMPLETED:
        r = job.get("result") or {}
        print(f"  ✔ 完成  language={r.get('language')}  segments={r.get('segment_count')}  rtf={r.get('stats', {}).get('rtf')}")
        for w in (job.get("warnings") or []):
            print(f"    ⚠ 提示：{w}")
        for kind, rel in (job.get("outputs") or {}).items():
            print(f"    {kind:<14} {store.outputs_dir / rel}")
        return 0
    print(f"  ✘ 失败  {job.get('error')}")
    return 1


def cmd_transcribe(args) -> int:
    settings, store, manager = _make_store_and_manager()
    params = _build_params(settings, manager, args)
    exit_code = 0
    for raw in args.files:
        src = Path(raw)
        if not src.exists():
            print(f"文件不存在: {src}")
            exit_code = 1
            continue
        sha = sha256_file(src)
        size = src.stat().st_size
        # 复制到 jobs 目录下的临时文件（create_or_get 会把它 move 成 source.<ext>）
        with tempfile.NamedTemporaryFile(delete=False, dir=str(store.jobs_dir), suffix=".upload" + src.suffix.lower()) as tf:
            tmp_path = Path(tf.name)
        shutil.copyfile(src, tmp_path)
        job, created = store.create_or_get(tmp_path, src.name, sha, params, size)
        tmp_path.unlink(missing_ok=True)
        if not created and job["status"] == COMPLETED:
            print(f"[{src.name}] 已存在完成任务 {job['id']}，直接复用")
        else:
            if not created and job["status"] in (FAILED, CANCELLED):
                job["status"] = QUEUED
                job["stage"] = QUEUED
                store.save(job)
                print(f"[{src.name}] 发现未完成任务 {job['id']}（{job['stage']}），从 checkpoint 续传")
            elif created:
                print(f"[{src.name}] 新建任务 {job['id']}")
            else:
                print(f"[{src.name}] 任务 {job['id']} 当前状态 {job['status']}，继续执行")
        if job["status"] != COMPLETED:
            rc = _run_one(store, manager, job["id"], src.name)
            exit_code = max(exit_code, rc)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="离线语音转写与字幕生成 - 命令行工具")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("transcribe", help="转写一个或多个音频文件（支持批量、断点续传）")
    p_tr.add_argument("files", nargs="+", help="音频文件路径（wav/mp3/m4a/flac/mp4 等）")
    p_tr.add_argument("--model", default=None, help="模型目录名（默认用配置里的 default_model）")
    p_tr.add_argument("--language", default="auto", help="语言代码，如 zh / en / auto（默认 auto 自动检测）")
    p_tr.add_argument("--no-translate", action="store_true", help="不生成英文翻译字幕")
    p_tr.add_argument("--beam-size", type=int, default=None, help="beam size（默认 5）")
    p_tr.add_argument("--hotwords", default="", help="术语提示（可选，专有名词/术语，最多 300 字符，逗号或空格分隔）")
    p_tr.add_argument("--denoise", action="store_true", help="启用降噪（适合嘈杂/多人背景录音）")
    p_tr.add_argument("--vocal-separation", action="store_true", help="启用人声分离（适合带伴奏歌曲，使用 Demucs）")
    p_tr.set_defaults(func=cmd_transcribe)

    p_m = sub.add_parser("models", help="列出本地可用模型")
    p_m.set_defaults(func=cmd_models)

    p_j = sub.add_parser("jobs", help="列出任务")
    p_j.set_defaults(func=cmd_jobs)

    p_r = sub.add_parser("resume", help="恢复一个未完成任务（从 checkpoint 续传）")
    p_r.add_argument("job_id")
    p_r.set_defaults(func=cmd_resume)

    p_d = sub.add_parser("delete", help="删除任务（任务目录 + 输出字幕）；运行中的任务需先取消")
    p_d.add_argument("job_ids", nargs="*", help="要删除的 job_id（可多个）")
    p_d.add_argument("--all", action="store_true", help="删除所有非运行中的任务")
    p_d.set_defaults(func=cmd_delete)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())