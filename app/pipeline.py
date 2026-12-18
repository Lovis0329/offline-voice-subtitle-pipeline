"""任务流水线：预处理 → VAD 分段 → 分块转写（checkpoint 断点续传）→ 翻译 → 导出。

run_job() 是同步函数，由后台 worker 线程（api 模式）或 CLI 直接调用。
任何一个阶段抛异常 → 任务标记为 failed（已完成的块保留在 checkpoint 里，可继续续传）。
检测到 cancel_event → 在当前块完成后停止，任务标记为 cancelled（同样保留进度，可恢复）。
"""
from __future__ import annotations

import threading
import traceback
from typing import Callable

from . import audio, preprocess, subtitles, vad
from .checkpoint import ChunkCheckpoint, make_fingerprint
from .config import Settings, VadConfig
from .jobs import COMPLETED, FAILED, CANCELLED, JobStore, RUNNING
from .transcriber import ModelManager, transcribe_chunk
from .translate import OllamaTranslator, cache_key, translate_texts
from .utils import atomic_write_json, read_json, safe_stem

# 进度条分段：预处理 2% → VAD 5% → 转写 6%~80% → 翻译 80%~95% → 导出 97%~100%


def _set_progress(job: dict, *, stage: str | None = None, percent: float | None = None, **fields) -> None:
    if stage is not None:
        job["stage"] = stage
    if percent is not None:
        job["progress"]["percent"] = round(float(percent), 1)
    job["progress"].update(fields)


def run_job(
    store: JobStore,
    manager: ModelManager,
    job_id: str,
    cancel_event: threading.Event | None = None,
    on_update: Callable[[dict], None] | None = None,
) -> dict:
    """执行（或继续执行）一个任务，返回最终 job 字典。不会向外抛异常（异常会写入 job.error）。"""
    settings: Settings = store.settings
    job = store.load(job_id)
    if job["status"] == COMPLETED:
        return job
    cancel_event = cancel_event or threading.Event()

    def update() -> None:
        store.save(job)
        if on_update is not None:
            on_update(job)

    def cancelled() -> bool:
        return cancel_event.is_set()

    def mark_cancelled() -> dict:
        job["status"] = CANCELLED
        job["stage"] = CANCELLED
        job["error"] = None
        job["progress"].pop("preprocess_step", None)
        update()
        return job

    def mark_failed(err: Exception) -> dict:
        job["status"] = FAILED
        job["stage"] = FAILED
        job["error"] = f"{type(err).__name__}: {err}"
        job["error_detail"] = traceback.format_exc()[-2000:]
        job["progress"].pop("preprocess_step", None)
        update()
        return job

    job_dir = store.job_dir(job_id)
    params = job["params"]
    vad_cfg = VadConfig(**params["vad"])

    try:
        job["status"] = RUNNING
        job["error"] = None
        job["error_detail"] = None
        job["warnings"] = []

        # ---------------- 1. 预处理：任意格式 → 16k 单声道 wav ----------------
        if cancelled():
            return mark_cancelled()
        _set_progress(job, stage="preprocess", percent=2)
        update()
        raw_wav = job_dir / "audio16k.wav"
        src_path = job_dir / job["source_file"]
        if not raw_wav.exists():
            audio.convert_to_wav16k(src_path, raw_wav)

        # 可选预处理（默认关闭）：人声分离（歌曲/伴奏）→ 降噪（嘈杂/多人背景）
        # 中间产物按阶段缓存到 job_dir，预处理中断后重跑可复用已完成部分。
        pre_opts = params.get("preprocess") or {}
        use_denoise = bool(pre_opts.get("denoise"))
        use_vocal_sep = bool(pre_opts.get("vocal_separation"))
        wav_path = raw_wav
        applied_pre: list[str] = []
        if use_vocal_sep or use_denoise:
            job["progress"]["preprocess_step"] = "预处理中"
            if use_vocal_sep:
                if cancelled():
                    return mark_cancelled()
                job["progress"]["preprocess_step"] = "人声分离中"
                _set_progress(job, stage="preprocess", percent=3)
                update()
                vocals_wav = job_dir / "audio16k.vocals.wav"
                if not vocals_wav.exists():
                    preprocess.separate_vocals_wav(
                        src_path,
                        vocals_wav,
                        model=settings.preprocess.vocal_model,
                        timeout_seconds=settings.preprocess.vocal_timeout_seconds,
                        cache_dir=settings.models_dir / settings.preprocess.vocal_cache_dir,
                    )
                wav_path = vocals_wav
                applied_pre.append(f"人声分离（Demucs {settings.preprocess.vocal_model}）")
            if use_denoise:
                if cancelled():
                    return mark_cancelled()
                job["progress"]["preprocess_step"] = "降噪中"
                _set_progress(job, stage="preprocess", percent=4)
                update()
                denoised_wav = job_dir / "audio16k.denoised.wav"
                if not denoised_wav.exists():
                    preprocess.denoise_wav(
                        wav_path,
                        denoised_wav,
                        prop_decrease=settings.preprocess.denoise_prop_decrease,
                    )
                wav_path = denoised_wav
                applied_pre.append("降噪（noisereduce 谱门限）")
            job["preprocess_info"] = {"applied": applied_pre, "options": dict(pre_opts)}
            job["progress"].pop("preprocess_step", None)
            update()

        duration = audio.probe_duration(wav_path)
        job["duration"] = round(duration, 3)
        audio_data = audio.read_wav16k(wav_path)

        if cancelled():
            return mark_cancelled()

        # ---------------- 2. VAD 分段：静音剔除 + 打包成 ≤25s 的转写块 ----------------
        # 注意：Silero 是“语音”VAD——歌声 / 带伴奏的音乐 / 强噪声可能几乎检不出语音（例如只检出开头 0.6s）。
        # plan_chunks() 会在“够长 + VAD 覆盖率过低 + 不是静音”时自动回退为按能量谷底切分整段音频（不丢内容），
        # 并在 job["warnings"] 与 job["vad_info"] 中记录，避免只转写出极短的残缺结果。
        _set_progress(job, stage="vad", percent=5)
        update()
        chunks, vad_info = vad.plan_chunks(audio_data, vad_cfg)
        job["vad_info"] = vad_info
        atomic_write_json(job_dir / "chunks.json", chunks)
        total_chunks = len(chunks)
        job["progress"]["chunks_total"] = total_chunks
        if total_chunks == 0:
            if vad_info["rms_dbfs"] <= vad_cfg.fallback_min_rms_dbfs:
                job["warnings"].append("音频几乎为静音，未检测到有效语音，转写结果为空")
            else:
                job["warnings"].append("VAD 未检测到有效语音，转写结果为空")
        elif vad_info["mode"] == "energy_fallback":
            job["warnings"].append(
                f"Silero VAD 仅检出 {vad_info['vad_coverage'] * 100:.1f}% 的语音"
                f"（疑似歌声/音乐/强噪声等非纯语音场景），已自动回退为按能量谷底切分整段音频后转写"
                f"（{total_chunks} 块）。注意：回退模式下的片段可能并无清晰人声，Whisper 在弱语音/纯乐器/"
                f"噪声上会“强行解码”出重复短句或「谢谢观看」类幻觉字幕（低置信），请务必人工核对"
            )

        # ---------------- 3. 分块转写（每块完成即写 checkpoint） ----------------
        _set_progress(job, stage="transcribe")
        update()
        model_name = params["model"]
        fingerprint = make_fingerprint(
            file_sha256=job["sha256"],
            model=model_name,
            language=params["language"],
            beam_size=params["beam_size"],
            vad=params["vad"],
            translate=params["translate"],
            translate_model=params.get("translate_model"),
            chunk_plan=chunks,
            hotwords=params.get("hotwords") or "",
            preprocess=pre_opts,
        )
        ckpt = ChunkCheckpoint(job_dir / "checkpoint.json", fingerprint)
        if job.get("detected_language") is None and ckpt.language:
            job["detected_language"] = ckpt.language
        # 恢复续传时先把已有进度反映到进度条上
        if total_chunks and ckpt.count_done():
            _set_progress(job, percent=6 + 74 * ckpt.count_done() / total_chunks, chunks_done=ckpt.count_done())
            update()

        model = manager.get(model_name) if total_chunks else None
        for i, chunk in enumerate(chunks):
            if cancelled():
                return mark_cancelled()
            if ckpt.is_done(i):
                done = ckpt.count_done()
                job["progress"]["chunks_done"] = done
                continue

            piece = vad.slice_audio(audio_data, chunk)
            # 语言：自动模式下首块让它自己检测，之后所有块复用同一语言
            if params["language"] == "auto":
                lang_arg = ckpt.language
            else:
                lang_arg = params["language"]

            segs, det_lang, _prob, elapsed = transcribe_chunk(
                model,
                piece,
                language=lang_arg,
                beam_size=params["beam_size"],
                no_speech_threshold=settings.no_speech_threshold,
                log_prob_threshold=settings.log_prob_threshold,
                hotwords=params.get("hotwords") or None,
            )
            # 相对块起点 → 整段音频的全局时间
            offset = chunk["start"]
            global_segs = [
                {"start": round(s["start"] + offset, 3), "end": round(s["end"] + offset, 3), "text": s["text"]}
                for s in segs
            ]
            ckpt.mark_done(i, global_segs, elapsed, language=det_lang)
            if job.get("detected_language") is None and ckpt.language:
                job["detected_language"] = ckpt.language

            done = ckpt.count_done()
            job["progress"]["chunks_done"] = done
            _set_progress(job, percent=6 + 74 * done / total_chunks)
            update()

        transcribe_seconds = ckpt.total_elapsed()

        # ---------------- 4. 合并分段 + 过长字幕拆分（拆完再翻译，保证逐条对齐） ----------------
        merged = ckpt.merged_segments()
        cues_src = subtitles.split_long_segments(merged)
        for i, s in enumerate(cues_src):
            s["index"] = i

        # ---------------- 5. 翻译（可选：仅当源语言是中文时翻成英文） ----------------
        translations: list[str] | None = None
        src_lang = (job.get("detected_language") or params["language"] or "").lower()
        if params["translate"] and src_lang.startswith("zh") and cues_src:
            if cancelled():
                return mark_cancelled()
            tcfg = settings.translate
            total_tr = len(cues_src)
            job["progress"]["translate_total"] = total_tr
            _set_progress(job, stage="translate")
            update()

            translator = OllamaTranslator(tcfg)
            tpath = job_dir / "translations.json"
            tdata = read_json(tpath) or {}
            cache: dict[str, str] = dict(tdata.get("cache", {})) if isinstance(tdata, dict) else {}
            already = sum(1 for s in cues_src if cache.get(cache_key(tcfg.model, s["text"])))
            job["progress"]["translated"] = already
            _set_progress(job, percent=80 + 15 * already / max(total_tr, 1))
            update()

            def on_batch(done: int, _total: int) -> None:
                atomic_write_json(tpath, {"model": tcfg.model, "cache": cache})
                job["progress"]["translated"] = done
                _set_progress(job, percent=80 + 15 * done / max(total_tr, 1))
                update()

            translations = translate_texts(translator, [s["text"] for s in cues_src], cache, on_batch=on_batch)
            atomic_write_json(tpath, {"model": tcfg.model, "cache": cache})

        if cancelled():
            return mark_cancelled()

        # ---------------- 6. 导出字幕 / 文本 ----------------
        _set_progress(job, stage="export", percent=97)
        update()
        stem = safe_stem(job["filename"].rsplit(".", 1)[0] if "." in job["filename"] else job["filename"])
        outputs = subtitles.export_all(store.outputs_dir, job_id, stem, cues_src, translations)
        job["outputs"] = outputs

        segments_out: list[dict] = []
        for i, s in enumerate(cues_src):
            item = {"index": i, "start": s["start"], "end": s["end"], "text": s["text"]}
            if translations is not None and i < len(translations):
                item["translation"] = translations[i]
            segments_out.append(item)

        job["result"] = {
            "language": job.get("detected_language"),
            "duration": job["duration"],
            "translated": translations is not None,
            "segment_count": len(segments_out),
            "segments": segments_out,
            "text": "\n".join(s["text"] for s in segments_out),
            "stats": {
                "model": model_name,
                "transcribe_seconds": round(transcribe_seconds, 2),
                "rtf": round(transcribe_seconds / duration, 4) if duration else None,
                "chunks": total_chunks,
                "vad_mode": vad_info["mode"],
                "vad_coverage": vad_info["vad_coverage"],
                # 回退模式（非纯语音）下的字幕由 Whisper 强行解码得到，置信度低，调用方应提示人工核对
                "low_confidence": vad_info["mode"] == "energy_fallback",
                "preprocess": applied_pre,
                "segments": len(segments_out),
            },
        }
        job["status"] = COMPLETED
        job["stage"] = "done"
        job["progress"]["percent"] = 100
        job["progress"]["segments"] = len(segments_out)
        job["error"] = None
        update()
        return job

    except Exception as e:  # noqa: BLE001
        return mark_failed(e)