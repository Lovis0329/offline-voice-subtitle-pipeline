"""基于 Silero VAD（faster-whisper 内置 onnx 模型）的语音分段与转写块打包。

流程：
1. get_speech_timestamps 找出所有语音片段（采样点级时间戳）；
2. 把相邻语音段打包成 ≤ max_chunk_seconds 的“转写块”：
   - 两段间隔 > merge_gap_seconds 时断开：长静音被直接丢弃，不送进模型，
     避免 Whisper 在静音段复读幻觉文本，也省掉无效推理；
   - 合并后时长超过 max_chunk_seconds 时断开：Whisper 单次窗口 30s，留 5s 余量；
3. plan_chunks() 做“VAD 漏检”兜底：Silero 是“语音”VAD，遇到歌声 / 带伴奏的音乐 /
   强噪声等音频可能几乎检不出语音（例如 Song 只检出开头 0.6s）。当整段音频 ≥ fallback_min_duration_s
   且 VAD 检出语音占比 < fallback_min_coverage，且整段并非静音（RMS > fallback_min_rms_dbfs）时，
   自动回退为 build_energy_chunks()：按 ≤ max_chunk_seconds 在窗口末尾的搜索范围内找能量最低的
   50ms 帧下刀，把整段音频连续切块（不丢弃任何部分）送进 Whisper 转写。
"""
from __future__ import annotations

import math

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from .audio import TARGET_SAMPLE_RATE
from .config import VadConfig

SR = TARGET_SAMPLE_RATE


def detect_speech_spans(audio: np.ndarray, cfg: VadConfig) -> list[tuple[float, float]]:
    """检测语音片段，返回 [(start_sec, end_sec), ...]（已含前后 pad，按时间升序）。"""
    opts = VadOptions(
        threshold=cfg.threshold,
        min_speech_duration_ms=cfg.min_speech_duration_ms,
        min_silence_duration_ms=cfg.min_silence_duration_ms,
        speech_pad_ms=cfg.speech_pad_ms,
    )
    raw = get_speech_timestamps(audio, opts, sampling_rate=SR)
    return [(d["start"] / SR, d["end"] / SR) for d in raw]


def build_chunks(audio: np.ndarray, cfg: VadConfig) -> list[dict]:
    """VAD 分段 + 合并为转写块。

    返回: [{"index": 0, "start": 0.24, "end": 12.5, "duration": 12.26}, ...]
    未检测到语音时返回 []。
    """
    spans = detect_speech_spans(audio, cfg)
    if not spans:
        return []

    packed: list[tuple[float, float]] = []
    cur_s, cur_e = spans[0]
    for s, e in spans[1:]:
        gap = s - cur_e
        if gap <= cfg.merge_gap_seconds and (e - cur_s) <= cfg.max_chunk_seconds:
            cur_e = max(cur_e, e)
        else:
            packed.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    packed.append((cur_s, cur_e))

    total = len(audio) / SR
    chunks: list[dict] = []
    for i, (s, e) in enumerate(packed):
        s = max(0.0, min(s, total))
        e = max(s, min(e, total))
        chunks.append({
            "index": i,
            "start": round(s, 3),
            "end": round(e, 3),
            "duration": round(e - s, 3),
        })
    return chunks


def build_energy_chunks(
    audio: np.ndarray,
    max_chunk_seconds: float = 25.0,
    *,
    frame_seconds: float = 0.05,
    search_seconds: float = 5.0,
) -> list[dict]:
    """把整段音频按“能量谷底”切成首尾相接、每块 ≤ max_chunk_seconds 的连续块（覆盖全部音频）。

    用于 VAD 漏检时的兜底：在每个窗口上限前 search_seconds 秒内，找能量（50ms 帧 RMS）最低的帧，
    从该帧末尾下刀，尽量切在换气/停顿/鼓点间隙，而不是硬切在字中间。
    """
    total = len(audio) / SR
    if total <= 0:
        return []
    if total <= max_chunk_seconds:
        return [{"index": 0, "start": 0.0, "end": round(total, 3), "duration": round(total, 3)}]

    frame = max(1, int(frame_seconds * SR))
    n_frames = max(1, len(audio) // frame)
    usable = audio[: n_frames * frame].astype(np.float32, copy=False)
    rms = np.sqrt(np.mean(usable.reshape(n_frames, frame) ** 2, axis=1))

    cuts: list[float] = []
    start = 0.0
    while total - start > max_chunk_seconds:
        # 候选下刀范围 [start + max_chunk - search, start + max_chunk]
        lo_sec = start + max(max_chunk_seconds - search_seconds, max_chunk_seconds * 0.5)
        hi_sec = start + max_chunk_seconds
        f_lo = max(1, int(math.ceil(lo_sec * SR / frame)))
        f_hi = min(n_frames - 1, int(hi_sec * SR // frame))
        if f_hi > f_lo:
            k = int(np.argmin(rms[f_lo:f_hi])) + f_lo
            cut = min((k + 1) * frame / SR, hi_sec)
        else:
            cut = hi_sec
        if cut <= start + 1e-3 or cut > total:  # 安全保护，保证循环前进
            cut = min(hi_sec, total)
        cuts.append(round(cut, 3))
        start = cut

    bounds = [0.0] + cuts + [round(total, 3)]
    chunks: list[dict] = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        if e - s <= 1e-3:
            continue
        chunks.append({
            "index": len(chunks),
            "start": round(s, 3),
            "end": round(e, 3),
            "duration": round(e - s, 3),
        })
    return chunks


def plan_chunks(audio: np.ndarray, cfg: VadConfig) -> tuple[list[dict], dict]:
    """决定转写块计划：优先 VAD；VAD 明显漏检时回退为能量谷底连续切块。

    返回 (chunks, info)。info 字段：
        mode          : "vad" | "energy_fallback"
        duration_s    : 音频总时长（秒）
        speech_seconds: VAD 检出语音总时长（秒）
        vad_coverage  : VAD 检出语音占比（0~1）
        rms_dbfs      : 整段平均响度（dBFS）
        fallback_chunks (仅回退模式): 回退后的块数
    """
    duration = len(audio) / SR if len(audio) else 0.0
    vad_chunks = build_chunks(audio, cfg)
    speech = float(sum(c["duration"] for c in vad_chunks))
    coverage = speech / duration if duration > 0 else 0.0
    if len(audio):
        rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    else:
        rms = 0.0
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))

    info: dict = {
        "mode": "vad",
        "duration_s": round(duration, 2),
        "speech_seconds": round(speech, 2),
        "vad_coverage": round(coverage, 4),
        "rms_dbfs": round(rms_dbfs, 1),
    }
    # 触发条件：够长 + VAD 覆盖率过低 + 不是纯静音（避免对静音/空音频滥用回退造成幻觉）
    if (
        duration >= cfg.fallback_min_duration_s
        and coverage < cfg.fallback_min_coverage
        and rms_dbfs > cfg.fallback_min_rms_dbfs
    ):
        fallback = build_energy_chunks(audio, cfg.max_chunk_seconds)
        if fallback:
            info["mode"] = "energy_fallback"
            info["fallback_chunks"] = len(fallback)
            return fallback, info
    return vad_chunks, info


def slice_audio(audio: np.ndarray, chunk: dict) -> np.ndarray:
    """按块的秒级起止时间切出音频片段（float32 数组）。"""
    s = int(round(chunk["start"] * SR))
    e = int(round(chunk["end"] * SR))
    return audio[max(0, s):max(0, e)]