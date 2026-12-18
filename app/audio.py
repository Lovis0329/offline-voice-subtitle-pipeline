"""音频预处理：任意格式 → 16kHz 单声道 16bit PCM WAV；读取 WAV 为 float32 数组。

依赖系统 PATH 中的 FFmpeg / FFprobe。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

TARGET_SAMPLE_RATE = 16000

# 允许上传的扩展名（ffmpeg 能解码的常见音频/视频容器）
SUPPORTED_EXTS = {
    ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma",
    ".webm", ".mp4", ".mov", ".mkv",
}


class AudioError(RuntimeError):
    """音频预处理相关错误。"""


def _require_tool(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise AudioError(f"未找到 {name}，请先安装 FFmpeg 并确保其在系统 PATH 中")
    return exe


def probe_duration(path: str | Path) -> float:
    """用 ffprobe 读取音频/视频时长（秒）。"""
    exe = _require_tool("ffprobe")
    cmd = [
        exe, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise AudioError(f"ffprobe 读取时长失败: {r.stderr.strip()[:300]}")
    try:
        return float(json.loads(r.stdout)["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
        raise AudioError(f"ffprobe 输出无法解析: {r.stdout[:200]}") from e


def convert_to_wav16k(src: str | Path, dst: str | Path) -> Path:
    """FFmpeg 转码为 16kHz 单声道 PCM WAV。先写临时文件再原子替换，防止中断留下半个文件。"""
    exe = _require_tool("ffmpeg")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    cmd = [
        exe, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-vn",                          # 丢弃视频流（支持 mp4 等带视频的容器）
        "-ac", "1",                     # 单声道
        "-ar", str(TARGET_SAMPLE_RATE), # 16kHz
        "-c:a", "pcm_s16le",
        "-f", "wav",
        str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size <= 44:
        tmp.unlink(missing_ok=True)
        raise AudioError(f"ffmpeg 转码失败: {r.stderr.strip()[:500]}")
    os.replace(tmp, dst)
    return dst


def read_wav16k(path: str | Path) -> np.ndarray:
    """读取 16k 单声道 16bit PCM WAV，返回 float32 数组（幅值 [-1, 1)）。"""
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getframerate() != TARGET_SAMPLE_RATE or w.getsampwidth() != 2:
            raise AudioError("audio16k.wav 不是 16kHz 单声道 16bit PCM")
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav16k(path: str | Path, audio: np.ndarray) -> Path:
    """把 float32 单声道波形（幅值 [-1, 1]）写成 16kHz 16bit PCM WAV（先写临时文件再原子替换）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    data = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (data * 32767.0).round().astype(np.int16)
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TARGET_SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    os.replace(tmp, path)
    return path