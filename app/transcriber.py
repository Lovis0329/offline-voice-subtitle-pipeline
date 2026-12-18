"""Whisper 模型管理与单块转写封装（faster-whisper / CTranslate2）。"""
from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import ctranslate2
from faster_whisper import WhisperModel

from .config import Settings

# Whisper 在音乐 / 纯伴奏 / 噪声段常见的“训练数据残留”式幻觉（YouTube 字幕水印等）。
# 整段文本命中即丢弃，避免把这类固定模板当成字幕输出。
_STOCK_HALLUCINATION_RE = re.compile(
    r"字幕\s*by|字幕志愿者|优优独播剧场|yoyo\s*television\s*series|amara\.org|"
    r"请不吝点赞|明镜与点点|点点栏目",
    re.IGNORECASE,
)


class TranscriptionError(RuntimeError):
    """模型加载 / 转写相关错误。"""


class ModelManager:
    """按模型名缓存 WhisperModel 实例（进程内 LRU），线程安全。

    缓存上限由 settings.max_cached_models（环境变量 VOICE_MAX_CACHED_MODELS，默认 1）控制：
    超过上限时淘汰最久未使用的模型，避免在同一进程里先后使用多个模型（如 turbo + large-v3）
    时显存持续累积导致 OOM。若显存充裕、想省去切换模型的重复加载时间，可调大该值。

    模型目录约定：<models_dir>/<name>/ 下包含 model.bin 等文件（faster-whisper 格式）。
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._models: OrderedDict[str, WhisperModel] = OrderedDict()
        self._lock = threading.Lock()

    def _max_cached(self) -> int:
        return max(1, int(getattr(self.settings, "max_cached_models", 1)))

    # ---------- 设备 / 精度 ----------
    def resolve_device(self) -> tuple[str, str]:
        """把配置里的 auto 解析成实际可用的 (device, compute_type)。"""
        device = self.settings.device.lower()
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        compute_type = self.settings.compute_type.lower()
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        return device, compute_type

    # ---------- 模型目录 ----------
    def model_path(self, name: str) -> Path:
        return self.settings.models_dir / name

    def available_models(self) -> list[dict]:
        """扫描 models_dir，返回可用的本地模型列表。"""
        out: list[dict] = []
        if not self.settings.models_dir.exists():
            return out
        for d in sorted(self.settings.models_dir.iterdir()):
            if d.is_dir() and (d / "model.bin").exists():
                size = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
                out.append({
                    "name": d.name,
                    "path": str(d),
                    "size_mb": round(size / 1024 / 1024, 1),
                    "default": d.name == self.settings.default_model,
                })
        return out

    # ---------- 加载 ----------
    def get(self, name: str) -> WhisperModel:
        """获取（必要时加载）指定模型；命中缓存会刷新 LRU 顺序，超出上限时淘汰最久未使用的模型。"""
        with self._lock:
            if name in self._models:
                self._models.move_to_end(name)
                return self._models[name]
            path = self.model_path(name)
            if not (path / "model.bin").exists():
                raise TranscriptionError(f"模型不存在: {path}（请先运行 scripts/download_models.py 下载）")
            device, compute_type = self.resolve_device()
            try:
                model = WhisperModel(
                    str(path),
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=self.settings.cpu_threads,
                    local_files_only=True,
                )
            except Exception as e:  # noqa: BLE001
                raise TranscriptionError(f"加载模型 {name} 失败（device={device}, compute_type={compute_type}）: {e}") from e
            self._models[name] = model
            # 超过缓存上限：淘汰最久未使用的模型（调用方仍持有的引用不受影响）
            while len(self._models) > self._max_cached():
                self._models.popitem(last=False)
            return model

    def unload(self, name: str | None = None) -> None:
        """释放模型（当前版本主要给测试/评测脚本用）。"""
        with self._lock:
            if name is None:
                self._models.clear()
            else:
                self._models.pop(name, None)


def transcribe_chunk(
    model: WhisperModel,
    audio_np,
    *,
    language: str | None,
    beam_size: int = 5,
    no_speech_threshold: float = 0.6,
    log_prob_threshold: float = -1.0,
    hotwords: str | None = None,
) -> tuple[list[dict], str, float, float]:
    """转写单个 ≤30s 的音频块。

    language: None 表示自动检测语言（一般只在第一块用），否则传语言代码如 "zh"。
    hotwords: 可选术语/专有名词提示（空格或逗号分隔），用于减少专名同音字错误。
    返回 (segments, detected_language, language_probability, elapsed_seconds)；
    segments 为 [{"start", "end", "text"}]，时间相对该块起点（调用方再加块偏移）。
    """
    hotwords = (hotwords or "").strip() or None
    t0 = time.perf_counter()
    segments_iter, info = model.transcribe(
        audio_np,
        language=language,
        beam_size=beam_size,
        condition_on_previous_text=False,   # 每块独立转写，避免跨块上下文污染 / 复读
        vad_filter=False,                    # 音频已由 VAD 切好，无需二次过滤
        word_timestamps=False,
        without_timestamps=False,
        hotwords=hotwords,                   # None 时与原行为完全一致
    )
    out: list[dict] = []
    for s in segments_iter:
        text = (s.text or "").strip()
        if not text:
            continue
        # 过滤疑似幻觉段：模型认为“这里大概率没有语音”且平均对数概率很低
        if s.no_speech_prob > no_speech_threshold and s.avg_logprob < log_prob_threshold:
            continue
        # 过滤 Whisper 常见的训练数据残留模板（字幕组水印 / 点赞订阅等，多出现在音乐或静音段）
        if _STOCK_HALLUCINATION_RE.search(text):
            continue
        out.append({"start": round(float(s.start), 3), "end": round(float(s.end), 3), "text": text})
    elapsed = time.perf_counter() - t0
    return out, info.language, float(getattr(info, "language_probability", 0.0) or 0.0), elapsed