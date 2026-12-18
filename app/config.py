"""全局配置：路径、ASR 模型、VAD 切分、翻译、服务端口。

默认值基于项目根目录（app 包的上一级目录），全部可通过环境变量覆盖：
    VOICE_PROJECT_ROOT     项目根目录
    VOICE_MODELS_DIR       模型目录（默认 <root>/models）
    VOICE_DATA_DIR         任务状态目录（默认 <root>/data）
    VOICE_OUTPUTS_DIR      导出结果目录（默认 <root>/outputs）
    VOICE_DEFAULT_MODEL    默认模型目录名（默认 faster-whisper-large-v3-turbo）
    VOICE_DEVICE           auto | cuda | cpu
    VOICE_COMPUTE_TYPE     auto | float16 | int8 | int8_float16 ...
    VOICE_BEAM_SIZE        默认 beam size（默认 5）
    VOICE_CPU_THREADS      CPU 推理线程数，0 表示使用默认
    VOICE_WORKERS          后台任务并发数（默认 1，避免 GPU 显存争抢）
    VOICE_MAX_CACHED_MODELS  进程内最多缓存的转写模型数（默认 1，超出按 LRU 淘汰释放显存）
    VOICE_API_HOST / VOICE_API_PORT    FastAPI 监听地址
    VOICE_API_URL          Streamlit 访问后端的地址
    VOICE_OLLAMA_HOST / VOICE_OLLAMA_MODEL / VOICE_TRANSLATE_BATCH   翻译相关
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v is None or v.strip() == "" else v.strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class VadConfig:
    """Silero VAD 切分 + 转写块打包参数。"""

    threshold: float = 0.5                # 语音概率阈值
    min_speech_duration_ms: int = 200     # 短于此的语音片段丢弃
    min_silence_duration_ms: int = 500    # 静音超过此值才断开
    speech_pad_ms: int = 200              # 语音片段前后补齐，避免吃掉首尾音
    max_chunk_seconds: float = 25.0       # 单个转写块时长上限（Whisper 窗口 30s，留余量）
    merge_gap_seconds: float = 1.5        # 相邻语音段间隔小于此值且不超长时合并为一块
    # --- VAD 漏检自动回退（歌声 / 伴奏音乐 / 强噪声等 Silero 语音 VAD 容易漏检的场景）---
    fallback_min_coverage: float = 0.15   # VAD 检出语音时长占比低于此值 → 判定为疑似漏检
    fallback_min_duration_s: float = 8.0  # 音频短于此值不做回退判断（短句直接按 VAD 结果转写）
    fallback_min_rms_dbfs: float = -48.0  # 整段平均响度低于此值视为静音：不回退、不转写

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TranslateConfig:
    """翻译配置：默认调用本机 Ollama。"""

    provider: str = "ollama"
    ollama_host: str = "http://127.0.0.1:11434"
    model: str = "qwen3:8b"
    batch_size: int = 12                  # 一次请求翻译多少条字幕
    timeout_seconds: float = 300.0
    temperature: float = 0.2
    think: bool = False                   # qwen3 等思考模型：关闭思考直接出译文
    keep_alive: str = "5m"


@dataclass(frozen=True)
class PreprocessConfig:
    """可选音频预处理参数（默认不启用，由任务参数决定是否执行）。"""

    denoise_prop_decrease: float = 0.8      # noisereduce 降噪强度（0~1，越大降噪越强，过大可能伤及人声）
    vocal_model: str = "htdemucs"           # Demucs 人声分离模型
    vocal_timeout_seconds: float = 1800.0   # 人声分离超时（秒），CPU 较慢时留足时间
    vocal_cache_dir: str = "torch"          # 相对 models_dir 的 Torch 缓存目录（放置 Demucs 权重）


@dataclass(frozen=True)
class Settings:
    project_root: Path
    models_dir: Path
    data_dir: Path
    outputs_dir: Path
    samples_dir: Path
    default_model: str
    device: str                # auto | cuda | cpu
    compute_type: str          # auto | float16 | int8 | int8_float16 ...
    beam_size: int
    cpu_threads: int
    workers: int
    api_host: str
    api_port: int
    ui_api_url: str
    vad: VadConfig
    translate: TranslateConfig
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    # 进程内最多缓存的转写模型数（默认 1：切换模型时淘汰最久未使用的，避免多模型把 8GB 显存占满）
    max_cached_models: int = 1
    # Whisper 疑似幻觉段过滤阈值：no_speech 概率高于前者且平均对数概率低于后者时丢弃
    no_speech_threshold: float = 0.6
    log_prob_threshold: float = -1.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    root = Path(_env_str("VOICE_PROJECT_ROOT", str(PROJECT_ROOT)))
    models_dir = Path(_env_str("VOICE_MODELS_DIR", str(root / "models")))
    data_dir = Path(_env_str("VOICE_DATA_DIR", str(root / "data")))
    outputs_dir = Path(_env_str("VOICE_OUTPUTS_DIR", str(root / "outputs")))
    samples_dir = root / "samples"

    vad = VadConfig(
        threshold=_env_float("VOICE_VAD_THRESHOLD", 0.5),
        min_speech_duration_ms=_env_int("VOICE_VAD_MIN_SPEECH_MS", 200),
        min_silence_duration_ms=_env_int("VOICE_VAD_MIN_SILENCE_MS", 500),
        speech_pad_ms=_env_int("VOICE_VAD_PAD_MS", 200),
        max_chunk_seconds=_env_float("VOICE_VAD_MAX_CHUNK_S", 25.0),
        merge_gap_seconds=_env_float("VOICE_VAD_MERGE_GAP_S", 1.5),
        fallback_min_coverage=_env_float("VOICE_VAD_FALLBACK_MIN_COVERAGE", 0.15),
        fallback_min_duration_s=_env_float("VOICE_VAD_FALLBACK_MIN_DURATION_S", 8.0),
        fallback_min_rms_dbfs=_env_float("VOICE_VAD_FALLBACK_MIN_RMS_DBFS", -48.0),
    )
    translate = TranslateConfig(
        ollama_host=_env_str("VOICE_OLLAMA_HOST", "http://127.0.0.1:11434"),
        model=_env_str("VOICE_OLLAMA_MODEL", "qwen3:8b"),
        batch_size=_env_int("VOICE_TRANSLATE_BATCH", 12),
        timeout_seconds=_env_float("VOICE_TRANSLATE_TIMEOUT", 300.0),
        temperature=_env_float("VOICE_TRANSLATE_TEMPERATURE", 0.2),
        think=_env_bool("VOICE_TRANSLATE_THINK", False),
    )
    preprocess = PreprocessConfig(
        denoise_prop_decrease=_env_float("VOICE_DENOISE_PROP_DECREASE", 0.8),
        vocal_model=_env_str("VOICE_DEMUCS_MODEL", "htdemucs"),
        vocal_timeout_seconds=_env_float("VOICE_DEMUCS_TIMEOUT", 1800.0),
    )

    return Settings(
        project_root=root,
        models_dir=models_dir,
        data_dir=data_dir,
        outputs_dir=outputs_dir,
        samples_dir=samples_dir,
        default_model=_env_str("VOICE_DEFAULT_MODEL", "faster-whisper-large-v3-turbo"),
        device=_env_str("VOICE_DEVICE", "auto").lower(),
        compute_type=_env_str("VOICE_COMPUTE_TYPE", "auto").lower(),
        beam_size=_env_int("VOICE_BEAM_SIZE", 5),
        cpu_threads=_env_int("VOICE_CPU_THREADS", 0),
        workers=max(1, _env_int("VOICE_WORKERS", 1)),
        max_cached_models=max(1, _env_int("VOICE_MAX_CACHED_MODELS", 1)),
        api_host=_env_str("VOICE_API_HOST", "127.0.0.1"),
        api_port=_env_int("VOICE_API_PORT", 8000),
        ui_api_url=_env_str("VOICE_API_URL", "http://127.0.0.1:8000"),
        vad=vad,
        translate=translate,
        preprocess=preprocess,
        no_speech_threshold=_env_float("VOICE_NO_SPEECH_THRESHOLD", 0.6),
        log_prob_threshold=_env_float("VOICE_LOG_PROB_THRESHOLD", -1.0),
    )