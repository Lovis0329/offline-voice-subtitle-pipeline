"""可选音频预处理：降噪（嘈杂/多人背景）与人声分离（带伴奏歌曲）。

两个能力都默认关闭，只在任务参数 preprocess 中显式启用时才运行：
- 降噪：noisereduce 谱门限降噪（numpy/scipy，CPU 运行，不占显存）；
- 人声分离：Demucs（htdemucs，PyTorch CPU）提取人声轨，适合歌曲 / 带背景音乐的音频。

依赖缺失时不会让主流程崩溃：API 层在创建任务时先拒绝并给出明确提示，
available_* 函数用于健康检查与前端开关的可用状态。
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .audio import TARGET_SAMPLE_RATE, convert_to_wav16k, read_wav16k, write_wav16k


class PreprocessError(RuntimeError):
    """音频预处理相关错误。"""


# ---------------------------------------------------------------- 能力探测
def denoise_available() -> bool:
    """是否已安装降噪依赖（noisereduce + scipy）。"""
    return importlib.util.find_spec("noisereduce") is not None and importlib.util.find_spec("scipy") is not None


def vocal_separation_available() -> bool:
    """是否已安装人声分离依赖（demucs + torch）。"""
    return importlib.util.find_spec("demucs") is not None and importlib.util.find_spec("torch") is not None


# ---------------------------------------------------------------- 降噪
def denoise_wav(src_wav: str | Path, dst_wav: str | Path, *, prop_decrease: float = 0.8) -> Path:
    """对 16k 单声道 WAV 做谱门限降噪，结果写入 dst_wav（16k 单声道 WAV）。

    prop_decrease: 降噪强度 0~1，默认 0.8；过大可能损伤人声，可在配置里调整。
    极短音频（<0.2s）或近静音直接复制，避免库内部窗口异常。
    """
    if not denoise_available():
        raise PreprocessError("未安装降噪依赖，请先执行：pip install noisereduce")
    import noisereduce as nr  # 延迟导入：未启用预处理时不影响启动速度

    audio = read_wav16k(src_wav)
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    if audio.size < int(TARGET_SAMPLE_RATE * 0.2) or rms < 1e-4:
        out = audio.copy()
    else:
        try:
            out = nr.reduce_noise(
                y=audio,
                sr=TARGET_SAMPLE_RATE,
                stationary=False,
                prop_decrease=float(prop_decrease),
            )
        except Exception as e:  # noqa: BLE001
            raise PreprocessError(f"降噪失败: {e}") from e
    if not isinstance(out, np.ndarray) or out.shape != audio.shape:
        out = np.asarray(out, dtype=np.float32).reshape(-1)
    return write_wav16k(dst_wav, out.astype(np.float32))


# ---------------------------------------------------------------- 人声分离
def separate_vocals_wav(
    src_path: str | Path,
    dst_wav: str | Path,
    *,
    model: str = "htdemucs",
    timeout_seconds: float = 1800.0,
    cache_dir: str | Path | None = None,
) -> Path:
    """用 Demucs 从原始音频提取人声轨 → 16k 单声道 WAV（dst_wav）。

    通过子进程调用 `python -m demucs --two-stems vocals`，避免 PyTorch 与主进程
    CTranslate2/CUDA 状态相互影响；模型权重默认缓存在 models/torch（cache_dir）。
    首次运行若本地无权重会联网下载（htdemucs 约 80MB），之后完全离线。
    """
    if not vocal_separation_available():
        raise PreprocessError("未安装人声分离依赖，请先执行：pip install demucs torch")

    src_path = Path(src_path)
    dst_wav = Path(dst_wav)
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if cache_dir is not None:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        env["TORCH_HOME"] = str(cache_path)

    with tempfile.TemporaryDirectory(prefix="voice_demucs_") as tmp:
        cmd = [
            sys.executable, "-m", "demucs",
            "--two-stems=vocals",
            "-n", model,
            "-d", "cpu",
            "-o", tmp,
            str(src_path),
        ]
        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(timeout_seconds),
                env=env,
            )
        except subprocess.TimeoutExpired as e:
            raise PreprocessError(f"人声分离超时（>{timeout_seconds:.0f}s），可换更短音频或增大 VOICE_DEMUCS_TIMEOUT") from e
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "").strip()[-800:]
            raise PreprocessError(f"Demucs 人声分离失败（exit={r.returncode}）: {tail}")

        candidates = sorted(Path(tmp).rglob("vocals.wav"))
        if not candidates:
            raise PreprocessError("Demucs 运行完成但未找到 vocals.wav 输出")
        return convert_to_wav16k(candidates[0], dst_wav)