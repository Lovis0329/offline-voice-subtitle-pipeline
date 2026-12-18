"""离线语音转写与字幕生成流水线（app 包）。

导入本包时自动注册 Windows 下 pip 安装的 CUDA DLL 目录，
保证后续 import ctranslate2 / faster_whisper 可以正常在 GPU 上推理。
"""
from .cuda_env import ensure_cuda_dll_dirs

ensure_cuda_dll_dirs()

__version__ = "1.0.0"