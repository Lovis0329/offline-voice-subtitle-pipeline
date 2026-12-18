"""Windows 下让 CTranslate2 找到 pip 安装的 CUDA 运行库（cuBLAS / cuDNN）。

pip 安装的 nvidia-*-cu12 包把 DLL 放在 <venv>/Lib/site-packages/nvidia/<lib>/bin 下，
这些目录默认不在进程的 DLL 搜索路径里，CTranslate2 加载时会报：
    Library cublas64_12.dll is not found or cannot be loaded

解决办法：在 import faster_whisper / ctranslate2 之前调用 ensure_cuda_dll_dirs()，
把这些目录加入 os.add_dll_directory 并前置到 PATH。非 Windows 或目录不存在时为空操作。
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

_initialized = False
# os.add_dll_directory 返回的句柄必须保留引用，否则被垃圾回收后目录会失效
_dll_handles: list = []


def ensure_cuda_dll_dirs() -> list[str]:
    """注册 pip 安装的 nvidia CUDA DLL 目录，返回实际添加的目录列表。"""
    global _initialized
    if _initialized:
        return []
    _initialized = True
    if os.name != "nt":
        return []

    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    dirs = sorted(glob.glob(str(site_packages / "nvidia" / "*" / "bin")))
    added: list[str] = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        try:
            _dll_handles.append(os.add_dll_directory(d))
        except OSError:
            pass
        path = os.environ.get("PATH", "")
        if d.lower() not in path.lower():
            os.environ["PATH"] = d + os.pathsep + path
        added.append(d)
    return added