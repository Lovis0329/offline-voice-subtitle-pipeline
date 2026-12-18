"""通用小工具：原子写 JSON、时间戳、文件哈希、文件名清洗。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def now_iso() -> str:
    """当前本地时间的 ISO 字符串（带时区，精确到秒）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: str | Path, default: Any = None) -> Any:
    """读取 JSON 文件；文件不存在或内容损坏时返回 default。"""
    p = Path(path)
    if not p.exists():
        return default
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def atomic_write_json(path: str | Path, obj: Any) -> None:
    """原子写入 JSON：先写同目录临时文件再 os.replace，避免中途崩溃产生半个文件。

    Windows 注意：若目标文件此刻正被其他线程/进程读取（例如前端每 2 秒轮询 /api/jobs 时
    后台 worker 同时保存进度），os.replace 可能抛 PermissionError（WinError 5/32）。
    这里对替换步骤做短暂退避重试（最多约 1.5 秒），既保持原子性又避免偶发失败。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        last_err: PermissionError | None = None
        for attempt in range(12):
            try:
                os.replace(tmp_name, p)
                last_err = None
                break
            except PermissionError as e:  # WinError 5 / 32：目标文件被占用
                last_err = e
                time.sleep(0.02 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """分块计算文件 sha256。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


_UNSAFE_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def safe_stem(name: str, max_len: int = 60) -> str:
    """把文件名主体清洗成跨平台安全的字符串（保留中文、字母、数字、-_.）。"""
    s = _UNSAFE_CHARS.sub("_", name).strip(" .")
    s = re.sub(r"\s+", "_", s)
    if len(s) > max_len:
        s = s[:max_len]
    return s or "audio"