"""分段级 checkpoint：每转写完一个 VAD 块就把结果原子写盘，支持断点续传。

checkpoint.json 结构：
{
  "version": 1,
  "fingerprint": "…",           # 由音频哈希 + 模型 + 转写参数生成；不一致说明配置变了，整份作废重来
  "language": "zh" | null,      # 首块识别出的语言，后续块复用，保证语言一致
  "done": {
    "0": {
      "segments": [{"start": 0.0, "end": 3.9, "text": "…"}, …],  # 时间已是整段音频的全局时间（秒）
      "text": "…",
      "elapsed": 1.23
    }
  }
}
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .utils import atomic_write_json, read_json

CHECKPOINT_VERSION = 1


def make_fingerprint(
    *,
    file_sha256: str,
    model: str,
    language: str,
    beam_size: int,
    vad: dict,
    translate: bool,
    translate_model: str | None,
    chunk_plan: list[dict] | None = None,
    hotwords: str = "",
    preprocess: dict | None = None,
) -> str:
    """生成 checkpoint 指纹：任意影响结果的因素变化，旧进度都不再可信。

    chunk_plan：本次实际采用的转写块计划（起止时间）。VAD 回退策略变化导致分块变化时，
    指纹随之变化，避免把旧分块的转写结果套到新分块上。
    hotwords / preprocess：术语提示与可选预处理开关都会改变转写输入/解码提示。
    """
    plan_repr = [[round(float(c["start"]), 3), round(float(c["end"]), 3)] for c in (chunk_plan or [])]
    payload = json.dumps(
        {
            "file": file_sha256,
            "model": model,
            "language": language,
            "beam_size": beam_size,
            "vad": vad,
            "translate": translate,
            "translate_model": translate_model or "",
            "hotwords": hotwords or "",
            "preprocess": preprocess or {},
            "chunk_plan_sha": hashlib.sha256(json.dumps(plan_repr).encode("utf-8")).hexdigest()[:16],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class ChunkCheckpoint:
    """某任务的块级转写进度。"""

    def __init__(self, path: str | Path, fingerprint: str):
        self.path = Path(path)
        self.fingerprint = fingerprint
        data = read_json(self.path) or {}
        if data.get("version") != CHECKPOINT_VERSION or data.get("fingerprint") != fingerprint:
            data = {"version": CHECKPOINT_VERSION, "fingerprint": fingerprint, "language": None, "done": {}}
        self.language: str | None = data.get("language")
        self.done: dict[str, dict] = data.get("done", {})

    # ---------- 持久化 ----------
    def save(self) -> None:
        atomic_write_json(
            self.path,
            {
                "version": CHECKPOINT_VERSION,
                "fingerprint": self.fingerprint,
                "language": self.language,
                "done": self.done,
            },
        )

    # ---------- 查询 ----------
    def is_done(self, index: int) -> bool:
        return str(index) in self.done

    def count_done(self) -> int:
        return len(self.done)

    # ---------- 写入 ----------
    def set_language(self, language: str | None) -> None:
        if language and not self.language:
            self.language = language
            self.save()

    def mark_done(self, index: int, segments: list[dict], elapsed: float, language: str | None = None) -> None:
        """记录第 index 块的结果并立即落盘。segments 的 start/end 需为全局时间。"""
        if language and not self.language:
            self.language = language
        text = " ".join(s["text"].strip() for s in segments if s.get("text", "").strip())
        self.done[str(index)] = {
            "segments": segments,
            "text": text,
            "elapsed": round(float(elapsed), 3),
        }
        self.save()

    # ---------- 汇总 ----------
    def merged_segments(self) -> list[dict]:
        """按块顺序拼接全部已完成的 segments，按时间排序并重新编号。"""
        out: list[dict] = []
        for key in sorted(self.done, key=int):
            out.extend(self.done[key].get("segments", []))
        out.sort(key=lambda s: (s["start"], s["end"]))
        for i, s in enumerate(out):
            s["index"] = i
        return out

    def total_elapsed(self) -> float:
        return sum(float(v.get("elapsed", 0.0)) for v in self.done.values())