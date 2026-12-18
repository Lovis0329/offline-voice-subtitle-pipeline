"""多场景鲁棒性评测：额外真实语音数据的准备（下载 → 抽帧落盘 wav + manifest.json）。

两个数据集（都走 hf-mirror 的 parquet 转换分支，与 evaluate/datasets.py 相同的下载器）：
1. MINDS-14（PolyAI/minds14，zh-CN / en-US）：
   真实电话客服口语（用户向银行语音助手提出请求），原始音频为 8kHz 8bit μ-law 电话格式，
   带真实电话窄带与口语不流畅现象，用来衡量“真实电话/口语”场景。
2. ASCEND 测试集（CAiRE/ASCEND，main/test）：
   粤语-英文混合口语访谈（含粤语中文、中英混杂、纯英文三种句子，manifest 里带 group 字段），
   用来衡量“方言口音 + 中英混说 + 对话口语”场景；参考文本保留原始口语转写（含“呃”等）。
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from evaluate.datasets import DOWNLOAD_DIR, EVAL_DIR, _extract_audio_bytes, _extract_text, _log, download_file

MINDS_REPO = "PolyAI/minds14"
ASCEND_REPO = "CAiRE/ASCEND"

# 逻辑语言 -> (repo 内配置名, 目录/文件后缀, 下载文件名)
_MINDS_CFG = {
    "zh": ("zh-CN", "minds14_zh_cn", "minds14_zh_cn_train.parquet"),
    "en": ("en-US", "minds14_en_us", "minds14_en_us_train.parquet"),
}


def _resolve_parquet(repo: str, path: str) -> str:
    """hf-mirror 的 datasets-server 自动转换 parquet 分支地址。"""
    return f"https://hf-mirror.com/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/{path}"


def _guess_ext(data: bytes) -> str:
    if data[:4] == b"RIFF":
        return ".wav"
    if data[:4] == b"fLaC":
        return ".flac"
    return ".bin"


def ensure_minds14(lang: str, n: int = 120, seed: int = 42) -> list[dict]:
    """准备 MINDS-14 指定语言（"zh" 或 "en"）的 n 条电话口语样本。

    返回 manifest 列表：[{id, audio, text}]（audio 为相对数据集目录的路径）。
    原始 wav 字节原样落盘（μ-law 8kHz），评测时由 PyAV/ffmpeg 解码并重采样到 16k。
    """
    if lang not in _MINDS_CFG:
        raise ValueError(f"不支持的 MINDS-14 语言: {lang}")
    cfg_name, folder, fname = _MINDS_CFG[lang]
    ds_dir = EVAL_DIR / folder
    manifest_path = ds_dir / "manifest.json"
    if manifest_path.exists():
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(items) >= n:
            _log(f"MINDS-14 {cfg_name} 已存在（{len(items)} 条），直接复用")
            return items[:n]

    if (ds_dir / "utts").exists():
        shutil.rmtree(ds_dir / "utts")
    ds_dir.mkdir(parents=True, exist_ok=True)

    url = _resolve_parquet(MINDS_REPO, f"{cfg_name}/train/0000.parquet")
    parquet = download_file(url, DOWNLOAD_DIR / fname)

    import pyarrow.parquet as pq

    rows = pq.read_table(parquet).to_pylist()
    valid: list[tuple[int, dict, bytes, str]] = []
    for idx, row in enumerate(rows):
        data = _extract_audio_bytes(row.get("audio"))
        text = _extract_text(row)
        if not data or not text:
            continue
        valid.append((idx, row, data, text))
    _log(f"MINDS-14 {cfg_name}：parquet 共 {len(rows)} 行，有效 {len(valid)} 条，按 seed={seed} 抽取 {min(n, len(valid))} 条")
    idxs = sorted(random.Random(seed).sample(range(len(valid)), min(n, len(valid))))

    utts_dir = ds_dir / "utts"
    utts_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for k, vi in enumerate(idxs):
        row_idx, row, data, text = valid[vi]
        utt_id = f"minds14_{lang}_{k:04d}"
        ext = _guess_ext(data)
        (utts_dir / f"{utt_id}{ext}").write_bytes(data)
        items.append({
            "id": utt_id,
            "audio": f"utts/{utt_id}{ext}",
            "text": text,
            "source_row": row_idx,
            "source_path": str(row.get("path") or ""),
        })
    manifest_path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"MINDS-14 {cfg_name} 已落盘：{len(items)} 条 -> {ds_dir}")
    return items


def ensure_ascend(n: int = 150, seed: int = 42, min_chars: int = 6, min_duration: float = 1.0) -> list[dict]:
    """准备 ASCEND 测试集的中英混合口语样本（过滤掉“好的/呃”这类过短语气词句子）。

    返回 manifest 列表：[{id, audio, text, group}]，group ∈ {"zh", "mixed", "en"} 表示该句参考文本的类型。
    """
    ds_dir = EVAL_DIR / "ascend_test"
    manifest_path = ds_dir / "manifest.json"
    if manifest_path.exists():
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(items) >= n:
            _log(f"ASCEND 测试集已存在（{len(items)} 条），直接复用")
            return items[:n]

    if (ds_dir / "utts").exists():
        shutil.rmtree(ds_dir / "utts")
    ds_dir.mkdir(parents=True, exist_ok=True)

    url = _resolve_parquet(ASCEND_REPO, "main/test/0000.parquet")
    parquet = download_file(url, DOWNLOAD_DIR / "ascend_test.parquet")

    import pyarrow.parquet as pq

    rows = pq.read_table(parquet).to_pylist()
    valid: list[tuple[int, dict, bytes, str]] = []
    for idx, row in enumerate(rows):
        data = _extract_audio_bytes(row.get("audio"))
        text = _extract_text(row)
        dur = float(row.get("duration") or 0.0)
        if not data or not text or len(text) < min_chars or dur < min_duration:
            continue
        valid.append((idx, row, data, text))
    _log(f"ASCEND：parquet 共 {len(rows)} 行，过滤后（文本 ≥{min_chars} 字符且 ≥{min_duration}s）有效 {len(valid)} 条，"
         f"按 seed={seed} 抽取 {min(n, len(valid))} 条")
    idxs = sorted(random.Random(seed).sample(range(len(valid)), min(n, len(valid))))

    utts_dir = ds_dir / "utts"
    utts_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for k, vi in enumerate(idxs):
        row_idx, row, data, text = valid[vi]
        utt_id = f"ascend_{k:04d}"
        ext = _guess_ext(data)
        (utts_dir / f"{utt_id}{ext}").write_bytes(data)
        items.append({
            "id": utt_id,
            "audio": f"utts/{utt_id}{ext}",
            "text": text,
            "group": str(row.get("language") or ""),
            "source_row": row_idx,
            "duration_s": round(float(row.get("duration") or 0.0), 2),
        })
    manifest_path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"ASCEND 测试集已落盘：{len(items)} 条 -> {ds_dir}")
    return items