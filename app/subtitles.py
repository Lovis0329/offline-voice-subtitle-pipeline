"""字幕与文本导出：SRT / VTT / 中英双语 / 纯文本，含智能断行与过长字幕段拆分。

- 中文按 ~20 字/行断行（优先在标点后），英文按 ~42 字符/行用 textwrap 断行；
- Whisper 偶尔会输出一条特别长的段：先按标点拆成多条字幕段，时长按字符数比例分配，
  这样翻译、时间轴都能逐条对齐。
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

CJK_MAX_CHARS_PER_LINE = 20
LATIN_MAX_CHARS_PER_LINE = 42
LONG_CUE_SPLIT_CHARS = 36          # 单条字幕原文超过该长度时按标点拆成多条

_PUNCT_END = "，。！？；：、,.!?;:"
_PIECE_RE = re.compile(r"[^，。！？；：、,.!?;:]*[，。！？；：、,.!?;:]+|[^，。！？；：、,.!?;:]+")


# ---------------------------------------------------------------- 时间格式
def format_ts(seconds: float, sep: str = ",") -> str:
    """秒 → HH:MM:SS,mmm（SRT 用逗号）或 HH:MM:SS.mmm（VTT 用点）。"""
    if seconds < 0:
        seconds = 0.0
    ms_total = int(round(seconds * 1000))
    h, ms_total = divmod(ms_total, 3600_000)
    m, ms_total = divmod(ms_total, 60_000)
    s, ms = divmod(ms_total, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


# ---------------------------------------------------------------- 断行
def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


# 连续拉丁记号（英文单词、缩写、数字、URL 片段等）在按字数硬切时保持完整
_LATIN_WORD_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.'/#+@")


def _split_keeping_latin_words(text: str, max_len: int) -> list[str]:
    """按 max_len 切分文本，但不切断连续的拉丁单词/缩写/数字（中英混排无标点长句）。"""
    if max_len <= 0 or len(text) <= max_len:
        return [text]
    pieces: list[str] = []
    start = 0
    n = len(text)
    while n - start > max_len:
        cut = start + max_len
        # 切口落在连续拉丁记号内部时，回退到该记号开头（避免 Streamlit → Strea / mlit）
        if cut < n and text[cut - 1] in _LATIN_WORD_CHARS and text[cut] in _LATIN_WORD_CHARS:
            word_start = cut
            while word_start > start and text[word_start - 1] in _LATIN_WORD_CHARS:
                word_start -= 1
            if word_start > start:  # 超长记号（如长 URL）只能按上限硬切
                cut = word_start
        pieces.append(text[start:cut])
        start = cut
    if start < n:
        pieces.append(text[start:])
    return pieces


def _wrap_cjk(text: str, max_len: int) -> list[str]:
    text = text.strip()
    if len(text) <= max_len:
        return [text] if text else []
    parts = [p.strip() for p in _PIECE_RE.findall(text) if p.strip()]
    lines: list[str] = []
    cur = ""
    for p in parts:
        if len(cur) + len(p) <= max_len:
            cur += p
            continue
        if cur:
            lines.append(cur)
            cur = ""
        chunks = _split_keeping_latin_words(p, max_len)
        lines.extend(chunks[:-1])
        cur = chunks[-1] if chunks else ""
    if cur:
        lines.append(cur)
    return lines or [text]


def _wrap_latin(text: str, max_len: int) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    return textwrap.wrap(text, width=max_len, break_long_words=False, break_on_hyphens=False) or [text]


def wrap_text(text: str, max_len: int | None = None) -> list[str]:
    """把一段字幕文本断成多行：含中文走中文规则，否则走英文规则。"""
    if not text or not text.strip():
        return []
    if _has_cjk(text):
        return _wrap_cjk(text, max_len or CJK_MAX_CHARS_PER_LINE)
    return _wrap_latin(text, max_len or LATIN_MAX_CHARS_PER_LINE)


# ---------------------------------------------------------------- 长段拆分
def _join_pieces(a: str, b: str) -> str:
    """拼接两个文本片段：中文直接相连，英文/拉丁文本补一个空格。"""
    if not a:
        return b
    if not b:
        return a
    if _has_cjk(a) or _has_cjk(b):
        return a + b
    return a + " " + b


def _split_text_pieces(text: str, max_chars: int) -> list[str]:
    """按标点切分并贪心打包成 ≤ max_chars 的若干段。

    单个片段本身超长时：中文按字符硬切；英文按单词边界折行（textwrap）。
    """
    raw = [p.strip() for p in _PIECE_RE.findall(text) if p.strip()]
    pieces: list[str] = []
    cur = ""
    for p in raw:
        if len(_join_pieces(cur, p)) <= max_chars:
            cur = _join_pieces(cur, p)
            continue
        if cur:
            pieces.append(cur)
            cur = ""
        if len(p) <= max_chars:
            cur = p
            continue
        if _has_cjk(p):
            chunks = _split_keeping_latin_words(p, max_chars)
            pieces.extend(chunks[:-1])
            cur = chunks[-1] if chunks else ""
        else:
            wrapped = textwrap.wrap(p, width=max_chars, break_long_words=False, break_on_hyphens=False)
            pieces.extend(wrapped[:-1])
            cur = wrapped[-1] if wrapped else ""
    if cur:
        pieces.append(cur)
    return pieces or [text]


def split_long_segments(segments: list[dict], max_chars: int = LONG_CUE_SPLIT_CHARS) -> list[dict]:
    """把文本过长的段按标点拆成多条字幕段，时长按字符数占比分配。

    中文超过 max_chars（默认 36 字）才拆；英文按约 2.3 倍字符数（≈83 字符，两行字幕）为阈值。
    输入: [{"start", "end", "text"}, ...]
    输出: 新列表（不修改入参），每条 {"start", "end", "text"}，时间升序。
    """
    out: list[dict] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start, end = float(seg["start"]), float(seg["end"])
        limit = max_chars if _has_cjk(text) else int(max_chars * 2.3)
        if len(text) <= limit:
            out.append({"start": round(start, 3), "end": round(end, 3), "text": text})
            continue
        pieces = _split_text_pieces(text, limit)
        if len(pieces) <= 1:
            out.append({"start": round(start, 3), "end": round(end, 3), "text": text})
            continue
        total_chars = sum(len(p) for p in pieces) or 1
        duration = max(0.0, end - start)
        acc = 0
        cur = start
        for j, p in enumerate(pieces):
            acc += len(p)
            t_end = end if j == len(pieces) - 1 else start + duration * acc / total_chars
            out.append({"start": round(cur, 3), "end": round(max(t_end, cur), 3), "text": p})
            cur = t_end
    return out


# ---------------------------------------------------------------- 字幕生成
def build_cues(segments: list[dict], translations: list[str] | None = None) -> list[dict]:
    """合并原文/译文并完成断行，生成 cue 列表。"""
    cues: list[dict] = []
    for i, seg in enumerate(segments):
        src_lines = wrap_text(seg.get("text", ""))
        if not src_lines:
            continue
        tr = ""
        if translations and i < len(translations):
            tr = (translations[i] or "").strip()
        cues.append({
            "start": float(seg["start"]),
            "end": float(seg["end"]),
            "src_lines": src_lines,
            "tr_lines": wrap_text(tr) if tr else [],
        })
    return cues


def to_srt(cues: list[dict], *, bilingual: bool = False, translation_only: bool = False) -> str:
    """生成 SRT 文本。bilingual=True 时每条为“原文行 + 译文行”；translation_only=True 只输出译文。"""
    blocks: list[str] = []
    idx = 0
    for c in cues:
        if translation_only:
            lines = c["tr_lines"]
        elif bilingual:
            lines = c["src_lines"] + c["tr_lines"]
        else:
            lines = c["src_lines"]
        if not lines:
            continue
        idx += 1
        blocks.append(
            f"{idx}\n{format_ts(c['start'])} --> {format_ts(c['end'])}\n" + "\n".join(lines)
        )
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def to_vtt(cues: list[dict], *, bilingual: bool = True) -> str:
    """生成 WebVTT 文本。"""
    blocks: list[str] = []
    for c in cues:
        lines = c["src_lines"] + (c["tr_lines"] if bilingual else [])
        if not lines:
            continue
        blocks.append(
            f"{format_ts(c['start'], '.')} --> {format_ts(c['end'], '.')}\n" + "\n".join(lines)
        )
    return "WEBVTT\n\n" + ("\n\n".join(blocks) + "\n" if blocks else "")


def to_plain_text(segments: list[dict], translations: list[str] | None = None) -> str:
    """纯文本转写稿；有译文时原文与译文交替成行。"""
    lines: list[str] = []
    for i, seg in enumerate(segments):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        lines.append(text)
        if translations and i < len(translations) and translations[i].strip():
            lines.append(translations[i].strip())
    return "\n".join(lines) + ("\n" if lines else "")


def export_all(
    outputs_dir: str | Path,
    job_id: str,
    stem: str,
    segments: list[dict],
    translations: list[str] | None = None,
) -> dict[str, str]:
    """把转写结果导出为全部字幕/文本文件。

    返回 {kind: 相对 outputs_dir 的路径}，kind ∈ source_srt / bilingual_srt / bilingual_vtt / en_srt / txt。
    没有任何有效字幕（静音 / 未检出语音 / 有效文本全为空白）时不写出文件，返回空字典——
    避免生成 0 字节的 SRT（外部解析器如 pysubs2 会报 “No suitable formats”）。
    """
    cues = build_cues(segments, translations)
    if not cues:
        return {}

    outputs_dir = Path(outputs_dir)
    out_dir = outputs_dir / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {
        "source_srt": out_dir / f"{stem}.source.srt",
        "bilingual_srt": out_dir / f"{stem}.bilingual.srt",
        "bilingual_vtt": out_dir / f"{stem}.bilingual.vtt",
        "txt": out_dir / f"{stem}.txt",
    }
    if translations is not None:
        files["en_srt"] = out_dir / f"{stem}.en.srt"

    files["source_srt"].write_text(to_srt(cues, bilingual=False), encoding="utf-8")
    files["bilingual_srt"].write_text(to_srt(cues, bilingual=True), encoding="utf-8")
    files["bilingual_vtt"].write_text(to_vtt(cues, bilingual=True), encoding="utf-8")
    if "en_srt" in files:
        files["en_srt"].write_text(to_srt(cues, bilingual=False, translation_only=True), encoding="utf-8")
    files["txt"].write_text(to_plain_text(segments, translations), encoding="utf-8")

    return {k: p.relative_to(outputs_dir).as_posix() for k, p in files.items()}