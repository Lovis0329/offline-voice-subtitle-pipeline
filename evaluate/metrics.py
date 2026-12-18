"""ASR 评测指标：文本归一化、编辑距离、CER / WER。

口径说明（与中文 / 英文 ASR 社区通行做法一致）：
- 中文 CER：按“字”计算，参考文本与识别文本都做归一化后求编辑距离（替换+删除+插入）总和 ÷ 参考总字数。
  归一化步骤：NFKC 全半角统一 → 英文小写 → 繁体转简体（OpenCC t2s，若已安装）→
  “百分之”记为 `%` → 中文数字与阿拉伯数字统一折算为阿拉伯数字（五千→5000、一五亿→1500000000、
  十九点六→19.6）→ 只保留汉字 / 字母 / 数字。
  （数字折算避免“五千米” vs “5000米”这类书写差异被误判为错误，默认两边同口径转换。）
- 英文 WER：按“词”计算，小写、去标点（含撇号）、按空白切词，
  编辑距离总和 ÷ 参考总词数。
"""
from __future__ import annotations

import re
import unicodedata
from fractions import Fraction
from typing import Iterable, Sequence

try:  # 繁→简转换（opencc-python-reimplemented）；未安装时跳过该步骤
    from opencc import OpenCC

    _OPENCC_T2S = OpenCC("t2s")
except Exception:  # noqa: BLE001
    _OPENCC_T2S = None

# ---------------------------------------------------------------- 中文数字折算
_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_BIG_UNITS = {"万": 10 ** 4, "亿": 10 ** 8}
_NUM_CHARS = "0123456789." + "".join(_DIGITS) + "".join(_SMALL_UNITS) + "".join(_BIG_UNITS) + "点"
_NUM_RUN_RE = re.compile(f"[{re.escape(_NUM_CHARS)}]+")


def _digit_value(ch: str) -> int:
    return int(ch) if ch.isdigit() else _DIGITS[ch]


def _parse_digit_string(s: str) -> int:
    """纯数字序列（无单位）：'15'→15，'一五'→15，'零七'→7。"""
    if not s:
        return 0
    return int("".join(str(_digit_value(c)) for c in s))


def _parse_section(s: str) -> int:
    """解析不含万/亿的一节（可能有十/百/千），如 '三千'→3000、'二十三'→23、'十五'→15。"""
    if not s:
        return 0
    if not any(c in _SMALL_UNITS for c in s):
        return _parse_digit_string(s)
    total = 0
    buf = ""
    for c in s:
        if c in _SMALL_UNITS:
            val = _parse_digit_string(buf) if buf else 1  # '十五' 的 '十' 隐含系数 1
            total += val * _SMALL_UNITS[c]
            buf = ""
        else:
            buf += str(_digit_value(c))
    if buf:
        total += _parse_digit_string(buf)
    return total


def _parse_zh_number(s: str) -> "Fraction":
    """解析含万/亿/小数点的中文或混合数字（'3.5亿'、'三亿五千万'、'十九点六'），返回精确分数。"""
    for big in ("亿", "万"):
        idx = s.find(big)
        if idx != -1:
            left, right = s[:idx], s[idx + 1:]
            left_val = _parse_zh_number(left) if left else Fraction(1)
            right_val = _parse_zh_number(right) if right else Fraction(0)
            return left_val * _BIG_UNITS[big] + right_val
    if "点" in s or "." in s:
        sep = "点" if "点" in s else "."
        int_part, frac_part = s.split(sep, 1)
        int_val = _parse_section(int_part) if int_part else 0
        frac_digits = "".join(str(_digit_value(c)) for c in frac_part)
        if not frac_digits:
            return Fraction(int_val)
        return Fraction(int_val) + Fraction(int(frac_digits), 10 ** len(frac_digits))
    return Fraction(_parse_section(s))


def _format_number(v: "Fraction") -> str:
    """分数格式化为十进制字符串（整数不带小数点；分母为 10^k 的小数精确展开）。"""
    if v.denominator == 1:
        return str(v.numerator)
    k, d = 0, v.denominator
    while d % 10 == 0:
        d //= 10
        k += 1
    if d != 1:
        return str(float(v))
    num = v.numerator
    sign = "-" if num < 0 else ""
    num = abs(num)
    int_part, rem = divmod(num, 10 ** k)
    return f"{sign}{int_part}.{rem:0{k}d}"


def _convert_num_run(match: re.Match) -> str:
    """把一段连续的数字字符（中文/阿拉伯/小数点混合）转成阿拉伯数字规范写法。"""
    s = match.group(0)
    # 纯标点（如单独的小数点）不转换，避免把句号变成 0
    if not any(c.isdigit() or c in _DIGITS or c in _SMALL_UNITS or c in _BIG_UNITS for c in s):
        return s
    try:
        return _format_number(_parse_zh_number(s))
    except (KeyError, ValueError, ZeroDivisionError):
        return s  # 极端异常输入保持原样，不让评测中断


# ---------------------------------------------------------------- 归一化
def normalize_zh(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    if _OPENCC_T2S is not None:
        text = _OPENCC_T2S.convert(text)
    text = text.replace("百分之", "%")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 去掉千分位逗号：1,000 → 1000
    text = _NUM_RUN_RE.sub(_convert_num_run, text)
    return "".join(ch for ch in text if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum())


def normalize_en(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = text.replace("'", "").replace("’", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Levenshtein 编辑距离（替换/删除/插入代价均为 1），O(len(ref)*len(hyp))。"""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def cer(references: Iterable[str], hypotheses: Iterable[str]) -> dict:
    """语料级中文 CER（按字）。返回 cer / errors / ref_len / utterances。"""
    refs = list(references)
    hyps = list(hypotheses)
    if len(refs) != len(hyps):
        raise ValueError("references 与 hypotheses 数量不一致")
    errors = 0
    ref_len = 0
    for ref, hyp in zip(refs, hyps):
        r = normalize_zh(ref)
        h = normalize_zh(hyp)
        ref_len += len(r)
        errors += edit_distance(r, h)
    return {
        "cer": round(errors / ref_len, 4) if ref_len else 0.0,
        "errors": errors,
        "ref_len": ref_len,
        "utterances": len(refs),
    }


def wer(references: Iterable[str], hypotheses: Iterable[str]) -> dict:
    """语料级英文 WER（按词）。返回 wer / errors / ref_words / utterances。"""
    refs = list(references)
    hyps = list(hypotheses)
    if len(refs) != len(hyps):
        raise ValueError("references 与 hypotheses 数量不一致")
    errors = 0
    ref_words = 0
    for ref, hyp in zip(refs, hyps):
        r = normalize_en(ref).split()
        h = normalize_en(hyp).split()
        ref_words += len(r)
        errors += edit_distance(r, h)
    return {
        "wer": round(errors / ref_words, 4) if ref_words else 0.0,
        "errors": errors,
        "ref_words": ref_words,
        "utterances": len(refs),
    }