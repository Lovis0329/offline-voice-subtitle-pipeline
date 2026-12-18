"""调用本机 Ollama 做字幕逐句翻译（默认中文→英文）。

设计要点：
- 按字幕段批量翻译（默认 12 条/次），带编号严格对齐，解析失败自动二分拆小重试；
- 带缓存（cache_key = sha1(model + 原文)），断点续传时已翻译的句子不会重复请求；
- 只依赖 requests，不引入额外重依赖，保持纯离线。
"""
from __future__ import annotations

import hashlib
import re

import requests

from .config import TranslateConfig


class TranslationError(RuntimeError):
    """翻译相关错误。"""


_SYS_PROMPT = (
    "You are a professional subtitle translator. Translate each numbered Chinese line into natural, "
    "concise English suitable for subtitles. Keep the same numbering and output ONLY the translated "
    "lines in the format 'N. translation', one per line. Do not add explanations, notes, or extra lines."
)

_LINE_RE = re.compile(r"^\s*(\d+)\s*[\.、:：\)]\s*(.+?)\s*$")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S)


def cache_key(model: str, text: str) -> str:
    """翻译缓存的 key：模型名 + 原文。"""
    return hashlib.sha1((model + "\n" + text.strip()).encode("utf-8")).hexdigest()


class OllamaTranslator:
    """Ollama /api/chat 的轻量客户端。"""

    def __init__(self, cfg: TranslateConfig):
        self.cfg = cfg
        self._session = requests.Session()

    # ---------- 可用性 ----------
    def list_models(self) -> list[str]:
        try:
            r = self._session.get(f"{self.cfg.ollama_host}/api/tags", timeout=5)
            r.raise_for_status()
            return [m.get("name", "") for m in r.json().get("models", [])]
        except Exception:  # noqa: BLE001
            return []

    def is_available(self, models: list[str] | None = None) -> bool:
        """Ollama 服务可访问且配置的模型已安装。

        models 可传入已取得的 list_models() 结果，避免同一请求内重复访问 Ollama
        （Ollama 未启动时 Windows 每次拒连要等约 2 秒）。
        """
        if models is None:
            models = self.list_models()
        if not models:
            return False
        target = self.cfg.model
        base = target.split(":")[0]
        return any(m == target or m.split(":")[0] == base for m in models)

    # ---------- 请求 ----------
    def _post(self, payload: dict) -> str:
        try:
            r = self._session.post(
                f"{self.cfg.ollama_host}/api/chat", json=payload, timeout=self.cfg.timeout_seconds
            )
            if r.status_code == 400 and "think" in r.text.lower():
                # 某些模型不接受 think 参数，去掉后重试一次
                payload = {k: v for k, v in payload.items() if k != "think"}
                r = self._session.post(
                    f"{self.cfg.ollama_host}/api/chat", json=payload, timeout=self.cfg.timeout_seconds
                )
            r.raise_for_status()
            return r.json().get("message", {}).get("content", "") or ""
        except requests.RequestException as e:
            raise TranslationError(
                f"调用 Ollama 失败（{self.cfg.ollama_host}，模型 {self.cfg.model}）: {e}"
            ) from e

    def _chat(self, texts: list[str]) -> str:
        lines = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
        payload = {
            "model": self.cfg.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": _SYS_PROMPT},
                {"role": "user", "content": lines},
            ],
            "options": {"temperature": self.cfg.temperature},
            "keep_alive": self.cfg.keep_alive,
            "think": self.cfg.think,
        }
        return self._post(payload)

    # ---------- 解析 ----------
    @staticmethod
    def _parse(content: str, expected: int) -> list[str] | None:
        """解析 '1. xxx' 编号行；条数或编号不匹配返回 None。"""
        content = _THINK_RE.sub("", content or "").strip()
        got: dict[int, str] = {}
        for line in content.splitlines():
            m = _LINE_RE.match(line)
            if m:
                got[int(m.group(1))] = m.group(2).strip()
        if len(got) != expected:
            return None
        if not all(i in got and got[i] for i in range(1, expected + 1)):
            return None
        return [got[i] for i in range(1, expected + 1)]

    # ---------- 翻译 ----------
    def translate_batch(self, texts: list[str]) -> list[str]:
        """翻译一小批文本，严格保证输出条数与顺序对齐；解析失败时二分拆小重试。"""
        if not texts:
            return []
        content = self._chat(texts)
        parsed = self._parse(content, len(texts))
        if parsed is not None:
            return parsed
        if len(texts) == 1:
            raise TranslationError(f"无法解析翻译结果: {content[:200]!r}")
        mid = len(texts) // 2
        return self.translate_batch(texts[:mid]) + self.translate_batch(texts[mid:])


def translate_texts(translator: OllamaTranslator, texts: list[str], cache: dict[str, str], on_batch=None) -> list[str]:
    """带缓存的批量翻译。

    cache: {cache_key: 译文}，原地更新，由调用方负责持久化。
    on_batch(done, total): 每翻译完一批回调一次（用于更新进度 / 落盘）。
    """
    model = translator.cfg.model
    results: list[str] = [""] * len(texts)
    pending: list[int] = []
    for i, t in enumerate(texts):
        k = cache_key(model, t)
        if cache.get(k):
            results[i] = cache[k]
        else:
            pending.append(i)

    total = len(texts)
    done = total - len(pending)
    batch_size = max(1, translator.cfg.batch_size)
    for start in range(0, len(pending), batch_size):
        idxs = pending[start:start + batch_size]
        translations = translator.translate_batch([texts[i] for i in idxs])
        for i, tr in zip(idxs, translations):
            tr = tr.strip()
            cache[cache_key(model, texts[i])] = tr
            results[i] = tr
        done += len(idxs)
        if on_batch is not None:
            on_batch(done, total)
    return results