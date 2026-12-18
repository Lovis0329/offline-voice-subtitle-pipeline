"""VAD 分段与“VAD 漏检回退能量切分”的单元测试（纯离线，不依赖 GPU）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audio import TARGET_SAMPLE_RATE as SR  # noqa: E402
from app.config import VadConfig  # noqa: E402
from app.vad import build_energy_chunks, plan_chunks  # noqa: E402


def _tone(seconds: float, freq: float = 440.0, amp: float = 0.5) -> np.ndarray:
    """生成一段正弦波（模拟“有声音但不是语音”的音频，如音乐/伴奏）。"""
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _assert_contiguous_full_cover(chunks: list[dict], total: float, max_chunk: float) -> None:
    assert chunks, "应至少切出 1 块"
    assert chunks[0]["start"] == pytest.approx(0.0, abs=1e-3)
    assert chunks[-1]["end"] == pytest.approx(total, abs=2e-3)
    for a, b in zip(chunks, chunks[1:]):
        assert b["start"] == pytest.approx(a["end"], abs=2e-3)  # 首尾相接、无空洞
    for i, c in enumerate(chunks):
        assert c["index"] == i
        assert 0 < c["duration"] <= max_chunk + 1e-3
        assert c["duration"] == pytest.approx(c["end"] - c["start"], abs=2e-3)


def test_build_energy_chunks_covers_full_audio_and_respects_max():
    total = 62.0
    audio = _tone(total)
    chunks = build_energy_chunks(audio, max_chunk_seconds=25.0)
    _assert_contiguous_full_cover(chunks, total, 25.0)
    assert len(chunks) == 3  # 25 + 25 + 12 左右


def test_build_energy_chunks_cuts_at_energy_valley():
    """在窗口末尾 5s 的搜索范围里放一处静音帧，刀口应落在该帧末尾而不是硬切。"""
    total = 60.0
    audio = _tone(total)
    frame = int(0.05 * SR)
    for sec in (22.0, 44.0):  # 第 1 刀搜索范围 [20,25]，第 2 刀搜索范围 [42.05,47.05]
        k = int(round(sec / 0.05))
        audio[k * frame:(k + 1) * frame] = 0.0
    chunks = build_energy_chunks(audio, max_chunk_seconds=25.0)
    assert chunks[0]["end"] == pytest.approx(22.05, abs=0.06)
    assert chunks[1]["end"] == pytest.approx(44.05, abs=0.06)
    _assert_contiguous_full_cover(chunks, total, 25.0)


def test_build_energy_chunks_short_audio_single_chunk():
    audio = _tone(6.0)
    chunks = build_energy_chunks(audio, max_chunk_seconds=25.0)
    assert len(chunks) == 1
    assert chunks[0]["start"] == 0.0 and chunks[0]["end"] == pytest.approx(6.0, abs=1e-3)


def test_plan_chunks_falls_back_on_loud_non_speech_audio():
    """持续响度足够但不是语音（无语音包络）→ Silero 几乎检不出 → 应回退为能量切分覆盖整段。"""
    audio = _tone(40.0)
    chunks, info = plan_chunks(audio, VadConfig())
    assert info["mode"] == "energy_fallback"
    assert info["fallback_chunks"] == len(chunks) >= 2
    assert info["vad_coverage"] < VadConfig().fallback_min_coverage
    assert info["rms_dbfs"] > VadConfig().fallback_min_rms_dbfs
    _assert_contiguous_full_cover(chunks, 40.0, 25.0)


def test_plan_chunks_silence_does_not_fallback():
    """纯静音不能回退（否则会凭空转写出幻觉字幕）。"""
    audio = np.zeros(int(30.0 * SR), dtype=np.float32)
    chunks, info = plan_chunks(audio, VadConfig())
    assert info["mode"] == "vad"
    assert chunks == []
    assert "fallback_chunks" not in info


def test_plan_chunks_short_audio_does_not_fallback():
    """短于 fallback_min_duration_s 的音频即使检不出语音也不回退（交给原有 VAD 逻辑）。"""
    audio = _tone(4.0)
    chunks, info = plan_chunks(audio, VadConfig())
    assert info["mode"] == "vad"
    assert all("fallback_chunks" not in info for _ in [0])