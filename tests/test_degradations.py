"""受控音频退化函数单元测试（纯离线，不依赖 GPU）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate.degradations import (  # noqa: E402
    CONDITIONS, SR, add_white_noise, condition_rng, degrade, mix_at_snr, rms, telephone_band,
)


def _tone(freq: float, seconds: float, amp: float = 0.1) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_mix_at_snr_matches_target():
    speech = _tone(300.0, 2.0, amp=0.1)
    noise = _tone(5000.0, 2.0, amp=0.1)
    mixed = mix_at_snr(speech, noise, 10.0)
    noise_after = mixed.astype(np.float64) - speech.astype(np.float64)  # 未削波时可直接相减
    measured = 20 * np.log10(rms(speech) / rms(noise_after))
    assert measured == pytest.approx(10.0, abs=0.2)


def test_degrade_is_deterministic_and_keeps_length():
    x = _tone(220.0, 1.5, amp=0.2)
    for cond in CONDITIONS[1:]:
        a = degrade(x, cond, condition_rng("utt-1", cond), [x * 0.5, x * 0.4])
        b = degrade(x, cond, condition_rng("utt-1", cond), [x * 0.5, x * 0.4])
        assert a.shape == x.shape and a.dtype == np.float32
        assert np.isfinite(a).all()
        assert np.array_equal(a, b)
        assert np.max(np.abs(a)) <= 0.99 + 1e-5
        assert not np.array_equal(a, x)  # 确实发生了变化


def test_telephone_band_bandlimits_and_preserves_inband_amplitude():
    inband = telephone_band(_tone(1000.0, 2.0, amp=0.4))
    assert rms(inband) / rms(_tone(1000.0, 2.0, amp=0.4)) == pytest.approx(1.0, abs=0.03)

    below = telephone_band(_tone(150.0, 2.0, amp=0.4))
    assert rms(below) < 0.01

    spec = np.abs(np.fft.rfft(inband.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(inband), 1.0 / SR)
    assert float(spec[freqs > 4000].sum() / spec.sum()) < 1e-4


def test_babble_without_pool_falls_back_to_white_noise():
    x = _tone(300.0, 1.0, amp=0.1)
    a = degrade(x, "babble_5db", condition_rng("u", "babble_5db"), None)
    b = add_white_noise(x, 5.0, condition_rng("u", "babble_5db"))
    assert np.array_equal(a, b)


def test_unknown_condition_raises():
    with pytest.raises(ValueError):
        degrade(_tone(300.0, 0.2), "no_such_condition", condition_rng("u", "x"))