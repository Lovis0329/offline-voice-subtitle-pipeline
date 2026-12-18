"""可控音频退化（用于鲁棒性评测）：同一批干净人声叠加可复现的“难条件”。

支持 6 种退化 + 干净对照（clean）：
- white_noise_10db / white_noise_0db：高斯白噪声，按语音 RMS 设定信噪比 SNR；
- babble_5db：多人背景声（随机挑选 3 条其他人的语音拼接循环），模拟多人嘈杂环境；
- reverb_rt60_0.6：合成房间脉冲响应（指数衰减白噪声，RT60=0.6s，直达声 + 混响尾）卷积，模拟远场混响；
- telephone_8k：300–3400 Hz 带通 + 16k→8k→16k 频域重采样往返，模拟传统电话窄带信道；
- bgm_5db：合成背景音乐（四和弦正弦 + 简单鼓点）按 SNR 5dB 混入，模拟带背景音乐的节目/短视频。

所有随机性均由 (seed, item_id, condition) 决定 → 每次运行生成的退化音频完全一致、可复现。
"""
from __future__ import annotations

import hashlib

import numpy as np

SR = 16000

CONDITION_LABELS: dict[str, str] = {
    "clean": "干净原声（对照）",
    "white_noise_10db": "加性白噪声 SNR 10 dB",
    "white_noise_0db": "加性白噪声 SNR 0 dB",
    "babble_5db": "多人背景声（babble）SNR 5 dB",
    "reverb_rt60_0.6": "房间混响（合成 RIR，RT60=0.6 s）",
    "telephone_8k": "电话窄带（300–3400 Hz + 8 kHz 采样往返）",
    "bgm_5db": "合成音乐背景（和弦 + 鼓点）SNR 5 dB",
}
CONDITIONS = list(CONDITION_LABELS.keys())


def condition_rng(item_id: str, condition: str, seed: int = 0) -> np.random.Generator:
    """为 (seed, item_id, condition) 生成确定性的随机数发生器。"""
    h = hashlib.sha256(f"{seed}|{item_id}|{condition}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "big"))


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """把 noise 按目标 SNR（相对 speech 的 RMS）缩放后叠加；整体峰值超 0.99 时等比缩放防削波。"""
    speech = np.asarray(speech, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    rs, rn = rms(speech), rms(noise)
    if rs < 1e-9 or rn < 1e-9:
        return speech.astype(np.float32).copy()
    noise = noise * (rs / (10.0 ** (snr_db / 20.0)) / rn)
    y = speech + noise
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def add_white_noise(speech: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(len(speech))
    return mix_at_snr(speech, noise, snr_db)


def add_babble(speech: np.ndarray, snr_db: float, pool: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """多人背景声：从干扰说话人池里随机取 3 条语音拼起来循环铺满整段，再按 SNR 混入。"""
    if not pool:
        return add_white_noise(speech, snr_db, rng)
    k = min(3, len(pool))
    picked = rng.choice(len(pool), size=k, replace=False)
    noise = np.concatenate([np.asarray(pool[int(j)], dtype=np.float64) for j in picked])
    if noise.size == 0:
        return add_white_noise(speech, snr_db, rng)
    noise = np.resize(noise, len(speech))  # 循环平铺到与语音等长
    return mix_at_snr(speech, noise, snr_db)


def _make_rir(rt60: float, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """合成房间脉冲响应：直达声（单位脉冲）+ 指数衰减白噪声混响尾（能量归一化）。"""
    n = max(1, int(rt60 * sr))
    t = np.arange(n) / sr
    h = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60)  # 60 dB 衰减时间 = RT60
    h = h / (np.sqrt(np.sum(h * h)) + 1e-12)
    return np.concatenate([[1.0], 0.5 * h])  # 直达声:混响尾 ≈ 6 dB 能量比


def add_reverb(speech: np.ndarray, rt60: float, rng: np.random.Generator) -> np.ndarray:
    h = _make_rir(rt60, rng)
    y = np.convolve(np.asarray(speech, dtype=np.float64), h)[: len(speech)]
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def _fft_resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """频域带限重采样（抽取/插值保持幅度不变）。"""
    n_in = len(x)
    if n_in == 0 or sr_in == sr_out:
        return np.asarray(x, dtype=np.float32).copy()
    n_out = max(1, int(round(n_in * sr_out / sr_in)))
    X = np.fft.rfft(np.asarray(x, dtype=np.float64))
    X_out = np.zeros(n_out // 2 + 1, dtype=complex)
    k = min(len(X), len(X_out))
    X_out[:k] = X[:k]
    if n_out < n_in:
        X_out[-1] = 0.0  # 抽取时 Nyquist bin 不保留，避免镜像
    y = np.fft.irfft(X_out, n=n_out) * (n_out / n_in)
    return y


def telephone_band(speech: np.ndarray, sr: int = SR) -> np.ndarray:
    """电话窄带信道模拟：300–3400 Hz 带通 → 8 kHz 采样 → 回到原采样率。"""
    x = np.asarray(speech, dtype=np.float64)
    n = len(x)
    if n == 0:
        return x.astype(np.float32)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec[(freqs < 300.0) | (freqs > 3400.0)] = 0.0
    xb = np.fft.irfft(spec, n=n)
    x8 = _fft_resample(xb, sr, 8000)
    x16 = _fft_resample(x8, 8000, sr)
    if len(x16) >= n:
        y = x16[:n]
    else:
        y = np.pad(x16, (0, n - len(x16)))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def synth_bgm(n: int, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """合成一段简单背景音乐（4 个三和弦循环 + 每拍低频/噪声鼓点），返回归一化 float64 数组。"""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    bpm = 96.0
    beat = 60.0 / bpm
    bar = beat * 4
    chords = [
        (261.63, 329.63, 392.00),  # C
        (220.00, 261.63, 329.63),  # Am
        (174.61, 220.00, 261.63),  # F
        (196.00, 246.94, 293.66),  # G
    ]
    y = np.zeros(n, dtype=np.float64)
    cycle = len(chords) * 2 * bar
    for k, (f1, f2, f3) in enumerate(chords):
        start = k * 2 * bar
        while start < n / sr:
            s0 = int(start * sr)
            s1 = min(n, int((start + 2 * bar) * sr))
            if s1 > s0:
                tt = np.arange(s1 - s0) / sr
                env = np.minimum(tt / 0.05, 1.0) * np.exp(-0.6 * tt)
                seg = (np.sin(2 * np.pi * f1 * tt) + 0.7 * np.sin(2 * np.pi * f2 * tt)
                       + 0.5 * np.sin(2 * np.pi * f3 * tt)) * env
                y[s0:s1] += 0.5 * seg
            start += cycle
    # 鼓点：偶数拍低频 kick，奇数拍衰减噪声 hat
    for b in range(int(np.ceil(n / sr / beat))):
        s0 = int(b * beat * sr)
        if s0 >= n:
            break
        ln = min(n - s0, int(0.09 * sr))
        tt = np.arange(ln) / sr
        if b % 2 == 0:
            y[s0:s0 + ln] += 0.55 * np.sin(2 * np.pi * 70.0 * tt) * np.exp(-35.0 * tt)
        else:
            y[s0:s0 + ln] += 0.25 * rng.standard_normal(ln) * np.exp(-45.0 * tt)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return y / (peak + 1e-12)


def add_bgm(speech: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    bgm = synth_bgm(len(speech), rng)
    return mix_at_snr(speech, bgm, snr_db)


def degrade(
    audio: np.ndarray,
    condition: str,
    rng: np.random.Generator,
    babble_pool: list[np.ndarray] | None = None,
) -> np.ndarray:
    """按条件名对 16kHz float32 单声道语音做退化，返回新的 float32 数组。"""
    audio = np.asarray(audio, dtype=np.float32)
    if condition == "clean":
        return audio.copy()
    if condition == "white_noise_10db":
        return add_white_noise(audio, 10.0, rng)
    if condition == "white_noise_0db":
        return add_white_noise(audio, 0.0, rng)
    if condition == "babble_5db":
        return add_babble(audio, 5.0, babble_pool or [], rng)
    if condition == "reverb_rt60_0.6":
        return add_reverb(audio, 0.6, rng)
    if condition == "telephone_8k":
        return telephone_band(audio)
    if condition == "bgm_5db":
        return add_bgm(audio, 5.0, rng)
    raise ValueError(f"未知退化条件: {condition}")