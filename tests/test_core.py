"""核心模块单元测试（不依赖 GPU / 网络 / Ollama）。

运行：.venv\\Scripts\\python.exe -m pytest -q
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

# 允许从项目根目录运行 pytest 时直接 import app / evaluate
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import subtitles  # noqa: E402
from app.checkpoint import ChunkCheckpoint, make_fingerprint  # noqa: E402
from app.config import Settings, TranslateConfig, VadConfig  # noqa: E402
from app.jobs import JobStore  # noqa: E402
from app.translate import OllamaTranslator, cache_key, translate_texts  # noqa: E402
from app.utils import atomic_write_json, read_json, safe_stem  # noqa: E402


# ------------------------------------------------------------ utils
def test_atomic_write_json_roundtrip(tmp_path):
    p = tmp_path / "a" / "b.json"
    atomic_write_json(p, {"中文": "值", "n": 1})
    assert read_json(p) == {"中文": "值", "n": 1}
    assert read_json(tmp_path / "missing.json", default={"x": 1}) == {"x": 1}


def test_atomic_write_json_retries_on_permission_error(tmp_path, monkeypatch):
    """Windows 下目标文件被短暂占用时 os.replace 抛 PermissionError，应退避重试后成功。"""
    from app import utils as utils_mod

    real_replace = utils_mod.os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "拒绝访问。")
        return real_replace(src, dst)

    monkeypatch.setattr(utils_mod.os, "replace", flaky_replace)
    p = tmp_path / "job.json"
    atomic_write_json(p, {"status": "running"})
    assert calls["n"] == 3
    assert read_json(p) == {"status": "running"}
    assert list(tmp_path.glob("*.tmp")) == []  # 临时文件已被替换/清理


def test_stock_hallucination_pattern():
    from app.transcriber import _STOCK_HALLUCINATION_RE

    assert _STOCK_HALLUCINATION_RE.search("优优独播剧场——YoYo Television Series Exclusive")
    assert _STOCK_HALLUCINATION_RE.search("请不吝点赞 订阅 转发 打赏支持")
    assert not _STOCK_HALLUCINATION_RE.search("今天我们来聊聊字幕组的工作流程")
    assert not _STOCK_HALLUCINATION_RE.search("自由 如果爱能够 继续往前走")


def test_safe_stem():
    s = safe_stem("会议录音 2024/01: test?.mp3")
    assert "/" not in s and ":" not in s and "?" not in s
    assert s.startswith("会议录音_2024_01")
    assert safe_stem("") == "audio"
    assert "/" not in safe_stem("a/b\\c")


# ------------------------------------------------------------ subtitles
def test_format_ts():
    assert subtitles.format_ts(0) == "00:00:00,000"
    assert subtitles.format_ts(3661.235) == "01:01:01,235"
    assert subtitles.format_ts(1.5, ".") == "00:00:01.500"


def test_wrap_text_cjk_and_latin():
    zh = "这节课我们主要介绍长音频转写的基本原理和常见问题，以及断点续传的实现方式。"
    lines = subtitles.wrap_text(zh)
    assert all(len(line) <= subtitles.CJK_MAX_CHARS_PER_LINE for line in lines)
    assert "".join(lines) == zh  # 中文断行不丢字

    en = "Today we will talk about the basics of long audio transcription and some common problems we often meet in practice."
    lines = subtitles.wrap_text(en)
    assert all(len(line) <= subtitles.LATIN_MAX_CHARS_PER_LINE for line in lines)
    assert " ".join(lines).split() == en.split()


def test_split_long_segments_keeps_text_and_time():
    seg = {"start": 0.0, "end": 10.0, "text": "第一句话比较长一些，第二句话也不短，第三句话结束。"}
    out = subtitles.split_long_segments([seg], max_chars=12)
    assert len(out) >= 2
    assert "".join(s["text"] for s in out) == seg["text"]
    assert out[0]["start"] == seg["start"]
    assert out[-1]["end"] == seg["end"]
    # 时间单调不回退
    for a, b in zip(out, out[1:]):
        assert a["end"] <= b["start"] + 1e-6


def test_split_long_segments_english_word_boundary():
    text = ("Today we will talk about the basics of long audio transcription and some common "
            "problems we often meet in practice.")
    out = subtitles.split_long_segments([{"start": 0.0, "end": 9.62, "text": text}])
    assert len(out) == 2                                   # 英文 36 字符阈值 ≈ 83，不拆太碎
    assert " ".join(s["text"] for s in out) == text        # 不丢空格、不切单词
    assert all(len(s["text"]) <= int(subtitles.LONG_CUE_SPLIT_CHARS * 2.3) for s in out)


def test_split_long_segments_mixed_keeps_embedded_latin_words():
    """回归：无标点的中英混排长句按字数硬切时，不能把内嵌英文词切成 Strea / mlit。"""
    text = ("后端用FastAPI把转写取消恢复和下载封装成接口前端用Streamlit做交互页面"
            "这样命令行和网页可以共用同一套流水线")
    out = subtitles.split_long_segments([{"start": 0.0, "end": 12.0, "text": text}], max_chars=32)
    assert len(out) >= 2
    assert "".join(s["text"] for s in out) == text
    assert any("FastAPI" in s["text"] for s in out)
    assert any("Streamlit" in s["text"] for s in out)
    assert all(len(s["text"]) <= 32 for s in out)


def test_wrap_mixed_text_keeps_latin_words():
    text = "前端使用这个测试框架来构建Streamlit做交互页面并且通过FastAPI调用后端服务"
    lines = subtitles.wrap_text(text, max_len=20)
    assert "".join(lines) == text
    assert all(len(line) <= 20 for line in lines)
    assert any("Streamlit" in line for line in lines)
    assert any("FastAPI" in line for line in lines)


def test_to_srt_and_vtt():
    cues = [
        {"start": 0.0, "end": 2.5, "src_lines": ["你好"], "tr_lines": ["Hello"]},
        {"start": 2.5, "end": 4.0, "src_lines": ["世界"], "tr_lines": ["world"]},
    ]
    srt = subtitles.to_srt(cues, bilingual=True)
    blocks = srt.strip().split("\n\n")
    assert len(blocks) == 2
    assert blocks[0].splitlines() == ["1", "00:00:00,000 --> 00:00:02,500", "你好", "Hello"]
    en_only = subtitles.to_srt(cues, translation_only=True)
    assert "Hello" in en_only and "你好" not in en_only
    vtt = subtitles.to_vtt(cues, bilingual=True)
    assert vtt.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:02.500" in vtt


def test_export_all(tmp_path):
    segments = [{"start": 0.0, "end": 1.5, "text": "你好世界"}, {"start": 1.5, "end": 3.0, "text": "测试字幕"}]
    outputs = subtitles.export_all(tmp_path, "job1", "demo", segments, ["Hello world", "Test subtitle"])
    assert set(outputs) == {"source_srt", "bilingual_srt", "bilingual_vtt", "en_srt", "txt"}
    for rel in outputs.values():
        assert (tmp_path / rel).exists()
    content = (tmp_path / outputs["bilingual_srt"]).read_text(encoding="utf-8")
    assert "你好世界" in content and "Hello world" in content


def test_export_all_empty_segments_writes_nothing(tmp_path):
    """静音 / 无有效文本时不写出任何文件（回归：旧版会留下 0 字节 SRT，外部解析器报错）。"""
    assert subtitles.export_all(tmp_path, "job_empty", "demo", []) == {}
    blank = [{"start": 0.0, "end": 1.0, "text": "   "}, {"start": 1.0, "end": 2.0, "text": ""}]
    assert subtitles.export_all(tmp_path, "job_empty", "demo", blank, [""]) == {}
    assert not (tmp_path / "job_empty").exists()  # 连目录都不创建


# ------------------------------------------------------------ checkpoint
def test_checkpoint_resume_and_fingerprint(tmp_path):
    fp = make_fingerprint(file_sha256="abc", model="m", language="zh", beam_size=5,
                          vad={"a": 1}, translate=True, translate_model="qwen3:8b")
    path = tmp_path / "checkpoint.json"
    ck = ChunkCheckpoint(path, fp)
    assert ck.count_done() == 0
    ck.mark_done(0, [{"start": 0.0, "end": 1.0, "text": "第一块"}], 0.5, language="zh")
    ck.mark_done(1, [{"start": 1.0, "end": 2.0, "text": "第二块"}], 0.7)

    ck2 = ChunkCheckpoint(path, fp)  # 模拟重启后重新加载
    assert ck2.count_done() == 2
    assert ck2.is_done(0) and ck2.is_done(1)
    assert ck2.language == "zh"
    assert [s["text"] for s in ck2.merged_segments()] == ["第一块", "第二块"]
    assert [s["index"] for s in ck2.merged_segments()] == [0, 1]
    assert pytest.approx(ck2.total_elapsed()) == 1.2

    fp2 = fp[:-4] + "ffff"  # 配置变了
    ck3 = ChunkCheckpoint(path, fp2)
    assert ck3.count_done() == 0  # 指纹不一致，旧进度作废


# ------------------------------------------------------------ translate
def test_translate_parse():
    ok = OllamaTranslator._parse("1. Hello\n2. World", 2)
    assert ok == ["Hello", "World"]
    assert OllamaTranslator._parse("<think>先想想</think>\n1. Hello", 1) == ["Hello"]
    assert OllamaTranslator._parse("1. Hello", 2) is None
    assert OllamaTranslator._parse("1. Hello\n2. World\n3. Extra", 2) is None


class _FakeTranslator:
    """离线假翻译器：给每句加 [EN] 前缀，用于验证缓存/批量逻辑。"""

    def __init__(self, batch_size=2):
        from app.config import TranslateConfig
        self.cfg = TranslateConfig(model="fake-model", batch_size=batch_size)
        self.calls = []

    def translate_batch(self, texts):
        self.calls.append(list(texts))
        return [f"[EN] {t}" for t in texts]


def test_translate_texts_cache_and_batches():
    tr = _FakeTranslator(batch_size=2)
    cache: dict[str, str] = {}
    batches = []
    texts = ["一", "二", "三", "四", "五"]
    out = translate_texts(tr, texts, cache, on_batch=lambda d, t: batches.append((d, t)))
    assert out == [f"[EN] {t}" for t in texts]
    assert [len(c) for c in tr.calls] == [2, 2, 1]
    assert batches[-1] == (5, 5)
    assert cache_key("fake-model", "一") in cache

    # 第二次全部命中缓存，不再请求
    tr.calls.clear()
    out2 = translate_texts(tr, texts, cache)
    assert out2 == out and tr.calls == []


# ------------------------------------------------------------ job store
def _make_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        project_root=tmp_path, models_dir=tmp_path / "models", data_dir=tmp_path / "data",
        outputs_dir=tmp_path / "outputs", samples_dir=tmp_path / "samples",
        default_model="m", device="cpu", compute_type="int8", beam_size=5, cpu_threads=0, workers=1,
        api_host="127.0.0.1", api_port=8000, ui_api_url="http://127.0.0.1:8000",
        vad=VadConfig(), translate=TranslateConfig(), **overrides,
    )


def test_job_store_create_or_get_reuse(tmp_path):
    store = JobStore(_make_settings(tmp_path))
    params = {"model": "m", "language": "auto", "translate": True, "beam_size": 5, "vad": VadConfig().to_dict(), "translate_model": "qwen3:8b"}

    up1 = store.jobs_dir / "up1.upload.mp3"
    up1.write_bytes(b"fake audio")
    job, created = store.create_or_get(up1, "会议.mp3", "a" * 64, params, up1.stat().st_size)
    assert created is True and job["status"] == "queued"
    assert (store.job_dir(job["id"]) / "source.mp3").exists()
    assert job["id"] == f"{'a' * 12}_{store.config_hash(params)}"

    # 同文件同参数再传 → 复用同一任务
    up2 = store.jobs_dir / "up2.upload.mp3"
    up2.write_bytes(b"fake audio")
    job2, created2 = store.create_or_get(up2, "会议.mp3", "a" * 64, params, up2.stat().st_size)
    assert created2 is False and job2["id"] == job["id"]

    # 换参数 → 新任务
    params2 = dict(params, translate=False, translate_model=None)
    up3 = store.jobs_dir / "up3.upload.mp3"
    up3.write_bytes(b"fake audio")
    job3, created3 = store.create_or_get(up3, "会议.mp3", "a" * 64, params2, up3.stat().st_size)
    assert created3 is True and job3["id"] != job["id"]
    job3["status"] = "completed"
    store.save(job3)

    # 重启恢复：running 状态会被重置为 queued
    job["status"] = "running"
    store.save(job)
    recovered = store.recover_interrupted()
    assert [j["id"] for j in recovered] == [job["id"]]
    assert store.load(job["id"])["status"] == "queued"


def test_job_store_delete_removes_job_and_outputs(tmp_path):
    """删除任务必须同时清掉任务目录（含 checkpoint）与 outputs 目录，不能留残留。"""
    store = JobStore(_make_settings(tmp_path))
    params = {"model": "m", "language": "auto", "translate": True, "beam_size": 5, "vad": VadConfig().to_dict(), "translate_model": None}
    up = store.jobs_dir / "up.upload.mp3"
    up.write_bytes(b"fake audio")
    job, _ = store.create_or_get(up, "a.mp3", "b" * 64, params, up.stat().st_size)
    out_dir = store.outputs_dir / job["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "a.bilingual.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\nHello\n", encoding="utf-8")

    store.delete(job["id"])
    assert not store.job_dir(job["id"]).exists()
    assert not out_dir.exists()
    assert not any(j["id"] == job["id"] for j in store.list_jobs())


# ------------------------------------------------------------ hotwords / preprocess
class _FakeSegment:
    start, end, text = 0.0, 1.0, "暨南大学测试"
    no_speech_prob, avg_logprob = 0.01, -0.1


class _FakeInfo:
    language = "zh"
    language_probability = 0.99


class _FakeWhisperModel:
    def __init__(self):
        self.kwargs = None

    def transcribe(self, audio, **kwargs):
        self.kwargs = kwargs
        return iter([_FakeSegment()]), _FakeInfo()


def test_transcribe_chunk_passes_hotwords():
    from app.transcriber import transcribe_chunk

    fm = _FakeWhisperModel()
    segs, lang, prob, _elapsed = transcribe_chunk(
        fm, np.zeros(1600, dtype=np.float32), language="zh", hotwords=" 暨南大学, STM32 "
    )
    assert fm.kwargs["hotwords"] == "暨南大学, STM32"
    assert segs and segs[0]["text"] == "暨南大学测试" and lang == "zh"

    fm2 = _FakeWhisperModel()
    transcribe_chunk(fm2, np.zeros(1600, dtype=np.float32), language="zh", hotwords="   ")
    assert fm2.kwargs["hotwords"] is None  # 空白术语提示等价于不启用


def test_fingerprint_and_config_hash_include_new_params():
    base = dict(file_sha256="abc", model="m", language="zh", beam_size=5,
                vad={"a": 1}, translate=True, translate_model=None)
    fp0 = make_fingerprint(**base)
    assert fp0 == make_fingerprint(**base, hotwords="", preprocess={})
    assert fp0 != make_fingerprint(**base, hotwords="暨南大学")
    assert fp0 != make_fingerprint(**base, preprocess={"denoise": True, "vocal_separation": False})

    params = {"model": "m", "language": "zh", "translate": True, "beam_size": 5,
              "vad": {}, "translate_model": None}
    hashes = {
        JobStore.config_hash(params),
        JobStore.config_hash({**params, "hotwords": "STM32"}),
        JobStore.config_hash({**params, "preprocess": {"denoise": True, "vocal_separation": False}}),
        JobStore.config_hash({**params, "preprocess": {"denoise": False, "vocal_separation": True}}),
    }
    assert len(hashes) == 4


def test_audio_write_wav16k_roundtrip(tmp_path):
    from app.audio import read_wav16k, write_wav16k

    arr = np.linspace(-0.5, 0.5, 3200, dtype=np.float32)
    p = tmp_path / "tone.wav"
    write_wav16k(p, arr)
    out = read_wav16k(p)
    assert out.shape == arr.shape
    assert np.max(np.abs(out - arr)) < 1e-3


def test_denoise_wav_if_available(tmp_path):
    from app import audio, preprocess

    if not preprocess.denoise_available():
        pytest.skip("未安装 noisereduce")
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = (0.15 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    rng = np.random.default_rng(0)
    noisy = np.clip(tone + 0.02 * rng.standard_normal(sr).astype(np.float32), -1.0, 1.0)
    src, dst = tmp_path / "noisy.wav", tmp_path / "denoised.wav"
    audio.write_wav16k(src, noisy)
    preprocess.denoise_wav(src, dst, prop_decrease=0.8)
    out = audio.read_wav16k(dst)
    assert out.shape == noisy.shape and np.isfinite(out).all()


# ------------------------------------------------------------ 回归：模型缓存 / 翻译可用性 / API 守卫
def test_model_manager_lru_eviction_and_unload(tmp_path, monkeypatch):
    """默认只缓存 1 个模型：切换模型时淘汰最久未使用的，避免多模型把显存占满。"""
    from app import transcriber as tr

    for name in ("m1", "m2", "m3"):
        d = tmp_path / "models" / name
        d.mkdir(parents=True)
        (d / "model.bin").write_bytes(b"x")
    loads: list[str] = []

    class FakeWhisper:
        def __init__(self, path, **kwargs):
            loads.append(Path(path).name)

    monkeypatch.setattr(tr, "WhisperModel", FakeWhisper)

    mm = tr.ModelManager(_make_settings(tmp_path))          # 默认 max_cached_models=1
    mm.get("m1")
    b = mm.get("m2")
    assert list(mm._models) == ["m2"] and loads == ["m1", "m2"]   # 加载 m2 时淘汰 m1
    assert mm.get("m2") is b and loads == ["m1", "m2"]            # 命中缓存不重复加载

    mm.unload("m2")
    assert list(mm._models) == [] and mm.get("m2") is not b       # unload 后重新加载
    assert loads == ["m1", "m2", "m2"]
    mm.get("m1")
    assert list(mm._models) == ["m1"]                             # 再次切换，淘汰 m2

    mm2 = tr.ModelManager(_make_settings(tmp_path, max_cached_models=2))
    mm2.get("m1")
    mm2.get("m2")
    mm2.get("m1")                                                 # 访问 m1 → 最近使用，m2 变成最久未用
    mm2.get("m3")                                                 # 超限 → 淘汰 m2，保留 m1
    assert list(mm2._models) == ["m1", "m3"]


def test_translate_is_available_reuses_prefetched_models(monkeypatch):
    tr = OllamaTranslator(TranslateConfig(model="qwen3:8b", ollama_host="http://127.0.0.1:9"))

    def _no_network():
        raise AssertionError("传入 models 时不应再请求 Ollama")

    monkeypatch.setattr(tr, "list_models", _no_network)
    assert tr.is_available(models=[]) is False
    assert tr.is_available(models=["qwen3:8b"]) is True
    assert tr.is_available(models=["qwen2:7b"]) is False


class _FakeStore:
    def __init__(self, job: dict):
        self.job = dict(job)
        self.saved = 0

    def load(self, job_id):
        return dict(self.job)

    def save(self, job):
        self.job = dict(job)
        self.saved += 1


class _FakeQueue:
    def __init__(self):
        self.submitted: list[str] = []

    def submit(self, job_id):
        self.submitted.append(job_id)


def test_api_resume_only_requeues_terminal_jobs(monkeypatch):
    """queued / running 的任务已在队列中，resume 不得再次 submit（防止并发重复执行）。"""
    from app import api as api_mod

    job_id = "a" * 12 + "_" + "b" * 8
    store, queue = _FakeStore({}), _FakeQueue()
    monkeypatch.setattr(api_mod.app.state, "store", store, raising=False)
    monkeypatch.setattr(api_mod.app.state, "queue", queue, raising=False)

    def reset(status, **extra):
        store.job = {"id": job_id, "status": status, "stage": status, "params": {}, "progress": {}, **extra}
        store.saved = 0
        queue.submitted.clear()

    for status in ("queued", "running"):
        reset(status)
        out = api_mod.resume_job(job_id)
        assert out["status"] == status and queue.submitted == [] and store.saved == 0

    for status in ("failed", "cancelled"):
        reset(status, error="RuntimeError: x")
        out = api_mod.resume_job(job_id)
        assert out["status"] == "queued" and out["error"] is None and queue.submitted == [job_id] and store.saved == 1

    reset("completed", stage="done")
    assert api_mod.resume_job(job_id)["status"] == "completed" and queue.submitted == []


def test_api_build_params_rejects_unavailable_translate(monkeypatch, tmp_path):
    """Ollama 未运行 / 未安装翻译模型时，translate=true 应在提交时直接 400，而不是转写完成后才失败。"""
    from fastapi import HTTPException

    from app import api as api_mod

    class _FakeManager:
        def available_models(self):
            return [{"name": "m"}]

    monkeypatch.setattr(api_mod.app.state, "settings", _make_settings(tmp_path), raising=False)
    monkeypatch.setattr(api_mod.app.state, "manager", _FakeManager(), raising=False)

    monkeypatch.setattr(api_mod.OllamaTranslator, "is_available", lambda self, models=None: False)
    with pytest.raises(HTTPException) as ei:
        api_mod._build_params("m", "zh", True, None)
    assert ei.value.status_code == 400 and "翻译模型不可用" in ei.value.detail

    monkeypatch.setattr(api_mod.OllamaTranslator, "is_available", lambda self, models=None: True)
    p_off = api_mod._build_params("m", "zh", False, None)
    assert p_off["translate"] is False and p_off["translate_model"] is None
    p_on = api_mod._build_params("m", "zh", True, None)
    assert p_on["translate"] is True and p_on["translate_model"] == "qwen3:8b"


def test_api_create_job_rejects_unsupported_extension(monkeypatch, tmp_path):
    """非音频扩展名（如 .txt）在入口直接 400，不再创建注定失败的任务。"""
    import asyncio

    from fastapi import HTTPException, UploadFile

    from app import api as api_mod

    store = JobStore(_make_settings(tmp_path))
    monkeypatch.setattr(api_mod.app.state, "store", store, raising=False)
    up = UploadFile(filename="note.txt", file=io.BytesIO(b"hello"))
    with pytest.raises(HTTPException) as ei:
        asyncio.run(api_mod.create_job(file=up, model=None, language="auto", translate=False, beam_size=None))
    assert ei.value.status_code == 400 and "不支持的文件类型" in ei.value.detail
    assert not list(store.jobs_dir.iterdir())