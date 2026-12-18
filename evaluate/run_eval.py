"""评测入口：在 AISHELL-1 子集（中文 CER）与 LibriSpeech dummy（英文 WER）上
测量各本地 Whisper 模型的 CER / WER / RTF / 峰值显存，输出 results.json 与 results.md。

用法（项目根目录）：
    python -m evaluate.run_eval                       # 默认评测 3 个 GPU 模型
    python -m evaluate.run_eval --include-cpu         # 额外测一个 small-CPU int8 基线
    python -m evaluate.run_eval --quick               # 小样本冒烟（每个集 5 条）
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np

from app.audio import AudioError, read_wav16k
from app.config import Settings, get_settings
from app.transcriber import ModelManager, transcribe_chunk
from evaluate.datasets import EVAL_DIR, ensure_aishell_subset, ensure_librispeech_dummy
from evaluate.metrics import cer, wer

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# 简短名字 -> 本地模型目录名
MODEL_ALIASES = {
    "small": "faster-whisper-small",
    "turbo": "faster-whisper-large-v3-turbo",
    "large-v3": "faster-whisper-large-v3",
}
DEFAULT_MODELS = ["large-v3", "turbo", "small"]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 显存采样
class VramSampler(threading.Thread):
    """后台线程每 interval 秒采样一次 GPU 已用显存，记录峰值（需要 NVIDIA 显卡 + pynvml）。"""

    def __init__(self, interval: float = 0.05):
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_evt = threading.Event()
        self.peak_mb = 0.0
        self.baseline_mb = 0.0
        self._nvml = None

    def run(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.baseline_mb = pynvml.nvmlDeviceGetMemoryInfo(handle).used / 1048576
            self.peak_mb = self.baseline_mb
            while not self._stop_evt.is_set():
                used = pynvml.nvmlDeviceGetMemoryInfo(handle).used / 1048576
                if used > self.peak_mb:
                    self.peak_mb = used
                self._stop_evt.wait(self.interval)
        except Exception as e:  # noqa: BLE001
            _log(f"显存采样不可用（{e}）")
        finally:
            if self._nvml is not None:
                try:
                    self._nvml.nvmlShutdown()
                except Exception:  # noqa: BLE001
                    pass

    def stop(self) -> None:
        self._stop_evt.set()


def gpu_info() -> dict:
    """读取 GPU 型号与总显存，供报告展示。"""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", "ignore")
        total = pynvml.nvmlDeviceGetMemoryInfo(handle).total / 1048576
        pynvml.nvmlShutdown()
        return {"name": name, "total_memory_mb": round(total)}
    except Exception:  # noqa: BLE001
        return {"name": "N/A", "total_memory_mb": 0}


# ---------------------------------------------------------------- 音频读取
def load_audio(path: Path) -> np.ndarray:
    """读取任意评测音频为 16kHz 单声道 float32（16k PCM WAV 走本地极速路径，其余走 PyAV 解码）。"""
    try:
        return read_wav16k(path)
    except (AudioError, Exception):  # noqa: BLE001
        from faster_whisper.audio import decode_audio

        return np.asarray(decode_audio(str(path), sampling_rate=16000), dtype=np.float32)


# ---------------------------------------------------------------- 单模型 × 单数据集评测
def eval_one_dataset(
    manager: ModelManager,
    model_name: str,
    items: list[dict],
    ds_root: Path,
    *,
    language: str,
    metric: str,
    beam_size: int,
    device: str,
    compute_type: str,
    load_time_s: float,
) -> tuple[dict, list[dict]]:
    """在单个数据集上跑一个模型。metric: 'cer'（中文）或 'wer'（英文）。"""
    model = manager.get(model_name)

    # 预热：先整段跑一遍第一条（会把 CUDA kernel / 内存池热起来），不计入统计
    warm = load_audio(ds_root / items[0]["audio"])
    transcribe_chunk(model, warm, language=language, beam_size=beam_size)
    del warm
    gc.collect()

    sampler = VramSampler()
    sampler.start()
    time.sleep(0.2)  # 让采样线程至少采到一次基线

    refs: list[str] = []
    hyps: list[str] = []
    preds: list[dict] = []
    total_dur = 0.0
    total_trans = 0.0
    t_wall0 = time.perf_counter()
    for k, it in enumerate(items):
        audio = load_audio(ds_root / it["audio"])
        dur = len(audio) / 16000.0
        segments, _, _, elapsed = transcribe_chunk(
            model, audio, language=language, beam_size=beam_size
        )
        hyp = " ".join(s["text"] for s in segments).strip()
        refs.append(it["text"])
        hyps.append(hyp)
        total_dur += dur
        total_trans += elapsed
        preds.append({
            "id": it["id"], "ref": it["text"], "hyp": hyp,
            "duration_s": round(dur, 2), "elapsed_s": round(elapsed, 3),
        })
        if (k + 1) % 25 == 0 or k + 1 == len(items):
            _log(f"  [{model_name}][{metric}] {k + 1}/{len(items)} 条  "
                 f"RTF={total_trans / max(total_dur, 1e-6):.3f}")

    wall = time.perf_counter() - t_wall0
    sampler.stop()
    sampler.join(timeout=2)

    # CPU 模式不占显存：GPU 上的 residual 占用（桌面合成器等）与本次推理无关，统一记 0 并在报告中显示 “—”
    is_cpu = device == "cpu"
    peak_vram = 0.0 if is_cpu else round(sampler.peak_mb, 1)
    vram_baseline = 0.0 if is_cpu else round(sampler.baseline_mb, 1)
    vram_delta = 0.0 if is_cpu else round(max(sampler.peak_mb - sampler.baseline_mb, 0.0), 1)

    m = cer(refs, hyps) if metric == "cer" else wer(refs, hyps)
    record = {
        "model": model_name,
        "device": device,
        "compute_type": compute_type,
        "metric": metric.upper(),
        "n": len(items),
        "score": m["cer"] if metric == "cer" else m["wer"],
        "errors": m["errors"],
        "ref_units": m["ref_len"] if metric == "cer" else m["ref_words"],
        "ref_unit_name": "字" if metric == "cer" else "词",
        "audio_duration_s": round(total_dur, 1),
        "transcribe_time_s": round(total_trans, 1),
        "wall_time_s": round(wall, 1),
        "rtf": round(total_trans / max(total_dur, 1e-6), 4),
        "peak_vram_mb": peak_vram,
        "vram_baseline_mb": vram_baseline,
        "vram_delta_mb": vram_delta,
        "load_time_s": round(load_time_s, 2),
    }
    return record, preds


# ---------------------------------------------------------------- 报告渲染
def render_markdown(res: dict) -> str:
    env = res["environment"]
    lines: list[str] = []
    lines.append("# 语音转写流水线评测报告\n")
    lines.append(f"- 生成时间：{res['generated_at']}")
    lines.append(f"- 硬件：GPU `{env['gpu_name']}`（{env['gpu_total_mb']} MB 显存）；"
                 f"CPU {env['cpu']}（{env['cpu_count']} 线程）；{env['ram_gb']} GB 内存")
    lines.append(f"- 软件：Python {env['python']}，faster-whisper {env['faster_whisper']}，"
                 f"CTranslate2 {env['ctranslate2']}")
    lines.append(f"- 解码参数：beam_size={res['settings']['beam_size']}，"
                 f"condition_on_previous_text=False，整句送入（单句 ≤30s，无需 VAD 切块）")
    lines.append("- 指标口径：")
    lines.append("  - **CER**（中文）：按“字”计算编辑距离，总错误数 ÷ 参考总字数。参考与识别文本均做归一化："
                 "NFKC、小写、繁→简（OpenCC `t2s`）、中文数字/阿拉伯数字统一折算（如 五千→5000、"
                 "3.5亿→350000000、十九点六→19.6）、“百分之”→`%`，仅保留汉字/字母/数字；")
    lines.append("  - **WER**（英文）：按“词”计算编辑距离，小写、去标点与撇号、按空白切词，总错误数 ÷ 参考总词数；")
    lines.append("  - **RTF** = 转写总耗时 ÷ 音频总时长（不含模型加载与音频解码，越小越快）；")
    lines.append("  - **峰值显存** = 评测期间 pynvml 每 50ms 采样一次 `nvmlDeviceGetMemoryInfo().used` 的最大值"
                 "（含模型权重 + CUDA 上下文 + 推理临时显存）；CPU int8 基线不占用 GPU，显存列记为 “—”。\n")

    for metric, ds_key, title in (
        ("CER", "aishell1_subset", "中文 CER — AISHELL-1 测试集子集"),
        ("WER", "librispeech_dummy", "英文 WER — LibriSpeech test-clean dummy"),
    ):
        rows = [r for r in res["results"] if r["metric"] == metric]
        if not rows:
            continue
        ds = res["datasets"][ds_key]
        lines.append(f"## {title}\n")
        lines.append(f"样本数 {ds['n']} 条，音频总时长 {ds['total_duration_s']:.1f} 秒。\n")
        unit = rows[0]["ref_unit_name"]
        lines.append(f"| 模型 | 设备 / 精度 | {metric} | 错误数 / 参考{unit}数 | RTF | 峰值显存 (MB) | 显存增量 (MB) | 转写耗时 (s) | 加载耗时 (s) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        # 按 CER/WER 从低到高排序，方便横向对比
        for r in sorted(rows, key=lambda x: x["score"]):
            name = r["model"].replace("faster-whisper-", "")
            if r["device"] == "cpu":
                vram_str, delta_str = "—", "—"
            else:
                vram_str, delta_str = f"{r['peak_vram_mb']:.0f}", f"{r['vram_delta_mb']:.0f}"
            lines.append(
                f"| {name} | {r['device']} / {r['compute_type']} | {r['score'] * 100:.2f}% | "
                f"{r['errors']} / {r['ref_units']} | {r['rtf']:.3f} | {vram_str} | "
                f"{delta_str} | {r['transcribe_time_s']:.0f} | {r['load_time_s']:.1f} |"
            )
        lines.append("")

    lines.append("## 说明与局限\n")
    lines.append("- 评测音频均为单句短音频，`vad_filter=False`、整句送入，与流水线中“VAD 切块后逐块转写”的推理路径一致；"
                 "长音频场景的额外收益（抗静音幻觉、断点续传）不在本表指标内。")
    lines.append("- AISHELL-1 子集从 hf-mirror 镜像的 `AudioLLMs/aishell_1_zh_test` 测试集 parquet 中按固定随机种子抽取，"
                 "抽样清单与参考文本见 `data/eval_sets/aishell1_subset/manifest.json`。")
    lines.append("- 逐条识别结果与耗时保存在 `evaluate/results/predictions/`，可复核错误样本。")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 指标重算（不重新推理）
def recompute_from_predictions() -> int:
    """按当前 metrics 口径重算 CER / WER（复用已保存的逐条预测，RTF/显存沿用原结果）。"""
    res_path = RESULTS_DIR / "results.json"
    if not res_path.exists():
        _log("未找到 results.json，无法重算；请先完整运行一次评测")
        return 1
    data = json.loads(res_path.read_text(encoding="utf-8"))
    for rec in data["results"]:
        ds_key = "aishell1_subset" if rec["metric"] == "CER" else "librispeech_dummy"
        dev_suffix = "__cpu" if rec.get("device") == "cpu" else ""
        pf = RESULTS_DIR / "predictions" / f"{rec['model']}__{ds_key}{dev_suffix}.jsonl"
        if not pf.exists():  # 兼容早期命名
            pf = RESULTS_DIR / "predictions" / f"{rec['model']}__{ds_key}.jsonl"
        rows = [json.loads(line) for line in pf.read_text(encoding="utf-8").splitlines() if line.strip()]
        refs = [r["ref"] for r in rows]
        hyps = [r["hyp"] for r in rows]
        if rec["metric"] == "CER":
            m = cer(refs, hyps)
            rec.update(score=m["cer"], errors=m["errors"], ref_units=m["ref_len"])
        else:
            m = wer(refs, hyps)
            rec.update(score=m["wer"], errors=m["errors"], ref_units=m["ref_words"])
        _log(f"重算 {rec['model']} [{rec['metric']}] = {rec['score'] * 100:.2f}%")
    data["recomputed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(data)
    (RESULTS_DIR / "results.md").write_text(md, encoding="utf-8")
    _log(f"已按当前指标口径重算并刷新：{res_path} / results.md")
    print(md)
    return 0


# ---------------------------------------------------------------- 主流程
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="本地 Whisper 模型评测（CER / WER / RTF / 峰值显存）")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    choices=list(MODEL_ALIASES.keys()) + list(MODEL_ALIASES.values()),
                    help="要评测的模型（短名 small/turbo/large-v3 或完整目录名）")
    ap.add_argument("--zh-limit", type=int, default=200, help="AISHELL-1 子集条数（0=全量 parquet）")
    ap.add_argument("--en-limit", type=int, default=73, help="LibriSpeech dummy 条数（0=全部）")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--include-cpu", action="store_true", help="额外跑 small 的 CPU int8 基线")
    ap.add_argument("--quick", action="store_true", help="冒烟模式：每个集只测 5 条")
    ap.add_argument("--recompute", action="store_true",
                    help="不重新推理，仅按当前指标归一化口径重算已保存预测的 CER/WER")
    args = ap.parse_args(argv)

    if args.recompute:
        return recompute_from_predictions()

    zh_limit = 5 if args.quick else args.zh_limit
    en_limit = 5 if args.quick else args.en_limit
    models = [MODEL_ALIASES.get(m, m) for m in args.models]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_dir = RESULTS_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # 1) 数据准备
    zh_items = ensure_aishell_subset(n=zh_limit, seed=42)
    if zh_limit:
        zh_items = zh_items[:zh_limit]
    en_all = ensure_librispeech_dummy()
    en_items = en_all[:en_limit] if en_limit else en_all
    _log(f"评测数据：AISHELL 子集 {len(zh_items)} 条；LibriSpeech dummy {len(en_items)} 条")

    import ctranslate2
    import faster_whisper

    settings = get_settings()

    # 计算两份数据集的音频总时长（写进报告，供换算）
    def _total_dur(items: list[dict], root: Path) -> float:
        return round(sum(len(load_audio(root / it["audio"])) / 16000.0 for it in items), 1)

    datasets_meta = {
        "aishell1_subset": {"n": len(zh_items), "total_duration_s": _total_dur(zh_items, EVAL_DIR / "aishell1_subset")},
        "librispeech_dummy": {"n": len(en_items), "total_duration_s": _total_dur(en_items, EVAL_DIR / "librispeech_dummy")},
    }

    env_info = {
        "gpu_name": gpu_info()["name"],
        "gpu_total_mb": gpu_info()["total_memory_mb"],
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "CPU"),
        "cpu_count": os.cpu_count() or 0,
        "ram_gb": round(_total_ram_gb(), 1),
        "python": platform.python_version(),
        "faster_whisper": faster_whisper.__version__,
        "ctranslate2": ctranslate2.__version__,
        "os": platform.platform(),
    }

    # 2) 逐个模型评测
    runs: list[tuple[str, Settings, list[str]]] = []
    for m in models:
        runs.append((m, settings, models))
    if args.include_cpu:
        cpu_settings = dataclasses.replace(settings, device="cpu", compute_type="int8")
        runs.append((MODEL_ALIASES["small"], cpu_settings, ["small"]))

    results: list[dict] = []
    for model_name, run_settings, _ in runs:
        manager = ModelManager(run_settings)
        device, compute_type = manager.resolve_device()
        _log(f"===== 模型 {model_name} ({device}/{compute_type}) =====")

        t0 = time.perf_counter()
        manager.get(model_name)  # 加载（含冷启动）
        load_time = time.perf_counter() - t0
        _log(f"模型加载耗时 {load_time:.2f}s")

        for ds_key, items, ds_root, lang, metric in (
            ("aishell1_subset", zh_items, EVAL_DIR / "aishell1_subset", "zh", "cer"),
            ("librispeech_dummy", en_items, EVAL_DIR / "librispeech_dummy", "en", "wer"),
        ):
            if not items:
                continue
            _log(f"--- {model_name} × {ds_key}（{lang}, {len(items)} 条）---")
            rec, preds = eval_one_dataset(
                manager, model_name, items, ds_root,
                language=lang, metric=metric, beam_size=args.beam_size,
                device=device, compute_type=compute_type, load_time_s=load_time,
            )
            results.append(rec)
            _log(f"结果：{rec['metric']}={rec['score'] * 100:.2f}%  RTF={rec['rtf']:.3f}  "
                 f"峰值显存={rec['peak_vram_mb']:.0f} MB")
            out_file = pred_dir / f"{model_name}__{ds_key}{'__cpu' if device == 'cpu' else ''}.jsonl"
            with open(out_file, "w", encoding="utf-8") as f:
                for p in preds:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")

        manager.unload(model_name)
        del manager
        gc.collect()
        time.sleep(0.5)

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": env_info,
        "settings": {
            "beam_size": args.beam_size,
            "condition_on_previous_text": False,
            "vad_filter": False,
            "aishell_language": "zh",
            "librispeech_language": "en",
            "aishell_seed": 42,
        },
        "datasets": datasets_meta,
        "results": results,
    }
    (RESULTS_DIR / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(payload)
    (RESULTS_DIR / "results.md").write_text(md, encoding="utf-8")
    _log(f"评测完成：{RESULTS_DIR / 'results.json'} / results.md")
    print(md)
    return 0


def _total_ram_gb() -> float:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / 1024 ** 3
    except Exception:  # noqa: BLE001
        return 0.0


if __name__ == "__main__":
    sys.exit(main())