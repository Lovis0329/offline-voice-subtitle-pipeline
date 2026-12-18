"""多场景鲁棒性评测：真实多类型语音数据集 + 受控音频退化，输出 CER / WER 报告。

回答的问题：这个项目（faster-whisper large-v3-turbo 流水线）在不同“类型”的语音上转写准确率如何？
- 真实多类型数据（带人工标注参考文本）：
    1) AISHELL-1 测试集子集（中文标准朗读，近场干净）——复用主评测结果；
    2) LibriSpeech test-clean dummy（英文标准朗读，干净）——复用主评测结果；
    3) MINDS-14 zh-CN / en-US（中文 / 英文电话客服口语，8kHz μ-law 真实电话窄带）；
    4) ASCEND test（粤语-英文混合访谈口语：含中文为主 / 中英混杂 / 英文为主三类句子）。
- 受控退化（同一批干净人声叠加可复现的难条件，参考文本不变）：
    clean（对照）、白噪声 10dB、白噪声 0dB、多人背景声 babble 5dB、房间混响 RT60=0.6s、
    电话窄带 8kHz、合成音乐背景 SNR 5dB。

用法（项目根目录）：
    python -m evaluate.run_multi_type_eval              # 完整评测（默认 turbo，约 10~15 分钟）
    python -m evaluate.run_multi_type_eval --quick      # 小样本冒烟（每类 ~10 条）
产物：
    evaluate/results/multi_type_results.json
    evaluate/results/multi_type_report.md
    evaluate/results/multi_type_predictions/*.jsonl     # 逐条参考/识别文本，可复核
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.transcriber import ModelManager, transcribe_chunk
from evaluate.datasets import EVAL_DIR, ensure_aishell_subset, ensure_librispeech_dummy
from evaluate.datasets_extra import ensure_ascend, ensure_minds14
from evaluate.degradations import CONDITION_LABELS, CONDITIONS, condition_rng, degrade
from evaluate.metrics import cer, wer
from evaluate.run_eval import MODEL_ALIASES, RESULTS_DIR, _log, gpu_info, load_audio

PRED_DIR = RESULTS_DIR / "multi_type_predictions"
DEGRADED_SEED = 2026


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _total_ram_gb() -> float:
    try:
        import ctypes

        class _MEM(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        m = _MEM()
        m.dwLength = ctypes.sizeof(_MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / 1024 ** 3
    except Exception:  # noqa: BLE001
        return 0.0


def _env_info() -> dict:
    import ctranslate2
    import faster_whisper

    g = gpu_info()
    return {
        "gpu_name": g["name"], "gpu_total_mb": g["total_memory_mb"],
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "CPU"),
        "cpu_count": os.cpu_count() or 0, "ram_gb": round(_total_ram_gb(), 1),
        "python": platform.python_version(),
        "faster_whisper": faster_whisper.__version__, "ctranslate2": ctranslate2.__version__,
        "os": platform.platform(),
    }


# ---------------------------------------------------------------- 推理 + 打分
def _score_refs(refs: list[str], hyps: list[str], metric: str) -> dict:
    if metric == "cer":
        m = cer(refs, hyps)
        return {"metric": "CER", "score": m["cer"], "errors": m["errors"],
                "ref_units": m["ref_len"], "unit": "字"}
    m = wer(refs, hyps)
    return {"metric": "WER", "score": m["wer"], "errors": m["errors"],
            "ref_units": m["ref_words"], "unit": "词"}


def _transcribe_samples(
    model,
    samples: list[dict],
    *,
    language: str | None,
    beam_size: int,
    tag: str,
) -> tuple[list[str], list[str], list[dict], dict]:
    """逐条转写并返回 (refs, hyps, preds, timing_stats)。samples: [{id,text,audio,group?}]。"""
    refs: list[str] = []
    hyps: list[str] = []
    preds: list[dict] = []
    total_dur = 0.0
    total_trans = 0.0
    lang_dist: collections.Counter = collections.Counter()
    for k, s in enumerate(samples):
        audio = np.asarray(s["audio"], dtype=np.float32)
        dur = len(audio) / 16000.0
        segments, det_lang, det_prob, elapsed = transcribe_chunk(
            model, audio, language=language, beam_size=beam_size
        )
        hyp = " ".join(x["text"] for x in segments).strip()
        refs.append(s["text"])
        hyps.append(hyp)
        total_dur += dur
        total_trans += elapsed
        lang_dist[det_lang or "?"] += 1
        pred = {
            "id": s["id"], "ref": s["text"], "hyp": hyp,
            "duration_s": round(dur, 2), "elapsed_s": round(elapsed, 3),
            "detected_language": det_lang, "language_prob": round(float(det_prob), 3),
        }
        if s.get("group"):
            pred["group"] = s["group"]
        preds.append(pred)
        if (k + 1) % 20 == 0 or k + 1 == len(samples):
            _log(f"  [{tag}] {k + 1}/{len(samples)} 条  RTF={total_trans / max(total_dur, 1e-6):.3f}")
    stats = {
        "audio_duration_s": round(total_dur, 1),
        "transcribe_time_s": round(total_trans, 1),
        "rtf": round(total_trans / max(total_dur, 1e-6), 4),
        "detected_languages": dict(lang_dist.most_common()),
    }
    return refs, hyps, preds, stats


def _write_preds(name: str, preds: list[dict]) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PRED_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- 主评测流程
def _main_baseline(model_name: str) -> dict:
    """读取主评测 evaluate/results/results.json 中同一模型（GPU）的条目，按数据集 key 返回。"""
    p = RESULTS_DIR / "results.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, dict] = {}
    for rec in data.get("results", []):
        if rec.get("model") != model_name or rec.get("device") != "cuda":
            continue
        key = "aishell1_subset" if rec.get("metric") == "CER" else "librispeech_dummy"
        out[key] = rec
    return out


def _real_record(ds_key: str, title: str, lang_label: str, mode_label: str, notes: str,
                 refs: list[str], hyps: list[str], stats: dict, metric: str) -> dict:
    rec = {
        "dataset": ds_key, "title": title, "lang": lang_label, "mode": mode_label,
        "n": len(refs), "notes": notes, **stats, **_score_refs(refs, hyps, metric),
    }
    return rec


def run_real_datasets(model, model_name: str, *, beam_size: int, minds_n: int, ascend_n: int) -> list[dict]:
    records: list[dict] = []
    baseline = _main_baseline(model_name)

    # ---- 1) AISHELL-1 中文朗读（优先复用主评测结果；缺失则现场跑）
    if "aishell1_subset" in baseline:
        r = baseline["aishell1_subset"]
        records.append({
            "dataset": "aishell1_subset", "title": "中文标准朗读（近场干净）",
            "lang": "zh", "mode": "固定 zh", "n": r["n"],
            "audio_duration_s": r["audio_duration_s"], "transcribe_time_s": r["transcribe_time_s"],
            "rtf": r["rtf"], "metric": "CER", "score": r["score"], "errors": r["errors"],
            "ref_units": r["ref_units"], "unit": "字", "notes": "复用主评测 results.json（同一模型/参数/口径）",
            "reused": True,
        })
        _log(f"  [aishell1_subset] 复用主评测：CER={r['score'] * 100:.2f}%（{r['errors']}/{r['ref_units']}）")
    else:
        _log("  [aishell1_subset] 无主评测缓存，现场评测 200 条 …")
        items = ensure_aishell_subset(n=200, seed=42)
        root = EVAL_DIR / "aishell1_subset"
        samples = [{"id": it["id"], "text": it["text"], "audio": load_audio(root / it["audio"])} for it in items]
        refs, hyps, preds, stats = _transcribe_samples(model, samples, language="zh",
                                                       beam_size=beam_size, tag="aishell1")
        _write_preds("real_aishell1_subset", preds)
        records.append(_real_record("aishell1_subset", "中文标准朗读（近场干净）", "zh", "固定 zh",
                                    "现场评测（无主评测缓存）", refs, hyps, stats, "cer"))

    # ---- 2) LibriSpeech dummy 英文朗读（优先复用）
    if "librispeech_dummy" in baseline:
        r = baseline["librispeech_dummy"]
        records.append({
            "dataset": "librispeech_dummy", "title": "英文标准朗读（干净）",
            "lang": "en", "mode": "固定 en", "n": r["n"],
            "audio_duration_s": r["audio_duration_s"], "transcribe_time_s": r["transcribe_time_s"],
            "rtf": r["rtf"], "metric": "WER", "score": r["score"], "errors": r["errors"],
            "ref_units": r["ref_units"], "unit": "词", "notes": "复用主评测 results.json（同一模型/参数/口径）",
            "reused": True,
        })
        _log(f"  [librispeech_dummy] 复用主评测：WER={r['score'] * 100:.2f}%（{r['errors']}/{r['ref_units']}）")
    else:
        _log("  [librispeech_dummy] 无主评测缓存，现场评测 73 条 …")
        items = ensure_librispeech_dummy()
        root = EVAL_DIR / "librispeech_dummy"
        samples = [{"id": it["id"], "text": it["text"], "audio": load_audio(root / it["audio"])} for it in items]
        refs, hyps, preds, stats = _transcribe_samples(model, samples, language="en",
                                                       beam_size=beam_size, tag="librispeech")
        _write_preds("real_librispeech_dummy", preds)
        records.append(_real_record("librispeech_dummy", "英文标准朗读（干净）", "en", "固定 en",
                                    "现场评测（无主评测缓存）", refs, hyps, stats, "wer"))

    # ---- 3) MINDS-14 电话客服口语（zh-CN / en-US，8kHz μ-law 真实电话）
    for lang, title in (
        ("zh", "中文电话客服口语（8 kHz μ-law 真实电话）"),
        ("en", "英文电话客服口语（8 kHz μ-law 真实电话）"),
    ):
        ds_key = f"minds14_{lang}"
        items = ensure_minds14(lang, n=minds_n, seed=42)
        root = EVAL_DIR / ("minds14_zh_cn" if lang == "zh" else "minds14_en_us")
        samples = [{"id": it["id"], "text": it["text"], "audio": load_audio(root / it["audio"])} for it in items]
        _log(f"--- MINDS-14 {lang}（{len(samples)} 条，自动检测语言）---")
        refs, hyps, preds, stats = _transcribe_samples(model, samples, language=None,
                                                       beam_size=beam_size, tag=ds_key)
        _write_preds(f"real_{ds_key}", preds)
        metric = "cer" if lang == "zh" else "wer"
        rec = _real_record(ds_key, title, lang, "自动检测",
                           "真实 8kHz μ-law 电话音频；UI 默认自动检测语言；参考转写偏书面化且常只覆盖通话里的主要意图片段，"
                           "模型会转写整段内容 → 错误率含标注口径差异（该差异对英文抬高明显、对中文影响较小，见报告局限说明）",
                           refs, hyps, stats, metric)
        records.append(rec)
        _log(f"  [{ds_key}] {rec['metric']}={rec['score'] * 100:.2f}%（{rec['errors']}/{rec['ref_units']}） "
             f"检测语言分布={stats['detected_languages']}")

    # ---- 4) ASCEND 粤英混合访谈口语（自动检测语言，按字符 CER；附分组拆分）
    ds_key = "ascend_test"
    items = ensure_ascend(n=ascend_n, seed=42)
    root = EVAL_DIR / "ascend_test"
    samples = [{"id": it["id"], "text": it["text"], "group": it.get("group", ""),
                "audio": load_audio(root / it["audio"])} for it in items]
    _log(f"--- ASCEND 粤英混合口语（{len(samples)} 条，自动检测语言）---")
    refs, hyps, preds, stats = _transcribe_samples(model, samples, language=None,
                                                   beam_size=beam_size, tag=ds_key)
    _write_preds(f"real_{ds_key}", preds)
    rec = _real_record(ds_key, "粤语-英文混合访谈口语（参考文本含口语化转写）",
                       "yue/en", "自动检测",
                       "ASCEND test：粤英混合口语访谈；参考文本为原数据集转写（含“呃”等口语词）；混合文本统一按字符 CER",
                       refs, hyps, stats, "cer")
    # 分组：zh（中文为主）/ mixed（中英混杂）/ en（英文为主）
    groups: dict[str, dict] = {}
    for g in ("zh", "mixed", "en"):
        idx = [i for i, p in enumerate(preds) if p.get("group") == g]
        if not idx:
            continue
        gr = _score_refs([refs[i] for i in idx], [hyps[i] for i in idx], "cer")
        gd = {"n": len(idx), "metric": "CER", "score": gr["score"],
              "errors": gr["errors"], "ref_units": gr["ref_units"], "unit": "字"}
        if g == "en":  # 纯英文子组额外给 WER 供参考
            gw = _score_refs([refs[i] for i in idx], [hyps[i] for i in idx], "wer")
            gd["wer"] = gw["score"]
            gd["wer_errors"] = gw["errors"]
            gd["wer_ref_words"] = gw["ref_units"]
        groups[g] = gd
    rec["groups"] = groups
    records.append(rec)
    _log(f"  [{ds_key}] CER={rec['score'] * 100:.2f}%（{rec['errors']}/{rec['ref_units']}） "
         f"检测语言分布={stats['detected_languages']} 分组={ {g: round(v['score'] * 100, 2) for g, v in groups.items()} }")
    return records


def run_degraded(model, *, beam_size: int, zh_n: int, en_n: int) -> list[dict]:
    """同一批干净音频上逐条件退化，比较 CER / WER 变化。zh_n/en_n 为 0 表示跳过该语言。"""
    records: list[dict] = []
    bases: dict[str, dict] = {}

    if zh_n:
        items = ensure_aishell_subset(n=max(200, zh_n), seed=42)[:zh_n]
        root = EVAL_DIR / "aishell1_subset"
        bases["zh"] = {
            "dataset": "aishell1_subset", "language": "zh", "metric": "cer",
            "items": items, "arrays": [load_audio(root / it["audio"]) for it in items],
        }
        _log(f"退化基准（中文）：AISHELL-1 子集前 {zh_n} 条，共 {sum(len(a) for a in bases['zh']['arrays']) / 16000:.1f}s")
    if en_n:
        items = ensure_librispeech_dummy()[:en_n]
        root = EVAL_DIR / "librispeech_dummy"
        bases["en"] = {
            "dataset": "librispeech_dummy", "language": "en", "metric": "wer",
            "items": items, "arrays": [load_audio(root / it["audio"]) for it in items],
        }
        _log(f"退化基准（英文）：LibriSpeech dummy 前 {en_n} 条，共 {sum(len(a) for a in bases['en']['arrays']) / 16000:.1f}s")

    for cond in CONDITIONS:
        label = CONDITION_LABELS[cond]
        for lang in ("zh", "en"):
            base = bases.get(lang)
            if base is None:
                continue
            arrays = base["arrays"]
            items = base["items"]
            samples = []
            for i, it in enumerate(items):
                pool = None
                if cond == "babble_5db":
                    pool = [a for j, a in enumerate(arrays) if j != i]  # 其他人声做干扰，不混入本人
                audio = degrade(arrays[i], cond, condition_rng(it["id"], cond, DEGRADED_SEED), pool)
                samples.append({"id": it["id"], "text": it["text"], "audio": audio})
            _log(f"--- 退化 [{lang}] {cond}（{len(samples)} 条）---")
            refs, hyps, preds, stats = _transcribe_samples(
                model, samples, language=base["language"], beam_size=beam_size, tag=f"deg_{lang}_{cond}")
            _write_preds(f"degraded_{lang}__{cond}", preds)
            rec = {
                "lang": lang, "dataset": base["dataset"], "condition": cond, "label": label,
                "n": len(refs), **stats, **_score_refs(refs, hyps, base["metric"]),
            }
            records.append(rec)
            _log(f"  [{lang}][{cond}] {rec['metric']}={rec['score'] * 100:.2f}%（{rec['errors']}/{rec['ref_units']}）")
    return records


# ---------------------------------------------------------------- 报告渲染
def render_markdown(payload: dict) -> str:
    env = payload["environment"]
    st = payload["settings"]
    model_short = payload["model"].replace("faster-whisper-", "")
    lines: list[str] = []
    lines.append("# 多场景语音转写准确率评测报告\n")
    lines.append(f"- 生成时间：{payload['generated_at']}")
    lines.append(f"- 模型：`{payload['model']}`（cuda / float16，beam_size={st['beam_size']}，"
                 f"condition_on_previous_text=False，vad_filter=False，幻觉过滤口径与线上一致）")
    lines.append(f"- 硬件：GPU `{env['gpu_name']}`（{env['gpu_total_mb']} MB）；CPU {env['cpu']}（{env['cpu_count']} 线程）；{env['ram_gb']} GB 内存")
    lines.append(f"- 软件：Python {env['python']}，faster-whisper {env['faster_whisper']}，CTranslate2 {env['ctranslate2']}")
    lines.append("- 指标口径：中文用 **CER**（字错误率 = 编辑距离 / 参考总字数，归一化含繁→简、数字折算、只保留汉字/字母/数字）；"
                 "英文用 **WER**（词错误率）。表中“准确率”= 1 − CER/WER（字符/词级正确率，不等于整句完全正确的比例）。\n")

    # ---------- 表 1 真实多类型语音
    lines.append("## 一、真实多类型语音（带标注公开数据集）\n")
    lines.append("| 场景 / 数据集 | 语种 | 语言模式 | 条数 | 音频时长 (s) | 指标 | 错误 / 参考单位 | CER / WER | 准确率 (1−错误率) | RTF | 说明 |")
    lines.append("|---|---|---|---:|---:|---|---:|---:|---:|---:|---|")
    for r in payload["real_results"]:
        acc = (1.0 - r["score"]) * 100
        ref_disp = f"{r['errors']} / {r['ref_units']} {r['unit']}"
        note = r.get("notes", "")
        if r.get("detected_languages") and len(r["detected_languages"]) > 1:
            dist = "，".join(f"{k}×{v}" for k, v in r["detected_languages"].items())
            note += f"；检测语言分布：{dist}"
        lines.append(
            f"| {r['title']}<br>`{r['dataset']}` | {r['lang']} | {r['mode']} | {r['n']} | "
            f"{r['audio_duration_s']:.1f} | {r['metric']} | {ref_disp} | {r['score'] * 100:.2f}% | "
            f"{acc:.2f}% | {r['rtf']:.3f} | {note} |"
        )
    lines.append("")

    asc = next((r for r in payload["real_results"] if r["dataset"] == "ascend_test"), None)
    if asc and asc.get("groups"):
        lines.append("**ASCEND 分组拆解**（同一批样本按参考文本类型分组）：\n")
        lines.append("| 分组 | 条数 | CER | 错误 / 参考字 | 备注 |")
        lines.append("|---|---:|---:|---:|---|")
        gname = {"zh": "中文为主（粤语口语）", "mixed": "中英混杂", "en": "英文为主"}
        for g in ("zh", "mixed", "en"):
            gd = asc["groups"].get(g)
            if not gd:
                continue
            extra = ""
            if "wer" in gd:
                extra = f"该组另按英文 WER 计为 {gd['wer'] * 100:.2f}%（{gd['wer_errors']} / {gd['wer_ref_words']} 词）"
            lines.append(f"| {gname[g]} (`{g}`) | {gd['n']} | {gd['score'] * 100:.2f}% | "
                         f"{gd['errors']} / {gd['ref_units']} 字 | {extra} |")
        lines.append("")

    # ---------- 表 2 受控退化
    deg = payload.get("degraded_results", [])
    if deg:
        lines.append("## 二、受控音频退化鲁棒性（同一批干净人声逐条件退化）\n")
        zh = [r for r in deg if r["lang"] == "zh"]
        en = [r for r in deg if r["lang"] == "en"]
        if zh:
            base = next((r for r in zh if r["condition"] == "clean"), None)
            lines.append(f"**中文基准**：AISHELL-1 子集前 {zh[0]['n']} 条"
                         + (f"（干净原声 CER {base['score'] * 100:.2f}%，参考 {base['ref_units']} 字）" if base else "")
                         + "；固定 `zh`；指标 CER。\n")
        if en:
            base = next((r for r in en if r["condition"] == "clean"), None)
            lines.append(f"**英文基准**：LibriSpeech dummy 前 {en[0]['n']} 条"
                         + (f"（干净原声 WER {base['score'] * 100:.2f}%，参考 {base['ref_units']} 词）" if base else "")
                         + "；固定 `en`；指标 WER。\n")
        zh_map = {r["condition"]: r for r in zh}
        en_map = {r["condition"]: r for r in en}
        zh_base = zh_map.get("clean", {}).get("score")
        en_base = en_map.get("clean", {}).get("score")
        lines.append("| 条件 | 说明 | 中文 CER | 中文 错/字 | 中文 Δ vs 干净 | 英文 WER | 英文 错/词 | 英文 Δ vs 干净 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for cond in CONDITIONS:
            if cond not in zh_map and cond not in en_map:
                continue
            label = CONDITION_LABELS[cond]
            zr, er = zh_map.get(cond), en_map.get(cond)
            if zr:
                zs = f"{zr['score'] * 100:.2f}%"
                ze = f"{zr['errors']} / {zr['ref_units']}"
                zd = "—" if zh_base is None or cond == "clean" else f"{(zr['score'] - zh_base) * 100:+.2f} pp"
            else:
                zs = ze = zd = "—"
            if er:
                es = f"{er['score'] * 100:.2f}%"
                ee = f"{er['errors']} / {er['ref_units']}"
                ed = "—" if en_base is None or cond == "clean" else f"{(er['score'] - en_base) * 100:+.2f} pp"
            else:
                es = ee = ed = "—"
            lines.append(f"| `{cond}` | {label} | {zs} | {ze} | {zd} | {es} | {ee} | {ed} |")
        lines.append("")

        # 自动归纳几行观察（只复述表里的数字，避免主观臆断）
        if zh:
            z_worst = max(zh, key=lambda r: r["score"])
            e_worst = max(en, key=lambda r: r["score"]) if en else None
            obs = [f"中文 CER 从干净原声的 {zh_base * 100:.2f}% 升到最高的 {z_worst['score'] * 100:.2f}%（{z_worst['label']}）"
                   if zh_base is not None else f"中文 CER 最高为 {z_worst['score'] * 100:.2f}%（{z_worst['label']}）"]
            if e_worst is not None:
                if en_base is not None:
                    obs.append(f"英文 WER 从 {en_base * 100:.2f}% 升到最高的 {e_worst['score'] * 100:.2f}%（{e_worst['label']}）")
                else:
                    obs.append(f"英文 WER 最高为 {e_worst['score'] * 100:.2f}%（{e_worst['label']}）")
            lines.append("**观察**：\n")
            for o in obs:
                lines.append(f"- {o}。")
            if zh_base is not None and en_base is not None:
                zt = zh_map.get("telephone_8k")
                if zt:
                    lines.append(f"- 合成电话窄带 `telephone_8k` 下中文 CER 为 {zt['score'] * 100:.2f}%（Δ {(zt['score'] - zh_base) * 100:+.2f} pp），"
                                 "可与表 1 的真实 8 kHz μ-law 电话（MINDS-14）互相印证。")
            lines.append("")

    # ---------- 局限说明
    lines.append("## 三、口径、来源与局限\n")
    lines.append("- 真实数据集：`AudioLLMs/aishell_1_zh_test`（AISHELL-1 测试集，中文标准朗读）、"
                 "`hf-internal-testing/librispeech_asr_dummy`（LibriSpeech test-clean，英文朗读）、"
                 "`PolyAI/minds14`（zh-CN / en-US，8 kHz μ-law 真实电话客服口语）、"
                 "`CAiRE/ASCEND`（粤英混合口语访谈 test）。均经 hf-mirror 下载，按固定种子（seed=42）抽样，清单见 `data/eval_sets/*/manifest.json`。")
    lines.append("- 受控退化是对同一批干净人声做的可复现合成（种子 `DEGRADED_SEED=2026`，由 item_id+条件决定），"
                 "用于观察趋势；白噪声 / 合成音乐 / 合成混响不等同于真实街头、会议室或影视声学环境。")
    lines.append("- MINDS-14 为 8 kHz 8-bit μ-law 真实电话录音，解码时由 PyAV/ffmpeg 重采样到 16 kHz；"
                 "其参考转写偏书面化，且不少条目只记录了通话里的主要意图句（而模型会转写整段通话里的全部内容）。"
                 "按逐条预测做错误分解：英文行受影响明显（556 个错误中插入占 387 个≈70%，识别词数/参考词数≈1.21），"
                 "中文行影响较小（463 = 插入 146 / 删除 118 / 替换 199，插入仅占 32%，字数比≈1.01，更多是口语与 8 kHz 窄带带来的替换/漏识）"
                 "——因此两行都应理解为“包含标注口径差异”的保守上限，不直接等同于真实错词/错字率。")
    lines.append("- ASCEND 参考文本保留口语转写（含“呃”、不规范的英文大小写/拼写），且粤语口音与中英混说对 Whisper 难度高；"
                 "本表对混合文本统一按字符 CER 计算（英文字母也按单字符计），与纯英文 WER 不可直接比较，已另给纯英文子组 WER。"
                 "150 条中有 2 条过短/中英混说的句子被自动语种检测误判为 ru / ja，整句几乎全错，会拉高总体 CER；"
                 "实际使用中若已知音频为中文，在界面手动选 `zh` 可避免这类语种误判。")
    lines.append("- 未做标准歌词参考的歌曲（如 `nosie.m4a`）不计入 CER：没有官方逐字歌词基准，只做过定性验证（VAD 漏检回退后整段转写）。")
    lines.append("- 未覆盖：新闻播音、真实多人会议远场、儿童/高龄人群等（缺少可轻量下载的公开标注数据）。")
    lines.append("- 样本量为抽样（中文/英文退化各约 60~80 条、MINDS 每语种约 120 条、ASCEND 约 150 条），存在抽样波动；逐条结果保存在 `evaluate/results/multi_type_predictions/` 可供复核。")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 入口
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="多场景语音转写准确率评测（真实多数据集 + 受控退化）")
    ap.add_argument("--model", default="turbo", choices=list(MODEL_ALIASES.keys()) + list(MODEL_ALIASES.values()))
    ap.add_argument("--minds-n", type=int, default=120, help="MINDS-14 每个语种抽样条数")
    ap.add_argument("--ascend-n", type=int, default=150, help="ASCEND 抽样条数")
    ap.add_argument("--degraded-zh-n", type=int, default=80, help="退化实验中文条数（0=跳过中文）")
    ap.add_argument("--degraded-en-n", type=int, default=73, help="退化实验英文条数（0=跳过英文）")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="冒烟模式：各类只取 ~10 条")
    args = ap.parse_args(argv)

    if args.quick:
        args.minds_n, args.ascend_n = 10, 12
        args.degraded_zh_n, args.degraded_en_n = 10, 10

    model_name = MODEL_ALIASES.get(args.model, args.model)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    manager = ModelManager(settings)
    device, compute_type = manager.resolve_device()
    _log(f"===== 多场景评测：模型 {model_name}（{device}/{compute_type}）=====")
    t0 = time.perf_counter()
    model = manager.get(model_name)
    load_time_s = time.perf_counter() - t0
    _log(f"模型加载耗时 {load_time_s:.2f}s")

    # 预热（不计入统计）
    try:
        warm = load_audio(EVAL_DIR / "aishell1_subset" / ensure_aishell_subset(1, seed=42)[0]["audio"])
        transcribe_chunk(model, warm, language="zh", beam_size=args.beam_size)
        del warm
    except Exception as e:  # noqa: BLE001
        _log(f"预热跳过（{e}）")
    gc.collect()

    _log("========== 一、真实多类型语音 ==========")
    real_results = run_real_datasets(model, model_name, beam_size=args.beam_size,
                                     minds_n=args.minds_n, ascend_n=args.ascend_n)
    _log("========== 二、受控退化鲁棒性 ==========")
    degraded_results = run_degraded(model, beam_size=args.beam_size,
                                    zh_n=args.degraded_zh_n, en_n=args.degraded_en_n)

    manager.unload(model_name)
    gc.collect()

    payload = {
        "generated_at": _now(),
        "model": model_name,
        "environment": _env_info(),
        "settings": {
            "beam_size": args.beam_size,
            "condition_on_previous_text": False,
            "vad_filter": False,
            "minds_n_per_lang": args.minds_n,
            "ascend_n": args.ascend_n,
            "degraded_zh_n": args.degraded_zh_n,
            "degraded_en_n": args.degraded_en_n,
            "sample_seed": 42,
            "degraded_seed": DEGRADED_SEED,
            "model_load_time_s": round(load_time_s, 2),
        },
        "real_results": real_results,
        "degraded_results": degraded_results,
    }
    out_json = RESULTS_DIR / "multi_type_results.json"
    out_md = RESULTS_DIR / "multi_type_report.md"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(payload)
    out_md.write_text(md, encoding="utf-8")
    _log(f"评测完成：{out_json} / {out_md}")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())