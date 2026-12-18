"""Streamlit 前端界面：通过 HTTP 调用 FastAPI 后端（前后端分离）。

启动：
    .venv\\Scripts\\streamlit.exe run app\\webui.py --server.port 8501
或直接运行项目根目录的 run_app.py 一键同时启动后端 + 前端。
"""
from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

DEFAULT_API = os.environ.get("VOICE_API_URL", "http://127.0.0.1:8000")
UPLOAD_TYPES = ["wav", "mp3", "m4a", "flac", "ogg", "opus", "aac", "wma", "webm", "mp4", "mov", "mkv"]
LANG_OPTIONS = {"自动检测": "auto", "中文 (zh)": "zh", "英文 (en)": "en", "日语 (ja)": "ja", "韩语 (ko)": "ko", "粤语 (yue)": "yue"}

STATUS_ICON = {"queued": "🕒", "running": "⏳", "completed": "✅", "failed": "❌", "cancelled": "⏹️"}
STAGE_LABEL = {
    "queued": "排队中", "preprocess": "预处理", "vad": "VAD 分段", "transcribe": "转写中",
    "translate": "翻译中", "export": "导出中", "done": "已完成", "failed": "失败", "cancelled": "已取消",
}
DOWNLOAD_KINDS = [
    ("bilingual_srt", "中英双语 SRT", "text/plain; charset=utf-8"),
    ("bilingual_vtt", "中英双语 VTT", "text/vtt; charset=utf-8"),
    ("source_srt", "原文 SRT", "text/plain; charset=utf-8"),
    ("en_srt", "英文字幕 SRT", "text/plain; charset=utf-8"),
    ("txt", "纯文本 TXT", "text/plain; charset=utf-8"),
    ("zip", "打包 ZIP", "application/zip"),
]

st.set_page_config(page_title="离线语音转写与字幕生成", page_icon="🎙️", layout="wide")

if "api_base" not in st.session_state:
    st.session_state.api_base = DEFAULT_API


def api_base() -> str:
    return st.session_state.api_base.rstrip("/")


def fmt_duration(sec) -> str:
    if not sec:
        return "-"
    sec = int(round(float(sec)))
    return f"{sec // 60}:{sec % 60:02d}"


def fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


@st.cache_data(ttl=600, show_spinner=False, max_entries=128)
def _fetch_bytes(url: str) -> bytes:
    """从后端下载导出文件字节（同一 URL 在缓存有效期内不重复请求）。"""
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def _try_fetch(url: str) -> bytes | None:
    try:
        return _fetch_bytes(url)
    except Exception:  # noqa: BLE001
        return None


# ============================================================ 侧边栏：后端连接信息
with st.sidebar:
    st.title("🎙️ 语音转写工作台")
    st.session_state.api_base = st.text_input("后端 API 地址", value=st.session_state.api_base)

    health = None
    try:
        r = requests.get(api_base() + "/api/health", timeout=10)
        r.raise_for_status()
        health = r.json()
    except Exception as e:  # noqa: BLE001
        st.error(f"无法连接后端：{e}\n\n请先启动 API：`python -m uvicorn app.api:app`")

    tr: dict = {}
    if health:
        st.success(f"后端在线 · v{health['version']}")
        st.caption(f"推理设备：{health['device']} / {health['compute_type']}")
        tr = health.get("translation", {})
        if tr.get("available"):
            st.caption(f"翻译引擎：Ollama · `{tr.get('model')}` ✅")
        else:
            st.warning(f"翻译模型不可用：`{tr.get('model')}`（请确认本机 Ollama 在运行且已安装该模型）")
        st.caption("转写模型、音频语言、术语提示与音频预处理开关都在主区域「转写设置」中。")

    st.divider()
    st.caption("工作流程：上传音频 → 可选预处理（人声分离/降噪）→ VAD 分段 → faster-whisper 转写"
               "（分段 checkpoint，可断点续传）→ Ollama 逐句翻译对齐时间轴 → 导出 SRT / VTT / TXT")


# ============================================================ 主区域：转写设置（直接可见）
st.header("批量语音转写 · 字幕生成")
st.caption("支持 wav / mp3 / m4a / flac / mp4 等常见格式；同一文件重复上传会自动复用已有任务并从断点继续。")

model = None
lang_label = "自动检测"
translate = False
hotwords = ""
denoise_on = False
vocal_sep_on = False

if health:
    pre_cap = health.get("preprocess") or {}
    denoise_ok = bool((pre_cap.get("denoise") or {}).get("available"))
    vocal_sep_ok = bool((pre_cap.get("vocal_separation") or {}).get("available"))

    with st.container(border=True):
        st.markdown("#### ⚙️ 转写设置")
        c1, c2, c3 = st.columns([3, 2, 2])
        with c1:
            models = requests.get(api_base() + "/api/models", timeout=5).json().get("models", [])
            names = [m["name"] for m in models]
            if names:
                size_map = {m["name"]: m["size_mb"] for m in models}
                default_idx = next((i for i, m in enumerate(models) if m.get("default")), 0)
                model = st.selectbox(
                    "转写模型",
                    names,
                    index=default_idx,
                    format_func=lambda n: f"{n.replace('faster-whisper-', '')} · {size_map.get(n, 0):.0f} MB",
                    help="追求更高准确率可选 large-v3（比 turbo 更准但更慢、更占显存；"
                         "中文 CER 7.81%→约 6.7%（多次运行在 6.63%~6.89% 间波动），英文 WER 4.70%→4.26%）",
                )
        with c2:
            lang_label = st.selectbox(
                "音频语言",
                list(LANG_OPTIONS.keys()),
                index=0,
                help="中英文建议直接指定语种（zh / en），避免自动检测误判；自动检测时以第一块识别的语言为准",
            )
        with c3:
            translate = st.checkbox(
                "生成中英双语字幕",
                value=bool(tr.get("available")),  # 翻译不可用时默认关闭（禁用控件仍会返回 True，不能只靠 disabled）
                disabled=not tr.get("available"),
                help="中文音频翻译成英文，导出双语 SRT/VTT；需要本机 Ollama 翻译模型可用。",
            )

        hotwords = st.text_input(
            "术语提示（hotwords，可选）",
            value="",
            max_chars=300,
            placeholder="例：暨南大学, STM32, RFID, FastAPI",
            help="只填专有名词 / 专业术语，逗号或空格分隔，最多 300 字符；留空即不启用。"
                 "适合人名、校名、产品名、技术名词等容易被听成同音词的内容。",
        )

        p1, p2 = st.columns(2)
        with p1:
            denoise_on = st.checkbox(
                "降噪 / 人声增强",
                value=False,
                disabled=not denoise_ok,
                help="针对嘈杂、多人背景、远场录音做谱门限降噪（CPU 运行，不占显存）；默认关闭。",
            )
        with p2:
            vocal_sep_on = st.checkbox(
                "人声分离（歌曲 / 伴奏）",
                value=False,
                disabled=not vocal_sep_ok,
                help="针对带伴奏的歌曲 / 背景音乐音频，用 Demucs 提取人声后再转写；"
                     "模型约 80MB，已预置在 models/torch/ 时无需再下载；处理较慢；默认关闭。",
            )
        if not denoise_ok:
            st.caption("⚠ 降噪依赖未安装（pip install noisereduce），该开关暂不可用。")
        if not vocal_sep_ok:
            st.caption("⚠ 人声分离依赖未安装（pip install demucs torch），该开关暂不可用。")
        if denoise_on and vocal_sep_on:
            st.caption("已同时开启两项预处理：将先做人声分离，再对分离结果降噪，耗时会更长。")
else:
    st.error("后端未连接，无法加载转写设置。请确认 API 服务已启动（默认 http://127.0.0.1:8000）。")

st.divider()

# ============================================================ 主区域：上传
uploaded = st.file_uploader("选择或拖入音频文件（可多选）", type=UPLOAD_TYPES, accept_multiple_files=True)
can_start = bool(uploaded) and health is not None and model is not None
if st.button("🚀 上传并开始转写", type="primary", disabled=not can_start):
    progress = st.progress(0.0, text="上传中…")
    ok, fail = 0, 0
    for i, f in enumerate(uploaded):
        try:
            resp = requests.post(
                api_base() + "/api/jobs",
                files={"file": (f.name, f.getvalue())},
                data={
                    "model": model,
                    "language": LANG_OPTIONS[lang_label],
                    "translate": "true" if translate else "false",
                    "hotwords": hotwords.strip(),
                    "denoise": "true" if denoise_on else "false",
                    "vocal_separation": "true" if vocal_sep_on else "false",
                },
                timeout=600,
            )
            if resp.status_code >= 400:
                try:
                    detail = resp.json().get("detail") or resp.text
                except Exception:  # noqa: BLE001
                    detail = resp.text
                raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            st.error(f"{f.name} 提交失败：{e}")
        progress.progress((i + 1) / len(uploaded), text=f"已提交 {i + 1}/{len(uploaded)}：{f.name}")
    progress.empty()
    msg = f"已提交 {ok}/{len(uploaded)} 个文件"
    if fail:
        msg += f"，失败 {fail} 个"
    st.toast(msg, icon="✅" if not fail else "⚠️")
    st.rerun()


# ============================================================ 任务列表（自动刷新）
@st.fragment(run_every=2)
def jobs_panel() -> None:
    try:
        r = requests.get(api_base() + "/api/jobs", timeout=5)
        r.raise_for_status()
        jobs = r.json().get("jobs", [])
    except Exception as e:  # noqa: BLE001
        st.error(f"获取任务列表失败：{e}")
        return

    st.subheader(f"任务列表（{len(jobs)}）")
    if not jobs:
        st.info("暂无任务。上传音频后点击「上传并开始转写」。")
        return

    completed = [j for j in jobs if j["status"] == "completed"]
    if completed:
        ids = ",".join(j["id"] for j in completed)
        zip_data = _try_fetch(api_base() + f"/api/download_zip?ids={ids}")
        if zip_data is not None:
            st.download_button(
                f"📦 打包下载全部已完成字幕（{len(completed)} 个任务）",
                data=zip_data,
                file_name="transcripts.zip",
                mime="application/zip",
                key="dl_all_completed_zip",
            )
        else:
            st.caption("⚠ 批量打包下载暂不可用")

    for j in jobs:
        _render_job(j)


def _render_job(j: dict) -> None:
    icon = STATUS_ICON.get(j["status"], "❓")
    stage_cn = STAGE_LABEL.get(j.get("stage"), j.get("stage", ""))
    p = j.get("progress") or {}
    pct = float(p.get("percent", 0)) / 100.0

    with st.container(border=True):
        top = st.columns([5, 3, 3])
        with top[0]:
            st.markdown(f"**{icon} {j['filename']}**")
            st.caption(f"`{j['id']}` · 时长 {fmt_duration(j.get('duration'))} · 模型 {j['params'].get('model')}")
            tags: list[str] = []
            if j["params"].get("hotwords"):
                tags.append("术语提示")
            pre_opts = j["params"].get("preprocess") or {}
            if pre_opts.get("vocal_separation"):
                tags.append("人声分离")
            if pre_opts.get("denoise"):
                tags.append("降噪")
            if tags:
                st.caption("已启用：" + " · ".join(tags))
        with top[1]:
            step_text = p.get("preprocess_step")
            if step_text:
                extra = str(step_text)
            else:
                extra = f"分段 {p.get('chunks_done', 0)}/{p.get('chunks_total', 0)}"
                if p.get("translate_total"):
                    extra += f" · 翻译 {p.get('translated', 0)}/{p.get('translate_total', 0)}"
            st.progress(min(max(pct, 0.0), 1.0), text=f"{stage_cn} {p.get('percent', 0):.1f}% ｜ {extra}")
        with top[2]:
            if j["status"] in ("queued", "running"):
                if st.button("⏹ 取消", key=f"cancel_{j['id']}", use_container_width=True):
                    requests.post(api_base() + f"/api/jobs/{j['id']}/cancel", timeout=10)
                    st.rerun()
            elif j["status"] in ("failed", "cancelled"):
                label = "▶ 继续 / 重试"
                if st.button(label, key=f"resume_{j['id']}", use_container_width=True):
                    requests.post(api_base() + f"/api/jobs/{j['id']}/resume", timeout=10)
                    st.rerun()
            else:
                rtf = (j.get("stats") or {}).get("rtf", "-")
                seg_n = (j.get("stats") or {}).get("segments")
                st.caption(f"转写 RTF {rtf}" + (f" · {seg_n} 段" if seg_n else ""))

        if j["status"] == "completed":
            dl_items = [
                (kind, label, mime)
                for kind, label, mime in DOWNLOAD_KINDS
                if kind == "zip" or kind in (j.get("outputs") or {})
            ]
            # 用 3 列分两行布局，避免按钮文字被截断；全部走 Streamlit 下载（直接下载，不打开空白新标签页）
            for start in range(0, len(dl_items), 3):
                cols = st.columns(3)
                for col, (kind, label, mime) in zip(cols, dl_items[start:start + 3]):
                    with col:
                        url = api_base() + f"/api/jobs/{j['id']}/download/{kind}"
                        data = _try_fetch(url)
                        if kind == "zip":
                            fname = f"{Path(j.get('filename', 'audio')).stem}_{j['id'][:8]}.zip"
                        else:
                            rel = (j.get("outputs") or {}).get(kind, "")
                            fname = Path(rel).name if rel else f"{j['id']}_{kind}.txt"
                        if data is not None:
                            st.download_button(
                                label,
                                data=data,
                                file_name=fname,
                                mime=mime,
                                key=f"dl_{j['id']}_{kind}",
                                use_container_width=True,
                            )
                        else:
                            st.button(label, key=f"dl_fail_{j['id']}_{kind}", disabled=True, use_container_width=True)

        if j.get("error"):
            st.error(f"错误：{j['error']}")
        for w in (j.get("warnings") or []):
            st.warning(f"提示：{w}")

        # 删除任务：运行中的任务需先取消（后端会返回 409）；删除会同时移除任务记录、checkpoint 和导出字幕
        if j["status"] != "running":
            with st.popover("🗑 删除任务"):
                st.caption("将删除该任务的任务记录、断点进度与已导出的字幕文件，不可恢复。")
                if st.button("确认删除", key=f"confirm_delete_{j['id']}", type="primary"):
                    try:
                        rr = requests.delete(api_base() + f"/api/jobs/{j['id']}", timeout=10)
                        if rr.status_code >= 400:
                            try:
                                detail = rr.json().get("detail") or rr.text
                            except Exception:  # noqa: BLE001
                                detail = rr.text
                            raise RuntimeError(f"HTTP {rr.status_code}: {detail}")
                        _fetch_bytes.clear()
                    except Exception as e:  # noqa: BLE001
                        st.error(f"删除失败：{e}")
                    else:
                        st.toast(f"已删除：{j['filename']}", icon="🗑️")
                        st.rerun()

        with st.expander("查看转写结果"):
            try:
                detail = requests.get(api_base() + f"/api/jobs/{j['id']}", timeout=10).json()
            except Exception as e:  # noqa: BLE001
                st.warning(f"读取详情失败：{e}")
                return
            res = detail.get("result") or {}
            segs = res.get("segments") or []
            if not segs:
                st.caption("暂无结果（任务尚未完成，或 VAD 未检测到语音）")
                return
            st.caption(f"识别语言：{res.get('language')} · 共 {len(segs)} 条字幕")
            lines = []
            for s in segs[:400]:
                lines.append(f"`{fmt_ts(s['start'])} → {fmt_ts(s['end'])}`  {s['text']}")
                if s.get("translation"):
                    lines.append(f"　　**{s['translation']}**")
            st.markdown("\n\n".join(lines))
            if len(segs) > 400:
                st.caption(f"（仅预览前 400 条，共 {len(segs)} 条，完整内容请下载字幕文件）")


jobs_panel()