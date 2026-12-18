# 离线长音频语音转写与字幕生成流水线

> 基于 **faster-whisper（CTranslate2）+ Silero VAD + 本地 Ollama `qwen3:8b`** 的纯离线语音转写工具：
> 长音频自动切块、分块级 checkpoint 断点续传、逐句中英双语字幕，提供 **FastAPI 后端 + Streamlit 前端 + CLI**，并附带 AISHELL-1 / LibriSpeech 的 **CER、WER、RTF、峰值显存** 四项指标评测。

## 功能特性

- **纯离线运行**：Whisper 权重保存在本地 `models/`，VAD 为 faster-whisper 内置 Silero VAD（ONNX 本地推理），翻译由本机 Ollama 的 `qwen3:8b` 完成，运行期不访问网络。
- **长音频友好**：Silero VAD 先找出语音段，间隔大于 1.5 秒的静音直接丢弃、不送入模型（避免 Whisper 在静音上“复读”幻觉），相邻短停顿合并为 ≤25 秒的转写块，避免超过 Whisper 30 秒窗口。
- **VAD 漏检自动兜底**：Silero 是“语音”VAD，遇到歌声 / 带伴奏的音乐 / 强噪声时可能几乎检不出语音（曾出现 77 秒歌曲只检出开头 0.6 秒、整段只转写出一句 “Oh”）。当音频 ≥8 秒、VAD 检出占比 <15% 且整段并不静音（RMS > -48 dBFS）时，自动回退为**按能量谷底连续切块**（每块 ≤25 秒、覆盖整段、在窗口末尾找 50ms 帧能量最低处下刀），并在任务 `warnings` / 界面 / CLI 中明确提示；纯静音不会触发回退。回退模式下部分片段可能并无清晰人声，字幕属于**低置信输出**（可能含重复短句或“谢谢观看”类幻觉），任务结果 `result.stats.low_confidence=true` 且警告文案会提示人工核对。
- **分块级断点续传**：每转写完一个 VAD 块便立刻原子写盘（`checkpoint.json`）。任务被取消、进程崩溃或断电后，重新 `resume` 只补未完成的块，已完成块不重复计算；音频指纹或模型/参数变化时旧进度自动作废，杜绝错配复用。
- **逐句对齐的双语字幕**：翻译以“字幕条”为单位、按编号批量请求 `qwen3:8b`，译文与原文共用同一条时间轴（不是整段翻译后再硬切）；带译文缓存和解析失败时的二分重试。
- **多格式导出**：原文 SRT、双语 SRT、双语 VTT、纯译文 SRT、纯文本 TXT，以及打包 ZIP。
- **批量与任务复用**：一条 API 连续提交多个文件；同一文件 + 同一参数重复提交自动复用已有任务/已有进度。
- **前后端分离**：FastAPI 暴露完整 REST API（可在 `/docs` 调试），Streamlit 只做界面交互；CLI 可完全脱离 Web 层独立使用。
- **WebUI 易用性**：转写模型、音频语言、中英双语字幕、术语提示与音频预处理开关集中在主区域「转写设置」面板（窄窗口/内置浏览器也能直接看到）；字幕下载改为直接触发浏览器下载（不会打开空白新标签页），3 列分两行排列避免文字截断。
- **术语提示（hotwords）**：可选输入专有名词 / 专业术语（如人名、校名、STM32、FastAPI 等），传入 Whisper 解码提示以减少同音错字；留空即不启用，最多 300 字符，并计入任务参数哈希与 checkpoint 指纹。
- **可选音频预处理**（默认关闭，单独开关）：① **降噪/人声增强**（noisereduce 谱门限，针对嘈杂/多人背景录音，CPU 运行不占显存）；② **人声分离**（Demucs `htdemucs`，针对歌曲/伴奏提取人声，PyTorch CPU 运行，首次需下载约 80MB 权重到 `models/torch/`，之后离线可用）。预处理结果写入 `job.preprocess_info` 与 `result.stats.preprocess`，可断点复用中间产物。
- **可量化评测**：`evaluate/` 一键下载公开数据集并输出 CER / WER / RTF / 峰值显存 四项指标。

## 效果预览

双语字幕（`bilingual.srt`，原文 + 译文同条、时间轴一致）：

```srt
1
00:00:00,024 --> 00:00:03,924
大家好,欢迎来到今天的语音识别课程。
Hello everyone, welcome to today's speech
recognition course.

2
00:00:04,844 --> 00:00:10,044
这节课我们主要介绍长音频转写的基本原理和
常见问题。
In this lesson, we'll mainly introduce the
basic principles and common issues of long
audio transcription.
```

WebUI 预览（上传音频、集中设置转写参数，查看任务进度并直接下载字幕）：

![Web UI](docs/screenshots/webui.png)

## 评测结果摘要

数据：AISHELL-1 测试集随机 200 条（中文 CER）+ LibriSpeech test-clean dummy 73 条（英文 WER）；GPU 为 RTX 4060 Laptop 8GB，`float16`。完整表格、口径与局限见 [`evaluate/results/results.md`](evaluate/results/results.md)。

| 模型 | 设备 / 精度 | CER ↓（AISHELL 200 条） | WER ↓（LibriSpeech 73 条） | RTF ↓（中 / 英） | 峰值显存 MB（中 / 英） | 模型加载 |
|---|---|---:|---:|---:|---:|---:|
| `large-v3` | cuda / float16 | **6.63%** | **4.26%** | 0.165 / 0.139 | 4635 / 3835 | 8.0 s |
| `large-v3-turbo`（默认） | cuda / float16 | 7.81% | 4.70% | 0.085 / 0.064 | 2243 / 2179 | 4.2 s |
| `small` | cuda / float16 | 11.09% | 7.39% | 0.060 / 0.053 | 1003 / 1003 | 1.3 s |
| `small` | cpu / int8 | 11.32% | 7.22% | 0.582 / 0.402 | —（不占 GPU） | 1.6 s |

- **精度**：`large-v3` 最好（CER 6.63% / WER 4.26%）；`turbo` 只差约 1.2 个 CER 点（7.81% / 4.70%），而 **RTF 只有 large-v3 的一半、峰值显存 2.2GB（不到 large-v3 4.6GB 的一半）**，是速度 / 精度 / 显存最均衡的默认选择（RTF 0.085 ≈ 1 分钟音频转写 5 秒）。
- **CPU 兜底**：`small` int8 在 18 线程 CPU 上 RTF 0.58（约 1.7 倍实时、零显存占用），CER 仅比 GPU fp16 高 0.23 个百分点，适合没有独显的机器。
- **误差观察**：AISHELL 子集中有 3 条（`aishell_0082 / 0116 / 0136`）触发 Whisper 中文典型的“字幕组式”幻听（如“中文字幕志愿者”），按当前归一化口径这 3 条在 `large-v3` 上贡献 56 个错误（约 1.8 个百分点，剔除后其余 197 条有效 CER ≈ 4.88%），在 `large-v3-turbo` 上同样贡献 56 个错误（剔除后有效 CER ≈ 6.08%）。这 3 条在温度回退时含随机采样，多次运行的输出不稳定：全量重跑时 `large-v3` 为 210 个错误（CER 6.89%），所以 `large-v3` 的 CER 实测在 6.63%~6.89% 间波动（其余 197 条逐条一致）。线上流水线的 VAD 静音丢弃、`no_speech` 阈值过滤与固定模板过滤用于缓解此类幻觉。

**发布前复测（2026-12-18）**：完成字幕切分修复与文档收尾后，47 项单元测试全部通过；用同一套 `large-v3-turbo`（cuda/float16、beam 5）复测真实数据集，结果与上表一致并在已知波动范围内：AISHELL-1 200 条 CER **8.00%**（244/3049，较 7.81% 高 0.19 个百分点，属含随机温度回退样本的波动）、LibriSpeech 73 条 WER **4.70%**（54/1150）、MINDS-14 zh 120 条 CER 15.93%（463/2906）、MINDS-14 en 120 条 WER 31.75%（556/1751）、ASCEND 150 条 CER 14.61%（473/3237），峰值显存 2179–2243 MB。另用真实拼接长音频跑通隔离 API 全流水线：AISHELL 200 条拼接 18.98 分钟 CER 6.95%（RTF 0.032、53 块、41.9 秒）、LibriSpeech 拼接 8.63 分钟 WER 4.09%（RTF 0.028、24 块、16.6 秒）；取消/恢复断点续传、删除任务清理任务与输出目录及 6 类下载均验证通过。

## 系统架构

```text
                 ┌──────────────────────────── 前端 / 调用方 ────────────────────────────┐
                 │    Streamlit Web UI (:8501)              CLI (python -m app.cli)      │
                 └────────────────┬──────────────────────────────────┬────────────────────┘
                                  │ HTTP / JSON                      │ 进程内直接调用
                                  ▼                                  ▼
        ┌──────────────────────── FastAPI 后端 app/api.py (:8000) ───────────────────────┐
        │ 提交任务 / 查询进度 / 取消 / 恢复 / 获取结果 / 下载字幕 / 批量 ZIP             │
        └──────────────────────────────────┬─────────────────────────────────────────────┘
                                           ▼
        ┌──────────────────────────── 任务层 ────────────────────────────────────────────┐
        │ JobStore   data/jobs/<job_id>/：job.json、checkpoint.json、translations.json  │
        │ JobQueue   后台线程执行 + 取消事件；同一个 job 串行、互不阻塞 API 线程         │
        └──────────────────────────────────┬─────────────────────────────────────────────┘
                                           ▼
        ┌──────────────────────── 流水线 app/pipeline.py ───────────────────────────────┐
        │ ① 预处理   ffmpeg → 16kHz 单声道 16bit WAV                                     │
        │            └─ 可选：人声分离（Demucs，歌曲/伴奏）→ 降噪（noisereduce，嘈杂场景）│
        │ ② 分块     Silero VAD → 语音段 → 合并成 ≤25s 转写块（chunks.json）             │
        │            └─ VAD 漏检（歌声/音乐/强噪声）→ 自动回退能量谷底连续切块 + 警告    │
        │ ③ 转写     faster-whisper 逐块转写（ModelManager 缓存已加载模型）              │
        │            └─ 每块完成即写 checkpoint.json（断点续传）+ 疑似幻觉段过滤         │
        │ ④ 翻译     本地 Ollama qwen3:8b，按字幕条编号批量翻译（缓存 + 二分重试）       │
        │ ⑤ 导出     超长句切分 → SRT / VTT / TXT（纯 Python 实现），译文与原文时间轴对齐     │
        └─────────────────────────────────────────────────────────────────────────────────┘
```

## 目录结构

```text
offline-voice-subtitle-pipeline/
├── app/                    # 核心代码
│   ├── config.py           # 配置 dataclass（支持 VOICE_* 环境变量覆盖）
│   ├── audio.py            # ffmpeg / ffprobe 预处理与 16k WAV 读写
│   ├── preprocess.py       # 可选音频预处理：noisereduce 降噪 + Demucs 人声分离
│   ├── vad.py              # Silero VAD：语音段检测 + 打包转写块 + 漏检时的能量谷底回退切块
│   ├── transcriber.py      # faster-whisper 模型管理与单块转写（hotwords + 幻觉过滤）
│   ├── translate.py        # Ollama qwen3:8b 逐句翻译（缓存、编号解析、二分重试）
│   ├── checkpoint.py       # 分块 checkpoint（原子写盘 + 指纹校验 + 续传）
│   ├── subtitles.py        # 长句切分 + SRT / VTT / TXT 导出
│   ├── jobs.py             # 任务存储（data/jobs/<job_id>/）
│   ├── pipeline.py         # 端到端流水线：预处理→VAD→转写→翻译→导出
│   ├── worker.py           # 任务队列（线程池 + 取消事件）
│   ├── api.py              # FastAPI 接口
│   ├── cli.py              # 命令行
│   ├── webui.py            # Streamlit 前端
│   ├── cuda_env.py         # Windows 下注册 pip 安装的 CUDA DLL 目录
│   └── utils.py            # 原子写 JSON、sha256、文件名清洗等工具
├── evaluate/               # 评测
│   ├── datasets.py         # AISHELL-1 子集 / LibriSpeech dummy 下载、解包、manifest
│   ├── datasets_extra.py   # MINDS-14（中/英电话口语）/ ASCEND（粤英混合）下载与抽样
│   ├── degradations.py     # 可控音频退化（白噪声 / babble / 混响 / 电话窄带 / 合成 BGM）
│   ├── metrics.py          # 文本归一化、编辑距离、CER、WER
│   ├── run_eval.py         # 基础评测入口（CER / WER / RTF / 峰值显存）
│   ├── run_multi_type_eval.py  # 多场景准确率评测（真实多数据集 + 受控退化）
│   └── results/            # results.json、results.md、multi_type_report.md、predictions/*.jsonl
├── docs/
│   └── screenshots/        # README 界面截图（webui.png）
├── scripts/
│   ├── download_models.py  # 下载 faster-whisper 模型到 models/（ModelScope，分块 + sha256）
│   └── e2e_api_test.py     # API 端到端测试：上传→取消→续传→下载（需先启动后端）
├── tests/
│   ├── test_core.py        # 27 项单元测试（字幕导出/空输出与中英混排切分、checkpoint、翻译解析与可用性、任务复用/删除、API 守卫与恢复、模型 LRU 缓存、hotwords、预处理、原子写重试等）
│   ├── test_metrics.py     # 9 项指标测试（中文归一化/繁转简/数字折算、CER、WER）
│   ├── test_vad.py         # 6 项 VAD 测试（能量谷底切块、VAD 漏检回退、静音/短音频不回退）
│   └── test_degradations.py # 5 项退化函数测试（SNR 精度、确定性、电话窄带带宽等）
├── samples/                # 示例音频（sample_zh.wav / sample_en.wav / long_demo.wav）
├── run_app.py              # 一键同时启动后端与前端（就绪后自动打开浏览器）
├── start.bat               # Windows 双击一键启动（检查 .venv / ffmpeg 后调用 run_app.py）
├── requirements.txt        # 直接依赖（固定版本）
├── requirements.lock.txt   # 完整依赖快照（pip freeze）
├── LICENSE                 # MIT 许可证
└── README.md
```

运行期目录（已 `.gitignore`，不随仓库提交）：

```text
models/                     # faster-whisper-large-v3 / large-v3-turbo / small
data/jobs/<job_id>/         # job.json、checkpoint.json、chunks.json、translations.json …
data/eval_sets/             # 评测数据集与 manifest（由 evaluate/datasets.py 生成）
outputs/<job_id>/           # 最终字幕文件
```

## 环境要求

- Python 3.12（Windows / Linux 均可）
- FFmpeg：`ffmpeg`、`ffprobe` 在 PATH 中
- NVIDIA GPU（推荐；RTX 4060 Laptop 8GB 实测）或纯 CPU 运行（`small` + `int8` 兜底）。Windows 下 CUDA/cuDNN 运行库由 pip 包提供，无需另装 CUDA Toolkit
- 翻译：[Ollama](https://ollama.com/)（本机 `http://127.0.0.1:11434`）并已拉取 `qwen3:8b`
- 可选音频预处理：已包含在 `requirements.txt`（`noisereduce` 降噪、`demucs` + `torch` CPU 版人声分离）；不启用时无额外运行开销

## 安装与模型下载

```powershell
# 1) 虚拟环境 + 依赖（Windows PowerShell）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2) 下载 faster-whisper 模型到 models/（默认 3 个，可断点续传 + sha256 校验）
.\.venv\Scripts\python.exe scripts\download_models.py

# 3) 翻译模型（若本机 Ollama 还没有）
ollama pull qwen3:8b
```

| 模型目录（`models/` 下） | 用途 | 磁盘占用 |
|---|---|---|
| `faster-whisper-large-v3-turbo` | **默认**，速度/精度最均衡 | ~1.5 GB |
| `faster-whisper-large-v3` | 最高精度，较慢 | ~2.9 GB |
| `faster-whisper-small` | 轻量、CPU 兜底 | ~0.5 GB |

> 说明：`av==16.1.0` 已固定在依赖里。PyAV 19.x 移除了 `metadata_errors` 参数，与 faster-whisper 1.2.1 不兼容。

## 快速开始

### 1) 一键启动 Web（后端 + 前端）

```powershell
.\.venv\Scripts\python.exe run_app.py
```

> 也可以直接**双击项目根目录的 `start.bat`**：自动检查 `.venv` 与 `ffmpeg`、启动后端 + 前端，并在页面就绪后自动打开浏览器（设环境变量 `VOICE_NO_BROWSER=1` 可关闭自动打开）；关闭窗口或按 Ctrl+C 同时结束后端与前端。

- 前端页面：<http://localhost:8501>（主区域「转写设置」可选模型/语言/翻译/术语提示/降噪/人声分离；上传音频、看进度、取消/续传、删除任务、直接下载字幕、预览结果）
- 下载按钮通过 Streamlit 直接触发浏览器下载（不打开空白新标签页），每个任务提供双语 SRT/VTT、原文 SRT、英文字幕 SRT、纯文本 TXT 与 ZIP
- 后端接口：<http://127.0.0.1:8000>，交互式文档 <http://127.0.0.1:8000/docs>

也可分开启动：

```powershell
# 终端 A：后端
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
# 终端 B：前端
.\.venv\Scripts\python.exe -m streamlit run app/webui.py --server.port 8501
```

### 2) CLI（无需启动 Web）

```powershell
# 转写单个中文音频并生成双语字幕
.\.venv\Scripts\python.exe -m app.cli transcribe samples\sample_zh.wav --language zh

# 批量转写（多个文件依次处理），指定模型、关闭翻译
.\.venv\Scripts\python.exe -m app.cli transcribe a.mp3 b.wav --model faster-whisper-large-v3 --no-translate

# 术语提示（可选）
.\.venv\Scripts\python.exe -m app.cli transcribe 讲座.mp3 --language zh --hotwords "暨南大学, STM32, FastAPI"

# 可选音频预处理（默认关闭，可同时开启：先人声分离再降噪）
.\.venv\Scripts\python.exe -m app.cli transcribe 嘈杂录音.wav --denoise
.\.venv\Scripts\python.exe -m app.cli transcribe 歌曲.m4a --language zh --vocal-separation

# 查看本地模型 / 任务列表
.\.venv\Scripts\python.exe -m app.cli models
.\.venv\Scripts\python.exe -m app.cli jobs

# 恢复未完成任务（从 checkpoint 断点续传）
.\.venv\Scripts\python.exe -m app.cli resume <job_id>

# 删除任务（任务记录 + checkpoint + 已导出字幕；运行中的任务需先取消）
.\.venv\Scripts\python.exe -m app.cli delete <job_id>
.\.venv\Scripts\python.exe -m app.cli delete --all   # 删除所有非运行中的任务
```

### 3) HTTP API 示例

```powershell
# 提交任务（multipart 上传；可选参数：hotwords、denoise=true、vocal_separation=true）
curl.exe -X POST http://127.0.0.1:8000/api/jobs -F "file=@samples/sample_zh.wav" -F "language=zh" -F "translate=true"
curl.exe -X POST http://127.0.0.1:8000/api/jobs -F "file=@samples/sample_zh.wav" -F "language=zh" -F "translate=false" -F "hotwords=暨南大学, STM32" -F "denoise=true"

# 查询任务
curl.exe http://127.0.0.1:8000/api/jobs/<job_id>

# 下载双语字幕
curl.exe -o bilingual.srt http://127.0.0.1:8000/api/jobs/<job_id>/download/bilingual_srt
```

### 4) 评测

```powershell
# 默认：large-v3 / turbo / small 三个 GPU 模型，AISHELL 200 条 + LibriSpeech 73 条
.\.venv\Scripts\python.exe -m evaluate.run_eval --include-cpu

# 冒烟（每个集只测 5 条）
.\.venv\Scripts\python.exe -m evaluate.run_eval --models small --quick

# 多场景准确率评测（真实多类型数据集 + 受控退化，默认 turbo，产物见 multi_type_report.md）
.\.venv\Scripts\python.exe -m evaluate.run_multi_type_eval
.\.venv\Scripts\python.exe -m evaluate.run_multi_type_eval --quick   # 小样本冒烟
```

首次运行会自动从 hf-mirror 下载评测数据（AISHELL-1 测试集首个 parquet 347MB + LibriSpeech dummy 9MB，分块可续传 + sha256 校验），解包到 `data/eval_sets/`；之后直接复用。多场景评测还会额外下载 MINDS-14（中/英各约 31/33MB）与 ASCEND test（约 101MB）。

### 5) 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q            # 47 项单元测试（核心模块 + 评测指标 + VAD 回退 + 退化函数）
.\.venv\Scripts\python.exe scripts\e2e_api_test.py # API 端到端（需先启动后端，默认访问 http://127.0.0.1:8000）
```

> 运行 `scripts/e2e_api_test.py` 前，请先在另一个终端启动后端（见上方「分开启动」的 uvicorn 命令）；脚本会读取 `samples/long_demo.wav` 验证长音频取消→断点续传→下载，缺少该文件时会跳过取消/续传部分。

## 输出产物

任务完成后位于 `outputs/<job_id>/`（也可通过下载接口获取）：

| 下载类型（API `kind`） | 文件名 | 内容 |
|---|---|---|
| `source_srt` | `<音频名>.source.srt` | 原文（识别语言）字幕 |
| `bilingual_srt` | `<音频名>.bilingual.srt` | 中英双语字幕（原文行 + 译文行，同一条时间轴） |
| `bilingual_vtt` | `<音频名>.bilingual.vtt` | 同上，WebVTT 格式 |
| `en_srt` | `<音频名>.en.srt` | 仅英文译文（翻译开启时生成） |
| `txt` | `<音频名>.txt` | 纯文本转写稿 |
| `zip` | `<job_id>.zip` | 以上全部打包 |

长句会按语言自动切分（中文约 36 字、英文约 83 字符按词边界），超过时在句内标点处拆成多条字幕，时间按字数比例分配，保证单条字幕可读；不会把英文单词切碎。

## 关键设计

### 1. VAD 切块（防静音幻觉 + 适配 30 秒窗口）

`app/vad.py` 调用 faster-whisper 内置 Silero VAD（`get_speech_timestamps`，参数可在 `VOICE_VAD_*` 覆盖）：

| 参数 | 默认值 | 作用 |
|---|---|---|
| `threshold` | 0.5 | 语音概率阈值 |
| `min_speech_duration_ms` | 200 | 短于此的片段丢弃 |
| `min_silence_duration_ms` | 500 | 静音超过此值才断开 |
| `speech_pad_ms` | 200 | 语音前后补齐，避免吃掉首尾音 |
| `max_chunk_seconds` | 25.0 | 单块上限（Whisper 窗口 30s，留余量） |
| `merge_gap_seconds` | 1.5 | 相邻语音段间隔 ≤1.5s 且合并后 ≤25s 时合成一块 |
| `fallback_min_coverage` | 0.15 | VAD 检出语音占比低于此值 → 视为漏检，候选回退（`VOICE_VAD_FALLBACK_MIN_COVERAGE`） |
| `fallback_min_duration_s` | 8.0 | 仅对不短于此的音频做回退判断（`VOICE_VAD_FALLBACK_MIN_DURATION_S`） |
| `fallback_min_rms_dbfs` | -48.0 | 整段 RMS 需高于此值（非静音）才回退（`VOICE_VAD_FALLBACK_MIN_RMS_DBFS`） |

静音段被整体丢弃，只把含语音的块送进模型，显著减少长音频在静音处的复读/幻听；同时模型逐块独立转写（`condition_on_previous_text=False`），并过滤 `no_speech_prob > 0.6 且 avg_logprob < -1.0` 的疑似幻觉段，以及 Whisper 训练数据残留的固定模板文本（如“优优独播剧场——YoYo Television Series Exclusive”“请不吝点赞 订阅 转发”等）。

**VAD 漏检回退（`plan_chunks`）**：`build_chunks`（纯 VAD）检出覆盖率过低且音频不是静音时，改用 `build_energy_chunks`：按 50ms 帧计算 RMS，在每个 ≤25 秒窗口上限前的 5 秒搜索范围内找能量最低帧下刀，得到首尾相接、覆盖全段的连续块（返回的 `info["mode"] == "energy_fallback"`，同时写入任务 `warnings`）。回退计划参与 checkpoint 指纹（`chunk_plan_sha`），因此同一音频的 VAD 结果与回退结果不会混用。纯静音仍返回空块、不回退，避免凭空生成字幕。

### 2. 分块级 checkpoint 断点续传

- 任务目录 `data/jobs/<job_id>/`，`job_id = sha256(文件内容)[:12] + "_" + 配置哈希[:8]`，**同一文件 + 同一参数**才会落到同一任务。
- `checkpoint.json` 记录 `fingerprint`（音频 sha256、模型、语言、beam size、VAD 参数、hotwords、预处理开关、翻译开关，以及分块计划的 `chunk_plan_sha`）与 `done`（每个已完成块的 segments 全局时间戳、耗时）。任意一项变化指纹即不匹配，旧进度作废重来。
- 每完成一块就 `atomic_write_json`（写临时文件 → `os.replace`），进程崩溃不会留下半截 JSON。Windows 下若目标文件恰好被其他线程/进程读取（如前端每 2 秒轮询 `/api/jobs`、或 CLI 与 Web 服务并发），`os.replace` 可能抛 `PermissionError`（WinError 5/32），因此替换步骤带 12 次指数退避重试（约 1.5 秒上限），仍失败才报错并清理临时文件。
- 取消（`POST /api/jobs/{id}/cancel` 或界面按钮）/ 失败后状态为 `cancelled` / `failed`，`resume`（或重新提交同一文件）从下一个未完成块继续，已完成块不重复推理。
- 首块检测到的语言写入 checkpoint，后续块复用同一语言，避免逐块语言抖动。
- 服务启动时 `recover_interrupted` 会把上次退出时仍处于 `queued` / `running` 的任务重置为 `queued` 并重新入队，已完成的块直接从 checkpoint 复用。

### 3. 逐句对齐的双语字幕（Ollama `qwen3:8b`）

- 翻译在转写完成后进行：把字幕条按编号（`1. … 2. …`）分批（默认 12 条/批）发给 `qwen3:8b`（`think=False`、`temperature=0.2`、`keep_alive=5m`）。
- 模型返回逐条编号译文，程序按编号回填到**同一条字幕**，译文天然与原文共用时间轴；某条编号缺失或解析失败时该批自动二分重试，最差降级为逐条翻译，不会整段错位。
- 译文按 `sha1(model + text)` 缓存在 `translations.json`，续传/重跑不重复请求。
- 导出时中文字幕按约 20 字、英文按约 42 字符折行；超长句先切分再导出。

### 4. 术语提示（hotwords）与可选音频预处理

- **术语提示**：`POST /api/jobs` 的 `hotwords` 表单字段 / CLI `--hotwords` / WebUI「术语提示」输入框，把专有名词传给 faster-whisper 的 `hotwords` 参数（原始模型解码提示），最多 300 字符、留空即 `None` 与原行为一致；参与任务参数哈希与 checkpoint 指纹，因此同一文件换术语会生成新任务，不会误用旧 checkpoint。
- **降噪（`denoise=true` / `--denoise`）**：`app/preprocess.py` 用 `noisereduce` 对 16k 单声道波形做谱门限降噪（默认 `prop_decrease=0.8`，`VOICE_DENOISE_PROP_DECREASE` 可调），适合嘈杂/多人背景/远场录音；CPU 运行、不占显存。极短（<0.2s）或近静音音频直接跳过。注意：较强降噪可能损伤人声，建议只在确有噪声时开启。
- **人声分离（`vocal_separation=true` / `--vocal-separation`）**：用 Demucs `htdemucs`（PyTorch CPU）子进程分离出 `vocals.wav` 再转 16k WAV 送入 VAD/转写，适合歌曲/带伴奏音频；权重首次运行下载到 `models/torch/`（约 80MB），之后离线可用。实测 77 秒歌曲（nosie.m4a）人声分离耗时约 96 秒、随后转写 2.7 秒（RTF 0.0345）。
- 两个开关可同时启用：顺序为**先人声分离 → 再降噪**；中间产物 `audio16k.vocals.wav` / `audio16k.denoised.wav` 缓存在任务目录，预处理中断后重跑可复用。启用记录写入 `job.preprocess_info` 与 `result.stats.preprocess`，界面任务卡片会显示「已启用：人声分离 / 降噪 / 术语提示」。
- 依赖缺失时：`/api/health` 的 `preprocess` 字段会返回 `available=false`，WebUI 对应开关自动禁用；直接调用 API/CLI 会得到明确错误提示（不会让主流程崩溃）。

## API 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务状态、设备/精度、可用模型、翻译模型是否就绪、可选预处理依赖是否可用（`preprocess.denoise.available` / `preprocess.vocal_separation.available`） |
| GET | `/api/models` | 列出 `models/` 下可用本地模型 |
| POST | `/api/jobs` | 上传音频创建任务（multipart：`file`、`model`、`language`、`translate`、`beam_size`、`hotwords`、`denoise`、`vocal_separation`）；同文件同参数复用任务，上次失败/取消则自动续传 |
| GET | `/api/jobs` | 任务列表（含进度、状态、精简 `stats`） |
| GET | `/api/jobs/{job_id}` | 任务详情（阶段、进度、checkpoint 块完成数、错误信息） |
| POST | `/api/jobs/{job_id}/cancel` | 取消正在排队/运行的任务（已完成则 400） |
| POST | `/api/jobs/{job_id}/resume` | 恢复 failed / cancelled 任务（从 checkpoint 续传） |
| DELETE | `/api/jobs/{job_id}` | 删除任务（运行中返回 409，需先取消） |
| GET | `/api/jobs/{job_id}/result` | 转写 + 翻译结果 JSON（含分段文本与时间戳） |
| GET | `/api/jobs/{job_id}/download/{kind}` | 下载字幕：`source_srt` / `bilingual_srt` / `bilingual_vtt` / `en_srt` / `txt` / `zip` |
| GET | `/api/download_zip?ids=a,b` | 批量打包下载已完成任务（不传 `ids` 打包全部已完成任务） |

配置项均可通过环境变量 `VOICE_*` 覆盖（详见 `app/config.py`），常用：`VOICE_DEFAULT_MODEL`、`VOICE_DEVICE`（auto/cuda/cpu）、`VOICE_COMPUTE_TYPE`（auto/float16/int8）、`VOICE_BEAM_SIZE`、`VOICE_OLLAMA_MODEL`、`VOICE_API_PORT`、`VOICE_UI_PORT`、`VOICE_WORKERS`（后台并发，默认 1）、`VOICE_MAX_CACHED_MODELS`（进程内缓存模型数上限，默认 1，超出按 LRU 淘汰以释放显存）、`VOICE_DENOISE_PROP_DECREASE`、`VOICE_DEMUCS_MODEL`、`VOICE_DEMUCS_TIMEOUT`。

> 行为约定：`POST /api/jobs` 的 `translate=true` 在提交时先检查 Ollama 与翻译模型是否可用，不可用直接返回 `400`（避免转写完成后才在翻译阶段失败）；`/api/jobs/{id}/resume` 只对 `failed / cancelled` 重新入队，`queued / running / completed` 直接返回当前状态（防止同一任务被并发重复执行）；`POST /api/jobs` 只接受 `SUPPORTED_EXTS` 中的音频/视频扩展名，其它扩展名直接 `400`。

## 评测说明

| 项目 | 口径 |
|---|---|
| 中文 CER | AISHELL-1 测试集随机 200 条（`seed=42`，来自 `AudioLLMs/aishell_1_zh_test` 首个 parquet，共 2307 行）；按“字”编辑距离。归一化：NFKC、小写、繁→简（OpenCC `t2s`）、中文数字/阿拉伯数字统一折算（五千→5000、3.5亿→350000000、十九点六→19.6）、“百分之”→`%`、只保留汉字/字母/数字；错误数 ÷ 参考总字数 |
| 英文 WER | LibriSpeech test-clean dummy 73 条（`hf-internal-testing/librispeech_asr_dummy`）；按“词”编辑距离，小写、去标点与撇号、空白切词；错误数 ÷ 参考总词数 |
| RTF | 转写总耗时 ÷ 音频总时长（不含模型加载与音频解码；加载耗时单列）。同一模型多次运行会有小幅波动（如 turbo 全量评测 0.085~0.088、个别退化条件 0.084~0.197），比较时看相对大小而非末位小数 |
| 峰值显存 | 评测期间 pynvml 每 50ms 采样 `nvmlDeviceGetMemoryInfo().used` 的最大值（整卡已用，含权重 + CUDA 上下文 + 推理临时显存 + 桌面/其它进程基线；若 Ollama 等也占着 GPU 会抬高绝对值，因此建议同机独占对比，关注相对差异） |
| 推理设置 | 整句送入（评测音频均为单句短音频，`vad_filter=False`，与流水线中“VAD 切块后逐块转写”的推理路径一致）；`beam_size=5`、`condition_on_previous_text=False`、幻觉过滤阈值与线上一致 |

复现：`python -m evaluate.run_eval --include-cpu`；产物在 `evaluate/results/`：
`results.json`（机器可读）、`results.md`（完整表格）、`predictions/<model>__<dataset>.jsonl`（逐条参考文本、识别文本、耗时，可复核错误样本）。

**评测的边界**：

- 本评测只覆盖“短句识别”的 CER / WER / RTF / 峰值显存；翻译质量、长音频流畅度、断点续传收益不在这四项指标内（另由单元测试与 `scripts/e2e_api_test.py` 验证功能正确性）。
- 样本为抽样子集（AISHELL 200 条 ≈ 17.3 分钟音频；LibriSpeech dummy 73 条 ≈ 8 分钟音频），绝对数值会与论文全量测试集有出入，模型之间相对排序更可靠。
- `small` CPU int8 的英文 WER（7.22%）略低于 GPU fp16（7.39%），属于小样本波动，不代表 CPU 更准。
- 指标存在运行间波动：除了上面的 RTF/显存，CER/WER 也会因含低信息量样本（温度回退时随机采样，见上文 3 条 AISHELL 样本）、多类型评测中个别退化样本（如 zh 白噪声 0 dB 曾出现 482 → 484 个错误，40.00% ↔ 40.17%）而小幅浮动；除这些条目外两次全量评测逐条一致，模型间相对排序稳定。
- 评测整句送入模型（`vad_filter=False`），与流水线中“VAD 切块后逐块转写”的推理配置一致；`samples/` 的 200.8 秒 `long_demo.wav` 已在 `scripts/e2e_api_test.py` 中验证 12 块取消→续传→完成的全流程。

### 多场景准确率评测（真实多类型数据 + 受控退化）

`evaluate/run_multi_type_eval.py` 在默认模型 `large-v3-turbo`（cuda/float16，beam 5）上测量了更多类型的语音。完整报告与口径见 `evaluate/results/multi_type_report.md`，逐条预测在 `evaluate/results/multi_type_predictions/`；复现：`python -m evaluate.run_multi_type_eval`（首次会自动下载 MINDS-14 / ASCEND，约 165MB）。

| 场景（数据集） | 语言模式 | 条数 | 指标 | 错误率 | 1 − 错误率 |
|---|---|---|---:|---:|---:|
| 中文标准朗读（AISHELL-1 子集，近场干净） | 固定 zh | 200 | CER | 7.81% | 92.19% |
| 英文标准朗读（LibriSpeech dummy，干净） | 固定 en | 73 | WER | 4.70% | 95.30% |
| 中文电话客服口语（MINDS-14 zh-CN，8 kHz μ-law 真实电话） | 自动（zh×118，en×2） | 120 | CER | 15.93% | 84.07% |
| 英文电话客服口语（MINDS-14 en-US，8 kHz μ-law 真实电话） | 自动（en×120） | 120 | WER | 31.75% | 68.25% |
| 粤英混合访谈口语（ASCEND test，含粤语/中英混说） | 自动（zh×120，en×28，ru×1，ja×1） | 150 | CER（按字符） | 14.61% | 85.39% |

> 读表提示：MINDS-14 的参考转写偏书面化且常只覆盖通话的主要意图句，而模型会转写整段内容，这种标注口径差异对两个语种的影响并不一样——**英文行**被插入误差明显抬高（556 个错误中插入 387 个≈70%，识别词数/参考词数≈1.21）；**中文行**插入只占 32%（463 = 插入 146 / 删除 118 / 替换 199，字数比≈1.01），15.93% 主要来自电话口语、口音与 8 kHz 窄带本身。两行都应理解为“含标注口径差异”的保守上限。ASCEND 150 条中有 2 条短句被自动语种检测误判为 ru/ja 导致整句几乎全错，且粤语口音/混说本身难度高。ASCEND 分组 CER：中文为主 13.12%、中英混杂 14.92%、英文为主 15.20%（该组按英文 WER 计 26.47%）。

受控退化（对同一批干净人声叠加可复现条件，种子 2026；中文 AISHELL-1 前 80 条 CER / 英文 LibriSpeech 73 条 WER）：

| 条件 | 中文 CER（Δ vs 干净） | 英文 WER（Δ vs 干净） |
|---|---:|---:|
| 干净原声（对照） | 5.31%（—） | 4.70%（—） |
| 白噪声 SNR 10 dB | 8.96%（+3.65 pp） | 8.09%（+3.39 pp） |
| 白噪声 SNR 0 dB | 40.00%（+34.69 pp） | 27.91%（+23.21 pp） |
| 多人背景声 babble SNR 5 dB | 17.01%（+11.70 pp） | 15.13%（+10.43 pp） |
| 房间混响 RT60=0.6 s | 6.72%（+1.41 pp） | 4.26%（−0.44 pp） |
| 电话窄带 300–3400 Hz + 8 kHz 往返 | 8.22%（+2.91 pp） | 4.61%（−0.09 pp） |
| 合成音乐背景 SNR 5 dB | 5.56%（+0.25 pp） | 4.61%（−0.09 pp） |

> 小白话总结：模型在干净朗读上最好；真实电话口语因口语化 + 参考口径差异明显变难；退化条件里**强白噪声（0 dB）和多人背景声**杀伤最大，电话窄带/混响轻度上升（英文小样本下混响/电话/合成 BGM 的 ±0.5pp 波动属抽样噪声）；**合成 BGM**（纯和弦鼓点、与人声频段重叠少）几乎不影响，但真实带人声歌曲难度远高于此（见 `nosie.m4a` 定性验证，无标准歌词不计 CER）。

## 已知限制

- 模型以 `faster-whisper` 提供，离线使用**本地下载**的模型目录，不会自动联网拉取新模型。
- 翻译质量取决于本机 Ollama 的 `qwen3:8b`；专有名词、口语化表达可能出现偏差；翻译关闭（`translate=false`）时只输出原文与英文 SRT 不生成。
- 说话人分离（diarization）、词级时间戳（卡拉 OK 样式）未实现。
- VAD 的“强制 ≤25 秒”依赖 `min_silence_duration_ms=500ms` 能切出停顿；极端连续无停顿的长语音块可能接近 30 秒窗口上限。
- **歌声 / 音乐**：Silero 只识别人声“语音”，会漏检歌声或带伴奏的歌曲，此时走能量谷底回退切分覆盖整段，但 Whisper 是语音模型：歌词识别准确率明显低于正常说话（同音错字、简繁混出、意译偏差都更常见），纯伴奏段可能产生幻觉文本（已过滤常见字幕水印模板，但不能保证全部）；刀口若切在歌词中间也会影响前后句流畅度。可尝试开启「人声分离」改善，但 CPU 处理较慢（77 秒歌曲约 96 秒），无法保证歌词完全准确。
- **术语提示**：专有名词过长/过多或在噪声、静音段可能诱导幻觉，建议只填少量关键词（30 字以内更稳妥）；不保证一定改善，可对比开关前后结果。
- **中英混说（同一任务只有一个语种）**：一个任务的全部分块共用同一个解码语种——`auto` 时以第一块检测到的语言为准并锁定后续所有块，手动指定 `zh`/`en` 则全程固定。因此“前半中文、后半英文”这类混说音频：`auto`/`zh` 下前面中文正常，后面大段英文会被强制按中文解码而变成乱码/意译（实测 15.6s 中文 + 10.5s 英文的音频，首块后的英文块被转成不通顺的中文）；指定 `en` 则中文段同样受损。混说音频建议拆分为单语种文件分别处理，或按主导语种选择后人工校对少语种片段。ASCEND 评测中“中文为主”条目的 CER 也受此影响。
- **降噪**：谱门限降噪对稳态背景噪声更有效，对多人背景声（babble）效果有限，且强度过大可能使人声发闷；默认关闭，建议按音频实际情况开启并对比效果。
- **人声分离**：依赖 Demucs + PyTorch CPU 版（不占显存），首次使用需联网下载约 80MB 权重到 `models/torch/`；后续离线可用。GPU 版本未安装（当前 PyPI 轮子为 CPU 版）。
- GPU 显存需求随模型变化（见评测表峰值显存）；显存不足时设置 `VOICE_DEVICE=cpu VOICE_COMPUTE_TYPE=int8` 并选用 `faster-whisper-small`。
- **翻译耗时与显存**：本地 Ollama `qwen3:8b` 翻译是双语字幕任务的耗时大头（实测 40 条字幕总耗时约 115 秒，其中转写仅 16.8 秒；34 条约 159 秒，其中转写 14.6 秒），长字幕请预留等待时间；翻译与 Whisper 同时占显存，8GB 显卡上 `large-v3-turbo + 翻译` 实测峰值约 7755 / 8188 MB，`large-v3 + 翻译` 约 7924 / 8188 MB（约 96.8%，余量很小），8GB 卡建议保持默认 `large-v3-turbo`，关闭翻译或避免同时运行其他占用显存的程序。
- 评测集指纹：`data/eval_sets/` 不入库，由 `evaluate/datasets.py` / `evaluate/datasets_extra.py` 按固定种子（seed=42）重建。

## 后续可扩展方向

- 词级时间戳 + 卡拉 OK 字幕；说话人分离（pyannote / Sortformer）；翻译引擎可插拔（替换 `app/translate.py` 的 provider）；Web UI 增加批量拖拽上传与按状态筛选；中文输出统一简体（OpenCC `t2s`）。任务删除已支持（界面「🗑 删除任务」按钮 / CLI `delete` / API `DELETE /api/jobs/{id}`）；术语提示与可选降噪/人声分离已支持（WebUI / API / CLI）。

## License

本项目采用 [MIT License](LICENSE)。