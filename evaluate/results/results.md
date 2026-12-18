# 语音转写流水线评测报告

- 生成时间：2026-12-17 17:57:56
- 硬件：GPU `NVIDIA GeForce RTX 4060 Laptop GPU`（8188 MB 显存）；CPU Intel64 Family 6 Model 170 Stepping 4, GenuineIntel（18 线程）；15.6 GB 内存
- 软件：Python 3.12.9，faster-whisper 1.2.1，CTranslate2 4.9.3
- 解码参数：beam_size=5，condition_on_previous_text=False，整句送入（单句 ≤30s，无需 VAD 切块）
- 指标口径：
  - **CER**（中文）：按“字”计算编辑距离，总错误数 ÷ 参考总字数。参考与识别文本均做归一化：NFKC、小写、繁→简（OpenCC `t2s`）、中文数字/阿拉伯数字统一折算（如 五千→5000、3.5亿→350000000、十九点六→19.6）、“百分之”→`%`，仅保留汉字/字母/数字；
  - **WER**（英文）：按“词”计算编辑距离，小写、去标点与撇号、按空白切词，总错误数 ÷ 参考总词数；
  - **RTF** = 转写总耗时 ÷ 音频总时长（不含模型加载与音频解码，越小越快）；
  - **峰值显存** = 评测期间 pynvml 每 50ms 采样一次 `nvmlDeviceGetMemoryInfo().used` 的最大值（含模型权重 + CUDA 上下文 + 推理临时显存）；CPU int8 基线不占用 GPU，显存列记为 “—”。

## 中文 CER — AISHELL-1 测试集子集

样本数 200 条，音频总时长 1038.9 秒。

| 模型 | 设备 / 精度 | CER | 错误数 / 参考字数 | RTF | 峰值显存 (MB) | 显存增量 (MB) | 转写耗时 (s) | 加载耗时 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| large-v3 | cuda / float16 | 6.63% | 202 / 3049 | 0.165 | 4635 | 1184 | 172 | 8.0 |
| large-v3-turbo | cuda / float16 | 7.81% | 238 / 3049 | 0.085 | 2243 | 192 | 88 | 4.2 |
| small | cuda / float16 | 11.09% | 338 / 3049 | 0.060 | 1003 | 64 | 62 | 1.3 |
| small | cpu / int8 | 11.32% | 345 / 3049 | 0.582 | — | — | 604 | 1.6 |

## 英文 WER — LibriSpeech test-clean dummy

样本数 73 条，音频总时长 481.0 秒。

| 模型 | 设备 / 精度 | WER | 错误数 / 参考词数 | RTF | 峰值显存 (MB) | 显存增量 (MB) | 转写耗时 (s) | 加载耗时 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| large-v3 | cuda / float16 | 4.26% | 49 / 1150 | 0.139 | 3835 | 384 | 67 | 8.0 |
| large-v3-turbo | cuda / float16 | 4.70% | 54 / 1150 | 0.064 | 2179 | 128 | 31 | 4.2 |
| small | cpu / int8 | 7.22% | 83 / 1150 | 0.402 | — | — | 193 | 1.6 |
| small | cuda / float16 | 7.39% | 85 / 1150 | 0.053 | 1003 | 64 | 25 | 1.3 |

## 说明与局限

- 评测音频均为单句短音频，`vad_filter=False`、整句送入，与流水线中“VAD 切块后逐块转写”的推理路径一致；长音频场景的额外收益（抗静音幻觉、断点续传）不在本表指标内。
- AISHELL-1 子集从 hf-mirror 镜像的 `AudioLLMs/aishell_1_zh_test` 测试集 parquet 中按固定随机种子抽取，抽样清单与参考文本见 `data/eval_sets/aishell1_subset/manifest.json`。
- 逐条识别结果与耗时保存在 `evaluate/results/predictions/`，可复核错误样本。
