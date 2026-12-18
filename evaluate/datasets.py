"""评测数据集准备（下载 → 解包 → 落成本地 wav + manifest.json）。

两个数据集：
1. AISHELL-1 测试集子集（中文 CER）：
   来源 hf-mirror 上的 AudioLLMs/aishell_1_zh_test（完整 AISHELL-1 test split 的 parquet 镜像）。
   只下载第 1 个 parquet（约 347MB），用固定随机种子抽取 n 条（默认 200 条）落盘。
2. LibriSpeech test-clean dummy（英文 WER）：
   来源 hf-internal-testing/librispeech_asr_dummy（73 条真实英文朗读，单 parquet 仅 9MB）。

所有下载都走 hf-mirror.com，文件按 Range 分块并发 + 重试 + sha256 校验，可断点复用。
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "data" / "eval_sets"
DOWNLOAD_DIR = EVAL_DIR / "_downloads"
MIRROR = "https://hf-mirror.com"
CURL = shutil.which("curl") or shutil.which("curl.exe") or "curl"

CHUNK = 8 * 1024 * 1024
WORKERS = 3

# ---------------------------------------------------------------- 数据集信息
AISHELL_REPO = "AudioLLMs/aishell_1_zh_test"
AISHELL_PARQUET = "data/test-00000-of-00003.parquet"
AISHELL_PARQUET_SHA256 = "2466b1e851147943d4a2c46e1dddc8a70a45b733065c7f6a86e44bd88d5579c6"

LIBRI_REPO = "hf-internal-testing/librispeech_asr_dummy"
LIBRI_PARQUET = "clean/validation-00000-of-00001.parquet"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk_size), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 并发分块下载
def _curl_chunk(url: str, start: int, end: int, out: Path) -> bool:
    """下载 [start, end] 字节区间到 out。--speed-limit/--speed-time：20 秒内低于 15KB/s 视为被限速/卡死，
    主动断开，避免连接假活；每块最多试 3 次，仍失败则交给外层“轮次重试”。"""
    want = end - start + 1
    for attempt in range(3):
        r = subprocess.run(
            [CURL, "-L", "-s", "-S", "--fail", "--connect-timeout", "15", "--max-time", "300",
             "--speed-limit", "15000", "--speed-time", "20",
             "-r", f"{start}-{end}", "-o", str(out), url],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if r.returncode == 0 and out.exists() and out.stat().st_size == want:
            return True
        time.sleep(2 * (attempt + 1))
    # 失败时删除半截文件，保证下次看到的就是“未完成块”
    out.unlink(missing_ok=True)
    return False


def _requests_whole(url: str, dst: Path) -> bool:
    """curl 不可用时的兜底：requests 流式下载。"""
    try:
        with requests.get(url, stream=True, timeout=(20, 300)) as r:
            r.raise_for_status()
            with open(dst, "wb") as f:
                for block in r.iter_content(1024 * 1024):
                    f.write(block)
        return True
    except Exception:  # noqa: BLE001
        return False


def download_file(url: str, dst: Path, expected_sha256: str | None = None,
                  workers: int = WORKERS, max_rounds: int = 10) -> Path:
    """下载 url 到 dst；已存在且哈希正确则跳过。

    大文件（>8MB）走“Range 分块并发 + 每块独立落盘”：分块保存在 dst 同目录的 `.parts_<name>/` 下，
    成功一块保留一块；镜像临时限速时只重试失败块，多轮退避（15s→30s→60s…），
    因此进程中断后重新运行也能从已完成的分块继续（可断点续传）。最后合并、校验 sha256、原子改名为 dst。
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if expected_sha256 is None or sha256_file(dst) == expected_sha256:
            _log(f"已存在且校验通过，跳过下载: {dst.name}")
            return dst
        dst.unlink()

    head = requests.head(url, allow_redirects=True, timeout=30)
    content_length = {k.lower(): v for k, v in head.headers.items()}.get("content-length")
    size = int(content_length) if head.status_code < 400 and content_length else None

    tmp = dst.with_suffix(dst.suffix + ".part")
    if size and size > 8 * 1024 * 1024 and CURL:
        parts_dir = DOWNLOAD_DIR / f".parts_{dst.stem}"
        parts_dir.mkdir(parents=True, exist_ok=True)
        total_chunks = (size + CHUNK - 1) // CHUNK

        def chunk_span(i: int) -> tuple[int, int]:
            s = i * CHUNK
            return s, min(size - 1, s + CHUNK - 1)

        def part_ok(i: int) -> bool:
            p = parts_dir / f"part_{i:05d}"
            s, e = chunk_span(i)
            return p.exists() and p.stat().st_size == e - s + 1

        pending = [i for i in range(total_chunks) if not part_ok(i)]
        _log(f"分块下载 {dst.name}（{size / 1024 / 1024:.1f} MB，共 {total_chunks} 块，"
             f"待下载 {len(pending)} 块 × {workers} 并发）")
        t0 = time.time()

        for rnd in range(1, max_rounds + 1):
            if not pending:
                break
            failed: list[int] = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {}
                for i in pending:
                    s, e = chunk_span(i)
                    futs[ex.submit(_curl_chunk, url, s, e, parts_dir / f"part_{i:05d}")] = i
                for fut in as_completed(futs):
                    if not fut.result():
                        failed.append(futs[fut])
            done = total_chunks - len(failed)
            el = time.time() - t0
            _log(f"  第 {rnd} 轮结束：已完成 {done}/{total_chunks} 块（本轮失败 {len(failed)} 块，累计 {el:.0f}s）")
            pending = sorted(failed)
            if pending:
                wait = min(15 * (2 ** (rnd - 1)), 180)  # 镜像限速退避：15s、30s、60s、120s、180s…
                _log(f"  {len(pending)} 块未完成（镜像可能临时限速），{wait}s 后重试本轮失败块…")
                time.sleep(wait)
        if pending:
            raise RuntimeError(
                f"分块下载未完成：仍有 {len(pending)}/{total_chunks} 块失败（已完成分块已保留在 {parts_dir}，重新运行本脚本可续传）")

        _log(f"全部 {total_chunks} 块下载完成，合并并校验 sha256 …")
        with open(tmp, "wb") as out:
            for i in range(total_chunks):
                with open(parts_dir / f"part_{i:05d}", "rb") as f:
                    shutil.copyfileobj(f, out)
        if expected_sha256 and sha256_file(tmp) != expected_sha256:
            tmp.unlink(missing_ok=True)
            shutil.rmtree(parts_dir, ignore_errors=True)
            raise RuntimeError(f"sha256 校验失败: {dst.name}")
        tmp.replace(dst)
        shutil.rmtree(parts_dir, ignore_errors=True)
        _log(f"下载完成: {dst.name} ({dst.stat().st_size / 1024 / 1024:.1f} MB)")
        return dst

    # 小文件或没有 curl：整体流式下载（requests 在 Python 侧）
    _log(f"整体下载 {dst.name} …")
    if not _requests_whole(url, tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"下载失败: {url}")
    if expected_sha256 and sha256_file(tmp) != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"sha256 校验失败: {dst.name}")
    tmp.replace(dst)
    _log(f"下载完成: {dst.name} ({dst.stat().st_size / 1024 / 1024:.1f} MB)")
    return dst


def _resolve(repo: str, path: str) -> str:
    return f"{MIRROR}/datasets/{repo}/resolve/main/{path}"


# ---------------------------------------------------------------- AISHELL-1 子集
def _extract_audio_bytes(cell) -> bytes | None:
    """从 parquet 单元格里取音频字节（不同数据集 schema 略有差异，做兼容处理）。"""
    if cell is None:
        return None
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    if isinstance(cell, dict):
        for key in ("bytes", "array"):
            v = cell.get(key)
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    return None


def _extract_text(row: dict) -> str:
    for key in ("answer", "text", "transcription", "sentence", "label"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def ensure_aishell_subset(n: int = 200, seed: int = 42) -> list[dict]:
    """下载并抽取 AISHELL-1 测试集子集，返回 manifest 列表 [{id, audio, text}]。"""
    ds_dir = EVAL_DIR / "aishell1_subset"
    manifest_path = ds_dir / "manifest.json"
    if manifest_path.exists():
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(items) >= n:
            _log(f"AISHELL-1 子集已存在（{len(items)} 条），直接复用")
            return items[:n]

    if (ds_dir / "utts").exists():
        shutil.rmtree(ds_dir / "utts")  # 清理上次不完整的抽取结果
    ds_dir.mkdir(parents=True, exist_ok=True)

    parquet = download_file(_resolve(AISHELL_REPO, AISHELL_PARQUET),
                            DOWNLOAD_DIR / "aishell_test_00000.parquet", AISHELL_PARQUET_SHA256)

    import pyarrow.parquet as pq  # 延迟导入，避免没装 pyarrow 时影响其他模块

    table = pq.read_table(parquet)
    rows = table.to_pylist()
    total = len(rows)
    _log(f"AISHELL parquet 共 {total} 行，按 seed={seed} 抽取 {n} 条")
    idxs = sorted(random.Random(seed).sample(range(total), min(n, total)))

    utts_dir = ds_dir / "utts"
    utts_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    skipped = 0
    for k, idx in enumerate(idxs):
        row = rows[idx]
        audio_cell = row.get("context", row.get("audio", row.get("audio_filepath")))
        if isinstance(audio_cell, list) and audio_cell:
            audio_cell = audio_cell[0]
        data = _extract_audio_bytes(audio_cell)
        text = _extract_text(row)
        if not data or not text:
            skipped += 1
            continue
        ext = ".wav" if data[:4] == b"RIFF" else ".flac" if data[:4] == b"fLaC" else ".bin"
        utt_id = f"aishell_{k:04d}"
        audio_path = utts_dir / f"{utt_id}{ext}"
        audio_path.write_bytes(data)
        items.append({"id": utt_id, "audio": f"utts/{utt_id}{ext}", "text": text, "source_row": idx})

    if skipped:
        _log(f"警告：{skipped} 条缺少音频或文本，已跳过")
    manifest_path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"AISHELL-1 子集已落盘：{len(items)} 条 -> {ds_dir}")
    return items


# ---------------------------------------------------------------- LibriSpeech dummy（英文 WER）
def ensure_librispeech_dummy() -> list[dict]:
    """下载 LibriSpeech test-clean dummy（73 条英文），返回 manifest 列表。"""
    ds_dir = EVAL_DIR / "librispeech_dummy"
    manifest_path = ds_dir / "manifest.json"
    if manifest_path.exists():
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        if items:
            _log(f"LibriSpeech dummy 已存在（{len(items)} 条），直接复用")
            return items

    if (ds_dir / "utts").exists():
        shutil.rmtree(ds_dir / "utts")
    ds_dir.mkdir(parents=True, exist_ok=True)

    parquet = download_file(_resolve(LIBRI_REPO, LIBRI_PARQUET),
                            DOWNLOAD_DIR / "librispeech_dummy_validation.parquet")

    import pyarrow.parquet as pq

    rows = pq.read_table(parquet).to_pylist()
    utts_dir = ds_dir / "utts"
    utts_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for k, row in enumerate(rows):
        data = _extract_audio_bytes(row.get("audio"))
        text = _extract_text(row)
        if not data or not text:
            continue
        ext = ".flac" if data[:4] == b"fLaC" else ".wav" if data[:4] == b"RIFF" else ".bin"
        utt_id = f"libri_{k:04d}"
        (utts_dir / f"{utt_id}{ext}").write_bytes(data)
        items.append({"id": utt_id, "audio": f"utts/{utt_id}{ext}", "text": text})
    manifest_path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"LibriSpeech dummy 已落盘：{len(items)} 条 -> {ds_dir}")
    return items