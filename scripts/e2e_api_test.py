# -*- coding: utf-8 -*-
"""FastAPI 端到端冒烟测试（需要先启动后端：python -m uvicorn app.api:app）。

覆盖场景：
1. 健康检查 / 模型列表；
2. 上传短音频（命中已有完成任务，created=False）；
3. 上传长音频（large-v3）→ 转写中途取消 → 验证 checkpoint 已落盘 → 恢复续传 → 完成 → 下载校验；
4. 同一文件重复上传 → 复用同一任务（created=False），不重复计算；
5. 非法模型参数 → 400。

用法：.venv\\Scripts\\python.exe scripts\\e2e_api_test.py
"""
from __future__ import annotations

import io
import sys
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8000"
SAMPLE_ZH = ROOT / "samples" / "sample_zh.wav"
LONG_AUDIO = ROOT / "data" / "test_assets" / "long_demo.wav"


def get(path: str, **kw):
    r = requests.get(API + path, timeout=kw.pop("timeout", 30), **kw)
    r.raise_for_status()
    return r


def post(path: str, **kw):
    r = requests.post(API + path, timeout=kw.pop("timeout", 60), **kw)
    return r


def upload(path: Path, **data):
    with open(path, "rb") as f:
        r = post("/api/jobs", files={"file": (path.name, f)}, data=data)
    return r


def wait_status(job_id: str, predicate, timeout: float = 600, interval: float = 0.3) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = get(f"/api/jobs/{job_id}").json()
        if predicate(j):
            return j
        time.sleep(interval)
    raise TimeoutError(f"job {job_id} 等待超时，最后状态: {j.get('status')}/{j.get('stage')}")


def main() -> int:
    # 1. 健康检查
    h = get("/api/health").json()
    assert h["status"] == "ok" and h["device"] in ("cuda", "cpu"), h
    print(f"[1] health ok  device={h['device']}  compute_type={h['compute_type']}  models={h['models']}")

    # 5(先测). 非法模型 → 400
    r = upload(SAMPLE_ZH, model="not-a-model")
    assert r.status_code == 400, r.status_code
    print("[5] 非法模型参数 → 400 正常")

    # 2. 上传短音频：与 CLI 跑过的任务参数一致时直接复用已完成任务
    r = upload(SAMPLE_ZH, model="faster-whisper-large-v3-turbo", language="auto", translate="true")
    assert r.status_code == 200, r.text
    body = r.json()
    job = body["job"]
    print(f"[2] sample_zh 上传: created={body['created']} resumed={body['resumed']} status={job['status']} id={job['id']}")
    if job["status"] != "completed":
        job = wait_status(job["id"], lambda j: j["status"] in ("completed", "failed"))
    assert job["status"] == "completed", job.get("error")
    srt = get(f"/api/jobs/{job['id']}/download/bilingual_srt").text
    assert "-->" in srt and "Hello" in srt
    print(f"    双语 SRT 下载 ok，{len(srt)} 字符")

    # 3. 长音频：中途取消 + 断点续传
    if not LONG_AUDIO.exists():
        print(f"缺少长音频测试素材 {LONG_AUDIO}，跳过取消/续传测试")
        return 0
    r = upload(LONG_AUDIO, model="faster-whisper-large-v3", language="auto", translate="true")
    assert r.status_code == 200, r.text
    body = r.json()
    job_id = body["job"]["id"]
    print(f"[3] long_demo 上传: created={body['created']} status={body['job']['status']} id={job_id}")

    if body["job"]["status"] in ("completed",):
        print("    该长音频任务此前已完成（命中缓存），跳过取消测试；改用不同参数重新创建")
        r = upload(LONG_AUDIO, model="faster-whisper-large-v3-turbo", language="zh", translate="true")
        body = r.json()
        job_id = body["job"]["id"]
        print(f"    新任务 id={job_id} created={body['created']}")

    # 等它转写到至少 2 个块，然后取消
    j = wait_status(job_id, lambda j: j["status"] in ("failed",) or (j["status"] == "running" and j["progress"]["chunks_done"] >= 2)
                    or j["status"] == "completed", timeout=300, interval=0.15)
    if j["status"] == "running":
        assert j["progress"]["chunks_done"] >= 2
        r = post(f"/api/jobs/{job_id}/cancel")
        assert r.status_code == 200, r.text
        j = wait_status(job_id, lambda x: x["status"] in ("cancelled", "failed"), timeout=120, interval=0.2)
        assert j["status"] == "cancelled", j
        ck = j["progress"]["chunks_done"]
        assert ck >= 2, j["progress"]
        print(f"    已取消：status=cancelled，checkpoint 保留 chunks_done={ck}/{j['progress']['chunks_total']} percent={j['progress']['percent']}%")
        # checkpoint.json 里必有已完成块
        ck_file = ROOT / "data" / "jobs" / job_id / "checkpoint.json"
        assert ck_file.exists() and '"done"' in ck_file.read_text(encoding="utf-8")
        # 未完成时下载应 404
        assert requests.get(API + f"/api/jobs/{job_id}/download/bilingual_srt", timeout=30).status_code == 404

        # 恢复续传
        r = post(f"/api/jobs/{job_id}/resume")
        assert r.status_code == 200
        print("    已调用 /resume，等待续传完成…")
    else:
        print(f"    任务在取消前已完成/失败：{j['status']}")

    j = wait_status(job_id, lambda x: x["status"] in ("completed", "failed"), timeout=900, interval=0.5)
    assert j["status"] == "completed", f"{j.get('error')}"
    res = get(f"/api/jobs/{job_id}/result").json()
    assert res["translated"] is True and res["segment_count"] > 0
    print(f"    续传完成：segments={res['segment_count']} translated={res['translated']} "
          f"rtf={res['stats']['rtf']} transcribe={res['stats']['transcribe_seconds']}s chunks={res['stats']['chunks']}")

    # 下载各格式 + zip
    for kind in ("source_srt", "bilingual_srt", "bilingual_vtt", "en_srt", "txt", "zip"):
        r = get(f"/api/jobs/{job_id}/download/{kind}")
        assert r.status_code == 200 and len(r.content) > 0, kind
    z = get(f"/api/jobs/{job_id}/download/zip")
    zf = zipfile.ZipFile(io.BytesIO(z.content))
    names = zf.namelist()
    assert len(names) >= 5, names
    print(f"    下载检查 ok：zip 内含 {len(names)} 个文件 -> {names[:3]}…")

    # 4. 同文件同参数重复上传 → 复用同一任务
    r = upload(LONG_AUDIO, model="faster-whisper-large-v3", language="auto", translate="true")
    b2 = r.json()
    assert b2["created"] is False and b2["job"]["status"] == "completed"
    print(f"[4] 重复上传复用已完成任务 ok：created={b2['created']} status={b2['job']['status']}")

    # 批量打包 zip
    z = get("/api/download_zip")
    assert z.status_code == 200 and len(z.content) > 0
    print(f"[6] 批量打包下载 ok：{len(z.content)} bytes")

    print("ALL API E2E CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())