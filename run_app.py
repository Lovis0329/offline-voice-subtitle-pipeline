"""一键启动：同时拉起 FastAPI 后端（:8000）与 Streamlit 前端（:8501）。

用法（项目根目录）：
    .venv\\Scripts\\python.exe run_app.py
    （或直接双击 start.bat，脚本会做环境检查并自动打开浏览器）
Ctrl+C 同时结束两个进程；就绪后自动打开浏览器（设置环境变量 VOICE_NO_BROWSER=1 可关闭）。
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _http_ok(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 400
    except Exception:  # noqa: BLE001
        return False


def _open_browser_when_ready(api_url: str, ui_url: str, timeout: float = 90.0) -> None:
    """后台等待后端 + 前端都就绪后打开浏览器（失败不影响服务运行）。"""
    try:
        t0 = time.time()
        api_ready = False
        while time.time() - t0 < timeout:
            if not api_ready and _http_ok(api_url + "/api/health"):
                api_ready = True
            if api_ready and _http_ok(ui_url):
                webbrowser.open(ui_url)
                return
            time.sleep(0.5)
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    api_host = os.environ.get("VOICE_API_HOST", "127.0.0.1")
    api_port = os.environ.get("VOICE_API_PORT", "8000")
    ui_port = os.environ.get("VOICE_UI_PORT", "8501")

    env = os.environ.copy()
    env.setdefault("VOICE_API_URL", f"http://{api_host}:{api_port}")

    api_url = f"http://{api_host}:{api_port}"
    ui_url = f"http://localhost:{ui_port}"

    api_cmd = [sys.executable, "-m", "uvicorn", "app.api:app", "--host", api_host, "--port", api_port]
    ui_cmd = [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "webui.py"),
        "--server.port", ui_port,
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]

    print(f"[run_app] 启动后端: {' '.join(api_cmd)}")
    api = subprocess.Popen(api_cmd, cwd=str(ROOT), env=env)
    time.sleep(2)
    print(f"[run_app] 启动前端: {' '.join(ui_cmd)}")
    ui = subprocess.Popen(ui_cmd, cwd=str(ROOT), env=env)

    print(f"[run_app] 后端 API 文档: {api_url}/docs")
    print(f"[run_app] 前端页面:      {ui_url}")
    print("[run_app] 准备完成后会自动打开浏览器；按 Ctrl+C 退出")

    if os.environ.get("VOICE_NO_BROWSER", "").strip().lower() not in ("1", "true", "yes"):
        threading.Thread(target=_open_browser_when_ready, args=(api_url, ui_url), daemon=True).start()

    try:
        while api.poll() is None and ui.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in (ui, api):
            if p.poll() is None:
                p.terminate()
        for p in (ui, api):
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    if api.returncode not in (0, None) or ui.returncode not in (0, None):
        print(f"[run_app] 进程异常退出: api={api.returncode} ui={ui.returncode}（常见原因：端口被占用）")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())