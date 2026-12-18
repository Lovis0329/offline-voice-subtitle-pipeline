@echo off
chcp 65001 >nul
setlocal
title 离线语音转写工作台
cd /d "%~dp0"

rem ---------- 1) 检查虚拟环境 ----------
if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 .venv\Scripts\python.exe
    echo        请先在项目目录执行：
    echo            python -m venv .venv
    echo            .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo            .venv\Scripts\python.exe scripts\download_models.py
    pause
    exit /b 1
)

rem ---------- 2) 检查 ffmpeg（PATH 中没有时尝试常见目录） ----------
where ffmpeg >nul 2>nul
if errorlevel 1 (
    if exist "%USERPROFILE%\ffmpeg-bin\ffmpeg.exe" (
        set "PATH=%USERPROFILE%\ffmpeg-bin;%PATH%"
        echo [start] 已将用户目录的 ffmpeg-bin 加入 PATH
    ) else (
        echo [警告] 未在 PATH 中找到 ffmpeg，转写时音频解码会失败。
        echo        请安装 ffmpeg 并加入 PATH 后重试。
        pause
    )
)

rem ---------- 3) 启动后端 + 前端（就绪后自动打开浏览器，Ctrl+C 退出） ----------
echo [start] 正在启动后端与前端，稍等几秒会自动打开浏览器...
".venv\Scripts\python.exe" run_app.py
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo [错误] 启动失败（退出码 %RC%），请查看上方日志。常见原因：8000 / 8501 端口被占用。
    pause
)
exit /b %RC%