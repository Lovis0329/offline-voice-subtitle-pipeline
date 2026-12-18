"""后台任务队列：线程池消费任务队列，支持取消。

GPU 显存有限（8GB），默认 max_workers=1 串行执行，避免多个任务同时加载模型争抢显存。
"""
from __future__ import annotations

import logging
import queue
import threading

from .jobs import JobStore
from .pipeline import run_job
from .transcriber import ModelManager

logger = logging.getLogger("voice.worker")


class JobQueue:
    def __init__(self, store: JobStore, manager: ModelManager, max_workers: int = 1):
        self.store = store
        self.manager = manager
        self.max_workers = max(1, int(max_workers))
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._started = False

    # ---------- 生命周期 ----------
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for i in range(self.max_workers):
            t = threading.Thread(target=self._loop, name=f"voice-worker-{i}", daemon=True)
            t.start()

    # ---------- 提交 / 取消 ----------
    def submit(self, job_id: str) -> None:
        """新提交或恢复一个任务（每次提交都会分配新的取消信号）。"""
        with self._lock:
            self._cancel_events[job_id] = threading.Event()
        self._queue.put(job_id)

    def cancel(self, job_id: str) -> bool:
        """请求取消任务；若任务正在运行，worker 会在当前块结束后停下并标记 cancelled。"""
        with self._lock:
            ev = self._cancel_events.get(job_id)
        if ev is not None:
            ev.set()
            return True
        return False

    # ---------- 消费循环 ----------
    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                with self._lock:
                    ev = self._cancel_events.get(job_id) or threading.Event()
                try:
                    job = self.store.load(job_id)
                except FileNotFoundError:
                    continue  # 任务在排队期间被删除
                if job.get("status") == "cancelled" and ev.is_set():
                    continue  # 排队期间已被取消
                run_job(self.store, self.manager, job_id, cancel_event=ev)
            except Exception:  # noqa: BLE001
                logger.exception("worker 处理任务 %s 时出现未捕获异常", job_id)
            finally:
                self._queue.task_done()