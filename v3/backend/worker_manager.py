"""Manages subprocess worker lifecycle. Reads JSON-line progress from stdout.

Solution A: Uses asyncio.run_coroutine_threadsafe to safely forward messages
from reader thread to the main event loop where WebSocket connections live.
"""
import subprocess, sys, json, threading, asyncio, logging, os, signal, uuid
import re
from pathlib import Path

from .core.safe_archive import write_json_archive
from .core.stage_timing import measure
from .env_check import check_ffmpeg
from .runtime_paths import bundle_root, is_frozen, prepend_bundled_bin_to_path, subprocess_no_window_kwargs

_log = logging.getLogger(__name__)
_POPEN_TYPE = subprocess.Popen
_EARLY_TIMING = re.compile(
    r"tm_perf (?:startup\.(?:extension|probe|torch|cuda_check|worker_imports)|qwen\.import|"
    r"worker\.(?:read_config|acquire_lock|setup_log)) "
    r"start_ms=[0-9]+ duration_us=[0-9]+ device=0 call=0 ok=[01]"
)


def _kill_worker(proc, *, stop_download_children=False):
    if (
        stop_download_children
        and sys.platform == "win32"
        and getattr(proc, "pid", None) is not None
        and getattr(proc, "poll", None) is not None
        and proc.poll() is None
    ):
        # 下载或合成的子进程也可能打开了任务文件。先结束整棵进程树再清理。
        try:
            result = subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=5, **subprocess_no_window_kwargs(),
            )
            if result.returncode == 0 or proc.poll() is not None:
                return
        except (OSError, subprocess.TimeoutExpired) as exc:
            _log.warning("停止任务的子进程失败: %s", exc)
    if getattr(proc, "_video_subber_owns_process_group", False) is True and proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            pass
    proc.kill()


def _worker_env(run_id: str | None = None, run_kind: str = "normal") -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    # P388: 运行身份走环境，不进 config —— 否则会改变配置哈希，
    # 破坏 checkpoint 匹配和任务去重。
    if run_id:
        env["VIDEO_SUBBER_RUN_ID"] = run_id
        env["VIDEO_SUBBER_RUN_KIND"] = run_kind or "normal"
    ffmpeg = check_ffmpeg()
    ffmpeg_path = ffmpeg.get("path")
    if ffmpeg_path and os.path.isabs(ffmpeg_path):
        ffmpeg_dir = str(Path(ffmpeg_path).parent)
        current_path = env.get("PATH", "")
        parts = [p for p in current_path.split(os.pathsep) if p]
        if ffmpeg_dir not in parts:
            env["PATH"] = os.pathsep.join([ffmpeg_dir, *parts])
    return prepend_bundled_bin_to_path(env)


class WorkerManager:
    def __init__(self):
        self._processes: dict[str, subprocess.Popen] = {}
        self._job_dirs: dict[str, Path] = {}
        self._current_runs: dict[str, dict] = {}
        self._main_loop = None
        self._progress_callback = None
        self._exit_callback = None
        self._terminal_callback = None

    def set_main_loop(self, loop):
        """Store the main event loop so reader threads can schedule coroutines on it."""
        self._main_loop = loop

    def set_progress_callback(self, callback):
        """Register the main-service hook that syncs worker messages to job state."""
        self._progress_callback = callback

    def set_exit_callback(self, callback):
        """Register the main-service hook that converges state after process exit."""
        self._exit_callback = callback

    def set_terminal_callback(self, callback):
        """Register the parent hook that owns done/partial/error.

        It runs the delivery transaction, so it must stay off the event loop:
        copying a 1GB file there would freeze the whole server."""
        self._terminal_callback = callback

    def _send(self, job_id: str, message: dict, loop):
        """把一条已经可信的快照发给 WebSocket 客户端。"""
        from .ws_manager import ws_manager
        if not (loop and loop.is_running()):
            return
        future = asyncio.run_coroutine_threadsafe(
            ws_manager.send(job_id, message), loop
        )
        try:
            future.result(timeout=10)
        except Exception as exc:
            _log.warning("[worker:%s] 广播失败: %s", job_id, exc)

    def _handle_terminal(self, job_id: str, msg: dict, loop):
        """终态交给父进程处理，父进程说什么就广播什么。

        事件类型由父进程的 status 决定——父进程在搬运期间生成的
        delivering 快照是 progress，不得被重新标成 done / partial。"""
        if not self._terminal_callback:
            return
        trusted = self._terminal_callback(
            job_id, msg, lambda _snapshot: None
        )
        if not isinstance(trusted, dict) or not trusted.get("status"):
            return
        self._send(job_id, {"type": "state", "state": trusted}, loop)

    def _kill_if_alive(self, job_id: str, timeout: float = 5, *, stop_children=False):
        """Stop a worker and keep it visible until it has actually stopped.
        Shared by cancel() and shutdown_all().
        Waiting is critical: without it, a subsequent start() can race the dying process.
        """
        proc = self._processes.get(job_id)
        self._job_dirs.pop(job_id, None)
        current = self._current_runs.pop(job_id, None) or {}
        if proc:
            try:
                _kill_worker(proc, stop_download_children=stop_children or current.get("run_kind") == "download_retry")
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _log.warning("[worker:%s] kill timeout after %ss", job_id, timeout)
            else:
                if self._processes.get(job_id) is proc:
                    self._processes.pop(job_id, None)

    def start(
        self,
        job_id: str,
        job_dir: Path,
        video_path: str,
        config: dict,
        *,
        run_id: str | None = None,
        run_kind: str = "normal",
    ) -> str:
        if self.is_alive(job_id):
            raise RuntimeError(f"任务 {job_id} 正在运行，不能重复启动")
        self._processes.pop(job_id, None)
        self._job_dirs.pop(job_id, None)
        self._current_runs.pop(job_id, None)

        config["video_path"] = video_path
        config_path = job_dir / "config.json"
        disk_config = {key: value for key, value in config.items() if key != "apiKeys"}
        with measure("parent.write_config"):
            if not write_json_archive(config_path, disk_config):
                raise OSError("无法写入任务设置，请检查磁盘空间和文件权限。")

        # 先定下本轮身份，再启动进程，让 Worker 从环境里拿到同一个编号。
        actual_run_id = run_id or uuid.uuid4().hex
        worker_module = "backend.worker"
        if is_frozen():
            command = [sys.executable, "--worker", str(config_path)]
        else:
            command = [sys.executable, "-m", worker_module, str(config_path)]
        new_session = os.name != "nt"
        with measure("parent.environment"):
            cwd = str(bundle_root())
            env = _worker_env(actual_run_id, run_kind)
        with measure("parent.spawn"):
            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                start_new_session=new_session,
                **subprocess_no_window_kwargs(),
            )
        if new_session and issubclass(type(proc), _POPEN_TYPE):
            proc._video_subber_owns_process_group = True
        # A7: Popen 之后的每一步都必须全有或全无。半途失败若把进程留着，
        # 下一次 start() 会和这个没人读、没人杀的孤儿进程抢同一个任务目录。
        try:
            self._processes[job_id] = proc
            self._job_dirs[job_id] = job_dir
            self._current_runs[job_id] = {
                "run_id": actual_run_id,
                "run_kind": run_kind,
                "process": proc,
            }
            threading.Thread(
                target=self._read_stdout,
                args=(job_id, proc, actual_run_id),
                daemon=True,
            ).start()
            threading.Thread(
                target=self._read_stderr, args=(job_id, proc), daemon=True
            ).start()
        except BaseException:
            # 直接对着本地 proc 收尸：异常可能发生在写映射之前，
            # 那时 _kill_if_alive 在字典里找不到它。
            self._processes.pop(job_id, None)
            self._job_dirs.pop(job_id, None)
            self._current_runs.pop(job_id, None)
            try:
                _kill_worker(proc)
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _log.warning("[worker:%s] start 回滚时 kill 超时", job_id)
            raise
        return actual_run_id

    def current_run(self, job_id: str) -> dict | None:
        current = self._current_runs.get(job_id)
        return dict(current) if current else None

    def wait_for_terminal_exit(self, job_id, finished_run_id):
        """错误通知可能比进程退出早到。仅等已报告终态的那一轮释放资源。"""
        proc = self._processes.get(job_id)
        current = self._current_runs.get(job_id) or {}
        if proc is None or not finished_run_id or current.get("run_id") != finished_run_id:
            return True
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            return False
        return True

    def is_alive(self, job_id: str) -> bool:
        proc = self._processes.get(job_id)
        return proc is not None and proc.poll() is None

    def has_pending_work(self) -> bool:
        """进程退出后要等读取线程完成任务写盘和收尾，才算这一轮结束。"""
        return bool(self._processes)

    def cancel(self, job_id: str):
        """Stop this task and let the caller decide which files to keep."""
        self._kill_if_alive(job_id, stop_children=True)

    def shutdown_all(self, timeout: float = 5):
        """Kill all tracked workers before the backend process exits."""
        for job_id in list(self._processes):
            try:
                self._kill_if_alive(job_id, timeout=timeout, stop_children=True)
            except Exception as exc:
                _log.warning("[worker:%s] shutdown cleanup failed: %s", job_id, exc)

    def _is_current_run(self, job_id: str, proc, run_id: str | None) -> bool:
        if run_id is None:
            return True
        current = self._current_runs.get(job_id)
        return bool(
            current
            and current.get("run_id") == run_id
            and current.get("process") is proc
        )

    def _read_stdout(
        self, job_id: str, proc: subprocess.Popen, run_id: str | None = None
    ):
        """Read JSON lines from worker stdout.
        Uses run_coroutine_threadsafe to safely forward messages to the main
        event loop where WebSocket connections are registered. No message queue
        needed — each line is independently scheduled on the main loop."""
        loop = self._main_loop
        last_msg_type = None
        pending = []
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                last_msg_type = msg.get("type")
                if not self._is_current_run(job_id, proc, run_id):
                    continue
                if run_id is not None:
                    msg["run_id"] = run_id
                if msg.get("type") in self._TERMINAL_TYPES:
                    # 先把排在前面的进度消息发完，保证广播顺序；
                    # 再在本线程里跑交付事务（会阻塞，绝不能占事件循环）。
                    self._drain(job_id, pending)
                    pending = []
                    self._handle_terminal(job_id, msg, loop)
                elif loop and loop.is_running():
                    pending.append(asyncio.run_coroutine_threadsafe(
                        self._forward(job_id, msg), loop
                    ))
            except json.JSONDecodeError:
                _log.debug("[worker:%s] non-JSON stdout (likely C++ layer): %s", job_id, line[:200])

        proc.wait()
        self._drain(job_id, pending)

        try:
            if self._is_current_run(job_id, proc, run_id) and self._exit_callback:
                # 退出收敛可能还要从任务存档恢复终态，留在读取线程里执行。
                snapshot = self._exit_callback(job_id, run_id, proc, proc.returncode, last_msg_type)
                if isinstance(snapshot, dict) and snapshot.get("status"):
                    self._send(job_id, {"type": "state", "state": snapshot}, loop)
        finally:
            if self._is_current_run(job_id, proc, run_id):
                self._current_runs.pop(job_id, None)
            if self._processes.get(job_id) is proc:
                self._processes.pop(job_id, None)
                self._job_dirs.pop(job_id, None)

    _TERMINAL_TYPES = ("done", "partial", "error")

    def _drain(self, job_id: str, pending: list) -> None:
        for future in pending:
            try:
                future.result(timeout=10)
            except Exception as exc:
                _log.warning("[worker:%s] progress delivery failed: %s", job_id, exc)

    async def _forward(self, job_id: str, msg: dict):
        """把运行消息交给父进程，再广播父进程返回的公开状态。"""
        from .ws_manager import ws_manager
        snapshot = None
        if self._progress_callback:
            snapshot = self._progress_callback(job_id, msg)
        if not isinstance(snapshot, dict):
            return
        broadcast = ws_manager.send(job_id, {"type": "state", "state": snapshot})
        if msg.get("stage") == "download" or msg.get("type") == "source_ready":
            # 下载终态必须等任务状态按序写盘，浏览器接收进度的速度不该挡住终态。
            asyncio.create_task(self._send_download_progress(job_id, broadcast))
            return
        await broadcast

    async def _send_download_progress(self, job_id: str, broadcast) -> None:
        try:
            await asyncio.wait_for(broadcast, timeout=10)
        except asyncio.TimeoutError:
            _log.warning("[worker:%s] 下载进度广播超时，任务状态仍可查询", job_id)

    def _read_stderr(self, job_id: str, proc: subprocess.Popen):
        for line in proc.stderr:
            line_str = line.rstrip()
            if line_str.startswith("tm_perf "):
                if _EARLY_TIMING.fullmatch(line_str):
                    _log.debug("%s", line_str)
                continue
            try:
                print(f"[worker:{job_id}] {line_str}", flush=True)
            except UnicodeEncodeError:
                print(f"[worker:{job_id}] [encoding error — run with PYTHONIOENCODING=utf-8]", flush=True)
            _log.debug("[worker:%s stderr] %s", job_id, line_str)


worker_manager = WorkerManager()
