"""应用日志由 HTTP 后台统一落盘。下载子进程通过已有的进程管理器传日志。"""
from contextlib import ExitStack
import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
import os
import re
import threading
import time

from .key_manager import scrub_logs
from . import runtime_paths

user_log = logging.getLogger("tingmo.user")
_log = logging.getLogger(__name__)
_lock = threading.Lock()
_cleanup = None
_debug_handler = None
_queue = None
_listener = None
# 同一后台进程在显卡预检和 HTTP 服务启动时各挂载一次，沿用同一组文件。
_SESSION_TIME = time.strftime("%Y-%m-%d_%H%M%S")


def job_log_directory(root: Path, job_id: str) -> Path:
    """任务重试、父进程补记和打开日志共用首次创建的目录，兼容老任务。"""
    legacy = root / job_id
    if os.path.lexists(legacy):
        return legacy
    try:
        pattern = re.compile(r"\d{4}-\d\d-\d\d_\d{4}_" + re.escape(job_id))
        for entry in root.iterdir():
            if pattern.fullmatch(entry.name):
                return entry
    except FileNotFoundError:
        pass
    return root / (time.strftime("%Y-%m-%d_%H%M_") + job_id)


def log_target(path: Path) -> Path:
    """选择当前任务能安全使用的日志名。遇到个人文件则另存，不附加、不认领。"""
    if runtime_paths.data_owner_path(path) is None:
        return path
    runtime_paths.check_installed_directory(path.parent)
    if path.name == "user.log":
        # 个人同名件可能已移走，或主名仍是空日志。打开和续写都沿用最近有内容的受管日志。
        latest = None
        for candidate in path.parent.iterdir():
            if not re.fullmatch(r"user(?: \((?:[2-9]|[1-9][0-9]{1,2}|1000)\))?\.log", candidate.name):
                continue
            receipt = runtime_paths.owned_data_file(candidate)
            if receipt and receipt["size"] and (not latest or receipt["mtime_ns"] > latest[0]):
                latest = receipt["mtime_ns"], candidate
        if latest:
            runtime_paths.check_private_file(latest[1])
            return latest[1]
    for n in range(1, 1001):
        candidate = path if n == 1 else path.with_name(f"{path.stem} ({n}){path.suffix}")
        if not os.path.lexists(candidate):
            return candidate
        if runtime_paths.owned_data_file(candidate):
            runtime_paths.check_private_file(candidate)
            return candidate
    raise OSError("找不到可用的听墨日志文件名。")


class ManagedLogHandler(RotatingFileHandler):
    """只有本进程创建或上次关闭时核实过的日志，才允许跟随本次卸载清理。"""
    def __init__(self, filename, **options):
        self._path = log_target(Path(filename))
        self._stamp = None
        self._managed = runtime_paths.data_owner_path(self._path) is not None
        if self._managed:
            runtime_paths.check_private_file(self._path, writing=True)
        super().__init__(self._path, **options)
        if self._managed:
            self._stamp = self._current()

    def _current(self):
        try:
            info = os.fstat(self.stream.fileno())
            if info.st_nlink == 1 and os.path.samestat(info, self._path.lstat()):
                return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
        except (OSError, AttributeError, ValueError):
            pass
        return None

    def emit(self, record):
        if self._managed and (not self._stamp or self._stamp != self._current()):
            self._stamp = None
            return
        super().emit(record)
        if self._stamp:
            self._stamp = self._current()

    def doRollover(self):
        if not self._managed:
            return super().doRollover()
        backups = [Path(f"{self.baseFilename}.{n}") for n in range(1, self.backupCount + 1)]
        if not self._stamp or any(os.path.lexists(p) and not runtime_paths.owned_data_file(p)
                                  for p in backups):
            return
        super().doRollover()
        for path in backups:
            if path.is_file():
                runtime_paths.record_managed_file(path)

    def close(self):
        stamp = self._stamp
        self._stamp = None
        unchanged = stamp and stamp == self._current()
        super().close()
        # Windows 最后一个写句柄关闭后才确定修改时间。先核对写入现场，再登记最终时间。
        if unchanged:
            try:
                info = self._path.lstat()
                if stamp[:3] == (info.st_dev, info.st_ino, info.st_size):
                    runtime_paths.record_managed_file(self._path)
            except OSError:
                pass


def append_job_line(path: Path, line: str) -> None:
    """父进程补记异常也走相同的同名避让和归属登记。"""
    handler = ManagedLogHandler(path, encoding="utf-8")
    try:
        handler.emit(logging.makeLogRecord({"msg": line}))
    finally:
        handler.close()


class _ScrubFormatter(logging.Formatter):
    def format(self, record):
        return scrub_logs(super().format(record))


class _UserFormatter(_ScrubFormatter):
    def format(self, record):
        return super().format(record).replace("\r", "\\r").replace("\n", "\\n")


class _AccessFilter(logging.Filter):
    def filter(self, record):
        # Uvicorn 的记录参数为 client, method, path_with_query, http_version, status。
        args = record.args
        if not isinstance(args, tuple) or len(args) != 5:
            return True
        _, method, target, _, status = args
        if method not in ("GET", "HEAD") or not isinstance(status, int) or not 200 <= status < 300:
            return True
        if not isinstance(target, str):
            return True
        path = target.partition("?")[0]
        if path in ("/api/health", "/api/models/status", "/api/active-jobs"):
            return False
        job_id = path.removeprefix("/api/jobs/")
        return job_id == path or not job_id or "/" in job_id


def start_global_logging(directory: Path) -> None:
    global _cleanup, _debug_handler
    with _lock:
        if _cleanup is not None:
            return
        cleanup = ExitStack()
        access = logging.getLogger("uvicorn.access")
        access_filter = _AccessFilter()
        access.addFilter(access_filter)
        cleanup.callback(access.removeFilter, access_filter)
        _cleanup = cleanup
        try:
            runtime_paths.ensure_private_directory(directory)
            with ExitStack() as files:
                user = ManagedLogHandler(directory / f"{_SESSION_TIME}_user.log", encoding="utf-8",
                                           maxBytes=5 * 1024 ** 2, backupCount=3)
                files.callback(user.close)
                user.setFormatter(_UserFormatter("%(asctime)s %(message)s"))
                debug = ManagedLogHandler(directory / f"{_SESSION_TIME}_debug.log", encoding="utf-8",
                                            maxBytes=50 * 1024 ** 2, backupCount=3)
                files.callback(debug.close)
                debug.setFormatter(_ScrubFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
                for logger, handler, level in (
                    (user_log, user, logging.INFO), (logging.getLogger(), debug, logging.DEBUG)
                ):
                    files.callback(logger.setLevel, logger.level)
                    logger.setLevel(level)
                    handler.setLevel(level)
                    logger.addHandler(handler)
                    files.callback(logger.removeHandler, handler)
                # Uvicorn 和 ModelScope 的默认日志不一定传到根 logger。
                for logger in (logging.getLogger("uvicorn"), access, logging.getLogger("modelscope")):
                    files.callback(setattr, logger, "propagate", logger.propagate)
                    logger.propagate = False
                    logger.addHandler(debug)
                    files.callback(logger.removeHandler, debug)
                _debug_handler = debug
                cleanup.enter_context(files.pop_all())
        except OSError:
            _log.exception("无法写入听墨全局日志目录 %s", directory)


def stop_global_logging() -> None:
    global _cleanup, _debug_handler, _queue, _listener
    with _lock:
        if _listener is not None:
            try:
                _listener.stop()
            except (OSError, EOFError):
                _log.exception("关闭下载进程日志队列失败")
            finally:
                _listener = _queue = None
        if _cleanup is not None:
            _cleanup.close()
            _cleanup = _debug_handler = None


def download_log_queue(manager):
    """复用下载状态的进程管理器，避免取消子进程时一并损坏日志队列。"""
    global _queue, _listener
    with _lock:
        if _debug_handler is None:
            return None
        if _queue is None:
            _queue = manager.Queue()
            _listener = QueueListener(_queue, _debug_handler, respect_handler_level=True)
            _listener.start()
        return _queue


def run_logged_download(queue, target, *args) -> None:
    if queue is not None:
        handler = QueueHandler(queue)
        root = logging.getLogger()
        root.handlers[:] = [handler]
        root.setLevel(logging.DEBUG)
        sdk = logging.getLogger("modelscope")
        sdk.propagate = False
        if _debug_handler is not None:  # fork 下子进程也只能经队列写入。
            sdk.removeHandler(_debug_handler)
        sdk.addHandler(handler)
    try:
        target(*args)
    except Exception:
        _log.exception("模型或组件下载子进程意外退出")
        raise
