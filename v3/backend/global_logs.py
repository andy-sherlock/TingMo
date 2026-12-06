"""应用日志由 HTTP 后台统一落盘。下载子进程通过已有的进程管理器传日志。"""
from contextlib import ExitStack
import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
import threading

from .key_manager import scrub_logs

user_log = logging.getLogger("tingmo.user")
_log = logging.getLogger(__name__)
_lock = threading.Lock()
_cleanup = None
_debug_handler = None
_queue = None
_listener = None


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
            directory.mkdir(parents=True, exist_ok=True)
            with ExitStack() as files:
                user = RotatingFileHandler(directory / "user.log", encoding="utf-8",
                                           maxBytes=5 * 1024 ** 2, backupCount=3)
                files.callback(user.close)
                user.setFormatter(_UserFormatter("%(asctime)s %(message)s"))
                debug = RotatingFileHandler(directory / "debug.log", encoding="utf-8",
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
