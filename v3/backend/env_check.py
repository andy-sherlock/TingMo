"""Environment checks for media tools and speech models."""
import importlib.util
import errno
import json
import logging
import socket
import subprocess, shutil, os, sys
from pathlib import Path, PureWindowsPath

from .core.hardware_detector import probe_whisper_runtime
from .runtime_paths import bundled_bin_dirs, subprocess_no_window_kwargs


def failure_reason(exc: Exception) -> str:
    """保留系统实际报告的空间、连接或本地运行故障，不把普通异常一概算作网络。"""
    if isinstance(exc, OSError):
        if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) in (39, 112):
            return "disk_space"
        if isinstance(exc, (ConnectionError, TimeoutError, socket.gaierror)) or exc.errno in (
            errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ETIMEDOUT,
            errno.ECONNRESET, errno.ECONNREFUSED,
        ):
            return "network"
    if type(exc).__module__.startswith(("requests.", "urllib3.", "httpx.", "urllib.error")):
        return "network"
    if isinstance(exc.__cause__, Exception):
        return failure_reason(exc.__cause__)
    return "runtime_error"


def check_ffmpeg() -> dict:
    """Check if ffmpeg is installed and has libass support.
    Returns: {installed, has_libass, path}
    - Green: installed=True, has_libass=True
    - Yellow: installed=True, has_libass=False
    - Red: installed=False
    """
    name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    possible = [str(directory / name) for directory in bundled_bin_dirs()
                if (directory / name).is_file()]
    if sys.platform == "win32":
        for prefix in [
            r"C:\ffmpeg\bin",
            r"C:\Program Files\ffmpeg\bin",
            r"C:\Program Files (x86)\ffmpeg\bin",
        ]:
            candidate = os.path.join(prefix, "ffmpeg.exe")
            if os.path.exists(candidate):
                possible.append(candidate)
    else:
        for prefix in [
            "/opt/homebrew/opt/ffmpeg-full/bin",    # macOS Apple Silicon
            "/usr/local/opt/ffmpeg-full/bin",        # macOS Intel
            "/opt/homebrew/bin",                     # macOS Apple Silicon (brew)
            "/usr/local/bin",                        # macOS Intel / Linux
        ]:
            candidate = os.path.join(prefix, "ffmpeg")
            if os.path.exists(candidate):
                possible.append(candidate)
    possible.append("ffmpeg")  # fallback to PATH

    failure = None
    for ff in possible:
        if os.path.exists(ff) or shutil.which(ff):
            try:
                r = subprocess.run(
                    [ff, "-version"], capture_output=True, text=True,
                    timeout=5, encoding="utf-8", errors="replace",
                    **subprocess_no_window_kwargs(),
                )
                if r.returncode:
                    failure = "runtime_error"
                    continue
                has_libass = "libass" in r.stdout
                return {"installed": True, "has_libass": has_libass, "path": ff}
            except Exception as exc:
                failure = failure_reason(exc)
                continue
    return {"installed": False, "has_libass": False, "path": None,
            "reason_code": failure or "missing"}


def verify_bundled_video_files() -> str | None:
    """显式核验时，按安装器登记的摘要检查随包的视频工具；旧安装继续使用运行检查。"""
    from . import model_manifest, runtime_paths

    if runtime_paths.installed_data_dir() is None:
        return None
    app = runtime_paths.installation_dir()
    index = app / ".tingmo-program.json"
    try:
        try:
            runtime_paths.direct_path_stat(index)
        except FileNotFoundError:
            return None
        files = json.loads(index.read_text(encoding="utf-8"))["files"]
        issues = set()
        for name, versions in files.items():
            relative = PureWindowsPath(name)
            if relative.name.lower() not in ("ffmpeg.exe", "ffprobe.exe"):
                continue
            # 只读程序目录内的已知工具，清单中的绝对路径不作为文件访问入口。
            path = model_manifest.safe_member(app, relative.as_posix())
            expected = {r["sha256"] for r in versions if Path(r["path"]) == path}
            if not expected:
                raise ValueError("视频工具缺少安装凭据")
            try:
                if model_manifest.sha256_file(path) in expected:
                    continue
                reason = "corrupted"
            except FileNotFoundError:
                reason = "missing"
            logging.getLogger(__name__).warning("随包视频工具核对异常 %s %s", relative, reason)
            issues.add(reason)
        return "corrupted" if "corrupted" in issues else next(iter(issues), None)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError) as exc:
        logging.getLogger(__name__).warning("无法核对视频组件安装清单", exc_info=True)
        return failure_reason(exc)


def check_whisper() -> dict:
    """Check the Whisper runtime package AND local models.

    C3.5 收口：与其余三组件同口径拆分——installed_pkg（运行时包可用，只用
    find_spec 探测、不 import）+ model_ready（本地有模型）。installed =
    installed_pkg AND model_ready AND runtime_ready，保留给旧调用点（前端 blocking 门控、模型滑块）。
    前端据 installed_pkg/model_ready 区分"包缺失不可修复"与"模型缺失可修复"。
    runtime_ready 代表当前启动环境真能运行该后端；macOS MLX 会轻量触发 Metal。
    Returns: {installed, installed_pkg, model_ready, runtime_ready, runtime_error,
              models: [str], backend}
    """
    if sys.platform == "darwin" and platform_machine() == "arm64":
        installed_pkg = importlib.util.find_spec("mlx_whisper") is not None
        backend = "mlx"
    else:
        installed_pkg = importlib.util.find_spec("faster_whisper") is not None
        backend = "faster"
    models = _cached_whisper_models() if installed_pkg else []
    model_ready = len(models) > 0
    runtime_ready = False
    runtime_error = None
    cuda_status = {}
    if installed_pkg and sys.platform == "win32":
        runtime_ready, runtime_error, dlls_ready, cuda_error, cuda_available = probe_whisper_runtime()
        cuda_status = {"cuda_available": cuda_available,
                       "cuda_libraries_ready": dlls_ready, "cuda_error": cuda_error}
    elif installed_pkg and model_ready:
        if backend == "mlx":
            runtime_ready, runtime_error = _check_mlx_runtime()
        else:
            runtime_ready = True
    return {"installed": installed_pkg and model_ready and runtime_ready,
            "installed_pkg": installed_pkg, "model_ready": model_ready,
            "runtime_ready": runtime_ready, "runtime_error": runtime_error,
            "models": models, "backend": backend, **cuda_status}


def _check_mlx_runtime() -> tuple[bool, str | None]:
    try:
        mx = importlib.import_module("mlx.core")
        probe = mx.array([1.0])
        mx.eval(probe)
        return True, None
    except Exception as exc:
        return False, str(exc)


def platform_machine() -> str:
    try:
        import platform
        return platform.machine()
    except Exception:
        return ""


def _cached_whisper_models() -> list:
    try:
        from backend import model_manager
        return [
            mid for mid in model_manager.MODELS
            if model_manager._find_ready_model_dir(mid) is not None
        ]
    except Exception:
        return []


def _registry_model_ready(model_key: str) -> bool:
    """C3.5 (㉕): 权重是否已在本地可离线加载——注册表统一判定。"""
    try:
        from backend import model_registry
        return model_registry.is_model_resolvable(model_key)
    except Exception:
        return False


def check_sensevoice() -> dict:
    """Check SenseVoice: funasr importable AND model weights present locally.

    C3.5 (㉕): 包可导入 ≠ ready。ready = installed_pkg AND model_ready，
    消灭"import 成功=就绪"的假绿灯。
    """
    try:
        import funasr  # noqa: F401
        installed_pkg = True
    except ImportError:
        installed_pkg = False
    model_ready = _registry_model_ready("sensevoice")
    return {"ready": installed_pkg and model_ready,
            "installed_pkg": installed_pkg, "model_ready": model_ready}


def check_qwen_asr() -> dict:
    """Check Qwen3-ASR: backend package importable AND weights present locally.

    Imports can raise beyond ImportError (e.g. mlx raises RuntimeError when no
    Metal device is present), so treat any failure as "this backend unusable"
    and fall through rather than letting it escape and sink the health check.
    """
    installed_pkg = False
    backend = None
    try:
        from mlx_qwen3_asr import transcribe  # noqa: F401
        installed_pkg, backend = True, "mlx"
    except Exception:
        pass  # mlx unusable (not installed, or no Metal) → try pytorch
    if not installed_pkg:
        try:
            from qwen_asr import Qwen3ASRModel  # noqa: F401
            installed_pkg, backend = True, "pytorch"
        except Exception:
            pass
    model_ready = _registry_model_ready("qwen_asr")
    result = {"ready": installed_pkg and model_ready,
              "installed_pkg": installed_pkg, "model_ready": model_ready}
    if backend:
        result["backend"] = backend
    return result


def check_qwen_aligner() -> dict:
    """Check Qwen3-ForcedAligner: qwen-asr importable AND weights present.

    Frontend/API status key remains qwen_aligner; registry model key is qwen_fa.
    """
    try:
        from backend.core.qwen_aligner import (
            _has_qwen_asr_package, is_qwen_aligner_available)
        return {"ready": is_qwen_aligner_available(),
                "installed_pkg": _has_qwen_asr_package,
                "model_ready": _registry_model_ready("qwen_fa")}
    except ImportError:
        return {"ready": False, "installed_pkg": False, "model_ready": False}


def check_ytdlp() -> dict:
    """Check if yt-dlp is installed (for online video download).

    P174: a missing yt-dlp used to surface as a misleading OOM error.
    """
    try:
        from backend.core.video_downloader import is_ytdlp_available
        return {"ready": is_ytdlp_available()}
    except ImportError:
        return {"ready": False}


def check_all() -> dict:
    # Isolate each check: one checker raising must never sink the whole summary.
    checks = {
        "ffmpeg": check_ffmpeg,
        "whisper": check_whisper,
        "sensevoice": check_sensevoice,
        "qwen_asr": check_qwen_asr,
        "qwen_aligner": check_qwen_aligner,
        "ytdlp": check_ytdlp,
    }
    result = {}
    for name, fn in checks.items():
        try:
            result[name] = fn()
        except Exception as e:
            result[name] = {"ready": False, "error": type(e).__name__, "reason_code": failure_reason(e)}
    return result


def _entry_ok(d: dict) -> bool:
    """A check entry is ready if it reports ready=True or installed=True."""
    return bool(d.get("ready", d.get("installed", False)))


def health_summary_line(status: dict) -> str:
    """One-line ✅/❌ summary of check_all() output, for startup logging."""
    return "  ".join(
        f"{'✅' if _entry_ok(d) else '❌'} {name}"
        for name, d in status.items()
    )


def missing_checks(status: dict) -> list:
    """Names of checks that are not ready, for startup warnings."""
    return [name for name, d in status.items() if not _entry_ok(d)]
