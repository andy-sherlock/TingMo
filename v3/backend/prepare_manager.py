"""一键准备 + 一键修复 — /api/prepare、/api/repair 的后端实现（C3.5 ㉔+㉕+㉗）。

prepare：检测四模型（注册表判定），缺哪个下哪个，固定顺序串行下载；
幂等（重复调用只补缺失项）；可停止保留 partial；ffmpeg/yt-dlp 只检测不安装，
缺失归 unfixable。

repair：文件级修复为主方案 —— manifest v2 按 size+sha256 定位坏文件 →
先删坏文件（SDK 不自愈同尺寸坏文件）→ snapshot_download(allow_patterns=[坏文件])
只补 → 重算被补文件哈希复验（allow_patterns 写错文件名 SDK 静默 0 文件）。
整模型重下为兜底：manifest 缺失 / 旧 v1 无 files / 复验仍坏 / 坏的是旧共享缓存
（只读不删，全量下到自管目录）。
"""
from __future__ import annotations

import errno
import json
import logging
import stat
import subprocess
import sys
import multiprocessing
import shutil
import threading
import time
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from backend import env_check, model_manager, model_manifest, model_registry
from backend.core.checkpoint import UnsafeCachePath, ensure_no_symlink
from backend.core.safe_archive import write_json_archive
from backend.global_logs import download_log_queue, run_logged_download, user_log

_log = logging.getLogger("prepare_manager")

MODEL_ORDER = model_registry.MODEL_KEYS

# 一键准备的进行中状态（主进程内存；子进程状态挂在 states 里）。
# failures 只收当前队列的失败，避免把单独下载模型留下的旧报错带进横幅。
_prepare = {
    "running": False, "stop": False, "queue": [], "index": 0,
    "current": None, "states": {}, "unfixable": [], "failures": [],
    "whisper_model_id": None, "cuda_only": False,
}
# P318（Codex 审查阻塞 2）：prepare / repair / download / delete 的"查状态 +
# 置状态"必须在同一把锁内完成，否则慢校验期间有并发写同一目录的窗口。
_MODEL_OP_LOCK = threading.Lock()
_prepare_lock = _MODEL_OP_LOCK  # 别名，历史调用点沿用

# 一键修复的进行中状态（同一进度通道向前端曝光）
_repair_state: dict = {}

_POLL_INTERVAL_S = 0.3


def _start_thread(fn, *args) -> None:
    threading.Thread(target=fn, args=args, daemon=True).start()


def delete_model_if_idle(model_id: str) -> dict:
    """delete 的检查+删除必须和 prepare/repair 启动共用同一把锁。"""
    with _MODEL_OP_LOCK:
        if _prepare["running"] or _repair_state.get("repairing"):
            return {"error": "正在准备或修复模型，请等操作完成后再删除模型"}
        return model_manager.delete_model(model_id)


def _snapshot_download(repo: str, target: Path, allow_patterns=None,
                       state: dict | None = None, expected_bytes: int | None = 0,
                       stop_event=None) -> None:
    """ModelScope snapshot_download 的统一入口（测试在此打桩）。"""
    from modelscope.hub.snapshot_download import snapshot_download

    kwargs = {}
    if state is not None:
        callback = model_manager._make_progress_callback(
            state, expected_bytes, stop_event)
        kwargs["progress_callbacks"] = [callback]
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    snapshot_download(model_id=repo, local_dir=str(target), **kwargs)


# ═══════════════════════════════════════════════════════════════════
# ⑤ /api/prepare
# ═══════════════════════════════════════════════════════════════════

def assess_environment(whisper_model_id: str | None = None) -> dict:
    """四模型缺失/就绪 + 只检测不安装的外部组件（ffmpeg / yt-dlp）。"""
    missing, ready = [], []
    for key in MODEL_ORDER:
        if model_registry.is_model_resolvable(key, whisper_model_id):
            ready.append(key)
        else:
            missing.append(key)
    unfixable = []
    if not env_check.check_ffmpeg().get("installed"):
        unfixable.append({"key": "ffmpeg",
                          "reason": "缺少视频处理组件 ffmpeg，需要安装"})
    if not env_check.check_ytdlp().get("ready"):
        unfixable.append({"key": "ytdlp",
                          "reason": "缺少在线视频下载组件 yt-dlp，需要安装"})
    return {"missing": missing, "ready": ready, "unfixable": unfixable}


def start_prepare(whisper_model_id: str | None = None, *, cuda_only=False) -> dict:
    """检测四模型，缺哪个下哪个。幂等：进行中时重复调用不重复入队。"""
    if whisper_model_id and (
        not isinstance(whisper_model_id, str) or whisper_model_id not in model_manager.MODELS
    ):
        return {"error": "所选语音识别模型不可用，请重新选择。"}
    with _MODEL_OP_LOCK:
        if _repair_state.get("repairing"):
            return {"error": "正在修复模型，请等修复完成后再准备"}
        # 问题2：上一轮修复已结束（repairing=False）但 error/状态残留，清掉，否则本轮
        # 准备结束时前端会误弹"修复失败"。收口点②保证 repair 线程若还在跑则 repairing
        # 一定为 True（原子落态最后一步才翻），故此处清空不会丢正在进行的修复状态。
        if _repair_state and not _repair_state.get("repairing"):
            _repair_state.clear()
        assessment = ({"missing": [], "ready": [], "unfixable": []} if cuda_only
                      else assess_environment(whisper_model_id))
        cuda = model_registry.cuda_component_status()
        if cuda.get("available"):
            assessment["ready" if cuda["ready"] else "missing"].append(model_registry.CUDA_KEY)
        if _prepare["running"]:
            remaining = _prepare["queue"][_prepare["index"]:]
            return {"queued": list(remaining),
                    "already_ready": assessment["ready"],
                    "unfixable": assessment["unfixable"], "running": True}
        _prepare.update({
            "running": bool(assessment["missing"]), "stop": False,
            "queue": list(assessment["missing"]), "index": 0,
            "current": None, "states": {},
            "unfixable": assessment["unfixable"], "failures": [], "cuda_only": cuda_only,
            "whisper_model_id":
                whisper_model_id or model_registry.current_whisper_model(),
        })
        running = _prepare["running"]
    if running:
        try:
            _start_thread(_run_prepare)
        except RuntimeError:
            _log.exception("无法启动准备线程")
            with _MODEL_OP_LOCK:
                _prepare["running"] = False
            user_log.warning("运行环境准备未能启动，请重试。")
            return {"error": "无法启动准备操作，请重试。"}
    return {"queued": assessment["missing"],
            "already_ready": assessment["ready"],
            "unfixable": assessment["unfixable"], "running": running}


def _run_prepare() -> None:
    """准备线程：按固定顺序串行下载缺失模型。单项失败记录后继续下一项。"""
    operation = "显卡组件升级" if _prepare["cuda_only"] else "一键准备"
    user_log.info("%s已开始", operation)
    try:
        for i, key in enumerate(_prepare["queue"]):
            if _prepare["stop"]:
                break
            _prepare["index"] = i
            _prepare["current"] = key
            try:
                error = _download_one(key)
                state = model_manager._download_state(_prepare["states"].get(key))
                error = error or state.get("error")
                cancelled = state.get("cancelled")
                progress = state.get("progress")
            except Exception:
                _log.exception("一键准备未能完成 %s", key)
                error = "未能完成安装，请重试。"
                cancelled = _prepare["stop"]
                progress = 0
            if error and not cancelled:
                if key == model_registry.CUDA_KEY:
                    name = "显卡组件安装"
                elif key == "whisper":
                    name = "语音识别模型准备"
                else:
                    name = model_registry.get_entry(key)["display_name"] + "准备"
                message = f"{name}失败：{error}"
                _prepare["failures"].append({"key": key, "message": message})
                user_log.warning("%s", message)
            elif key == model_registry.CUDA_KEY and progress == 100:
                user_log.info("显卡组件安装完成，重新打开听墨后启用。")
    finally:
        with _MODEL_OP_LOCK:
            if _prepare["stop"]:
                user_log.info("%s已停止，已下载部分已保留。", operation)
            elif not _prepare["failures"] and not _prepare["cuda_only"]:
                user_log.info("一键准备完成。")
            _prepare["current"] = None
            _prepare["running"] = False


def _download_one(key: str) -> str | None:
    """下载一个模型并等它结束。whisper 走 model_manager 现有机制。"""
    # P319：stop 可能刚好落在项间——进程启动前再查一次，避免下一项白下几 GB
    if _prepare["stop"]:
        return None
    if key == "whisper":
        mid = _prepare["whisper_model_id"]
        result = model_manager.start_download(mid)
        if result.get("error"):
            return result["error"]
        if result.get("already_downloaded"):
            return None
        # P319：stop 可能落在入口检查之后、start_download 之后——再查一次并取消，
        # 否则 Whisper 分支会继续下载。
        if _prepare["stop"]:
            model_manager.cancel_download(mid)
            return None
        _prepare["states"][key] = model_manager._downloads.get(mid)
        while True:
            entry = model_manager._downloads.get(mid)
            state = model_manager._download_state(entry)
            process = entry.get("process") if entry else None
            if process is not None and not process.is_alive():
                state["downloading"] = False
                if process.exitcode and not _prepare["stop"] and not state.get("error"):
                    _log.error("语音识别模型下载子进程意外中止，退出码 %s", process.exitcode)
                    error = "语音识别模型下载意外中止，请重试。"
                    state["error"] = error
                    return error
                break
            if process is None and not state.get("downloading"):
                break
            time.sleep(_POLL_INTERVAL_S)
        return None

    manager = model_manager._get_manager()
    state = manager.dict({
        "downloading": True, "progress": 0,
        "speed_bytes_per_sec": 0, "speed_text": "等待网络",
        "speed_updated_at": time.monotonic(),
    })
    stop_event = multiprocessing.Event()
    target = _download_cuda_runtime if key == model_registry.CUDA_KEY else _download_registry_model
    process = multiprocessing.Process(
        target=run_logged_download, args=(download_log_queue(manager), target, key, state, stop_event),
        daemon=True)
    # P319：先登记再启动，且启动前后各查一次 stop——保证 stop_prepare 总能找到
    # 这个进程来终止它，不会出现"已登记但没人取消"或"没登记就启动"的空档。
    _prepare["states"][key] = {
        "state": state, "process": process, "stop_event": stop_event}
    if _prepare["stop"]:
        stop_event.set()
        state["downloading"] = False
        state["cancelled"] = True
        return None
    process.start()
    if _prepare["stop"]:
        stop_event.set()
    while process.is_alive():
        time.sleep(_POLL_INTERVAL_S)
    process.join()
    if process.exitcode and not _prepare["stop"]:
        _log.error("%s 下载子进程意外中止，退出码 %s", key, process.exitcode)
        state["downloading"] = False
        state["error"] = "安装意外中止，请重试。"
    if key == model_registry.CUDA_KEY:
        model_registry.cuda_installation_verified = process.exitcode == 0 and state.get("progress") == 100
    return None


def _download_registry_model(model_key: str, state: dict,
                             stop_event=None) -> None:
    """子进程：下载一个注册表模型到自管目录，成功后写 manifest v2。"""
    entry = model_registry.get_entry(model_key)
    target = Path(entry["local_dir"])
    try:
        target.mkdir(parents=True, exist_ok=True)
        _snapshot_download(entry["repo"], target, state=state,
                           expected_bytes=entry["size_bytes"],
                           stop_event=stop_event)
        if stop_event is not None and stop_event.is_set():
            raise model_manager.DownloadStopped("用户已停止下载")
        if not (target / entry["probe_file"]).is_file():
            raise RuntimeError("模型文件不完整：缺少关键文件")
        model_registry.write_manifest_v2(model_key, model_dir=target)
        state["progress"] = 100
        state["downloading"] = False
        state["speed_bytes_per_sec"] = 0
        state["speed_text"] = ""
        state.pop("error", None)
    except model_manager.DownloadStopped:
        # 停止保留 partial（P312 语义），不写 ready manifest
        state["downloading"] = False
        state["cancelled"] = True
        state["speed_bytes_per_sec"] = 0
        state["speed_text"] = "已停止"
        state.pop("error", None)
    except Exception as e:
        _log.exception("模型下载失败 %s", model_key)
        state["downloading"] = False
        state["speed_bytes_per_sec"] = 0
        state["speed_text"] = ""
        state["error"] = model_manager._friendly_error(str(e))


class _CudaInstallError(ValueError):
    """可直接显示给用户的显卡组件安装错误。"""


def _extract_cuda_wheel(wheel: Path, packages: Path, stop_event) -> None:
    from backend.desktop_entry import is_cuda_wheel_package

    with ZipFile(wheel) as archive:
        members = []
        for member in archive.infolist():
            parts = member.filename.rstrip("/").split("/")
            if (any(p in {"", ".", ".."} for p in parts) or "\\" in member.filename
                    or ":" in member.filename or stat.S_ISLNK(member.external_attr >> 16)):
                raise _CudaInstallError("显卡安装包里有不安全的文件路径。")
            if is_cuda_wheel_package(parts[0]):
                members.append(member)
        if shutil.disk_usage(packages).free < sum(m.file_size for m in members):
            raise _CudaInstallError("磁盘空间不足，无法解压显卡安装包。")
        for member in members:
            if stop_event is not None and stop_event.is_set():
                raise model_manager.DownloadStopped("用户已停止下载")
            archive.extract(member, packages)


def _is_managed_cuda_pack(folder: Path) -> bool:
    manifest = folder / "manifest.json"
    if manifest.resolve() != manifest:
        return False
    try:
        info = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (isinstance(info, dict) and type(info.get("schema_version")) is int
            and info["schema_version"] == 1 and info.get("ready") is True
            and info.get("compat_tag") == folder.name)


def _clean_old_cuda_packs(compat_tag: str) -> None:
    """只清理有听墨安装记录且未被占用的旧扩展。"""
    for old in model_registry.old_cuda_packs(compat_tag):
        try:
            if _is_managed_cuda_pack(old) and not _cuda_pack_busy(old):
                shutil.rmtree(old)
        except (OSError, ValueError, RuntimeError):
            _log.info("旧显卡包暂时无法清理：%s", old.name)


def _cuda_pack_busy(folder: Path) -> bool:
    if sys.platform != "win32":
        return False
    # 用删除权限检查 DLL 是否仍被进程占用，再交给系统执行删除。
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                          wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    open_file.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    invalid = ctypes.c_void_p(-1).value
    for file in (folder / "site-packages").rglob("*"):
        if file.suffix.lower() not in {".dll", ".pyd"}:
            continue
        handle = open_file(str(file), 0x10000, 0, None, 3, 0x80, None)
        if handle == invalid:
            return True
        close(handle)
    return False


def _check_cuda_stop(stop_event) -> None:
    if stop_event is not None and stop_event.is_set():
        raise model_manager.DownloadStopped("用户已停止下载")


def _download_cuda_manifest(path: Path, tag: str, stop_event) -> None:
    from modelscope.hub.errors import FileDownloadError, NotExistError
    from modelscope.hub.file_download import model_file_download

    # ModelScope 1.37.1 会从混合的 allow_patterns 提取 Root=wheels，
    # 把根目录清单排除在列表外。单文件接口按仓库相对路径精确查找。
    try:
        model_file_download(model_id=model_registry.CUDA_REPO, file_path=path.name,
                            local_dir=str(path.parent))
    except NotExistError as exc:
        raise _CudaInstallError("下载仓库缺少显卡组件清单（manifest.json），请反馈此问题。") from exc
    except Exception as exc:
        if isinstance(exc, FileDownloadError) and "hash validation failed" in str(exc).lower():
            raise _CudaInstallError("显卡组件清单校验失败，请重试。") from exc
        raise _CudaInstallError(model_manager._friendly_error(str(exc))) from exc
    _check_cuda_stop(stop_event)
    ensure_no_symlink(path.parent, path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise _CudaInstallError("显卡组件清单未保存，请重试。") from exc
    except (ValueError, RecursionError) as exc:
        # 防止 SDK 在下次重试时又命中本地的坏清单。
        try:
            path.unlink(missing_ok=True)
        except OSError:
            _log.warning("无法移除下载缓存中的坏清单", exc_info=True)
        raise _CudaInstallError("显卡组件清单格式错误，请重试。") from exc
    if not isinstance(manifest, dict) or manifest.get("compatibility_tag") != tag:
        raise _CudaInstallError("下载仓库的显卡包版本与当前软件不匹配。")


def _install_cuda_runtime(state: dict, stop_event) -> None:
    from backend.desktop_entry import _validated_extension, probe_cuda_runtime

    registry = model_registry
    root = registry.cuda_runtime_roots()[0]
    tag = registry.CUDA_TAG
    target = root / tag
    download = root / ".downloads" / tag
    staging = root / (".installing-" + tag)
    wheel = download / "wheels" / registry.CUDA_WHEEL
    remote_manifest = download / "manifest.json"
    ensure_no_symlink(root, target, download.parent, download, staging, wheel.parent, wheel, remote_manifest)
    if any(path.resolve() != path for path in (root, target, download, staging, wheel.parent, wheel, remote_manifest)):
        raise _CudaInstallError("显卡组件目录指向其他位置，请更改数据目录后重试。")
    root.mkdir(parents=True, exist_ok=True)
    if staging.exists():
        shutil.rmtree(staging)
    download.mkdir(parents=True, exist_ok=True)
    _check_cuda_stop(stop_event)
    state["speed_text"] = "正在读取显卡组件清单"
    _download_cuda_manifest(remote_manifest, tag, stop_event)
    if wheel.is_file():
        state["speed_text"] = "正在校验已下载的显卡安装包"
        if model_manifest.sha256_file(wheel) != registry.CUDA_WHEEL_SHA256:
            # 只移除这一份坏包，保留 SDK 的断点下载缓存。
            wheel.unlink()
    _check_cuda_stop(stop_event)
    if not wheel.is_file():
        state["speed_text"] = "等待网络"
        try:
            _snapshot_download(registry.CUDA_REPO, download,
                               allow_patterns=[f"wheels/{registry.CUDA_WHEEL}"],
                               state=state, expected_bytes=None, stop_event=stop_event)
        except model_manager.DownloadStopped:
            raise
        except Exception as exc:
            _check_cuda_stop(stop_event)
            if "hash validation failed" in str(exc).lower():
                raise _CudaInstallError("显卡包完整性校验失败，请重试下载。") from exc
            raise _CudaInstallError(model_manager._friendly_error(str(exc))) from exc
        _check_cuda_stop(stop_event)
        ensure_no_symlink(wheel.parent, wheel)
        if not wheel.is_file():
            raise _CudaInstallError("未下载到显卡安装包，请重试。")
        state.update(progress=99, speed_text="正在校验显卡安装包")
        if model_manifest.sha256_file(wheel) != registry.CUDA_WHEEL_SHA256:
            wheel.unlink()
            raise _CudaInstallError("显卡包完整性校验失败，请重试下载。")
    _check_cuda_stop(stop_event)
    state["total_bytes"] = wheel.stat().st_size
    state["progress"] = 99
    state["speed_text"] = "正在解压并检查显卡组件"
    try:
        packages = staging / "site-packages"
        packages.mkdir(parents=True)
        _extract_cuda_wheel(wheel, packages, stop_event)
        if not write_json_archive(staging / "manifest.json",
                                  {"schema_version": 1, "ready": True, "compat_tag": tag}):
            raise _CudaInstallError("无法保存显卡组件安装记录，请检查磁盘空间和目录权限。")
        try:
            _validated_extension(staging, tag)
        except (ValueError, FileNotFoundError) as exc:
            raise _CudaInstallError("解压后的显卡组件文件不完整或版本不匹配，请重试。") from exc
        _check_cuda_stop(stop_event)
        state["speed_text"] = "正在验证显卡组件能否运行"
        try:
            probe_cuda_runtime(staging)
        except subprocess.TimeoutExpired as exc:
            raise _CudaInstallError("显卡组件运算检查超时，请检查 NVIDIA 驱动后重试。") from exc
        except RuntimeError as exc:
            raise _CudaInstallError(str(exc)) from exc
        _check_cuda_stop(stop_event)
        if target.exists():
            if not _is_managed_cuda_pack(target):
                try:
                    target.rmdir()
                except OSError as exc:
                    raise _CudaInstallError("显卡组件目录内已有未知文件，请更改数据目录后重试。") from exc
            else:
                if _cuda_pack_busy(target):
                    raise _CudaInstallError("显卡组件正在使用，请重启听墨后重试。")
                shutil.rmtree(target)
        staging.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    try:
        wheel.unlink(missing_ok=True)
    except OSError:
        _log.info("已安装，下载缓存暂时无法清理")


def _download_cuda_runtime(_key: str, state: dict, stop_event) -> None:
    try:
        _install_cuda_runtime(state, stop_event)
        state["progress"] = 100
    except model_manager.DownloadStopped:
        state["cancelled"] = True
    except Exception as exc:
        if stop_event is not None and stop_event.is_set():
            state["cancelled"] = True
            return
        _log.exception("显卡组件安装失败")
        if isinstance(exc, _CudaInstallError):
            state["error"] = str(exc)
        elif isinstance(exc, UnsafeCachePath):
            state["error"] = "显卡组件目录指向其他位置，请更改数据目录后重试。"
        elif isinstance(exc, BadZipFile):
            state["error"] = "无法解压显卡安装包，文件可能已损坏。"
        elif isinstance(exc, PermissionError):
            state["error"] = "无法写入显卡组件目录，请更改数据目录后重试。"
        elif isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
            state["error"] = "磁盘空间不足，请清理后重试。"
        else:
            state["error"] = "显卡组件未能完成安装，具体原因已记录在开发者日志。"
    finally:
        state["downloading"] = False
        state["speed_bytes_per_sec"] = 0
        state["speed_text"] = ""


def stop_prepare() -> dict:
    """停止当前准备下载，保留 partial 供下次续传。"""
    with _prepare_lock:
        if not _prepare["running"]:
            return {"ok": True, "not_running": True}
        _prepare["stop"] = True
        current = _prepare["current"]
    if current == "whisper":
        model_manager.cancel_download(_prepare["whisper_model_id"])
    elif current:
        entry = _prepare["states"].get(current)
        if entry:
            state = entry.get("state")
            if state is not None:
                state["downloading"] = False
                state["cancelled"] = True
                state["speed_bytes_per_sec"] = 0
                state["speed_text"] = "已停止"
            stop_event = entry.get("stop_event")
            if stop_event is not None:
                stop_event.set()
            process = entry.get("process")
            if current != model_registry.CUDA_KEY and process is not None and process.is_alive():
                process.terminate()
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=1)
    return {"ok": True, "stopping": True,
            "message": "已停止准备，已下载部分已保留"}


def _model_runtime_status(key: str, whisper_model_id: str | None) -> dict:
    """单个模型的状态行（供四模型状态通道）。"""
    entry = model_registry.get_entry(key, whisper_model_id)
    info = {
        "display_name": entry["display_name"],
        "size_bytes": entry["size_bytes"],
        "ready": model_registry.is_model_resolvable(key, whisper_model_id),
        "downloading": False, "progress": 0,
        "speed_text": "", "error": None,
    }
    if key == "whisper":
        mid = entry["whisper_model_id"]
        status = model_manager.get_model_status().get(mid, {})
        info.update({
            "downloading": status.get("downloading", False),
            "progress": status.get("progress", 0),
            "speed_text": status.get("speed_text", ""),
            "error": status.get("error"),
        })
    else:
        state = model_manager._download_state(_prepare["states"].get(key))
        if state:
            info.update({
                "downloading": state.get("downloading", False),
                "progress": state.get("progress", 0),
                "speed_text": state.get("speed_text", ""),
                "error": state.get("error"),
            })
    if info["ready"]:
        info["progress"] = 100
    return info


def get_prepare_status() -> dict:
    """四模型状态：整体进度、当前项、百分比、网速（㉔ 合同一进度通道）。"""
    prepare = _prepare.copy()
    queue = prepare["queue"]
    running = prepare["running"]
    whisper_model_id = ((prepare.get("whisper_model_id") if running else None)
                        or model_registry.current_whisper_model())
    models = {}
    for key in MODEL_ORDER:
        models[key] = _model_runtime_status(key, whisper_model_id)

    cuda = model_registry.cuda_component_status()
    key = model_registry.CUDA_KEY
    if cuda.get("available") or key in queue:
        download = model_manager._download_state(prepare["states"].get(key))
        size = download.get("total_bytes") or model_registry.CUDA_DOWNLOAD_ESTIMATE
        percent = 100 if cuda.get("ready") else download.get("progress", 0)
        models[key] = {
            "display_name": "NVIDIA 显卡加速组件",
            "ready": bool(cuda.get("ready")), "size_bytes": size,
            "progress": percent, "downloading": bool(download.get("downloading")),
            "speed_text": download.get("speed_text", ""), "error": download.get("error"),
        }
    # 进行中只统计这次排队的项目。只升级显卡时，总进度就是显卡进度。
    work = [models[k] for k in queue] if running else list(models.values())
    total_size = sum(info["size_bytes"] for info in work)
    done_percent_bytes = sum(info["size_bytes"] * info["progress"] for info in work)
    current = prepare["current"]
    current_info = models.get(current) if current else None
    return {
        "running": running,
        "cuda_queued": key in queue,
        "cuda_only": prepare.get("cuda_only", False),
        "current_item": current_info["display_name"] if current_info else "",
        "item_index": (prepare["index"] + 1) if running else 0,
        "total": len(queue),
        "percent": current_info["progress"] if current_info else 0,
        "speed_text": current_info["speed_text"] if current_info else "",
        "overall_percent": done_percent_bytes // total_size if total_size else 0,
        "unfixable": list(prepare["unfixable"]),
        "failures": list(prepare.get("failures", ())) if not running else [],
        "models": models,
        "repair": dict(_repair_state) if _repair_state else None,
    }


# ═══════════════════════════════════════════════════════════════════
# ⑥ /api/repair：文件级优先 + 整模型兜底
# ═══════════════════════════════════════════════════════════════════

def _plan_repair(target: str, whisper_model_id: str | None = None) -> dict:
    """定位坏文件并决定修复模式。同步执行（含全量 sha256，秒级~分钟级）。"""
    entry = model_registry.get_entry(target, whisper_model_id)
    target_dir = Path(entry["local_dir"])
    manifest = model_manifest.read_manifest(target_dir)
    if (manifest and model_manifest.manifest_paths_safe(manifest)
            and model_manifest.manifest_well_formed(manifest)):
        # P317/P318：manifest 路径不安全（../ 篡改）或缺字段（无 size/sha256）→
        # 不可信，落下面整模型兜底，不做文件级 unlink，也不会 KeyError 打断。
        # 文件级主方案：size 先行，size 对上再算 sha256
        bad = model_manifest.find_corrupt_files(target_dir, manifest)
        if not bad:
            return {"status": "already_ready", "entry": entry,
                    "mode": None, "bad_files": [], "download_size_bytes": 0}
        sizes = {f["path"]: f["size"] for f in manifest["files"]}
        return {"mode": "file", "entry": entry, "bad_files": bad,
                "download_size_bytes": sum(sizes[p] for p in bad)}
    # 兜底：manifest 缺失 / 旧 v1 无 files / 坏的是旧共享缓存（只读不删）
    # → 全量下到自管目录 + 写 manifest v2
    return {"mode": "full", "entry": entry, "bad_files": [],
            "download_size_bytes": entry["size_bytes"]}


def _write_manifest_for(entry: dict) -> None:
    if entry["model_key"] == "whisper":
        model_manager.write_ready_manifest(
            entry["whisper_model_id"], Path(entry["local_dir"]))
    else:
        model_registry.write_manifest_v2(
            entry["model_key"], model_dir=Path(entry["local_dir"]))


def _execute_repair(plan: dict, state: dict | None = None) -> None:
    """修复线程体。文件级失败自动转整模型兜底。"""
    if state is None:
        state = _repair_state
    entry = plan["entry"]
    target = Path(entry["local_dir"])
    state.update({"repairing": True, "target": entry["model_key"],
                  "mode": plan["mode"], "ready": False, "error": None,
                  "fallback": False})
    try:
        if plan["mode"] == "file":
            manifest = model_manifest.read_manifest(target)
            # 必须先删坏文件：实测同尺寸坏文件 SDK 会跳过不重下（㉗ SDK 行为 2）
            # P317：safe_member 保证只删模型目录内的文件
            for rel in plan["bad_files"]:
                path = model_manifest.safe_member(target, rel)
                if path.exists():
                    path.unlink()
            _snapshot_download(entry["repo"], target,
                               allow_patterns=list(plan["bad_files"]),
                               state=state,
                               expected_bytes=plan["download_size_bytes"])
            # 必须复验：allow_patterns 写错文件名 SDK 静默 0 文件（㉗ SDK 行为 3）
            still_bad = model_manifest.find_corrupt_files(
                target, manifest, only=plan["bad_files"])
            if not still_bad:
                # 收口点②：先备好 ready/error，最后一步才翻 repairing:False，
                # 堵住 start_prepare 在中间窗口看到"没在修复"就清状态的缝隙。
                state["ready"] = True
                state["error"] = None
                user_log.info("%s修复完成。", entry["display_name"])
                state["repairing"] = False
                return
            _log.warning("文件级修复复验仍坏 %s，转整模型兜底", still_bad)
            state["fallback"] = True
            # 问题1：回调只在新百分比更大时更新（model_manager 进度只增不减），
            # 文件级已把进度推到高位，不归零则兜底的低百分比永远盖不过它，横幅卡死。
            state["progress"] = 0
            state["downloaded_bytes"] = 0
            state["speed_bytes_per_sec"] = 0
            state["speed_text"] = "等待网络"
        # 整模型兜底：删自管目录（若有）→ 全量重下 → 写 manifest v2
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        _snapshot_download(entry["repo"], target, state=state,
                           expected_bytes=entry["size_bytes"])
        _write_manifest_for(entry)
        ready = model_registry.is_model_ready(
            entry["model_key"], entry.get("whisper_model_id"))
        # 收口点②：先备 ready/error，最后翻 repairing:False。
        state["ready"] = ready
        state["error"] = (None if ready
                          else "修复后的模型文件仍不完整，请重试。")
        if ready:
            user_log.info("%s修复完成。", entry["display_name"])
        else:
            user_log.warning("%s修复失败：%s", entry["display_name"], state["error"])
        state["repairing"] = False
    except Exception as e:
        _log.exception("修复失败 %s", entry["model_key"])
        # 收口点②：先备 error，最后翻 repairing:False。
        state["ready"] = False
        state["error"] = model_manager._friendly_error(str(e))
        user_log.warning("%s修复失败：%s", entry["display_name"], state["error"])
        state["repairing"] = False


def repair_model(target: str | None = None,
                 whisper_model_id: str | None = None) -> dict:
    """POST /api/repair。前端显式传 target；缺省仅当坏项唯一才执行（㉕）。"""
    if target is not None and target not in MODEL_ORDER:
        return {"error": f"未知模型：{target}"}

    # P318：查互斥 + 占位在同一把锁内完成，占位先于 _plan_repair 的慢 sha256，
    # 否则慢校验期间第二个请求会穿过闸门并发写同目录。
    with _MODEL_OP_LOCK:
        if _prepare["running"] or _repair_state.get("repairing"):
            return {"error": "正在下载/修复中，请等当前操作完成"}

        if target is None:
            broken = [k for k in MODEL_ORDER
                      if not model_registry.is_model_resolvable(k, whisper_model_id)]
            if not broken:
                return {"status": "already_ready"}
            if len(broken) > 1:
                candidates = []
                for key in broken:
                    entry = model_registry.get_entry(key, whisper_model_id)
                    candidates.append({
                        "model_key": key,
                        "display_name": entry["display_name"],
                        "reason": "缺失或损坏",
                        "download_size_bytes": entry["size_bytes"],
                    })
                return {"status": "ambiguous", "candidates": candidates}
            target = broken[0]

        _repair_state.clear()
        _prepare["failures"] = []
        _repair_state.update({"repairing": True, "target": target, "mode": None})

    # 锁外跑慢校验；此时 repairing 已置位，任何新请求都会被上面的闸门挡住。
    # P318：慢校验或起线程若抛异常，必须清 _repair_state，否则占位永久卡 repairing，
    # 后续 prepare/repair 被永久拒绝。
    try:
        plan = _plan_repair(target, whisper_model_id)
        if plan.get("status") == "already_ready":
            _repair_state.clear()
            return {"status": "already_ready", "target": target,
                    "download_size_bytes": 0}
        _repair_state["mode"] = plan["mode"]
        user_log.info("开始修复%s。", plan["entry"]["display_name"])
        _start_thread(_execute_repair, plan, _repair_state)
    except Exception as e:
        _log.exception("修复启动失败 %s", target)
        _repair_state.clear()
        return {"error": model_manager._friendly_error(str(e))}
    return {"target": target,
            "download_size_bytes": plan["download_size_bytes"],
            "job_id": f"repair-{target}", "mode": plan["mode"]}
