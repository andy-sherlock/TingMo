"""按灯串行准备、全项智能修复，以及旧版的单模型维护接口。"""
from __future__ import annotations

from contextlib import contextmanager
import errno
import glob
import json
import logging
import os
import stat
import subprocess
import sys
import multiprocessing
import shutil
import threading
import time
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from backend import env_check, model_manager, model_manifest, model_registry, runtime_paths
from backend.core.safe_archive import write_json_archive
from backend.global_logs import download_log_queue, run_logged_download, user_log

_log = logging.getLogger("prepare_manager")

MODEL_ORDER = model_registry.MODEL_KEYS
_CUDA = model_registry.CUDA_KEY
_LAMPS = {
    "whisper": ("speech_recognition", "语音识别"),
    "qwen_asr": ("recognition_enhancement", "识别增强"),
    "qwen_fa": ("recognition_enhancement", "识别增强"),
    "sensevoice": ("sound_classification", "声音分类"),
    "ffmpeg": ("video_processing", "视频处理"),
    _CUDA: ("gpu_acceleration", "显卡组件"),
}
_REASONS = {
    "missing": ("缺少所需文件", "请修复以补齐缺少的文件。"),
    "corrupted": ("文件完整性核对未通过", "请修复以补齐正确的文件。"),
    "network": ("未能完成网络连接", "请检查网络或下载源，恢复后再修复。"),
    "disk_space": ("可用磁盘空间不足", "请腾出该目录所在磁盘的空间后再修复。"),
    "runtime_error": ("读取或运行检查未通过", "请检查目录权限和运行组件，再重试。"),
}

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


def _rounds(keys):
    return list(dict.fromkeys(_LAMPS[key][0] for key in keys))


def _new_activity(operation, keys=()):
    rounds = _rounds(keys)
    return dict(operation=operation, phase="idle", rounds=rounds, events=[], issues=[],
                queued_items=list(keys), completed_items=[], video_ready=None,
                model_dir=str(model_registry.MODELS_ROOT or runtime_paths.data_root() / "models"),
                cuda_dir=str(model_registry.cuda_runtime_roots()[0]), required_ready=None,
                can_accept_current_state=False, using_cpu=False, lamp_id=None, lamp_name=None,
                item_key=None, target_dir=None, round_index=0, round_total=len(rounds),
                reason_code=None)


def _transition(activity, phase, key=None, *, reason=None, target_dir=None):
    lamp, name = _LAMPS.get(key, (None, None))
    rounds = activity["rounds"]
    if target_dir is None and key in MODEL_ORDER:
        target_dir = model_registry.get_entry(key, _prepare.get("whisper_model_id"))["local_dir"]
    elif target_dir is None and key == _CUDA:
        target_dir = Path(activity["cuda_dir"]) / model_registry.CUDA_TAG
    event = dict(phase=phase, item_key=key, lamp_id=lamp, lamp_name=name, reason_code=reason,
                 round_index=rounds.index(lamp) + 1 if lamp in rounds else 0, round_total=len(rounds),
                 target_dir=str(target_dir) if target_dir is not None else None,
                 model_dir=activity["model_dir"], cuda_dir=activity["cuda_dir"])
    # 每次发布一个完整快照。轮询即使跨过了一项，也能读回该项的灯、轮次和位置。
    activity.update(**event, events=[*activity["events"], event])


def _failure(key, reason, *, suggestion=None):
    lamp, name = _LAMPS[key]
    description, default = _REASONS[reason]
    if key == "ffmpeg":
        default = "请检查随听墨安装的视频处理组件，必要时修复听墨安装。"
    return dict(key=key, lamp_id=lamp, lamp_name=name, reason_code=reason,
                message=f"{name}：{description}。", suggestion=suggestion or default)


def _runtime_problem(info, files_ready):
    if info.get("reason_code") in _REASONS:
        return info["reason_code"]
    if (info.get("error") or info.get("runtime_error") or info.get("installed_pkg") is False
            or (files_ready and (not env_check._entry_ok(info) or info.get("runtime_ready") is False))):
        return "runtime_error"
    return None


def _environment_failures(selected, environment, cuda, *, verify_video=True):
    failures = {}
    for key in MODEL_ORDER:
        info = environment.get("qwen_aligner" if key == "qwen_fa" else key, {})
        files_ready = model_registry.is_model_resolvable(key, selected)
        reason = _runtime_problem(info, files_ready)
        if not reason and files_ready:
            try:
                entry = model_registry.get_entry(key, selected)
                directory = Path(model_registry.resolve_model_path(key, selected))
                # 旧共享 Whisper 缓存本来就没有听墨清单；自管目录须有入口文件及权重。
                manifest = model_manifest.read_manifest(directory, strict=True)
                if manifest is None and directory == entry["local_dir"]:
                    reason = "missing"
                elif manifest is not None and not _inventory_matches_model(entry, manifest):
                    reason = "corrupted"
            except (OSError, ValueError, RuntimeError) as exc:
                failures[key] = _repair_failure(key, exc)
                continue
        if reason or not files_ready:
            failures[key] = _failure(key, reason or "missing")
    video = environment.get("ffmpeg", {})
    video_problem = env_check.verify_bundled_video_files() if verify_video else None
    if video_problem:
        failures["ffmpeg"] = _failure("ffmpeg", video_problem)
    elif not video.get("installed"):
        failures["ffmpeg"] = _failure("ffmpeg", video.get("reason_code") or "missing")
    if cuda.get("available") and not cuda.get("ready"):
        code = "missing" if cuda.get("status") in ("not_checked", "not_installed", None) else "runtime_error"
        failures[_CUDA] = _failure(_CUDA, code)
    return failures


def _finish_activity(activity, failures, *, checked=True):
    required_ready = checked and not any(key != _CUDA for key in failures)
    acceptable = required_ready and _CUDA in failures and activity["operation"] == "repair"
    if acceptable:
        failures[_CUDA]["suggestion"] += "仍可使用处理器（CPU）听写，速度可能较慢。"
    issues = [failures[key] for key in _LAMPS if key in failures]
    locations = {e["item_key"]: e["target_dir"] for e in activity["events"] if e["target_dir"]}
    for issue in issues:
        issue["target_dir"] = locations.get(issue["key"])
    _prepare["failures"] = issues
    activity.update(issues=issues, video_ready=("ffmpeg" not in failures) if checked else None,
                    required_ready=required_ready, can_accept_current_state=acceptable)
    first = issues[0]["key"] if issues else None
    _transition(activity, "failed" if failures else "ready", first,
                reason=failures[first]["reason_code"] if first else None, target_dir=locations.get(first))


def start_model_download_if_idle(model_id: str) -> dict:
    """单模型下载入口，与整轮准备、修复共用互斥检查。"""
    with _MODEL_OP_LOCK:
        if _prepare["running"] or _repair_state.get("repairing"):
            return {"error": "请等当前准备或修复完成后再下载模型。"}
        return model_manager.start_download(model_id)


def delete_model_if_idle(model_id: str) -> dict:
    """delete 的检查+删除必须和 prepare/repair 启动共用同一把锁。"""
    with _MODEL_OP_LOCK:
        if _prepare["running"] or _repair_state.get("repairing"):
            return {"error": "正在准备或修复模型，请等操作完成后再删除模型"}
        return model_manager.delete_model(model_id)


def _snapshot_download(repo: str, target: Path, allow_patterns=None,
                       state: dict | None = None, expected_bytes: int | None = 0,
                       stop_event=None):
    """ModelScope snapshot_download 的统一入口（测试在此打桩）。"""
    os.environ["INTRA_CLOUD_ACCELERATION"] = "false"
    snapshot_download = model_manager.modelscope_snapshot_download

    kwargs = {}
    if state is not None:
        callback = model_manager._make_progress_callback(
            state, expected_bytes, stop_event)
        kwargs["progress_callbacks"] = [callback]
    if allow_patterns:
        # SDK 会按子目录缩窄远端清单。根文件和子目录文件分别请求，共用一份进度回调。
        for nested in (False, True):
            names = [glob.escape(name) for name in allow_patterns if ("/" in name) == nested]
            if names:
                snapshot_download(model_id=repo, local_dir=str(target), allow_patterns=names, **kwargs)
    else:
        snapshot_download(model_id=repo, local_dir=str(target), **kwargs)
    return getattr(callback, "completed_files", ()) if state is not None else ()


# ═══════════════════════════════════════════════════════════════════
# ⑤ /api/prepare
# ═══════════════════════════════════════════════════════════════════

def assess_environment(whisper_model_id: str | None = None) -> dict:
    """结构检查，不读整份模型。显卡仅在本机适用时进入队列。"""
    missing, ready = [], []
    for key in MODEL_ORDER:
        if model_registry.is_model_resolvable(key, whisper_model_id):
            ready.append(key)
        else:
            missing.append(key)
    cuda = model_registry.cuda_component_status()
    if cuda.get("available"):
        (ready if cuda["ready"] else missing).append(_CUDA)
    unfixable = []
    if not env_check.check_ffmpeg().get("installed"):
        unfixable.append({"key": "ffmpeg",
                          "reason": "缺少视频处理组件 ffmpeg，需要安装"})
    if not env_check.check_ytdlp().get("ready"):
        unfixable.append({"key": "ytdlp",
                          "reason": "缺少在线视频下载组件 yt-dlp，需要安装"})
    return {"missing": missing, "ready": ready, "unfixable": unfixable}


def get_prepare_action(environment: dict, whisper_model_id: str | None = None) -> str | None:
    """用已有开机自检选择横幅动作。返回 prepare、repair 或 None，全程不哈希模型。"""
    selected = whisper_model_id or model_registry.current_whisper_model()
    activity = _prepare.get("activity") or {}
    if _prepare["running"] or _repair_state.get("repairing"):
        return None
    if activity.get("phase") in ("failed", "stopped") and (
            selected == _prepare.get("whisper_model_id")
            or any(issue["key"] != "whisper" for issue in activity.get("issues", ()))):
        return "repair"
    if not environment.get("ffmpeg", {}).get("installed"):
        return "repair"
    missing = []
    for key in MODEL_ORDER:
        info = environment.get("qwen_aligner" if key == "qwen_fa" else key, {})
        ready = bool(info.get("model_ready"))
        if key == "whisper" and isinstance(info.get("models"), list):
            ready = selected in info["models"]
            if ready and info.get("model_ready") is False:
                info = {**info, "ready": bool(info.get("installed_pkg") and info.get("runtime_ready"))}
        if _runtime_problem(info, ready):
            return "repair"
        if not ready:
            missing.append(key)
    cuda = environment.get("cuda_component")
    if cuda is None:
        cuda = model_registry.cuda_component_status()
    pending_gpu = cuda.get("available") and not cuda.get("ready") and not activity.get("using_cpu")
    if not missing and not pending_gpu:
        return None
    if pending_gpu and cuda.get("status") not in ("not_checked", "not_installed", None):
        return "repair"
    previous = environment.get("model_repair") or model_registry.model_repair_status(environment, selected)
    if previous["has_downloads"] or any(
            model_manifest.has_download_fragments(model_registry.get_entry(k, selected)["local_dir"])
            for k in missing):
        return "repair"
    return "prepare"


def start_prepare(whisper_model_id: str | None = None, *, cuda_only=False) -> dict:
    """检测四模型，缺哪个下哪个。幂等：进行中时重复调用不重复入队。"""
    if whisper_model_id is not None and (
        not isinstance(whisper_model_id, str) or whisper_model_id not in model_manager.MODELS
    ):
        return {"error": "所选语音识别模型不可用，请重新选择。"}
    with _MODEL_OP_LOCK:
        if _repair_state.get("repairing"):
            return {"error": "正在修复模型，请等修复完成后再准备"}
        if _prepare["running"]:
            return {"queued": list(_prepare["queue"][_prepare["index"]:]),
                    "rounds": _rounds(_prepare["queue"]), "already_ready": list(_prepare.get("already_ready", ())),
                    "unfixable": list(_prepare["unfixable"]), "running": True}
        if model_manager.downloads_in_progress():
            return {"error": "请等当前模型下载完成后再准备。"}
        # 问题2：上一轮修复已结束（repairing=False）但 error/状态残留，清掉，否则本轮
        # 准备结束时前端会误弹"修复失败"。收口点②保证 repair 线程若还在跑则 repairing
        # 一定为 True（原子落态最后一步才翻），故此处清空不会丢正在进行的修复状态。
        if _repair_state and not _repair_state.get("repairing"):
            _repair_state.clear()
        if cuda_only:
            assessment = {"missing": [], "ready": [], "unfixable": []}
            cuda = model_registry.cuda_component_status()
            if cuda.get("available"):
                assessment["ready" if cuda["ready"] else "missing"].append(model_registry.CUDA_KEY)
        else:
            assessment = assess_environment(whisper_model_id)
        activity = _new_activity("prepare", assessment["missing"])
        if not cuda_only:
            activity["video_ready"] = not any(u["key"] == "ffmpeg" for u in assessment["unfixable"])
        _prepare.update({
            "running": True, "stop": False, "activity": activity,
            "already_ready": assessment["ready"],
            "queue": list(assessment["missing"]), "index": 0,
            "current": None, "states": {},
            "unfixable": assessment["unfixable"], "failures": [], "cuda_only": cuda_only,
            "whisper_model_id":
                whisper_model_id or model_registry.current_whisper_model(),
        })
        _transition(activity, "checking")
        running = bool(assessment["missing"])
    if running:
        try:
            _start_thread(_run_prepare)
        except RuntimeError:
            _log.exception("无法启动准备线程")
            with _MODEL_OP_LOCK:
                _finish_activity(activity, {"whisper": _failure("whisper", "runtime_error")}, checked=False)
                _prepare["running"] = False
            user_log.warning("运行环境准备未能启动，请重试。")
            return {"error": "无法启动准备操作，请重试。"}
    else:
        _run_prepare()
    return {"queued": assessment["missing"], "rounds": activity["rounds"],
            "already_ready": assessment["ready"],
            "unfixable": assessment["unfixable"], "running": running}


def _run_prepare() -> None:
    """同一轮的两份识别增强文件也串行。完成后另做一次必需项运行检查。"""
    operation = "显卡组件安装" if _prepare["cuda_only"] else "一键准备"
    activity = _prepare.get("activity") or _new_activity("prepare", _prepare["queue"])
    _prepare["activity"] = activity
    failures = {}
    cuda_failures = []
    user_log.info("%s已开始", operation)
    try:
        for i, key in enumerate(_prepare["queue"]):
            if _prepare["stop"]:
                break
            _prepare["index"] = i
            _prepare["current"] = key
            _transition(activity, "preparing", key, reason="missing")
            state = {}
            try:
                error = _download_one(key)
                state = model_manager._download_state(_prepare["states"].get(key))
                error = error or state.get("error")
                cancelled = state.get("cancelled")
                progress = state.get("progress")
                reason = state.get("reason_code") or _download_error_reason(error)
            except Exception as exc:
                _log.exception("一键准备未能完成 %s", key)
                error = "未能完成安装，请重试。"
                cancelled = _prepare["stop"]
                progress = 0
                reason = env_check.failure_reason(exc)
            if error and not cancelled:
                if key == model_registry.CUDA_KEY:
                    name = "显卡组件安装"
                elif key == "whisper":
                    name = "语音识别模型准备"
                else:
                    name = model_registry.get_entry(key)["display_name"] + "准备"
                message = f"{name}失败：{error}"
                failures[key] = _failure(key, reason)
                _log.warning("%s", message)
                if _prepare["cuda_only"]:
                    # 旧显卡安装入口只消费本项结果；完整核对另见 issues。
                    if state.get("reason_code"):
                        message = failures[key]["message"] + failures[key]["suggestion"]
                    cuda_failures.append({"key": key, "message": message})
                    user_log.warning("%s", message)
                else:
                    user_log.warning("%s%s", failures[key]["message"], failures[key]["suggestion"])
            elif not cancelled:
                activity["completed_items"] = [*activity["completed_items"], key]
                if key == model_registry.CUDA_KEY and progress == 100:
                    user_log.info("显卡组件安装完成，等待后台重启启用。")
        if not _prepare["stop"]:
            _transition(activity, "verifying")
            final = _environment_failures(_prepare.get("whisper_model_id"), env_check.check_all(),
                                          model_registry.cuda_component_status())
            final.update(failures)
            _finish_activity(activity, final)
    except Exception:
        _log.exception("准备结束核对失败")
        failures.setdefault("whisper", _failure("whisper", "runtime_error"))
        _finish_activity(activity, failures, checked=False)
    finally:
        with _MODEL_OP_LOCK:
            if _prepare["cuda_only"]:
                _prepare["failures"] = cuda_failures
            if _prepare["stop"]:
                _transition(activity, "stopped")
                user_log.info("%s已停止，已下载部分已保留。", operation)
            elif not _prepare["failures"] and not _prepare["cuda_only"]:
                user_log.info("一键准备完成。")
            _prepare["current"] = None
            _prepare["running"] = False


def _download_error_reason(error):
    # 旧 Whisper 下载子进程只回传用户文案；不能把「请检查网络」当作确诊网络故障。
    text = str(error or "")
    if "空间不足" in text:
        return "disk_space"
    if any(term in text for term in ("无法连接", "代理连接失败", "下载超时")):
        return "network"
    if any(term in text for term in ("不完整", "损坏", "完整性校验失败")):
        return "corrupted"
    return "runtime_error"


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
    os.environ["INTRA_CLOUD_ACCELERATION"] = "false"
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
        model_registry.cuda_installation_verified = (
            process.exitcode == 0 and state.get("cuda_phase") == "complete"
        )
    return None


def _download_registry_model(model_key: str, state: dict,
                             stop_event=None) -> None:
    """子进程：下载一个注册表模型到自管目录，成功后写 manifest v2。"""
    entry = model_registry.get_entry(model_key)
    target = Path(entry["local_dir"])
    try:
        files = _download_files(entry, state, stop_event=stop_event)
        if stop_event is not None and stop_event.is_set():
            raise model_manager.DownloadStopped("用户已停止下载")
        if not (target / entry["probe_file"]).is_file():
            raise RuntimeError("模型文件不完整：缺少关键文件")
        model_registry.write_manifest_v2(model_key, model_dir=target, files=files)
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
        state["reason_code"] = _exception_reason(e)


class _CudaInstallError(ValueError):
    """可直接显示给用户的显卡组件安装错误。"""


def _exception_reason(exc):
    if isinstance(exc, (model_manifest.IntegrityError, BadZipFile)):
        return "corrupted"
    reason = env_check.failure_reason(exc)
    if reason == "runtime_error" and isinstance(exc, (_CudaInstallError, RuntimeError)):
        return _download_error_reason(exc)
    return reason


def _cuda_wheel_members(archive):
    from backend.desktop_entry import is_cuda_wheel_package

    for member in archive.infolist():
        parts = _cuda_entry_parts(member.filename)
        if stat.S_ISLNK(member.external_attr >> 16):
            raise _CudaInstallError("显卡安装包里有不安全的文件路径。")
        if is_cuda_wheel_package(parts[0]):
            yield member


def _cuda_entry_parts(name):
    parts = name.rstrip("/").split("/")
    if any(not part or part.rstrip(" .") != part for part in parts) or "\\" in name or ":" in name:
        raise _CudaInstallError("显卡安装包里有不安全的文件路径。")
    return parts


def _cuda_extraction_progress(state, members):
    """小文件消耗创建时间，大文件消耗写入时间。跨进程最多每 100ms 或每 1% 更新一次。"""
    total = sum(item.file_size for item in members)
    count = len(members)
    size = done = partial = last = 0
    reported = time.monotonic()

    def advance(written=0, *, finished=False):
        nonlocal size, done, partial, last, reported
        size += written
        done += int(finished)
        partial = 0 if finished else partial + written
        # 当前文件也按已写比例折算，只有一个大文件时不会在收尾跳过四分之一。
        fraction = (done + (partial / members[done].file_size if partial else 0)) / count
        if total:
            fraction = 0.25 * fraction + 0.75 * size / total
        percent = 100 if done == count else min(99.9, int(fraction * 1000) / 10)
        now = time.monotonic()
        if percent > last and (percent == 100 or percent - last >= 1 or now - reported >= 0.1):
            state["progress"] = last = percent
            reported = now

    return advance


def _extract_cuda_wheel(wheel: Path, packages: Path, stop_event, state=None, *, files=None) -> list:
    if state is None:
        state = {}
    state.update(cuda_phase="extract", progress=0, speed_text="正在解压显卡提速组件")
    if files is None:
        files = []
    track = runtime_paths.installed_data_dir() is not None
    with ZipFile(wheel) as archive:
        members = list(_cuda_wheel_members(archive))
        if shutil.disk_usage(packages).free < sum(m.file_size for m in members):
            raise OSError(errno.ENOSPC, "磁盘空间不足，无法解压显卡安装包。")
        advance = _cuda_extraction_progress(state, [m for m in members if not m.is_dir()])
        prepared = set()
        for member in members:
            _check_cuda_stop(stop_event)
            path = packages / member.filename
            parent = path if member.is_dir() else path.parent
            if track:
                _cuda_path_stat(parent, directory=True)
            if parent not in prepared:
                runtime_paths.ensure_private_directory(parent)
                prepared.add(parent)
            if member.is_dir():
                continue
            created = None
            complete = False
            try:
                with archive.open(member) as source, path.open("xb") as output:
                    if track:
                        created = os.fstat(output.fileno())
                    while chunk := source.read(1024 * 1024):
                        _check_cuda_stop(stop_event)
                        advance(output.write(chunk))
                complete = True
            finally:
                # ZipFile 读到结尾已经校验 CRC，不再逐个计算 SHA-256。中断只登记已写出的部分。
                if created is not None:
                    receipt = runtime_paths.cuda_member_receipt(path, member.CRC if complete else None)
                    if (created.st_dev, created.st_ino) != (receipt["device"], receipt["file_id"]):
                        raise model_manifest.ProtectedFileError(path)
                    files.append(receipt)
            advance(finished=True)
    return files


def _cuda_path_stat(path: Path, *, directory=False):
    try:
        info = runtime_paths.direct_path_stat(path)
    except FileNotFoundError:
        return None
    except ValueError as exc:
        if runtime_paths.installed_data_dir() is not None:
            raise model_manifest.ProtectedFileError(path) from exc
        raise _CudaInstallError("显卡组件安装位置含有指向别处的链接，请更改保存位置后重试。") from exc
    expected_type = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected_type(info.st_mode):
        raise _CudaInstallError("显卡组件安装位置已有其他文件，请更改保存位置后重试。")
    return info


def _managed_cuda_entries(folder: Path, tag: str, folder_info):
    from backend.desktop_entry import _cuda_package_entries, _read_cuda_manifest

    entries = [(folder, folder_info)]
    children = list(folder.iterdir())
    if not children:
        return entries
    manifest_path = folder / "manifest.json"
    packages = folder / "site-packages"
    try:
        _read_cuda_manifest(folder, tag)
        # 清单最后删除，遇到占用时仍保留安装归属记录。
        entries.append((manifest_path, manifest_path.lstat()))
        if any(path.name not in {"manifest.json", "site-packages"} for path in children):
            raise ValueError("显卡组件目录包含其他文件")
        if packages not in children:
            return entries
        entries.append((packages, _cuda_path_stat(packages, directory=True)))
        # site-packages 由安装器管理，Windows 在里面生成的普通文件可随包清理。
        entries.extend(_cuda_package_entries(packages))
    except (FileNotFoundError, ValueError, RecursionError) as exc:
        raise _CudaInstallError("显卡组件安装位置已有其他文件，请更改保存位置后重试。") from exc
    return entries


_CUDA_SHARING_ERRORS = {32, 33}  # ERROR_SHARING_VIOLATION / ERROR_LOCK_VIOLATION


def _cuda_access_error(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {5, *_CUDA_SHARING_ERRORS}


def _remove_recorded_cuda_pack(folder: Path, tag: str) -> None:
    """安装版只从本人私有、完整未改的安装清单取成员，再复核实际内容。"""
    from backend.desktop_entry import _read_cuda_manifest

    manifest = folder / "manifest.json"
    runtime_paths.check_installed_directory(folder)
    model_manifest.checked_file(manifest)
    _read_cuda_manifest(folder, tag)
    records = runtime_paths.runtime_file_receipts(manifest)
    entries = [(folder, folder.lstat())]
    for name in records:
        path = Path(name)
        if str(path) != name:
            raise model_manifest.ProtectedFileError(manifest)
        info = _cuda_path_stat(path)
        if info is not None:
            entries.append((path, info))
    _check_cuda_pack_handles(entries)
    removed = []
    protected = None
    for path, _ in entries[1:]:
        try:
            model_manifest.checked_file(path, records[str(path)])
        except model_manifest.ProtectedFileError:
            protected = path
            continue
        path.unlink()
        removed.append(path)
    packages = folder / "site-packages"
    model_manifest.prune_empty(packages, removed)
    if _cuda_path_stat(packages, directory=True) and not any(packages.iterdir()):
        runtime_paths.check_installed_directory(packages)
        packages.rmdir()
    other = next((path for path in folder.iterdir() if path != manifest), None)
    if other or protected:
        raise model_manifest.ProtectedFileError(protected or other)
    model_manifest.checked_file(manifest)
    manifest.unlink()
    folder.rmdir()


def _remove_cuda_pack(folder: Path, tag: str) -> None:
    if (folder.parent not in model_registry.cuda_runtime_roots()
            or not model_registry._CUDA_TAG_PATTERN.fullmatch(tag)
            or folder.name not in {tag, ".installing-" + tag}):
        raise _CudaInstallError("显卡组件安装位置或版本标签不正确，无法清理。")
    entries = None
    for delay in (0.05, 0.15, 0.35, None):
        try:
            if entries is None:
                folder_info = _cuda_path_stat(folder, directory=True)
                if folder_info is None:
                    return
                if runtime_paths.installed_data_dir() is not None:
                    _remove_recorded_cuda_pack(folder, tag)
                    return
                entries = _managed_cuda_entries(folder, tag, folder_info)
            _check_cuda_pack_handles(entries)
            while entries:
                path, info = entries[-1]
                directory = stat.S_ISDIR(info.st_mode)
                current = _cuda_path_stat(path, directory=directory)
                if current is not None:
                    if not os.path.samestat(current, info):
                        raise _CudaInstallError("显卡组件安装位置已变化，请重试。")
                    if not current.st_mode & stat.S_IWRITE:
                        path.chmod(current.st_mode | stat.S_IWRITE)
                    path.rmdir() if directory else path.unlink()
                entries.pop()
            return
        except OSError as exc:
            code = getattr(exc, "winerror", None)
            if delay is None or not (code in _CUDA_SHARING_ERRORS
                                     or code is None and isinstance(exc, PermissionError)):
                raise
            time.sleep(delay)


def _clean_old_cuda_packs(compat_tag: str) -> None:
    """只清理有听墨安装记录且未被占用的旧扩展。"""
    for old in model_registry.old_cuda_packs(compat_tag, include_staging=True):
        try:
            _remove_cuda_pack(old, old.name.removeprefix(".installing-"))
        except (OSError, ValueError) as exc:
            message = _cuda_install_error_message(exc, root=old.parent)
            _log.warning("保留旧显卡包 %s：%s", old.name, message)
            if runtime_paths.installed_data_dir() is not None:
                user_log.warning("旧显卡组件有文件未清理，已保留在 %s。%s", old, message)


def _check_cuda_pack_handles(entries) -> None:
    if sys.platform != "win32":
        return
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
    for file, info in entries:
        if not stat.S_ISREG(info.st_mode) or file.suffix.lower() not in {".dll", ".pyd"}:
            continue
        handle = open_file(str(file), 0x10000, 0, None, 3, 0x80, None)
        if handle == invalid:
            code = ctypes.get_last_error()
            if code in {2, 3}:  # 文件已不存在
                continue
            error = OSError(errno.EACCES if code == 5 else errno.EBUSY,
                            "无法取得显卡组件文件的删除权限", str(file))
            error.winerror = code
            raise error
        close(handle)


def _check_cuda_stop(stop_event) -> None:
    if stop_event is not None and stop_event.is_set():
        raise model_manager.DownloadStopped("用户已停止下载")


def _download_cuda_manifest(path: Path, tag: str, stop_event) -> None:
    os.environ["INTRA_CLOUD_ACCELERATION"] = "false"
    from modelscope.hub.errors import FileDownloadError, NotExistError
    from modelscope.hub.file_download import model_file_download

    # ModelScope 1.37.1 会从混合的 allow_patterns 提取 Root=wheels，
    # 把根目录清单排除在列表外。单文件接口按仓库相对路径精确查找。
    try:
        downloaded = model_file_download(model_id=model_registry.CUDA_REPO, file_path=path.name,
                                         local_dir=str(path.parent))
    except NotExistError as exc:
        raise _CudaInstallError("下载源缺少安装信息，请反馈此问题。") from exc
    except Exception as exc:
        if isinstance(exc, OSError) and (_cuda_access_error(exc) or exc.errno == errno.ENOSPC):
            raise
        if isinstance(exc, FileDownloadError) and "hash validation failed" in str(exc).lower():
            raise _CudaInstallError("显卡组件的安装信息校验没通过，请重试。") from exc
        raise _CudaInstallError(f"无法读取显卡组件的安装信息。{model_manager._friendly_error(str(exc))}") from exc
    _cuda_path_stat(path)
    if runtime_paths.installed_data_dir() is not None:
        if not downloaded or Path(downloaded) != path or not runtime_paths.record_managed_file(path):
            raise model_manifest.ProtectedFileError(path)
    _check_cuda_stop(stop_event)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise _CudaInstallError("没能保存显卡组件的安装信息，请重试。") from exc
    except (ValueError, RecursionError) as exc:
        # 防止 SDK 在下次重试时又命中本地的坏清单。
        try:
            if runtime_paths.installed_data_dir() is not None:
                model_manifest.checked_file(path)
            path.unlink(missing_ok=True)
        except OSError:
            _log.warning("无法移除下载缓存中的坏清单", exc_info=True)
        raise _CudaInstallError("下载源的显卡安装信息有误，请重试。") from exc
    if not isinstance(manifest, dict) or manifest.get("compatibility_tag") != tag:
        raise _CudaInstallError("下载源的显卡安装包与当前版本的听墨不匹配。")


@contextmanager
def _timed_cuda_step(step):
    started = time.monotonic()
    try:
        yield
    finally:
        _log.debug("显卡组件%s耗时 %.2f 秒", step, time.monotonic() - started)


def _get_cuda_wheel(download: Path, tag: str, state: dict, stop_event) -> Path:
    registry = model_registry
    wheel = download / "wheels" / registry.CUDA_WHEEL
    state.update(cuda_phase="verify", progress=0, speed_text="正在检查本地显卡安装包")
    with _timed_cuda_step("本地指纹检查"):
        for path in (download.parent, download, wheel.parent):
            _cuda_path_stat(path, directory=True)
        _cuda_path_stat(wheel)
        if wheel.is_file():
            digest = model_manifest.sha256_file(wheel)
            _check_cuda_stop(stop_event)
            if digest == registry.CUDA_WHEEL_SHA256:
                state.update(cuda_phase="reuse", cuda_reused_wheel=True,
                             speed_text="已找到之前下载好的安装包，跳过下载")
                return wheel
            # 只移除这份坏包，保留 SDK 的断点下载缓存。
            if runtime_paths.installed_data_dir() is not None:
                model_manifest.checked_file(wheel)
            wheel.unlink()

    _check_cuda_stop(stop_event)
    if not model_manager._has_enough_disk_space(download, registry.CUDA_DOWNLOAD_ESTIMATE):
        raise OSError(errno.ENOSPC, "显卡安装包保存位置空间不足")
    remote_manifest = download / "manifest.json"
    _cuda_path_stat(remote_manifest)
    if runtime_paths.installed_data_dir() is not None:
        model_manifest.begin_download(download, state)
        state["_started_files"] = ["manifest.json"]
    else:
        runtime_paths.ensure_private_directory(download)
    state.update(cuda_phase="manifest", speed_text="正在读取显卡组件的安装信息")
    with _timed_cuda_step("读取清单"):
        _download_cuda_manifest(remote_manifest, tag, stop_event)
    state.update(cuda_phase="download", progress=0, speed_text="等待网络")
    with _timed_cuda_step("下载安装包"):
        try:
            completed = _snapshot_download(registry.CUDA_REPO, download,
                                           allow_patterns=[f"wheels/{registry.CUDA_WHEEL}"],
                                           state=state, expected_bytes=None, stop_event=stop_event)
            if state.get("_download_folder") and completed:
                state["_completed_files"] = list(completed)
        except model_manager.DownloadStopped:
            raise
        except Exception as exc:
            _check_cuda_stop(stop_event)
            if isinstance(exc, OSError) and (_cuda_access_error(exc) or exc.errno == errno.ENOSPC):
                raise
            if "hash validation failed" in str(exc).lower():
                raise _CudaInstallError("显卡包完整性校验失败，请重试下载。") from exc
            raise _CudaInstallError(f"显卡安装包下载失败：{model_manager._friendly_error(str(exc))}") from exc
    _check_cuda_stop(stop_event)
    state.update(cuda_phase="verify", speed_text="正在校验显卡安装包")
    with _timed_cuda_step("下载后指纹检查"):
        _cuda_path_stat(wheel)
        if not wheel.is_file():
            raise _CudaInstallError("未下载到显卡安装包，请重试。")
        if model_manifest.sha256_file(wheel) != registry.CUDA_WHEEL_SHA256:
            if runtime_paths.installed_data_dir() is None:
                wheel.unlink()
            raise _CudaInstallError("显卡包完整性校验失败，请重试下载。")
    return wheel


def _verified_cuda_wheel(root, tag, state, stop_event):
    digests = {}
    try:
        wheel = _get_cuda_wheel(root / ".downloads" / tag, tag, state, stop_event)
        digests[f"wheels/{wheel.name}"] = model_registry.CUDA_WHEEL_SHA256
        return wheel
    finally:
        model_manifest.finish_download(state, digests=digests)


def _save_cuda_manifest(folder, manifest):
    path = folder / "manifest.json"
    if not write_json_archive(path, manifest, raise_oserror=True,
                              before_replace=runtime_paths.private_write_guard(path)):
        raise _CudaInstallError("无法保存显卡组件的安装记录，请检查磁盘空间和文件权限。")


def _install_cuda_runtime(state: dict, stop_event) -> None:
    from backend.desktop_entry import _validated_extension, probe_cuda_runtime, remember_verified_cuda

    root = model_registry.cuda_runtime_roots()[0]
    tag = model_registry.CUDA_TAG
    target = root / tag
    _cuda_path_stat(root, directory=True)
    _cuda_path_stat(target, directory=True)
    _check_cuda_stop(stop_event)
    wheel = _verified_cuda_wheel(root, tag, state, stop_event)
    _check_cuda_stop(stop_event)
    state["total_bytes"] = wheel.stat().st_size

    state.update(cuda_phase="install", speed_text="正在准备显卡组件安装位置")
    with _timed_cuda_step("准备安装目录"):
        if target.is_dir() and not any(target.iterdir()):
            runtime_paths.check_installed_directory(target)
        else:
            _remove_cuda_pack(target, tag)
            runtime_paths.ensure_private_directory(target, exist_ok=False)
        manifest_path = target / "manifest.json"
        manifest = {"schema_version": 1, "ready": False, "compat_tag": tag}
        _save_cuda_manifest(target, manifest)
        packages = target / "site-packages"
        runtime_paths.ensure_private_directory(packages, exist_ok=False)
    with _timed_cuda_step("解压"):
        files = []
        try:
            if runtime_paths.installed_data_dir() is None:
                _extract_cuda_wheel(wheel, packages, stop_event, state)
            else:
                _extract_cuda_wheel(wheel, packages, stop_event, state, files=files)
                manifest["extraction_complete"] = True
        finally:
            if files or manifest.get("extraction_complete"):
                manifest["files"] = files
                _save_cuda_manifest(target, manifest)
        try:
            _validated_extension(target, tag, allow_unready=True)
        except (ValueError, FileNotFoundError) as exc:
            raise _CudaInstallError("解压后的显卡组件文件不完整或版本不匹配，请重试。") from exc
    _check_cuda_stop(stop_event)
    state.update(cuda_phase="probe", speed_text="正在检查显卡能否加速，首次检查可能需要约 30～60 秒")
    with _timed_cuda_step("试跑"):
        try:
            probe_cuda_runtime(target)
        except subprocess.TimeoutExpired as exc:
            raise _CudaInstallError("检查显卡用时过长，请稍后重试。") from exc
        except RuntimeError as exc:
            raise _CudaInstallError("显卡加速检查没通过，请重试。") from exc
    _check_cuda_stop(stop_event)
    state.update(cuda_phase="publish", speed_text="正在保存显卡组件安装记录")
    _cuda_path_stat(manifest_path)
    _save_cuda_manifest(target, {**manifest, "ready": True})
    remember_verified_cuda(target, tag)
    try:
        if runtime_paths.installed_data_dir() is not None:
            model_manifest.checked_file(wheel)
        wheel.unlink(missing_ok=True)
    except (OSError, model_manifest.ProtectedFileError):
        _log.info("已安装，下载缓存暂时无法清理")


def _cuda_install_error_message(exc: Exception, *, root: Path | None = None) -> str:
    if isinstance(exc, (_CudaInstallError, model_manifest.ProtectedFileError)):
        return str(exc)
    if isinstance(exc, BadZipFile):
        return "无法解压显卡安装包，文件可能已损坏。"
    if isinstance(exc, OSError):
        if exc.errno == errno.ENOSPC:
            return "当前保存位置磁盘空间不足，无法安装显卡组件。可更换保存位置，或清理磁盘空间后再重试。"
        code = getattr(exc, "winerror", None)
        if code in _CUDA_SHARING_ERRORS:
            return "显卡组件正在使用，请重启听墨后重试。"
        if _cuda_access_error(exc):
            if root is None:
                root = model_registry.cuda_runtime_roots()[0]
            failed_name = getattr(exc, "filename2", None) or exc.filename
            target = Path(failed_name) if failed_name else root
            probe = target if target.is_relative_to(root) else root
            permission_denied = False
            try:
                while probe != root and not probe.is_dir():
                    probe = probe.parent
                _cuda_path_stat(probe, directory=True)
                runtime_paths.check_writable_directory(probe)
                if failed_name and probe == target and probe != root:
                    _cuda_path_stat(probe.parent, directory=True)
                    runtime_paths.check_writable_directory(probe.parent)
            except _CudaInstallError as path_error:
                return str(path_error)
            except OSError as write_error:
                if write_error.errno == errno.ENOSPC:
                    return _cuda_install_error_message(write_error)
                permission_denied = True
            if permission_denied:
                return ("当前保存位置没有写入权限，无法安装显卡组件。"
                        "可更换保存位置，或手动开启文件夹写入权限后再重试。")
            return ("显卡组件被系统或安全软件临时占用，未能完成安装。"
                    "可将保存位置加入安全软件信任区，或稍后重试。")
    return "显卡组件未能完成安装，具体原因已记录在开发者日志。"


def _download_cuda_runtime(_key: str, state: dict, stop_event) -> None:
    try:
        with _timed_cuda_step("安装总"):
            _install_cuda_runtime(state, stop_event)
        state.update(cuda_phase="complete", progress=100)
    except model_manager.DownloadStopped:
        state["cancelled"] = True
    except Exception as exc:
        if stop_event is not None and stop_event.is_set():
            state["cancelled"] = True
            return
        _log.exception("显卡组件安装失败（阶段 %s）", state.get("cuda_phase"))
        state["error"] = _cuda_install_error_message(exc)
        state["reason_code"] = _exception_reason(exc)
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
                if not process.is_alive() and state and state.get("_download_folder"):
                    model_manifest.preserve_stopped_download(state)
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
    if str(info.get("error") or "").startswith("无法确认文件归属"):
        info["error"] = "已有文件的归属无法确认，已保留。请检查该模型目录。"
    if info["ready"]:
        info["progress"] = 100
    return info


def _lamp_status(activity, models, cuda, progress):
    """把正在处理的成员归入灯；增强灯纳入两份排队模型，进入第二份时保留第一份进度。"""
    active = activity["lamp_id"]
    phase = activity["phase"]
    issues = {f["lamp_id"] for f in activity["issues"]}
    lamps = {}
    for lamp, name in dict(_LAMPS.values()).items():
        members = [key for key, pair in _LAMPS.items() if pair[0] == lamp]
        if phase in ("checking", "verifying"):
            state = "checking"
        elif lamp == active and phase in ("preparing", "repairing", "verifying_files"):
            state = phase
        elif lamp in issues:
            state = "accepted" if activity["using_cpu"] and lamp == _LAMPS[_CUDA][0] else "failed"
        elif members == ["ffmpeg"]:
            state = {True: "ready", False: "missing", None: "unknown"}[activity["video_ready"]]
        elif members == [_CUDA] and not cuda.get("available"):
            state = "not_applicable"
        elif members == [_CUDA] and cuda.get("status") == "restart_required":
            state = "restart_required"
        else:
            state = "ready" if all(models.get(k, {}).get("ready") for k in members) else "missing"
        lamps[lamp] = {"name": name, "state": state}
    work = [k for k in activity["queued_items"] if _LAMPS[k][0] == active]
    sizes = {k: models.get(k, {}).get("size_bytes", 0) for k in work}
    total = sum(sizes.values())
    round_percent = None
    if total and phase in ("preparing", "repairing"):
        done = sum(size * 100 for k, size in sizes.items() if k in activity["completed_items"])
        round_percent = min(100, (done + sizes.get(activity["item_key"], 0) * progress) // total)
    return lamps, round_percent


def get_prepare_status() -> dict:
    """四模型状态：整体进度、当前项、百分比、网速（㉔ 合同一进度通道）。"""
    with _MODEL_OP_LOCK:
        prepare = _prepare.copy()
        activity = dict(prepare.get("activity") or _new_activity(None))
        repair = {k: v for k, v in _repair_state.copy().items() if not k.startswith("_")}
    queue = prepare["queue"]
    running = prepare["running"]
    whisper_model_id = ((prepare.get("whisper_model_id") if running or repair.get("repairing") else None)
                        or model_registry.current_whisper_model())
    models = {}
    for key in MODEL_ORDER:
        models[key] = _model_runtime_status(key, whisper_model_id)
    if (prepare.get("whisper_model_id") and whisper_model_id != prepare["whisper_model_id"]
            and activity["phase"] in ("ready", "failed", "stopped", "accepted")):
        # 上轮的 Whisper 检查只属于当时的型号。共享组件的失败仍然有效。
        issues = [issue for issue in activity["issues"] if issue["key"] != "whisper"]
        video_ready = activity["video_ready"]
        if video_ready is None:
            video_ready = bool(env_check.check_ffmpeg().get("installed"))
        required_ready = video_ready and all(models[k]["ready"] for k in MODEL_ORDER) and not any(
            issue["key"] != _CUDA for issue in issues)
        using_cpu = activity["using_cpu"]
        activity = dict(_new_activity(None), issues=issues, video_ready=video_ready,
                        required_ready=required_ready, using_cpu=using_cpu)
        if issues:
            first = issues[0]
            _transition(activity, "accepted" if using_cpu and required_ready else "failed", first["key"],
                        reason=first["reason_code"], target_dir=first.get("target_dir"))
        prepare["failures"] = [issue for issue in prepare.get("failures", ()) if issue["key"] != "whisper"]
        repair = {}
    if (activity["can_accept_current_state"] and
            (whisper_model_id != prepare.get("whisper_model_id")
             or not all(models[k].get("ready") for k in MODEL_ORDER))):
        activity["can_accept_current_state"] = False

    cuda = model_registry.cuda_component_status()
    key = model_registry.CUDA_KEY
    download = model_manager._download_state(prepare["states"].get(key))
    if cuda.get("available") or key in queue:
        size = download.get("total_bytes") or model_registry.CUDA_DOWNLOAD_ESTIMATE
        percent = 100 if cuda.get("ready") else download.get("progress", 0)
        models[key] = {
            "display_name": "NVIDIA 显卡加速组件",
            "ready": bool(cuda.get("ready")), "size_bytes": size,
            "status": cuda.get("status"),
            "progress": percent, "downloading": bool(download.get("downloading")),
            "speed_text": download.get("speed_text", ""), "error": download.get("error"),
        }
    # 进行中只统计这次排队的项目。只升级显卡时，总进度就是显卡进度。
    work = [models[k] for k in queue] if running else list(models.values())
    total_size = sum(info["size_bytes"] for info in work)
    done_percent_bytes = sum(info["size_bytes"] * info["progress"] for info in work)
    current = prepare["current"]
    current_info = models.get(current) if current else None
    current_info = (repair if repair.get("repairing") else current_info) or {}
    cuda_progress = repair if repair.get("repairing") and activity["item_key"] == key else (
        download if current == key else {})
    percent = current_info.get("progress", 0)
    lamps, round_percent = _lamp_status(activity, models, cuda, percent)
    return {
        **activity,
        "whisper_model_id": whisper_model_id,
        "running": running,
        "cuda_queued": key in queue,
        "cuda_only": prepare.get("cuda_only", False),
        "cuda_phase": cuda_progress.get("cuda_phase"),
        "cuda_reused_wheel": bool(cuda_progress.get("cuda_reused_wheel")),
        "current_item": current_info.get("display_name", ""),
        "item_index": (prepare["index"] + 1) if running else 0,
        "total": len(queue),
        "percent": percent, "round_percent": round_percent, "lamps": lamps,
        "speed_text": current_info.get("speed_text", ""),
        "overall_percent": done_percent_bytes // total_size if total_size else 0,
        "unfixable": list(prepare["unfixable"]),
        "failures": list(prepare.get("failures", ())) if not running else [],
        "models": models,
        "repair": repair or None,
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


def _download_files(entry, state, *, only=None, expected_bytes=None, stop_event=None, expected_files=None):
    def fetch(folder, names=only):
        if expected_files:
            remaining = sum(expected_files[name]["size"] for name in names)
            if not model_manager._has_enough_disk_space(folder, remaining):
                raise OSError(errno.ENOSPC, "模型保存位置空间不足")
        return _snapshot_download(entry["repo"], folder, allow_patterns=names, state=state,
                                  expected_bytes=entry["size_bytes"] if expected_bytes is None else expected_bytes,
                                  stop_event=stop_event)
    weights = model_manager._MODEL_WEIGHT_SUFFIXES if entry["model_key"] == "whisper" else ()
    return model_manifest.download_model(Path(entry["local_dir"]), state, fetch,
                                         only=only, stop_event=stop_event,
                                         required=(entry["probe_file"],), weights=weights,
                                         expected_files=expected_files)


def _write_manifest_for(entry: dict, files=None) -> None:
    if entry["model_key"] == "whisper":
        model_manager.write_ready_manifest(
            entry["whisper_model_id"], Path(entry["local_dir"]), files=files)
    else:
        model_registry.write_manifest_v2(
            entry["model_key"], model_dir=Path(entry["local_dir"]), files=files)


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
            if runtime_paths.installed_data_dir() is None:
                for rel in plan["bad_files"]:
                    path = model_manifest.safe_member(target, rel)
                    if path.exists():
                        path.unlink()
            _download_files(entry, state, only=list(plan["bad_files"]),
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
        # 安装版重新下载到独立目录，保留旧文件直到归属和下载内容都可核实。
        if runtime_paths.installed_data_dir() is None and target.exists():
            shutil.rmtree(target)
        files = _download_files(entry, state)
        _write_manifest_for(entry, files=files)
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
        if _prepare["running"] or _repair_state.get("repairing") or model_manager.downloads_in_progress():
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
        _prepare.pop("activity", None)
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


def _inventory_matches_model(entry, manifest):
    if not (model_manifest.manifest_well_formed(manifest) and model_manifest.manifest_paths_safe(manifest)):
        return False
    names = {f["path"] for f in manifest["files"]}
    if any(not model_manifest._include_in_manifest(Path(name)) for name in names):
        return False
    if entry["probe_file"] not in names:
        return False
    return entry["model_key"] == "sensevoice" or any(
        Path(name).suffix.lower() in model_manager._MODEL_WEIGHT_SUFFIXES for name in names)


def _repository_inventory(entry):
    """旧记录或中断的安装缺少摘要时，只取官方仓库的文件清单，随后仍按文件修。"""
    os.environ["INTRA_CLOUD_ACCELERATION"] = "false"
    from modelscope.hub.api import HubApi

    members = HubApi().get_model_files(entry["repo"], recursive=True)
    files = [dict(path=m["Path"], size=m["Size"], sha256=m.get("Sha256")) for m in members
             if m["Type"] == "blob" and model_manifest._include_in_manifest(Path(m["Path"]))]
    manifest = {"files": files}
    if not _inventory_matches_model(entry, manifest):
        raise model_manifest.IntegrityError("下载源未提供可核对的完整模型清单。")
    return manifest


def _inspect_model(entry):
    """只检查本机。需要远端清单时延后到全部灯已查过之后。"""
    key = entry["model_key"]
    directory = Path(entry["local_dir"])
    mid = entry.get("whisper_model_id")
    if runtime_paths.installed_data_dir() is not None and os.path.lexists(directory / model_manifest.MANIFEST_NAME):
        model_manifest.checked_file(directory / model_manifest.MANIFEST_NAME)
    try:
        manifest = model_manifest.read_manifest(directory, strict=True)
    except (json.JSONDecodeError, UnicodeDecodeError):
        manifest = None
    if manifest and _inventory_matches_model(entry, manifest) and manifest.get("repo") == entry["repo"]:
        bad = model_manifest.file_issues(directory, manifest)
        if not bad and model_registry.is_model_resolvable(key, mid):
            return None
        reason = "corrupted" if not bad or "corrupted" in bad.values() else "missing"
        return dict(mode="files", entry=entry, inventory=manifest, bad=bad, reason=reason)
    # 空目录可以直接交给可续传的下载器。已有内容时不能靠重新下载整套来生成清单。
    try:
        has_content = any(directory.iterdir())
    except FileNotFoundError:
        has_content = False
    staged = model_manifest.has_download_fragments(directory)
    return dict(mode="inventory" if has_content or staged else "install", entry=entry,
                reason="corrupted" if manifest else "missing")


def _repair_model_files(plan, state):
    entry = plan["entry"]
    directory = Path(entry["local_dir"])
    if plan["mode"] == "install":
        size = max(0, entry["size_bytes"] - model_manifest.pending_bytes(directory))
        if not model_manager._has_enough_disk_space(directory, size):
            raise OSError(errno.ENOSPC, "模型保存位置空间不足")
        files = _download_files(entry, state)
        _write_manifest_for(entry, files=files)
        return
    if plan["mode"] == "inventory":
        manifest = _repository_inventory(entry)
        bad = model_manifest.file_issues(directory, manifest)
    else:
        manifest, bad = plan["inventory"], plan["bad"]
    files = manifest["files"]
    wanted = {item["path"]: item for item in files if item["path"] in bad}
    if wanted:
        size = sum(item["size"] for item in wanted.values())
        _log.info("修复 %s，文件核对结果 %s", entry["model_key"], bad)
        _download_files(entry, state, only=list(wanted), expected_bytes=size, expected_files=wanted)
        if model_manifest.file_issues(directory, manifest, only=wanted):
            raise model_manifest.IntegrityError("修复后文件未通过核对。")
    if plan["mode"] == "inventory" or not model_registry.is_model_resolvable(
            entry["model_key"], entry.get("whisper_model_id")):
        # 重建索引时沿用确认过的完整清单，不把同目录里的私人文件登记进去。
        _write_manifest_for(entry, files=files)


def _inspect_cuda(cuda, folder):
    """显卡包有独立版本目录和安装凭据。运行失败与文件损坏分别处理。"""
    from backend.desktop_entry import _read_cuda_manifest, _validated_extension

    if not cuda.get("available"):
        return None
    if _cuda_path_stat(folder, directory=True) is None:
        return {"mode": "cuda_install", "reason": "missing"}
    try:
        manifest = _read_cuda_manifest(folder, model_registry.CUDA_TAG)
    except FileNotFoundError:
        if not any(folder.iterdir()):
            return {"mode": "cuda_install", "reason": "missing"}
        raise model_manifest.ProtectedFileError(folder) from None
    records = {}
    if runtime_paths.installed_data_dir() is not None:
        model_manifest.checked_file(folder / "manifest.json")
        records = runtime_paths.runtime_file_receipts(folder / "manifest.json")
        if len(records) != len(manifest.get("files", [])):
            raise model_manifest.ProtectedFileError(folder)
    packages = folder / "site-packages"
    bad = {}
    for name, record in records.items():
        relative = Path(name).relative_to(packages).as_posix()
        path = model_manifest.safe_member(packages, relative)
        if _cuda_path_stat(path) is None:
            bad[relative] = "missing"
        elif not runtime_paths.verified_data_receipt(path, record):
            bad[relative] = "corrupted"
    plan = dict(manifest=manifest, records=records, bad=bad)
    if not bad and not manifest["ready"] and not manifest.get("extraction_complete"):
        # 旧包没有“解压完毕”字段。先用手头的可信安装包查漏；没有包时验证本地结构、试跑，
        # 不把一个未完成的试跑误判为需要再下载数 GB 的安装包。
        wheel = folder.parent / ".downloads" / folder.name / "wheels" / model_registry.CUDA_WHEEL
        if _cuda_path_stat(wheel) is not None and model_manifest.sha256_file(wheel) == model_registry.CUDA_WHEEL_SHA256:
            with ZipFile(wheel) as archive:
                for member in _cuda_wheel_members(archive):
                    if member.is_dir():
                        continue
                    dst = model_manifest.safe_member(packages, member.filename)
                    info = _cuda_path_stat(dst)
                    if info is None or info.st_size != member.file_size:
                        bad[member.filename] = "missing" if info is None else "corrupted"
    if bad:
        return dict(plan, mode="cuda_files", reason="corrupted" if "corrupted" in bad.values() else "missing")
    try:
        _validated_extension(folder, model_registry.CUDA_TAG, allow_unready=True)
    except FileNotFoundError:
        return dict(plan, mode="cuda_files", reason="missing")
    if not cuda.get("ready") or not manifest["ready"]:
        return dict(plan, mode="cuda_probe", reason="runtime_error")
    return None


def _repair_cuda_members(folder, plan, state):
    """发布源只有一份 wheel。尽量复用已校验的本地包，只解出需要补的成员。"""
    packages = folder / "site-packages"
    manifest, records = plan["manifest"], plan["records"]
    installed = runtime_paths.installed_data_dir() is not None
    complete = manifest["ready"] or manifest.get("extraction_complete")
    wanted = set(plan["bad"]) if complete and plan["bad"] else None
    for name in plan["bad"]:
        path = model_manifest.safe_member(packages, name)
        if installed and os.path.lexists(path):
            if str(path) not in records:
                raise model_manifest.ProtectedFileError(path)
            model_manifest.check_identity(path, records[str(path)])
    wheel = _verified_cuda_wheel(folder.parent, model_registry.CUDA_TAG, state, None)
    state.update(cuda_phase="extract", progress=0, speed_text="正在补齐显卡组件文件")
    with ZipFile(wheel) as archive:
        members = {m.filename: m for m in _cuda_wheel_members(archive) if not m.is_dir()}
        if wanted and not wanted.issubset(members):
            raise model_manifest.IntegrityError("显卡安装包未包含需要修复的文件。")
        names = sorted(wanted if wanted is not None else members)
        manifest["ready"] = False
        _save_cuda_manifest(folder, manifest)
        try:
            with runtime_paths.private_temporary_directory(wheel.parent, prefix=".repair-") as stage:
                src = stage / "member"
                advance = _cuda_extraction_progress(state, [members[name] for name in names])
                for name in names:
                    member = members[name]
                    dst = model_manifest.safe_member(packages, name)
                    current = records.get(str(dst))
                    exists = _cuda_path_stat(dst) is not None
                    # 首装中断时，完整解出且与安装凭据一致的成员无需再落盘。
                    if (exists and current and name not in plan["bad"]
                            and current["size"] == member.file_size):
                        advance(member.file_size, finished=True)
                        continue
                    if exists:
                        if installed and not current:
                            raise model_manifest.ProtectedFileError(dst)
                        if current:
                            model_manifest.check_identity(dst, current)
                        else:
                            current = runtime_paths.managed_receipt(dst)
                    if shutil.disk_usage(wheel.parent).free < member.file_size:
                        raise OSError(errno.ENOSPC, "显卡组件修复空间不足")
                    with archive.open(member) as stream, src.open("wb") as output:
                        while chunk := stream.read(1024 * 1024):
                            advance(output.write(chunk))
                    # 旧安装清单仍按它保存的 SHA-256 做交叉核验。
                    legacy = not installed or (current and "sha256" in current)
                    proof = (runtime_paths.managed_receipt(src) if legacy
                             else runtime_paths.cuda_member_receipt(src, member.CRC))
                    key = "sha256" if legacy else "crc32"
                    if wanted and current and proof[key] != current[key]:
                        raise model_manifest.IntegrityError("安装包与显卡组件清单不一致。")
                    if exists and not installed and proof["sha256"] == current["sha256"]:
                        advance(finished=True)
                        continue
                    runtime_paths.ensure_private_directory(dst.parent)
                    records[str(dst)] = model_manifest.publish_member(src, dst, proof, current if exists else None)
                    advance(finished=True)
            manifest["extraction_complete"] = True
        finally:
            if installed:
                manifest["files"] = list(records.values())
            _save_cuda_manifest(folder, manifest)


def _repair_cuda(plan, folder, state):
    from backend.desktop_entry import _validated_extension, probe_cuda_runtime, remember_verified_cuda

    if plan["mode"] == "cuda_install":
        _install_cuda_runtime(state, None)
    else:
        manifest = plan["manifest"]
        if plan["mode"] == "cuda_files":
            _repair_cuda_members(folder, plan, state)
        _validated_extension(folder, model_registry.CUDA_TAG, allow_unready=True)
        probe_cuda_runtime(folder)
        if not manifest["ready"]:
            _save_cuda_manifest(folder, {**manifest, "ready": True})
        remember_verified_cuda(folder, model_registry.CUDA_TAG)
    model_registry.cuda_installation_verified = True


def _run_smart_repair(selected, activity):
    plans, failures = {}, {}
    cuda_folder = Path(activity["cuda_dir"]) / model_registry.CUDA_TAG
    checked = False
    key = "whisper"
    try:
        environment = env_check.check_all()
        activity["video_ready"] = bool(environment.get("ffmpeg", {}).get("installed"))
        _transition(activity, "verifying_files", "ffmpeg")
        video_problem = env_check.verify_bundled_video_files()
        if video_problem:
            failures["ffmpeg"] = _failure("ffmpeg", video_problem)
            activity["video_ready"] = False
        cuda = model_registry.cuda_component_status()
        if cuda.get("available") and len(model_registry.cuda_runtime_roots()) > 1:
            # 旧源码版可从以前的资料目录启用显卡。只在已知位置检查，修复仍在原目录内。
            from backend.desktop_entry import find_cuda_extension
            active = find_cuda_extension(model_registry.CUDA_TAG)
            if active is not None:
                cuda_folder = active.parent
                activity["cuda_dir"] = str(cuda_folder.parent)
        for key in (*MODEL_ORDER, _CUDA):
            if key == _CUDA and not cuda.get("available"):
                continue
            try:
                if key == _CUDA:
                    _transition(activity, "verifying_files", key, target_dir=cuda_folder)
                    plan = _inspect_cuda(cuda, cuda_folder)
                else:
                    entry = model_registry.get_entry(key, selected)
                    directory = entry["local_dir"]
                    if model_registry.is_model_resolvable(key, selected):
                        directory = Path(model_registry.resolve_model_path(key, selected))
                    _transition(activity, "verifying_files", key, target_dir=directory)
                    # 保留已在使用的旧共享 Whisper 缓存，只在听墨自管目录修复文件。
                    shared = (directory != entry["local_dir"]
                              and not (directory / model_manifest.MANIFEST_NAME).is_file())
                    plan = None if shared else _inspect_model({**entry, "local_dir": directory})
                    info = environment.get("qwen_aligner" if key == "qwen_fa" else key, {})
                    reason = _runtime_problem(info, plan is None)
                    if reason:
                        failures[key] = _failure(key, reason)
                        continue
                if plan:
                    plans[key] = plan
            except Exception as exc:
                _log.exception("检查组件失败 %s", key)
                failures[key] = _repair_failure(key, exc)
        # 同一灯的两份模型共用轮次；全部本地检查结束之后，才允许发起下载。
        activity["rounds"] = _rounds(plans)
        activity["queued_items"] = list(plans)
        for key, plan in plans.items():
            directory = cuda_folder if key == _CUDA else plan["entry"]["local_dir"]
            _repair_state.update(target=key, mode=plan["mode"], progress=0, speed_text="")
            _transition(activity, "repairing", key, reason=plan["reason"], target_dir=directory)
            try:
                if key == _CUDA:
                    _repair_cuda(plan, directory, _repair_state)
                else:
                    _repair_model_files(plan, _repair_state)
                activity["completed_items"] = [*activity["completed_items"], key]
            except Exception as exc:
                _log.exception("修复组件失败 %s", key)
                failures[key] = _repair_failure(key, exc)
        _transition(activity, "verifying")
        final = _environment_failures(selected, env_check.check_all(), model_registry.cuda_component_status(),
                                      verify_video=False)
        final.update(failures)
        failures = final
        checked = True
    except Exception as exc:
        _log.exception("智能修复核对失败")
        failures[key] = _repair_failure(key, exc)
    finally:
        with _MODEL_OP_LOCK:
            _finish_activity(activity, failures, checked=checked)
            error = next((f["message"] + f["suggestion"] for f in activity["issues"]), None)
            _repair_state.update(ready=not failures, error=error, repairing=False)
        if error:
            user_log.warning("组件修复未完成。%s", error)
        else:
            user_log.info("修复完成，所有必需组件已核对。")


def _repair_failure(key, exc):
    suggestion = None
    if isinstance(exc, model_manifest.ProtectedFileError):
        suggestion = "已有文件的归属或修改状态无法确认，已保留。请检查该目录后再修复。"
    elif getattr(exc, "winerror", None) in _CUDA_SHARING_ERRORS:
        suggestion = "该组件正在被占用，请关闭占用它的程序，再打开听墨修复。"
    elif isinstance(exc, PermissionError):
        suggestion = "系统拒绝了读写操作，请检查该目录的权限后再修复。"
    return _failure(key, _exception_reason(exc), suggestion=suggestion)


def start_repair(whisper_model_id: str | None = None) -> dict:
    """新版「修复」入口。先占用已有互斥锁，再在后台检查四模型、视频及适用显卡。"""
    selected = whisper_model_id if whisper_model_id is not None else model_registry.current_whisper_model()
    if not isinstance(selected, str) or selected not in model_manager.MODELS:
        return {"error": "所选语音识别模型不可用，请重新选择。"}
    with _MODEL_OP_LOCK:
        if _prepare["running"] or _repair_state.get("repairing") or model_manager.downloads_in_progress():
            return {"error": "请等当前准备、修复或下载完成。"}
        activity = _new_activity("repair")
        _prepare.update(activity=activity, current=None, index=0, queue=[], states={}, unfixable=[],
                        failures=[], cuda_only=False, stop=False, whisper_model_id=selected)
        _repair_state.clear()
        _repair_state.update(repairing=True, ready=False, error=None)
        _transition(activity, "checking")
    try:
        _start_thread(_run_smart_repair, selected, activity)
    except RuntimeError:
        _log.exception("无法启动修复线程")
        with _MODEL_OP_LOCK:
            _finish_activity(activity, {"whisper": _failure("whisper", "runtime_error")}, checked=False)
            _repair_state.update(repairing=False, error="无法启动修复，请重试。")
        return {"error": "无法启动修复，请重试。"}
    return {"status": "started", "operation": "repair"}


def accept_current_state() -> dict:
    """只接受本轮修复确认的单独显卡故障。点击时再检查必需项。"""
    with _MODEL_OP_LOCK:
        activity = _prepare.get("activity") or {}
        if (_prepare["running"] or _repair_state.get("repairing")
                or not activity.get("can_accept_current_state")):
            return {"error": "只有必需组件已就绪、单独显卡修复失败时才能使用处理器继续。"}
        selected = model_registry.current_whisper_model()
        if selected != _prepare.get("whisper_model_id"):
            activity["can_accept_current_state"] = False
            return {"error": "语音识别模型已更换，请先核对当前所选组件。"}
        failures = _environment_failures(selected, env_check.check_all(),
                                         model_registry.cuda_component_status())
        if any(key != _CUDA for key in failures):
            _finish_activity(activity, failures)
            first = activity["issues"][0]
            _repair_state.update(ready=False, error=first["message"] + first["suggestion"])
            return {"error": "必需组件未就绪，请先修复。"}
        activity.update(using_cpu=True, can_accept_current_state=False)
        _transition(activity, "accepted", _CUDA)
        _prepare["failures"] = []
        _repair_state.update(accepted=True, error=None)
        return {"using_cpu": True, "message": "将使用处理器（CPU）听写，速度可能较慢。"}
