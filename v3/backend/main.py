"""V3 Web App — FastAPI backend."""
from . import hf_mirror  # noqa: F401  # 设置 HF 镜像，必须在任何 huggingface 导入前
import sys, os, re, json, uuid, asyncio, time, hashlib, threading, logging, copy, subprocess
import shutil, tempfile
import http.client
import hmac
import stat
from contextlib import nullcontext
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers

from .env_check import check_all, health_summary_line, missing_checks
from .global_logs import (ManagedLogHandler, append_job_line, job_log_directory, log_target,
                          start_global_logging, stop_global_logging, user_log)
from .ws_manager import ws_manager
from . import job_state, license_client, model_cache, runtime_paths
from .worker_manager import worker_manager
from .output_artifacts import (
    DOCUMENT_MODES, VIDEO_MODES, delivered_output_folder, document_format, is_valid_document_file,
    delivery_receipt, delivery_still_present, output_keys, recorded_export_video, save_error_detail, verified_delivery,
    bound_export_record, matching_project, recognition_available, save_failure_fact, save_failure_lines, save_recovery_fields,
    valid_export_rows, verified_export, verified_output_file,
)
from .runtime_paths import (
    LEGACY_OUTPUT, data_root, direct_path_stat, frontend_dir, is_link_or_reparse_point, legacy_data_root,
    prepend_bundled_bin_to_path, is_frozen,
    output_directory, previous_data_roots, pyproject_path, read_app_version, settings_root,
)
from .core.zh_script import is_chinese_language
from .core.stage_timing import measure
from .core.video_downloader import verify_safe_url as _verify_safe_url
from .core.sound_map import (
    MAP_REASON_CODES as _SOUND_REFERENCE_REASON_CODES,
    SOUND_REFERENCE_UNAVAILABLE_MESSAGE as _SOUND_REFERENCE_UNAVAILABLE_MESSAGE,
)

prepend_bundled_bin_to_path(os.environ)
app = FastAPI(title="听墨 V3")
_DESKTOP_TOKEN = os.environ.get("VSUB_DESKTOP_TOKEN", "")
_DESKTOP_ORIGINS = ("tauri://localhost", "http://tauri.localhost", "null")


class _DesktopOriginGuard:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] != "OPTIONS":
            # WebKit 可能把 Tauri 资源页的 Origin 序列化为 null。
            # 本次桌面进程持有令牌，普通网页不能借这个来源读取本机配置。
            headers = Headers(scope=scope)
            token = headers.get("x-tingmo-desktop")
            if headers.get("origin") in _DESKTOP_ORIGINS or token is not None:
                if not hmac.compare_digest((token or "").encode(), _DESKTOP_TOKEN.encode()):
                    response = JSONResponse({"error": "invalid desktop session"}, status_code=403)
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


if _DESKTOP_TOKEN:
    app.add_middleware(_DesktopOriginGuard)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8766",
        "http://localhost:8766",
        *(_DESKTOP_ORIGINS if _DESKTOP_TOKEN else ()),
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS_DIR = data_root() / "jobs"

LOG_DIR = legacy_data_root() / "logs"
runtime_paths.ensure_private_directory(LOG_DIR)
JOBS = {}
_log = logging.getLogger(__name__)
_PARTIAL_ACTION_LOCKS: dict = {}
_JOB_INDEX_LOCK = threading.RLock()
_TRANSLATION_SUMMARY_FIELD = "translation_summary"
_SOUND_REFERENCE_FIELD = "sound_reference"

_RESULT_FIELDS = ("result_srt", "result_video", "result_txt", "result_run_id", "output_ready")
_RESTORE_EXCLUDED_FROM_META = frozenset({
    "id", "status", "config",
    *_RESULT_FIELDS,
    "message", "activity", "display_message", "detail", "process_alive",
    "current_state", "engine_status", "transcription_phase", "substage",
    "file_hash", "task_key", "last_progress", "_logged_status_error",
})


def _restored_from_meta(meta: dict) -> dict:
    """meta.json → 内存的唯一恢复规则。四条恢复路径全部走它。

    以前这里是四份各自维护的点名名单（`get_job` 两条分支、`get_active_jobs`、
    `_sync_job_from_worker_exit`），其中 `_sync_job_from_worker_exit` 那一份
    从来就漏登记字幕质量字段——终态消息丢失时，质量摘要从内存里直接消失。
    """
    if not isinstance(meta, dict):
        return {}
    restored = {key: value for key, value in meta.items()
                if key not in _RESTORE_EXCLUDED_FROM_META}
    # 最终状态写盘失败时，旧记录的空值不能抹掉本轮已经补写的日志标记。
    if not meta.get("user_log_run_id") or meta["user_log_run_id"] != meta.get("run_id"):
        restored.pop("user_log_run_id", None)
    # 恢复时缺失的动作也要覆盖内存中的旧值；accept 仍作为用户选择保留。
    for key in ("partial_resume_action", "resume_action"):
        restored[key] = meta.get(key)
    return restored



def _job_run_lock(job_id: str):
    # RLock：交付事务要在同一个线程里嵌套持有（登记候选 → 搬运 → 终态），
    # 而重试/恢复/删除来自别的线程，仍会被正常挡在门外。
    with _JOB_INDEX_LOCK:
        return _PARTIAL_ACTION_LOCKS.setdefault(job_id.casefold(), threading.RLock())


# ── P388: 成品归属。一次运行只能认领本轮验证过的成品 ──

_TERMINAL_STATUSES = ("done", "partial", "error")


def _empty_result_fields() -> dict:
    """开始新一轮或撤销成品资格时，一起清空所有结果路径。"""
    return {"result_srt": None, "result_video": None, "result_txt": None,
            "result_run_id": None, "output_ready": False}


def _empty_run_state() -> dict:
    """开始新一轮：结果四元组与交付记录必须一起清空，不留半份旧资格。"""
    return {
        **_empty_result_fields(),
        "delivery": None,
        "delivery_status": "none", "can_show_output_folder": False,
        "user_log_run_id": None,
        "output_in_products_folder": False,
        _SOUND_REFERENCE_FIELD: None,
    }


def _authoritative_run_id(source: dict | None) -> str | None:
    """非空字符串才是可授权的运行身份；缺失/空/非法都表示当前没有授权运行。"""
    if not isinstance(source, dict):
        return None
    value = source.get("run_id")
    return value if isinstance(value, str) and value.strip() else None


def _result_path_in_job(value, job_dir: Path | None) -> str | None:
    """结果路径必须解析后仍落在本任务目录内，否则不予承认。"""
    if not isinstance(value, str) or not value or job_dir is None:
        return None
    try:
        candidate = Path(value).resolve()
        candidate.relative_to(Path(job_dir).resolve())
    except (OSError, RuntimeError, TypeError, ValueError):
        return None
    return value


def _owned_result_fields(source: dict, job_dir: Path | None) -> dict:
    """只保留属于当前轮次、且路径在任务目录内的结果；任一不成立就整组下架。"""
    run_id = _authoritative_run_id(source)
    result_run_id = source.get("result_run_id") if isinstance(source, dict) else None
    if not run_id or result_run_id != run_id:
        return _empty_result_fields()
    mode = _actual_output_mode(source)
    doc_key = f"result_{document_format(mode)}"
    document = _result_path_in_job(source.get(doc_key), job_dir)
    video = _result_path_in_job(source.get("result_video"), job_dir) if mode != "txt" else None
    if not document and not video:
        return _empty_result_fields()
    return {
        **_empty_result_fields(),
        doc_key: document,
        "result_video": video,
        # 没有字幕就谈不上"成品就绪"，但视频本身仍可独立判定归属。
        "output_ready": bool(source.get("output_ready")) and bool(document),
        "result_run_id": run_id,
    }


def _verified_result_fields(
    job_id: str, run_id: str | None, candidate: dict, *, output_ready: bool, output_mode=None
) -> dict:
    """核对 Worker 候选结果：归属、目录边界、类型、内容都通过才登记。"""
    from .output_artifacts import is_valid_media_file

    if not run_id:
        return _empty_result_fields()
    job_dir = _validate_job_path(job_id)
    doc_mode = document_format(output_mode)
    doc_key = f"result_{doc_mode}"
    document = _result_path_in_job(candidate.get(doc_key), job_dir)
    if not document or not is_valid_document_file(Path(document), job_dir, doc_mode):
        return _empty_result_fields()
    video = _result_path_in_job(candidate.get("result_video"), job_dir) if doc_mode == "srt" else None
    if video and not is_valid_media_file(Path(video), job_dir):
        video = None
    return {
        **_empty_result_fields(),
        doc_key: document,
        "result_video": video,
        "result_run_id": run_id,
        "output_ready": bool(output_ready),
    }


# delivery 仅供位置记录失败、子进程启动中断后的本机核验，不进公开响应。
_PRIVATE_TASK_FIELDS = frozenset({
    "delivery",
    "user_log_run_id", "_logged_status_error",
    "transcription_receipt",
    "source_text",
    "source_words",
    "map_record",
    "map_input_identity",
    "hint_fingerprint",
    "hints",
    "diagnostics",
    "file_hash",
    "task_key",
    "export_save_path",
    "export_source_id",
    "last_progress",
    "failed_keys",
    "failure_kind_counts",
})
_PUBLIC_PROJECTION_FIELDS = ("can_show_output_folder",)


def _normalize_sound_reference(value) -> dict:
    if not isinstance(value, dict) or value.get("status") != "used":
        reason_code = value.get("reason_code") if isinstance(value, dict) else None
        if reason_code not in _SOUND_REFERENCE_REASON_CODES:
            reason_code = "unknown"
        return {
            "status": "unavailable",
            "message": _SOUND_REFERENCE_UNAVAILABLE_MESSAGE,
            "reason_code": reason_code,
        }
    return {
        "status": "used",
        "message": "",
        "reason_code": None,
    }


def _public_result_projection(source, job_dir: Path | None) -> dict:
    """核对成品归属，供后端文件夹入口使用。

    成品由 Worker 在宣告完成之前送到用户目录，所以终态即已送达：不存在
    "已完成但还没送到"的中间态，判据就是本轮自己的终态与成品归属。"""
    fields = _owned_result_fields(source, job_dir)
    status = source.get("status") if isinstance(source, dict) else None
    return {**fields, "can_show_output_folder": (
        status in ("done", "partial") and (bool(fields["output_ready"]) or source.get("delivery_record_only") is True)
        or status == "error" and source.get("can_show_output_folder") is True)}


_DETAIL_CONFIG_FIELDS = frozenset({
    "model", "contextAware", "style",
    "outputMode", "subtitles", "transcriptionTier", "burn", "source_language",
})
_DETAIL_STYLE_FIELDS = frozenset({
    "font", "size", "color", "outlineColor", "outlineWidth", "bgColor",
})
_DETAIL_FAILURE_KINDS = frozenset({
    "auth", "rate_limit", "connection", "timeout", "service_error",
    "insufficient_balance", "request_rejected",
    "numbering_format", "empty_translation", "quality_rejected", "mixed", "unknown",
})


def _public_config(value) -> dict:
    if not isinstance(value, dict):
        return {}
    public = {}
    for key in _DETAIL_CONFIG_FIELDS:
        item = value.get(key)
        if key == "style" and isinstance(item, dict):
            public[key] = {
                name: setting for name, setting in item.items()
                if name in _DETAIL_STYLE_FIELDS
                and isinstance(setting, (int, float, bool))
                or name in _DETAIL_STYLE_FIELDS
                and isinstance(setting, str)
                and job_state.safe_public_text(setting, {"config": value}) is not None
            }
        elif isinstance(item, str):
            cleaned = job_state.safe_public_text(item, {"config": value})
            if cleaned is not None:
                public[key] = cleaned
        elif isinstance(item, (int, float, bool)):
            public[key] = item
    return public


def _public_failed_segments(value) -> list:
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        if not isinstance(item, dict):
            continue
        public = {}
        if isinstance(item.get("index"), int):
            public["index"] = item["index"]
        reason = item.get("failure_kind") or item.get("reason")
        if (isinstance(reason, str) and len(reason) <= 64
                and all(char.isalnum() or char in "_-" for char in reason)):
            public["reason"] = reason
        if public:
            result.append(public)
    return result


def _public_job_details(source: dict) -> dict:
    """查询接口专用的安全静态/终态资料；不复制任务对象。"""
    filename = _video_name(source)  # P516：名字从地址现算
    int_fields = (
        "retry_count", "consecutive_no_progress", "recovered_count",
        "retry_initial_failed_count", "retry_processed_count",
        "retry_new_success_count",
    )
    details = {
        "video_filename": filename,
        "config": _public_config(source.get("config")),
        **{key: source.get(key) if isinstance(source.get(key), int) else None
           for key in int_fields},
        "primary_failure_kind": source.get("primary_failure_kind")
        if source.get("primary_failure_kind") in _DETAIL_FAILURE_KINDS else "unknown",
        "retry_status": source.get("retry_status")
        if source.get("retry_status") in {"running", "post_processing", "completed"}
        else None,
        "action_error": job_state.safe_public_text(source.get("action_error"), source),
        "failed_segments": _public_failed_segments(source.get("failed_segments"))
        if source.get("status") == "partial" else [],
    }
    return details


def _public_job_response(job_id: str, source: dict,
                         job_dir: Path | None = None, *, include_output_directory=False) -> dict:
    """查询响应。state 与 WebSocket 同源，details 只在查询时返回。"""
    if job_dir and source.get("status") in {"error", "interrupted"}:
        source = _checked_save_state(job_dir, source)
    details = _public_job_details(source)
    if include_output_directory and source.get("status") in {"running", "queued"}:
        config = source.get("config")
        path = source.get("export_save_path") or (config.get("savePath") if isinstance(config, dict) else None)
        if isinstance(path, str) and path.strip() not in ("", LEGACY_OUTPUT):
            try:
                details["output_directory"] = str(output_directory(path))
            except (OSError, ValueError, RuntimeError):
                pass
    elif include_output_directory and job_dir and source.get("delivery_status") in ("delivered", "partial"):
        target = _saved_output_target(source, _owned_result_fields(source, job_dir), job_dir)
        if target is not None:
            details["output_directory"] = str(target)
    return {
        "state": job_state.build_public_task_state(source),
        "details": details,
    }


def _output_mode_of(config) -> str:
    """burn 标志是旧配置的写法，统一折算成 outputMode。"""
    if not isinstance(config, dict):
        config = {}
    mode = config.get("outputMode")
    if mode is None:
        mode = "burn" if config.get("burn", True) else "srt"
    return mode


def _actual_output_mode(source: dict) -> str:
    return source.get("actual_output_mode") or _output_mode_of(source.get("config"))


def _is_pure_export(meta: dict) -> bool:
    """判断是否已有可用于继续保存的成品材料。"""
    if not isinstance(meta, dict):
        return False
    if meta.get("failure_kind") in ("invalid_export_material", "unconfirmed_output"):
        return False
    if _actual_output_mode(meta) not in DOCUMENT_MODES:
        return job_state.has_video_save(meta)
    if meta.get("partial_resume_action") == "accept" or meta.get("resume_action") == "save":
        return True
    # 中文直出若在定稿前中断，仅有识别缓存；仍走通常的缓存继续入口。
    if meta.get("failure_kind") in job_state.SAVE_FAILURE_KINDS:
        return False  # 新错误必须由可信定稿显式授权，不能只靠一句提示。
    if _actual_output_mode(meta) == "txt" or is_chinese_language(meta.get("recognized_language")):
        return False
    interrupted_save = (meta.get("status") == "interrupted" and meta.get("partial_resume_action") != "retry"
                        and meta.get("stage") in {"subtitle", "validate", "copy"})
    failure_kind = meta.get("failure_kind")
    error = meta.get("error")
    # 旧任务没有错误类型，保留两句历史提示的对应关系。
    failed_save = meta.get("status") == "error" and (
        (isinstance(failure_kind, str) and failure_kind in job_state.SAVE_FAILURE_KINDS)
        or (failure_kind is None and isinstance(error, str)
            and error.startswith(("保存成品到目标文件夹失败", "字幕成品已保存，本机项目档未能更新")))
    )
    return interrupted_save or failed_save


_INVALID_MATERIAL_MESSAGE = "任务里的定稿缺失或内容与记录不一致。请先查看日志，确认定稿是否完整。"
_UNCONFIRMED_MESSAGE = "处理已结束，但没有找到这次生成的成品。请先核对任务记录。"


def _checked_save_state(job_dir: Path, source: dict) -> dict:
    """启动续存、重启恢复、即时状态和公开查询使用相同的定稿检查。"""
    from .core.safe_archive import LARGE_ARCHIVE_MAX_BYTES, read_json_archive
    if source.get("status") in ("queued", "running"):
        return source
    save_failure = source.get("failure_kind") in (
        *job_state.SAVE_FAILURE_KINDS, "invalid_export_material", "unconfirmed_output")
    interrupted_save = (source.get("status") == "interrupted" and source.get("stage") in ("subtitle", "copy", "validate")
                        and "source_language" in (source.get("config") or {}) and not source.get("partial_resume_action"))
    if not (save_failure or interrupted_save or _is_pure_export(source)):
        return source
    # 旧的「保留原文」在用户确认之后才首次制作文件，不属于定稿交付重试。
    if source.get("partial_resume_action") == "accept" and source.get("resume_action") != "save":
        return source
    if not source.get("file_hash"):
        meta = read_json_archive(job_dir / "meta.json")
        if isinstance(meta, dict) and meta.get("run_id") == source.get("run_id"):
            source = {**source, "file_hash": meta.get("file_hash")}
    material = verified_export(job_dir, source)
    if (not material and _actual_output_mode(source) == "srt" and not source.get("export_id")
            and (source.get("resume_action") != "save" or source.get("assets") == ["translated_rows"])):
        # 旧任务的“保存中”字样不证明有完整译稿。只沿用能与快照逐句对应的缓存。
        checkpoint = _matching_checkpoint(job_dir, source)
        if checkpoint:
            folder = checkpoint[0].parent
            rows = read_json_archive(folder / "translated.json", max_bytes=LARGE_ARCHIVE_MAX_BYTES)
            snapshot = read_json_archive(folder / ".snapshot.json", max_bytes=LARGE_ARCHIVE_MAX_BYTES)
            if (valid_export_rows(rows) and isinstance(snapshot, dict)
                    and snapshot.get("source_bindings") == [{"id": str(r["id"]), "text": r["text"]} for r in rows]
                    and isinstance(snapshot.get("items"), dict)
                    and all(job_state.is_valid_saved_translation(r["zh"])
                            and snapshot["items"].get(str(r["id"])) == r["zh"].strip() for r in rows)):
                return dict(source, failure_kind="product_delivery_failed", error="完整译文仍在，可以换个位置继续保存字幕。",
                            resume_action="save", recovery_actions=["change_save_location"],
                            assets=["translated_rows"], missing_outputs=["srt"])
    mode = material["actual_output_mode"] if material else _actual_output_mode(source)
    files = verified_delivery(job_dir, source.get("run_id"), mode, material["results"] if material else source,
                              fallback=source.get("delivery"), checked_video=material and material["checked_video"],
                              receipt_only=not material)
    if not material and not save_failure:
        source = dict(source, failure_kind="invalid_export_material")
    recovery = save_recovery_fields(job_dir, source, mode, material, files)
    if material:
        recovery["export_id"] = material["export_id"]
    return {**source, **recovery, "stage": "copy" if material or files else "validate",
            "status": "interrupted" if source.get("status") == "interrupted" and material and not files else "error"}


def _delivery_candidates(
    job_id: str, run_id: str | None, config: dict, candidate: dict
) -> dict | None:
    """A12：交付资格闸门。够格才返回候选，不够格返回 None。

    burn / mux 的视频候选必须配一份可信、同 run、且在任务目录内的 SRT——
    没有字幕就谈不上"带字幕的成品"，视频不得单独进入交付事务。"""
    mode = _output_mode_of(config)
    if mode not in (*DOCUMENT_MODES, "burn", "mux"):
        return None
    verified = _verified_result_fields(job_id, run_id, candidate, output_ready=True, output_mode=mode)
    if not verified["output_ready"]:
        return None
    if mode in ("burn", "mux") and not verified["result_video"]:
        return None
    return {**verified, "output_mode": mode}


def _collect_api_secrets(value, secrets: set[str]) -> None:
    if isinstance(value, dict):
        raw_keys = value.get("apiKeys")
        if isinstance(raw_keys, list):
            for item in raw_keys:
                if isinstance(item, dict):
                    secret = item.get("key")
                    if isinstance(secret, str) and secret:
                        secrets.add(secret)
        for item in value.values():
            _collect_api_secrets(item, secrets)
    elif isinstance(value, list):
        for item in value:
            _collect_api_secrets(item, secrets)


def _sanitize_task_payload(value, secrets: set[str] | None = None):
    """Remove apiKeys and their values from every task-facing payload."""
    if secrets is None:
        secrets = set()
        _collect_api_secrets(value, secrets)
    if isinstance(value, dict):
        return {
            key: _sanitize_task_payload(item, secrets)
            for key, item in value.items()
            if key not in {"apiKeys", "partial_resume_action", *_PRIVATE_TASK_FIELDS}
        }
    if isinstance(value, list):
        return [_sanitize_task_payload(item, secrets) for item in value]
    if isinstance(value, str) and value in secrets:
        return ""
    return value


def _job_roots():
    return tuple(dict.fromkeys((JOBS_DIR, *(root / "jobs" for root in previous_data_roots()))))


def _job_entry(job_id: str) -> Path:
    for root in _job_roots():
        entry = root / job_id
        if os.path.lexists(entry):
            return entry
    return JOBS_DIR / job_id


def _valid_job_id(job_id: str) -> bool:
    return (bool(job_id) and job_id == job_id.rstrip(" .")
            and not any(char in job_id for char in '<>:"/\\|?*\0'))


def _validate_job_path(job_id: str):
    """跨历史目录查找任务，仍拒绝链接任务和越界编号。"""
    if not _valid_job_id(job_id):
        return None
    try:
        entry = _job_entry(job_id)
        if entry.is_symlink():
            return None
        resolved = entry.resolve()
        return resolved if resolved.parent == entry.parent.resolve() else None
    except (OSError, RuntimeError, ValueError):
        return None


def _confirmed_job_directory(entry: Path) -> Path:
    """核实目录本身没有链接，并取文件系统中的实际编号（包括大小写）。"""
    if is_link_or_reparse_point(entry.parent.lstat()):
        raise ValueError("任务目录根包含链接")
    directory = entry.parent.resolve(strict=True) / entry.name
    info = direct_path_stat(directory)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("任务路径不是目录")
    for child in directory.parent.iterdir():
        if child.name.casefold() == entry.name.casefold() and os.path.samestat(child.lstat(), info):
            return child
    raise ValueError("任务目录与编号不符")

# ── v2.04: Memory-resident hash index (built at startup, O(1) lookup forever) ──
# v2.09: key changed from file_hash → task_key (file_hash + config_hash)
GLOBAL_HASH_INDEX = {}   # task_key → {job_id, status, config, file_hash}
JOB_ID_TO_HASH = {}      # job_id → task_key  (reverse lookup for O(1) status updates)


def _config_hash(cfg: dict) -> str:
    # Normalize outputMode: derive from burn flag for backward compat
    _output_mode = cfg.get("outputMode")
    if _output_mode is None:
        _output_mode = "burn" if cfg.get("burn", True) else "srt"
    relevant = {
        "model": cfg.get("model", ""),
        "subtitles": cfg.get("subtitles", ""),
        "burn": cfg.get("burn", False),
        "outputMode": _output_mode,
        "style": cfg.get("style", {}),
        "savePath": "" if cfg.get("savePath") == LEGACY_OUTPUT else cfg.get("savePath") or "",
        "transcriptionTier": cfg.get("transcriptionTier", "standard"),
        "source_language": cfg.get("source_language") or "auto",
    }
    if _output_mode == "txt" and cfg.get("txt_content") == "source":
        relevant["txt_content"] = "source"  # 旧的译文 TXT 不能命中新原文任务。
    raw = json.dumps(relevant, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def _task_key(file_hash: str, cfg: dict) -> str:
    return f"{file_hash}_{_config_hash(cfg)}"




def _register_job_index(task_key: str, entry: dict, *, prefer=False) -> None:
    """同一指纹可有多张旧卡。主键负责新提交去重，每张旧卡保留独立索引。"""
    jid = entry["job_id"]
    primary = GLOBAL_HASH_INDEX.get(task_key)
    index_key = task_key
    if primary is not None and primary["job_id"] != jid:
        if prefer:
            other = primary["job_id"]
            other_key = f"{task_key}:{other}"
            GLOBAL_HASH_INDEX[other_key] = primary
            JOB_ID_TO_HASH[other] = other_key
        else:
            index_key = f"{task_key}:{jid}"
    previous_key = JOB_ID_TO_HASH.get(jid)
    if previous_key and previous_key != index_key:
        _cleanup_hash_index(jid)
    GLOBAL_HASH_INDEX[index_key] = entry
    JOB_ID_TO_HASH[jid] = index_key


# 这里只列接入平台。具体型号由当前账户提供，公共目录只补说明。
LLM_BACKEND_LIST = [
    {"id": "claude", "name": "Claude"}, {"id": "gpt", "name": "GPT"},
    {"id": "gemini", "name": "Gemini"}, {"id": "deepseek", "name": "DeepSeek"},
    {"id": "doubao", "name": "豆包"}, {"id": "glm", "name": "GLM"},
    {"id": "custom", "name": "自定义平台 (OpenAI 兼容)"},
]


# 三态用一份快照发布，健康查询可在自检线程执行期间直接返回。
_startup_status = ("checking", None)
_last_prepare_inventory = None


def _run_startup_checks():
    global _startup_status
    _log.warning("正在执行启动环境自检")
    try:
        environment = get_env()
        required = {key: info for key, info in environment.items()
                    if key not in {"cuda_component", "model_repair"}}
        _log.warning("启动健康检查: %s", health_summary_line(required))
        missing = missing_checks(required)
        if missing:
            _log.warning("启动健康检查: 以下未就绪 → %s", ", ".join(missing))
        _startup_status = ("complete", environment)
    except Exception:
        _log.exception("启动环境自检执行失败")
        _startup_status = ("failed", None)
        return
    cuda = environment.get("cuda_component", {})
    if cuda.get("status") == "enabled" and cuda.get("compat_tag"):
        # 先发布自检结果。只有主后台实际启用了新包，才清理旧包。
        from .prepare_manager import _clean_old_cuda_packs
        _clean_old_cuda_packs(cuda["compat_tag"])


@app.on_event("startup")
async def startup():
    global _startup_status
    start_global_logging(settings_root() / "logs")
    _startup_status = ("checking", None)

    # ── 1. Scan all historical jobs once → build GLOBAL_HASH_INDEX + JOB_ID_TO_HASH ──
    _scan_jobs_into_index()

    # ── 3. Store main event loop for worker_manager reader threads ──
    worker_manager.set_main_loop(asyncio.get_running_loop())
    _log.info("Server Python: %s", sys.executable)

    # ── 4. 同步 .version 缓存文件（供外部工具读取）──
    from .core.safe_archive import read_json_archive, write_json_archive
    version_file = legacy_data_root() / ".version"
    current = read_json_archive(version_file, max_bytes=8192)
    if not isinstance(current, dict):
        current = {}

    _detected = _detect_version()
    if current.get("version") != _detected:
        import datetime
        version_data = {
            "version": _detected,
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
            "last_compatible_version": current.get("version", "unknown"),
        }
        if not write_json_archive(version_file, version_data, indent=2):
            _log.warning("版本缓存无法安全更新，原有文件已保留。")

    # ── 5. Cache auto-cleanup: delete intermediate files older than 30 days ──
    # Final outputs (output.srt, burned *.mp4) are never auto-deleted.
    threading.Thread(target=_cleanup_old_cache, daemon=True).start()

    def check_then_refresh():
        _run_startup_checks()
        # 先发布本地检查结果，公开型号资料的网络请求不参与首页就绪判定。
        model_cache.refresh_catalog()

    threading.Thread(target=check_then_refresh, daemon=True).start()


def _is_unfinished_download(meta: dict) -> bool:
    """链接任务、记录里还没有原视频地址（下载完成才写，见 source_ready）、也没有成品。"""
    config = meta.get("config") if isinstance(meta.get("config"), dict) else {}
    return (bool(config.get("source_url")) and not meta.get("source_path")
            and not job_state.can_retry_link_download(meta)
            and not (meta.get("run_kind") == "download_retry" and meta.get("stage") == "download")
            and meta.get("status") not in ("done", "partial"))


def _link_download_recovery(job_dir: Path, meta: dict) -> dict:
    """音频未完成时保留已落盘的画面，继续交给已有的一键下载重试。"""
    config = meta.get("config")
    url = config.get("source_url") if isinstance(config, dict) else None
    stage = meta.get("stage")
    if not isinstance(url, str) or not url or stage not in (None, "", "download"):
        return {}
    from .core.video_downloader import legacy_download_picture, recorded_download_picture

    picture = recorded_download_picture(job_dir, url)
    if picture is None and stage == "download":
        # 旧版在音频返回后才更新源地址。若已有可信的任务内地址，也可按旧规则重试。
        local = _source_video(meta)
        if local is not None and _result_path_in_job(str(local), job_dir):
            picture = local
    fields = {"stage": "download", "run_kind": "download_retry"}
    if picture is not None:
        return {**fields, "source_path": str(picture)}
    return fields if legacy_download_picture(job_dir) is not None else {}


def _moved_job_file(value, job_dir: Path, historical_roots) -> str | None:
    """只重定位原属同一任务目录、且已随缓存搬过去的文件。"""
    if not isinstance(value, str) or not Path(value).is_absolute():
        return None
    from .output_artifacts import is_inside
    try:
        old_file = Path(value).resolve()
        for root in historical_roots:
            old_job = (root / "jobs" / job_dir.name).resolve()
            if old_job == job_dir.resolve() or not old_file.is_relative_to(old_job):
                continue
            candidate = job_dir / old_file.relative_to(old_job)
            if candidate.is_file() and is_inside(candidate, job_dir):
                return str(candidate.resolve())
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _scan_jobs_into_index(roots=None) -> None:
    """扫描历史任务目录，重建内存索引。

    A11：软链接的任务目录一律跳过——顺着它读写会落到任务根目录之外。"""
    seen = set()
    historical_roots = previous_data_roots()
    for root in _job_roots() if roots is None else roots:
        try:
            jobs = list(root.iterdir())
        except OSError:
            continue
        for job_dir in jobs:
            if job_dir.name in seen or job_dir.is_symlink() or not job_dir.is_dir():
                continue
            seen.add(job_dir.name)
            meta_path = job_dir / "meta.json"
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                fh = meta.get("file_hash")
                if not fh:
                    continue
                if _is_unfinished_download(meta) and not _link_download_recovery(job_dir, meta):
                    # 没有已完成画面、失败卡或原卡重试的首轮下载沿用原清理规则。
                    if runtime_paths.installed_data_dir() is not None:
                        _remove_job_files(job_dir, job_dir)
                    else:
                        shutil.rmtree(job_dir, ignore_errors=True)
                    continue
                jid = job_dir.name
                moved = {
                    key: new_path for key in ("source_path", "result_srt", "result_txt", "result_video")
                    if (new_path := _moved_job_file(meta.get(key), job_dir, historical_roots))
                }
                if moved:
                    meta.update(moved)
                    _write_json_atomic(meta_path, meta)
                # P346: reconcile status after restart AND persist back to disk
                status = _reconcile_job_status_on_disk(job_dir, meta)
                if any(key in meta for key in _META_TRANSIENT_FIELDS):
                    _write_json_atomic(meta_path, meta)

                if status == "partial":
                    snapshot = _partial_snapshot_from_disk(job_dir, meta)
                    meta.update(snapshot)
                    if (
                        snapshot.get("snapshot_source") == "cache_recomputed"
                        and not snapshot.get("snapshot_incomplete")
                    ):
                        _write_json_atomic(meta_path, meta)

                cfg = meta.get("config", {})
                # Always recompute with current _config_hash so that hash function
                # changes (e.g. new fields added) don't break dedup for old jobs.
                tk = _task_key(fh, cfg)
                index_entry = {
                    "job_id": jid, "status": status,
                    "config": cfg, "file_hash": fh,
                    **{
                        key: meta.get(key)
                        for key in (
                            "output_ready", "segment_count", "success_count",
                            "failed_count", "failed_keys", "retry_count",
                            "consecutive_no_progress", "recovered_count",
                            "primary_failure_kind", "failure_kind_counts",
                            *_RESULT_FIELDS, "delivery",
                        )
                        if key in meta
                    },
                    **_restored_from_meta(meta),
                }
                if _SOUND_REFERENCE_FIELD in index_entry:
                    if isinstance(index_entry[_SOUND_REFERENCE_FIELD], dict):
                        index_entry[_SOUND_REFERENCE_FIELD] = (
                            _normalize_sound_reference(
                                index_entry[_SOUND_REFERENCE_FIELD]
                            )
                        )
                    else:
                        index_entry.pop(_SOUND_REFERENCE_FIELD, None)
                _register_job_index(tk, index_entry, prefer=roots is not None)
            except Exception:
                pass


@app.on_event("shutdown")
async def shutdown():
    try:
        worker_manager.shutdown_all()
    finally:
        stop_global_logging()


def _cleanup_old_cache():
    """Delete intermediate cache files not accessed for 30+ days. Never touches final outputs."""
    import time as _time
    _INTERMEDIATE = {"audio.wav", "transcript.json", "translated.json"}
    _CUTOFF = 30 * 24 * 3600  # 30 days in seconds
    now = _time.time()
    from .core.checkpoint import is_safe_cache_path
    try:
        for job_dir in JOBS_DIR.iterdir():
            # A11: 任务目录、cache 根、版本目录、待删文件——任一是软链接就整条跳过。
            # 这里每次启动后台静默运行，已实测复现过任务目录外的越界删除。
            if not is_safe_cache_path(job_dir) or not job_dir.is_dir():
                continue
            meta_path = job_dir / "meta.json"
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            if meta.get("status") != "done":
                continue
            # Walk cache subdirectories
            cache_root = job_dir / "cache"
            if is_safe_cache_path(cache_root) and cache_root.is_dir():
                for hash_dir in cache_root.iterdir():
                    if not is_safe_cache_path(hash_dir) or not hash_dir.is_dir():
                        continue
                    for f in hash_dir.iterdir():
                        if not is_safe_cache_path(f) or not f.is_file():
                            continue
                        if f.name in _INTERMEDIATE or f.suffix == ".ass":
                            try:
                                if now - f.stat().st_mtime > _CUTOFF:
                                    runtime_paths.remove_cache_file(f, meta.get("source_path"))
                            except OSError:
                                pass
    except Exception:
        pass


@app.get("/api/health")
def health(include_environment: bool = False):
    startup_state, environment = _startup_status
    result = {"ok": True, "version": _detect_version(), "startup": startup_state}
    if include_environment and environment is not None:
        result["environment"] = environment
    if _DESKTOP_TOKEN:
        # 桌面探测必须确认应答来自自己启动的后台。普通浏览器仍可读健康状态。
        result["desktop"] = True
    return result


# V3.10 暂停激活。V4 恢复时只需打开这里，设备绑定和离线验证保留在 license_client。
LICENSE_GATE_ENABLED = False


@app.get("/api/license/status")
def license_status():
    if not LICENSE_GATE_ENABLED:
        return {"license_gate_enabled": False, "enforced": False, "activated": True, "reason": "not_enforced"}
    return {**license_client.get_license_status(), "license_gate_enabled": True}


@app.post("/api/license/activate")
def license_activate(payload: dict):
    if not LICENSE_GATE_ENABLED:
        return {"ok": True, **license_status()}
    status, data = license_client.activate_license(payload.get("activation_code"), _detect_version())
    return JSONResponse(data, status_code=status)


def _require_license():
    status = license_status()
    if status["enforced"] and not status["activated"]:
        return JSONResponse({"error": "license_required", "detail": "请先输入内测激活码完成激活。"},
                            status_code=403)


@app.get("/api/hardware")
def hardware():
    from .core.hardware_detector import detect_hardware, TIERS
    if sys.platform == "win32" and is_frozen():
        from .model_registry import cuda_startup_result
        hw = detect_hardware(desktop_cuda=cuda_startup_result["status"] == "enabled")
    else:
        hw = detect_hardware()
    hw["tiers"] = TIERS
    return hw


def _detect_version() -> str:
    """Read version from pyproject.toml (single source of truth)."""
    return read_app_version(pyproject_path())


@app.get("/api/env")
def get_env(simulate: str = ""):
    """Return environment status. ?simulate=noffmpeg,nowhisper to fake missing deps for testing."""
    global _startup_status
    from .model_registry import cuda_component_status, current_whisper_model, model_repair_status
    data = check_all()
    selected = current_whisper_model()
    whisper = data.get("whisper", {})
    if isinstance(whisper.get("models"), list):
        ready = selected in whisper["models"]
        data["whisper"] = {**whisper, "model_ready": ready,
                           "installed": ready and bool(whisper.get("installed"))}
    cuda = cuda_component_status()
    if cuda.get("available"):
        data["cuda_component"] = cuda
    sims = simulate.split(",") if simulate else []
    if "noffmpeg" in sims:
        data["ffmpeg"] = {"installed": False, "has_libass": False, "path": None}
    elif "nolibass" in sims:
        _sim_path = r"C:\ffmpeg\bin\ffmpeg.exe" if __import__("sys").platform == "win32" else "/usr/local/bin/ffmpeg"
        data["ffmpeg"] = {"installed": True, "has_libass": False, "path": _sim_path}
    if "nowhisper" in sims:
        # 模拟运行组件在、选中的模型缺失。准备还是修复由已有下载记录决定。
        data["whisper"] = {"installed": False, "installed_pkg": True,
                           "model_ready": False, "models": []}
    if data.get("ffmpeg", {}).get("installed") is False:
        data["ffmpeg"]["bundled"] = is_frozen()
    data["model_repair"] = model_repair_status(data, selected)
    if not simulate:
        _startup_status = ("complete", data)
    return data


# ── Model download ──

def _has_running_jobs() -> bool:
    """任务在成品复制、刷盘并登记终态之前一直处于运行中。"""
    if worker_manager.has_pending_work():
        return True
    with _JOB_INDEX_LOCK:
        indexed = tuple(GLOBAL_HASH_INDEX.values())
        live = JOBS.copy()
    statuses = ("queued", "running")
    return (any(job.get("status") in statuses for job in live.values())
            or any(entry.get("status") in statuses for entry in indexed
                   if entry.get("job_id") not in live))


@app.get("/api/models/status")
def model_status():
    """Whisper 各型号下载状态（旧消费方）+ 四模型准备/修复通道（C3.5）。"""
    global _last_prepare_inventory
    from .model_manager import get_model_status
    from .model_registry import current_whisper_model
    from .prepare_manager import get_prepare_action, get_prepare_status
    result = get_model_status()
    prepare = result["prepare"] = get_prepare_status()
    result["required_bytes"] = sum(model["size_bytes"] for model in prepare.get("models", {}).values()
                                   if not model.get("ready", False))
    try:
        result["disk_free_bytes"] = shutil.disk_usage(data_root()).free
    except OSError:
        result["disk_free_bytes"] = None
    selected = current_whisper_model()
    _, environment = _startup_status
    if environment and prepare.get("models") and not prepare.get("running") and not (prepare.get("repair") or {}).get("repairing"):
        models = prepare.get("models", {})
        inventory = (selected, tuple((k, v["ready"]) for k, v in models.items()), prepare.get("phase"))
        if (_last_prepare_inventory is not None and inventory != _last_prepare_inventory
                or _last_prepare_inventory is None and prepare.get("phase") in ("ready", "accepted")):
            environment = get_env()
        _last_prepare_inventory = inventory
    result["prepare_action"] = (get_prepare_action(environment, whisper_model_id=selected)
                                if environment is not None else None)
    return result


@app.get("/api/data-directory")
def get_data_directory():
    from .config_manager import data_directory_status
    return data_directory_status()


def _allow_data_directory_change(request: Request) -> bool:
    host = request.headers.get("host", "").lower().split(":", 1)[0]
    return (host in {"127.0.0.1", "localhost"}
            and request.headers.get("x-video-subber-action") == "change-data-directory")


@app.post("/api/data-directory/output")
def check_output_directory(payload: dict, request: Request):
    from .config_manager import validate_output_choice
    if not _allow_data_directory_change(request):
        return JSONResponse({"error": "不允许执行此操作"}, status_code=403)
    try:
        path = validate_output_choice(payload.get("path"))
    except (ValueError, RuntimeError) as exc:
        _log.debug("成品目录检查失败", exc_info=True)
        return JSONResponse({"error": str(exc)}, status_code=400)
    except OSError:
        _log.warning("无法写入成品目录", exc_info=True)
        return JSONResponse({"error": "成品目录无法写入，请改选其他文件夹。"}, status_code=400)
    return {"savePath": path}


@app.put("/api/data-directory")
def change_data_directory(payload: dict, request: Request):
    from .config_manager import set_data_directory
    from .prepare_manager import _MODEL_OP_LOCK, _prepare, _repair_state
    from .model_manager import downloads_in_progress

    global JOBS_DIR
    if not _allow_data_directory_change(request):
        return JSONResponse({"error": "不允许执行此操作"}, status_code=403)
    with _MODEL_OP_LOCK:
        if (_has_running_jobs() or _prepare["running"]
                or _repair_state.get("repairing") or downloads_in_progress()):
            return JSONResponse({"error": "请等当前任务或下载结束后再更改目录。"}, status_code=409)
        try:
            status = set_data_directory(payload.get("root"))
        except (ValueError, OSError, RuntimeError) as exc:
            _log.warning("更改数据目录失败", exc_info=True)
            user_log.warning("未能更改数据目录，请检查目录位置和权限。")
            return JSONResponse({"error": str(exc)}, status_code=400)
        new_jobs = Path(status["jobs"])
        if JOBS_DIR != new_jobs:
            JOBS_DIR = new_jobs
            _scan_jobs_into_index((JOBS_DIR,))
        return status


@app.post("/api/prepare")
def api_prepare(payload: dict = None):
    """一键准备：检测四模型，缺哪个下哪个。幂等，重复调用只补缺失项。"""
    from .prepare_manager import start_prepare
    whisper_model_id = (payload or {}).get("model")
    cuda_only = (payload or {}).get("cuda_only") is True
    if not cuda_only:
        from .config_manager import data_directory_status
        folders = data_directory_status(include_cuda=False)
        if folders["error"]:
            user_log.warning("运行环境准备未能开始：%s", folders["error"])
            return JSONResponse({"error": folders["error"]}, status_code=400)
    return start_prepare(whisper_model_id=whisper_model_id, cuda_only=cuda_only)


@app.post("/api/prepare/stop")
def api_prepare_stop():
    """停止当前准备下载，保留已下载部分。"""
    from .prepare_manager import stop_prepare
    return stop_prepare()


@app.post("/api/repair")
def api_repair(payload: dict = None):
    """一键修复：文件级优先 + 整模型兜底。运行中任务时拒绝（P316）。"""
    if _has_running_jobs():
        return {"error": "当前有任务正在进行，请等任务完成后再修复"}
    from .prepare_manager import repair_model, start_repair
    payload = payload or {}
    if payload.get("target") is None:
        return start_repair(whisper_model_id=payload.get("model"))
    return repair_model(target=payload.get("target"),
                        whisper_model_id=payload.get("model"))


@app.post("/api/prepare/accept")
def api_accept_current_state():
    from .prepare_manager import accept_current_state
    return accept_current_state()


@app.post("/api/models/download/{model_id}")
def model_download(model_id: str):
    """开始下载指定模型。"""
    from .prepare_manager import start_model_download_if_idle
    return start_model_download_if_idle(model_id)


@app.delete("/api/models/download/{model_id}")
def model_cancel(model_id: str):
    """停止正在下载的模型。"""
    from .model_manager import cancel_download
    return cancel_download(model_id)


@app.delete("/api/models/{model_id}")
def model_delete(model_id: str):
    """删除本应用自管目录里已下载的模型。

    运行中任务时拒绝（P316）；一键准备/修复进行中也拒绝（P2：避免与整模型
    修复并发 rmtree/下载/写 manifest 同一目录）。
    """
    if _has_running_jobs():
        return {"error": "当前有任务正在进行，请等任务完成后再删除模型"}
    from .prepare_manager import delete_model_if_idle
    return delete_model_if_idle(model_id)


@app.get("/api/backends")
def get_backends():
    """Return available LLM platforms."""
    return {"llm": LLM_BACKEND_LIST}


# 匹配完整型号片段和紧跟版本号的家族名，避免将 swan、wanxiang 等对话型号一起移走。
_OTHER_MODEL = re.compile(
    r"(?<![a-z0-9])(?:image|dall[-_]?e|flux|midjourney|stable[-_]diffusion|imagen|cogview|kolors|recraft|"
    r"video|sora|veo|kling|runway|wanx?|seedance|luma|pika|vidu|hailuo|"
    r"tts|whisper|audio|speech|asr|music|transcribe|voice|stt|embed|(?:text)?embeddings?|rerank(?:er)?|moderation|bge)"
    r"(?![a-z])", re.IGNORECASE,
)


def _curate_model_ids(platform, ids, *, other_models=None):
    out = []
    seen = set()
    for mid in ids:
        if not isinstance(mid, str) or not mid or mid in seen:
            continue
        seen.add(mid)
        if platform == "custom":
            row = {"id": mid, "name": mid, "input_capacity": None}
            if _OTHER_MODEL.search(mid):
                if other_models is not None:
                    other_models.append(row)
            else:
                out.append(row)
            continue
        info = model_cache.model_record(platform, mid)
        if not info and platform == "gpt" and mid.startswith((
            "text-embedding-", "whisper-", "tts-", "dall-e-", "gpt-image-", "sora-",
            "omni-moderation-", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "gpt-4o-mini-tts",
        )):
            continue
        if info.get("text") is False or model_cache.is_retired(platform, mid, info):
            continue
        price = info.get("price")
        name = info.get("name") or mid
        if name != mid:
            name = f"{name} · {mid}"
        label = {"free": "免费", "paid": "付费"}.get(price)
        if label:
            name += f"（{label}）"
        if info.get("deprecated"):
            name += "（已标记弃用）"
        capacity = info.get("input_capacity")
        if capacity:
            name += f" · 输入上限 {capacity:,}"
        out.append({"id": mid, "name": name, "price": price, "input_capacity": capacity})
    return out


# ⑦.5 R4：门口测试每个 Key 最多等 15 秒。底层请求自带 120 秒超时，代理把请求吞掉时
# 按钮会转圈好几分钟；这里到点就按「连不上」报给用户，没回来的请求留在后台自己结束。
_GATE_PROBE_SECONDS = 15
_GATE_POOL = None


def _gate_probe(fn, deadline):
    import concurrent.futures
    import time as _time

    global _GATE_POOL
    remaining = deadline - _time.monotonic()
    if remaining <= 0:
        raise TimeoutError("门口测试超过时限")
    if _GATE_POOL is None:
        _GATE_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="llm-gate")
    try:
        return _GATE_POOL.submit(fn).result(timeout=remaining)
    except concurrent.futures.TimeoutError as error:
        raise TimeoutError("门口测试超过时限") from error


_GATE_JSON_SYSTEM = "你是连接测试。只输出一个 JSON 对象，不要输出其他文字。"
_GATE_JSON_PROMPT = 'Return exactly this JSON object: {"ok": true}'
_GATE_TRANSLATE_PROMPT = "把 hello 翻译成中文，只输出译文。"


def _current_api_keys() -> list:
    """P512：Key 只住在本机设置文件一个地方；开始 / 继续 / 重试 / 重新开始 / 门口检测
    都在收到请求的那一刻来这里读，网页不再替后台记 Key、递 Key。"""
    from .config_manager import load_config
    keys = load_config().get("apiKeys")
    return keys if isinstance(keys, list) else []


@app.post("/api/llm-gate")
def llm_gate(payload: dict | None = None):
    """P512 门口检测（点开始 / 继续 / 重试 / 重新开始前）：只测设置文件里的 Key。
    请求里带了 Key 也不看——和紧接着的运行读的是同一个设置文件（A12-3）。"""
    if not payload or "apiKeys" not in payload or payload.get("outputMode") in (*DOCUMENT_MODES, *VIDEO_MODES):
        # 旧首页发空请求，新首页可带输出方式。此时还不知道是否有可用译文。
        return {"ok": True, "translate_only": False, "kind": "deferred", "platform": ""}
    return _probe_api_keys(_current_api_keys())


@app.post("/api/llm-test")
def test_llm_connection(payload: dict):
    """设置抽屉里填 Key / 换平台 / 换模型时的实时检测：测用户手里正在填的这个 Key
    （P512 §8-1：它问的是「这个 Key 好不好」，不是运行用哪个 Key）。"""
    entries = payload.get("apiKeys") if isinstance(payload, dict) else None
    return _probe_api_keys(entries if isinstance(entries, list) else [])


def _probe_api_keys(entries: list):
    """D-1 C1 检测一组 Key。

    与任务用同一个构造函数 `_build_llm_backends`、同一份 Key 列表、同一顺序。
    先测断句润色用的 JSON 请求路（`translate_raw_json`），某个 Key 通了即放行；
    JSON 路结构性不通（请求被拒 / 认不出的错）而翻译路通 → 「只能翻译」（第 7 条，
    Claude、Gemini 的情况）。网络类失败先对同一 Key 再测一次，偶发一次不误报。
    返回里不带 Key。
    """
    from backend.translation import orchestrator as _orch
    from backend.translation.base import classify_translation_failure
    from backend.translation.paid_request import RECOVERABLE_KINDS, platform_label

    backends = _orch._build_llm_backends(entries)
    if not backends:
        retired = any(
            isinstance(e, dict) and isinstance(e.get("model"), str) and e.get("key")
            and model_cache.is_retired(str(e.get("platform", "")).strip().lower(), e["model"].strip())
            for e in entries
        )
        return {"ok": False, "translate_only": False, "kind": "model_retired" if retired else "no_key", "platform": ""}

    import time as _time

    def json_kind(backend, deadline):
        try:
            _gate_probe(lambda: backend.translate_raw_json(
                _GATE_JSON_PROMPT, system_prompt=_GATE_JSON_SYSTEM), deadline)
        except Exception as error:
            kind = classify_translation_failure(error)
            _log.warning("门口测试 JSON 路不通: backend=%s kind=%s", backend.name, kind)
            return kind
        return None

    first_kind = None
    translate_only_backend = None
    for backend in backends:
        deadline = _time.monotonic() + _GATE_PROBE_SECONDS
        kind = json_kind(backend, deadline)
        if kind in RECOVERABLE_KINDS and kind != "timeout":
            kind = json_kind(backend, deadline)
        if kind is None:
            return {"ok": True, "translate_only": False, "kind": None,
                    "platform": platform_label(backend.name)}
        first_kind = first_kind or kind
        if kind in RECOVERABLE_KINDS or kind == "auth":
            continue
        try:
            result = _gate_probe(lambda: backend.translate_raw(
                _GATE_TRANSLATE_PROMPT, max_tokens=32), deadline)
        except Exception:
            result = None
        if (result is not None and not getattr(result, "failure_kind", None)
                and (result.translated or [""])[0].strip()):
            translate_only_backend = translate_only_backend or backend
    if translate_only_backend is not None:
        return {"ok": False, "translate_only": True, "kind": first_kind,
                "platform": platform_label(translate_only_backend.name)}
    return {"ok": False, "translate_only": False, "kind": first_kind,
            "platform": platform_label(backends[0].name)}


@app.post("/api/llm-models")
def list_llm_models(payload: dict):
    """只列这个账户返回的型号，公共目录补资料；失败时仍可手填。"""
    import urllib.error
    import urllib.parse
    import urllib.request

    platform = str(payload.get("platform") or "").strip().lower()
    key = str(payload.get("key") or "").strip()
    endpoint = str(payload.get("endpoint") or "").strip()
    selected = str(payload.get("model") or "").strip()
    status = "retired" if selected and model_cache.is_retired(platform, selected) else None
    def result(ids=(), error=None):
        other = []
        models = _curate_model_ids(platform, ids, other_models=other)
        return {"models": models, "error": error, "selected_status": status,
                **({"other_models": other} if platform == "custom" else {})}

    if not key:
        return result(error="no_key")
    if platform == "claude":
        base = "https://api.anthropic.com/v1/models?limit=1000"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    elif platform == "gemini":
        base = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"
        headers = {"x-goog-api-key": key}
    else:
        api = {
            "gpt": "https://api.openai.com/v1", "deepseek": "https://api.deepseek.com/v1",
            "doubao": "https://ark.cn-beijing.volces.com/api/v3",
            "glm": "https://open.bigmodel.cn/api/paas/v4", "custom": endpoint,
        }.get(platform)
        if not api:
            return result(error="no_endpoint")
        if not _verify_safe_url(api):
            return result(error="unsafe_endpoint")
        base = api.rstrip("/").removesuffix("/chat/completions") + "/models"
        headers = {"Authorization": f"Bearer {key}"}

    ids, cursors = [], set()
    url = base
    try:
        while True:
            req = urllib.request.Request(url, headers={**headers, "User-Agent": "TingMo"})
            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.load(response)
            if platform == "gemini":
                ids.extend(m["name"].removeprefix("models/") for m in data["models"]
                           if "generateContent" in (m.get("supportedGenerationMethods") or []))
                cursor, param = data.get("nextPageToken"), "pageToken"
            else:
                ids.extend(m.get("id") for m in data["data"])
                cursor = data.get("last_id") if platform == "claude" and data.get("has_more") else None
                param = "after_id"
            if not cursor or cursor in cursors:
                break
            cursors.add(cursor)
            url = base + "&" + urllib.parse.urlencode({param: cursor})
    except urllib.error.HTTPError as exc:
        return result(error=f"http_{exc.code}")
    except (OSError, ValueError, TypeError, AttributeError, KeyError, http.client.HTTPException):
        return result(error="fetch_failed")
    return result(ids)


@app.get("/api/config")
def get_config():
    """返回用户设置，旧文件里的废弃键不往外送。"""
    from .config_manager import load_config
    cfg = load_config()
    for _key in _DROPPED_CONFIG_KEYS:
        cfg.pop(_key, None)
    return cfg



@app.get("/api/source-languages")
def source_languages():
    from .config_manager import COMMON_SOURCE_LANGUAGES, SUPPORTED_SOURCE_LANGUAGES
    return {"common": COMMON_SOURCE_LANGUAGES, "supported": SUPPORTED_SOURCE_LANGUAGES}


@app.post("/api/timing/material-selected")
def log_material_selection(payload: dict):
    kind, time_ms = payload.get("kind"), payload.get("time_ms")
    if kind not in ("file", "drop", "link") or type(time_ms) is not int or time_ms < 0:
        return JSONResponse({"error": "素材选择时间点无效"}, status_code=400)
    _log.info("tm_perf material.selected kind=%s time_ms=%d", kind, time_ms)
    return {"ok": True}


@app.post("/api/preferences")
def save_preferences(payload: dict):
    from .config_manager import save_manual_preferences
    try:
        return save_manual_preferences(output_mode=payload.get("outputMode"),
                                       source_language=payload.get("source_language"))
    except (ValueError, RuntimeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except OSError:
        return JSONResponse({"error": "无法保存首页偏好，请检查磁盘空间或文件权限。"}, status_code=500)


@app.post("/api/config")
async def save_settings_snapshot(payload: dict):
    return _save_settings(payload, preserve_preferences=True)


@app.put("/api/config")
async def save_config(payload: dict):
    # 旧设置页仍允许手选输出。3A 在已有首页偏好时同样保护它。
    return _save_settings(payload, preserve_preferences=False)


def _save_settings(payload: dict, *, preserve_preferences: bool):
    """保存用户设置。"""
    from .config_manager import save_config
    # 旧前端、旧配置文件里可能还带着已废弃的键，不许再写回磁盘。
    for _key in _DROPPED_CONFIG_KEYS:
        payload.pop(_key, None)
    try:
        if preserve_preferences:
            save_config(payload, preserve_preferences=True)
        else:
            save_config(payload)
    except (ValueError, RuntimeError) as exc:
        _log.debug("设置未保存", exc_info=True)
        return JSONResponse({"error": str(exc)}, status_code=400)
    except OSError:
        _log.warning("无法写入设置", exc_info=True)
        return JSONResponse({"error": "无法保存设置，请检查磁盘空间和文件权限。"}, status_code=500)
    return {"ok": True}


# ── v2.04: Memory index helpers ──

def _update_hash_index(job_id: str, status: str, fields: dict | None = None):
    """O(1) status sync to GLOBAL_HASH_INDEX via JOB_ID_TO_HASH reverse lookup."""
    tk = JOB_ID_TO_HASH.get(job_id)
    if tk and tk in GLOBAL_HASH_INDEX:
        if fields:
            GLOBAL_HASH_INDEX[tk].update(fields)
        GLOBAL_HASH_INDEX[tk]["status"] = status


_META_TRANSIENT_FIELDS = frozenset({
    "_logged_status_error", "current_action",
    "current_state", "activity", "display_message", "message", "detail",
    "action_error",
    "engine_status", "transcription_phase", "substage", "completed_segments", "total_segments",
    "audio_total_duration", "audio_processed_duration", "duration_reliable",
    "audio_remaining_duration", "elapsed_seconds", "transcription_started_at",
    "transcription_status", "progress", "whisper_attempt", "transcription_progress_revision", "process_alive",
})


def _write_json_atomic(path: Path, payload: dict) -> None:
    if path.name == "meta.json":
        payload = {
            key: value for key, value in payload.items()
            if key not in _META_TRANSIENT_FIELDS
        }
        config = payload.get("config")
        if isinstance(config, dict) and "apiKeys" in config:
            payload["config"] = {key: value for key, value in config.items() if key != "apiKeys"}
    if runtime_paths.installed_data_dir() is not None:
        from .core.safe_archive import write_json_archive
        if not write_json_archive(path, payload, chmod=0o600, raise_oserror=True):
            raise OSError("无法安全保存任务记录，原文件已保留。")
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _persist_job_status(
    job_id: str,
    status: str,
    fields: dict | None = None,
    *,
    clear_partial_action: bool = False,
):
    """Write job status to disk AND sync memory index."""
    meta_path = _job_entry(job_id) / "meta.json"
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (status in _TERMINAL_STATUSES and fields and fields.get("run_id")
                and fields["run_id"] != meta.get("run_id")):
            return False
        meta["status"] = status
        if fields:
            meta.update(fields)
        if status in ("queued", "running", "done", "partial"):
            meta.pop("error", None)
        if clear_partial_action:
            meta.pop("partial_resume_action", None)
        _write_json_atomic(meta_path, meta)
        with _JOB_INDEX_LOCK:
            _update_hash_index(job_id, status)
        return True
    except Exception as exc:
        _log_status_error(job_id, (fields or {}).get("run_id"), exc, pending=fields)
        return False


def _has_valid_final_outputs(job_dir: Path, meta: dict) -> bool:
    """P388: 结果必须先属于当前轮次，才轮得到检查文件是否有效。"""
    from .output_artifacts import is_valid_media_file

    owned = _owned_result_fields(meta, job_dir)
    mode = _actual_output_mode(meta)
    doc_mode = document_format(mode)
    document = owned[f"result_{doc_mode}"]
    if not document or not is_valid_document_file(Path(document), job_dir, doc_mode):
        return False
    if mode in DOCUMENT_MODES:
        return True
    if mode in ("burn", "mux"):
        return is_valid_media_file(
            Path(owned["result_video"] or ""), job_dir
        )
    return False


def _matches_export_checkpoint(job_dir: Path, meta: dict, data: dict, input_hash: str, *, checked_video=None) -> bool:
    """纯保存完成凭据须与同一任务的成品和原始内容身份一致。"""
    from .core.checkpoint import is_safe_cache_path
    from .core.safe_archive import LARGE_ARCHIVE_MAX_BYTES, read_json_archive

    export_id = meta.get("export_id")
    url = (meta.get("config") or {}).get("source_url")
    mode = data.get("output_mode")
    if (data.get("stage") != "done" or mode not in (*DOCUMENT_MODES, *VIDEO_MODES)
            or data.get("run_id") != _authoritative_run_id(meta)
            or not isinstance(export_id, str) or not re.fullmatch(r"[0-9a-f]{32}", export_id)):
        return False
    if url and (not isinstance(url, str)
                or hashlib.sha256(url.encode()).hexdigest() != meta.get("file_hash")):
        return False
    root = job_dir / ".exports"
    folder = root / export_id
    record_path = folder / "final.json"
    if not is_safe_cache_path(job_dir, root, folder, record_path):
        return False
    record = read_json_archive(record_path, max_bytes=LARGE_ARCHIVE_MAX_BYTES)
    if (not isinstance(record, dict) or record.get("version") != 1
            or record.get("job_id") != job_dir.name or record.get("export_id") != export_id
            or record.get("task_identity") != meta.get("file_hash")
            or record.get("output_mode") != mode):
        return False
    if mode in VIDEO_MODES:
        video = recorded_export_video(job_dir, record, checked_video=checked_video)
        if video is None or str(video) != data.get("result_video"):
            return False
    doc_mode = document_format(mode)
    content_hash, expected, name = (record.get("source_sha256"), record.get(f"{doc_mode}_sha256"),
                                    record.get(f"{doc_mode}_name"))
    if (not isinstance(content_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", content_hash)
            or not content_hash.startswith(input_hash)
            or (not url and content_hash != meta.get("file_hash"))
            or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)
            or not isinstance(name, str) or Path(name).name != name):
        return False
    path = folder / name
    if (str(path) != data.get(f"result_{doc_mode}") or not is_safe_cache_path(path)
            or not is_valid_document_file(path, job_dir, doc_mode)):
        return False
    try:
        return _hash_local_file(str(path)) == expected
    except OSError:
        return False


def _matching_checkpoint(job_dir: Path, meta: dict, *, stage: str | None = None, checked_video=None):
    config = meta.get("config")
    if not isinstance(config, dict):
        return None
    from .core.checkpoint import is_safe_cache_path
    matches = []
    for checkpoint_path in job_dir.glob("cache/*/checkpoint.json"):
        # A11: 恢复扫描与 resume 检查都走这里，读之前先拒绝软链接。
        if not is_safe_cache_path(
            job_dir, job_dir / "cache", checkpoint_path.parent, checkpoint_path
        ):
            continue
        try:
            data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            input_hash = str(data["input_hash"])
            checkpoint_config = data.get("meta")
            if not isinstance(checkpoint_config, dict) or len(input_hash) != 16:
                continue
            if stage is not None and data.get("stage") != stage:
                continue
            if checkpoint_path.parent.name != input_hash[:12]:
                continue
            if _config_hash(checkpoint_config) != _config_hash(config):
                continue

            # P516 / A16-6：只比指纹与设置。原视频在哪只看任务记录里那一个地址，
            # 断点文件里另存的 input_file 不再读（换了位置也能接着用已付费的缓存）。
            if data.get("stage") == "done" and "export_layout_notice" in data:
                # 新纯保存凭据有自己的完整身份核验；失败不能回退成只看原片。
                if not _matches_export_checkpoint(job_dir, meta, data, input_hash, checked_video=checked_video):
                    continue
            elif config.get("source_url"):
                # 链接任务记录的是网址指纹，视频指纹要从下载好的那个文件算
                source = _source_video(meta)
                if source is None or _hash_local_file(str(source))[:16] != input_hash:
                    continue
            elif not str(meta.get("file_hash", "")).startswith(input_hash):
                continue
            matches.append((checkpoint_path, data))
        except (KeyError, OSError, RuntimeError, TypeError, ValueError):
            continue
    return matches[0] if len(matches) == 1 else None


def _snapshot_from_translated_rows(rows: list, meta: dict) -> dict:
    failed_rows = [
        row for row in rows
        if isinstance(row, dict) and not job_state.is_valid_saved_translation(row.get("zh"))
    ]
    return {
        "segment_count": len(rows),
        "success_count": len(rows) - len(failed_rows),
        "failed_count": len(failed_rows),
        "failed_keys": [
            [row.get("id"), row.get("start"), row.get("end")]
            for row in failed_rows
        ],
        "retry_count": int(meta.get("retry_count", 0)),
        "consecutive_no_progress": int(meta.get("consecutive_no_progress", 0)),
        "recovered_count": int(meta.get("recovered_count", 0)),
        "primary_failure_kind": meta.get("primary_failure_kind", "unknown"),
        "failure_kind_counts": meta.get(
            "failure_kind_counts",
            {"unknown": len(failed_rows)} if failed_rows else {},
        ),
    }


def _recover_completed_checkpoint(job_dir: Path, meta: dict) -> dict | None:
    """P388: 只认同一轮写下的 stage=done checkpoint 和它记录的明确结果路径。

    非 done 阶段、别的轮次、无归属、或从滞后文件名推导出来的候选一律拒绝——
    "文件还在" 不等于 "它是本轮的成品"。"""
    run_id = _authoritative_run_id(meta)
    if not run_id:
        return None
    if meta.get("delivery_record_only") is True and meta.get("result_run_id") == run_id:
        mode = _actual_output_mode(meta)
        project_hash = meta.get("record_project_source")
        if project_hash and not matching_project(job_dir, {"origin_run_id": run_id, "source_sha256": project_hash}):
            return None
        files = verified_delivery(job_dir, run_id, mode, {}, fallback=meta.get("delivery"), receipt_only=True)
        if files and set(files) == set(output_keys(mode)):
            return {"status": "partial" if meta.get("failed_count") else "done",
                    "output_ready": True, "delivery_status": "delivered", "can_show_output_folder": True}
        return None
    checked_video = {}
    match = _matching_checkpoint(job_dir, meta, stage="done", checked_video=checked_video)
    if match is None:
        return None
    checkpoint_path, data = match
    if data.get("run_id") != run_id:
        return None
    proof = data["meta"]
    if proof.get("project_run_id") and not matching_project(job_dir, {
        "origin_run_id": proof["project_run_id"], "source_sha256": proof.get("project_source_sha256"),
    }):
        return None
    from .output_artifacts import is_valid_media_file

    config = meta.get("config", {})
    # 优先认凭据里记的**实际**交付方式；老凭据没这个字段时才回落到 config。
    # 拖 mp3 选烧录的任务实际只出 srt，按 config 判会去找不存在的视频成品，
    # 于是一个已经做完的任务被判成没做完，用户重开软件要白跑一遍。
    output_mode = data.get("output_mode") or _output_mode_of(config)
    if output_mode not in (*DOCUMENT_MODES, "burn", "mux"):
        return None
    if (output_mode == "txt") != (_output_mode_of(config) == "txt"):
        return None
    doc_mode = document_format(output_mode)
    doc_key = f"result_{doc_mode}"
    document = _result_path_in_job(data.get(doc_key), job_dir)
    if not document:
        document = _moved_job_file(data.get(doc_key), job_dir, previous_data_roots())
    if not document or not is_valid_document_file(Path(document), job_dir, doc_mode):
        return None
    result_video = None
    if output_mode in ("burn", "mux"):
        result_video = _result_path_in_job(data.get("result_video"), job_dir)
        if not result_video:
            result_video = _moved_job_file(data.get("result_video"), job_dir, previous_data_roots())
        if not result_video or not is_valid_media_file(Path(result_video), job_dir):
            return None

    recovered = {
        "status": "done",
        "actual_output_mode": output_mode,
        **_empty_result_fields(),
        doc_key: document,
        "result_video": result_video,
        "result_run_id": run_id,
        "output_ready": True,
    }
    # 必须同时认领这一轮任务内的结果与实际落地的逐文件凭据。
    files = verified_delivery(job_dir, run_id, output_mode, recovered, previous_roots=previous_data_roots(),
                              checked_video=checked_video)
    if set(files) != set(output_keys(output_mode)):
        return None
    folder = Path(files[output_mode]["path"]).parent
    recovered.update(delivery_status="delivered", can_show_output_folder=True,
                     output_in_products_folder=folder.name == "成品",
                     failure_kind=None, error=None, resume_action=None, partial_resume_action=None)
    layout_notice = data.get("export_layout_notice")
    if isinstance(layout_notice, bool):
        recovered["export_layout_notice"] = layout_notice
    partial = data.get("partial_result")
    sentence_result = data.get("sentence_result")
    full_counts = (
        partial is None and isinstance(sentence_result, dict)
        and all(type(sentence_result.get(key)) is int and sentence_result[key] >= 0
                for key in ("segment_count", "success_count", "failed_count"))
        and sentence_result["success_count"] == sentence_result["segment_count"]
        and sentence_result["failed_count"] == 0 and sentence_result.get("failed_keys") == []
    )
    if full_counts:
        recovered.update({key: sentence_result[key] for key in (
            "segment_count", "success_count", "failed_count", "failed_keys"
        )})
        recovered.update(failure_kind_counts={}, primary_failure_kind=None)
        if sentence_result.get("retry_status") is None and "retry_status" in sentence_result:
            recovered["retry_status"] = None
        elif sentence_result.get("retry_status") == "completed":
            initial = sentence_result.get("retry_initial_failed_count")
            processed = sentence_result.get("retry_processed_count")
            succeeded = sentence_result.get("retry_new_success_count")
            if all(type(value) is int and value >= 0 for value in (initial, processed, succeeded)) and succeeded <= processed <= initial:
                recovered.update({key: sentence_result[key] for key in (
                    "retry_status", "retry_initial_failed_count", "retry_processed_count",
                    "retry_new_success_count", "retry_started_at"
                ) if key in sentence_result})
    if partial is not None:
        if (not isinstance(partial, dict)
                or any(type(partial.get(key)) is not int or partial[key] < 0
                       for key in ("segment_count", "success_count", "failed_count"))
                or partial["failed_count"] == 0
                or partial["success_count"] + partial["failed_count"] != partial["segment_count"]
                or not isinstance(partial.get("failed_keys"), list)
                or len(partial["failed_keys"]) != partial["failed_count"]
                or any(not isinstance(key, (list, tuple)) or len(key) != 3
                       for key in partial["failed_keys"])):
            return None
        recovered.update({key: partial[key] for key in (
            "segment_count", "success_count", "failed_count", "failed_keys",
            "retry_count", "consecutive_no_progress", "recovered_count",
            "primary_failure_kind", "failure_kind_counts",
        ) if key in partial and partial[key] is not None})
        recovered["status"] = "partial"
    previous = meta.get(_TRANSLATION_SUMMARY_FIELD)
    previous = previous if isinstance(previous, dict) else {}
    # meta 可能留下上轮计数；只有同轮完成凭据能证明本轮的数值。
    summary = {key: value for key, value in previous.items()
               if key not in (*job_state.TRANSLATION_COUNT_FIELDS, "kept_original_count")}
    warning_data = data.get("translation_warnings")
    if isinstance(warning_data, dict):
        warnings = job_state.name_warning_flags(warning_data)
        valid = all(key in job_state.NAME_WARNING_FIELDS and isinstance(value, bool)
                    for key, value in warning_data.items())
        if valid:
            # 新凭据的完整提醒投影是权威：它为空时清除上轮名称提醒。
            summary = {key: value for key, value in summary.items()
                       if key not in job_state.NAME_WARNING_FIELDS}
        # 资料损坏时不能将缺失项当作“已消除”，只采纳可单独核对的真布尔。
        summary.update(warnings)
    if isinstance(data.get("ai_unused"), list):
        summary.pop("ai_unused", None)
        notes = job_state.ai_unused_notes(data["ai_unused"])
        if notes:
            summary["ai_unused"] = notes
    summary.update(job_state.translation_run_counts(data.get("translation_counts")))
    if output_mode == "txt" or is_chinese_language(data["meta"].get("recognized_language")):
        summary = {}
    if summary or previous:
        recovered[_TRANSLATION_SUMMARY_FIELD] = summary
    checkpoint_meta = data.get("meta")
    if (
        isinstance(checkpoint_meta, dict)
        and _SOUND_REFERENCE_FIELD in checkpoint_meta
    ):
        recovered[_SOUND_REFERENCE_FIELD] = _normalize_sound_reference(
            checkpoint_meta[_SOUND_REFERENCE_FIELD]
        )
    if output_mode == "txt" and partial is None:
        return recovered
    translated_path = checkpoint_path.parent / "translated.json"
    try:
        rows = json.loads(translated_path.read_text(encoding="utf-8"))
    except Exception:
        rows = None
    if partial is None and not full_counts and isinstance(rows, list):
        snapshot = _snapshot_from_translated_rows(rows, meta)
        if snapshot["failed_count"]:
            recovered.update(snapshot)
            recovered["status"] = "partial"
    return recovered


def _recover_interrupted_export(job_dir: Path, meta: dict) -> dict:
    """只从同一任务的有效定稿恢复，续存轮沿用原定稿编号。"""
    run_id = _authoritative_run_id(meta)
    if not run_id:
        return {}
    if meta.get("run_kind") not in ("save", "accept_partial"):
        meta = {**meta, "export_id": run_id}
    material = verified_export(job_dir, meta)
    if not material:
        return {}
    mode = material["actual_output_mode"]
    record = material["record"]
    if meta.get("run_kind") not in ("save", "accept_partial") and record.get("origin_run_id") != run_id:
        return {}
    recovered = {"export_id": material["export_id"], "resume_action": "save", "actual_output_mode": mode}
    summary = job_state.translation_summary_snapshot(record.get("translation_summary"))
    if summary is not None:
        recovered[_TRANSLATION_SUMMARY_FIELD] = summary
    files = verified_delivery(job_dir, run_id, mode, material["results"], fallback=meta.get("delivery"),
                              checked_video=material["checked_video"])
    if files:
        recovered.update(save_recovery_fields(job_dir, meta, mode, material, files), status="error", stage="copy")
    return recovered


def _unconfirmed_output() -> dict:
    return dict(status="error", stage="validate", error=_UNCONFIRMED_MESSAGE,
                failure_kind="unconfirmed_output", resume_action=None, partial_resume_action=None,
                can_show_output_folder=False, delivery_status="none", **_empty_result_fields())


def _reconcile_job_status_on_disk(job_dir: Path, meta: dict, *, require_persist=False) -> str:
    """P346: Reconcile a job's status after restart AND persist it back to meta.json.

    Only running/queued jobs whose worker disappeared are recomputed.
    Writing back keeps disk meta.json consistent with the in-memory index, so a
    stalled job never reads back as 'running' on the next restart."""
    status = meta.get("status", "unknown")
    if status == "done" or (status == "partial" and meta.get("output_ready")):
        # 只有交付凭据、断点和实际文件一致，才能从旧记录恢复为成功。
        completed = _recover_completed_checkpoint(job_dir, meta)
        before = dict(meta)
        meta.update(completed or _unconfirmed_output())
        if meta != before:
            meta["revision"] = int(meta.get("revision", 0) or 0) + 1
            try:
                _write_json_atomic(job_dir / "meta.json", meta)
            except OSError as exc:
                _log_status_error(job_dir.name, meta.get("run_id"), exc)
                if require_persist:
                    raise
                meta.update(_unconfirmed_output())
        return meta["status"]
    if status not in ("running", "queued"):
        if status in {"interrupted", "error"}:
            fields = _link_download_recovery(job_dir, meta)
            if any(meta.get(key) != value for key, value in fields.items()):
                updated = {**meta, **fields, "revision": int(meta.get("revision", 0) or 0) + 1}
                try:
                    _write_json_atomic(job_dir / "meta.json", updated)
                except OSError as exc:
                    _log.error("[job:%s] 已下载画面记录写盘失败: %s", job_dir.name, exc)
                    if require_persist:
                        raise
                else:
                    meta.update(updated)
        # 旧版可能已把中断写盘，却跳过了带 retry 的同轮成品核对。
        if status == "interrupted" and meta.get("partial_resume_action") == "retry":
            export = _recover_interrupted_export(job_dir, meta)
            if export:
                previous = dict(meta)
                meta.update(export, partial_resume_action=None,
                            revision=int(meta.get("revision", 0) or 0) + 1)
                try:
                    _write_json_atomic(job_dir / "meta.json", meta)
                except OSError as exc:
                    _log.error("[worker:%s] 恢复状态写盘失败: %s", job_dir.name, exc)
                    meta.clear()
                    meta.update(previous)
                    if require_persist:
                        raise
        return status
    previous = dict(meta)
    # 铁律 6：只读面只判定状态，绝不搬运、删除或补交付。成品由 Worker 在宣告
    # 完成之前送达，所以这里没有"完成了但还没送到"需要补的情况。
    recovered = _recover_completed_checkpoint(job_dir, meta)
    if recovered is None:
        recovered = {"status": "interrupted", **_empty_result_fields()}
        export = _recover_interrupted_export(job_dir, meta)
        if export:
            recovered.update(export, partial_resume_action=None)
        elif meta.get("resume_action") == "save" and meta.get("export_id"):
            recovered.update(status="error", stage="validate", resume_action=None, partial_resume_action=None,
                             failure_kind="invalid_export_material", error=_INVALID_MATERIAL_MESSAGE)
        else:
            recovered.update(_link_download_recovery(job_dir, meta))
    new_status = recovered["status"]
    if new_status != status:
        meta["revision"] = int(meta.get("revision", 0) or 0) + 1
    # P388: 恢复不成立时，上一轮遗留的结果指针必须整组下架，不能留给下游当成品。
    meta.update(recovered)
    try:
        _write_json_atomic(job_dir / "meta.json", meta)
    except OSError as exc:
        _log_status_error(job_dir.name, meta.get("run_id"), exc)
        meta.clear()
        meta.update(previous)
        meta.update({"status": "interrupted", **_empty_result_fields()})
        if recovered.get("delivery_status") in {"delivered", "partial"}:
            meta.update(_record_write_failure(job_dir, {**previous, **recovered}))
        if require_persist:
            raise
        return meta["status"]
    return new_status


def _refresh_stopped_job(job_id: str, job_dir: Path, *, require_persist=False, check_completed=False):
    """用磁盘和同轮材料刷新已停止的任务；不搬运或交付用户文件。"""
    with _job_run_lock(job_id):
        if worker_manager.is_alive(job_id):
            return None
        try:
            meta = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not (meta.get("status") in {"running", "queued"}
                or (check_completed and (meta.get("status") == "done"
                                         or (meta.get("status") == "partial" and meta.get("output_ready"))))
                or (meta.get("status") == "interrupted" and meta.get("partial_resume_action") == "retry")):
            return None
        status = _reconcile_job_status_on_disk(job_dir, meta, require_persist=require_persist)
        restored = _restored_from_meta(meta)
        result_fields = {key: meta[key] for key in (*_RESULT_FIELDS, "delivery") if key in meta}
        current = JOBS.get(job_id)
        if current is not None:
            current.update(restored, **result_fields, status=status, process_alive=False)
            current["progress"] = 100 if status == "done" else None
        with _JOB_INDEX_LOCK:
            _update_hash_index(job_id, status, {**restored, **result_fields})
        return meta


def _cleanup_hash_index(job_id: str):
    """Remove job from both memory indexes (called on cancel)."""
    tk = JOB_ID_TO_HASH.pop(job_id, None)
    if not tk:
        return
    GLOBAL_HASH_INDEX.pop(tk, None)
    if ":" not in tk:
        alternate = next((key for key in GLOBAL_HASH_INDEX if key.startswith(tk + ":")), None)
        if alternate:
            entry = GLOBAL_HASH_INDEX.pop(alternate)
            GLOBAL_HASH_INDEX[tk] = entry
            JOB_ID_TO_HASH[entry["job_id"]] = tk


def _source_video(meta: dict) -> Path | None:
    """P516：任务的原视频——任务记录里唯一的那个地址。文件不在就是「原视频缺失」。"""
    source = meta.get("source_path") if isinstance(meta, dict) else None
    if isinstance(source, str) and source and Path(source).is_file():
        return Path(source)
    return None


def _video_name(source: dict) -> str:
    return job_state.video_filename(source) or ""


def _set_source_path(job_id: str, path) -> None:
    """P516：同一视频换了位置——记录里的地址更新为这次的地址（只这一份，内存镜像同步）。"""
    meta_path = _job_entry(job_id) / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["source_path"] = str(path)
        _write_json_atomic(meta_path, meta)
    except (OSError, ValueError) as exc:
        _log.warning("[job:%s] 更新原视频地址失败: %s", job_id, exc)
        return
    if isinstance(JOBS.get(job_id), dict):
        JOBS[job_id]["source_path"] = str(path)


def _is_recoverable_active_job(job_id: str, entry: dict) -> bool:
    """Return True when an active-job entry can be resumed from disk."""
    status = entry.get("status")
    if status in ("queued", "running"):
        return True
    if job_state.can_retry_link_download(entry):
        return True
    # P388: 发现资格只看属于当前轮次的结果，旧字段不得影响判断。
    owned = _owned_result_fields(entry, _validate_job_path(job_id))
    if status == "partial":
        return bool(entry.get("export_layout_notice")) or not owned["output_ready"]
    if status == "error":
        # E2：带转录欠账说明的失败任务必须能被刷新后重新发现。
        # 它确实没什么可「恢复」的（用户要先把运行环境弄好再重来），
        # 但那句「已处理到 20:00，模型加载失败」是他唯一的行动线索——
        # **等了半小时看到的话，不能刷一下就没了。**
        # 没有说明的普通失败仍然排除：留在列表里只是噪音。
        if (entry.get("failure_kind") == "no_key"
                or entry.get("stage") in {"subtitle_check", "validate", "copy"}
                or entry.get("partial_resume_action") == "accept" or _is_pure_export(entry)
                or entry.get("failure_kind") in (*job_state.SAVE_FAILURE_KINDS, "invalid_export_material", "unconfirmed_output")
                or isinstance(entry.get("transcription_shortfall"), dict)):
            return True
        return bool(owned["result_srt"] or owned["result_txt"])
    if status != "interrupted":
        return False
    if _is_pure_export(entry):
        return True

    job_dir = _validate_job_path(job_id)
    if not job_dir or not job_dir.is_dir():
        return False
    try:
        meta = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
    except Exception:
        meta = {}
    if _source_video(meta) is not None:
        return True

    source_url = (entry.get("config") or {}).get("source_url", "")
    return bool(source_url and _verify_safe_url(source_url))


# ── POST /api/jobs — the core: upload/path → hash → dedup → create or restore ──


# 已废弃的设置键，读、写、建任务时一律丢掉。**只清这几个已废弃字段，不扩张成完整白名单**
# （⑥ 安全审查已确认：本地回环单用户下，完整白名单消除不了任何真实攻击路径，
#   只增加维护面）。
# - G11 两个语言键：软件自己识别语言，留着它们就是留着第二个语言来源。
# - D-6 P503 两个旧翻译键（极速/质量优先、引擎顺序）：那条翻译路线已删。
_DROPPED_CONFIG_KEYS = ("sourceLanguage", "language", "translationMode", "translationPriority", "speakerDetect")


def _normalize_job_config(cfg, source_language=None):
    if isinstance(cfg, str):
        cfg = json.loads(cfg)
    cfg.pop("tier", None)
    cfg.pop("local_path", None)
    cfg.pop("source_url", None)
    for _key in _DROPPED_CONFIG_KEYS:
        cfg.pop(_key, None)
    from .config_manager import SUPPORTED_SOURCE_LANGUAGES
    language = cfg.get("source_language", "auto") if source_language is None else source_language
    if language != "auto" and language not in SUPPORTED_SOURCE_LANGUAGES:
        raise ValueError("请选择支持的原声语言。")
    cfg["source_language"] = language
    if cfg.get("outputMode") == "txt":
        cfg["txt_content"] = "source"
    return cfg


def _new_job_dir():
    from .project_archive import project_path
    while True:
        jid = uuid.uuid4().hex[:10]
        if os.path.lexists(project_path(jid)):
            continue
        job_dir = JOBS_DIR / jid
        if os.path.lexists(_job_entry(jid)):
            continue
        try:
            runtime_paths.ensure_private_directory(job_dir, exist_ok=False)
        except FileExistsError:
            continue
        return jid, job_dir


_TASK_DIRECTORY_ERROR = "无法保存任务进度。请检查磁盘空间，或到设置里换一个任务保存位置。"


def _prepare_url_job(cfg: dict, source_url: str):
    if not _verify_safe_url(source_url):
        return JSONResponse(
            {"error": "仅支持安全的 http/https 链接"},
            status_code=400,
        )

    # P174: URL mode — worker subprocess handles download
    cfg["source_url"] = source_url
    # P516：地址（下载好的文件）在下载完成时由干活程序汇报、写进记录（合同增量 Z1）

    try:
        jid, job_dir = _new_job_dir()
    except OSError:
        return JSONResponse({"error": _TASK_DIRECTORY_ERROR}, status_code=400)
    return {
        "cfg": cfg,
        "jid": jid,
        "job_dir": job_dir,
        "file_hash": hashlib.sha256(source_url.encode()).hexdigest(),
        "video_path": "",
    }


def _hash_local_file(local_path: str) -> str:
    hasher = hashlib.sha256()
    with open(local_path, "rb") as src:
        while True:
            chunk = src.read(8 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _prepare_local_path_job(cfg: dict, local_path: str):
    import os as _os_module

    if not local_path or not _os_module.path.isfile(local_path):
        return JSONResponse(
            {"error": f"找不到文件：{local_path or '(空路径)'}"},
            status_code=400,
        )

    local_path = os.path.abspath(local_path)  # P516：只记这一个地址，不复制、不另存名字

    try:
        jid, job_dir = _new_job_dir()
    except OSError:
        return JSONResponse({"error": _TASK_DIRECTORY_ERROR}, status_code=400)
    try:
        file_hash = _hash_local_file(local_path)
    except Exception:
        _discard_prepared_job(job_dir)
        return JSONResponse({"error": "读取本地文件失败，请检查文件是否可访问"}, status_code=500)

    return {
        "cfg": cfg,
        "jid": jid,
        "job_dir": job_dir,
        "file_hash": file_hash,
        "video_path": local_path,
    }


async def _prepare_json_job(request: Request):
    body = await request.json()
    cfg = _normalize_job_config(body.get("config", {}), body.get("source_language"))
    local_path = body.get("local_path", "")
    source_url = body.get("url", "").strip()

    if source_url:
        return await asyncio.to_thread(_prepare_url_job, cfg, source_url)
    return await asyncio.to_thread(_prepare_local_path_job, cfg, local_path)


_SAFE_SUFFIX = re.compile(r"\.[A-Za-z0-9]{1,10}")


def _safe_upload_name(name) -> str:
    """N3：开发期网页上传按原名存进任务文件夹——只取最后一段名字（/ 与 \\ 都算分隔）；
    空名、. / ..、含控制字符、超过 200 字节的一律换成 video<后缀>，后缀不像后缀就用 .mp4。"""
    base = re.split(r"[\\/]", str(name or ""))[-1]
    suffix = os.path.splitext(base)[1]
    suffix = suffix if _SAFE_SUFFIX.fullmatch(suffix) else ".mp4"
    bad = (base in {"", ".", ".."} or len(base.encode("utf-8")) > 200
           or any(ord(ch) < 32 or ord(ch) == 127 for ch in base))
    return f"video{suffix.lower()}" if bad else base


async def _prepare_upload_job(request: Request, staging_dir=None):
    form = await request.form()
    file = form.get("file")
    cfg = _normalize_job_config(form.get("config", "{}"), form.get("source_language"))

    if not file:
        return JSONResponse({"error": "请选择视频文件或输入本地路径"}, status_code=400)

    try:
        jid, job_dir = (None, Path(staging_dir)) if staging_dir else _new_job_dir()
    except OSError:
        return JSONResponse({"error": _TASK_DIRECTORY_ERROR}, status_code=400)
    # 将安全处理后的文件名保留在当前任务目录中。
    video_path = job_dir / _safe_upload_name(file.filename)

    # 流式写入 + SHA256（8MB 分块，恒定内存）
    hasher = hashlib.sha256()
    try:
        with open(video_path, "xb") as f:
            while chunk := await file.read(8 * 1024 * 1024):
                hasher.update(chunk)
                f.write(chunk)
        file_hash = hasher.hexdigest()
    except Exception:
        _discard_prepared_job(job_dir)
        return JSONResponse({"error": "上传失败，请重试"}, status_code=500)

    return {
        "cfg": cfg,
        "jid": jid,
        "job_dir": job_dir,
        "file_hash": file_hash,
        "video_path": video_path,
    }


_RETRY_COUNTER_FIELDS = (
    "retry_started_at",
    "retry_initial_failed_count",
    "retry_processed_count",
    "retry_new_success_count",
    "retry_status",
)

_PARTIAL_SNAPSHOT_FIELDS = (
    "segment_count",
    "success_count",
    "failed_count",
    "failed_keys",
    "retry_count",
    "consecutive_no_progress",
    "recovered_count",
    "primary_failure_kind",
    "failure_kind_counts",
    "output_ready",
    _TRANSLATION_SUMMARY_FIELD,
    *_RETRY_COUNTER_FIELDS,
)


def _partial_snapshot_from_disk(job_dir: Path, meta: dict) -> dict:
    """从 meta 或最新翻译缓存恢复 partial 任务的完整状态。"""
    snapshot = {
        key: meta.get(key)
        for key in _PARTIAL_SNAPSHOT_FIELDS
        if meta.get(key) is not None
    }
    required = {
        "segment_count",
        "success_count",
        "failed_count",
        "failed_keys",
        "retry_count",
        "output_ready",
    }
    if required.issubset(snapshot):
        snapshot["snapshot_source"] = "meta"
        snapshot["snapshot_incomplete"] = False
        return snapshot

    match = _matching_checkpoint(job_dir, meta)
    if match is not None:
        path = match[0].parent / "translated.json"
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            rows = None
        if isinstance(rows, list):
            derived = _snapshot_from_translated_rows(rows, meta)
            derived["output_ready"] = bool(meta.get("output_ready", False))
            for key, value in derived.items():
                snapshot.setdefault(key, value)
            snapshot["snapshot_source"] = "cache_recomputed"
        else:
            snapshot["snapshot_source"] = "meta_incomplete"
    else:
        snapshot["snapshot_source"] = "meta_incomplete"

    snapshot["snapshot_incomplete"] = not required.issubset(snapshot)
    return snapshot


def _resume_cache_problem(job_dir: Path, meta: dict) -> str | None:
    checkpoints = list(job_dir.glob("cache/*/checkpoint.json"))
    if not checkpoints:
        return None
    match = _matching_checkpoint(job_dir, meta)
    if match is None:
        return "任务断点缓存已损坏，请重新提交原视频"
    checkpoint_path, data = match
    stage = data.get("stage", "start")
    stage_order = {
        "start": 0,
        "extract_audio": 1,
        "transcribe": 2,
        "translate": 3,
        "subtitle": 4,
        "burn": 5,
        "done": 6,
    }
    if stage not in stage_order:
        return "任务断点缓存已损坏，请重新提交原视频"
    cache_dir = checkpoint_path.parent
    if stage == "extract_audio":
        audio_path = cache_dir / "audio.wav"
        if not audio_path.is_file() or audio_path.stat().st_size == 0:
            return "音频缓存缺失或损坏，请重新提交原视频"
    if stage_order[stage] >= stage_order["transcribe"]:
        try:
            archive = json.loads(
                (cache_dir / "transcript.json").read_text(encoding="utf-8")
            )
            rows = archive.get("segments") if isinstance(archive, dict) else None
            if (
                not isinstance(archive, dict)
                or archive.get("version") != 2
                or not isinstance(archive.get("receipt"), dict)
                or not isinstance(rows, list)
                or any(
                not isinstance(row, dict)
                or not {"id", "start", "end", "text"}.issubset(row)
                for row in rows
                )
            ):
                raise ValueError("invalid transcript")
        except Exception:
            return "语音识别缓存缺失或损坏，请重新提交原视频"
    if (stage_order[stage] >= stage_order["translate"] and _actual_output_mode(meta) != "txt"
            and not is_chinese_language(data["meta"].get("recognized_language"))):
        try:
            rows = json.loads((cache_dir / "translated.json").read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError("invalid translation")
        except Exception:
            return "字幕翻译缓存缺失或损坏，请重新提交原视频"
    return None


def _discard_prepared_job(job_dir: Path | None, old_job_dir: Path | None = None) -> None:
    import shutil as _shutil

    if job_dir is None or (old_job_dir is not None and job_dir.resolve() == old_job_dir.resolve()):
        return
    root = runtime_paths.installed_data_dir()
    if root is None:
        _shutil.rmtree(job_dir, ignore_errors=True)
    elif job_dir.parent == root / "jobs":
        # 此时尚未产生任何登记过的任务文件，只撤销空目录。
        try:
            runtime_paths.check_installed_directory(job_dir)
            job_dir.rmdir()
        except OSError:
            pass


def _resume_problem(job_dir: Path):
    """「继续」能不能走通：返回 (原因或 None, meta, config, 原视频路径)。

    /resume 与重新提交共用这一套检查：继续会被拒绝的情况，正好就是重拖会重跑的情况
    （D-1 补修，用户 2026-10-02 定）。"""
    _refresh_stopped_job(job_dir.name, job_dir)
    try:
        meta = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
    except Exception:
        return "任务记录或缓存已损坏，请重新提交原视频", {}, {}, None
    config = meta.get("config")
    if not isinstance(config, dict):
        return "任务设置已损坏，请重新提交原视频", meta, {}, None
    if job_state.can_retry_link_download(meta):
        if not _verify_safe_url(config["source_url"]):
            return "暂时无法验证原链接，请检查网络后重试。", meta, config, None
        video = _source_video(meta)
        if video is None or _result_path_in_job(str(video), job_dir) is None:
            from .core.video_downloader import legacy_download_picture, recorded_download_picture
            video = recorded_download_picture(job_dir, config["source_url"]) or legacy_download_picture(job_dir)
        return None, meta, config, video or ""
    meta = _checked_save_state(job_dir, meta)
    recovery = meta.get("recovery_actions") or []
    if "rebuild" in recovery:
        return None, meta, config, _source_video(meta)
    if (meta.get("failure_kind") in ("invalid_export_material", "unconfirmed_output")
            or (meta.get("failure_kind") in job_state.SAVE_FAILURE_KINDS
                and meta.get("resume_action") != "save")):
        return meta.get("error") or _INVALID_MATERIAL_MESSAGE, meta, config, _source_video(meta)
    if _is_pure_export(meta):
        source = meta.get("source_path")
        if not isinstance(source, str) or not source:
            return "缺少原任务文件名，无法确定字幕保存名称。", meta, config, None
        # 这条路径只把地址用于取名；读取成品材料由纯保存工人单独核验。
        return None, meta, config, Path(source)
    video_path = _source_video(meta)  # P516：只看任务记录里那一个地址
    if video_path is None:
        return "原视频或必要缓存缺失，请重新提交原视频", meta, config, None
    cache_problem = _resume_cache_problem(job_dir, meta)
    if cache_problem:
        return cache_problem, meta, config, video_path
    return None, meta, config, video_path


def _adopt_prepared_input(job_dir: Path | None, old_job_dir: Path, old_meta: dict, video_path):
    """重拖认出同一任务时，这次该记下的地址（P516；链接任务没有，返回 None）。

    手填 / 桌面拖拽：就是这次的地址。开发期网页上传（Z4）：新文件在临时任务文件夹里，
    认出后那个文件夹会被删——旧记录的视频还在就沿用旧的；不在了才把新上传挪进旧任务
    文件夹（按原名）。"""
    import shutil as _shutil

    if not video_path or not Path(video_path).is_file():
        return None  # 不是真实存在的文件就不换地址
    source = Path(video_path)
    try:
        uploaded = job_dir is not None and source.resolve().parent == job_dir.resolve()
    except OSError:
        uploaded = False
    if not uploaded:
        return source
    kept = _source_video(old_meta)
    if kept is not None:
        return kept
    target = old_job_dir / source.name
    _shutil.move(str(source), str(target))
    return target


def _existing_job_source(existing: dict, old_jid: str, old_job_dir: Path) -> dict:
    """同身份旧任务的公开状态来源：索引 → 内存 → 磁盘，后者覆盖前者。"""
    source = dict(existing)
    try:
        disk_source = json.loads(
            (old_job_dir / "meta.json").read_text(encoding="utf-8")
        )
    except Exception:
        disk_source = {}
    if isinstance(JOBS.get(old_jid), dict):
        source.update(JOBS[old_jid])
    if isinstance(disk_source, dict):
        source.update(disk_source)
        if disk_source:
            source.update({key: disk_source.get(key) for key in ("partial_resume_action", "resume_action")})
    return source


def _handle_existing_job(existing: dict, job_dir: Path | None, video_path, cfg: dict, match_only=False):
    """新提交命中同身份旧任务：只认出、返回原卡片，不启动（D-1 补修 C2）。

    中断 / 出错 → 原卡片，用户点「一键继续 / 继续」走 /resume 才开跑；
    已完成 → 原完成卡；运行中 → 接回；部分完成 → 原卡片。
    """

    old_jid = existing["job_id"]
    status = existing["status"]
    try:
        old_job_dir = _confirmed_job_directory(_job_entry(old_jid))
    except (OSError, RuntimeError, ValueError):
        with _JOB_INDEX_LOCK:
            _cleanup_hash_index(old_jid)
        return None
    if status not in ("queued", "running"):
        # P516 / §8-2：认视频不认位置。先把记录里的地址更新为这次的地址，再做检查——
        # 检查要读地址；用旧地址查，挪过的视频就会被判成「继续不了」。
        try:
            old_meta = json.loads((old_job_dir / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            old_meta = {}
        address = _adopt_prepared_input(job_dir, old_job_dir, old_meta, video_path)
        if address is not None:
            if str(address) != old_meta.get("source_path"):
                _set_source_path(old_jid, address)
            video_path = address
    if status == "error" and existing.get("failure_kind") in (
            *job_state.SAVE_FAILURE_KINDS, "invalid_export_material", "unconfirmed_output"):
        _discard_prepared_job(job_dir, old_job_dir)
        source = _existing_job_source(existing, old_jid, old_job_dir)
        return {"found": True, "job_id": old_jid, **_public_job_response(old_jid, source, old_job_dir)}
    if status in ("interrupted", "error"):
        problem = _resume_problem(old_job_dir)[0]
        if problem:
            # 「继续」走不通（缓存坏了 / 链接任务没下载完）：用户照提示重新提交原视频，就用这次的视频重跑，
            # Key 由后台从设置文件读（P512）。
            _discard_prepared_job(job_dir, old_job_dir)
            if match_only:
                return {"found": False}
            _log.info("[job:%s] 无法继续（%s），按重新提交重跑", old_jid, problem)
            this_run = _this_run_settings(cfg)
            if isinstance(this_run, JSONResponse):
                this_run = {}
            return _start_existing_job(existing, video_path, this_run)
        _discard_prepared_job(job_dir, old_job_dir)
        source = _existing_job_source(existing, old_jid, old_job_dir)
        source.setdefault("status", status)
        return {
            "found": True,
            "job_id": old_jid,
            **_public_job_response(old_jid, source, old_job_dir),
        }
    if status in ("done", "partial"):
        _discard_prepared_job(job_dir, old_job_dir)
        # 重拖、重看、重开要修正同一份任务状态，避免只更新发给界面的一次响应。
        meta = _refresh_stopped_job(old_jid, old_job_dir, check_completed=True)
        source = _existing_job_source(existing, old_jid, old_job_dir)
        if meta:
            source.update(meta)
        elif source.get("status") == "done":
            source.update(_unconfirmed_output())
        return {
            "found": True,
            "job_id": old_jid,
            **_public_job_response(old_jid, source, old_job_dir),
        }
    if status in ("queued", "running"):
        _discard_prepared_job(job_dir, old_job_dir)
        return {"found": True, "job_id": old_jid, "status": status,
                "config": existing["config"]}

    _cleanup_hash_index(old_jid)
    return None


def _this_run_settings(payload):
    """继续 / 重试时前端带来的本次选择：只认 aiTranslateOnly，格式不对返回 400。
    Key 不在这里——后台自己读设置文件（P512）。"""
    if not isinstance(payload, dict):
        return {}
    this_run = {}
    if "aiTranslateOnly" in payload:
        if not isinstance(payload["aiTranslateOnly"], bool):
            return JSONResponse({"error": "设置格式不正确"}, status_code=400)
        this_run["aiTranslateOnly"] = payload["aiTranslateOnly"]
    if "savePath" in payload:
        if not isinstance(payload["savePath"], str):
            return JSONResponse({"error": "保存目录格式不正确"}, status_code=400)
        this_run["savePath"] = payload["savePath"].strip()
    if "action" in payload:
        this_run["action"] = payload["action"]
    return this_run


def _apply_this_run(config: dict, this_run: dict) -> dict:
    """旧任务设置 + 设置文件里的当前 Key（P512）；只翻译取「或」——旧任务是或本次检测后选了，
    都算（D-1 补修 D4）。"""
    merged = copy.deepcopy(config)
    merged["apiKeys"] = _task_api_keys(merged)
    if this_run.get("aiTranslateOnly"):
        merged["aiTranslateOnly"] = True
    return merged


def _round_fields(*, config: dict, run_id: str, run_kind: str, revision: int,
                  resume_action=None, extra: dict | None = None) -> dict:
    """P510：「这一轮运行的信息」只拼这一份，同时写进硬盘记录和内存状态。

    原先两边各自手写一份，内存那份漏了「这次是导出」，出错卡的按钮由内存决定
    （job_state.build_public_task_state 读 partial_resume_action），于是导出失败后
    变成普通「重新开始」，被失效的 Key 挡住。"""
    fields = {
        "status": "running", "config": config,
        "run_id": run_id, "run_kind": run_kind, "revision": revision,
        "resume_action": None, "actual_output_mode": None, "failure_kind": None, "recognized_language": None,
        "export_layout_notice": None, "partial_resume_action": None, "error": None,
        "recovery_actions": None, "assets": None, "missing_outputs": None, "current_action": None,
        "delivery_record_only": False,
        "engine_status": None, "transcription_phase": None, "substage": None, "activity": None,
        "progress": None, "process_alive": None, "whisper_attempt": None, "transcription_progress_revision": None,
        "completed_segments": None, "total_segments": None, "audio_processed_duration": None, "audio_total_duration": None,
        "audio_remaining_duration": None, "duration_reliable": None, "action_error": None,
        **_empty_run_state(), **(extra or {}),
    }
    if resume_action in {"retry", "accept"}:
        fields["partial_resume_action"] = resume_action
    return fields


def _export_quality_fields(meta: dict) -> dict:
    """纯保存仍是同一份定稿，保留已经确认的质量提醒。"""
    return {key: copy.deepcopy(meta[key]) for key in (
        "translation_summary", "transcription_shortfall", "sound_reference",
        "subtitle_quality", "question_mark_count", "export_layout_notice", "recognized_language",
    ) if key in meta}


def _start_existing_job(existing: dict, video_path, this_run: dict | None = None):
    """/resume：真正启动中断 / 出错的旧任务（D-1 补修 C2 后只有这一条路会启动旧任务）。"""
    old_jid = existing["job_id"]
    old_job_dir = _job_entry(old_jid)
    if not old_job_dir.is_dir():
        _cleanup_hash_index(old_jid)
        return None
    job_dir = old_job_dir
    lock = _job_run_lock(old_jid)
    if not lock.acquire(timeout=2 if existing.get("status") == "error" else 0):
        return {"found": True, "job_id": old_jid, "status": "running",
                "config": existing.get("config", {})}
    try:
        if worker_manager.is_alive(old_jid):
            return {"found": True, "job_id": old_jid, "status": "running",
                    "config": existing.get("config", {})}
        try:
            resume_meta = json.loads((old_job_dir / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            resume_meta = {}
        persisted_config = resume_meta.get("config")
        if not isinstance(persisted_config, dict):
            persisted_config = existing["config"]
        resume_meta = _checked_save_state(job_dir, resume_meta)
        requested_action = (this_run or {}).get("action")
        recovery = resume_meta.get("recovery_actions") or []
        original_txt = requested_action == "export_original" and (
            resume_meta.get("failure_kind") == "no_key" or
            (resume_meta.get("status") == "partial" and _actual_output_mode(resume_meta) == "txt"))
        rebuild = "rebuild" in recovery
        restart = requested_action == "retranscribe" and "retranscribe" in recovery
        if requested_action in ("rebuild", "retranscribe") and requested_action not in recovery:
            return None
        if (not rebuild and not restart and
                resume_meta.get("failure_kind") in ("invalid_export_material", "unconfirmed_output")):
            return None
        retry_download = job_state.can_retry_link_download(resume_meta)
        export_only = not (retry_download or original_txt or rebuild or restart) and _is_pure_export(resume_meta)
        if not (export_only or original_txt or rebuild):
            try:
                from . import model_manager
                original_model = persisted_config.get("model") or "large-v2"
                if not model_manager.is_model_loadable(original_model):
                    return {
                        "found": True, "job_id": old_jid, "status": "model_missing",
                        "original_model": original_model, "config": persisted_config,
                    }
            except Exception:
                pass
        # D-1 补修 A3/A5：旧任务设置 + 本次 Key / 只翻译，写回记录（记录 = 上一次真正运行的设置）
        if original_txt:
            persisted_config = {**persisted_config, "outputMode": "txt", "txt_content": "source"}
        persisted_config = (copy.deepcopy(persisted_config) if export_only
                            else _apply_this_run(persisted_config, this_run or {}))
        run_config = copy.deepcopy(persisted_config)
        if restart:
            run_config["_retranscribe"] = True
        if original_txt or rebuild or resume_meta.get("failure_kind") == "no_key":
            run_config["_require_transcript"] = True
        run_config.pop("_require_final_export", None)
        run_config.pop("_resume_delivered_files", None)
        run_config.pop("_resume_export_delivery", None)
        old_action = resume_meta.get("partial_resume_action")
        clear_old_action = export_only and (old_action == "retry" or job_state.has_video_save(resume_meta))
        resume_action = None if clear_old_action else old_action
        if resume_action == "retry":
            run_config["_partial_retry"] = True
        elif resume_action == "accept":
            run_config["_accept_partial"] = True
        if resume_action in {"retry", "accept"}:
            run_config["_retry_count"] = int(resume_meta.get("retry_count", 0))
            run_config["_previous_failed_keys"] = resume_meta.get("failed_keys", [])
            run_config["_consecutive_no_progress"] = int(
                resume_meta.get("consecutive_no_progress", 0)
            )

        run_id = uuid.uuid4().hex
        export_id = resume_meta.get("export_id") or run_id if export_only else None
        carried = None
        files = {}
        material = None
        if export_only:
            run_config["_export_only"] = True
            run_config["_resume_export_delivery"] = True
            run_config["_export_id"] = export_id
            run_config["_export_source_run_id"] = resume_meta.get("run_id")
            run_config["_previous_export_id"] = resume_meta.get("export_source_id")
            run_config["_export_compare_previous"] = True
            material = verified_export(job_dir, resume_meta) if resume_meta.get("export_id") else None
            if material:
                run_config["_require_final_export"] = True
                files = verified_delivery(job_dir, resume_meta.get("run_id"), material["actual_output_mode"],
                                          material["results"], fallback=resume_meta.get("delivery"),
                                          checked_video=material["checked_video"])
        elif rebuild and resume_meta.get("delivery_status") == "partial":
            files = verified_delivery(job_dir, resume_meta.get("run_id"), _actual_output_mode(resume_meta),
                                      {}, fallback=resume_meta.get("delivery"), receipt_only=True)
            run_config["_resume_export_delivery"] = True
        if export_only or files:
            if files:
                # 先把已核实的事实与新轮次一起落盘，子进程没启动也能找回。
                # 新一轮没有创建这些文件。原始新建凭据只用于补登记未写成的归属。
                folder = str(Path(next(iter(files.values()))["path"]).parent)
                reused = {key: dict(item, created=False) for key, item in files.items()}
                carried = dict(job_id=old_jid, run_id=run_id, output_mode=_actual_output_mode(resume_meta),
                               folder=folder, files=reused)
                prior = resume_meta.get("delivery")
                if (isinstance(prior, dict) and prior.get("run_id") == resume_meta.get("run_id")
                        and prior.get("job_id") == old_jid and prior.get("pending_owner")):
                    carried["pending_owner"] = prior["pending_owner"]
                run_config["_resume_delivered_files"] = reused
                run_config["_export_target_dir"] = folder
            elif this_run and "savePath" in this_run:
                run_config["_export_target_dir"] = str(output_directory(this_run["savePath"]))
            elif resume_meta.get("export_save_path"):
                run_config["_export_target_dir"] = resume_meta["export_save_path"]
        run_kind = {
            "retry": "partial_retry",
            "accept": "accept_partial",
        }.get(resume_action, "save" if export_only else "resume")
        if retry_download:
            run_kind = "download_retry"
            run_config["_retry_download"] = True
        if run_kind in {"resume", "download_retry"}:
            run_config["_resume"] = True
        previous_revision = max(
            int(resume_meta.get("revision", 0) or 0),
            int((JOBS.get(old_jid) or {}).get("revision", 0) or 0),
        )
        next_revision = previous_revision + 1
        round_fields = _round_fields(
            config=persisted_config, run_id=run_id, run_kind=run_kind,
            revision=next_revision, resume_action=resume_action,
            extra={"source_path": resume_meta.get("source_path"),
                   "delivery": carried,
                   "stage": "download" if retry_download else "copy" if export_only else "",
                   "download_error_detail": None,
                   "export_save_path": run_config.get("_export_target_dir") if export_only else None,
                   "export_id": export_id,
                   "export_source_id": resume_meta.get("export_source_id") if export_only else None,
                   "actual_output_mode": resume_meta.get("actual_output_mode") if export_only else None,
                   **({"partial_resume_action": None} if clear_old_action else {}),
                   **(_export_quality_fields(resume_meta) if export_only else {}),
                   **({key: copy.deepcopy(resume_meta[key]) for key in _PARTIAL_SNAPSHOT_FIELDS
                       if key not in {"output_ready", _TRANSLATION_SUMMARY_FIELD} and key in resume_meta}
                      if export_only else {}),
                   **({"export_id": export_id, "resume_action": "save"}
                      if export_only and resume_action != "accept" else
                      {"export_id": export_id} if export_only else {})},
        )
        next_job = {
            "id": old_jid,
            "message": ("正在核对成品，补写任务记录" if resume_meta.get("delivery_status") == "delivered" else
                        "正在核对已保存的视频" if resume_meta.get("delivery_status") == "partial" else
                        "正在准备保存已有文稿" if _actual_output_mode(resume_meta) == "txt" else
                        "正在准备保存已有成品") if export_only else "正在继续处理…",
            "last_progress": time.time(),
            **round_fields,
        }
        if original_txt:
            round_fields["task_key"] = _task_key(resume_meta["file_hash"], persisted_config)
        if not _persist_job_status(old_jid, "running", round_fields):
            return {"found": True, "job_id": old_jid, "status": "error",
                    "config": persisted_config}
        JOBS[old_jid] = next_job
        existing.update(round_fields)
        if original_txt:
            with _JOB_INDEX_LOCK:
                _register_job_index(round_fields["task_key"], existing)
        try:
            worker_manager.start(
                old_jid, job_dir, str(video_path), run_config,
                run_id=run_id, run_kind=run_kind,
            )
        except Exception as exc:
            # A6: 启动失败不回滚到上一轮。start() 可能已经拉起进程，
            # 恢复旧 JOBS 会让孤儿 Worker 的消息被当成当前轮次接受；
            # 也绝不留下没有 run_id 的条目。收敛为 error + 空结果 +
            # 保留新身份，用户经 /resume 继续同一动作。
            failure_message = "任务恢复启动失败，请稍后继续。"
            failed_fields = {
                "error": failure_message, "revision": next_revision + 1,
                **_empty_run_state(),
                **({"stage": "download", "failure_kind": resume_meta.get("failure_kind")}
                   if retry_download else {}),
            }
            if carried:
                failed_fields.update(save_recovery_fields(job_dir, resume_meta, carried["output_mode"],
                                                         material, carried["files"]))
                failed_fields["delivery"] = carried
            elif export_only and material:
                failed_fields["error"] = "继续保存未能启动，定稿已保留。请稍后再点「继续保存成品」。"
            if export_only:
                _log_status_error(old_jid, run_id, exc, step="启动续存", pending=failed_fields)
                failed_fields["user_log_run_id"] = next_job.get("user_log_run_id")
            _persist_job_status(old_jid, "error", failed_fields)
            next_job.update(status="error", progress=None, message=None, **failed_fields)
            existing.update(status="error", **failed_fields)
            if export_only:
                _ensure_error_user_log(old_jid)
            return {
                "found": True,
                "job_id": old_jid,
                "status": "error",
                "config": persisted_config,
                "start_failed": True,
            }
        return {"found": True, "job_id": old_jid, "status": "running",
                "config": persisted_config}
    finally:
        lock.release()


def _start_new_job(jid: str, job_dir: Path, video_path, cfg: dict, file_hash: str, tk: str):
    cfg.pop("_resume_export_delivery", None)
    run_id = uuid.uuid4().hex
    run_kind = "normal"
    # P516：每个任务只记一样东西——原视频地址（链接任务下载完成时才有，见 Z1）
    source_path = str(video_path) if video_path else None
    meta = {"file_hash": file_hash, "task_key": tk, "config": cfg,
            "source_path": source_path, "status": "queued",
            "run_id": run_id, "run_kind": run_kind, "revision": 0,
            **_empty_run_state()}
    # 原子写：写盘失败就不建索引、不启 Worker，也不留下半份 meta。
    _write_json_atomic(job_dir / "meta.json", meta)

    _register_job_index(tk, {"job_id": jid, "status": "queued", "config": cfg, "file_hash": file_hash},
                        prefer=True)

    JOBS[jid] = {
        "id": jid, "status": "queued", "progress": 0,
        "stage": "", "message": "", "error": None,
        "config": cfg,
        "source_path": source_path,
        "last_progress": time.time(),
        "run_id": run_id, "run_kind": run_kind, "revision": 0,
        **_empty_run_state(),
    }
    try:
        worker_manager.start(jid, job_dir, str(video_path), cfg, run_id=run_id, run_kind=run_kind)
    except Exception:
        message = "任务启动失败，请稍后重试。"
        _log.exception("无法启动任务 %s", jid)
        fields = {"error": message, "revision": 1}
        _persist_job_status(jid, "error", fields)
        JOBS[jid].update(status="error", progress=None, **fields)
        with _JOB_INDEX_LOCK:
            _update_hash_index(jid, "error", fields)
        return JSONResponse({"error": message}, status_code=500)
    return {"id": jid, "found": False}


_SUBMIT_JOB_LOCK = threading.Lock()


def _task_api_keys(cfg):
    if _output_mode_of(cfg) == "txt" or is_chinese_language(cfg.get("source_language")):
        return []
    return _current_api_keys()


def _submit_prepared_job(prepared: dict, match_only=False):
    cfg = prepared["cfg"]
    cfg["apiKeys"] = [] if match_only else _task_api_keys(cfg)
    jid = prepared["jid"]
    job_dir = prepared["job_dir"]
    file_hash = prepared["file_hash"]
    video_path = prepared["video_path"]

    tk = _task_key(file_hash, cfg)
    # 核对旧任务可能还要查域名、读断点。移出事件循环后，仍需串行去重和登记。
    with _SUBMIT_JOB_LOCK:
        while existing := GLOBAL_HASH_INDEX.get(tk):
            old_job_id = existing["job_id"]
            with _job_run_lock(old_job_id):
                # 删除可能已移除索引，却因唯一成品仍留着旧目录。
                current = GLOBAL_HASH_INDEX.get(tk)
                if current is None or current["job_id"] != old_job_id:
                    break
                response = _handle_existing_job(current, job_dir, video_path, cfg, match_only)
                if response is not None:
                    return _sanitize_task_payload(response)
                # 未经删除接口已从磁盘消失的旧目录，仍按原有规则试下一张历史卡。
                if GLOBAL_HASH_INDEX.get(tk) is current:
                    break

        if match_only:
            _discard_prepared_job(job_dir)
            return {"found": False}
        return _start_new_job(jid, job_dir, video_path, cfg, file_hash, tk)


@app.post("/api/jobs")
async def create_job(request: Request):
    return await _create_or_match_job(request, match_only=False)


@app.post("/api/match-job")
async def match_job(request: Request):
    """缺密钥时仍可找回同素材、同设置的旧卡，不在匹配请求里启动任务。"""
    return await _create_or_match_job(request, match_only=True)


async def _create_or_match_job(request: Request, *, match_only: bool):
    denied = _require_license()
    if denied is not None:
        return denied
    started = time.monotonic_ns()
    start_ms = time.time_ns() // 1_000_000
    is_upload = "json" not in request.headers.get("content-type", "")
    # 只找旧卡的上传件没有任务归属。未被旧任务接收的临时副本随请求回收。
    staging = tempfile.TemporaryDirectory(prefix="tingmo-match-") if match_only and is_upload else nullcontext()
    with staging as folder:
        try:
            prepared = (await _prepare_upload_job(request, folder) if is_upload
                        else await _prepare_json_job(request))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if isinstance(prepared, JSONResponse):
            return prepared
        result = await asyncio.to_thread(_submit_prepared_job, prepared, match_only)
    if isinstance(result, dict) and (jid := result.get("id") or result.get("job_id")):
        source = JOBS.get(jid) or GLOBAL_HASH_INDEX.get(JOB_ID_TO_HASH.get(jid), {})
        _log.info("tm_perf task.submit start_ms=%d duration_us=%d job_id=%s run_id=%s",
                  start_ms, (time.monotonic_ns() - started) // 1000, jid, source.get("run_id"))
    return result


@app.post("/api/jobs/{job_id}/resume")
def resume_job(job_id: str, payload: dict | None = None):
    denied = _require_license()
    if denied is not None:
        return denied
    this_run = _this_run_settings(payload)
    if isinstance(this_run, JSONResponse):
        return this_run
    job_dir = _validate_job_path(job_id)
    if not job_dir or not job_dir.is_dir():
        return JSONResponse({"error": "未找到该任务"}, status_code=404)
    # 从读取到登记和启动共用任务锁，避免并发继续用旧状态覆盖新轮。
    with _job_run_lock(job_id):
        try:
            job_dir = _confirmed_job_directory(_job_entry(job_id))
        except (OSError, RuntimeError, ValueError):
            return JSONResponse({"error": "未找到该任务"}, status_code=404)
        job_id = job_dir.name
        try:
            pending_meta = _refresh_stopped_job(job_id, job_dir, require_persist=True)
        except OSError:
            return JSONResponse({"error": "保存任务状态失败，请检查磁盘空间或文件权限后重试。"}, status_code=500)
        if pending_meta and pending_meta.get("status") in {"done", "partial"}:
            recovered_status = pending_meta["status"]
            source = {**pending_meta, "id": job_id, "process_alive": False, "progress": 100 if recovered_status == "done" else None}
            return _sanitize_task_payload({
                "ok": True, "found": True, "job_id": job_id, "status": recovered_status,
                **_public_job_response(job_id, source, job_dir),
            })
        with measure("resume.prepare"):
            problem, meta, config, video_path = _resume_problem(job_dir)
        if meta and meta.get("status") in {"running", "queued"} and worker_manager.is_alive(job_id):
            return _sanitize_task_payload({"ok": True, "found": True, "job_id": job_id,
                                           "status": "running", "config": config})
        if meta and meta.get("status") not in {"interrupted", "error"}:
            return JSONResponse({"error": "任务当前不能继续"}, status_code=409)
        requested = this_run.get("action")
        allowed = meta.get("recovery_actions") or []
        if meta.get("failure_kind") == "no_key":
            allowed = ["fill_key", "export_original"]
        if requested is not None and requested not in allowed:
            return JSONResponse({"error": problem or "当前任务不支持此恢复操作。"}, status_code=409)
        if allowed == ["repair_record"] and meta.get("resume_action") != "save":
            if not worker_manager.wait_for_terminal_exit(job_id, meta.get("run_id")):
                return JSONResponse({"error": "请等本轮保存结束再补写记录。"}, status_code=409)
            return _repair_delivered_record(job_dir, meta)
        if requested == "retranscribe" and video_path is not None:
            problem = None
        if problem:
            return JSONResponse({"error": problem}, status_code=409)

        file_hash = str(meta.get("file_hash") or "")
        task_key = _task_key(file_hash, config) if file_hash else meta.get("task_key")
        existing = {**meta, "job_id": job_id}
        with _JOB_INDEX_LOCK:
            if task_key:
                _register_job_index(task_key, existing)

        if meta.get("status") == "error" and not worker_manager.wait_for_terminal_exit(job_id, meta.get("run_id")):
            return JSONResponse({"error": "上一轮任务还在退出，请稍后在这张卡上重试。"}, status_code=409)
        result = _start_existing_job(existing, str(video_path), this_run)
        if result is None:
            return JSONResponse({"error": "任务无法继续"}, status_code=409)
        if result.get("start_failed"):
            return JSONResponse({"error": "任务恢复启动失败，请稍后重试"}, status_code=500)
        return _sanitize_task_payload({"ok": result.get("status") == "running", **result})


def _repair_delivered_record(job_dir, meta):
    """只剩交付件时，核对原凭据再补记录。外部成品始终不作为任务拥有的内部文件。"""
    from types import SimpleNamespace
    from .project_archive import ProjectArchiveError, save_project
    job_id, mode = job_dir.name, _actual_output_mode(meta)
    files = verified_delivery(job_dir, meta["run_id"], mode, {}, fallback=meta.get("delivery"), receipt_only=True)
    if not files or set(files) != set(output_keys(mode)):
        return JSONResponse({"error": "已保存的成品发生了变化，请刷新任务。"}, status_code=409)
    run_id = uuid.uuid4().hex
    folder = str(Path(next(iter(files.values()))["path"]).parent)
    receipt = dict(job_id=job_id, run_id=run_id, output_mode=mode, folder=folder,
                   files={key: dict(item, created=False) for key, item in files.items()})
    record = bound_export_record(job_dir, meta)
    restored = {**meta, **_empty_result_fields(), "run_id": run_id, "result_run_id": run_id,
                "run_kind": "save", "revision": int(meta.get("revision") or 0) + 1,
                "delivery_record_only": True, "output_ready": True, "can_show_output_folder": True,
                "delivery_status": "delivered", "delivery": receipt, "failure_kind": None, "error": None,
                "recovery_actions": [], "resume_action": None, "partial_resume_action": None,
                "missing_outputs": [], "status": "partial" if meta.get("failed_count") else "done"}
    try:
        if record and valid_export_rows(record.get("rows")):
            segments = [SimpleNamespace(**row) for row in record["rows"]]
            save_project(job_id, run_id, record["source_sha256"], segments, lambda: True,
                         sound_conflicts=record.get("sound_conflicts"))
            restored.update(record_project_source=record["source_sha256"], export_id=record["export_id"])
        _write_json_atomic(job_dir / "meta.json", restored)
    except (OSError, ProjectArchiveError) as exc:
        # 新轮次还没有写成。界面和两份日志都沿用刚核实的原轮交付件。
        recovery = save_recovery_fields(job_dir, meta, mode, None, files)
        recovery["error"] = "成品仍在，任务记录未能写入。请检查磁盘后重试。"
        _log_status_error(job_id, meta["run_id"], exc, step="补写交付记录", pending=meta, recovery=recovery)
        return JSONResponse({"error": recovery["error"]}, status_code=500)
    JOBS[job_id] = {**restored, "id": job_id, "process_alive": False}
    with _JOB_INDEX_LOCK:
        _update_hash_index(job_id, restored["status"], restored)
    return {"ok": True, "found": True, "job_id": job_id, "status": restored["status"],
            **_public_job_response(job_id, JOBS[job_id], job_dir)}


# ── v2.05: Active jobs recovery (fallback when localStorage is empty) ──

@app.get("/api/active-jobs")
def get_active_jobs():
    """Return all incomplete jobs from memory index.
    Frontend calls this when localStorage is empty but disk may have
    unfinished work — e.g. user cleared browser data or switched browsers."""
    active = []
    for fh, entry in list(GLOBAL_HASH_INDEX.items()):
        jid = entry["job_id"]
        j = JOBS.get(jid)
        source = j if j else entry
        if source.get("status") in {"interrupted", "error"} and source.get("partial_resume_action") == "retry":
            job_dir = _validate_job_path(jid)
            if job_dir is not None:
                _refresh_stopped_job(jid, job_dir)
                j = JOBS.get(jid)
                source = j if j else entry
        if not _is_recoverable_active_job(jid, source):
            continue
        # 内存中的阶段和进度与单任务查询共用同一份事实；只有从磁盘恢复才丢弃临时字段。
        public_source = {**source, "job_id": jid}
        active.append(_public_job_response(jid, public_source, _validate_job_path(jid)))
    return _sanitize_task_payload({"jobs": active, "busy": _has_running_jobs()})


# ── Job status / download / cancel ──

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, require_fresh: bool = False, request: Request = None):
    if require_fresh:
        if not _validate_job_path(job_id):
            return JSONResponse({"error": "无效的任务编号"}, status_code=400)
        with _job_run_lock(job_id):
            if worker_manager.is_alive(job_id):
                return JSONResponse({"error": "上一轮任务仍在处理或退出，请稍后重试。"}, status_code=409)
            return _get_job_state(job_id, require_fresh=True)
    # 只有本机卡片主动请求时才附成品位置，公开查询和 WebSocket 状态保持无路径。
    include_output_directory = bool(
        request is not None and request.url.hostname in {"127.0.0.1", "localhost"}
        and request.headers.get("x-video-subber-action") == "job-output-directory"
        and (not _DESKTOP_TOKEN or hmac.compare_digest(
            request.headers.get("x-tingmo-desktop", ""), _DESKTOP_TOKEN))
    )
    return _get_job_state(job_id, include_output_directory=include_output_directory)


def _get_job_state(job_id: str, require_fresh: bool = False, *, include_output_directory=False):
    j = JOBS.get(job_id)
    safe_dir = _validate_job_path(job_id)
    if not safe_dir:
        return JSONResponse({"error": "无效的任务编号"}, status_code=400)
    if j:
        meta_path = safe_dir / "meta.json"
        alive = worker_manager.is_alive(job_id)
        if not meta_path.exists() and not alive:
            JOBS.pop(job_id, None)
            _cleanup_hash_index(job_id)
            return JSONResponse({"error": "未找到该任务"}, status_code=404)
        # P346: authoritative convergence — if the worker is gone but the tracked
        # status is still active, converge to interrupted (recoverable) and persist
        # to meta.json + hash index, so the frontend doesn't rely only on local
        # dead-poll detection.
        completed = j.get("status") == "done" or (j.get("status") == "partial" and j.get("output_ready"))
        recheck = completed and (require_fresh or not delivery_still_present(
            safe_dir, _authoritative_run_id(j), _actual_output_mode(j), fallback=j.get("delivery")))
        if not alive and (recheck or j.get("status") in ("running", "queued", "interrupted", "error")):
            try:
                _refresh_stopped_job(job_id, safe_dir, require_persist=require_fresh, check_completed=recheck)
            except OSError:
                return JSONResponse({"error": "保存任务状态失败，请检查磁盘空间或文件权限后重试。"}, status_code=500)
            j = JOBS.get(job_id)
            if not j:
                return JSONResponse({"error": "未找到该任务"}, status_code=404)
            alive = worker_manager.is_alive(job_id)
        j["process_alive"] = alive
        return _public_job_response(job_id, j, safe_dir, include_output_directory=include_output_directory)
    if not j:
        try:
            refreshed = _refresh_stopped_job(job_id, safe_dir, require_persist=require_fresh, check_completed=True)
        except OSError:
            return JSONResponse({"error": "保存任务状态失败，请检查磁盘空间或文件权限后重试。"}, status_code=500)
        meta_path = safe_dir / "meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                # v2.05: priority to GLOBAL_HASH_INDEX (corrected at startup, e.g. "interrupted")
                tk = JOB_ID_TO_HASH.get(job_id)
                status = GLOBAL_HASH_INDEX[tk]["status"] if (tk and tk in GLOBAL_HASH_INDEX) else meta.get("status", "unknown")
                if refreshed:
                    meta.update(refreshed)
                    status = meta["status"]
                return _public_job_response(job_id, {
                    "id": job_id, "status": status,
                    # 投影的原料必须来自 meta：运行身份和上一轮结果，缺一项就会
                    # 被 _public_result_projection 判成"没有归属"。
                    "run_id": meta.get("run_id"),
                    **{key: meta.get(key) for key in _RESULT_FIELDS},
                    "progress": None, "stage": "", "message": "", "error": None,
                    "config": meta.get("config", {}),
                    "source_path": meta.get("source_path"),
                    "last_progress": 0,
                    "process_alive": worker_manager.is_alive(job_id),
                    **_restored_from_meta(meta),
                    "status": status,
                }, safe_dir, include_output_directory=include_output_directory)
            except Exception:
                pass
        return JSONResponse({"error": "未找到该任务"}, status_code=404)


def _open_with_default_app(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))
        return
    command = ["open", "-a", "TextEdit"] if sys.platform == "darwin" else ["xdg-open"]
    subprocess.run(
        [*command, str(path)],
        check=True,
        timeout=10,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@app.post("/api/jobs/{job_id}/log/open")
def open_job_log(job_id: str, request: Request):
    host = request.headers.get("host", "").lower().split(":", 1)[0]
    if (
        request.headers.get("x-video-subber-action") != "open-job-log"
        or host not in {"127.0.0.1", "localhost"}
    ):
        return JSONResponse({"error": "不允许执行此操作"}, status_code=403)

    job_dir = _validate_job_path(job_id)
    if not job_dir or not job_dir.is_dir():
        return JSONResponse({"error": "未找到该任务"}, status_code=404)

    log_root = LOG_DIR.resolve()
    try:
        log_dir = job_log_directory(LOG_DIR, job_id)
    except OSError:
        return JSONResponse({"error": "无法确认当前任务日志的位置"}, status_code=404)
    if log_dir.is_symlink():
        return JSONResponse({"error": "当前任务还没有可打开的日志"}, status_code=404)
    resolved_log_dir = log_dir.resolve()
    try:
        resolved_log_dir.relative_to(log_root)
    except ValueError:
        return JSONResponse({"error": "当前任务还没有可打开的日志"}, status_code=404)
    if not resolved_log_dir.is_dir():
        return JSONResponse({"error": "当前任务还没有可打开的日志"}, status_code=404)

    try:
        log_path = log_target(log_dir / "user.log")
    except OSError:
        return JSONResponse({"error": "无法确认当前任务日志的位置"}, status_code=404)
    if log_path.is_symlink() or not log_path.is_file():
        return JSONResponse({"error": "当前任务还没有可打开的日志"}, status_code=404)
    resolved_log_path = log_path.resolve()
    try:
        resolved_log_path.relative_to(log_root)
    except ValueError:
        return JSONResponse({"error": "当前任务还没有可打开的日志"}, status_code=404)
    if resolved_log_path.parent != resolved_log_dir:
        return JSONResponse({"error": "当前任务还没有可打开的日志"}, status_code=404)

    try:
        _open_with_default_app(resolved_log_path)
    except (OSError, subprocess.SubprocessError):
        return JSONResponse(
            {"error": "无法打开任务日志，请稍后重试"}, status_code=500
        )
    return {"ok": True}


def _saved_output_target(source: dict, fields: dict, job_dir: Path) -> Path | None:
    """按本轮交付记录打开目录。升级前的旧任务沿用当时的保存规则。"""
    from .output_artifacts import saved_output_paths

    config = source.get("config") if isinstance(source, dict) else None
    config = config if isinstance(config, dict) else {}
    mode = _actual_output_mode(source)
    if source.get("status") == "error" or source.get("delivery_record_only"):
        receipt = delivery_receipt(job_dir, _authoritative_run_id(source), mode,
                                   fallback=source.get("delivery"))
        if receipt:
            folder = Path(receipt["folder"])
            if any(verified_output_file(item, folder=folder) for item in receipt["files"].values()):
                return folder
        return None
    if mode == "txt":
        if not fields.get("result_txt"):
            return None
        artifacts = {"txt": Path(fields["result_txt"])}
    else:
        srt = fields.get("result_srt")
        if not srt:
            return None
        video = fields.get("result_video") or srt
        artifacts = {"srt": Path(srt), "burn": Path(video), "mux": Path(video)}
    receipt = delivered_output_folder(job_dir, _authoritative_run_id(source))
    if receipt is not None:
        if receipt.is_dir():
            return receipt
        # 搬走了整个数据根时，凭本轮成品副本确认随根目录搬走的默认成品目录。
        if any(receipt == root / "成品" for root in previous_data_roots()):
            from .output_artifacts import has_matching_output
            migrated = job_dir.parent.parent / "成品"
            preferred = artifacts.get(mode) or artifacts.get("srt")
            if preferred and has_matching_output(preferred, migrated):
                return migrated
        return None
    selected_dir = source.get("export_save_path")
    if selected_dir:
        config = {**config, "savePath": selected_dir}
    destinations = saved_output_paths(
        config, artifacts, mode, source_path=None if selected_dir else source.get("source_path"),
        job_dir=job_dir, legacy=True)
    # burn / mux 优先定位视频；srt 模式只有字幕。
    preferred = destinations.get(mode) or destinations.get("srt")
    if preferred is None:
        return None
    return preferred.parent if preferred.parent.is_dir() else None


def _reveal_in_file_manager(path: Path) -> None:
    """打开实际交付目录，系统命令以独立参数传入。"""
    path = Path(path)
    if sys.platform == "win32":
        os.startfile(str(path))
        return
    command = ["open" if sys.platform == "darwin" else "xdg-open", str(path)]
    subprocess.run(
        command, check=True, timeout=10,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


@app.post("/api/logs/open")
def reveal_global_logs(request: Request):
    host = request.headers.get("host", "").lower().split(":", 1)[0]
    if host not in {"127.0.0.1", "localhost"} or request.headers.get("x-video-subber-action") != "open-logs":
        return JSONResponse({"error": "不允许执行此操作"}, status_code=403)
    path = settings_root() / "logs"
    try:
        try:
            info = direct_path_stat(path)
        except FileNotFoundError:
            runtime_paths.ensure_private_directory(path)
            info = direct_path_stat(path)
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("日志路径不是文件夹")
        _reveal_in_file_manager(path)
    except ValueError:
        return JSONResponse({"error": "日志文件夹的位置无效。"}, status_code=400)
    except (OSError, subprocess.SubprocessError):
        _log.warning("无法打开日志文件夹", exc_info=True)
        return JSONResponse({"error": "无法打开日志文件夹，请稍后重试。"}, status_code=500)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/output/reveal")
def reveal_job_output(job_id: str, request: Request):
    """B2：在文件夹中显示。只接受 job_id，目录由后端从可信交付记录决定。"""
    host = request.headers.get("host", "").lower().split(":", 1)[0]
    if (
        request.headers.get("x-video-subber-action") != "reveal-output"
        or host not in {"127.0.0.1", "localhost"}
    ):
        return JSONResponse({"error": "不允许执行此操作"}, status_code=403)

    job_dir = _validate_job_path(job_id)
    if not job_dir:
        return JSONResponse({"error": "无效的任务编号"}, status_code=400)
    if not job_dir.is_dir():
        return JSONResponse({"error": "未找到该任务"}, status_code=404)

    source = JOBS.get(job_id)
    if not isinstance(source, dict) or source.get("status") not in ("done", "partial", "error"):
        try:
            source = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return JSONResponse({"error": "未找到该任务"}, status_code=404)
    fields = _public_result_projection(source, job_dir)
    if not fields["can_show_output_folder"]:
        return JSONResponse(
            {"error": "本次处理还没有已保存的成品文件"}, status_code=409
        )
    target = _saved_output_target(source, fields, job_dir)
    if target is None:
        return JSONResponse(
            {"error": "本次处理还没有已保存的成品文件"}, status_code=409
        )
    try:
        _reveal_in_file_manager(target)
    except (OSError, subprocess.SubprocessError):
        return JSONResponse(
            {"error": "无法打开成品所在文件夹，请稍后重试"}, status_code=500
        )
    return {"ok": True}


def _handle_worker_terminal(job_id: str, message: dict, publish=None):
    """Worker 终态的唯一入口。在 Worker 读取线程里跑，绝不占用事件循环。

    收到这条消息时成品已经在用户目录里了——Worker 送达之后才宣告完成。父进程
    只在任务锁内登记本轮候选并产生公开终态快照，不搬运、不删源。

    `publish` 由 WorkerManager 按位置传入，新流程不再需要它：搬运期间的进度
    由 Worker 自己发普通 progress 消息。签名保留以匹配调用方。"""
    with _job_run_lock(job_id):
        snapshot = _sync_job_from_worker_message(job_id, message)
        if snapshot is None:
            return None
        j = JOBS.get(job_id)
        if not isinstance(j, dict):
            return snapshot
        terminal = j.get("status")
        if terminal not in ("done", "partial") or not j.get("output_ready"):
            return snapshot
        job_dir = _validate_job_path(job_id)
        if job_dir is None:
            return snapshot
        with _JOB_INDEX_LOCK:
            _update_hash_index(job_id, terminal)
        return job_state.build_public_task_state(j)


def _remove_job_files(job_dir: Path, configured_entry: Path) -> None:
    from .uninstall_inventory import _read_object, undelivered_job_artifacts

    record = job_dir / "meta.json"
    meta = _read_object(record) or {}
    if job_dir != configured_entry:
        # 现有配置允许数据目录的上级是链接。记录里的任务内路径同样换成实际位置来核对。
        for key in ("source_path", "result_srt", "result_txt", "result_video"):
            value = meta.get(key)
            if isinstance(value, str) and (path := Path(value)).is_relative_to(configured_entry):
                meta[key] = str(job_dir / path.relative_to(configured_entry))
    entries = list(job_dir.iterdir())
    preserve = undelivered_job_artifacts(job_dir, meta, entries, _job_roots())
    root = runtime_paths.installed_data_dir()
    if root is not None:
        # 只删除该实例实际写入且未变化的任务文件。默认成品的凭据独立保存在 Data。
        from .uninstall_inventory import remove_owned_job_files
        if job_dir.parent != root / "jobs":
            raise ValueError("任务不属于当前安装位置")
        original = meta.get("source_path")
        if isinstance(original, str) and original:
            preserve.add(Path(original))
        remove_owned_job_files(job_dir, keep=preserve)
        return
    if not preserve:
        shutil.rmtree(job_dir)
        return

    parents = {parent for artifact in preserve for parent in artifact.parents}

    def prune(entry: Path):
        if entry in preserve:
            return
        if entry in parents:
            direct_path_stat(entry)
            for child in entry.iterdir():
                prune(child)
            return
        info = entry.lstat()
        if not stat.S_ISDIR(info.st_mode):
            entry.unlink()
        elif is_link_or_reparse_point(info):
            entry.rmdir()  # 移除 Windows 目录联接本身
        else:
            shutil.rmtree(entry)

    for entry in entries:
        if entry != record:
            prune(entry)
    # 老任务有些成品只靠记录才能认出。仅留识别成品用的路径，防止重试删除时误删。
    kept_paths = {str(path) for path in preserve}
    retained = {key: value for key in ("result_srt", "result_txt", "result_video")
                if isinstance(value := meta.get(key), str) and str(Path(value)) in kept_paths}
    if retained:
        _write_json_atomic(record, {"status": "cancelled", **retained})
    else:
        record.unlink(missing_ok=True)


@app.delete("/api/jobs/{job_id}")
def cancel_job(job_id: str):
    from .uninstall_inventory import _read_object

    if not _valid_job_id(job_id):
        return JSONResponse({"error": "无效的任务编号"}, status_code=400)

    with _job_run_lock(job_id):
        try:
            matches = {}
            for root in _job_roots():
                entry = root / job_id
                try:
                    entry.lstat()
                except FileNotFoundError:
                    continue
                folder = _confirmed_job_directory(entry)
                matches.setdefault(folder, root / folder.name)
            if not matches:
                return {"ok": True}
            if len(matches) != 1:
                raise ValueError("多个任务目录使用同一编号")
            job_dir, configured_entry = next(iter(matches.items()))
            job_id = job_dir.name
            directory_info = direct_path_stat(job_dir)
            if job_id not in JOBS and job_id not in JOB_ID_TO_HASH:
                meta = _read_object(job_dir / "meta.json") or {}
                has_identity = any(isinstance(meta.get(key), str) and meta[key] for key in (
                    "file_hash", "task_key", "run_id", "source_path",
                ))
                has_retained_output = any(_result_path_in_job(meta.get(key), job_dir)
                                          for key in ("result_srt", "result_txt", "result_video"))
                if not (has_identity or has_retained_output
                        or (isinstance(meta.get("config"), dict) and meta.get("status") in (
                            "queued", "running", "interrupted", "done", "partial", "error", "cancelled",
                        ))):
                    return JSONResponse({"error": "无法确认这是听墨任务，已保留其中的文件。"}, status_code=404)
        except (OSError, ValueError, RuntimeError):
            return JSONResponse({"error": "无法确认任务文件夹，已保留其中的文件。"}, status_code=400)

        try:
            worker_manager.cancel(job_id)
            if worker_manager.is_alive(job_id):
                return JSONResponse({"error": "任务还在停止，请稍后再点删除。"}, status_code=409)
            if not os.path.samestat(directory_info, direct_path_stat(job_dir)):
                return JSONResponse({"error": "任务文件夹已变化，已保留其中的文件。"}, status_code=409)
            _remove_job_files(job_dir, configured_entry)
        except (OSError, ValueError, RuntimeError):
            _log.warning("任务文件未能清理: %s", job_id, exc_info=True)
            return JSONResponse({"error": "暂时无法清理任务文件，请稍后重试或查看日志。"}, status_code=500)

        j = JOBS.pop(job_id, None)
        if j:
            j["status"] = "cancelled"
        with _JOB_INDEX_LOCK:
            _cleanup_hash_index(job_id)
        return {"ok": True}


@app.post("/api/jobs/{job_id}/partial-action")
def partial_action(job_id: str, payload: dict):
    safe_dir = _validate_job_path(job_id)
    if not safe_dir or not safe_dir.is_dir():
        return JSONResponse({"error": "未找到该任务"}, status_code=404)
    lock = _job_run_lock(job_id)
    if not lock.acquire(blocking=False):
        return JSONResponse({"error": "任务正在处理，请稍后"}, status_code=409)
    try:
        try:
            safe_dir = _confirmed_job_directory(_job_entry(job_id))
        except (OSError, RuntimeError, ValueError):
            return JSONResponse({"error": "未找到该任务"}, status_code=404)
        job_id = safe_dir.name
        meta_path = safe_dir / "meta.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return JSONResponse({"error": "任务记录损坏"}, status_code=409)
        if meta.get("status") != "partial" or worker_manager.is_alive(job_id):
            return JSONResponse({"error": "任务当前不能执行该操作"}, status_code=409)
        action = payload.get("action")
        if action not in {"retry", "accept"}:
            return JSONResponse({"error": "无效操作"}, status_code=400)
        if _actual_output_mode(meta) == "txt":
            # 旧版外语 TXT 可能停在补翻或接受译文。两种按钮都只能从听写稿导出原话。
            if _source_video(meta) is None or not recognition_available(safe_dir, meta):
                return JSONResponse({"error": "缺少原片或听写记录。请重新选片后导出原语言文稿。"}, status_code=409)
            result = _start_existing_job({**meta, "job_id": job_id}, meta["source_path"], {"action": "export_original"})
            if not result or result.get("status") != "running":
                return JSONResponse({"error": "无法开始导出原语言文稿。"}, status_code=409)
            return _sanitize_task_payload({"ok": True, **result})
        video_path = _source_video(meta)  # P516：只看任务记录里那一个地址
        if video_path is None:
            stored_source = meta.get("source_path")
            if (action == "accept" and _actual_output_mode(meta) in DOCUMENT_MODES
                    and isinstance(stored_source, str) and stored_source):
                video_path = Path(stored_source)
            else:
                return JSONResponse({
                    "error": "找不到原视频，请把它放回原来的位置，或重新拖进来"
                }, status_code=409)
        snapshot = _partial_snapshot_from_disk(safe_dir, meta)
        if snapshot.get("snapshot_incomplete"):
            return JSONResponse({
                "error": "任务记录不完整，无法安全重试。请重新提交原视频。"
            }, status_code=409)
        authoritative_config = copy.deepcopy(meta.get("config", {}))
        if action == "retry":
            # P512：Key 由 _apply_this_run 从设置文件读（与门口检测同一份）；
            # 「保留未翻译字幕并生成文件」不调用 AI，不处理 Key（D2，worker 内现算为空）。
            this_run = _this_run_settings(payload)
            if isinstance(this_run, JSONResponse):
                return this_run
            authoritative_config = _apply_this_run(authoritative_config, this_run)
        retry_count = int(meta.get("retry_count", 0)) + (1 if action == "retry" else 0)
        file_hash = str(meta.get("file_hash") or "")
        if not file_hash:
            old_key = JOB_ID_TO_HASH.get(job_id)
            old_entry = GLOBAL_HASH_INDEX.get(old_key, {}) if old_key else {}
            file_hash = str(old_entry.get("file_hash") or "")
        if not file_hash and authoritative_config.get("source_url"):
            file_hash = hashlib.sha256(
                authoritative_config["source_url"].encode()
            ).hexdigest()
        if not file_hash:
            try:
                file_hash = _hash_local_file(str(video_path))
            except Exception:
                return JSONResponse({"error": "无法确认原视频身份，请重新提交"}, status_code=409)

        old_task_key = (
            JOB_ID_TO_HASH.get(job_id)
            or meta.get("task_key")
            or _task_key(file_hash, meta.get("config", {}))
        )
        new_task_key = _task_key(file_hash, authoritative_config)
        run_id = uuid.uuid4().hex
        run_kind = "partial_retry" if action == "retry" else "accept_partial"
        run_config = copy.deepcopy(authoritative_config)
        run_config.pop("_resume_export_delivery", None)
        if action == "retry":
            run_config["_partial_retry"] = True
        else:
            run_config["_accept_partial"] = True
            if _actual_output_mode(meta) in DOCUMENT_MODES:
                run_config["_export_only"] = True
                run_config["_export_id"] = run_id
                run_config["_export_source_run_id"] = meta.get("run_id")
                run_config["_previous_export_id"] = meta.get("export_id")
                run_config["_export_compare_previous"] = bool(meta.get("output_ready"))
                chosen_path = payload.get("savePath")
                if isinstance(chosen_path, str):
                    run_config["_export_target_dir"] = str(output_directory(chosen_path))
        run_config["_retry_count"] = retry_count
        run_config["_previous_failed_keys"] = meta.get("failed_keys", [])
        run_config["_consecutive_no_progress"] = int(
            meta.get("consecutive_no_progress", 0)
        )
        retry_state = {}
        if action == "retry":
            retry_state = {
                "retry_started_at": time.time(),
                "retry_initial_failed_count": int(meta.get("failed_count", 0)),
                "retry_processed_count": 0,
                "retry_new_success_count": 0,
                "retry_status": "running",
            }
            run_config["_retry_started_at"] = retry_state["retry_started_at"]
            run_config["_retry_initial_failed_count"] = retry_state[
                "retry_initial_failed_count"
            ]

        with _JOB_INDEX_LOCK:
            collision = GLOBAL_HASH_INDEX.get(new_task_key)
            indexed_duplicate = JOB_ID_TO_HASH.get(job_id) == f"{new_task_key}:{job_id}"
            if collision and collision.get("job_id") != job_id and not indexed_duplicate:
                return JSONResponse({"error": "相同视频和设置已有另一个任务"}, status_code=409)

            old_index_entry = GLOBAL_HASH_INDEX.get(old_task_key)
            if old_index_entry and old_index_entry["job_id"] != job_id:
                old_index_entry = None
            previous_revision = max(
                int(meta.get("revision", 0) or 0),
                int((JOBS.get(job_id) or {}).get("revision", 0) or 0),
            )
            next_revision = previous_revision + 1
            # P388: 新一轮先撤销上一轮的成品资格（_empty_run_state），Worker 启动前就已生效。
            round_fields = _round_fields(
                config=authoritative_config, run_id=run_id, run_kind=run_kind,
                revision=next_revision, resume_action=action,
                extra={"file_hash": file_hash, "task_key": new_task_key,
                       "stage": "translate" if action == "retry" else "copy",
                       "retry_count": retry_count,
                       "export_id": run_id if run_config.get("_export_only") else None,
                       "export_source_id": meta.get("export_id") if run_config.get("_export_only") else None,
                       "export_save_path": run_config.get("_export_target_dir"),
                       "actual_output_mode": meta.get("actual_output_mode") if action == "accept" else None,
                       **(_export_quality_fields(meta) if run_config.get("_export_only") else {}),
                       **retry_state},
            )
            new_meta = copy.deepcopy(meta)
            new_meta.update(round_fields)
            new_meta.pop("error", None)
            try:
                _write_json_atomic(meta_path, new_meta)
            except Exception as exc:
                # 首次写盘失败时工人尚未启动，不应虚构一个新轮次。
                _log.error("[worker:%s] 保存任务状态失败: %s", job_id, exc)
                return JSONResponse({"error": "保存任务状态失败，请检查磁盘空间或文件权限后重试。"}, status_code=500)
            try:
                entry = copy.deepcopy(old_index_entry or {})
                entry.update({
                    **round_fields,
                    "job_id": job_id,
                    "file_hash": file_hash,
                })
                _register_job_index(new_task_key, entry)

                JOBS.setdefault(job_id, {
                    "id": job_id,
                    "source_path": new_meta.get("source_path"),
                })
                JOBS[job_id].pop("current_state", None)
                JOBS[job_id].update(snapshot)
                JOBS[job_id].update({
                    "message": "正在重试失败部分…" if action == "retry" else "正在准备保存成品",
                    **round_fields,
                })
                worker_manager.start(
                    job_id, safe_dir, str(video_path), run_config,
                    run_id=run_id, run_kind=run_kind,
                )
            except Exception:
                # P388/P1-B: 新一轮启动失败 → error + 空结果四元组。
                # 不回滚到 partial：start() 可能已经拉起进程，回退 run_id 会让
                # 孤儿 Worker 的消息被当成当前轮次接受。改为保持新身份并收敛为
                # error，保留原动作和统计，用户通过 /resume 继续同一动作。
                failure_message = (
                    "重试失败部分没能启动，请稍后继续。"
                    if action == "retry"
                    else "生成字幕文件没能启动，请稍后继续。"
                )
                failed_meta = copy.deepcopy(new_meta)
                failed_meta.update({
                    "status": "error",
                    "error": failure_message,
                    "partial_resume_action": action,
                    **_empty_run_state(),
                })
                try:
                    _write_json_atomic(meta_path, failed_meta)
                except OSError:
                    pass
                # 磁盘、索引、内存保持同一个新身份，/resume 才能读到正确动作。
                entry = copy.deepcopy(old_index_entry or {})
                entry.update({
                    **round_fields,
                    "job_id": job_id,
                    "status": "error",
                    "error": failure_message,
                    "file_hash": file_hash,
                    "partial_resume_action": action,
                    **_empty_run_state(),
                })
                _register_job_index(new_task_key, entry)
                JOBS.setdefault(job_id, {"id": job_id})
                JOBS[job_id].update({
                    "status": "error",
                    "progress": None,
                    "error": failure_message,
                    "partial_resume_action": action,
                    **_empty_run_state(),
                })
                return JSONResponse({"error": failure_message}, status_code=500)

        return _sanitize_task_payload({
            "ok": True, "job_id": job_id, "action": action,
            "config": authoritative_config,
        })
    finally:
        lock.release()


# ── Video download ──

@app.post("/api/download-video")
def download_video_endpoint(payload: dict | None = None):
    """Download a video from URL, return local file path."""
    denied = _require_license()
    if denied is not None:
        return denied
    url = (payload or {}).get("url", "").strip()
    if not url:
        return JSONResponse({"error": "请提供视频链接"}, status_code=400)
    if not _verify_safe_url(url):
        return JSONResponse({"error": "仅支持安全的 http/https 链接"}, status_code=400)
    from .core.video_downloader import download_video, is_ytdlp_available
    if not is_ytdlp_available():
        return JSONResponse({"error": "yt-dlp 未安装，无法下载视频"}, status_code=500)
    dl_dir = data_root() / "downloads"
    try:
        runtime_paths.ensure_private_directory(dl_dir, confined=True)
    except (OSError, ValueError):
        return JSONResponse({"error": "无法使用下载目录，请检查资料目录和权限。"}, status_code=500)
    result = download_video(url, str(dl_dir))
    if not result:
        return JSONResponse({"error": "下载失败，请检查链接是否有效"}, status_code=500)
    video_path, _audio_path = result
    return {"ok": True, "path": video_path, "filename": Path(video_path).name}

# ── WebSocket ──

@app.websocket("/ws/{job_id}")
async def websocket_progress(websocket: WebSocket, job_id: str):
    await ws_manager.register(job_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.unregister(job_id, websocket)
    except Exception:
        ws_manager.unregister(job_id, websocket)


# ── Tracking: sync JOBS dict from worker messages ──

def _sync_job_from_worker_message(job_id: str, message: dict):
    j = JOBS.get(job_id)
    if not j:
        return None
    # P1-A: 权威身份缺失、为空或非法 → 当前没有可授权运行，一律拒绝。
    current_run_id = _authoritative_run_id(j)
    if not current_run_id or message.get("run_id") != current_run_id:
        _log.info(
            "[worker:%s] 丢弃无权运行消息: current=%r incoming=%r type=%s",
            job_id,
            j.get("run_id"),
            message.get("run_id"),
            message.get("type"),
        )
        return None
    lock = _job_run_lock(job_id)
    with lock:
        # 拿到锁后重新核对，防止等锁期间已经切换到新一轮。
        if _authoritative_run_id(JOBS.get(job_id)) != current_run_id:
            return None
        _sync_current_job_message(job_id, j, message)
        return job_state.build_public_task_state(j)


def _log_status_error(job_id, run_id, exc, *, step="保存最终任务状态", pending=None, recovery=None):
    source = JOBS.get(job_id)
    run_id = run_id or _authoritative_run_id(source)
    detail = save_error_detail(exc)
    signature = (run_id, step, hashlib.sha256(detail.encode()).hexdigest())
    previous = (source or {}).get("_logged_status_error")
    if recovery is None:
        if previous and previous["signature"] == signature:
            return
        recovery = _record_write_failure(_job_entry(job_id), {**(source or {}), **(pending or {}), "run_id": run_id})
    fact = save_failure_fact(job_id, run_id, step, exc, recovery)
    debug, human = save_failure_lines(fact)
    legacy = "source_language" not in ((pending or {}).get("config") or (source or {}).get("config") or {})
    line = (detail + "\n" if legacy else "") + debug
    _log.error("[worker:%s] %s", job_id, line)
    try:
        folder = job_log_directory(LOG_DIR, job_id)
        runtime_paths.ensure_private_directory(folder)
        path = folder / "debug.log"
        # 同进程运行时，根日志可能已直接写入该任务的调试文件。
        direct = any(isinstance(h, ManagedLogHandler) and h.stream is not None
                     and Path(h.baseFilename).parent == folder for h in logging.getLogger().handlers)
        if not direct and not path.is_symlink() and not folder.is_symlink():
            append_job_line(path, f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}")
        locations = recovery.get("delivery", {}).get("files", {})
        if locations and legacy:
            human += " 保存位置为 " + "、".join(item["path"] for item in locations.values())
        append_job_line(folder / "user.log", f"{time.strftime('%H:%M:%S')} {human}")
        if source is not None:
            source["_logged_status_error"] = {"signature": signature, "recovery": recovery}
            source["user_log_run_id"] = run_id
    except OSError:
        pass


def _record_write_failure(job_dir: Path, source: dict) -> dict:
    mode = _actual_output_mode(source)
    from .core.safe_archive import read_json_archive
    disk = read_json_archive(job_dir / "meta.json")
    if isinstance(disk, dict) and disk.get("run_id") == source.get("run_id"):
        source = {**disk, **source}
    material = verified_export(job_dir, source)
    files = verified_delivery(job_dir, source.get("run_id"), mode,
                              material["results"] if material else source, fallback=source.get("delivery"),
                              checked_video=material and material["checked_video"], receipt_only=not material)
    fields = save_recovery_fields(job_dir, source, mode, material, files)
    if fields["delivery_status"] == "delivered":
        fields["error"] = "成品已保存，但任务记录未能更新。可以补写任务记录，已保存的文件不会重复生成。"
    else:
        fields["error"] = "保存任务状态失败。" + fields["error"]
    if material:
        fields["export_id"] = material["export_id"]
    if files:
        receipt = delivery_receipt(job_dir, source.get("run_id"), mode, fallback=source.get("delivery"))
        fields["delivery"] = {**receipt, "files": files}
    return {**fields, "status": "error", "stage": "copy"}


def _mark_terminal_persist_error(j: dict, job_id: str, fields=None) -> None:
    job_dir = _job_entry(job_id)
    if fields:
        j.update(fields)
    logged = j.get("_logged_status_error")
    if logged and logged["signature"][0] == j.get("run_id"):
        j.update(logged["recovery"], user_log_run_id=j.get("run_id"))
    else:
        j.update(_record_write_failure(job_dir, j))
    j.update(progress=None, revision=int(j.get("revision", 0) or 0) + 1,
             message=None, activity=None, transcription_phase=None, engine_status=None)
    if fields:
        _ensure_error_user_log(job_id)


_RUNNING_MESSAGE_TYPES = frozenset({
    "progress", "transcription_progress", "retry_progress", "engine_status",
})

_RUNNING_MESSAGE_EXCLUDED = frozenset({
    "type", "percent", "detail",
    *_RESULT_FIELDS,
    "delivery", "delivery_status", "is_delivering", "can_show_output_folder",
})

_RUNNING_DURABLE_FIELDS = frozenset({
    "run_id", "stage", "recognized_language", "audio_only", "retry_started_at", "retry_initial_failed_count",
    "retry_processed_count", "retry_new_success_count", "retry_status", "actual_output_mode",
})


def _running_fields_from_message(message: dict) -> dict:
    """运行中消息 → 任务字段。反向排除，新增字段零登记。

    JOBS 保留 Worker 的原始任务事实；公开文案由 job_state 即时生成。
    """
    fields = {key: value for key, value in message.items()
              if key not in _RUNNING_MESSAGE_EXCLUDED}
    fields["progress"] = job_state.running_percent(
        message.get("percent"), message.get("substage") or message.get("transcription_phase"))
    fields["message"] = message.get("message")
    fields["activity"] = message.get("detail")
    fields["current_action"] = message.get("current_action")
    fields["substage"] = message.get("substage")
    if message.get("type") == "engine_status":
        fields.setdefault("stage", "translate")
        for _raw in ("engine_category", "phase", "failure_kind"):
            fields.pop(_raw, None)
        fields["engine_status"] = {
            "engine_category": message.get("engine_category"),
            "phase": message.get("phase"),
            "failure_kind": message.get("failure_kind"),
        }
    else:
        fields["engine_status"] = None
    if message.get("type") == "transcription_progress":
        fields.setdefault("stage", "transcribe")
    else:
        fields["transcription_phase"] = None
    return fields


def _step_for_recovery(fields):
    """检查阶段沿用识别进度通道。保存步骤名，重开后无需靠百分比推测。"""
    stage = fields.get("stage")
    substage = fields.get("substage") or fields.get("transcription_phase")
    if stage == "transcribe" and (
            substage in ("organizing", "analyzing_sound", "completed", "checking_speech_timing", "checking_subtitles")
            or (job_state.running_percent(fields.get("progress")) or 0) >= 33):
        return "subtitle_check"
    return stage

_TERMINAL_MESSAGE_EXCLUDED = frozenset({
    "type", "status", "action_error", "percent", "detail", "message",
    "technical_detail",
    *_RESULT_FIELDS,
})


def _terminal_fields_from_message(message: dict) -> dict:
    """终态消息 → 任务字段。反向排除，新增字段零登记。"""
    fields = {key: value for key, value in message.items()
              if key not in _TERMINAL_MESSAGE_EXCLUDED}
    if _SOUND_REFERENCE_FIELD in fields:
        fields[_SOUND_REFERENCE_FIELD] = _normalize_sound_reference(
            fields[_SOUND_REFERENCE_FIELD]
        )
    return fields


def _sync_current_job_message(job_id: str, j: dict, message: dict) -> None:
    j["last_progress"] = time.time()
    message_type = message.get("type")
    revision = int(j.get("revision", 0) or 0) + 1

    if message_type in _RUNNING_MESSAGE_TYPES:
        if j.get("status") in (*_TERMINAL_STATUSES, "interrupted", "cancelled"):
            return
        fields = _running_fields_from_message(message)
        if message_type == "transcription_progress" and any(
            fields.get(key) != j.get(key)
            for key in ("completed_segments", "total_segments", "audio_processed_duration", "whisper_attempt")
        ):
            fields["transcription_progress_revision"] = revision
        next_status = "running" if j.get("status") in ("queued", "running") else j.get("status")
        durable = {
            key: value for key, value in fields.items()
            if key in _RUNNING_DURABLE_FIELDS
        }
        if "stage" in durable:
            durable["stage"] = _step_for_recovery(fields)
        durable["revision"] = revision
        if not _persist_job_status(job_id, next_status, durable):
            _mark_terminal_persist_error(j, job_id)
            return
        j.update(fields)
        j["status"] = next_status
        j["revision"] = revision
        return

    if message_type == "audio_track_status":
        source_audio_state = message.get("source_audio_state", "unknown")
        if source_audio_state not in {"has_audio", "no_audio", "unknown"}:
            source_audio_state = "unknown"
        if not _persist_job_status(job_id, "running", {
            "source_audio_state": source_audio_state, "revision": revision,
        }):
            return
        j.update({"source_audio_state": source_audio_state,
                  "status": "running", "revision": revision})
        return

    if message_type == "token_usage":
        j["token_usage"] = message.get("usage")
        return

    if message_type == "source_ready":
        # Z1：链接任务下载完成——下载好的文件就是这个任务的原视频地址，只写这一次。
        # 任务记录只由主程序写，干活程序经汇报交过来。
        path = message.get("path")
        if isinstance(path, str) and path and Path(path).is_file():
            _set_source_path(job_id, path)
            j["revision"] = revision
        return

    if message_type not in {"done", "partial", "error"}:
        return

    fields = _terminal_fields_from_message(message)
    job_dir = _validate_job_path(job_id)
    run_id = _authoritative_run_id(j)
    fields.update(_verified_result_fields(
        job_id, run_id, message, output_ready=False, output_mode=_actual_output_mode({**j, **fields}),
    ))
    fields.update(revision=revision, engine_status=None, transcription_phase=None,
                  can_show_output_folder=False, delivery_status="none")
    if message_type == "error":
        fields.setdefault("stage", _step_for_recovery(j))
        error_message = message.get("message")
        fields["error"] = error_message if isinstance(error_message, str) else "处理失败"
        fields.setdefault("resume_action", None)
        if fields.get("resume_action") == "save" or fields.get("failure_kind") in (
                *job_state.SAVE_FAILURE_KINDS, "invalid_export_material", "unconfirmed_output"):
            fields["partial_resume_action"] = None
            source = _checked_save_state(job_dir, {**j, **fields, "status": "error"})
            for key in ("failure_kind", "resume_action", "error", "stage", "actual_output_mode", "export_id",
                        "recovery_actions", "missing_outputs", "assets", "can_show_output_folder", "delivery_status"):
                if key in source:
                    fields[key] = source[key]
    else:
        fields.update(resume_action=None, failure_kind=None, error=None)
        if message_type == "done" or message.get("output_ready"):
            from .core.safe_archive import read_json_archive
            disk = read_json_archive(job_dir / "meta.json") if job_dir else None
            completed = None
            if isinstance(disk, dict) and disk.get("run_id") == run_id:
                completed = _recover_completed_checkpoint(job_dir, disk)
            if (not completed or completed["status"] != message_type
                    or any(completed.get(key) != fields.get(key) for key in
                           ("result_srt", "result_txt", "result_video", "result_run_id"))):
                message_type = "error"
                fields.update(_unconfirmed_output())
            else:
                fields.update({k: completed[k] for k in (
                    "output_ready", "delivery_status", "can_show_output_folder",
                    "actual_output_mode", "output_in_products_folder")})
                fields["delivery"] = None
            fields.pop("status", None)
    if message_type == "partial" and isinstance(message.get("action_error"), str):
        fields["action_error"] = message["action_error"]

    if not _persist_job_status(
        job_id, message_type, fields,
        clear_partial_action=message_type in {"done", "partial"},
    ):
        _mark_terminal_persist_error(j, job_id, fields)
        return

    j.update(fields)
    if message_type in {"done", "partial"}:
        j.pop("partial_resume_action", None)
    j["status"] = message_type
    j["progress"] = 100 if message_type == "done" else None
    j["revision"] = revision
    j["message"] = None
    j["activity"] = None
    if message_type == "partial" and not message.get("action_error"):
        j.pop("action_error", None)
    if message_type in {"done", "partial", "error"}:
        with _JOB_INDEX_LOCK:
            tk = JOB_ID_TO_HASH.get(job_id)
            if tk and tk in GLOBAL_HASH_INDEX:
                GLOBAL_HASH_INDEX[tk].update(fields)
                if message_type in {"done", "partial"}:
                    GLOBAL_HASH_INDEX[tk].pop("partial_resume_action", None)


def _ensure_error_user_log(job_id: str) -> None:
    """同一轮只补一次；上一轮留下的用户提示不能挡住这一轮。"""
    from .key_manager import scrub_logs
    source = JOBS.get(job_id) or {}
    run_id = source.get("run_id")
    try:
        log_dir = job_log_directory(LOG_DIR, job_id)
        path = log_dir / "user.log"
        if log_dir.is_symlink():
            return
        runtime_paths.ensure_private_directory(log_dir)
        actual = log_target(path)
        if actual.is_symlink():
            return
        if source.get("user_log_run_id") == run_id and actual.is_file() and actual.stat().st_size:
            return
        message = job_state.safe_public_text(source.get("error"), source)
        message = message or "处理失败了。请先重试一次，如果仍然失败，请查看任务日志。"
        if source.get("can_show_output_folder"):
            receipt = delivery_receipt(_job_entry(job_id), run_id, _actual_output_mode(source),
                                       fallback=source.get("delivery"))
            if receipt:
                paths = [str(p) for item in receipt["files"].values()
                         if (p := verified_output_file(item, folder=Path(receipt["folder"])))]
                if paths:
                    message += " 保存位置为 " + "、".join(paths)
        line = scrub_logs(" ".join(message.splitlines()))
        append_job_line(path, f"{time.strftime('%H:%M:%S')} {line}")
        source["user_log_run_id"] = run_id
    except OSError:
        pass


def _sync_job_from_worker_exit(
    job_id: str,
    run_id: str | None,
    process,
    exit_code: int,
    last_message_type: str | None,
):
    """Converge the current run from disk after all stdout messages are handled."""
    lock = _job_run_lock(job_id)
    with lock:
        j = JOBS.get(job_id)
        if not j:
            return None
        current_run_id = j.get("run_id")
        if current_run_id and run_id != current_run_id:
            return job_state.build_public_task_state(j)

        job_dir = _validate_job_path(job_id)
        if not job_dir:
            return job_state.build_public_task_state(j)
        meta_path = job_dir / "meta.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {"status": "running", "config": j.get("config", {})}

        meta_run_id = meta.get("run_id")
        if meta_run_id and run_id != meta_run_id:
            return job_state.build_public_task_state(j)

        terminal = meta.get("status")
        if terminal in {"done", "partial"} and j.get("status") != terminal:
            terminal = _reconcile_job_status_on_disk(job_dir, meta)
        if terminal not in {"done", "partial", "error"}:
            # D-1 补修 B1：干活程序没留原因就停（关软件、被系统结束、自身崩溃），
            # 与启动扫描、按编号查状态走同一条规则：有成果判完成，否则记中断（可一键继续）。
            # 不判断退出码。退出码只进日志。
            _log.info("[worker:%s] 未留终态即退出（退出码 %s），按共用规则收敛", job_id, exit_code)
            if meta.get("status") not in ("running", "queued"):
                meta["status"] = "running"  # 记录缺状态字段 / 状态异常：干活程序刚退出，按运行中收敛
            terminal = _reconcile_job_status_on_disk(job_dir, meta)
            try:
                disk_status = json.loads(meta_path.read_text(encoding="utf-8")).get("status")
            except Exception:
                disk_status = None
            if disk_status != terminal and not meta.get("can_show_output_folder"):
                # 写盘失败：内存不得比磁盘先宣布结果，照旧报出原因（磁盘满 / 无权限）。
                terminal = "error"
                meta["status"] = "error"
                meta["error"] = (
                    "保存任务状态失败，请检查磁盘空间或文件权限后重试。"
                )

        j.update(_restored_from_meta(meta))
        for key in (*_RESULT_FIELDS, "delivery"):
            if key in meta:
                j[key] = meta[key]
        j["status"] = terminal
        j["process_alive"] = False
        if terminal == "error":
            _ensure_error_user_log(job_id)  # P384：错误终态确保 user.log 有一句人话
        j["progress"] = 100 if terminal == "done" and j.get("output_ready") else None
        with _JOB_INDEX_LOCK:
            _update_hash_index(job_id, terminal, _restored_from_meta(meta))
        return job_state.build_public_task_state(j)


worker_manager.set_progress_callback(_sync_job_from_worker_message)
worker_manager.set_exit_callback(_sync_job_from_worker_exit)
worker_manager.set_terminal_callback(_handle_worker_terminal)


# ── Frontend static files ──

@app.api_route(
    "/api/{unmatched_path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
def api_not_found(unmatched_path: str):
    return JSONResponse({"error": "not found"}, status_code=404)

FRONTEND = frontend_dir()
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")


def _default_run_port(default: int = 8766) -> int:
    raw = os.environ.get("VSUB_PORT")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_run_args(argv=None):
    import argparse
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=_default_run_port())
    parser.add_argument("--no-reload", action="store_true")
    args, _unknown = parser.parse_known_args(argv)
    return args


def run(argv=None):
    args = _parse_run_args(argv)
    reload_flag = not args.no_reload
    if _DESKTOP_TOKEN:
        # 打包版也让控制台输出及时进入 Rust 收集管道。
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
    print(f"{app.title} -> http://localhost:{args.port}  (reload={'on' if reload_flag else 'off'})")
    uvicorn.run(
        "backend.main:app" if reload_flag else app,
        host=args.host, port=args.port,
        reload=reload_flag,
        reload_dirs=[str(FRONTEND), str(Path(__file__).parent)] if reload_flag else None,
    )


if __name__ == "__main__":
    run()
