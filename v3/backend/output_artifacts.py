"""Shared output naming and validation for worker and crash recovery."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import subprocess
import time
from pathlib import Path

from .core.checkpoint import UnsafeCachePath, ensure_no_symlink
from .core.safe_archive import LARGE_ARCHIVE_MAX_BYTES, read_json_archive, write_json_archive
from .runtime_paths import (LEGACY_OUTPUT, direct_path_stat, ensure_private_directory,
                            output_directory, subprocess_no_window_kwargs)

_SRT_TIMELINE = re.compile(
    r"\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}"
)
_FFPROBE_TIMEOUT = 30
_COMPARE_CHUNK_SIZE = 1024 * 1024
DOCUMENT_MODES = ("srt", "txt")
VIDEO_MODES = ("burn", "mux")
CUSTOM_OUTPUT_NAME = "听墨成品"


def _folder_identity(folder: Path, info: os.stat_result) -> dict:
    return {"schema_version": 1, "path": str(folder), "device": info.st_dev, "file_id": info.st_ino}


def output_folder_identity(folder: Path) -> dict | None:
    """自选目录沿用设置里已经保存的目录身份，成品目录内不放任何记录。"""
    from .config_manager import OUTPUT_HISTORY, _read_config_data
    try:
        info = direct_path_stat(folder)
        history = _read_config_data().get(OUTPUT_HISTORY)
        identity = _folder_identity(folder, info)
        if (stat.S_ISDIR(info.st_mode) and isinstance(history, dict)
                and history.get(str(folder)) == identity):
            return identity
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _remove_legacy_output_marker(folder: Path, info: os.stat_result) -> None:
    """仅清除旧版为这个目录写入的身份记录，同名个人文件保留。"""
    marker = folder / ".tingmo-output.json"
    try:
        original = direct_path_stat(marker)
        if (stat.S_ISREG(original.st_mode) and original.st_nlink == 1
                and read_json_archive(marker, max_bytes=8192) == _folder_identity(folder, info)
                and os.path.samestat(original, direct_path_stat(marker))):
            marker.unlink()
    except (OSError, ValueError, RecursionError):
        pass  # 缺失或无法核实、移除时，仍可继续保存成品。


def ensure_output_folder(folder: Path, *, dedicated: bool = False) -> dict | None:
    """默认目录可复用。自选的听墨成品目录必须是新建的，或能与设置里的创建记录对上。"""
    try:
        direct_path_stat(folder)
    except FileNotFoundError:
        ensure_private_directory(folder.parent)
        direct_path_stat(folder.parent)
    try:
        ensure_private_directory(folder, exist_ok=False)
    except FileExistsError:
        info = direct_path_stat(folder)
        if not stat.S_ISDIR(info.st_mode):
            raise
        if dedicated and output_folder_identity(folder) is None:
            raise ValueError("所选位置已有同名文件夹，请改选其他位置。") from None
        _remove_legacy_output_marker(folder, info)
        return None
    if dedicated:
        return _folder_identity(folder, direct_path_stat(folder))
    return None


def discard_empty_output_folder(folder: Path, created: dict) -> None:
    """设置未写成时，仅撤回这一次新建且仍为空的目录。"""
    try:
        if _folder_identity(folder, direct_path_stat(folder)) == created:
            folder.rmdir()
    except (OSError, ValueError):
        pass  # 内容或目录已变化，保留原位。


def document_format(output_mode: str | None) -> str:
    """烧录和封装在任务内也保留 SRT，只有纯文稿使用 TXT。"""
    return "txt" if output_mode == "txt" else "srt"


def derive_output_identity(video_path: str) -> tuple[str, str]:
    """P516：成品名 = 原视频地址最后一段去后缀；名字不另存、不改名。"""
    actual_path = Path(video_path)
    video_stem = actual_path.stem or "output"
    video_suffix = actual_path.suffix.lower()
    if not video_suffix:
        raise ValueError("cannot determine video suffix")
    return video_stem, video_suffix


def output_paths(job_dir: Path, config: dict, video_path: str) -> dict[str, Path]:
    stem, suffix = derive_output_identity(video_path)
    root = Path(job_dir)
    return {
        "srt": root / f"{stem}.srt",
        "txt": root / f"{stem}.txt",
        "burn": root / f"{stem}_zh.mp4",
        "mux": root / f"{stem}_zh_sub{suffix}",
    }


def is_inside(path, folder) -> bool:
    """两边都解析成真实位置（跟随链接、消除 ..、Windows 盘符大小写）后，path 是否在 folder 之内。
    commonpath 比的是整段目录名，job1 与 job10 不会混。"""
    try:
        real = os.path.normcase(os.path.realpath(path))
        root = os.path.normcase(os.path.realpath(folder))
        return real != root and os.path.commonpath([real, root]) == root
    except (OSError, ValueError):
        return False


def saved_output_paths(
    config: dict, artifacts: dict[str, Path], output_mode: str, *,
    source_path=None, job_dir=None, export_dir=None, legacy=False,
) -> dict[str, Path]:
    """统一交付目录。旧任务重开文件夹时才沿用旧分流方式。"""
    if legacy:
        source = str(source_path or "")
        if source and not is_inside(source, job_dir) and Path(source).parent.is_dir():
            save_dir = Path(source).parent
        else:
            save_dir = Path(config.get("savePath") or LEGACY_OUTPUT).expanduser()
    else:
        save_dir = (
            Path(export_dir).expanduser().resolve() if export_dir
            else output_directory(config.get("savePath"))
        )
    return {key: save_dir / artifacts[key].name for key in output_keys(output_mode)}


def output_keys(mode: str) -> tuple:
    if mode == "mux":
        return "mux", "srt"
    return (mode,) if mode in (*DOCUMENT_MODES, "burn") else ()


def content_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * _COMPARE_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output_file_receipt(path: Path, *, created: bool, digest=None) -> dict:
    """记录真正被采用的文件；复用不能把用户自己的文件登记成新建。"""
    info = direct_path_stat(path)
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError("成品不是有效文件")
    if not digest:
        digest = content_digest(path)
        after = direct_path_stat(path)
        if (not os.path.samestat(info, after) or info.st_size != after.st_size
                or info.st_mtime_ns != after.st_mtime_ns or info.st_nlink != after.st_nlink):
            raise ValueError("核对时文件已变化")
    return dict(path=str(path), created=created, device=info.st_dev, file_id=info.st_ino,
                size=info.st_size, mtime_ns=info.st_mtime_ns, sha256=digest)


def verified_output_file(receipt, *, folder: Path, source: Path | None = None,
                         checked_video=None) -> Path | None:
    """读取成品前确认目录、文件身份和内容。提供定稿时还必须匹配定稿。"""
    try:
        if not isinstance(receipt, dict) or type(receipt.get("created")) is not bool:
            return None
        path = Path(receipt["path"])
        if path.parent != folder or any(type(receipt.get(k)) is not int
                                        for k in ("device", "file_id", "size", "mtime_ns")):
            return None
        if source is not None:
            name = re.escape(source.stem) + r"(?: \((?:[2-9]|[1-9][0-9]+)\))?" + re.escape(source.suffix)
            if not re.fullmatch(name, path.name):
                return None
            # 同次检查里定稿视频可能已被断点核验。身份没变才复用刚算过的摘要。
            known = checked_video if checked_video and checked_video["path"] == str(source) else None
            current = output_file_receipt(source, created=False, digest=known and known["sha256"])
            if (known and current != known) or current["sha256"] != receipt.get("sha256"):
                return None
        if output_file_receipt(path, created=receipt["created"]) == receipt:
            return path
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


def output_owner_path(path: Path) -> Path:
    """默认成品的逐文件归属记录独立于任务缓存。"""
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
    return output_directory().parent / ".output-owners" / f"{key}.json"


def default_output_claim(receipt: dict) -> dict | None:
    """只为实际新建的默认成品绑定当时目录，补登记时再检查文件和目录身份。"""
    path = Path(receipt["path"])
    if receipt["created"] is not True or path.parent != output_directory():
        return None
    # 目录可能早就存在。记下本次交付时的目录身份，不给目录或旧文件补标。
    identity = _folder_identity(path.parent, direct_path_stat(path.parent))
    if not identity["file_id"]:
        raise OSError("无法核对默认成品文件夹身份")
    return {"folder": identity, "file": receipt}


def record_default_output(receipt: dict) -> None:
    claim = default_output_claim(receipt)
    if not claim:
        return
    path = Path(receipt["path"])
    record = output_owner_path(path)
    ensure_private_directory(record.parent, mode=0o700)
    direct_path_stat(record.parent)
    if os.path.lexists(record):
        info = direct_path_stat(record)
        old = read_json_archive(record, max_bytes=65536)
        if (info.st_nlink != 1 or not isinstance(old, dict)
                or old.get("folder") != claim["folder"] or not isinstance(old.get("file"), dict)
                or old["file"].get("path") != str(path) or old["file"].get("created") is not True):
            raise OSError("无法确认默认成品归属记录，已保留原文件")
    if not write_json_archive(record, claim, chmod=0o600, raise_oserror=True):
        raise OSError("无法写入默认成品归属记录")


def owned_default_output(path: Path) -> dict | None:
    """卸载代码在列出和实际删除前分别调用。换文件、改内容或多份硬链接均保留。"""
    try:
        if path.parent != output_directory():
            return None
        identity = _folder_identity(path.parent, direct_path_stat(path.parent))
        record = output_owner_path(path)
        if not identity["file_id"] or direct_path_stat(record).st_nlink != 1:
            return None
        data = read_json_archive(record, max_bytes=65536)
        if not isinstance(data, dict) or data.get("folder") != identity:
            return None
        file = data.get("file")
        if (isinstance(file, dict) and file.get("path") == str(path) and file.get("created") is True
                and file.get("file_id") and direct_path_stat(path).st_nlink == 1
                and verified_output_file(file, folder=path.parent) == path):
            return file
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def record_output_folder(job_dir: Path, run_id: str, folder: Path, *,
                         files=None, output_mode=None, before_replace=None) -> bool:
    receipt = {"run_id": run_id, "folder": str(folder)}
    if files is not None:
        receipt.update(job_id=job_dir.name, output_mode=output_mode, files=files)
    return write_json_archive(job_dir / "delivered-output.json", receipt, chmod=0o600,
                              before_replace=before_replace, raise_oserror=True)


def delivery_receipt(job_dir: Path, run_id: str, mode: str, *, fallback=None) -> dict | None:
    """位置写盘失败或续存启动中断时，取同轮覆盖文件最全的凭据。"""
    data = read_json_archive(job_dir / "delivered-output.json", max_bytes=262144)
    best = None
    for candidate in (fallback, data):
        if (isinstance(candidate, dict) and candidate.get("job_id") == job_dir.name
                and run_id and candidate.get("run_id") == run_id and candidate.get("output_mode") == mode
                and isinstance(candidate.get("folder"), str) and Path(candidate["folder"]).is_absolute()
                and isinstance(candidate.get("files"), dict) and candidate["files"]
                and candidate["files"].keys() <= set(output_keys(mode))):
            if not best or len(candidate["files"]) > len(best["files"]):
                best = candidate
    return best


def delivery_still_present(job_dir: Path, run_id: str, mode: str, *, fallback=None) -> bool:
    """已完整核验过的任务在普通查询时只比较文件身份，变动后重新走完整核验。"""
    receipt = delivery_receipt(job_dir, run_id, mode, fallback=fallback)
    if not receipt or set(receipt["files"]) != set(output_keys(mode)):
        return False
    try:
        for item in receipt["files"].values():
            path = Path(item["path"])
            if (path.parent != Path(receipt["folder"]) or not item["sha256"]
                    or output_file_receipt(path, created=item["created"], digest=item["sha256"]) != item):
                return False
    except (OSError, TypeError, ValueError, KeyError):
        return False
    return True


def verified_delivery(job_dir: Path, run_id: str, mode: str, results: dict, *,
                      fallback=None, previous_roots=(), checked_video=None, receipt_only=False) -> dict:
    receipt = delivery_receipt(job_dir, run_id, mode, fallback=fallback)
    if not receipt:
        return {}
    files = {}
    folder = Path(receipt["folder"])
    # 仅在原有可换目录的环境恢复用户手动整体移走的文件。不复制、不补认所有权。
    relocated = (previous_roots and not folder.exists()
                 and any(folder == root / "成品" for root in previous_roots))
    for key, file in receipt["files"].items():
        source = results.get("result_video" if key in VIDEO_MODES else f"result_{key}")
        check_folder = folder
        if relocated and isinstance(file, dict) and isinstance(file.get("path"), str):
            old = Path(file["path"])
            if old.parent == folder:
                check_folder = job_dir.parent.parent / "成品"
                file = dict(file, path=str(check_folder / old.name), created=False)
        if receipt_only:
            valid = verified_output_file(file, folder=check_folder)
        else:
            valid = (source and is_inside(source, job_dir) and
                     verified_output_file(file, folder=check_folder, source=Path(source), checked_video=checked_video))
        if valid:
            files[key] = file
    return files


def delivered_output_folder(job_dir: Path, run_id: str | None) -> Path | None:
    if not run_id:
        return None
    try:
        receipt = job_dir / "delivered-output.json"
        if receipt.is_symlink():
            return None
        data = json.loads(receipt.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("run_id") == run_id:
            path = data.get("folder")
            if isinstance(path, str) and Path(path).is_absolute():
                return Path(path)
    except (OSError, ValueError):
        pass
    return None


def files_match(source: Path, destination: Path) -> bool:
    """Return True only when both files exist and their bytes are identical."""
    try:
        source_path = Path(source)
        destination_path = Path(destination)
        if not source_path.is_file() or not destination_path.is_file():
            return False
        if source_path.stat().st_size != destination_path.stat().st_size:
            return False
        with source_path.open("rb") as source_file, destination_path.open("rb") as destination_file:
            while True:
                source_chunk = source_file.read(_COMPARE_CHUNK_SIZE)
                destination_chunk = destination_file.read(_COMPARE_CHUNK_SIZE)
                if source_chunk != destination_chunk:
                    return False
                if not source_chunk:
                    return True
    except OSError:
        return False


def has_matching_output(artifact: Path, folder: Path, *, direct: bool = False, file_allowed=None) -> bool:
    """迁移时用任务内副本确认成品，也识别同名避让后带序号的文件。"""
    numbered = re.compile(
        re.escape(artifact.stem) + r" \((?:[2-9]|[1-9][0-9]+)\)" + re.escape(artifact.suffix)
    )

    def matches(path):
        if direct:
            try:
                if not stat.S_ISREG(direct_path_stat(path).st_mode):
                    return False
            except (OSError, ValueError):
                return False
        if file_allowed is not None and not file_allowed(path):
            return False
        return files_match(artifact, path)

    try:
        if matches(folder / artifact.name):
            return True
        return any(numbered.fullmatch(path.name) and matches(path)
                   for path in folder.iterdir())
    except OSError:
        return False


def _contained_file(path: Path, job_dir: Path) -> Path | None:
    try:
        candidate = Path(path).resolve()
        candidate.relative_to(Path(job_dir).resolve())
    except (OSError, RuntimeError, TypeError, ValueError):
        return None
    if not candidate.is_file() or candidate.stat().st_size <= 0:
        return None
    return candidate


def is_valid_srt_file(path: Path, job_dir: Path) -> bool:
    candidate = _contained_file(path, job_dir)
    if candidate is None:
        return False
    try:
        text = candidate.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    return bool(_SRT_TIMELINE.search(text))


def is_valid_txt_file(path: Path, job_dir: Path) -> bool:
    candidate = _contained_file(path, job_dir)
    if candidate is None or candidate.suffix.lower() != ".txt":
        return False
    try:
        text = candidate.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    return bool(text.strip()) and "\x00" not in text


def is_valid_document_file(path: Path, job_dir: Path, mode: str) -> bool:
    if mode == "txt":
        return is_valid_txt_file(path, job_dir)
    return mode == "srt" and is_valid_srt_file(path, job_dir)


def is_valid_media_file(path: Path, job_dir: Path) -> bool:
    candidate = _contained_file(path, job_dir)
    if candidate is None:
        return False
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=format_name",
        "-of", "default=noprint_wrappers=1:nokey=1", str(candidate),
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=_FFPROBE_TIMEOUT,
            **subprocess_no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and bool((result.stdout or "").strip())


def recorded_export_video(job_dir: Path, record: dict, *, checked_video=None) -> Path | None:
    """保存恢复只使用记录绑定的任务内视频。"""
    name, size = record.get("video_name"), record.get("video_bytes")
    if (not isinstance(name, str) or not name or Path(name).name != name
            or type(size) is not int or size <= 0):
        return None
    path = job_dir / name
    try:
        proof = output_file_receipt(path, created=False)
    except (OSError, ValueError):
        return None
    if proof["size"] != size or proof["sha256"] != record.get("video_sha256"):
        return None
    if checked_video is not None:
        checked_video.update(proof)
    return path


def valid_export_rows(rows) -> bool:
    if not isinstance(rows, list) or not rows:
        return False
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("id")) not in (int, str)
                or str(row["id"]) in seen or not isinstance(row.get("text"), str)
                or not row["text"].strip() or not isinstance(row.get("zh"), str)
                or any(type(row.get(k)) not in (int, float) or not math.isfinite(row[k])
                       for k in ("start", "end"))
                or row["start"] < 0 or row["end"] <= row["start"]):
            return False
        seen.add(str(row["id"]))
    return True


def bound_export_record(job_dir: Path, meta: dict) -> dict | None:
    """先认任务、输入、模式和轮次。已交付文件和逐句项目记录可以分别恢复。"""
    export_id = meta.get("export_id") or meta.get("run_id")
    source = meta.get("source_path")
    config = meta.get("config")
    if (not isinstance(export_id, str) or not re.fullmatch(r"[0-9a-f]{32}", export_id)
            or not isinstance(config, dict) or not isinstance(source, str) or not Path(source).suffix):
        return None
    folder = job_dir / ".exports" / export_id
    record = folder / "final.json"
    try:
        direct_path_stat(record)
        data = read_json_archive(record, max_bytes=LARGE_ARCHIVE_MAX_BYTES)
        if not isinstance(data, dict):
            return None
        mode = data.get("output_mode")
        configured = meta.get("actual_output_mode") or config.get("outputMode") or (
            "burn" if config.get("burn", True) else "srt")
        digest = data.get("source_sha256")
        if (data.get("version") != 1 or data.get("job_id") != job_dir.name
                or data.get("export_id") != export_id or data.get("task_identity") != meta.get("file_hash")
                or (data.get("source_language") or "auto") != (config.get("source_language") or "auto")
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or not output_keys(mode) or mode not in (configured, document_format(configured))):
            return None
        # 只有逐句记录缺失时，仍可单独交付内容可核验的文稿或字幕。
        # 现有但已损坏的记录不能静默略过，也不能凭文件名补写项目档。
        rows = valid_export_rows(data.get("rows"))
        if not rows and ("rows" in data or mode not in DOCUMENT_MODES):
            return None
        url = config.get("source_url")
        if url and not isinstance(url, str):
            return None
        if (hashlib.sha256(url.encode()).hexdigest() if url else digest) != meta.get("file_hash"):
            return None
        return data
    except (OSError, OverflowError, TypeError, RuntimeError, ValueError):
        return None


def source_txt_record(data, meta):
    if not data:
        return False
    if data.get("txt_content") == "source":
        return True
    from .core.zh_script import is_chinese_language, to_script
    if is_chinese_language(meta.get("recognized_language")):
        return True
    rows = data.get("rows")
    return valid_export_rows(rows) and all(row["zh"] in (row["text"], to_script(row["text"])) for row in rows)


def verified_export(job_dir: Path, meta: dict) -> dict | None:
    """源片已移走也可核对完整定稿。旧译文 TXT 不具备原语言交付资格。"""
    data = bound_export_record(job_dir, meta)
    if not data:
        return None
    mode, export_id = data["output_mode"], data["export_id"]
    if mode == "txt" and not source_txt_record(data, meta):
        return None
    folder = job_dir / ".exports" / export_id
    try:
        doc = document_format(mode)
        name = data.get(f"{doc}_name")
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(f".{doc}"):
            return None
        path = folder / name
        direct_path_stat(path)
        if not is_valid_document_file(path, job_dir, doc) or content_digest(path) != data.get(f"{doc}_sha256"):
            return None
        results = {f"result_{doc}": str(path)}
        checked_video = {}
        if mode in VIDEO_MODES:
            video = recorded_export_video(job_dir, data, checked_video=checked_video)
            if video is None or not is_valid_media_file(video, job_dir):
                return None
            from .core.extractor import has_audio_stream
            audio = has_audio_stream(str(video))
            if audio != "has_audio" and not (audio == data.get("video_audio") == "no_audio"):
                return None
            results["result_video"] = str(video)
        return {"export_id": export_id, "actual_output_mode": mode, "results": results, "checked_video": checked_video,
                "record": data, "can_record": bool(data.get("rows")) or matching_project(job_dir, data)}
    except (OSError, OverflowError, TypeError, RuntimeError, ValueError):
        return None


def matching_project(job_dir: Path, record: dict) -> bool:
    """旧定稿无逐句材料时只可沿用原来已经写好的同一份项目档。"""
    from .project_archive import project_path
    archive = read_json_archive(project_path(job_dir.name), max_bytes=LARGE_ARCHIVE_MAX_BYTES)
    origin = record.get("origin_run_id")
    return bool(isinstance(origin, str) and origin and isinstance(archive, dict)
                and archive.get("version") == 1 and isinstance(archive.get("sentences"), list)
                and archive.get("project_id") == job_dir.name
                and archive.get("source_sha256") == record.get("source_sha256")
                and archive.get("run_id") == origin)


def _source_content_hash(meta):
    source = meta.get("source_path")
    if isinstance(source, str) and source:
        try:
            path = Path(source)
            if stat.S_ISREG(path.stat().st_mode):
                return content_digest(path)
        except FileNotFoundError:
            pass
    return None


def _input_content_hash(meta, source_hash):
    identity = meta.get("file_hash")
    url = (meta.get("config") or {}).get("source_url")
    if not url:
        return identity
    if isinstance(url, str) and hashlib.sha256(url.encode()).hexdigest() == identity:
        return meta.get("record_project_source") or source_hash
    return None


def _has_transcript(job_dir, config, identity):
    """只读属于该输入和语言的识别稿。让调用方区分缺失和暂不可读。"""
    from .core.sound_map import canonical_json_bytes
    if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
        return False
    cache = job_dir / "cache" / identity[:12]
    ensure_no_symlink(job_dir, cache.parent, cache)
    archive = read_json_archive(cache / "transcript.json", max_bytes=LARGE_ARCHIVE_MAX_BYTES, raise_oserror=True)
    if not isinstance(archive, dict) or archive.get("version") != 2:
        return False
    receipt, rows = archive.get("receipt"), archive.get("segments")
    if not isinstance(receipt, dict) or not isinstance(rows, list) or not rows:
        return False
    decision = receipt.get("language_decision")
    if not isinstance(decision, dict) or not decision.get("locked"):
        return False
    requested = config.get("source_language") or "auto"
    if decision.get("language_source") == "manual":
        if decision.get("language") != requested or requested == "auto":
            return False
    elif requested != "auto" or not decision.get("samples"):
        return False
    try:
        return (any(isinstance(row, dict) and isinstance(row.get("text"), str)
                    and row["text"].strip() for row in rows)
                and receipt.get("segments_fingerprint") == hashlib.sha256(canonical_json_bytes(rows)).hexdigest())
    except (TypeError, ValueError):
        return False


def recognition_available(job_dir: Path, meta: dict) -> bool:
    """供已有导出入口查询识别稿；文件暂不能读取时也不可启动。"""
    config = meta.get("config") or {}
    try:
        downloaded = _source_content_hash(meta) if config.get("source_url") else None
        return _has_transcript(job_dir, config, _input_content_hash(meta, downloaded))
    except (OSError, UnsafeCachePath):
        return False


def _text_recovery(job_dir, meta, assets, *, partial=False):
    try:
        source_hash = _source_content_hash(meta)
        identity = _input_content_hash(meta, source_hash)
        source_matches = source_hash is not None and source_hash == identity
        if source_matches:
            assets.append("source")
        if _has_transcript(job_dir, meta.get("config") or {}, identity):
            assets.append("transcript")
            if source_matches:
                return "rebuild", "原片和听写文字还在，可以继续整理文稿并生成成品。"
        elif bound_export_record(job_dir, meta) or saved_project_text(job_dir, meta, source_hash=source_hash):
            assets.append("export_record")
            return "inspect_files", "定稿文件缺失或与原记录不一致。逐句记录仍在，请先核对已保存的文件和任务日志。"
    except (OSError, UnsafeCachePath):
        return "inspect_files", "暂时无法读取任务文件。请核对文件权限、占用情况和任务日志。"
    if not source_matches:
        kept = "听写文字还在。" if "transcript" in assets else ""
        reason = "原位置的文件内容已变化" if source_hash else "找不到原片"
        return "locate_source", f"{kept}{reason}，请重新选择原片。"
    if partial:
        return "inspect_files", "请核对已保存的文件和任务日志。"
    return "retranscribe", "定稿缺失或与本轮记录不一致，也没有找到可恢复的听写文字。是否重新听写由你决定。"


def save_recovery_fields(job_dir, meta, mode, material, files, *, retry=False):
    """一次资产核对同时决定按钮、缺少的成品和给用户的解释。"""
    missing = [key for key in output_keys(mode) if key not in files]
    assets = list(files)
    document = {"txt": "文稿", "srt": "字幕"}.get(mode, "成品")
    if material:
        assets.append("final")
    if files and not missing:
        kind, status = "project_record_save_failed", "delivered"
        action = "repair_record"
        message = f"{document}已保存，但任务记录未能更新。可以补写任务记录，已保存的文件不会重复生成。"
    elif files:
        kind, status = "partial_delivery_failed", "partial"
        action = "complete_delivery" if material else "inspect_files"
        message = ("视频已保存，配套字幕还没保存成功。" if "mux" in files
                   else "配套字幕已保存，视频还没保存成功。")
        if not material:
            action, advice = _text_recovery(job_dir, meta, assets, partial=True)
            message += advice
        if action in ("complete_delivery", "rebuild"):
            message += "继续时会核对已保存的文件，只补缺少的部分。"
    elif material:
        kind, status, action = "product_delivery_failed", "none", "change_save_location"
        message = (f"本次仍未确认{document}保存成功。定稿已保留，请检查保存位置后重试。" if retry else
                   f"{document}已生成，但没能确认写入成功。原稿已保留，点「继续保存成品」即可重试，无需重新听写。")
    else:
        status = "none"
        kind = meta.get("failure_kind")
        if kind not in ("invalid_export_material", "unconfirmed_output"):
            kind = "product_delivery_failed"
        action, message = _text_recovery(job_dir, meta, assets)
    pure_save = material and action and (action != "repair_record" or material["can_record"])
    return dict(failure_kind=kind, delivery_status=status, actual_output_mode=mode,
                output_ready=False, can_show_output_folder=bool(files), error=message,
                assets=assets, missing_outputs=missing, recovery_actions=[action] if action else [],
                partial_resume_action=None, resume_action="save" if pure_save else None)


def saved_project_text(job_dir, meta, *, source_hash=None):
    from .project_archive import project_path
    project = read_json_archive(project_path(job_dir.name), max_bytes=LARGE_ARCHIVE_MAX_BYTES, raise_oserror=True)
    if (not isinstance(project, dict) or project.get("project_id") != job_dir.name
            or not any(isinstance(row, dict) and isinstance(row.get("text"), str) and row["text"].strip()
                       for row in project.get("sentences") or ())):
        return False
    digest = project.get("source_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return False
    url = (meta.get("config") or {}).get("source_url")
    if not url:
        return digest == meta.get("file_hash")
    # 链接任务的 file_hash 属于网址，逐句项目档保存的是下载内容的指纹。
    return (isinstance(url, str) and hashlib.sha256(url.encode()).hexdigest() == meta.get("file_hash")
            and (digest == meta.get("record_project_source")
                 or (bool(meta.get("run_id")) and project.get("run_id") == meta["run_id"])
                 or digest == (source_hash or _source_content_hash(meta))))


def save_failure_fact(job_id, run_id, step, exc, fields):
    """仅把有类型的系统编号和已核实的资产类别写入计时事件。"""
    fact = dict(job_id=job_id, run_id=run_id, step=step, time_ms=time.time_ns() // 1_000_000,
                errno=None, winerror=None, error_type=type(exc).__name__,
                assets=fields.get("assets", []), missing_outputs=fields.get("missing_outputs", []),
                recovery_actions=fields.get("recovery_actions", []), message=fields["error"])
    for _ in range(8):
        if exc is None:
            break
        for key in ("errno", "winerror"):
            code = getattr(exc, key, None)
            if fact[key] is None and isinstance(code, int):
                fact[key] = code
        exc = exc.__cause__ or exc.__context__
    return fact


def save_failure_lines(fact):
    return ("save_failure " + json.dumps(fact, ensure_ascii=False, separators=(",", ":")),
            f"「{fact['step']}」失败。{fact['message']}")


def save_error_detail(exc: BaseException) -> str:
    """异常逐层保留，Windows 原始错误编号有时不在外层错误文字里。"""
    from .key_manager import scrub_logs
    chain = []
    while exc is not None and len(chain) < 8:
        message = str(exc.strerror or "") if isinstance(exc, OSError) and exc.strerror else str(exc)
        message = re.sub(r"https?://\S+|(?i:bearer)\s+\S+|(?i:token|password|api[_-]?key)=\S+",
                         "[已隐藏]", message)
        codes = " ".join(f"{k}={getattr(exc, k)}" for k in ("errno", "winerror")
                         if getattr(exc, k, None) is not None)
        chain.append(f"{type(exc).__name__} {codes} {message}")
        exc = exc.__cause__ or exc.__context__
    return scrub_logs(" <- ".join(chain)).replace("\n", " ").replace("\r", " ")
