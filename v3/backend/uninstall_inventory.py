"""离线核对卸载路径。所有访问均为只读，清单不携带设置或凭证内容。"""

import json
import os
import re
import stat
import sys
from pathlib import Path

from . import config_manager, license_store, runtime_paths as paths
from .core.safe_archive import LARGE_ARCHIVE_MAX_BYTES
from .output_artifacts import CUSTOM_OUTPUT_NAME, has_matching_output, output_folder_identity


_JOB_ID = re.compile(r"[0-9a-f]{10}")
_MODEL_NAMES = {"whisper", "qwen_asr", "qwen_fa", "sensevoice"}
_CUDA_TAG = re.compile(r"(?:\.installing-)?py\d+-torch\d+\.\d+-cu\d+")
_CACHE_FOLDERS = ("models", "cuda-runtime", "jobs")


def _absolute(value) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("目录记录格式不正确")
    folder = Path(value.strip()).expanduser()
    if (not folder.is_absolute() or ".." in folder.parts or "\0" in str(folder)
            or folder.drive.startswith(("\\\\?\\", "\\\\.\\"))):
        raise ValueError("目录记录必须为绝对路径")
    return folder


def _read_object(path: Path) -> dict | None:
    try:
        info = paths.direct_path_stat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_size > LARGE_ARCHIVE_MAX_BYTES:
        raise ValueError("记录不是可读取的普通文件")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("记录格式不正确")
    return data


def _read_history(data: dict, key: str) -> dict:
    history = data.get(key, {})
    if not isinstance(history, dict) or any(value is not None and not isinstance(value, dict)
                                            for value in history.values()):
        raise ValueError("成品历史格式不正确")
    return {_absolute(path): identity for path, identity in history.items()}


def _configured_paths(locations: dict, install: Path | None) -> tuple[Path | None, tuple]:
    root = locations.get("root")
    previous = locations.get("previous", [])
    if not isinstance(previous, list):
        raise ValueError("数据目录历史格式不正确")
    legacy = paths.legacy_data_root()
    roots = [_absolute(item) for item in previous]
    if root:
        current = _absolute(root)
        roots.insert(0, current)
    elif sys.platform == "win32" and install:
        # 没有写入过数据根时无法只读判断安装盘是否可写，两处都查，默认位置留空。
        roots.extend(paths.windows_data_candidates(install, legacy, os.getenv("LOCALAPPDATA")))
        current = None
    else:
        current = legacy
    return current, tuple(dict.fromkeys((*roots, legacy)))


def _target_info(path: Path, install: Path | None):
    if path == Path(path.anchor) or (install and (path.is_relative_to(install) or install.is_relative_to(path))):
        raise ValueError("路径是盘符根或涉及程序安装位置")
    home = Path.home()
    personal = {home, *(home / name for name in ("Desktop", "Documents", "Downloads", "Videos",
                                                 "Pictures", "Music", "Library", "AppData"))}
    system = {Path(value) for key in ("SystemRoot", "WINDIR") if (value := os.getenv(key))}
    if sys.platform == "win32":
        system.add(Path(path.anchor) / "Windows")
    special = {Path(value) for key in ("USERPROFILE", "APPDATA", "LOCALAPPDATA", "ProgramData",
                                      "ProgramFiles", "ProgramFiles(x86)") if (value := os.getenv(key))}
    if (any(folder.is_relative_to(path) for folder in personal | special | system)
            or any(path.is_relative_to(folder) for folder in system)):
        raise ValueError("路径是用户或系统重要位置")
    info = paths.direct_path_stat(path)
    if stat.S_ISDIR(info.st_mode) and os.path.ismount(path):
        raise ValueError("路径是挂载点")
    return info


def _job_artifacts(job: Path, meta: dict, entries: list[Path]) -> set[Path]:
    """保存失败可能还没写入结果字段，补查实际成品命名与单独的定稿目录。"""
    artifacts = set()
    source = meta.get("source_path")
    for entry in entries:
        if str(entry) != source and (entry.suffix.lower() in (".srt", ".txt")
                                    or entry.stem.endswith(("_zh", "_zh_sub"))):
            artifacts.add(entry)
        elif entry.name == ".exports":
            paths.direct_path_stat(entry)
            for folder in entry.iterdir():
                if stat.S_ISDIR(paths.direct_path_stat(folder).st_mode):
                    artifacts.update(path for path in folder.iterdir()
                                     if path.suffix.lower() in (".srt", ".txt"))
    for key in ("result_srt", "result_txt", "result_video"):
        value = meta.get(key)
        if isinstance(value, str) and value and value != source:
            candidate = Path(value)
            if candidate.is_relative_to(job):
                artifacts.add(candidate)

    present = set()
    for artifact in artifacts:
        try:
            info = paths.direct_path_stat(artifact)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode) and info.st_size:
            present.add(artifact)
    return present


def _job_delivery(job: Path) -> tuple[Path | None, str | None]:
    record = _read_object(job / "delivered-output.json")
    if not record:
        return None, None
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("交付记录缺少任务运行编号")
    return _absolute(record.get("folder")), run_id


def undelivered_job_artifacts(job: Path, meta: dict, entries: list[Path],
                             job_roots: tuple[Path, ...]) -> set[Path]:
    """逐份核对外部成品副本，任务删除只读取副本，无需独占外部目录。"""
    artifacts = _job_artifacts(job, meta, entries)
    if not artifacts:
        return set()
    destination, run_id = _job_delivery(job)
    if destination is None or run_id != meta.get("run_id"):
        return artifacts
    install = paths.installation_dir()
    cache_roots = tuple(root.resolve().parent / name for root in job_roots for name in _CACHE_FOLDERS)
    return {artifact for artifact in artifacts
            if not _has_external_copies({artifact}, destination, cache_roots, install, require_private=False)}


def _scan_jobs(folder: Path, cache_roots: tuple, install: Path | None, problems: dict):
    targets, protected, receipts = set(), set(), set()
    for job in folder.iterdir():
        try:
            if not stat.S_ISDIR(paths.direct_path_stat(job).st_mode):
                continue
            if not _account_can_clean(job, problems, tree=True):
                continue
            meta = _read_object(job / "meta.json")
            if meta is None and not _JOB_ID.fullmatch(job.name):
                protected.add(job)
                problems[job] = "无法确认是听墨任务目录"
                continue
            meta = meta or {}
            destination, run_id = _job_delivery(job)
            if destination is not None:
                receipts.add(destination)
                if run_id != meta.get("run_id"):
                    destination = None
            artifacts = _job_artifacts(job, meta, list(job.iterdir()))
            if artifacts and not _has_external_copies(artifacts, destination, cache_roots, install):
                protected.add(job)
            else:
                targets.add(job)
        except (OSError, ValueError, RuntimeError):
            protected.add(job)
            problems[job] = "任务或交付记录无法核对，已保留任务目录"
    return targets, protected, receipts


def _has_external_copies(artifacts, destination, cache_roots, install, *, require_private=True) -> bool:
    if destination is None or any(destination.is_relative_to(folder) for folder in cache_roots):
        return False
    try:
        if not stat.S_ISDIR(_target_info(destination, install).st_mode):
            return False
        if not require_private:
            # 大小写别名或文件系统的短路径仍可能指向同一份缓存。
            ancestors = {(info.st_dev, info.st_ino) for folder in (destination, *destination.parents)
                         if (info := folder.lstat()).st_ino}
            for folder in cache_roots:
                try:
                    info = folder.lstat()
                except FileNotFoundError:
                    continue
                if (info.st_dev, info.st_ino) in ancestors:
                    return False
    except (OSError, ValueError, RuntimeError):
        return False
    file_allowed = paths.windows_path_is_private if require_private and sys.platform == "win32" else None
    if file_allowed is not None and not file_allowed(destination):
        return False
    return all(has_matching_output(artifact, destination, direct=True, file_allowed=file_allowed)
               for artifact in artifacts)


def _available(path, install, problems, *, directory=True, report_missing=False) -> bool:
    try:
        info = _target_info(path, install)
        if (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode):
            return True
        problems[path] = "路径类型与记录不符"
    except FileNotFoundError:
        if report_missing:
            problems[path] = "路径已移走、磁盘未连接或文件已删除"
    except (OSError, ValueError, RuntimeError):
        problems[path] = "路径权限不足、包含链接或涉及重要位置"
    return False


def _account_can_clean(path: Path, problems: dict, *, parent=False, tree=False) -> bool:
    if sys.platform != "win32":
        return True
    try:
        pending = [path, path.parent] if parent else [path]
        while pending:
            item = pending.pop()
            info = paths.direct_path_stat(item)
            if not paths.windows_path_is_private(item):
                break
            if tree and stat.S_ISDIR(info.st_mode) and (item == path or item.is_relative_to(path)):
                pending.extend(item.iterdir())
        else:
            return True
    except (OSError, ValueError, RuntimeError):
        pass
    problems[path] = "此位置由多个 Windows 账户共用，或无法确认归当前安装账户独占，已保留。"
    return False


def _model_targets(folder: Path, install, problems):
    for entry in folder.iterdir():
        known = entry.name in _MODEL_NAMES if folder.name == "models" else _CUDA_TAG.fullmatch(entry.name)
        if known and _available(entry, install, problems):
            yield entry
        elif not known:
            problems[entry] = "无法确认是听墨模型或组件目录"


def build_inventory() -> dict:
    raw_install = os.environ.get("VSUB_INSTALL_DIR")
    if sys.platform == "win32" and not raw_install:
        raise ValueError("未传入听墨安装目录")
    install = _absolute(raw_install).resolve() if raw_install else paths.installation_dir()
    locations_file = paths.data_locations_path()
    locations = _read_object(locations_file) or {}
    home_config = Path.home() / ".tingmo" / "config.json"
    installed_config = install / "config.json" if sys.platform == "win32" and install else None
    settings = _read_object(installed_config) if installed_config else None
    if settings is None and sys.platform == "win32":
        settings = _read_object(home_config)
    if settings is None:
        settings = _read_object(config_manager.CONFIG_PATH) or {}
    root, roots = _configured_paths(locations, install)
    defaults = _read_history(locations, "default_outputs")
    outputs = {**defaults, **_read_history(settings, config_manager.OUTPUT_HISTORY)}
    save_path = settings.get("savePath", "")
    use_default = save_path is None or (isinstance(save_path, str)
                                       and save_path.strip() in ("", paths.LEGACY_OUTPUT))
    current = (paths.output_directory(root=root) if root is not None else None) if use_default else _absolute(save_path)
    problems, targets, protected = {}, [], set()
    caches = tuple(folder / name for folder in roots for name in _CACHE_FOLDERS)

    if current is not None:
        outputs.setdefault(current, None)
        try:
            _target_info(current, install)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, RuntimeError):
            problems[current] = "无法核对当前成品位置"
            current = None
    # 存在的旧默认路径可以显示给用户核对。存在本身不能证明专用目录归属。
    for folder in roots:
        candidate = folder / "成品"
        if candidate not in outputs and _available(candidate, install, problems):
            outputs[candidate] = None

    for folder in caches:
        if not _available(folder, install, problems) or not _account_can_clean(folder, problems, parent=True):
            continue
        try:
            if folder.name == "jobs":
                ready, kept, receipts = _scan_jobs(folder, caches, install, problems)
                protected.update(kept)
                for path in receipts:
                    outputs.setdefault(path, None)
                targets.extend(("jobs", path) for path in ready)
            else:
                targets.extend(("models", path) for path in _model_targets(folder, install, problems))
        except OSError:
            problems[folder] = "无法读取目录中的文件"

    config_paths = (config_manager.CONFIG_PATH, locations_file,
                    paths.legacy_data_root() / "config.json", paths.legacy_data_root() / "data-paths.json",
                    home_config, Path.home() / ".tingmo" / "data-paths.json")
    if installed_config and _available(installed_config, None, problems, directory=False):
        targets.append(("settings", installed_config))
    for kind, candidates in (("settings", config_paths),
                             ("license", (license_store.default_license_path(), license_store.legacy_license_path()))):
        targets.extend((kind, path) for path in dict.fromkeys(candidates)
                       if _available(path, install, problems, directory=False))

    recorded_roots = [*locations.get("previous", [])]
    if locations.get("root"):
        recorded_roots.append(locations["root"])
    for item in recorded_roots:
        _available(_absolute(item), install, problems, report_missing=True)

    output_dirs = set()
    for folder, recorded in outputs.items():
        required = folder in defaults or folder != current or not use_default
        if not _available(folder, install, problems, report_missing=required):
            continue
        if not _account_can_clean(folder, problems, parent=True):
            continue
        identity = output_folder_identity(folder)
        verified_default = recorded is None and use_default and folder == current and folder.name == "成品"
        if (identity and identity["file_id"] and (recorded == identity or verified_default)
                and folder.name in ("成品", CUSTOM_OUTPUT_NAME)
                and not any(item.is_relative_to(folder) or folder.is_relative_to(item) for item in caches)
                and not any(item.is_relative_to(folder) for item in config_paths)):
            if _account_can_clean(folder, problems, tree=True):
                output_dirs.add(folder)
        else:
            problems[folder] = "无法确认是可整删的听墨成品目录"

    # 历史个人位置也可能落在任务数据内部。清理清单不可覆盖这些位置或受保护任务。
    retained = set(outputs) | protected
    cleanup = []
    for kind, path in sorted(set(targets)):
        if any(kept.is_relative_to(path) for kept in retained):
            problems[path] = "清理范围包含已知成品位置或待保护的任务"
            continue
        if not _account_can_clean(path, problems, parent=True, tree=kind == "models"):
            continue
        cleanup.append({"kind": kind, "path": str(path)})

    return {"schema_version": 1, "current_output": str(current) if current is not None else None,
            "output_dirs": list(map(str, sorted(output_dirs))),
            "unresolved": [{"path": str(path), "reason": problems[path]} for path in sorted(problems)],
            "cleanup_targets": cleanup,
            "protected_cache_paths": list(map(str, sorted(protected)))}
