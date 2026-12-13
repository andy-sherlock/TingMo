"""只读预览与单独授权的清理共用文件核对。界面只回传选择编号。"""

import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

from . import output_artifacts as outputs, runtime_paths as paths
from .core.safe_archive import LARGE_ARCHIVE_MAX_BYTES, write_json_archive
from .output_artifacts import has_matching_output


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


# 下面只处理本次安装的 Data。旧目录记录、任务结果路径、页面参数都不能扩展范围。
_CATEGORIES = {
    "models": "models", "cuda-runtime": "runtime", "jobs": "jobs", "projects": "projects",
    "settings": "settings", "license": "license", "logs": "logs", "updates": "updates",
    "temp": "temp", "成品": "output", "hash-index.json": "jobs", ".version": "temp",
}
_OWNERS = (".file-owners", ".output-owners")
_UNVERIFIED = "文件由用户放入、已修改，或无法确认由本次安装创建，保留原位。"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def _notice(path, reason):
    return {"path": str(path), "reason": reason}


def _private_info(path):
    info = paths.direct_path_stat(path)
    if not paths.windows_path_is_private(path):
        raise PermissionError("位置由其他账户共用或权限无法核实")
    if not info.st_ino or not (stat.S_ISDIR(info.st_mode) or
                              (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
        raise ValueError("位置不是独立的普通文件或目录")
    return info


def _private_file(path):
    paths.check_installed_directory(path.parent)
    if not stat.S_ISREG(_private_info(path).st_mode):
        raise ValueError("文件类型变化")


def _group(root: Path, path: Path):
    parts = path.relative_to(root).parts
    kind = _CATEGORIES[parts[0]]
    if kind in ("jobs", "runtime", "models") and len(parts) > 2:
        return kind, root.joinpath(*parts[:2])
    return kind, path


def _walk(folder, root, problems, directories=None):
    """仅遍历已知的私有位置，不能核实的目录连同子项原地保留。"""
    for path in sorted(folder.iterdir()):
        if folder == root and path.name in (*_OWNERS, ".tingmo-data.json"):
            continue
        if folder == root and path.name not in _CATEGORIES:
            problems.append(_notice(path, _UNVERIFIED))
            continue
        try:
            info = _private_info(path)
        except (PermissionError, ValueError):
            problems.append(_notice(path, "位置共享、存在链接或无法确认独占，保留原位。"))
            continue
        if stat.S_ISDIR(info.st_mode):
            if folder == root / "成品":
                problems.append(_notice(path, "个人文件夹及其中的文件保留原位。"))
            else:
                if directories is not None:
                    directories[str(path)] = (info.st_dev, info.st_ino)
                yield from _walk(path, root, problems, directories)
        else:
            yield path


def remove_owned_job_files(folder: Path, *, keep=()):
    """仅供安装版删除单个任务或清理它的旧缓存。无法核实的文件全部留在原处。"""
    root = paths.installed_data_dir()
    if root is None or not folder.is_relative_to(root / "jobs") or folder == root / "jobs":
        raise ValueError("任务不属于当前安装位置")
    paths.check_installed_directory(folder)
    info = _private_info(folder)
    directories = {str(folder): (info.st_dev, info.st_ino)}
    emptied = set()
    files = sorted(_walk(folder, root, [], directories), key=lambda p: p == folder / "meta.json")
    for path in files:
        if path in keep or not paths.remove_cache_file(path):
            continue
        emptied.update(p for p in path.parents if p.is_relative_to(folder))
    for parent in sorted(emptied, key=lambda p: len(p.parts), reverse=True):
        paths.check_installed_directory(parent)
        if not any(parent.iterdir()):
            info = _private_info(parent)
            if directories.get(str(parent)) == (info.st_dev, info.st_ino):
                parent.rmdir()


def _receipt(path, root, runtime):
    if path in runtime:
        record = runtime[path]
        return (record, None) if paths.verified_data_receipt(path, record) else (None, None)
    output = path.parent == root / "成品"
    marker = outputs.output_owner_path(path) if output else paths.data_owner_path(path)
    if marker is None:
        return None, None
    try:
        _private_file(marker)
        receipt = outputs.owned_default_output(path) if output else paths.owned_data_file(path)
        return receipt, marker
    except (OSError, RuntimeError, ValueError):
        return None, None


def _stale_marker(marker, root):
    """仅处理已不存在的本实例文件的完整凭据。拒绝路径别名、越界、共享和访问失败。"""
    _private_file(marker)
    record = _read_object(marker)
    output = marker.parent == root / ".output-owners"
    if output:
        if not record or set(record) != {"folder", "file"}:
            return False
        folder = record["folder"]
        if (not isinstance(folder, dict) or set(folder) != {"schema_version", "path", "device", "file_id"}
                or type(folder["schema_version"]) is not int or folder["schema_version"] != 1
                or folder["path"] != str(root / "成品")
                or type(folder["device"]) is not int or type(folder["file_id"]) is not int
                or folder["device"] < 0 or folder["file_id"] <= 0):
            return False
        record = record["file"]
    if (not isinstance(record, dict)
            or set(record) != {"path", "created", "device", "file_id", "size", "mtime_ns", "sha256"}
            or record["created"] is not True or not isinstance(record["path"], str)
            or any(type(record[k]) is not int or record[k] < 0 for k in ("device", "file_id", "size", "mtime_ns"))
            or not record["file_id"] or not isinstance(record["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", record["sha256"])):
        return False
    path = Path(record["path"])
    parts = path.relative_to(root).parts
    if (not parts or parts[0] not in _CATEGORIES or str(path) != record["path"]
            or any(part == ".." or ":" in part or part.endswith((" ", ".")) for part in parts)):
        return False
    if output:
        if path.parent != root / "成品" or outputs.output_owner_path(path) != marker or not record["size"]:
            return False
    elif paths.data_owner_path(path) != marker:
        return False
    try:
        paths.check_installed_directory(path.parent)
        paths.direct_path_stat(path)
    except FileNotFoundError:
        return True
    return False


def _matches_default_copy(owner, record):
    """独立归属凭据必须证明最初由听墨新建。本轮可以是复用，其余字段必须完全相同。"""
    return bool(owner and owner.get("created") is True and type(record.get("created")) is bool
                and owner.keys() == record.keys()
                and all(type(record[k]) is type(value) and record[k] == value
                        for k, value in owner.items() if k != "created"))


def _external_copy(path, record):
    """不扫描另存位置。只按本次交付凭据查本地固定盘上的独占成品，绝不将它列为可删除。"""
    if (not path.is_absolute() or ".." in path.parts or path.drive.startswith("\\\\")
            or path.parent.name != outputs.CUSTOM_OUTPUT_NAME or path.is_relative_to(paths.installed_data_dir())):
        return False
    try:
        if sys.platform == "win32":
            import ctypes
            if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != 3:  # DRIVE_FIXED
                return False
        if (not stat.S_ISDIR(_private_info(path.parent).st_mode)
                or not stat.S_ISREG(_private_info(path).st_mode)):
            return False
        return outputs.verified_output_file(record, folder=path.parent) == path
    except (AttributeError, OSError, ValueError, RuntimeError):
        return False


class _Inventory:
    """私有明细只在后端保留。确认时重新读取，摘要不一致就停下。"""
    def __init__(self):
        self.root = root = paths.installed_data_dir()
        self.directories = {}
        self.files = {}
        self.markers = {}
        self.runtime = {}
        self.external = {}
        self.stale = set()
        self.items = {}
        self.groups = {}
        self.peers = {}
        self.problems = []
        self.ready = False
        self.snapshot = ""
        if root is None:
            return
        try:
            paths.check_installed_directory(root)
            self._remember_directory(root)
            self._scan()
        except (OSError, RuntimeError, ValueError) as error:
            self.problems.append(_notice(getattr(error, "filename", None) or root,
                                         "资料目录或记录无法完整核实，已暂停资料清理。"))
            return
        self.ready = True
        self.snapshot = _digest([self.directories, list(self.items.values()), list(self.files.values()),
                                 list(self.markers.values()), self.problems])

    def _remember_directory(self, folder):
        info = _private_info(folder)
        self.directories[str(folder)] = (info.st_dev, info.st_ino)

    def check_directory(self, folder):
        info = paths.direct_path_stat(folder)
        if not stat.S_ISDIR(info.st_mode) or self.directories.get(str(folder)) != (info.st_dev, info.st_ino):
            raise ValueError("目录身份已变化，保留原位。")

    def public(self):
        return {
            "schema_version": 2, "ready": self.ready,
            "data_root": str(self.root) if self.root else None, "snapshot": self.snapshot,
            "unresolved": self.problems, "cleanup_targets": list(self.items.values()) if self.ready else [],
        }

    def _scan(self):
        root = self.root
        all_files = list(_walk(root, root, self.problems, self.directories))
        sources = set()
        for path in all_files:
            if path.name == "manifest.json" and path.parent.parent == root / "cuda-runtime":
                if _receipt(path, root, {})[0]:
                    for name, record in paths.runtime_file_receipts(path).items():
                        self.runtime[Path(name)] = record
            if path.name == "meta.json" and path.parent.parent == root / "jobs":
                # 曾被选作输入的默认成品也属于原视频。只取路径作排除，绝不据此添加。
                try:
                    meta = _read_object(path) or {}
                except ValueError:
                    continue
                source = meta.get("source_path")
                if isinstance(source, str) and source:
                    sources.add(Path(source))
        for path in all_files:
            if path in sources:
                self.problems.append(_notice(path, "曾作为原片使用，保留原位。"))
                continue
            if path == root / "成品" / ".tingmo-output.json" and outputs.output_folder_identity(path.parent):
                self.markers[path] = paths.managed_receipt(path)
                continue
            receipt, marker = _receipt(path, root, self.runtime)
            if not receipt:
                self.problems.append(_notice(path, _UNVERIFIED))
                continue
            self.files[path] = receipt
            if marker:
                self.markers[marker] = paths.managed_receipt(marker)
            kind, group = _group(root, path)
            size = receipt["size"]
            if path == root / "settings/config.json":
                config = _read_object(path)
                if config.get("apiKeys"):
                    remaining = {k: v for k, v in config.items() if k != "apiKeys"}
                    kept = len(json.dumps(remaining, ensure_ascii=False, indent=2).encode("utf-8"))
                    kept = min(size, kept) if remaining.keys() - {"configVersion"} else 0
                    self._add_item("keys", group, path, size - kept)
                    if not kept:
                        continue
                    size = kept
            self._add_item(kind, group, path, size)
        self._scan_markers()
        self._risks()

    def _scan_markers(self):
        for name in _OWNERS:
            folder = self.root / name
            try:
                paths.check_installed_directory(folder)
                self._remember_directory(folder)
            except FileNotFoundError:
                continue
            except PermissionError:
                self.problems.append(_notice(folder, "记录目录权限无法确认，保留原位。"))
                continue
            for marker in sorted(folder.iterdir()):
                if marker in self.markers:
                    continue
                try:
                    if _stale_marker(marker, self.root):
                        receipt = paths.managed_receipt(marker)
                        self.markers[marker] = receipt
                        self.stale.add(marker)
                        self._add_item("records", folder, marker, receipt["size"])
                        continue
                except (OSError, RuntimeError, ValueError):
                    pass
                self.problems.append(_notice(marker, "无法核实文件或归属记录，保留原位。"))

    def _add_item(self, kind, group, path, size):
        key = _digest([kind, str(group)])
        item = self.items.setdefault(key, {"id": key, "kind": kind, "path": str(group),
                                          "size": 0, "risks": []})
        item["size"] += size
        self.groups.setdefault(key, []).append(path)

    def _risks(self):
        # 关联任务与成品需要真实交付记录、运行编号和相同内容。无证据时保守地按唯一稿处理。
        copies = {}
        for key, item in self.items.items():
            if item["kind"] != "jobs":
                continue
            job = Path(item["path"])
            meta = (_read_object(job / "meta.json") or {}) if job / "meta.json" in self.files else {}
            delivery = job / "delivered-output.json"
            saved = (_read_object(delivery) or {}) if delivery in self.files else {}
            run_id = meta.get("run_id")
            # 续存启动中断时，新一轮已核实的复用记录可能只写入了受管的任务记录。
            carried = saved.get("run_id") != run_id and isinstance(meta.get("delivery"), dict)
            if carried:
                saved = meta["delivery"]
            records = {}
            if (isinstance(run_id, str) and run_id.strip() and saved.get("run_id") == run_id
                    and saved.get("job_id") == job.name and isinstance(saved.get("files"), dict)
                    and meta.get("actual_output_mode") in (None, saved.get("output_mode"))
                    and saved["files"].keys() <= set(outputs.output_keys(saved.get("output_mode")))):
                records = saved["files"]
            seen = set()
            for path in self.groups[key]:
                if (path.parent != job and path.parent.parent != job / ".exports"):
                    continue
                if not (path.suffix.lower() in (".srt", ".txt")
                        or path.stem.endswith(("_zh", "_zh_sub"))
                        or str(path) == meta.get("result_video")):
                    continue
                digest = self.files[path]["sha256"]
                if (path.name, digest) in seen:
                    continue
                seen.add((path.name, digest))
                uncertain = False
                for record in records.values():
                    if (not isinstance(record, dict) or not isinstance(record.get("path"), str)
                            or record.get("sha256") != digest):
                        continue
                    other = Path(record["path"])
                    if (str(other.parent) != saved.get("folder") or not re.fullmatch(
                            re.escape(path.stem) + r"(?: \((?:[2-9]|[1-9][0-9]+)\))?" + re.escape(path.suffix),
                            other.name)):
                        continue
                    uncertain = True
                    if other.parent == self.root / "成品" and _matches_default_copy(self.files.get(other), record):
                        copies[other] = (key, path)
                        self.peers.setdefault(key, []).append(other)
                        break
                    if not carried and _external_copy(other, record):
                        self.external[other] = record
                        self.peers.setdefault(key, []).append(other)
                        self.problems.append(_notice(other, "另存成品，保留原位。"))
                        break
                else:
                    risk = {"path": str(path), "peer": None}
                    if uncertain:
                        risk["uncertain"] = True
                    item["risks"].append(risk)
        for key, item in self.items.items():
            if item["kind"] != "output":
                continue
            peer, other = copies.get(Path(item["path"]), (None, None))
            item["risks"].append({"path": item["path"], "peer": peer})
            if other:
                self.peers[key] = [other]


def build_inventory() -> dict:
    return _Inventory().public()


def _selection(inventory, request):
    if (not isinstance(request, dict) or set(request) != {"mode", "selected", "consent", "snapshot"}
            or not inventory.ready or not isinstance(request["snapshot"], str)
            or request["mode"] not in ("custom", "full")):
        raise ValueError("未经确认的清理请求")
    for field in ("selected", "consent"):
        values = request[field]
        if (not isinstance(values, list) or not all(isinstance(v, str) and v in inventory.items for v in values)
                or len(values) != len(set(values))):
            raise ValueError("不属于本次清单的选择")
    selected, consent = set(request["selected"]), set(request["consent"])
    if request["mode"] == "full":
        if selected or consent:
            raise ValueError("完全卸载不能指定附加项目")
        return set(inventory.items)
    risks = {key for key in selected
             if any(not r["peer"] or r["peer"] in selected for r in inventory.items[key]["risks"])}
    if not consent <= risks:
        raise ValueError("未选中的内容不能授权删除")
    return selected - (risks - consent)


def _verified(inventory, path):
    if path in inventory.external:
        return _external_copy(path, inventory.external[path])
    inventory.check_directory(path.parent)
    _private_file(path)
    if path in inventory.markers:
        if path in inventory.stale and not _stale_marker(path, inventory.root):
            return False
        return paths.verified_data_receipt(path, inventory.markers[path])
    # 组件清单本轮复核时已验证并读入内存。每个成员只重算自身内容，避免反复哈希整份清单。
    record, marker = _receipt(path, inventory.root, inventory.runtime)
    return (record is not None and record == inventory.files[path]
            and (marker is None or _verified(inventory, marker)))


def _confirm_change(inventory, path, authorized):
    """删除和分项重写共用最后一次核对，复核期间换入的同名文件不能动。"""
    if path in inventory.external or not authorized() or not _verified(inventory, path):
        raise PermissionError("核对后位置、权限或内容发生变化，已保留。")
    inventory.check_directory(path.parent)
    receipt = inventory.markers.get(path) or inventory.files[path]
    info = _private_info(path)
    if ((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            != (receipt["device"], receipt["file_id"], receipt["size"], receipt["mtime_ns"])):
        raise PermissionError("文件核对期间身份已变化，已保留。")
    return True


def _remove_verified(inventory, path, authorized):
    _confirm_change(inventory, path, authorized)
    path.unlink()


def _remove_settings_part(inventory, path, kind, authorized):
    config = _read_object(path)
    if kind == "keys":
        config.pop("apiKeys", None)
    else:
        config = {k: v for k, v in config.items() if k in ("configVersion", "apiKeys")}
    if (not write_json_archive(path, config, indent=2, chmod=0o600, raise_oserror=True,
                               before_replace=lambda: _confirm_change(inventory, path, authorized))
            or not paths.owned_data_file(path)):
        raise ValueError("无法确认已保存要保留的设置，请检查此位置。")


def _empty_parents(inventory, paths_removed, notices):
    # 只尝试本次确实清掉过文件的受管父目录。Data 本身和安装标记由安装器核对。
    root = inventory.root
    parents = {p for path in paths_removed for p in path.parents
               if p != root and p.parent != root and p.is_relative_to(root)}
    if root / "成品/.tingmo-output.json" in paths_removed:
        parents.add(root / "成品")
    for path in sorted(parents, key=lambda p: len(p.parts), reverse=True):
        try:
            paths.check_installed_directory(path)
            if not any(path.iterdir()):
                inventory.check_directory(path)
                path.rmdir()
        except (OSError, ValueError) as exc:
            notices.append(_notice(path, f"空目录未清理完成（{exc}）。"))


def cleanup_inventory(request, *, authorized):
    """只接受经桌面进程授权的编号。清单变化不沿用旧选择，不自动重试。"""
    if not authorized():
        raise PermissionError("清理未获授权")
    inventory = _Inventory()
    root = inventory.root
    if not inventory.ready:
        raise ValueError("清单不可用")
    if not isinstance(request, dict) or request.get("snapshot") != inventory.snapshot:
        return {"changed": True, "notices": inventory.problems + [
            _notice(root, "卸载清单已经变化，请重新查看。尚未清理资料。")]}
    selected = _selection(inventory, request)
    removed, notices = set(), []
    settings = root / "settings/config.json"
    selected_settings = {inventory.items[k]["kind"] for k in selected if settings in inventory.groups[k]}
    keep_part = len(selected_settings) == 1 and sum(settings in group for group in inventory.groups.values()) == 2
    for key in inventory.items:
        if key not in selected:
            continue
        # 清理一份时，要留下的另一份也必须仍能核实。两份都删必须有额外选择。
        if request["mode"] == "custom":
            try:
                for peer in inventory.peers.get(key, ()):
                    if peer not in removed and not _verified(inventory, peer):
                        raise ValueError("保留副本已变化")
            except (OSError, ValueError, RuntimeError):
                notices.append(_notice(inventory.items[key]["path"], "另一份副本无法核实，已保留此项。"))
                continue
        # 清单和恢复记录留到最后。某个文件已变化时，保留必要记录。
        documents = inventory.groups[key]
        failed = False
        for path in sorted(documents, key=lambda p: p.name in ("manifest.json", "meta.json", "final.json")):
            if path in removed or (failed and path.name in ("manifest.json", "meta.json", "final.json")):
                continue
            try:
                if path == settings and keep_part:
                    _remove_settings_part(inventory, path, next(iter(selected_settings)), authorized)
                    continue
                _remove_verified(inventory, path, authorized)
                removed.add(path)
                if path in inventory.runtime or path in inventory.stale:
                    continue
                marker = (outputs.output_owner_path(path) if path.parent == root / "成品"
                          else paths.data_owner_path(path))
                if marker is not None:
                    path = marker
                    _remove_verified(inventory, marker, authorized)
                    removed.add(marker)
            except (OSError, ValueError, RuntimeError) as exc:
                notices.append(_notice(path, f"未清理完成（{exc}）。"))
                failed = True

    marker = root / "成品/.tingmo-output.json"
    if marker in inventory.markers and (request["mode"] == "full"
            or any(p.parent == marker.parent for p in removed)):
        try:
            if (outputs.output_folder_identity(marker.parent)
                    and not any(p != marker for p in marker.parent.iterdir())):
                _remove_verified(inventory, marker, authorized)
                removed.add(marker)
        except (OSError, ValueError, RuntimeError) as exc:
            notices.append(_notice(marker, f"无法清理成品目录记录（{exc}）。"))
    if authorized():
        _empty_parents(inventory, removed, notices)
    return {"changed": False, "notices": notices}
