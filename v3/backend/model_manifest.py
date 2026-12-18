"""manifest v2 — 逐文件 size+sha256 指纹的生成与校验（C3.5 ㉗）。

manifest v2 = v1 字段 + files: [{path, size, sha256}]。
排除规则：点号开头的路径成分（.msc / .mv / ._____temp/ 等 ModelScope 元数据
与临时文件）和 manifest.json 自身。

校验分两档：
- 结构校验（check_hash=False）：文件在 + size 对。/api/env 日常用，秒回。
- 全量校验（check_hash=True）：再算 sha256。只在 repair 流程里跑。
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from . import runtime_paths as paths
from .core.safe_archive import write_json_archive

MANIFEST_NAME = "manifest.json"

_HASH_CHUNK = 1024 * 1024


class ProtectedFileError(ValueError):
    """对外只展示应检查的本地位置，不转发下载器异常。"""
    def __init__(self, path):
        super().__init__(f"无法确认文件归属，已保留。请检查权限，或将自己的文件移出后重试：{path}")


class IntegrityError(ValueError):
    """下载结果与已核实的清单不符，不能发布。"""


def check_identity(path: Path, record: dict) -> None:
    """摘要计算可能耗时，最后一次操作前核对当前身份、链接和共享权限。"""
    try:
        paths.check_private_file(path)
        info = paths.direct_path_stat(path)
        if (record.get("created") is True and record.get("path") == str(path)
                and (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) ==
                (record["device"], record["file_id"], record["size"], record["mtime_ns"])):
            return
    except (KeyError, OSError, RuntimeError, ValueError):
        pass
    raise ProtectedFileError(path)


def checked_file(path: Path, record: dict | None = None) -> dict:
    """模型依赖逐文件记录，只有已核实的显卡安装清单可直接提供成员凭据。"""
    try:
        paths.check_private_file(path)
        if record is None:
            marker = paths.data_owner_path(path)
            if marker is not None:
                paths.check_private_file(marker)
                record = paths.owned_data_file(path)
        elif not paths.verified_data_receipt(path, record):
            record = None
    except (OSError, ValueError, RuntimeError) as exc:
        raise ProtectedFileError(path) from exc
    if not record:
        raise ProtectedFileError(path)
    check_identity(path, record)
    return record


def remove_model_files(folder: Path) -> None:
    """只删当前这份模型有独立写入凭据的文件，保留用户文件和未知的下载器元数据。"""
    root = paths.installed_data_dir()
    if root is None or not folder.is_relative_to(root / "models/whisper"):
        raise ProtectedFileError(folder)
    manifest = folder / MANIFEST_NAME
    checked_file(manifest)
    data = read_manifest(folder)
    if not data or not manifest_well_formed(data):
        raise ProtectedFileError(manifest)
    verified = {}
    for item in data["files"]:
        path = safe_member(folder, item["path"])
        if path == manifest or not os.path.lexists(path):
            continue
        verified[path] = checked_file(path)
    # 已修改的权重不能导致先删除其他完好成员，再把用户留在半套模型上。
    checked_file(manifest)
    for path, proof in verified.items():
        check_identity(path, proof)
        path.unlink()
    checked_file(manifest)
    manifest.unlink()
    prune_empty(folder, [*verified, manifest])


def prune_empty(folder: Path, removed) -> None:
    parents = {p for item in removed for p in item.parents if p.is_relative_to(folder)}
    for directory in sorted(parents, key=lambda p: len(p.parts), reverse=True):
        try:
            paths.check_installed_directory(directory)
            directory.rmdir()
        except OSError:
            pass  # 只移除已空的专用目录。


def _relative_member(rel: str) -> Path:
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise ValueError("清单文件名为空或无效")
    if (PureWindowsPath(rel).anchor or "\\" in rel or ":" in rel
            or any(part in ("", ".", "..") or part.endswith((" ", ".")) for part in rel.split("/"))):
        raise ValueError(f"清单路径不是普通相对路径：{rel!r}")
    return Path(rel)


def safe_member(model_dir: Path, rel: str) -> Path:
    """把 manifest 里的相对路径安全地拼到模型目录内。

    P317: manifest.json 是本地文件，被篡改成 `../`/绝对路径/盘符时，
    repair 的删文件一步可删到目录之外。这里禁绝对路径、`..`、空路径，
    并要求拼接后仍在模型目录内，否则抛 ValueError。
    """
    p = _relative_member(rel)
    base = Path(model_dir)
    if paths.installed_data_dir() is not None and base.is_absolute():
        try:
            paths.direct_path_stat(base / p)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            raise ProtectedFileError(base / p) from exc
        return base / p
    resolved_base = base.resolve()
    resolved_target = (resolved_base / p).resolve()
    if resolved_base != resolved_target and resolved_base not in resolved_target.parents:
        raise ValueError(f"manifest 路径越出模型目录：{rel!r}")
    return base / p


def manifest_paths_safe(manifest: dict) -> bool:
    """只验证清单里的名称；涉及磁盘时再相对实际模型目录核对。"""
    for f in manifest.get("files", []):
        try:
            _relative_member(f.get("path", ""))
        except (AttributeError, ValueError):
            return False
    return True


def manifest_well_formed(manifest: dict) -> bool:
    """v2 manifest 每个 file 都齐 path/size/sha256，才能做文件级修复。

    P317/P318：缺字段的 manifest（篡改或旧格式残留）不可信，走整模型兜底，
    避免 `f["size"]` 之类 KeyError 把 repair 打断、状态卡死。
    """
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        return False
    for f in files:
        if not isinstance(f, dict):
            return False
        if (not isinstance(f.get("path"), str) or type(f.get("size")) is not int or f["size"] < 0
                or not isinstance(f.get("sha256"), str) or len(f["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in f["sha256"])):
            return False
    return len({f["path"] for f in files}) == len(files)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _include_in_manifest(rel_path: Path) -> bool:
    if any(part.startswith(".") for part in rel_path.parts):
        return False
    if rel_path.name in (MANIFEST_NAME, MANIFEST_NAME + ".tmp"):
        return False
    return True


def build_files_list(model_dir: Path) -> list[dict]:
    """逐文件计算 size+sha256。下载成功当场调用，一次性成本（12GB 约几十秒）。"""
    model_dir = Path(model_dir)
    files = []
    installed = paths.installed_data_dir()
    for path in sorted(_files(model_dir) if installed is not None else model_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(model_dir)
        if not _include_in_manifest(rel):
            continue
        if installed is not None:
            proof = paths.owned_data_file(path)
            if proof:
                files.append(dict(path=rel.as_posix(), size=proof["size"], sha256=proof["sha256"]))
            continue
        files.append({
            "path": rel.as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return files


def write_manifest(model_dir: Path, payload: dict) -> None:
    """原子写入：先写临时文件，再 rename。"""
    model_dir = Path(model_dir)
    target = model_dir / MANIFEST_NAME
    guard = paths.private_write_guard(target)
    paths.ensure_private_directory(model_dir)
    if not write_json_archive(target, payload, indent=2, before_replace=guard, raise_oserror=True):
        raise ProtectedFileError(target)


_SDK_META = {".msc", ".mv", ".mdl"}
_SDK_TEMP = "._____temp"


def _ensure_folder(folder: Path):
    try:
        paths.ensure_private_directory(folder, confined=True)
    except PermissionError as exc:
        raise ProtectedFileError(folder) from exc


def _files(folder: Path):
    paths.check_installed_directory(folder)
    for path in folder.iterdir():
        try:
            info = paths.direct_path_stat(path)
        except ValueError as exc:
            raise ProtectedFileError(path) from exc
        if stat.S_ISDIR(info.st_mode):
            yield from _files(path)
        else:
            yield path


def begin_download(folder: Path, state: dict, *, expected_files=None) -> set[str]:
    """下载器会读写本地索引，只有上次确认过的缓存才能交还给它续传。"""
    _ensure_folder(folder)
    cached = set()
    for path in _files(folder):
        rel = path.relative_to(folder)
        name = rel.as_posix()
        if expected_files and name in expected_files:
            expected = expected_files[name]
            proof = repair_destination(path, expected)
            if proof["size"] != expected["size"] or sha256_file(path) != expected["sha256"]:
                check_identity(path, proof)
                path.unlink()
                continue
        else:
            checked_file(path)
        if rel.name not in _SDK_META and rel.parts[0] != _SDK_TEMP:
            cached.add(rel.as_posix())
    state["_started_files"] = []
    state["_completed_files"] = []
    state["_download_folder"] = str(folder)
    return cached


def finish_download(state: dict, *, published=False, digests=None) -> None:
    """认领仅限本轮下载器实际请求的文件、对应断点及其生成的三个索引名。"""
    location = state.pop("_download_folder", None)
    if not location:
        return
    folder = Path(location)
    started = set(state.pop("_started_files", ()))
    completed = set(state.pop("_completed_files", ()))
    root = paths.installed_data_dir()
    if root is None or not (folder.is_relative_to(root / "temp/downloads")
                            or folder.is_relative_to(root / "cuda-runtime/.downloads")):
        raise ProtectedFileError(folder)
    removed = []
    for path in _files(folder):
        name = path.relative_to(folder).as_posix()
        if name not in _SDK_META and (published or name not in completed):
            # ModelScope 单文件断点和分片断点（原名_开始字节_结束字节）。
            partial = name.removeprefix(_SDK_TEMP + "/")
            base, *bounds = partial.rsplit("_", 2)
            if partial == name or (partial not in started and not (
                    base in started and len(bounds) == 2 and all(b.isdecimal() for b in bounds))):
                continue
        paths.check_private_file(path)
        if not paths.record_managed_file(path, digest=(digests or {}).get(name)):
            raise ProtectedFileError(path)
        if published and name in _SDK_META:
            checked_file(path)
            path.unlink()
            removed.append(path)
    if published:
        for name in completed:
            removed.extend((safe_member(folder, name), safe_member(folder / _SDK_TEMP, name)))
        prune_empty(root / "temp/downloads", removed)


def pending_bytes(target: Path) -> int:
    """仅用于空间预估。继续下载前仍逐文件验证上次留下的断点。"""
    root = paths.installed_data_dir()
    if root is None or not target.is_relative_to(root / "models"):
        return 0
    stage = root / "temp/downloads" / target.relative_to(root)
    try:
        return sum(p.lstat().st_size for p in _files(stage)
                   if p.name not in _SDK_META and paths.data_owner_path(p).is_file())
    except (OSError, ValueError, RuntimeError):
        return 0


def has_download_fragments(target: Path) -> bool:
    """首装中断可能只留下下载缓冲区。只查看该型号的已知位置，不读文件内容。"""
    root = paths.installed_data_dir()
    if root is None:
        folder = target / _SDK_TEMP
    elif target.is_relative_to(root / "models"):
        folder = root / "temp/downloads" / target.relative_to(root)
    else:
        return False
    try:
        return any(p.name not in _SDK_META for p in _files(folder))
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True  # 已有缓存但无法核对，应由显式修复诊断。


def preserve_stopped_download(state: dict) -> None:
    folder = state.get("_download_folder")
    try:
        finish_download(state)
    except (OSError, RuntimeError, ValueError):
        state["error"] = str(ProtectedFileError(folder))


def repair_destination(path: Path, expected: dict) -> dict:
    """位损可使内容摘要失配；原凭据、文件身份和修改时间仍须一致。换件或用户改写仍受保护。"""
    marker = paths.data_owner_path(path)
    if marker is not None:
        paths.check_private_file(marker)
        record = paths._read_owner(marker, path) if marker.is_file() else None
        if record and record["sha256"] == expected["sha256"]:
            check_identity(path, record)
            return record
    return checked_file(path)


def publish_member(src, dst, proof, current):
    """同盘发布。已有的成员只按刚核实的身份替换，原本缺失的成员拒绝同名抢占。"""
    check_identity(src, proof)
    if current:
        check_identity(dst, current)
        os.replace(src, dst)
    elif os.name == "nt":
        os.rename(src, dst)
    else:
        os.link(src, dst)
        src.unlink()
    landed = dict(proof, path=str(dst))
    check_identity(dst, landed)
    return landed


def download_model(target: Path, state: dict, fetch, *, only=None, stop_event=None,
                   required=(), weights=(), expected_files=None):
    """安装版先在同盘下载，收到真实完成回调后才发布。非安装版沿用原下载位置。"""
    root = paths.installed_data_dir()
    if root is None:
        paths.ensure_private_directory(target)
        if expected_files is None:
            fetch(target)
        else:
            # SDK 会跳过同尺寸旧文件。在同盘临时目录核实新字节，成功后只替换点名的成员。
            previous = {}
            for name in expected_files:
                dst = safe_member(target, name)
                previous[name] = paths.managed_receipt(dst) if os.path.lexists(dst) else None
            with TemporaryDirectory(prefix=".tingmo-repair-", dir=target.parent) as temporary:
                stage = Path(temporary)
                fetch(stage)
                if file_issues(stage, {"files": list(expected_files.values())}):
                    raise IntegrityError("下载的文件未通过完整性核对。")
                for name, expected in expected_files.items():
                    dst = safe_member(target, name)
                    src = safe_member(stage, name)
                    paths.ensure_private_directory(dst.parent)
                    publish_member(src, dst, paths.managed_receipt(src, expected["sha256"]), previous[name])
        return None
    if not target.is_relative_to(root / "models"):
        raise ProtectedFileError(target)
    _ensure_folder(target)
    for name in (MANIFEST_NAME, *(only or required)):
        path = safe_member(target, name)
        if os.path.lexists(path):
            if expected_files and name in expected_files:
                repair_destination(path, expected_files[name])
            else:
                checked_file(path)
    stage = root / "temp/downloads" / target.relative_to(root)
    cached = begin_download(stage, state, expected_files=expected_files)
    published = False
    try:
        if expected_files is None:
            downloaded = set(fetch(stage) or ())
        else:
            # 以内容和凭据确认的完整文件无需再交给 SDK，缺少 SDK 索引也能直接发布。
            remaining = [name for name in expected_files if name not in cached]
            downloaded = set(fetch(stage, remaining) or ()) if remaining else set()
        state["_completed_files"] = list(downloaded)
        completed = downloaded | cached
        if stop_event is not None and stop_event.is_set():
            from .model_manager import DownloadStopped
            raise DownloadStopped("用户已停止下载")
        if only is not None:
            completed.intersection_update(only)
            if expected_files and completed != set(expected_files):
                raise IntegrityError("下载未补齐清单中的文件。")
        elif not set(required) <= completed or (weights and not any(
                Path(name).suffix.lower() in weights for name in completed)):
            raise RuntimeError("模型文件不完整：缺少关键文件")
        incoming = []
        for name in sorted(completed):
            src, dst = safe_member(stage, name), safe_member(target, name)
            if dst.name in (MANIFEST_NAME, MANIFEST_NAME + ".tmp") or name in _SDK_META:
                raise ProtectedFileError(dst)
            paths.check_private_file(src)
            proof = paths.managed_receipt(src) if name in downloaded else checked_file(src)
            current = None
            if expected_files is not None:
                expected = expected_files[name]
                if proof["size"] != expected["size"] or proof["sha256"] != expected["sha256"]:
                    check_identity(src, proof)
                    src.unlink()
                    raise IntegrityError("下载的文件未通过完整性核对。")
                if os.path.lexists(dst):
                    current = repair_destination(dst, expected)
            elif os.path.lexists(dst):
                current = checked_file(dst)
            incoming.append((name, src, dst, proof, current))
        files = []
        for name, src, dst, proof, current in incoming:
            _ensure_folder(dst.parent)
            publish_member(src, dst, proof, current)
            if not paths.record_managed_file(dst, digest=proof["sha256"]):
                raise ProtectedFileError(dst)
            if _include_in_manifest(Path(name)):
                files.append(dict(path=name, size=proof["size"], sha256=proof["sha256"]))
        published = True
        state["_completed_files"] = list(completed)
        return files
    finally:
        finish_download(state, published=published)


def read_manifest(model_dir: Path, *, strict=False) -> dict | None:
    try:
        path = Path(model_dir) / MANIFEST_NAME
        if paths.installed_data_dir() is not None:
            paths.direct_path_stat(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError):
        if strict:
            raise
        return None


def file_issues(model_dir: Path, manifest: dict, *, check_hash=True, only=None, strict=True) -> dict:
    """缺失和字节不符分开报告。深查时读取失败向上交给诊断，不能据此重新下载。"""
    model_dir = Path(model_dir)
    wanted = set(only) if only is not None else None
    bad = {}
    for f in manifest.get("files", []):
        rel = f.get("path")
        if wanted is not None and rel not in wanted:
            continue
        # P317 闭环：日常 ready 判定也走 safe_member——路径穿越/绝对路径一律判坏，
        # 不再让 model_dir/rel 直接命中目录外文件把篡改模型误判为 ready。
        try:
            path = safe_member(model_dir, rel)
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("清单成员不是普通文件")
            if (info.st_size != f.get("size") or not f.get("sha256")
                    or (check_hash and sha256_file(path) != f["sha256"])):
                bad[rel] = "corrupted"
        except FileNotFoundError:
            bad[rel] = "missing"
        except (ValueError, OSError):
            if strict:
                raise
            bad[rel] = "corrupted"
    return bad


def find_corrupt_files(model_dir: Path, manifest: dict, check_hash: bool = True,
                       only: list[str] | None = None) -> list[str]:
    return list(file_issues(model_dir, manifest, check_hash=check_hash, only=only, strict=False))


def structure_ok(model_dir: Path, manifest: dict) -> bool:
    """结构校验：manifest 有 files 且每个文件存在、size 一致。不算哈希。"""
    if not manifest.get("files"):
        return False
    return not find_corrupt_files(model_dir, manifest, check_hash=False)
