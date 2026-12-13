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
from pathlib import Path

from . import runtime_paths as paths
from .core.safe_archive import write_json_archive

MANIFEST_NAME = "manifest.json"

_HASH_CHUNK = 1024 * 1024


class ProtectedFileError(ValueError):
    """对外只展示应检查的本地位置，不转发下载器异常。"""
    def __init__(self, path):
        super().__init__(f"无法确认文件归属，已保留。请检查权限，或将自己的文件移出后重试：{path}")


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


def safe_member(model_dir: Path, rel: str) -> Path:
    """把 manifest 里的相对路径安全地拼到模型目录内。

    P317: manifest.json 是本地文件，被篡改成 `../`/绝对路径/盘符时，
    repair 的删文件一步可删到目录之外。这里禁绝对路径、`..`、空路径，
    并要求拼接后仍在模型目录内，否则抛 ValueError。
    """
    if not rel or not isinstance(rel, str):
        raise ValueError(f"非法的 manifest 路径：{rel!r}")
    p = Path(rel)
    if p.is_absolute() or p.drive or p.anchor:
        raise ValueError(f"manifest 路径不允许绝对路径：{rel!r}")
    if not p.parts or ".." in p.parts:
        raise ValueError(f"manifest 路径不允许 '..'：{rel!r}")
    base = Path(model_dir)
    if paths.installed_data_dir() is not None and base.is_absolute():
        if any(":" in part or "\\" in part or part.endswith((" ", ".")) for part in p.parts):
            raise ProtectedFileError(base)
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
    """整份 manifest 的 files 路径是否都安全（用相对根 '.' 校验形状）。"""
    for f in manifest.get("files", []):
        try:
            safe_member(Path("."), f.get("path", ""))
        except ValueError:
            return False
    return True


def manifest_well_formed(manifest: dict) -> bool:
    """v2 manifest 每个 file 都齐 path/size/sha256，才能做文件级修复。

    P317/P318：缺字段的 manifest（篡改或旧格式残留）不可信，走整模型兜底，
    避免 `f["size"]` 之类 KeyError 把 repair 打断、状态卡死。
    """
    files = manifest.get("files")
    if not files:
        return False
    for f in files:
        if not isinstance(f, dict):
            return False
        if f.get("path") is None or f.get("size") is None or f.get("sha256") is None:
            return False
    return True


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
    model_dir.mkdir(parents=True, exist_ok=True)
    if not write_json_archive(target, payload, indent=2, before_replace=guard, raise_oserror=True):
        raise ProtectedFileError(target)


_SDK_META = {".msc", ".mv", ".mdl"}
_SDK_TEMP = "._____temp"


def _ensure_folder(folder: Path):
    try:
        paths.check_installed_directory(folder, create=True)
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


def begin_download(folder: Path, state: dict) -> set[str]:
    """下载器会读写本地索引，只有上次确认过的缓存才能交还给它续传。"""
    _ensure_folder(folder)
    cached = set()
    for path in _files(folder):
        checked_file(path)
        rel = path.relative_to(folder)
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


def preserve_stopped_download(state: dict) -> None:
    folder = state.get("_download_folder")
    try:
        finish_download(state)
    except (OSError, RuntimeError, ValueError):
        state["error"] = str(ProtectedFileError(folder))


def download_model(target: Path, state: dict, fetch, *, only=None, stop_event=None, required=(), weights=()):
    """安装版先在同盘下载，收到真实完成回调后才发布。非安装版沿用原下载位置。"""
    root = paths.installed_data_dir()
    if root is None:
        target.mkdir(parents=True, exist_ok=True)
        fetch(target)
        return None
    if not target.is_relative_to(root / "models"):
        raise ProtectedFileError(target)
    _ensure_folder(target)
    for name in (MANIFEST_NAME, *(only or required)):
        path = safe_member(target, name)
        if os.path.lexists(path):
            checked_file(path)
    stage = root / "temp/downloads" / target.relative_to(root)
    cached = begin_download(stage, state)
    published = False
    try:
        downloaded = set(fetch(stage) or ())
        state["_completed_files"] = list(downloaded)
        completed = downloaded | cached
        if stop_event is not None and stop_event.is_set():
            from .model_manager import DownloadStopped
            raise DownloadStopped("用户已停止下载")
        if only is not None:
            completed.intersection_update(only)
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
            current = checked_file(dst) if os.path.lexists(dst) else None
            incoming.append((name, src, dst, proof, current))
        files = []
        for name, src, dst, proof, current in incoming:
            _ensure_folder(dst.parent)
            check_identity(src, proof)
            if current:
                check_identity(dst, current)
                os.replace(src, dst)
            elif os.name == "nt":
                os.rename(src, dst)  # Windows 同盘改名，遇同名文件失败。
            else:
                os.link(src, dst)
                src.unlink()
            check_identity(dst, dict(proof, path=str(dst)))
            if not paths.record_managed_file(dst, digest=proof["sha256"]):
                raise ProtectedFileError(dst)
            if _include_in_manifest(Path(name)):
                files.append(dict(path=name, size=proof["size"], sha256=proof["sha256"]))
        published = True
        state["_completed_files"] = list(completed)
        return files
    finally:
        finish_download(state, published=published)


def read_manifest(model_dir: Path) -> dict | None:
    try:
        path = Path(model_dir) / MANIFEST_NAME
        if paths.installed_data_dir() is not None:
            paths.direct_path_stat(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def find_corrupt_files(model_dir: Path, manifest: dict,
                       check_hash: bool = True,
                       only: list[str] | None = None) -> list[str]:
    """对照 manifest files 定位坏文件（缺失 / size 不符 / sha256 不符）。

    size 先行（快），size 对上才算 sha256（慢但准）。
    only: 只复验这些相对路径（repair 补完坏文件后的复验用）。
    """
    model_dir = Path(model_dir)
    wanted = set(only) if only is not None else None
    bad = []
    for f in manifest.get("files", []):
        rel = f.get("path")
        if wanted is not None and rel not in wanted:
            continue
        # P317 闭环：日常 ready 判定也走 safe_member——路径穿越/绝对路径一律判坏，
        # 不再让 model_dir/rel 直接命中目录外文件把篡改模型误判为 ready。
        try:
            path = safe_member(model_dir, rel)
        except ValueError:
            bad.append(rel)
            continue
        size = f.get("size")
        want = f.get("sha256")
        if (size is None or want is None
                or not path.is_file() or path.stat().st_size != size):
            bad.append(rel)
            continue
        if check_hash:
            if sha256_file(path) != want:
                bad.append(rel)
    return bad


def structure_ok(model_dir: Path, manifest: dict) -> bool:
    """结构校验：manifest 有 files 且每个文件存在、size 一致。不算哈希。"""
    if not manifest.get("files"):
        return False
    return not find_corrupt_files(model_dir, manifest, check_hash=False)
