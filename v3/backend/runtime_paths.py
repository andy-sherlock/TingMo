"""定位程序只读资源及用户数据。"""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile, mkstemp
import shutil
import stat
import subprocess
import sys
from uuid import uuid4
from zlib import crc32


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    if is_frozen():
        internal = getattr(sys, "_MEIPASS", None)
        if internal and Path(internal).is_dir():
            return Path(internal)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _resource_path(relative: str) -> Path:
    path = bundle_root() / relative
    if is_frozen() and not path.exists():
        sibling = Path(sys.executable).resolve().parent / relative
        if sibling.exists():
            return sibling
    return path


def frontend_dir() -> Path:
    return _resource_path("frontend")


def fonts_dir() -> Path:
    return _resource_path("frontend/fonts")


def pyproject_path() -> Path:
    return _resource_path("pyproject.toml")


def read_app_version(project_file: Path) -> str:
    """服务与任务日志共用版本文件，以及文件缺失时的回退次序。"""
    try:
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            import tomli as tomllib
        with project_file.open("rb") as stream:
            return tomllib.load(stream)["project"]["version"]
    except (ImportError, OSError, ValueError, KeyError, TypeError):
        return os.getenv("VSUB_APP_VERSION") or "dev"


def bundled_bin_dirs() -> list[Path]:
    override = os.getenv("VSUB_BUNDLED_BIN_DIR")
    candidates = [Path(override)] if override else []
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend((bundle_root() / "bin", exe_dir / "bin", exe_dir.parent / "bin"))
    return list(dict.fromkeys(path.resolve() for path in candidates if path.is_dir()))


def prepend_bundled_bin_to_path(env: dict | None = None) -> dict:
    """传入环境时就地更新。无参数时返回供子进程使用的环境副本。"""
    if env is None:
        env = os.environ.copy()
    dirs = bundled_bin_dirs()
    if dirs:
        original = env.get("PATH", "")
        parts = original.split(os.pathsep) if original else []
        bundled = {os.path.normcase(str(path)) for path in dirs}
        rest = [p for p in parts if os.path.normcase(os.path.abspath(p)) not in bundled]
        env["PATH"] = os.pathsep.join([*map(str, dirs), *rest])
    return env


def subprocess_no_window_kwargs() -> dict:
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    return {}


LEGACY_OUTPUT = "~/Downloads/TingMo"


def legacy_data_root() -> Path:
    return installed_data_dir() or Path.home() / ".video-subber"


def settings_root() -> Path:
    installed = installed_data_dir()
    if installed is not None:
        return installed
    legacy = legacy_data_root()
    # 项目档与设置共用父目录。已有任何一种数据就沿用原位置。
    if any(os.path.lexists(legacy / name) for name in ("config.json", "data-paths.json", "projects")):
        return legacy
    return Path.home() / ".tingmo"


def data_locations_path() -> Path:
    return settings_root() / "data-paths.json"


def installation_dir() -> Path | None:
    installed = os.environ.get("VSUB_INSTALL_DIR")
    if installed:
        # 保留原路径，避免先跟随 Windows 目录联接再把目标当成程序目录。
        return Path(installed).absolute()
    if not is_frozen():
        return None
    parent = Path(sys.executable).absolute().parent
    if sys.platform == "win32" and parent.name.casefold() == "backend-dist":
        return parent.parent
    return parent


def installed_data_dir() -> Path | None:
    """仅新 Windows 安装版在同一总目录下使用 App 和 Data。"""
    install = installation_dir() if sys.platform == "win32" else None
    if install and install.name.casefold() == "app":
        if install.parent.name.casefold() in {"", "app", "data"} or ".." in install.parts:
            raise ValueError("请选择一个总目录，程序和资料会分别放入 App 和 Data。")
        return install.parent / "Data"
    return None


def config_file_path() -> Path:
    installed = installed_data_dir()
    if installed is not None:
        return installed / "settings" / "config.json"
    return settings_root() / "config.json"


def check_writable_directory(path: Path) -> None:
    """真正尝试写入，Windows 目录权限不能只靠 os.access 判断。"""
    ensure_private_directory(path)
    with TemporaryFile(dir=path):
        pass


def is_link_or_reparse_point(info: os.stat_result) -> bool:
    return (stat.S_ISLNK(info.st_mode)
            or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def direct_path_stat(path: Path) -> os.stat_result:
    """查询绝对路径。遇到软链接或 Windows 目录联接时停止。"""
    if (not path.is_absolute() or ".." in path.parts
            or path.drive.startswith(("\\\\?\\", "\\\\.\\")) or "\0" in str(path)):
        raise ValueError("路径格式无效")
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if is_link_or_reparse_point(info):
            raise ValueError("路径包含链接或目录联接")
    return info


@lru_cache(maxsize=1)
def _windows_security_api():
    import ctypes
    from ctypes import wintypes

    security = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.c_void_p
    out_pointer = ctypes.POINTER(pointer)
    number = wintypes.DWORD
    signature = (
        (kernel.GetCurrentProcess, [], wintypes.HANDLE),
        (kernel.CloseHandle, [wintypes.HANDLE], wintypes.BOOL),
        (kernel.LocalFree, [pointer], pointer),
        (security.OpenProcessToken, [wintypes.HANDLE, number, out_pointer], wintypes.BOOL),
        (security.GetTokenInformation,
         [wintypes.HANDLE, ctypes.c_int, pointer, number, ctypes.POINTER(number)], wintypes.BOOL),
        (security.ConvertSidToStringSidW, [pointer, out_pointer], wintypes.BOOL),
        (security.GetNamedSecurityInfoW,
         [wintypes.LPCWSTR, ctypes.c_int, number, *([out_pointer] * 5)], number),
        (security.GetAclInformation, [pointer, pointer, number, ctypes.c_int], wintypes.BOOL),
        (security.GetAce, [pointer, number, out_pointer], wintypes.BOOL),
    )
    for function, arguments, result in signature:
        function.argtypes = arguments
        function.restype = result
    return security, kernel


def _windows_sid_text(security, kernel, sid) -> str:
    import ctypes

    text = ctypes.c_void_p()
    if not security.ConvertSidToStringSidW(sid, ctypes.byref(text)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.wstring_at(text.value)
    finally:
        kernel.LocalFree(text)


@lru_cache(maxsize=1)
def _windows_account_sid() -> str:
    import ctypes
    from ctypes import wintypes

    security, kernel = _windows_security_api()
    token = ctypes.c_void_p()
    if not security.OpenProcessToken(kernel.GetCurrentProcess(), 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        size = wintypes.DWORD()
        token_user = 1
        security.GetTokenInformation(token, token_user, None, 0, ctypes.byref(size))
        if not size.value:
            raise ctypes.WinError(ctypes.get_last_error())
        buffer = ctypes.create_string_buffer(size.value)
        if not security.GetTokenInformation(token, token_user, buffer, size, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        # TOKEN_USER 的首成员是 SID_AND_ATTRIBUTES，首字段即 SID 指针。
        sid = ctypes.c_void_p.from_buffer(buffer).value
        return _windows_sid_text(security, kernel, sid)
    finally:
        kernel.CloseHandle(token)


def _windows_path_access(path: Path) -> tuple[str, set[str]] | None:
    import ctypes
    from ctypes import wintypes

    security, kernel = _windows_security_api()
    owner, acl, descriptor = (ctypes.c_void_p() for _ in range(3))
    # SE_FILE_OBJECT，读取 OWNER_SECURITY_INFORMATION 和 DACL_SECURITY_INFORMATION。
    failure = security.GetNamedSecurityInfoW(str(path), 1, 0x01 | 0x04, ctypes.byref(owner), None,
                                            ctypes.byref(acl), None, ctypes.byref(descriptor))
    try:
        if failure or not owner.value or not acl.value:
            return None
        sizes = (wintypes.DWORD * 3)()
        if not security.GetAclInformation(acl, sizes, ctypes.sizeof(sizes), 2):  # AclSizeInformation
            return None
        allowed = set()
        for index in range(sizes[0]):
            entry = ctypes.c_void_p()
            if not security.GetAce(acl, index, ctypes.byref(entry)):
                return None
            kind = ctypes.c_ubyte.from_address(entry.value).value
            if kind == 1:  # ACCESS_DENIED_ACE
                continue
            if kind != 0:  # 不能确认更复杂的授权规则，保留数据。
                return None
            # ACCESS_ALLOWED_ACE 的 SID 紧跟 4 字节头部与 4 字节权限掩码。
            allowed.add(_windows_sid_text(security, kernel, entry.value + 8))
        return _windows_sid_text(security, kernel, owner), allowed
    finally:
        if descriptor.value:
            kernel.LocalFree(descriptor)


def windows_path_is_private(path: Path) -> bool:
    """实际运行账户必须拥有此位置，且无其他普通账户或组可访问。"""
    try:
        account = _windows_account_sid()
        access = _windows_path_access(path)
    except (AttributeError, OSError, ValueError):
        return False
    if not access:
        return False
    owner, allowed = access
    system_accounts = {"S-1-5-18", "S-1-5-32-544"}  # LocalSystem、内置 Administrators
    return owner == account and account in allowed and allowed <= system_accounts | {account}


def ensure_private_directory(path: Path, *, mode=0o777, exist_ok=True, confined=False) -> None:
    """安装资料继承当前账户的权限。独占创建保留原来的同名冲突语义。"""
    root = installed_data_dir()
    if root is not None and (confined or path.is_relative_to(root)):
        if exist_ok:
            check_installed_directory(path, create=True)
        else:
            check_installed_directory(path, create=True, exist_ok=False)
    else:
        path.mkdir(mode=mode, parents=True, exist_ok=exist_ok)


@contextmanager
def private_temporary_directory(parent: Path, *, prefix: str):
    """同盘修复暂存。安装资料目录继承已核实的父目录账户权限。"""
    root = installed_data_dir()
    if root is None or not parent.is_relative_to(root):
        with TemporaryDirectory(dir=parent, prefix=prefix) as folder:
            yield Path(folder)
        return
    stage = parent / (prefix + uuid4().hex)
    ensure_private_directory(stage, exist_ok=False)
    try:
        yield stage
    finally:
        shutil.rmtree(stage)


def check_installed_directory(folder: Path, *, create=False, exist_ok=True) -> None:
    """从 Data 逐级核对实目录和当前账户权限，禁止链接及共享目录。"""
    root = installed_data_dir()
    if root is None:
        return
    try:
        parts = folder.relative_to(root).parts
        if ".." in parts:
            raise ValueError
        current = root
        for part in ("", *parts):
            current = current / part
            if create and part:
                # 上一级已经确认私有；继承安装器给当前账户设置的权限。
                # Windows 的 0o700 会改为使用 Owner Rights 规则，不能替代这里的显式账户授权。
                try:
                    current.mkdir(exist_ok=exist_ok or current != folder)
                except FileExistsError:
                    # 先核对已有目录，调用方才能安全地走“已有同名”的分支。
                    check_installed_directory(current)
                    raise
            info = direct_path_stat(current)
            if not stat.S_ISDIR(info.st_mode) or not windows_path_is_private(current):
                raise PermissionError("资料目录只允许当前 Windows 账户使用，请检查文件夹权限。")
    except ValueError as exc:
        raise PermissionError("资料目录不能使用链接或目录联接。") from exc


def check_private_file(path: Path, *, writing=False) -> None:
    """敏感资料写在私有目录；只有确认属于当前安装的旧文件才可替换。"""
    root = installed_data_dir()
    if root is None or not path.is_relative_to(root):
        return
    if writing:
        ensure_private_directory(path.parent)
    else:
        check_installed_directory(path.parent)
    try:
        info = direct_path_stat(path)
    except FileNotFoundError:
        return
    except ValueError as exc:
        raise PermissionError("个人资料不能使用链接。") from exc
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or not windows_path_is_private(path) or (writing and not owned_data_file(path))):
        raise PermissionError("无法确认个人资料的归属或权限，已保留现有文件。")


def private_write_guard(path: Path):
    """写临时文件前和替换前都核对归属，保留写入途中被替换或改动的文件。"""
    root = installed_data_dir()
    if root is None or not path.is_relative_to(root):
        return None
    check_private_file(path, writing=True)

    def still_owned():
        check_private_file(path, writing=True)
        return True

    return still_owned


def _check_job_file(path: Path, root: Path, sources):
    """安装版工作文件必须位于本次安装的独占任务目录内，不能是输入文件。"""
    from .core.safe_archive import read_json_archive
    jobs = root / "jobs"
    if not path.is_relative_to(jobs) or len(path.relative_to(jobs).parts) < 2:
        raise PermissionError("无法核实任务文件，已保留原位置。")
    check_installed_directory(path.parent)
    job = jobs / path.relative_to(jobs).parts[0]
    meta = read_json_archive(job / "meta.json")
    if isinstance(meta, dict):
        sources = (*sources, meta.get("source_path"))
    for source in sources:
        if source and (Path(source) == path or (
                path.exists() and Path(source).exists() and os.path.samefile(path, source))):
            raise PermissionError("任务内文件与输入文件重名，已保留原片。")
    check_private_file(path, writing=True)


def remove_cache_file(path: Path, *sources) -> bool:
    """自动清理、恢复和重试共用同一规则。共享、改动、无凭据时均保留。"""
    root = installed_data_dir()
    if root is not None:
        try:
            if not os.path.lexists(path):
                return False
            _check_job_file(path, root, sources)
        except (OSError, RuntimeError, TypeError, ValueError):
            return False
    path.unlink(missing_ok=True)
    return True


@contextmanager
def task_output(filename, *, video=False, sources=()):
    """在任务内写完再改名。生成期间出现新占位文件或原文件变化时不覆盖。"""
    root = installed_data_dir()
    if root is None:
        if video:
            Path(filename).unlink(missing_ok=True)
        yield filename
        return
    path = Path(filename)
    _check_job_file(path, root, sources)
    previous = direct_path_stat(path) if os.path.lexists(path) else None
    fd, name = mkstemp(prefix=".tingmo-task-", suffix=path.suffix, dir=path.parent)
    try:
        created = os.fstat(fd)
    finally:
        os.close(fd)
    tmp = Path(name)
    try:
        yield name
        info = direct_path_stat(tmp)
        if not os.path.samestat(created, info) or info.st_nlink != 1 or not info.st_size:
            raise PermissionError("生成期间临时文件发生变化，已保留原文件。")
        _check_job_file(path, root, sources)
        if previous is not None:
            if not os.path.samestat(previous, direct_path_stat(path)):
                raise PermissionError("任务文件已被替换，已保留原文件。")
            os.replace(tmp, path)
        elif os.name == "nt":
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
            tmp.unlink()
        # 视频在记录定稿时使用同一份内容摘要，避免再次通读整部影片。
        if not video:
            record_managed_file(path)
    finally:
        # 中断且无法确认内容的临时件宁可保留，不能凭名称清理。
        if os.path.lexists(tmp):
            try:
                info = direct_path_stat(tmp)
                if os.path.samestat(created, info) and not info.st_size and info.st_nlink == 1:
                    tmp.unlink()
            except (OSError, ValueError):
                pass


def default_data_location() -> tuple[Path, str]:
    return installed_data_dir() or legacy_data_root().resolve(), ""


def validate_data_root(value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("请输入完整文件夹路径。")
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        raise ValueError("请输入完整文件夹路径。")
    path = path.resolve()
    install = installation_dir()
    if install and path.is_relative_to(install):
        raise ValueError("请选择程序安装目录以外的位置。")
    return path


def _data_locations() -> dict:
    if installed_data_dir() is not None:
        return {}
    try:
        data = json.loads(data_locations_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def data_root() -> Path:
    installed = installed_data_dir()
    if installed is not None:
        return installed
    configured = _data_locations().get("root")
    if configured:
        try:
            return validate_data_root(configured)
        except (OSError, ValueError, RuntimeError):
            pass
    return default_data_location()[0]


def previous_data_roots() -> tuple[Path, ...]:
    if installed_data_dir() is not None:
        return ()
    previous = _data_locations().get("previous", ())
    candidates = [legacy_data_root()]
    if isinstance(previous, list):
        for item in previous:
            try:
                candidates.append(validate_data_root(item))
            except (OSError, ValueError, RuntimeError):
                continue
    current = data_root()
    return tuple(dict.fromkeys(path for path in candidates if path != current))


def cuda_runtime_roots() -> tuple[Path, ...]:
    return tuple(
        root / "cuda-runtime" for root in (data_root(), *previous_data_roots())
    )


def output_directory(save_path=None, *, root: Path | None = None) -> Path:
    if isinstance(save_path, str) and save_path.strip() and save_path.strip() != LEGACY_OUTPUT:
        folder = Path(save_path.strip()).expanduser()
        installed = installed_data_dir()
        if installed is not None:
            try:
                direct_path_stat(folder)
            except FileNotFoundError:
                pass
            folder = validate_data_root(str(folder))
            if folder.is_relative_to(installed) and folder != installed / "成品":
                raise ValueError("请选择默认成品目录，或在听墨资料目录以外另选成品位置。")
        return folder.resolve()
    return (data_root() if root is None else root) / "成品"


# 只在听墨自己完成写入时调用。绝不扫描目录给现有文件补认归属。
# 默认成品使用单独的交付凭据，外部成品和用户选择的原片均不走这里。
def data_owner_path(path: Path) -> Path | None:
    root = installed_data_dir()
    if root is None or not path.is_relative_to(root) or ".." in path.parts:
        return None
    parts = path.relative_to(root).parts
    if not parts or parts[0] not in {
        "jobs", "projects", "logs", "models", "cuda-runtime", "updates", "temp",
        "settings", "license",
        "config.json", "data-paths.json", "license.json", ".version", "hash-index.json",
    }:
        return None
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
    return root / ".file-owners" / (key + ".json")


def _read_owner(marker: Path, path: Path) -> dict | None:
    from .core.safe_archive import read_json_archive
    info = direct_path_stat(marker)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return None
    data = read_json_archive(marker, max_bytes=32768)
    if (isinstance(data, dict) and data.get("created") is True and data.get("path") == str(path)
            and all(type(data.get(k)) is int for k in ("size", "mtime_ns", "file_id", "device"))
            and isinstance(data.get("sha256"), str) and len(data["sha256"]) == 64):
        return data
    return None


def managed_receipt(path: Path, digest: str | None = None) -> dict:
    """沿用成品凭据格式。组件包允许空的 Python 包标记文件。"""
    from .output_artifacts import output_file_receipt
    info = direct_path_stat(path)
    if not info.st_ino or info.st_nlink != 1 or not stat.S_ISREG(info.st_mode):
        raise ValueError("不是单独的常规资料文件")
    if info.st_size:
        return output_file_receipt(path, created=True, digest=digest)
    return dict(path=str(path), created=True, device=info.st_dev, file_id=info.st_ino,
                size=0, mtime_ns=info.st_mtime_ns, sha256=hashlib.sha256(b"").hexdigest())


def cuda_member_receipt(path: Path, checksum=None) -> dict:
    """安装时直接取已校验压缩包的 CRC。仅在中断留档、修复或清理前重新读文件。"""
    info = direct_path_stat(path)
    if not info.st_ino or info.st_nlink != 1 or not stat.S_ISREG(info.st_mode):
        raise ValueError("显卡组件不是独立的普通文件")
    if checksum is None:
        checksum = 0
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                checksum = crc32(chunk, checksum)
    return dict(path=str(path), created=True, device=info.st_dev, file_id=info.st_ino,
                size=info.st_size, mtime_ns=info.st_mtime_ns, crc32=checksum)


def verified_data_receipt(path, record: dict) -> bool:
    try:
        path = Path(path)
        if "crc32" in record:
            root = installed_data_dir()
            if (root is None or not path.is_relative_to(root / "cuda-runtime")
                    or "site-packages" not in path.parts or cuda_member_receipt(path) != record):
                return False
        elif managed_receipt(path) != record:
            return False
        # 大模型读取可能耗时，摘要完成后还须确认同一份文件仍在原处且未共享。
        info = direct_path_stat(path)
        return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                and (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
                == (record["device"], record["file_id"], record["size"], record["mtime_ns"]))
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def record_managed_file(path: Path, *, digest: str | None = None) -> bool:
    """资料已写完才记身份。不保存资料内容。登记失败时卸载必须保留文件。"""
    try:
        path = Path(path)
        marker = data_owner_path(path)
        if marker is None:
            return False
        from .core.safe_archive import write_json_archive
        receipt = managed_receipt(path, digest)
        ensure_private_directory(marker.parent, mode=0o700)
        direct_path_stat(marker.parent)
        if os.path.lexists(marker) and _read_owner(marker, path) is None:
            return False
        return write_json_archive(marker, receipt, chmod=0o600)
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def owned_data_file(path: Path) -> dict | None:
    """目录名只限制范围，核实上次写入的逐文件身份和内容才允许列入清理。"""
    try:
        marker = data_owner_path(path)
        if marker is None:
            return None
        record = _read_owner(marker, path)
        if record and verified_data_receipt(path, record):
            return record
    except (OSError, RuntimeError, TypeError, ValueError):
        pass
    return None


def runtime_file_receipts(manifest: Path) -> dict:
    """只接受写入后未变化的显卡包清单。逐个使用前仍需 verified_data_receipt。"""
    from .core.safe_archive import read_json_archive
    if not owned_data_file(manifest):
        return {}
    payload = read_json_archive(manifest, max_bytes=64 * 1024 * 1024)
    records = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return {}
    root = manifest.parent / "site-packages"
    return {entry["path"]: entry for entry in records
            if isinstance(entry, dict) and isinstance(entry.get("path"), str)
            and Path(entry["path"]).is_relative_to(root) and ".." not in Path(entry["path"]).parts}
