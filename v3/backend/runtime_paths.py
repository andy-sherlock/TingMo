"""定位程序只读资源及用户数据。"""

from functools import lru_cache
import errno
import json
import os
from pathlib import Path
from tempfile import TemporaryFile
import stat
import subprocess
import sys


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
    return Path.home() / ".video-subber"


def settings_root() -> Path:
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
        return Path(installed).resolve()
    return Path(sys.executable).resolve().parent if is_frozen() else None


def config_file_path() -> Path:
    """Windows 安装版优先把个人设置放在软件目录。"""
    install = installation_dir() if sys.platform == "win32" else None
    if install is None:
        return settings_root() / "config.json"
    return _installed_config_file_path(install, Path.home())


@lru_cache(maxsize=8)
def _installed_config_file_path(install: Path, home: Path) -> Path:
    try:
        check_writable_directory(install)
    except OSError as exc:
        if not isinstance(exc, PermissionError) and exc.errno != errno.EROFS:
            raise
        return home / ".tingmo" / "config.json"
    return install / "config.json"


def check_writable_directory(path: Path) -> None:
    """真正尝试写入，Windows 目录权限不能只靠 os.access 判断。"""
    path.mkdir(parents=True, exist_ok=True)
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


def windows_data_candidates(install: Path, legacy: Path, local_app_data) -> tuple[Path, Path]:
    adjacent = install.parent / "TingMo-data"
    fallback = (Path(local_app_data) / "TingMo") if local_app_data else legacy
    try:
        if fallback.resolve().is_relative_to(install):
            fallback = legacy
    except (OSError, RuntimeError, ValueError):
        fallback = legacy
    return adjacent, fallback


def default_data_location() -> tuple[Path, str]:
    return _default_data_location(
        sys.platform, installation_dir(), legacy_data_root(),
        os.environ.get("LOCALAPPDATA"),
    )


@lru_cache(maxsize=8)
def _default_data_location(platform, install, legacy, local_app_data) -> tuple[Path, str]:
    if platform == "win32" and install:
        adjacent, fallback = windows_data_candidates(install, legacy, local_app_data)
        try:
            adjacent = validate_data_root(str(adjacent))
            check_writable_directory(adjacent)
            return adjacent, ""
        except (OSError, ValueError, RuntimeError):
            return fallback.resolve(), f"无法保存到安装位置旁的 {adjacent}，已改用你的个人文件夹。"
    return legacy.resolve(), ""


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
    try:
        data = json.loads(data_locations_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def data_root() -> Path:
    configured = _data_locations().get("root")
    if configured:
        try:
            return validate_data_root(configured)
        except (OSError, ValueError, RuntimeError):
            pass
    return default_data_location()[0]


def previous_data_roots() -> tuple[Path, ...]:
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
        return Path(save_path.strip()).expanduser().resolve()
    return (data_root() if root is None else root) / "成品"
