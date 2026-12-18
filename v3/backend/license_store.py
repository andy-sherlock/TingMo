"""保存经签名的本机授权。Windows 安装版与设置共用同一资料根。"""

import os
import sys
from pathlib import Path

from . import runtime_paths
from .core.safe_archive import write_json_archive


LICENSE_FILE_PATH: Path | None = None


def _license_base() -> Path:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base


def default_license_path() -> Path:
    installed = runtime_paths.installed_data_dir()
    if installed is not None:
        return installed / "license" / "license.json"
    return _license_base() / "TingMo" / "license.json"


def legacy_license_path() -> Path:
    return _license_base() / "VideoSubber" / "license.json"


def get_license_path() -> Path:
    if LICENSE_FILE_PATH is not None:
        return LICENSE_FILE_PATH
    current = default_license_path()
    if runtime_paths.installed_data_dir() is not None:
        try:
            runtime_paths.check_private_file(current)
        except FileNotFoundError:
            pass  # 首次启动可能还没有授权目录，沿用未激活结果。
        return current
    try:
        current.lstat()
    except FileNotFoundError:
        legacy = legacy_license_path()
        if os.path.lexists(legacy):
            return legacy
    except OSError:
        pass
    return current


def save_license_data(license_data: dict, path: Path | None = None) -> Path:
    target = path or LICENSE_FILE_PATH or default_license_path()
    envelope = {k: license_data[k] for k in ("format", "payload_b64", "signature")}
    guard = runtime_paths.private_write_guard(target)
    runtime_paths.ensure_private_directory(target.parent)
    # 由共用写档入口在确认替换成功后登记内容和身份，不保存激活码。
    if not write_json_archive(target, envelope, chmod=0o600, raise_oserror=True, before_replace=guard):
        raise OSError("无法写入激活信息。")
    return target
