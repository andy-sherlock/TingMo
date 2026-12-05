"""在系统应用数据目录原子保存签名授权。"""

import json
import os
import sys
import tempfile
from pathlib import Path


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
    return _license_base() / "TingMo" / "license.json"


def legacy_license_path() -> Path:
    return _license_base() / "VideoSubber" / "license.json"


def get_license_path() -> Path:
    if LICENSE_FILE_PATH is not None:
        return LICENSE_FILE_PATH
    current = default_license_path()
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
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                         delete=False) as f:
            tmp = Path(f.name)
            json.dump(envelope, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
            if os.name == "posix":
                os.fchmod(f.fileno(), 0o600)
        os.replace(tmp, target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return target
