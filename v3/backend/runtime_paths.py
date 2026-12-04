"""定位源码或 PyInstaller 安装目录里的只读资源和媒体工具。"""

import os
from pathlib import Path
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
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}
