"""Shared output naming and validation for worker and crash recovery."""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
from pathlib import Path

from .core.safe_archive import read_json_archive, write_json_archive
from .runtime_paths import LEGACY_OUTPUT, direct_path_stat, output_directory, subprocess_no_window_kwargs

_SRT_TIMELINE = re.compile(
    r"\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}"
)
_FFPROBE_TIMEOUT = 30
_COMPARE_CHUNK_SIZE = 1024 * 1024
DOCUMENT_MODES = ("srt", "txt")
VIDEO_MODES = ("burn", "mux")
CUSTOM_OUTPUT_NAME = "听墨成品"
_OWNERSHIP_FILE = ".tingmo-output.json"


def _folder_identity(folder: Path, info: os.stat_result) -> dict:
    return {"schema_version": 1, "path": str(folder), "device": info.st_dev, "file_id": info.st_ino}


def output_folder_identity(folder: Path) -> dict | None:
    """核对创建记录和当前目录的身份，防止把搬过来或换掉的同名目录当成原目录。"""
    try:
        info = direct_path_stat(folder)
        marker = folder / _OWNERSHIP_FILE
        if not stat.S_ISDIR(info.st_mode):
            return None
        direct_path_stat(marker)
        identity = _folder_identity(folder, info)
        if read_json_archive(marker, max_bytes=8192) == identity:
            return identity
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def ensure_output_folder(folder: Path, *, dedicated: bool = False) -> None:
    """只给本次新创建的目录写入归属记录。旧默认目录仍照常使用。"""
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        folder.mkdir()
    except FileExistsError:
        if dedicated and output_folder_identity(folder) is None:
            raise ValueError("所选位置已有同名文件夹，请改选其他位置。") from None
        if not folder.is_dir():
            raise
        return
    info = direct_path_stat(folder)
    if not write_json_archive(folder / _OWNERSHIP_FILE, _folder_identity(folder, info), chmod=0o600):
        if dedicated:
            raise OSError("无法记录成品目录，请检查磁盘空间和文件权限。")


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
    if output_mode == "burn":
        keys = ("burn",)
    elif output_mode == "mux":
        keys = ("mux", "srt")
    elif output_mode in DOCUMENT_MODES:
        keys = (output_mode,)
    else:
        return {}
    return {key: save_dir / artifacts[key].name for key in keys}


def record_output_folder(job_dir: Path, run_id: str, folder: Path) -> bool:
    return write_json_archive(job_dir / "delivered-output.json",
                              {"run_id": run_id, "folder": str(folder)})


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


def recorded_export_video(job_dir: Path, record: dict) -> Path | None:
    """保存恢复只使用记录绑定的任务内视频。"""
    name, size = record.get("video_name"), record.get("video_bytes")
    if (not isinstance(name, str) or not name or Path(name).name != name
            or type(size) is not int or size <= 0):
        return None
    path = job_dir / name
    try:
        info = direct_path_stat(path)
    except (OSError, ValueError):
        return None
    return path if stat.S_ISREG(info.st_mode) and info.st_size == size else None
