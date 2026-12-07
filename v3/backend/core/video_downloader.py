"""#9 yt-dlp video download — paste URL, download, enter pipeline.

P249: Auto-detect system proxy so yt-dlp works through Clash/V2Ray/soft-router
without requiring the user to configure anything.
"""
import hashlib
import ipaddress
import logging
import os
import platform
import re
import socket
import stat
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from .safe_archive import read_json_archive, write_json_archive

_log = logging.getLogger(__name__)
_PROXY_FAKE_IP_NETWORK = ipaddress.ip_network("198.18.0.0/15")
_PICTURE_RECEIPT = "download-picture.json"
_VIDEO_CONTAINERS = {".mp4", ".webm", ".m4v", ".mov", ".mkv", ".flv", ".ts", ".m2ts",
                     ".avi", ".mpg", ".mpeg", ".3gp", ".3g2", ".f4v", ".ogv"}


def verify_safe_url(url: str) -> bool:
    """校验 HTTP(S) 链接及已知的目标 IP，允许系统代理代为解析域名。"""
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
        host, _ = parsed.hostname, parsed.port  # 读取 port 时才会校验显式端口。
        if parsed.scheme not in {"http", "https"} or not host:
            return False
        is_domain = False
        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            try:
                # 系统也识别缩写等 IPv4 写法，仍按字面 IP 校验。
                addresses = [ipaddress.IPv4Address(socket.inet_aton(host))]
            except OSError:
                is_domain = True
                resolved = socket.getaddrinfo(host, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
                addresses = [ipaddress.ip_address(result[4][0]) for result in resolved]
        for addr in addresses:
            addr = getattr(addr, "ipv4_mapped", None) or addr
            if addr in _PROXY_FAKE_IP_NETWORK:
                if is_domain:
                    continue
                return False
            if addr.is_private or addr.is_loopback or addr.is_reserved or addr.is_multicast:
                return False
    except ValueError:
        return False
    except (socket.gaierror, OSError):
        # P249：本机 DNS 可能查不到域名，继续交给 Clash/V2Ray 等代理解析。
        pass
    return True


def is_ytdlp_available() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except ImportError:
        return False


def _detect_system_proxy() -> str | None:
    """Auto-detect proxy from env vars or OS settings (P249).

    Priority: HTTP_PROXY env → macOS system proxy → Windows system proxy.
    Returns proxy URL string (e.g. 'http://127.0.0.1:7890') or None.
    """
    # ① Environment variables (many proxy tools set these)
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
        val = os.environ.get(var, "").strip()
        if val:
            from urllib.parse import urlparse as _urlparse
            _p = _urlparse(val)
            _safe = f"{_p.scheme}://{_p.hostname}:{_p.port}" if _p.hostname else val
            _log.info("P249: 使用环境变量代理 %s=%s", var, _safe)
            return val

    # ② macOS — read System Preferences proxy (FlClash, ClashX, Surge, V2Ray use this)
    if platform.system() == "Darwin":
        try:
            raw = subprocess.run(
                ["scutil", "--proxy"],
                capture_output=True, text=True, timeout=5,
            ).stdout
            settings = {}
            depth = 0
            for line in raw.splitlines():
                line = line.strip()
                if line.endswith("{"):
                    depth += 1
                elif line == "}":
                    depth -= 1
                elif depth <= 1:
                    # __SCOPED__ 里的网卡配置不能覆盖系统代理开关。
                    field, separator, value = line.partition(":")
                    if separator:
                        settings[field.strip()] = value.strip()
            for protocol in ("HTTP", "HTTPS"):
                host = settings.get(protocol + "Proxy")
                port = settings.get(protocol + "Port")
                if settings.get(protocol + "Enable") == "1" and host and port:
                    proxy_url = f"http://{host}:{port}"
                    _log.info("P249: 检测到 macOS 系统代理 %s", proxy_url)
                    return proxy_url
        except Exception:
            pass

    # ③ Windows — check IE proxy settings via registry (future: implement)
    # ④ Nothing found
    return None


def _make_progress_hook(callback=None, kind=None):
    """P442: 把 yt-dlp 的临时估算变成稳定的产品进度。

    total_bytes_estimate 是会变的预计总大小。已下载字节增加、估算总量增加得更多时，
    downloaded/total 会算出一个更小的百分比，界面上就出现 9% → 8%。

    分段下载优先用已完成分段比例（没有可靠总字节数时它更准），普通单文件继续用真实
    字节比例；两者都统一取历史最大值，并在真正下载完成前钳到 99%。视频和音频各自
    创建一个 hook，因此每一路都有自己的计数器，互不覆盖。

    数字不倒退还不够，数字也不能消失：总大小临时算不出来时，如果这一路已经显示过
    有效百分比，继续显示上一次的稳定值；一次都没算出来过才不显示数字（不编 0%）。
    否则用户看到的是 50% → 百分比消失 → 70%，那仍然是同一种闪动。
    """
    if callback is None:
        return lambda d: None

    state = {"percent": 0, "seen": False}

    def _stable_percent(d):
        fragment_count = d.get("fragment_count")
        if fragment_count:
            ratio = (d.get("fragment_index") or 0) / fragment_count
        else:
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if not total:
                return state["percent"] if state["seen"] else None
            ratio = (d.get("downloaded_bytes") or 0) / total
        state["percent"] = max(state["percent"], min(int(ratio * 100), 99))
        state["seen"] = True
        return state["percent"]

    def _hook(d):
        if d.get("status") != "downloading":
            return
        pct = _stable_percent(d)
        if kind is None:
            callback(f"下载中… {pct}%" if pct is not None else "下载中…")
        else:
            callback({"download_kind": kind, "download_percent": pct})
    return _hook


# P198 起 YouTube 输入就是「视频 + 音频」两项资产，两个格式串是同一份事实，
# 整段下载和只补音频都必须用它们，不许各写一份。
_VIDEO_FORMAT = "bestvideo[ext=mp4]/bestvideo/best"
_AUDIO_FORMAT = "bestaudio[ext=m4a]/bestaudio"
_DOWNLOAD_URL = re.compile(r"(?i)(?:\b[a-z][a-z0-9+.-]*:)?//[^\s<>'\"]+")


def redact_download_urls(message: str) -> str:
    return _DOWNLOAD_URL.sub("[地址已隐藏]", message)


class _DownloaderLogger:
    """在 yt-dlp 的消息进入应用日志前隐藏临时地址。"""

    def debug(self, message):
        _log.debug("%s", redact_download_urls(message))

    def warning(self, message):
        _log.warning("%s", redact_download_urls(message))

    def error(self, message):
        _log.error("%s", redact_download_urls(message))


def _download_stream(url, output_dir, fmt, suffix, progress_callback, proxy=None,
                     *, force_fresh=False, on_error=None):
    """Download a single stream (video-only or audio-only).

    force_fresh：这一次下载不要断点续传。
    yt-dlp 的 `continuedl` 一旦为真，只要目标路径上有文件就直接报告「已下载完成」，
    连网络都不碰（`yt_dlp/downloader/common.py:434-455`）。正常情况下这正是我们要的
    ——已下完的视频不重下。但当目标路径上躺着一个**无效**的残留时，同一条规则会让
    补下载原样拿回那个坏文件。只有那种时候才把它关掉，其余情况保持可续传。
    """
    try:
        import yt_dlp
    except ImportError:
        return None

    outtmpl = os.path.join(output_dir, f"%(title)s_{suffix}.%(ext)s")
    ydl_opts = {
        "format": fmt,
        "outtmpl": outtmpl,
        "progress_hooks": [_make_progress_hook(progress_callback, kind=suffix)],
        "logger": _DownloaderLogger(),
        "quiet": True,
        "retries": 10,
        "fragment_retries": 10,
        "skip_unavailable_fragments": False,
        "retry_sleep_functions": {"http": lambda n: 10, "fragment": lambda n: 10},
        "socket_timeout": 30,
        "continuedl": not force_fresh,
        "js_runtimes": {"node": {}},
    }
    if proxy:
        ydl_opts["proxy"] = proxy

    try:
        if not verify_safe_url(url):
            raise ValueError("链接地址无法验证，或解析到了非公网地址。")
        if suffix == "audio" and progress_callback:
            progress_callback({"download_kind": suffix, "download_percent": None})
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = ydl.prepare_filename(info)
            if not path or not Path(path).is_file() or Path(path).stat().st_size == 0:
                raise OSError("下载器未留下完整的非空文件")
            return path
    except Exception as exc:
        # 下载地址可能带临时签名。保留异常类型、HTTP 状态和本地错误描述。
        detail = f"{type(exc).__name__}: {redact_download_urls(str(exc))}"
        log_failure = _log.info if suffix == "audio" else _log.warning
        log_failure("yt-dlp 下载失败 (%s): %s", suffix, detail)
        if on_error is not None:
            on_error(suffix, detail)
        return None


def _picture_file_size(job_dir: Path, picture: Path) -> int:
    """只接受本任务里已经以正式文件名落地的非空普通文件。"""
    if picture.parent.resolve() != job_dir.resolve() or picture.suffix.lower() in {"", ".part", ".ytdl"}:
        return 0
    info = picture.lstat()
    return info.st_size if stat.S_ISREG(info.st_mode) else 0


def record_downloaded_picture(job_dir, picture, url: str) -> bool:
    """下载器已完成画面，开始音频之前先保存任务自己的完成记录。"""
    directory, file = Path(job_dir), Path(picture)
    try:
        size = _picture_file_size(directory, file)
        return bool(size and write_json_archive(directory / _PICTURE_RECEIPT, {
            "url_hash": hashlib.sha256(url.encode()).hexdigest(), "file": file.name, "bytes": size,
        }))
    except (OSError, RuntimeError, ValueError):
        return False


def recorded_download_picture(job_dir: Path, url: str) -> Path | None:
    """只恢复与此链接相符、大小未变的已落盘画面。重试仍会完整解码验证。"""
    try:
        data = read_json_archive(job_dir / _PICTURE_RECEIPT, max_bytes=8192)
        if not isinstance(data, dict) or data.get("url_hash") != hashlib.sha256(url.encode()).hexdigest():
            return None
        name, size = data.get("file"), data.get("bytes")
        if (not isinstance(name, str) or not name or Path(name).name != name
                or type(size) is not int or size <= 0):
            return None
        file = job_dir / name
        return file if _picture_file_size(job_dir, file) == size else None
    except (OSError, RuntimeError, ValueError):
        return None


def legacy_download_picture(job_dir: Path) -> Path | None:
    """旧包没有完成记录。仅提供唯一的正式视频候选，由续跑进程解码确认。"""
    if os.path.lexists(job_dir / _PICTURE_RECEIPT):
        return None
    try:
        candidates = [file for file in job_dir.iterdir()
                      if file.stem.endswith("_video") and file.suffix.lower() in _VIDEO_CONTAINERS
                      and _picture_file_size(job_dir, file)]
    except (OSError, RuntimeError, ValueError):
        return None
    return candidates[0] if len(candidates) == 1 else None


def download_video(url: str, output_dir: str, progress_callback=None, *,
                   on_error=None, force_fresh_video=False, on_video_ready=None) -> tuple[str, str | None] | None:
    """Download video and audio as separate files.

    Returns (video_path, audio_path) on success.
    audio_path may be None if separate audio is unavailable.
    Returns None on total failure.
    """
    proxy = _detect_system_proxy()

    video_path = _download_stream(
        url, output_dir, _VIDEO_FORMAT, "video", progress_callback, proxy=proxy,
        force_fresh=force_fresh_video, on_error=on_error)
    if not video_path:
        return None
    if on_video_ready is not None:
        on_video_ready(video_path)

    audio_path = _download_stream(
        url, output_dir, _AUDIO_FORMAT, "audio", progress_callback, proxy=proxy,
        on_error=on_error)

    return video_path, audio_path


def download_audio_only(url: str, output_dir: str, progress_callback=None,
                        *, force_fresh: bool = False, on_error=None) -> str | None:
    """P364：视频已经在本地了，只把缺失的独立音频补下载回来。

    和 download_video() 走同一个 _download_stream()，因此代理检测、Node 运行时、
    重试次数、进度处理和文件命名全部一致，没有第二套下载逻辑。
    视频文件一个字节都不碰。
    """
    return _download_stream(
        url, output_dir, _AUDIO_FORMAT, "audio", progress_callback,
        proxy=_detect_system_proxy(), force_fresh=force_fresh, on_error=on_error)
