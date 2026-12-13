"""Audio extraction via ffmpeg. Migrated from V1.3 in V2.08."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from backend import runtime_paths
from backend.runtime_paths import bundled_bin_dirs, subprocess_no_window_kwargs

# P346: 外部进程超时护栏。ffprobe 只读元数据，应秒级；ffmpeg 抽音频是 I/O 型，
# 30 分钟是纯安全网——只兜真卡死，不会误杀正常长视频。stdin 一并隔离，
# 避免 ffmpeg/ffprobe 在管道环境里等输入而挂住。
_FFPROBE_TIMEOUT = 30
_FFMPEG_AUDIO_TIMEOUT = 1800


def extract_audio(video_path: str, output_path: str) -> str:
    """Extract 16kHz mono WAV from video.

    P346: ffmpeg writes to a temp file first; only a clean run (returncode 0,
    non-empty output) is atomically renamed to the final path. A timeout /
    non-zero exit / empty output never leaves a half-written final file behind
    (the worker treats an existing audio.wav as a valid cache) and never deletes
    a previously good audio.wav."""
    out = Path(output_path)
    root = runtime_paths.installed_data_dir()
    if root is not None:
        if not out.is_relative_to(root / "jobs") or out.name != "audio.wav":
            raise ValueError("提取音频需要使用任务缓存目录。")
        runtime_paths.check_installed_directory(out.parent, create=True)
        if os.path.lexists(out):
            raise FileExistsError("任务缓存中已有同名音频，已保留原文件。")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
    # 同名旧 .tmp 来源不明。只使用这次独占创建的临时文件，失败也不碰别人的。
    fd, name = tempfile.mkstemp(dir=out.parent, prefix=".tingmo-audio-", suffix=".tmp")
    tmp = Path(name)
    try:
        created = os.fstat(fd)
    finally:
        os.close(fd)
    cmd = [
        "ffmpeg", "-nostdin", "-i", video_path,
        "-vn", "-ar", "16000", "-ac", "1",
        "-c:a", "pcm_s16le",
        # P346: 写 .tmp 后缀，ffmpeg 无法从扩展名推断格式，必须显式 -f wav。
        "-f", "wav",
        str(tmp), "-y"
    ]
    try:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               stdin=subprocess.DEVNULL, timeout=_FFMPEG_AUDIO_TIMEOUT,
                               **subprocess_no_window_kwargs())
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"音频提取超时（超过 {_FFMPEG_AUDIO_TIMEOUT} 秒）。视频可能损坏或异常，请重新提交。")
        if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
            stderr_tail = (r.stderr or "")[-300:]
            raise RuntimeError(f"音频提取失败: {stderr_tail}")
        if root is None:
            tmp.replace(out)
            return str(out)
        runtime_paths.check_private_file(tmp)
        ready = tmp.lstat()
        if not os.path.samestat(created, ready) or ready.st_nlink != 1:
            raise RuntimeError("音频临时文件已被替换，未写入任务缓存。")
        # 不能用 replace。抽音频期间才出现的用户文件也不得覆盖。
        if os.name == "nt":
            tmp.rename(out)
        else:
            os.link(tmp, out)
            tmp.unlink()
        placed = runtime_paths.direct_path_stat(out)
        if (not os.path.samestat(ready, placed) or placed.st_nlink != 1
                or (ready.st_size, ready.st_mtime_ns) != (placed.st_size, placed.st_mtime_ns)):
            raise RuntimeError("音频缓存已被改动，请检查任务目录。")
        runtime_paths.record_managed_file(out)
        return str(out)
    finally:
        try:
            remaining = tmp.lstat()
            if os.path.samestat(created, remaining) and remaining.st_nlink == 1:
                tmp.unlink()
        except OSError:
            pass


def get_video_resolution(video_path: str) -> tuple[int, int]:
    """Get video width and height via ffprobe. Returns (1920, 1080) on failure."""
    import json
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        video_path
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           stdin=subprocess.DEVNULL, timeout=_FFPROBE_TIMEOUT,
                           **subprocess_no_window_kwargs())
        data = json.loads(r.stdout)
        stream = data["streams"][0]
        return int(stream["width"]), int(stream["height"])
    except Exception:
        return 1920, 1080


def get_video_duration(video_path: str) -> float:
    """Get video duration in seconds via ffprobe."""
    import json
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", video_path
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           stdin=subprocess.DEVNULL, timeout=_FFPROBE_TIMEOUT,
                           **subprocess_no_window_kwargs())
        data = json.loads(r.stdout)
        return float(data["format"]["duration"])
    except (ValueError, KeyError, json.JSONDecodeError, subprocess.TimeoutExpired):
        return 0.0


def media_tool_path(name: str) -> str:
    """安装版优先用随包工具，源码版可从 PATH 查找。"""
    filename = name + ".exe" if sys.platform == "win32" else name
    for directory in bundled_bin_dirs():
        candidate = directory / filename
        if candidate.is_file():
            return str(candidate)
    return name


def probe_audio_track_identity(media_path, *, ffprobe_path=None, env=None) -> dict:
    """返回 FFmpeg `-map 0:a:0` 选中的第一条音轨身份。"""
    cmd = [
        ffprobe_path or media_tool_path("ffprobe"), "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=index,codec_name,sample_rate,channels",
        "-of", "json",
        str(media_path),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=_FFPROBE_TIMEOUT,
            env=env,
            **subprocess_no_window_kwargs(),
        )
        payload = json.loads(result.stdout or "{}")
        stream = payload["streams"][0]
        identity = {
            "index": int(stream["index"]),
            "codec": str(stream["codec_name"]).lower(),
            "sample_rate": int(stream["sample_rate"]),
            "channels": int(stream["channels"]),
        }
    except (
        OSError,
        subprocess.TimeoutExpired,
        json.JSONDecodeError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
    ) as exc:
        raise RuntimeError("无法确定实际音轨身份") from exc
    if result.returncode != 0 or not identity["codec"]:
        raise RuntimeError("无法确定实际音轨身份")
    return identity


def probe_media_streams(media_path: str) -> dict:
    """一次探测同时回答两问：**有没有声音、有没有画面**。

    P462／产品合同（`video-subtitle.md`「输入输出合同」）：

        有没有声音？ → 决定这活能不能干（没声音 = 什么都做不了）
        有没有画面？ → 决定成品长什么样（没画面 = 烧不了录）

        两件独立的事。**一次 ffprobe 同时给出两个答案，成本不变。**

    **不要按「是不是视频文件」分流**——那样会漏掉**有画面但没有声音的视频**
    （YouTube 画面/声音分开下载的 `*_video.mp4`）。真实事故 9110c09770 就是它：
    死在「音频提取失败」，用户只看到「我们没能识别出具体原因」。

    **扩展名不能当分流依据**：`.mp4` 可能没有视频流，`.mkv` 的 MIME 常常是空。
    扩展名只配在前端做提前提示。

    返回 `{"has_audio": bool|None, "has_video": bool|None}`。
    **探测不出来时是 `None`（不知道），不是 `False`（没有）**——
    把「未知」压成「没有」会让一个正常视频被判成不能处理，
    与本项目在采样时长上栽过的跟头是同一个形状。
    """
    # 同时取 `attached_pic`：**专辑封面不是画面**。
    # 很多 mp3 内嵌一张封面图，ffprobe 照样把它报成一路 `video` 流；
    # 只看 codec_type 会把「一段声音 + 一张图」判成视频，然后去烧录一张静态图。
    # ffmpeg 自己标了这件事——封面流 `attached_pic=1`，真视频流是 `0`。
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=codec_type:stream_disposition=attached_pic",
        "-of", "csv=p=0",
        media_path,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=_FFPROBE_TIMEOUT,
            **subprocess_no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"has_audio": None, "has_video": None}
    if result.returncode != 0:
        return {"has_audio": None, "has_video": None}
    has_audio = has_video = False
    for line in (result.stdout or "").splitlines():
        parts = [piece.strip() for piece in line.split(",")]
        if not parts or not parts[0]:
            continue
        if parts[0] == "audio":
            has_audio = True
        elif parts[0] == "video":
            # 取不到 disposition（老 ffprobe / 格式意外）时**按真画面算**：
            # 那是「不知道」，擅自当成封面会把正常视频的烧录悄悄取消掉。
            if (parts[1] if len(parts) > 1 else "0") != "1":
                has_video = True
    return {"has_audio": has_audio, "has_video": has_video}


def resolve_output_mode(requested: str, has_video) -> str:
    """按**实际有没有画面**收敛输出方式。

    纯音频保留 SRT 或 TXT；只有需要画面的烧录、封装降级为 SRT。

    `has_video is None`（探测不出来）时**保持用户的选择**：
    擅自降级会把正常视频的烧录悄悄取消掉。
    """
    if has_video is False and requested in ("burn", "mux"):
        return "srt"
    return requested


def has_audio_stream(video_path: str) -> str:
    """Return has_audio, no_audio, or unknown when ffprobe cannot decide."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        video_path,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=_FFPROBE_TIMEOUT,
            **subprocess_no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return "has_audio" if (result.stdout or "").strip() else "no_audio"
