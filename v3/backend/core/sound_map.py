"""声音地图：只把 VAD 人声区间换成断句参考证据。

这个模块不接收 Segment，也不会返回修改后的词、时间或字幕。
"""

import argparse
import bisect
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import hashlib
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


_GAP_MINIMUM = Decimal("2.000")
_VOICE_CANCEL_THRESHOLD = Decimal("0.300")
_MILLISECOND = Decimal("0.001")
MAP_RECORD_VERSION = 1
MAP_PRODUCER_VERSION = 1
MAP_SAMPLING_RATE = 16000
_FFMPEG_TIMEOUT_SECONDS = 90
_ffmpeg_lock = threading.Lock()
_active_ffmpeg = set()
HINT_FORMAT_VERSION = 1
HINT_RULE_VERSION = 1
SOUND_REFERENCE_UNAVAILABLE_MESSAGE = "本次已跳过人声检查。"
VAD_OPTIONS = {
    "speech_pad_ms": 0,
    "min_silence_duration_ms": 200,
    "threshold": 0.5,
    "neg_threshold": 0.35,
    "min_speech_duration_ms": 0,
    "max_speech_duration_s": math.inf,
}
_MAP_RECORD_FIELDS = {
    "version",
    "producer_version",
    "map_input_identity",
    "map_status",
    "sampling_rate",
    "total_samples",
    "intervals",
    "reason_code",
}
_MAP_RECORD_MAX_BYTES = 16 * 1024 * 1024
MAP_REASON_CODES = frozenset({
    "input_unavailable",
    "source_changed_during_run",
    "audio_track_unavailable",
    "vad_asset_unavailable",
    "map_compute_failed",
    "map_save_failed",
    "unknown",
})
_MAP_INPUT_IDENTITY_FIELDS = {
    "source_content_sha256",
    "track_identity",
    "vad_asset_sha256",
    "vad_parameters",
}
_TRACK_IDENTITY_FIELDS = {"index", "codec", "sample_rate", "channels"}
_DIAGNOSTIC_FIELDS = {
    "decode_seconds", "vad_seconds", "total_seconds", "peak_memory_bytes"
}


def canonical_json_bytes(payload) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_vad_parameters(overrides=None):
    raw = dict(VAD_OPTIONS)
    if overrides:
        if not isinstance(overrides, dict) or not set(overrides) <= set(raw):
            raise ValueError("VAD 参数非法")
        raw.update(overrides)

    for field, value in raw.items():
        if field == "max_speech_duration_s" and value == math.inf:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("VAD 参数非法")
        if not math.isfinite(value):
            raise ValueError("VAD 参数非法")

    return {
        "speech_pad_ms": int(raw["speech_pad_ms"]),
        "min_silence_duration_ms": int(raw["min_silence_duration_ms"]),
        "threshold": format(raw["threshold"], ".6f"),
        "neg_threshold": format(raw["neg_threshold"], ".6f"),
        "min_speech_duration_ms": int(raw["min_speech_duration_ms"]),
        "max_speech_duration_s": (
            "inf"
            if raw["max_speech_duration_s"] == math.inf
            else format(raw["max_speech_duration_s"], ".3f")
        ),
    }


def _sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_map_input_identity(
    source_path,
    track_identity,
    vad_asset_path,
    *,
    source_content_sha256=None,
    vad_asset_sha256=None,
):
    identity = {
        "source_content_sha256": (
            (source_content_sha256 or _sha256_file(source_path))
            if source_path is not None
            else "none"
        ),
        "track_identity": (
            dict(track_identity) if track_identity is not None else "none"
        ),
        "vad_asset_sha256": (
            vad_asset_sha256
            or (
                _sha256_file(vad_asset_path)
                if vad_asset_path is not None
                else "none"
            )
        ),
        "vad_parameters": canonical_vad_parameters(),
    }
    return validate_map_input_identity(identity)


def validate_map_input_identity(identity):
    if not isinstance(identity, dict) or set(identity) != _MAP_INPUT_IDENTITY_FIELDS:
        raise ValueError("地图输入身份无效")
    source_hash = identity["source_content_sha256"]
    asset_hash = identity["vad_asset_sha256"]
    if not isinstance(source_hash, str) or (
        source_hash != "none"
        and (len(source_hash) != 64 or any(char not in "0123456789abcdef" for char in source_hash))
    ):
        raise ValueError("地图输入身份无效")
    if (
        not isinstance(asset_hash, str)
        or (
            asset_hash != "none"
            and (
                len(asset_hash) != 64
                or any(char not in "0123456789abcdef" for char in asset_hash)
            )
        )
    ):
        raise ValueError("地图输入身份无效")
    track = identity["track_identity"]
    if track != "none":
        if not isinstance(track, dict) or set(track) != _TRACK_IDENTITY_FIELDS:
            raise ValueError("地图输入身份无效")
        if (
            type(track["index"]) is not int
            or track["index"] < 0
            or not isinstance(track["codec"], str)
            or not track["codec"]
            or type(track["sample_rate"]) is not int
            or track["sample_rate"] <= 0
            or type(track["channels"]) is not int
            or track["channels"] <= 0
        ):
            raise ValueError("地图输入身份无效")
    if (source_hash == "none") != (track == "none"):
        raise ValueError("地图输入身份无效")
    if identity["vad_parameters"] != canonical_vad_parameters():
        raise ValueError("地图输入身份无效")
    return identity


def make_map_record(
    map_input_identity,
    intervals,
    *,
    total_samples: int,
    map_status: str = "ok",
    reason_code=None,
):
    record = {
        "version": MAP_RECORD_VERSION,
        "producer_version": MAP_PRODUCER_VERSION,
        "map_input_identity": validate_map_input_identity(map_input_identity),
        "map_status": map_status,
        "sampling_rate": MAP_SAMPLING_RATE,
        "total_samples": total_samples,
        "intervals": [dict(interval) for interval in intervals],
        "reason_code": reason_code,
    }
    return validate_map_record(record, expected_identity=map_input_identity)


def validate_map_record(record, *, expected_identity=None):
    if not isinstance(record, dict) or set(record) != _MAP_RECORD_FIELDS:
        raise ValueError("地图存档字段无效")
    if (
        record["version"] != MAP_RECORD_VERSION
        or record["producer_version"] != MAP_PRODUCER_VERSION
        or record["sampling_rate"] != MAP_SAMPLING_RATE
        or record["map_status"] not in {"ok", "unavailable"}
    ):
        raise ValueError("地图存档字段无效")
    if expected_identity is not None and record["map_input_identity"] != expected_identity:
        raise ValueError("地图存档身份不符")
    validate_map_input_identity(record["map_input_identity"])
    total_samples = record["total_samples"]
    if type(total_samples) is not int or total_samples < 0:
        raise ValueError("地图存档字段无效")
    intervals = record["intervals"]
    if not isinstance(intervals, list):
        raise ValueError("地图存档字段无效")
    interval_limit = math.ceil(total_samples / (MAP_SAMPLING_RATE * 0.2)) + 1
    if len(intervals) > interval_limit:
        raise ValueError("地图存档区间过多")
    for interval in intervals:
        if not isinstance(interval, dict) or set(interval) != {
            "start_sample", "end_sample"
        }:
            raise ValueError("地图存档区间无效")
        start = interval["start_sample"]
        end = interval["end_sample"]
        if (
            type(start) is not int
            or type(end) is not int
            or start < 0
            or end < start
            or end > total_samples
        ):
            raise ValueError("地图存档区间无效")
    if record["map_status"] == "unavailable" and intervals:
        raise ValueError("不可用地图不得包含区间")
    if (
        record["map_status"] == "ok"
        and record["map_input_identity"]["vad_asset_sha256"] == "none"
    ):
        raise ValueError("可用地图必须绑定 VAD 资产")
    if record["map_status"] == "ok" and record["reason_code"] is not None:
        raise ValueError("可用地图不得包含失败原因")
    if (
        record["map_status"] == "unavailable"
        and record["reason_code"] not in MAP_REASON_CODES
    ):
        raise ValueError("地图失败原因无效")
    return record


def save_map_record(path, record) -> bool:
    from backend.core.safe_archive import write_json_archive

    try:
        validate_map_record(record)
    except ValueError:
        return False
    return write_json_archive(
        path,
        record,
        chmod=0o600,
        allow_nan=False,
    )


def load_map_record(path, *, expected_identity):
    from backend.core.safe_archive import read_json_archive

    record = read_json_archive(path, max_bytes=_MAP_RECORD_MAX_BYTES)
    if record is None:
        return None
    try:
        return validate_map_record(record, expected_identity=expected_identity)
    except ValueError:
        return None


def validate_sound_map_diagnostics(value):
    if not isinstance(value, dict) or set(value) != _DIAGNOSTIC_FIELDS:
        raise ValueError("声音地图诊断无效")
    for field in ("decode_seconds", "vad_seconds", "total_seconds"):
        number = value[field]
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(number)
            or number < 0
        ):
            raise ValueError("声音地图诊断无效")
    peak = value["peak_memory_bytes"]
    if peak is not None and (type(peak) is not int or peak <= 0):
        raise ValueError("声音地图诊断无效")
    if value["total_seconds"] + 1e-9 < (
        value["decode_seconds"] + value["vad_seconds"]
    ):
        raise ValueError("声音地图诊断无效")
    return value


def _peak_memory_bytes():
    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if peak <= 0:
            return None
        return peak if sys.platform == "darwin" else peak * 1024
    except (ImportError, OSError, ValueError):
        return None


def bundled_vad_asset_path(package_dir=None) -> Path:
    relative = Path("assets/silero_vad_v6.onnx")
    if package_dir is None:
        from backend.runtime_paths import bundle_root, is_frozen

        if is_frozen():
            asset = bundle_root() / "faster_whisper" / relative
            if asset.is_file():
                return asset
        # 只查安装目录，不导入 Whisper 及其转录依赖。
        spec = find_spec("faster_whisper")
        if spec is None or spec.origin is None:
            raise RuntimeError("包内 Silero VAD 资源不可用")
        package_dir = Path(spec.origin).parent

    asset = package_dir / relative
    if not asset.is_file():
        raise RuntimeError("包内 Silero VAD 资源不可用")
    return asset


def _decode_ffmpeg_pcm(media_path):
    from backend.core.extractor import media_tool_path
    from backend.runtime_paths import subprocess_no_window_kwargs

    command = [
        media_tool_path("ffmpeg"), "-nostdin", "-v", "error", "-i", str(media_path),
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(MAP_SAMPLING_RATE),
        "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1",
    ]
    # 启动与登记用同一把锁，父进程断连时看门狗不会漏掉刚启动的 FFmpeg。
    with _ffmpeg_lock:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            **subprocess_no_window_kwargs(),
        )
        _active_ffmpeg.add(process)
    try:
        with process:
            try:
                pcm, _ = process.communicate(timeout=_FFMPEG_TIMEOUT_SECONDS)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if process.returncode != 0:
            raise RuntimeError(f"FFmpeg 解码失败（退出码 {process.returncode}）")
        return pcm
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"FFmpeg 解码超过 {_FFMPEG_TIMEOUT_SECONDS} 秒") from exc
    finally:
        with _ffmpeg_lock:
            _active_ffmpeg.discard(process)


# Silero 推理与切分改编自 faster-whisper 1.2.1 的 vad.py，源自 snakers4/silero-vad。
# MIT License
# Copyright (c) 2023 SYSTRAN
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
def _silero_speech_probabilities(audio, asset_path, window_size, *, np, onnxruntime):
    session_options = onnxruntime.SessionOptions()
    session_options.inter_op_num_threads = 1
    session_options.intra_op_num_threads = 1
    session_options.enable_cpu_mem_arena = False
    session_options.log_severity_level = 4
    session = onnxruntime.InferenceSession(
        str(asset_path), providers=["CPUExecutionProvider"], sess_options=session_options,
    )

    # 对齐或空输入也补一帧，和锁定版的补零规则一致。
    padded = np.pad(audio, (0, window_size - len(audio) % window_size))
    windows = padded.reshape(-1, window_size)
    context = windows[:, -64:]
    # context 是视图。清零也会改最后一帧的尾部，保持上游的输入顺序。
    context[-1] = 0
    inputs = np.concatenate([np.roll(context, 1, axis=0), windows], axis=1)

    h = np.zeros((1, 1, 128), dtype=np.float32)
    c = np.zeros((1, 1, 128), dtype=np.float32)
    batch_size = 10000
    outputs = []
    for start in range(0, len(inputs), batch_size):
        output, h, c = session.run(
            None, {"input": inputs[start:start + batch_size], "h": h, "c": c},
        )
        outputs.append(output)
    return np.concatenate(outputs, axis=0)


def _silero_speech_timestamps(audio, asset_path, options, *, sampling_rate, np, onnxruntime):
    window_size = 512
    threshold = options["threshold"]
    neg_threshold = options["neg_threshold"]
    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)
    min_speech_samples = sampling_rate * options["min_speech_duration_ms"] / 1000
    pad_samples = sampling_rate * options["speech_pad_ms"] / 1000
    max_speech_samples = sampling_rate * options["max_speech_duration_s"] - window_size - 2 * pad_samples
    min_silence_samples = sampling_rate * options["min_silence_duration_ms"] / 1000
    min_silence_at_max_speech = sampling_rate * 98 / 1000

    probabilities = _silero_speech_probabilities(
        audio, asset_path, window_size, np=np, onnxruntime=onnxruntime,
    )
    speeches = []
    current_speech = {}
    triggered = False
    pending_end = 0
    previous_end = next_start = 0

    for index, probability in enumerate(probabilities):
        sample = index * window_size
        if probability >= threshold and pending_end:
            pending_end = 0
            if next_start < previous_end:
                next_start = sample

        if probability >= threshold and not triggered:
            triggered = True
            current_speech["start"] = sample
            continue

        if triggered and sample - current_speech["start"] > max_speech_samples:
            if previous_end:
                current_speech["end"] = previous_end
                speeches.append(current_speech)
                current_speech = {}
                if next_start < previous_end:
                    triggered = False
                else:
                    current_speech["start"] = next_start
                previous_end = next_start = pending_end = 0
            else:
                current_speech["end"] = sample
                speeches.append(current_speech)
                current_speech = {}
                previous_end = next_start = pending_end = 0
                triggered = False
                continue

        if probability < neg_threshold and triggered:
            if not pending_end:
                pending_end = sample
            silence_samples = sample - pending_end
            if silence_samples > min_silence_at_max_speech:
                previous_end = pending_end
            if silence_samples < min_silence_samples:
                continue
            current_speech["end"] = pending_end
            if pending_end - current_speech["start"] > min_speech_samples:
                speeches.append(current_speech)
            current_speech = {}
            previous_end = next_start = pending_end = 0
            triggered = False

    if current_speech and len(audio) - current_speech["start"] > min_speech_samples:
        current_speech["end"] = len(audio)
        speeches.append(current_speech)

    for index, speech in enumerate(speeches):
        if index == 0:
            speech["start"] = int(max(0, speech["start"] - pad_samples))
        if index == len(speeches) - 1:
            speech["end"] = int(min(len(audio), speech["end"] + pad_samples))
            continue
        next_speech = speeches[index + 1]
        silence_samples = next_speech["start"] - speech["end"]
        if silence_samples < 2 * pad_samples:
            speech["end"] += int(silence_samples // 2)
            next_speech["start"] = int(max(0, next_speech["start"] - silence_samples // 2))
        else:
            speech["end"] = int(min(len(audio), speech["end"] + pad_samples))
            next_speech["start"] = int(max(0, next_speech["start"] - pad_samples))

    return speeches


def compute_sound_map(media_path, *, map_input_identity=None, diagnostics=None):
    import numpy as np
    print("sound-map stage=numpy_done", file=sys.stderr, flush=True)

    import onnxruntime
    print("sound-map stage=onnx_done", file=sys.stderr, flush=True)

    from backend.core.extractor import probe_audio_track_identity

    if diagnostics is not None and not isinstance(diagnostics, dict):
        raise ValueError("声音地图诊断容器无效")
    started = time.monotonic()
    media_path = Path(media_path)
    asset_path = bundled_vad_asset_path()
    if map_input_identity is None:
        track_identity = probe_audio_track_identity(media_path)
        identity = build_map_input_identity(media_path, track_identity, asset_path)
    else:
        identity = validate_map_input_identity(map_input_identity)
    decode_started = time.monotonic()
    audio = np.frombuffer(_decode_ffmpeg_pcm(media_path), dtype="<i2").astype(np.float32)
    audio /= 32768.0
    decode_seconds = time.monotonic() - decode_started
    print("sound-map stage=decode_done", file=sys.stderr, flush=True)
    vad_started = time.monotonic()
    raw_intervals = _silero_speech_timestamps(
        audio, asset_path, VAD_OPTIONS,
        sampling_rate=MAP_SAMPLING_RATE, np=np, onnxruntime=onnxruntime,
    )
    vad_seconds = time.monotonic() - vad_started
    print("sound-map stage=vad_done", file=sys.stderr, flush=True)
    intervals = [
        {
            "start_sample": int(interval["start"]),
            "end_sample": int(interval["end"]),
        }
        for interval in raw_intervals
    ]
    record = make_map_record(
        identity,
        intervals,
        total_samples=len(audio),
    )
    if diagnostics is not None:
        diagnostics.update({
            "decode_seconds": decode_seconds,
            "vad_seconds": vad_seconds,
            "total_seconds": time.monotonic() - started,
            "peak_memory_bytes": _peak_memory_bytes(),
        })
        validate_sound_map_diagnostics(diagnostics)
    return record


@dataclass(frozen=True)
class SoundHint:
    word_index: int
    gap: str
    voiced_total: str


@dataclass(frozen=True)
class SoundHintResult:
    hints: tuple[SoundHint, ...]
    conflicts: tuple[SoundHint, ...]


def _decimal(value) -> Decimal:
    return Decimal(str(value))


def _three_decimals(value: Decimal) -> str:
    return format(value.quantize(_MILLISECOND, rounding=ROUND_HALF_UP), ".3f")


def _merge_voice_intervals(intervals, sampling_rate: int):
    normalized = []
    for interval in intervals:
        start_sample = int(interval["start_sample"])
        end_sample = int(interval["end_sample"])
        if start_sample < 0 or end_sample < start_sample:
            raise ValueError("VAD 区间无效")
        normalized.append(
            (
                Decimal(start_sample) / sampling_rate,
                Decimal(end_sample) / sampling_rate,
            )
        )
    normalized.sort()
    merged = []
    for start, end in normalized:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def build_sound_hints(
    words, intervals, *, sampling_rate: int = MAP_SAMPLING_RATE
):
    """返回词间疑似停顿与时间冲突，不修改输入词流。"""
    voice_intervals = _merge_voice_intervals(intervals, sampling_rate)
    voice_starts = [start for start, _end in voice_intervals]
    voice_ends = [end for _start, end in voice_intervals]
    voice_prefix = [Decimal(0)]
    for start, end in voice_intervals:
        voice_prefix.append(voice_prefix[-1] + end - start)
    hints = []
    conflicts = []
    for word_index, (left, right) in enumerate(zip(words, words[1:])):
        gap_start = _decimal(left["end"])
        gap_end = _decimal(right["start"])
        gap = gap_end - gap_start
        if gap < _GAP_MINIMUM:
            continue
        first = bisect.bisect_right(voice_ends, gap_start)
        after_last = bisect.bisect_left(voice_starts, gap_end)
        if first >= after_last:
            voiced_total = Decimal(0)
        else:
            voiced_total = voice_prefix[after_last] - voice_prefix[first]
            voiced_total -= max(Decimal(0), gap_start - voice_starts[first])
            voiced_total -= max(
                Decimal(0), voice_ends[after_last - 1] - gap_end
            )
        voiced_text = _three_decimals(voiced_total)
        evidence = SoundHint(
            word_index=word_index,
            gap=_three_decimals(gap),
            voiced_total=voiced_text,
        )
        if Decimal(voiced_text) >= _VOICE_CANCEL_THRESHOLD:
            conflicts.append(evidence)
        else:
            hints.append(evidence)
    return SoundHintResult(hints=tuple(hints), conflicts=tuple(conflicts))


def build_hint_fingerprint(
    map_input_identity,
    map_status: str,
    primary_engine: str,
    hints,
) -> str:
    if map_status not in {"ok", "unavailable"}:
        raise ValueError("地图状态无效")
    normalized_hints = []
    for hint in hints or ():
        if (
            type(getattr(hint, "word_index", None)) is not int
            or not isinstance(getattr(hint, "gap", None), str)
        ):
            raise ValueError("声音提示无效")
        normalized_hints.append(
            {
                "word_index": hint.word_index,
                "gap": hint.gap,
            }
        )
    payload = {
        "map_input_identity": map_input_identity,
        "map_status": map_status,
        "primary_engine": str(primary_engine),
        "hints": normalized_hints,
        "voice_cancel_threshold": format(_VOICE_CANCEL_THRESHOLD, ".3f"),
        "hint_format_version": HINT_FORMAT_VERSION,
        "hint_rule_version": HINT_RULE_VERSION,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _watch_parent_pipe():
    try:
        stream = getattr(sys.stdin, "buffer", sys.stdin)
        stream.read(1)
    except Exception:
        pass
    with _ffmpeg_lock:
        try:
            for process in _active_ffmpeg:
                process.kill()
                process.wait()
        finally:
            os._exit(72)


def stop_sound_map_process(process):
    """先让看门狗回收 FFmpeg，子进程若无响应则强制结束。"""
    process.stdin.close()
    try:
        return process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        from backend.worker_manager import _kill_worker

        _kill_worker(process, stop_download_children=True)
        return process.wait()


def _run_cli(request_path, result_path) -> int:
    print("sound-map stage=cli_start", file=sys.stderr, flush=True)
    from backend.core.safe_archive import read_json_archive, write_json_archive

    request_path = Path(request_path)
    result_path = Path(result_path)
    try:
        if request_path.parent.resolve() != result_path.parent.resolve():
            return 2
        if request_path.is_symlink() or result_path.is_symlink():
            return 2
        request = read_json_archive(request_path, max_bytes=64 * 1024)
        if (
            not isinstance(request, dict)
            or set(request) != {"version", "media_path", "map_input_identity"}
            or request["version"] != 1
            or not isinstance(request["media_path"], str)
        ):
            return 2
        identity = validate_map_input_identity(request["map_input_identity"])
        watchdog = threading.Thread(target=_watch_parent_pipe, daemon=True)
        watchdog.start()
        diagnostics = {}
        record = compute_sound_map(
            request["media_path"],
            map_input_identity=identity,
            diagnostics=diagnostics,
        )
        result = {
            "version": 1,
            "map_record": record,
            "diagnostics": validate_sound_map_diagnostics(diagnostics),
        }
        return 0 if write_json_archive(
            result_path, result, chmod=0o600, allow_nan=False
        ) else 3
    except Exception as exc:
        print(f"sound-map error={type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 4


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--request", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args(argv)
    return _run_cli(args.request, args.result)


if __name__ == "__main__":
    os._exit(main())
