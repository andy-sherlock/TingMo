"""SenseVoice audio event classifier.

Runs SenseVoice (funasr) on full audio with its own sentence-level segmentation.
Returns raw sound-event segments — each with text, tags, and timestamps.
Transcription uses these events to build its sound map and annotate speech intervals.

For long audio (> 20 min) the model is run on ~5-minute chunks whose boundaries
align with Whisper segments so each chunk starts/ends on a natural sentence break.
"""
import gc
import logging
import os
import re
import tempfile
import time
import traceback

from backend.core.hardware_detector import torch_cuda_available
from backend.core.stage_timing import measure
from backend.core.whisper_runner import empty_cuda_cache

_log = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<\|(\w+)\|>")

# Chunking constants (mirrors qwen_asr_runner)
_LONG_AUDIO_THRESHOLD_S = 1200  # 20 minutes


def is_sensevoice_available() -> bool:
    try:
        with measure("sensevoice.import"):
            import funasr  # noqa: F401
        return True
    except ImportError:
        return False


def extract_tags(text: str) -> dict:
    tags = _TAG_RE.findall(text)
    language = tags[0] if len(tags) > 0 else "unknown"
    emotion = tags[1] if len(tags) > 1 else "NEUTRAL"
    event = tags[2] if len(tags) > 2 else "Speech"
    clean_text = _TAG_RE.sub("", text).strip()
    return {"language": language, "emotion": emotion, "event": event, "clean_text": clean_text}


# ═══════════════════════════════════════════════════════════════════
# Chunked SenseVoice (internal)
# ═══════════════════════════════════════════════════════════════════

def _run_sensevoice_chunked(audio_path: str, device: str,
                            segments: list,
                            run_stats: dict | None = None) -> list[dict] | None:
    """Chunked SenseVoice for long audio.

    Uses the same chunking strategy as Qwen3-ASR: batches Whisper segments
    into ~5-minute groups, extracts each chunk's audio, and runs SenseVoice
    independently.  Timestamps are offset by each chunk's start time.
    """
    from backend.core.qwen_asr_runner import _chunk_segments, _extract_audio_chunk

    chunks = _chunk_segments(segments)
    _log.info("SenseVoice 分段处理: %d chunks (%d segments)",
              len(chunks), len(segments))

    # G11-B：先记「原本打算跑几块」——跑到一半崩了也要留下这个事实。
    if run_stats is not None:
        run_stats.update({"mode": "chunked", "planned": len(chunks),
                          "ok": 0, "failed": 0, "failed_ranges": []})

    model = _sensevoice_model_for_device(device)
    if model is None:
        # G11-B 第二轮：模型都没加载起来，计划的块**一块都没跑**。
        # 留下 planned=7/ok=0/failed=0 这笔账是不成立的——那读起来像
        # 「跑了但既没成功也没失败」。计划过的块必须有着落。
        if run_stats is not None:
            run_stats["failed"] = len(chunks)
            run_stats["failed_ranges"] = [
                [round(float(t_start), 3), round(float(t_end), 3)]
                for _s, _e, t_start, t_end in chunks]
        return None

    all_events = []

    for idx, (_seg_start, _seg_end, t_start, t_end) in enumerate(chunks):
        fd, chunk_path = tempfile.mkstemp(
            suffix=".wav", prefix=f"sv_chunk_{idx}_")
        os.close(fd)
        try:
            _extract_audio_chunk(audio_path, t_start, t_end, chunk_path)

            res = model.generate(
                input=chunk_path,
                cache={},
                language="auto",
                use_itn=True,
                batch_size_s=60,
                sentence_timestamp=True,
            )

            if res:
                for item in res:
                    raw_text = item.get("text", "")
                    parsed = extract_tags(raw_text)
                    timestamp = item.get("timestamp") or []
                    start_s = (timestamp[0][0] / 1000.0 + t_start
                               if timestamp else t_start)
                    end_s = (timestamp[-1][1] / 1000.0 + t_start
                             if timestamp else t_end)

                    all_events.append({
                        "text": parsed["clean_text"],
                        "tags": parsed,
                        "start_s": start_s,
                        "end_s": end_s,
                        "event": parsed["event"],
                    })

            # G11-B：**处理完成即算成功，与返回几个事件无关。**
            # 模型可能完整处理了一块音频却只返回很少（甚至零个）事件——
            # 只看事件数量分不清「处理失败」和「这一段本来就没有声音事件」。
            if run_stats is not None:
                run_stats["ok"] += 1
            _log.info("SenseVoice chunk %d/%d 完成 (%.1fs–%.1fs)",
                      idx + 1, len(chunks), t_start, t_end)
        except Exception:
            # 失败只记安全的事实：第几块、哪个时间范围。
            # 完整异常与本地路径留在 debug.log，不进正式收据。
            if run_stats is not None:
                run_stats["failed"] += 1
                run_stats["failed_ranges"].append(
                    [round(float(t_start), 3), round(float(t_end), 3)])
            _log.warning("SenseVoice chunk %d/%d 失败",
                         idx + 1, len(chunks), exc_info=True)
        finally:
            try:
                os.unlink(chunk_path)
            except OSError:
                pass

    with measure("sensevoice.release"):
        del model
        gc.collect()
        if device.startswith("cuda"):
            empty_cuda_cache()
    _log.info("SenseVoice 模型已释放")

    tag_counts = {}
    for ev in all_events:
        tag_counts[ev["event"]] = tag_counts.get(ev["event"], 0) + 1
    _log.info("SenseVoice 分段处理完成, 标签分布: %s", tag_counts)

    return all_events


# ═══════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════

def _load_sensevoice_model(device: str):
    """加载 SenseVoice 模型；import 失败、模型未就绪或加载失败返回 None。

    C3.5 (㉖): 本地路径由模型注册表解析（自管目录 → 旧缓存只读回退），
    两边都没有 → 返回 None 跳过，绝不在任务运行时静默联网下载。
    """
    try:
        with measure("sensevoice.prepare"):
            from funasr import AutoModel
    except ImportError:
        _log.warning("SenseVoice 未安装 (funasr import failed)")
        return None

    try:
        with measure("sensevoice.resolve"):
            from backend.model_registry import resolve_model_path
            model_path = resolve_model_path("sensevoice")
    except Exception:
        _log.warning("SenseVoice 模型未就绪，请先执行一键准备", exc_info=True)
        return None

    _log.info("加载 SenseVoice 模型 (device=%s) ...", device)
    t0 = time.time()
    try:
        # FunASR 在一个构造函数内读取、建立并放置模型。
        with measure("sensevoice.read_build_place", device=device):
            model = AutoModel(
                model=model_path,
                trust_remote_code=True,
                device=device,
                disable_pbar=True,     # P238: 关闭 tqdm 进度条，避免 stderr BrokenPipe
            )
    except Exception:
        _log.warning("SenseVoice 模型加载失败：%s", traceback.format_exc())
        return None

    load_time = time.time() - t0
    _log.info("SenseVoice 模型加载完成 (%.1fs)", load_time)
    return model


class _SenseVoiceCudaFallback:
    def __init__(self, model, *, cuda=True):
        self._model = model
        self._cuda = cuda
        self._calls = 0

    def _generate(self, kwargs):
        self._calls += 1
        with measure("sensevoice.infer", device="cuda" if self._cuda else "cpu", call=self._calls):
            return self._model.generate(**kwargs)

    def generate(self, **kwargs):
        if self._model is None:
            raise RuntimeError("SenseVoice CPU 重试模型未能加载")
        try:
            return self._generate(kwargs)
        except Exception as exc:
            if not self._cuda:
                raise
            _log.warning("SenseVoice CUDA 推理失败，改用 CPU 重试当前音频：%s", str(exc))
        self._cuda = False
        with measure("sensevoice.release", device="cuda"):
            self._model = None
            gc.collect()
            empty_cuda_cache()
        self._calls = 0
        self._model = _load_sensevoice_model("cpu")
        if self._model is None:
            raise RuntimeError("SenseVoice CPU 重试模型未能加载")
        kwargs["cache"] = {}
        return self._generate(kwargs)


def _sensevoice_model_for_device(device):
    model = _load_sensevoice_model(device)
    if device.startswith("cuda"):
        if model is not None:
            return _SenseVoiceCudaFallback(model)
        _log.warning("SenseVoice CUDA 模型加载失败，改用 CPU")
        with measure("sensevoice.release", device="cuda"):
            gc.collect()
            empty_cuda_cache()
        model = _load_sensevoice_model("cpu")
    return _SenseVoiceCudaFallback(model, cuda=False) if model is not None else None


def _sensevoice_generate(model, audio_path: str):
    """SenseVoice 推理；失败返回 None，成功返回原始 res。"""
    t1 = time.time()
    try:
        res = model.generate(
            input=audio_path,
            cache={},
            language="auto",
            use_itn=True,
            batch_size_s=60,
            sentence_timestamp=True,
        )
    except Exception:
        _log.warning("SenseVoice generate() 失败：%s", traceback.format_exc())
        return None

    proc_time = time.time() - t1
    n_items = len(res) if res else 0
    _log.info("SenseVoice 处理完成 (%.1fs), %d 个片段", proc_time, n_items)
    return res


def _parse_sensevoice_results(res) -> list[dict]:
    """把 SenseVoice 原始 res 解析为 event dict 列表，并打印标签分布。"""
    events = []
    for item in res:
        raw_text = item.get("text", "")
        parsed = extract_tags(raw_text)
        timestamp = item.get("timestamp") or []
        start_s = timestamp[0][0] / 1000.0 if timestamp else 0.0
        end_s = timestamp[-1][1] / 1000.0 if timestamp else 0.0

        events.append({
            "text": parsed["clean_text"],
            "tags": parsed,
            "start_s": start_s,
            "end_s": end_s,
            "event": parsed["event"],
        })

    tag_counts = {}
    for ev in events:
        tag_counts[ev["event"]] = tag_counts.get(ev["event"], 0) + 1
    _log.info("SenseVoice 标签分布: %s", tag_counts)

    return events


def run_sensevoice(audio_path: str, device: str | None = None,
                   segments: list = None,
                   run_stats: dict | None = None) -> list[dict] | None:
    """Run SenseVoice on audio and return raw sound-event segments.

    Each returned dict: {text, tags: {language, emotion, event, clean_text},
                         start_s, end_s, event}

    Args:
        audio_path: path to audio file.
        device: "cpu", "cuda", or None to prefer available CUDA.
        segments: optional Whisper segments for chunking; if provided and
                  total duration > 20 min, chunked mode is used.

    Returns None on failure so callers can distinguish "no speech events"
    from "model failed".
    """
    if device is None:
        device = "cuda" if torch_cuda_available() else "cpu"

    # ── Chunked path ──
    if segments:
        total_duration = segments[-1].end
        if total_duration > _LONG_AUDIO_THRESHOLD_S:
            _log.info("SenseVoice 音频 %.0fs > 20min，启用分段处理",
                      total_duration)
            return _run_sensevoice_chunked(
                audio_path, device, segments, run_stats=run_stats)

    # ── Direct path ──
    # 短音频不分块，整段一次处理——同样记下事实，免得「没有 run 字段」
    # 被误读成「没跑过」。
    if run_stats is not None:
        run_stats.update({"mode": "whole", "planned": 1,
                          "ok": 0, "failed": 0, "failed_ranges": []})
    def _whole_failed():
        # 整段这一「块」没跑成。记成 failed=1，范围留空——
        # 整段模式没有可指认的子区间，写死一个假区间会骗人。
        if run_stats is not None:
            run_stats["failed"] = 1

    model = _sensevoice_model_for_device(device)
    if model is None:
        _whole_failed()
        return None

    res = _sensevoice_generate(model, audio_path)

    with measure("sensevoice.release"):
        del model
        gc.collect()
        if device.startswith("cuda"):
            empty_cuda_cache()
    # 注：generate 失败（res is None）保持原行为——不打印"已释放"日志，直接返回 None。
    if res is None:
        _whole_failed()
        return None
    _log.info("SenseVoice 模型已释放")

    # G11-B：**处理完成即算成功，与返回几个事件无关。**
    # `res` 为空表示这段音频没有声音事件，不表示处理失败。
    if run_stats is not None:
        run_stats["ok"] = 1

    if not res:
        return []

    return _parse_sensevoice_results(res)
