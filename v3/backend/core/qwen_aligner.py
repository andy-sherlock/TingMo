"""Qwen3-ForcedAligner — word-level timestamp alignment.

Loads the ForcedAligner model via the official qwen-asr package. The local
model path is resolved through the model registry (C3.5 ㉖) — no hardcoded
repo name, no silent network download at task time.
Input: audio file + text → Output: per-word start/end timestamps.

Model time-sharing: call close() to release model after use.
"""
import gc
import logging

from backend.core.hardware_detector import torch_cuda_available
from backend.core.stage_timing import measure
from backend.core.whisper_runner import empty_cuda_cache

_log = logging.getLogger("qwen_aligner")

# Detect qwen-asr package availability at import time
try:
    import qwen_asr  # noqa: F401
    _has_qwen_asr_package = True
except Exception:
    _has_qwen_asr_package = False


class QwenAligner:
    """Wrapper around Qwen3-ForcedAligner for word-level alignment.

    Uses the official qwen-asr Qwen3ForcedAligner API.

    Usage:
        aligner = QwenAligner()
        words = aligner.align("audio.wav", "你好世界", language="zh")
        aligner.close()  # Release model memory
    """

    def __init__(self, model_id: str | None = None,
                 device: str | None = None):
        """Load the ForcedAligner model via the official API.

        Args:
            model_id: local model dir (tests may inject); None resolves
                via the model registry (managed dir → legacy cache).
            device: "cuda", "mps", "cpu", or None (auto-detect).
        """
        self._model_id = model_id
        self._model = None
        self._closed = False

        try:
            with measure("aligner.import"):
                import torch

            if model_id is None:
                with measure("aligner.resolve"):
                    from backend.model_registry import resolve_model_path
                    model_id = resolve_model_path("qwen_fa")
                self._model_id = model_id

            if device is None:
                if torch_cuda_available():
                    device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"

            try:
                self._load_on_device(device)
            except Exception as exc:
                if not device.startswith("cuda"):
                    raise
                _log.warning("Qwen3-ForcedAligner CUDA 加载失败，改用 CPU：%s", str(exc))
            if self._model is None:
                with measure("aligner.release", device=device):
                    gc.collect()
                    empty_cuda_cache()
                self._load_on_device("cpu")
            _log.info("Qwen3-ForcedAligner 加载完成")
        except ImportError as e:
            _log.warning("Qwen3-ForcedAligner 不可用: %s", e)
            self._model = None
        except Exception as e:
            _log.warning("Qwen3-ForcedAligner 加载失败: %s", e)
            self._model = None

    def _load_on_device(self, device):
        with measure("aligner.prepare", device=device):
            from qwen_asr import Qwen3ForcedAligner
            from backend.core.qwen_asr_runner import _prefer_cuda_float16
            options = {"dtype": "float16"} if _prefer_cuda_float16(device) else {}
        _log.info("加载 Qwen3-ForcedAligner: %s (device=%s, dtype=%s)",
                  self._model_id, device, options.get("dtype", "默认"))
        with measure("aligner.read_build", device=device):
            model = Qwen3ForcedAligner.from_pretrained(self._model_id, **options)
        with measure("aligner.place", device=device):
            model.model.to(device)
        model.device = model.model.device
        self._model = model
        self._device = device
        self._calls = 0

    def _infer(self, kwargs):
        self._calls += 1
        with measure("aligner.infer", device=self._device, call=self._calls):
            return self._model.align(**kwargs)

    def align(self, audio_path: str | tuple, text: str, language: str = "zh") -> list[dict]:
        """Align text to audio, returning per-word timestamps.

        Uses the official Qwen3ForcedAligner.align() API — no hand-written
        forward pass, no silent fallback to fabricated timestamps.

        Args:
            audio_path: WAV 路径或官方接口支持的 (单声道波形, 采样率)。
            text: Text to align (Chinese or other supported language).
            language: Language code (zh/en/ja/ko/de/fr/es/it/pt/ru).

        Returns:
            List of {"word": str, "start": float, "end": float} dicts.

        Raises:
            RuntimeError: If aligner has been closed.
            ValueError: If model failed to load or text is empty.
        """
        if self._closed:
            raise RuntimeError("QwenAligner has been closed")
        if self._model is None:
            raise ValueError("Qwen3-ForcedAligner model not loaded")
        if not text or not text.strip():
            return []

        _log.info("对齐中: text_len=%d lang=%s", len(text), language)

        lang_name = _map_language(language)

        # Use the official API — no hand-written forward pass, no silent fallback
        kwargs = {"audio": audio_path, "text": text, "language": lang_name}
        try:
            align_results = self._infer(kwargs)
        except Exception as exc:
            if not self._device.startswith("cuda"):
                raise
            _log.warning("Qwen3-ForcedAligner CUDA 对齐失败，改用 CPU 重试：%s", str(exc))
            self._model = None
        if self._model is None:
            with measure("aligner.release", device=self._device):
                gc.collect()
                empty_cuda_cache()
            self._load_on_device("cpu")
            align_results = self._infer(kwargs)

        # Convert ForcedAlignResult → our dict format
        result = []
        for align_result in align_results:
            for item in align_result.items:
                result.append({
                    "word": item.text,
                    "start": round(item.start_time, 3),
                    "end": round(item.end_time, 3),
                    "_quality": "official",
                })

        _log.info("对齐完成: %d 词, 首词 %.3fs-%.3fs",
                  len(result),
                  result[0]["start"] if result else 0.0,
                  result[-1]["end"] if result else 0.0)
        return result

    def close(self):
        """Release the model from memory. Idempotent."""
        if not self._closed and self._model is not None:
            with measure("aligner.release", device=getattr(self, "_device", "")):
                self._model = None
                gc.collect()
                empty_cuda_cache()
            _log.info("Qwen3-ForcedAligner 模型已释放")
        self._closed = True


_LANG_MAP = {
    "zh": "Chinese", "en": "English", "ja": "Japanese",
    "ko": "Korean", "de": "German", "fr": "French",
    "es": "Spanish", "it": "Italian", "pt": "Portuguese",
    "ru": "Russian",
}


def _map_language(lang: str) -> str:
    """Map short language code to Qwen3-FA language name."""
    return _LANG_MAP.get(lang, lang)


def is_qwen_aligner_available() -> bool:
    """Check if Qwen3-ForcedAligner can be loaded (packages + local weights).

    C3.5 (㉖): weight presence is judged by the model registry (managed dir
    structural check, legacy cache fallback) instead of a hardcoded repo name.
    """
    if not _has_qwen_asr_package:
        return False
    try:
        import torch  # noqa: F401
        from backend.model_registry import is_model_resolvable
        return is_model_resolvable("qwen_fa")
    except ImportError:
        return False


def _align_file_chunk(aligner, chunk, sr, text, language, index):
    """路径调用方沿用分段 WAV；有听写缓冲时无需经过这里。"""
    import os
    import tempfile
    import soundfile as sf

    with measure("aligner.tempfile", call=index):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            chunk_path = f.name
    try:
        with measure("aligner.write", call=index):
            sf.write(chunk_path, chunk, sr)
        return aligner.align(chunk_path, text, language=language)
    finally:
        os.unlink(chunk_path)


def align_segments(aligner: "QwenAligner", audio_path: str | tuple,
                   segments: list, language: str = "zh", *, preserve_punctuation=False) -> list[dict]:
    """Align text to audio in sentence-level chunks.

    Each Whisper segment (~5 seconds) is aligned individually to avoid
    the O(n²) attention-matrix memory explosion in the official API.
    Results from all segments are concatenated.

    Args:
        aligner: A loaded QwenAligner instance.
        audio_path: 完整 WAV 路径或听写阶段返回的 (16 kHz 波形, 采样率)。
        segments: List of Segment objects with .start, .end, .text attributes.
        language: Language code (zh/en/ja/...).

    Returns:
        Flat list of {"word", "start", "end", "_quality"} dicts.
    """
    shared_audio = isinstance(audio_path, tuple)
    if shared_audio:
        audio, sr = audio_path
    else:
        with measure("aligner.audio_imports"):
            import librosa
        with measure("aligner.audio_read"):
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)

    all_results = []
    sample_index = round if shared_audio else int
    for index, seg in enumerate(segments, 1):
        txt = (getattr(seg, "text", "") or "").strip()
        if not txt:
            continue

        t_start = max(0.0, getattr(seg, "start", 0.0))
        t_end = getattr(seg, "end", t_start + 0.5)
        if not shared_audio:
            t_end = max(t_start + 0.1, t_end)

        with measure("aligner.slice", call=index):
            start_sample = sample_index(t_start * sr)
            end_sample = min(len(audio), sample_index(t_end * sr))
            chunk = audio[start_sample:end_sample]

        if not len(chunk) or (not shared_audio and len(chunk) < int(sr * 0.1)):
            continue

        if shared_audio:
            result = aligner.align((chunk, sr), txt, language=language)
        else:
            result = _align_file_chunk(aligner, chunk, sr, txt, language, index)
        if preserve_punctuation:
            from backend.core.qwen_asr_runner import attach_full_text_punctuation_checked

            _, result = attach_full_text_punctuation_checked(
                txt, [{**word, "text": word["word"]} for word in result])
            for word in result:
                word["word"] = word.pop("text")
        offset = start_sample / sr if shared_audio else t_start
        for w in result:
            w["start"] = round(w["start"] + offset, 3)
            w["end"] = round(w["end"] + offset, 3)
        all_results.extend(result)

    _log.info("分段对齐完成: %d 段 → %d 词", len(segments), len(all_results))
    return all_results


def apply_aligner_timestamps(segments: list, aligned_words: list[dict]) -> list:
    """Apply Qwen3-FA word-level timestamps to transcribed segments.

    Matches aligned words against segments by time range, then updates
    seg.start and seg.end with precise word-level timestamps.

    Args:
        segments: List of Segment objects.
        aligned_words: Flat list of aligned word dicts from QwenAligner.align().

    Returns:
        The same segments list with start/end updated (mutated in place).

    Fallback: If aligned_words is empty or None, segments are returned unchanged.
    """
    if not aligned_words:
        return segments

    total_words = len(aligned_words)
    if total_words == 0:
        return segments

    # Match words to segments by time range — no word counting, no drift.
    unmatched = 0
    for seg in segments:
        seg_original_start = getattr(seg, 'start', 0.0) or 0.0
        seg_original_end = getattr(seg, 'end', seg_original_start + 0.5) or 0.0

        # Collect all aligned words whose timestamps fall within this segment
        seg_words = [
            w for w in aligned_words
            if seg_original_start <= w.get("start", 0) < seg_original_end
        ]

        if seg_words:
            seg.start = seg_words[0]["start"]
            seg.end = seg_words[-1]["end"]
        else:
            unmatched += 1

    if unmatched:
        _log.warning("P213: %d/%d 段未匹配到对齐词，保留原始时间戳", unmatched, len(segments))

    return segments
