"""第 20 次内测 15–19。真实入口与合成 PCM，模型和 Windows 显卡由本地替身提供。"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import wave
import weakref
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from backend import desktop_entry as entry, transcriber_v2 as tv
from backend.core import hardware_detector as hardware, qwen_asr_runner as qwen, whisper_runner as whisper


RATE = 16000


@pytest.fixture
def windows_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(entry, "is_frozen", lambda: True)
    monkeypatch.setattr(entry.importlib.metadata, "version", lambda _: "2.12.0+cpu")
    tag = entry.cuda_runtime_compat_tag("2.12.0+cpu")
    root = tmp_path / "cuda-runtime"
    packages = root / tag / "site-packages"
    (packages / "torch/lib").mkdir(parents=True)
    (packages / "torch/__init__.py").touch()
    dll = packages / "torch/lib/torch_cuda.dll"
    dll.write_bytes(b"original")
    manifest = packages.parent / "manifest.json"
    manifest.write_text(json.dumps(dict(schema_version=1, ready=True, compat_tag=tag)))
    bundle = tmp_path / "bundled"
    whisper_dll = bundle / hardware.WHISPER_CUDA_DIR / hardware.WHISPER_CUDA_DLLS[0]
    whisper_dll.parent.mkdir(parents=True)
    whisper_dll.touch()
    monkeypatch.setattr(entry, "bundle_root", lambda: bundle)
    monkeypatch.setattr(entry, "cuda_runtime_roots", lambda: (root,))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(entry, "_cuda_startup_result", {})
    monkeypatch.setattr(os, "getppid", os.getpid)
    devices = Mock(return_value=("0, GPU-1660, 555.1",))
    monkeypatch.setattr(hardware, "windows_cuda_device_identity", devices, raising=False)
    probe, mount = Mock(), Mock()
    monkeypatch.setattr(entry, "probe_cuda_runtime", probe)
    monkeypatch.setattr(entry, "_load_external_torch", mount)
    return NS(probe=probe, mount=mount, devices=devices, dll=dll, manifest=manifest,
              packages=packages, tag=tag, whisper_dll=whisper_dll, bundle=bundle)


@pytest.mark.parametrize("change", ["same", "gpu", "driver", "visible", "component", "manifest",
                                    "runtime_path", "whisper_dll", "uncertain", "read_error", "new_launch"])
def test_only_unchanged_gpu_environment_reuses_success_across_launches(windows_extension, monkeypatch, change):
    env = windows_extension
    assert entry._mount_windows_cuda_runtime()
    if change in {"gpu", "driver"}:
        env.devices.return_value = ("0, GPU-other, 555.1" if change == "gpu" else "0, GPU-1660, 556.0",)
    elif change == "visible":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    elif change == "component":
        env.dll.write_bytes(b"replaced component")
    elif change == "runtime_path":
        root = env.packages.parent.parent
        new_root = root.with_name("moved-runtime")
        shutil.copytree(root, new_root)
        env.packages = new_root / env.tag / "site-packages"
        monkeypatch.setattr(entry, "cuda_runtime_roots", lambda: (new_root,))
    elif change == "whisper_dll":
        env.whisper_dll.write_bytes(b"updated runtime")
    elif change == "manifest":
        data = json.loads(env.manifest.read_text())
        env.manifest.write_text(json.dumps({**data, "files": ["torch/lib/torch_cuda.dll"]}))
    elif change == "uncertain":
        env.devices.return_value = None
    elif change == "read_error":
        env.devices.side_effect = OSError("读取设备列表失败")
    assert entry._mount_windows_cuda_runtime(early=change != "new_launch")
    assert env.probe.call_count == (1 if change in {"same", "new_launch"} else 2)
    if change == "new_launch":
        env.mount.assert_not_called()
    else:
        env.mount.assert_called_once_with(env.packages, env.tag, probe=False)


def test_worker_rechecks_on_actual_load_error_and_falls_back_to_cpu(windows_extension):
    env = windows_extension
    assert entry._mount_windows_cuda_runtime()
    env.mount.side_effect = OSError("DLL 无法加载")
    env.probe.side_effect = RuntimeError("试算失败")
    assert not entry._mount_windows_cuda_runtime(early=True)
    assert env.probe.call_count == 2 and env.mount.call_count == 1
    assert entry._cuda_startup_result["status"] == "probe_failed"
    env.probe.side_effect = None
    env.mount.side_effect = None
    assert entry._mount_windows_cuda_runtime(early=True)
    assert env.probe.call_count == 3


@pytest.mark.parametrize("retry_succeeds", [False, True])
def test_worker_retries_real_mount_only_after_new_probe(windows_extension, retry_succeeds):
    env = windows_extension
    assert entry._mount_windows_cuda_runtime()
    env.mount.side_effect = [OSError("加载中断"), None if retry_succeeds else OSError("加载仍失败")]
    assert entry._mount_windows_cuda_runtime(early=True) == retry_succeeds
    assert env.probe.call_count == 2 and env.mount.call_count == 2
    assert entry._cuda_startup_result["status"] == ("enabled" if retry_succeeds else "load_failed")


@pytest.mark.parametrize("output,identified", [("0, GPU-1660, 555.1", True), ("0, N/A, 555.1", False),
                                               ("0, GPU-1660, N/A", False), ("", False)])
def test_device_identity_uses_the_local_driver_tool(tmp_path, monkeypatch, output, identified):
    smi = tmp_path / "System32/nvidia-smi.exe"
    smi.parent.mkdir()
    smi.touch()
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    run = Mock(return_value=NS(returncode=0, stdout=output))
    monkeypatch.setattr(hardware.subprocess, "run", run)
    assert hardware.windows_cuda_device_identity() == ((output,) if identified else None)
    assert run.call_args.args[0] == [str(smi), "--query-gpu=index,uuid,driver_version", "--format=csv,noheader"]


def test_failed_startup_never_publishes_a_pass(windows_extension):
    env = windows_extension
    env.probe.side_effect = RuntimeError("试算失败")
    assert not entry._mount_windows_cuda_runtime()
    env.mount.assert_not_called()
    env.probe.side_effect = None
    assert entry._mount_windows_cuda_runtime(early=True)
    assert env.probe.call_count == 2 and env.mount.call_count == 1


def test_independent_workers_reuse_only_matching_disk_probe(windows_extension, monkeypatch):
    from backend import worker_manager

    env = windows_extension
    assert entry._mount_windows_cuda_runtime()
    monkeypatch.setattr(worker_manager, "check_ffmpeg", lambda: {})
    child = """
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
from backend import desktop_entry as entry
from backend.core import hardware_detector
root, gpu, bundle, parent_pid = sys.argv[1:]
calls = []
sys.platform = "win32"
os.getppid = lambda: int(parent_pid)
entry.is_frozen = lambda: True
entry.cuda_runtime_roots = lambda: (Path(root),)
entry.bundle_root = lambda: Path(bundle)
entry.importlib.metadata.version = lambda _: "2.12.0+cpu"
hardware_detector.windows_cuda_device_identity = lambda: (gpu,)
entry.probe_cuda_runtime = lambda: calls.append("probe")
entry._load_external_torch = lambda *a, **kw: calls.append("mount")
sys.modules["backend.worker"] = SimpleNamespace(main=lambda: calls.append("worker"))
entry.main(["--worker"])
print(json.dumps(calls))
"""
    for gpu, expect_probe in [("0, GPU-1660, 555.1", False)] * 2 + [("0, GPU-other, 555.1", True)]:
        proc = subprocess.run(
            [sys.executable, "-c", child, str(env.packages.parent.parent), gpu, str(env.bundle), str(os.getpid())],
            cwd=Path(entry.__file__).resolve().parents[1], env=worker_manager._worker_env("local-test"),
            capture_output=True, text=True, check=True, timeout=15)
        assert json.loads(proc.stdout) == (["probe"] if expect_probe else []) + ["mount", "worker"]
    env.probe.assert_called_once_with()


@pytest.mark.parametrize("choice,expected", [
    (" en ", "en"), ("zh", "zh"), ("ja", "ja"), ("fr", "fr"),
    (None, "de"), ("", "de"), ("auto", "de"),
])
def test_language_selection_reaches_router_with_truthful_evidence(monkeypatch, choice, expected):
    from backend.core import extractor

    monkeypatch.setattr(hardware, "detect_hardware", lambda: {"ram_gb": 16})
    duration = Mock(return_value=93)
    probe = Mock(return_value=whisper.resolve_language_decision(
        [whisper.LanguageSample(0, "de", {"de": 0.8})], backend="faster"))
    monkeypatch.setattr(extractor, "get_video_duration", duration)
    monkeypatch.setattr(tv, "sample_language_multipoint", probe)
    decisions = []

    class Routed(Exception):
        pass

    def observed(_path, decision, *_args):
        decisions.append(decision)
        raise Routed

    monkeypatch.setattr(tv, "_run_standard_language_router", observed)
    with pytest.raises(Routed):
        tv.transcribe("合成.wav", skip_vad=True, source_language=choice)
    decision, = decisions
    assert decision.language == expected and decision.locked
    assert tv.choose_standard_primary_engine(decision.language) == (
        "qwen" if expected in ("zh", "ja", "en") else "whisper")
    automatic = expected == "de"
    assert duration.call_count == probe.call_count == int(automatic)
    payload = decision.as_payload()
    assert payload["language_source"] == ("auto" if automatic else "manual")
    assert len(payload["samples"]) == payload["valid_count"] == payload["expected_count"] == int(automatic)
    assert whisper.LanguageDecision.from_payload(payload) == decision
    if automatic:
        del payload["language_source"]
        assert whisper.LanguageDecision.from_payload(payload) == decision


@pytest.mark.parametrize("seconds,parts", [(42, 1), (90, 1), (90 + 1 / RATE, 2),
                                          (193.6, 3), (269, 3), (600, 7)])
def test_balanced_sample_windows_are_contiguous(monkeypatch, seconds, parts):
    audio = np.zeros(round(seconds * RATE), np.float32)
    calls = []

    def split(window, rate, **kwargs):
        assert rate == RATE and kwargs == dict(max_chunk_sec=10.0, search_expand_sec=5.0, min_window_ms=100.0)
        assert np.shares_memory(window, audio) and len(window) == 15 * RATE
        center = math.ceil((len(calls) + 1) * (seconds / parts) * RATE)
        assert window.ctypes.data == audio.ctypes.data + (center - 10 * RATE) * audio.itemsize
        local = (6 if len(calls) % 2 == 0 else 13) * RATE + 7
        calls.append(center - 10 * RATE + local)
        return [(window[:local], 0), (window[local:], local / rate)]

    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", NS(split_audio_into_chunks=split))
    spans = qwen._balanced_sample_ranges(audio)
    cuts = [0, *calls, len(audio)]
    assert len(spans) == parts and spans == list(zip(cuts, cuts[1:]))
    assert all(start < end for start, end in spans)
    assert sum(b - a for a, b in spans) == len(audio)


@pytest.mark.parametrize("problem", ["missing", "outside"])
def test_balanced_windows_fall_back_to_the_center(monkeypatch, problem):
    audio = np.zeros(193 * RATE + 17, np.float32)
    library = None if problem == "missing" else NS(split_audio_into_chunks=lambda w, *a, **k: [(w[:13], 0)])
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", library)
    cuts = [0, math.ceil(len(audio) / 3), math.ceil(2 * len(audio) / 3), len(audio)]
    assert qwen._balanced_sample_ranges(audio) == list(zip(cuts, cuts[1:]))


def test_installed_qwen_splitter_finds_the_quiet_audio():
    pytest.importorskip("qwen_asr.inference.utils")
    audio = np.full(round(193.6 * RATE), 0.25, np.float32)
    quiet = []
    for i, shift in [(1, -2.5), (2, 3.3)]:
        start = round(i * len(audio) / 3 + shift * RATE)
        quiet.append((start, start + RATE // 3))
        audio[start:start + RATE // 3] = 0
    spans = qwen._balanced_sample_ranges(audio)
    assert len(spans) == 3
    assert all(lo <= cut < hi for (_, cut), (lo, hi) in zip(spans, quiet))


def test_installed_encoder_default_is_500():
    config = pytest.importorskip("qwen_asr.core.transformers_backend.configuration_qwen3_asr")
    assert config.Qwen3ASRAudioEncoderConfig().conv_chunksize == 500


def _pcm_file(path, seconds):
    with wave.open(str(path), "wb") as dest:
        dest.setparams((1, 2, RATE, 0, "NONE", ""))
        # 含正负采样值，可检查整片是否漏读或重复读取。
        data = np.arange(round(seconds * RATE), dtype=np.int16)
        dest.writeframes(data.astype("<i2", copy=False).tobytes())
    return str(path)


def test_local_aligner_matches_file_and_memory_inputs(tmp_path):
    from backend.core import qwen_aligner as fa

    if not fa.is_qwen_aligner_available():
        pytest.skip("本机未准备离线 0.6B 对齐模型")
    path = _pcm_file(tmp_path / "对齐.wav", 2)
    samples = qwen._read_audio_16k(path)
    segments = [tv.Segment(0, 0.25, 1.75, "Hello, world!")]
    aligner = fa.QwenAligner(device="cpu")
    try:
        assert aligner._model is not None
        from_file = fa.align_segments(aligner, path, segments, "en", preserve_punctuation=True)
        from_memory = fa.align_segments(aligner, (samples, RATE), segments, "en", preserve_punctuation=True)
        assert [word["word"].casefold() for word in from_memory] == ["hello,", "world!"]
        assert from_memory == from_file
    finally:
        aligner.close()


@pytest.mark.parametrize("mlx", [False, True])
def test_short_precise_keeps_original_whole_transcript_and_progress(tmp_path, monkeypatch, mlx):
    from backend import model_registry

    path = _pcm_file(tmp_path / "整段.wav", 90)
    raw_text = "First,  here!"
    seen, progress = [], []
    monkeypatch.setattr(qwen, "_USE_MLX", mlx)
    monkeypatch.setattr(qwen, "_USE_PYTORCH", not mlx)
    monkeypatch.setattr(model_registry, "resolve_model_path", lambda name: name)
    monkeypatch.setattr(qwen, "_release_recognizer_cache", lambda: None)
    monkeypatch.setattr(qwen, "torch_cuda_available", lambda: False)

    def hear(audio, **kwargs):
        samples, rate = audio
        assert len(samples) == rate * 90 and rate == RATE
        assert kwargs["language"] == "English"
        seen.append(kwargs)
        if mlx:
            return NS(text=raw_text, language="English", segments=[
                {"text": "First", "start": 0.2, "end": 0.5}, {"text": "here", "start": 0.6, "end": 0.9}])
        return [NS(text=raw_text)]

    constructor = Mock(return_value=NS(transcribe=hear))
    monkeypatch.setitem(sys.modules, "qwen_asr", NS(Qwen3ASRModel=NS(from_pretrained=constructor)))
    monkeypatch.setattr(qwen, "_mlx_transcribe", hear)
    result = qwen.run_qwen_asr(path, language="en", precise=True, cache_dir=str(tmp_path),
                               progress_callback=progress.append)
    assert result.complete and result.chunks[0]["text"] == raw_text
    assert len(seen) == 1 and progress == [
        {"phase": "recognizing_speech", "completed_segments": 0, "total_segments": 1},
        {"completed_segments": 1, "total_segments": 1}, {"phase": "organizing"}]
    assert json.loads((tmp_path / "qwen_raw.json").read_text())["full_text"] == raw_text
    if mlx:
        assert seen[0]["max_new_tokens"] == 4096 and result.alignment_audio is None
    else:
        constructor.assert_called_once_with("qwen_asr", max_new_tokens=4096)
        assert len(result.alignment_audio[0]) == 90 * RATE


def test_balanced_mlx_words_at_each_cut_keep_their_punctuation_and_offset(tmp_path, monkeypatch):
    path = _pcm_file(tmp_path / "分段.wav", 193.6)
    monkeypatch.setattr(qwen, "_USE_MLX", True)
    monkeypatch.setattr(qwen, "_load_qwen_model", lambda **kw: "local-asr")
    monkeypatch.setattr(qwen, "_managed_aligner_path", lambda: "local-fa")
    monkeypatch.setattr(qwen, "_release_recognizer_cache", lambda: None)
    monkeypatch.setattr(qwen, "_merge_one_seam", lambda *_: pytest.fail("删除了属于本段的词"))
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", None)

    def hear(audio, **kw):
        assert isinstance(audio[0], np.ndarray) and audio[1] == RATE and kw["max_new_tokens"] == 4096
        return NS(text="Yes, again!", segments=[dict(text="Yes", start=0, end=0),
                                               dict(text="again", start=0.2, end=0.5)])

    monkeypatch.setattr(qwen, "_mlx_transcribe", hear)
    result = qwen.run_qwen_asr(path, language="en", precise=True, cache_dir=str(tmp_path))
    assert result.complete and result.alignment_audio is None and len(result.chunks) == 3
    for chunk in result.chunks:
        start = chunk["t_start"]
        assert chunk["segments"] == [dict(text="Yes,", start=start, end=start),
                                     dict(text="again!", start=start + 0.2, end=start + 0.5)]
    diagnostic = json.loads((tmp_path / "qwen_raw.json").read_text())
    assert diagnostic["word_timestamps"] == [word for chunk in result.chunks for word in chunk["segments"]]


@pytest.mark.parametrize("tier,memory_gib", [("standard", 6), ("precise", 6), ("precise", 12)])
def test_real_wav_pipeline_reuses_samples_preserves_words_and_releases_models(
        tmp_path, monkeypatch, tier, memory_gib):
    from backend import model_registry
    from backend.core import qwen_aligner as fa, sensevoice_runner as sv

    path = _pcm_file(tmp_path / "输入.wav", 193.6)
    texts = ("First, here!", "Second, here?", "Third, here.")
    events, views, asr_loads, fa_loads = [], [], [], []
    on_main_thread = []
    # 只模拟应用的 Windows 分支；本机 libsndfile 仍要按本机 ABI 读取真实 WAV。
    for module in (tv, qwen, whisper):
        monkeypatch.setattr(module, "sys", NS(platform="win32"))
    monkeypatch.setattr(whisper, "choose_whisper_backend", lambda: "faster")
    monkeypatch.setattr(whisper, "_cuda_memory_bytes", lambda **kw: memory_gib * 1024**3)
    monkeypatch.setattr(hardware, "detect_hardware", lambda: {"ram_gb": 24})
    monkeypatch.setattr(model_registry, "resolve_model_path", lambda name: name)
    monkeypatch.setattr(qwen, "_USE_MLX", False)
    monkeypatch.setattr(qwen, "_USE_PYTORCH", True)
    monkeypatch.setattr(fa, "is_qwen_aligner_available", lambda: True)
    monkeypatch.setattr(sv, "is_sensevoice_available", lambda: True)
    monkeypatch.setattr(sv, "run_sensevoice", lambda *a, **kw: events.append("声音分类") or [])
    monkeypatch.setattr(tv, "release_whisper_model", lambda: None)
    monkeypatch.setattr(tv, "sample_language_multipoint", lambda *_: pytest.fail("手选时启动了自动判语"))
    monkeypatch.setattr(qwen, "_merge_one_seam", lambda *_: pytest.fail("不重叠的片段进入了去重"))
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=NS(is_available=lambda: True, empty_cache=lambda: None)))
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", NS(
        split_audio_into_chunks=lambda w, *a, **kw: [(w[:9 * RATE + 3], 0), (w[9 * RATE + 3:], 9)]))

    def hear_whisper(_path, *, language, **kwargs):
        assert language == "en"
        events.append("Whisper")
        w = NS(word="Reference.", start=0.1, end=0.7)
        return [whisper.WhisperSegment(0, 1, "Reference.", [w])], whisper.WhisperInfo("en", 1, 193.6)

    monkeypatch.setattr(tv, "transcribe_whisper", hear_whisper)
    audio_ref = []
    original_read = qwen._read_audio_16k

    def read(p):
        samples = original_read(p)
        assert len(samples) == round(193.6 * RATE) and samples.dtype == np.float32 and samples.ndim == 1
        assert samples[100] == 100 / 32768 and samples[32768] == -1
        audio_ref.append(weakref.ref(samples))
        return samples

    monkeypatch.setattr(qwen, "_read_audio_16k", read)
    monkeypatch.setitem(sys.modules, "librosa", NS(load=lambda *a, **kw: pytest.fail("重复整片解码")))

    class Engine:
        def __init__(self):
            self.model = NS(to=lambda _: None, device="cuda", thinker=NS(audio_tower=NS(conv_chunksize=500)))

        def transcribe(self, audio, *, language):
            on_main_thread.append(threading.current_thread() is threading.main_thread())
            samples, sr = audio
            assert sr == RATE and language == "English" and self.model.thinker.audio_tower.conv_chunksize == 500
            assert np.shares_memory(samples, audio_ref[0]())
            views.append((samples.ctypes.data, len(samples)))
            events.append("千问")
            return [NS(text=texts[len(views) - 1])]

        def align(self, *, audio, text, language):
            on_main_thread.append(threading.current_thread() is threading.main_thread())
            samples, sr = audio
            i = texts.index(text)
            assert sr == RATE and language == "English" and (samples.ctypes.data, len(samples)) == views[i]
            assert self.model.thinker.audio_tower.conv_chunksize == 500
            events.append("词对齐")
            return [NS(items=[NS(text=text.split(",")[0], start_time=0.25, end_time=0.5),
                              NS(text="here", start_time=0.6, end_time=0.9)])]

    def load(name, **options):
        engine = Engine()
        (asr_loads if name == "qwen_asr" else fa_loads).append((options, weakref.ref(engine)))
        if name == "qwen_fa":
            assert asr_loads[0][1]() is None
        return engine

    factory = NS(from_pretrained=load)
    monkeypatch.setitem(sys.modules, "qwen_asr", NS(Qwen3ASRModel=factory, Qwen3ForcedAligner=factory))
    result = tv.transcribe(path, skip_vad=True, source_language="en", transcription_tier=tier,
                           cache_dir=str(tmp_path))
    assert result.receipt.actual_primary == "qwen" and result.receipt.source_text == " ".join(texts)
    assert result.receipt.language_decision.language_source == "manual"
    assert result.receipt.engine_received_language == (
        {"qwen": "en", "whisper": "en"} if tier == "precise" else {"qwen": "en"})
    assert result.receipt.reference_text == ("Reference." if tier == "precise" else "")
    assert events.count("千问") == events.count("词对齐") == len(texts)
    assert on_main_thread == [memory_gib == 6] * (2 * len(texts))
    assert events.count("声音分类") == 1 and events.count("Whisper") == int(tier == "precise")
    if tier == "precise" and memory_gib == 6:
        assert events.index("Whisper") < events.index("千问") and events.index("声音分类") > events.index("千问")
    assert [o for o, _ in asr_loads] == [{"max_new_tokens": 4096, "dtype": "float16"}]
    assert [o for o, _ in fa_loads] == [{"dtype": "float16"}]
    assert fa_loads[0][1]() is None and len(audio_ref) == 1 and audio_ref[0]() is None
    words = result.receipt.source_words
    assert [w["text"] for w in words] == [word for line in texts for word in line.split()]
    for i, (address, length) in enumerate(views):
        offset = (address - views[0][0]) / (4 * RATE)
        assert words[2 * i]["start"] == pytest.approx(offset + 0.25, abs=0.00051)
        if i:
            assert address == views[i - 1][0] + 4 * views[i - 1][1]
    assert sum(length for _, length in views) == round(193.6 * RATE)


def test_balanced_checkpoint_resumes_only_the_same_plan_mode_and_language(tmp_path, monkeypatch):
    path = _pcm_file(tmp_path / "素材.wav", 193.6)
    loads, calls = [], []
    broken = True
    cut = 9 * RATE

    def recognize(samples, *, language):
        calls.append((len(samples[0]), language))
        if broken and len(calls) == 2:
            raise RuntimeError("中段中断")
        return [NS(text="A complete sentence!")]

    def load(**kwargs):
        loads.append(kwargs)
        return NS(transcribe=recognize)

    monkeypatch.setattr(qwen, "_USE_MLX", False)
    monkeypatch.setattr(qwen, "_USE_PYTORCH", True)
    monkeypatch.setattr(qwen, "_load_qwen_model", load)
    monkeypatch.setattr(qwen, "_release_recognizer_cache", lambda: None)
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", NS(
        split_audio_into_chunks=lambda w, *a, **kw: [(w[:cut], 0), (w[cut:], cut / RATE)]))

    # 旧断点即使可读、已完成且碰巧切点完全一致，也不能冒充新输出。
    ranges = qwen._balanced_sample_ranges(np.empty(round(193.6 * RATE), np.float32))
    times = [(a / RATE, b / RATE) for a, b in ranges]
    rows = [dict(text="old", raw_text="old", segments=[], raw_segments=[], t_start=a, t_end=b) for a, b in times]
    old_tag = hashlib.sha256(json.dumps(["en", "pytorch-unpadded"]).encode()).hexdigest()[:16]
    legacy = {name: json.dumps(dict(time_chunks=times, results=rows, done_idx=len(rows))).encode()
              for name in ("qwen_chunks.json", "qwen_external_fa_v1.json", f"qwen_precise_v1_{old_tag}.json")}
    legacy["transcript.json"] = b'{"version":2}'
    for name, data in legacy.items():
        (tmp_path / name).write_bytes(data)

    def run(lang, precise):
        return qwen.run_qwen_asr(path, language=lang, precise=precise, cache_dir=str(tmp_path))

    with pytest.raises(qwen.ChunkTranscriptionError, match="第 2 段"):
        run("en", True)
    broken = False
    assert run("en", True).complete and len(calls) == 4
    assert run("en", True).complete and len(calls) == 4 and len(loads) == 2
    assert run("ja", True).complete and len(calls) == 7
    assert run("en", False).complete and len(calls) == 10
    cut += 1
    assert run("en", True).complete and len(calls) == 13
    assert all((tmp_path / name).read_bytes() == data for name, data in legacy.items())
