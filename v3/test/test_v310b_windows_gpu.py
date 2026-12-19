"""Windows GPU 路由和验包的离线回归。"""
import json
import logging
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from backend import desktop_entry, env_check, model_registry
from backend.core import hardware_detector as hardware
from backend.core import whisper_runner as whisper


@pytest.fixture(autouse=True)
def _isolate_startup_result(monkeypatch):
    startup = {"status": "not_checked", "reason": None}
    monkeypatch.setattr(desktop_entry, "_cuda_startup_result", dict(startup))
    monkeypatch.setattr(model_registry, "cuda_startup_result", dict(startup))


@pytest.mark.parametrize("dlls_ready", [True, False])
def test_windows_whisper_ready_independent_of_cpu_torch(monkeypatch, dlls_ready):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(hardware, "_detect_nvidia_display", lambda: True)
    for module in (hardware, env_check):
        monkeypatch.setattr(module, "probe_whisper_runtime", lambda: hardware.WhisperRuntime(
            True, None, dlls_ready, None if dlls_ready else "缺少 cublas64_12.dll", dlls_ready))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(hardware, "_detect_ram_gb", lambda: 16)
    monkeypatch.setattr(env_check.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(env_check, "_cached_whisper_models", lambda: ["large-v2"])
    report = hardware.detect_hardware()
    status = env_check.check_whisper()
    assert report["has_gpu"] == dlls_ready
    assert report["gpu_type"] == ("cuda" if dlls_ready else None)
    assert report["nvidia_detected"] and report["whisper_cuda_available"] == dlls_ready
    assert report["torch_cuda_available"] is False
    assert status["installed"] and status["cuda_available"] == dlls_ready


@pytest.mark.parametrize("failed_at", ["load", "first", "partial"])
def test_whisper_full_restarts_on_cpu_without_gpu_segments(monkeypatch, failed_at):
    monkeypatch.setattr(whisper, "choose_whisper_backend", lambda: "faster")
    monkeypatch.setattr(whisper, "_faster_cuda_disabled", False, raising=False)
    monkeypatch.setattr(whisper, "faster_whisper_device", lambda: "cuda", raising=False)
    monkeypatch.setattr(whisper, "resolve_whisper_model_path", lambda _: "local")
    attempts = []

    def model(path, *, device, compute_type):
        attempts.append(device)
        if device == "cuda" and failed_at == "load":
            raise RuntimeError("CUDA load")

        def transcribe(*args, **kwargs):
            if device == "cuda" and failed_at == "first":
                raise RuntimeError("CUDA first inference")

            def segments():
                yield {"text": device, "start": 0, "end": 1}
                if device == "cuda":
                    raise RuntimeError("CUDA during iteration")

            return segments(), SimpleNamespace(language="en")

        return SimpleNamespace(transcribe=transcribe)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=model))
    output, info = whisper.transcribe_whisper("audio.wav", "large-v2", "en", precise=True)
    assert attempts == ["cuda", "cpu"]
    assert [seg.text for seg in output] == ["cpu"]
    assert info.language == "en"


def test_installer_languages():
    config = Path(__file__).resolve().parents[1] / "src-tauri/tauri.bundle.conf.json"
    nsis = json.loads(config.read_text())["bundle"]["windows"]["nsis"]
    assert nsis["languages"] == ["English", "SimpChinese"]
    assert nsis["displayLanguageSelector"] is False


def test_windows_smoke_rejects_missing_cublas(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_bundled_backend import check_windows_cuda_files

    with pytest.raises(FileNotFoundError, match="cublas64_12.dll"):
        check_windows_cuda_files(tmp_path)


def test_extension_skips_unpublished_manifest(tmp_path):
    tag = desktop_entry.cuda_runtime_compat_tag("2.12.0+cpu")
    assert tag == f"py{sys.version_info.major}{sys.version_info.minor}-torch2.12-cu126"
    folder = tmp_path / tag
    folder.mkdir()
    (folder / "manifest.json").write_text('{"schema_version": 1, "ready": false}')
    with pytest.raises(ValueError, match="manifest"):
        desktop_entry._validated_extension(folder, tag)


@pytest.mark.parametrize("failure", ["missing", "unloadable", "no_driver", None])
def test_windows_cuda_probe_does_not_block_cpu(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(hardware, "bundle_root", lambda: tmp_path)
    monkeypatch.setattr(hardware, "is_frozen", lambda: True)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=object))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(
        get_supported_compute_types=lambda device: {"int8"},
        get_cuda_device_count=lambda: int(failure != "no_driver"),
    ))
    directory = tmp_path / hardware.WHISPER_CUDA_DIR
    directory.mkdir()
    for name in hardware.WHISPER_CUDA_DLLS:
        if failure != "missing" or name != "cublas64_12.dll":
            (directory / name).touch()
    opened = []

    def load(path):
        name = Path(path).name
        if failure == "unloadable" and name == "cublas64_12.dll":
            raise OSError("bad DLL")
        opened.append(name)
        return object()

    monkeypatch.setattr(hardware.ctypes, "WinDLL", load, raising=False)
    hardware._load_whisper_cuda_dlls.cache_clear()
    try:
        result = hardware.probe_whisper_runtime()
    finally:
        hardware._load_whisper_cuda_dlls.cache_clear()
    assert result.cpu_ready
    assert result.cuda_available == (failure is None)
    assert result.cuda_libraries_ready == (failure in (None, "no_driver"))
    if failure in ("missing", "unloadable"):
        assert "cublas64_12.dll" in result.cuda_error
    else:
        assert opened == list(hardware.WHISPER_CUDA_DLLS)


@pytest.mark.parametrize("entry", ["single", "multipoint"])
def test_language_retries_the_same_audio_then_reuses_cpu(tmp_path, monkeypatch, entry):
    monkeypatch.setattr(whisper, "choose_whisper_backend", lambda: "faster")
    monkeypatch.setattr(whisper, "_faster_cuda_disabled", False, raising=False)
    monkeypatch.setattr(whisper, "faster_whisper_device", lambda: "cuda", raising=False)
    monkeypatch.setattr(whisper, "resolve_whisper_model_path", lambda _: "local")
    attempts = []

    def model(path, *, device, compute_type):
        def transcribe(clip, **kwargs):
            attempts.append((device, Path(clip).stem))
            if device == "cuda":
                raise RuntimeError("CUDA cannot encode")
            return [], SimpleNamespace(language="en", language_probability=0.93)
        return SimpleNamespace(transcribe=transcribe)

    def clip(audio_path, seconds, *, start_s):
        file = tmp_path / f"{start_s:g}.wav"
        file.touch()
        return str(file)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=model))
    monkeypatch.setattr(whisper, "_create_language_probe_clip", clip)
    if entry == "single":
        assert whisper.detect_language_with_whisper("0.wav", "large-v2", None).language == "en"
        assert attempts == [("cuda", "0"), ("cpu", "0")]
    else:
        decision = whisper.sample_language_multipoint("audio.wav", "large-v2", 90)
        assert decision.locked and decision.valid_count == decision.expected_count == 3
        assert attempts == [("cuda", "0"), ("cpu", "0"), ("cpu", "30"), ("cpu", "60")]
        assert not list(tmp_path.iterdir())


@pytest.fixture
def extension(tmp_path):
    tag = desktop_entry.cuda_runtime_compat_tag("2.12.0+cpu")
    path = tmp_path / ".video-subber/cuda-runtime" / tag
    packages = path / "site-packages"
    (packages / "torch/lib").mkdir(parents=True)
    (packages / "torch/__init__.py").touch()
    (packages / "torch-2.12.0+cu126.dist-info").mkdir()
    (path / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "ready": True, "compat_tag": tag,
    }))
    return path, packages, tag


@pytest.mark.parametrize("problem", ["wrong tag", "native crash", "worker import error", None])
def test_extension_mounts_only_after_preflight(extension, tmp_path, monkeypatch, problem):
    folder, packages, tag = extension
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(desktop_entry, "is_frozen", lambda: True)
    monkeypatch.setattr(desktop_entry, "subprocess_no_window_kwargs", lambda: {})
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(desktop_entry.importlib.metadata, "version", lambda _: "2.12.0+cpu")
    calls = []

    def preflight(cmd, **kwargs):
        assert cmd[1:] == ["--probe-cuda-runtime"]
        calls.append("probe")
        return subprocess.CompletedProcess(cmd, 3221225477 if problem == "native crash" else 0,
                                           stdout="", stderr="")

    def mount(path, compat_tag, *, probe):
        calls.append((path, compat_tag))
        assert not probe
        if problem == "worker import error":
            raise OSError("could not load DLL")

    monkeypatch.setattr(desktop_entry.subprocess, "run", preflight)
    monkeypatch.setattr(desktop_entry, "_load_external_torch", mount)
    if problem == "wrong tag":
        (folder / "manifest.json").write_text(json.dumps({
            "schema_version": 1, "ready": True, "compat_tag": "py311-torch2.12-cu126",
        }))
    assert desktop_entry._mount_windows_cuda_runtime(early=True) == (problem is None)
    state = desktop_entry._cuda_startup_result
    assert state.get("status") == {
        "wrong tag": "incompatible", "native crash": "probe_failed",
        "worker import error": "load_failed", None: "enabled",
    }[problem]

    if problem == "wrong tag":
        assert calls == []
    elif problem == "native crash":
        assert calls == ["probe"]
    else:
        assert calls == ["probe", (packages, tag)]


@pytest.mark.parametrize("stdout,stderr,expected", [
    (b"CUDA initialization", b"CUDA error\xff", "CUDA initialization\nCUDA error\ufffd"),
    (None, "CUDA 运算卡住", "\nCUDA 运算卡住"),
    ("CUDA 已加载", None, "CUDA 已加载\n"),
])
def test_gpu_probe_timeout_starts_server_with_cpu_torch(
    extension, tmp_path, monkeypatch, caplog, stdout, stderr, expected,
):
    from backend.global_logs import start_global_logging, stop_global_logging
    from backend.runtime_paths import settings_root

    _, packages, _ = extension
    bundled_packages = tmp_path / "bundled"
    bundled_packages.mkdir()
    (bundled_packages / "torch.py").write_text('__version__ = "2.12.0+cpu"\n')
    monkeypatch.syspath_prepend(str(bundled_packages))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(desktop_entry, "is_frozen", lambda: True)
    monkeypatch.setattr(desktop_entry, "subprocess_no_window_kwargs", lambda: {})
    monkeypatch.setattr(desktop_entry.multiprocessing, "freeze_support", lambda: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(desktop_entry.importlib.metadata, "version", lambda _: "2.12.0+cpu")
    calls = []
    server_logs = (
        (logging.getLogger("uvicorn"), "HTTP 后台已启动"),
        (logging.getLogger("uvicorn.access"), "HTTP 访问记录"),
    )
    for logger, _message in server_logs:
        monkeypatch.setattr(logger, "handlers", logger.handlers.copy())
        monkeypatch.setattr(logger, "level", logging.INFO)
        monkeypatch.setattr(logger, "propagate", False)

    def time_out_probe(cmd, *, timeout, **kwargs):
        calls.append(("probe", cmd[1:], timeout))
        raise subprocess.TimeoutExpired(cmd, timeout, output=stdout, stderr=stderr)

    def load_extension(*args, **kwargs):
        pytest.fail("探针超时后不能挂载 GPU 扩展")

    def run_server(argv):
        import torch

        assert Path(torch.__file__).parent == bundled_packages
        assert torch.__version__ == "2.12.0+cpu"
        assert str(packages) not in sys.path
        # Uvicorn 先替换两组日志写入器，FastAPI startup 随后重新挂载文件日志。
        for logger, _message in server_logs:
            logger.handlers.clear()
        start_global_logging(settings_root() / "logs")
        for logger, message in server_logs:
            logger.info(message)
        calls.append(("server", argv))
        return 0

    monkeypatch.setattr(desktop_entry.subprocess, "run", time_out_probe)
    monkeypatch.setattr(desktop_entry, "_load_external_torch", load_extension)
    monkeypatch.setitem(sys.modules, "backend.main", SimpleNamespace(run=run_server))
    argv = ["--host", "127.0.0.1"]
    try:
        assert desktop_entry.main(argv) == 0
    finally:
        stop_global_logging()
        sys.modules.pop("torch", None)

    assert calls == [("probe", ["--probe-cuda-runtime"], 60), ("server", argv)]
    assert "探针等待超过 60 秒" in caplog.text
    assert "内置 CPU 版 PyTorch" in caplog.text
    log = next((settings_root() / "logs").glob("*_debug.log")).read_text(encoding="utf-8")
    assert f"显卡预检超时（60 秒）\n{expected}" in log
    for logger, message in server_logs:
        assert f"[INFO] {logger.name}: {message}" in log


def test_extension_rejects_unrelated_top_level_module(extension):
    folder, packages, tag = extension
    (packages / "subprocess.py").touch()
    with pytest.raises(ValueError, match="subprocess.py"):
        desktop_entry._validated_extension(folder, tag)


@pytest.mark.parametrize("legacy,problem", [
    (False, None), (True, None), (False, "schema"), (False, "ready_type"),
    (False, "tag"), (False, "outside"), (False, "linked_package"), (False, "extra_package"),
])
def test_only_explicit_install_probe_loads_an_unready_cuda_pack(
    extension, monkeypatch, tmp_path, legacy, problem,
):
    folder, packages, tag = extension
    root = folder.parent
    if legacy or problem == "outside":
        folder = folder.rename(root / (".installing-" + tag) if legacy else tmp_path / tag)
        packages = folder / "site-packages"
    manifest = {"schema_version": 1, "ready": False, "compat_tag": tag}
    if problem == "schema":
        manifest["schema_version"] = True
    if problem == "ready_type":
        manifest["ready"] = 0
    if problem == "tag":
        manifest["compat_tag"] = "old-tag"
    if problem == "linked_package":
        (packages / "torch/lib/linked.dll").symlink_to(tmp_path / "elsewhere.dll")
    if problem == "extra_package":
        (packages / "subprocess.py").touch()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(desktop_entry, "is_frozen", lambda: True)
    monkeypatch.setattr(desktop_entry, "cuda_runtime_roots", lambda: (root,))
    monkeypatch.setattr(desktop_entry.importlib.metadata, "version", lambda _: "2.12.0+cpu")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    loaded = []
    monkeypatch.setattr(desktop_entry, "_load_external_torch",
                        lambda packages, tag, *, probe: loaded.append((packages, tag, probe)))
    assert desktop_entry.find_cuda_extension(tag) is None
    assert not desktop_entry._mount_windows_cuda_runtime(probe=True)
    assert not desktop_entry._mount_windows_cuda_runtime(probe=False, staged_folder=str(folder))
    assert desktop_entry._mount_windows_cuda_runtime(
        probe=True, staged_folder=str(folder),
    ) == (problem is None)
    assert loaded == ([(packages, tag, True)] if problem is None else [])


@pytest.mark.parametrize("problem", [None, "bad DLL", "wrong CUDA version"])
def test_external_import_takes_precedence_and_rolls_back(extension, monkeypatch, problem):
    folder, packages, tag = extension
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(desktop_entry, "_dll_handles", [])
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    closed = []
    monkeypatch.setattr(desktop_entry.os, "add_dll_directory",
                        lambda path: SimpleNamespace(close=lambda: closed.append(path)),
                        raising=False)
    cuda_version = "13.0" if problem == "wrong CUDA version" else "12.6"
    code = f"""
from types import SimpleNamespace
__version__ = "2.12.0+cu126"
version = SimpleNamespace(cuda={cuda_version!r})
cuda = SimpleNamespace(is_available=lambda: True)
"""
    if problem == "bad DLL":
        code += "raise OSError('bad DLL')\n"
    (packages / "torch/__init__.py").write_text(code)
    try:
        if problem:
            error = OSError if problem == "bad DLL" else RuntimeError
            message = "bad DLL" if problem == "bad DLL" else "CUDA 设备校验失败"
            with pytest.raises(error, match=message):
                desktop_entry._load_external_torch(packages, tag, probe=False)
            assert "torch" not in sys.modules and str(packages) not in sys.path
            assert closed == [str(packages / "torch/lib")]
        else:
            desktop_entry._load_external_torch(packages, tag, probe=False)
            assert sys.path[0] == str(packages)
            assert Path(sys.modules["torch"].__file__).is_relative_to(folder)
            assert not closed and len(desktop_entry._dll_handles) == 1
    finally:
        sys.modules.pop("torch", None)


@pytest.mark.parametrize("engine", ["qwen", "aligner", "sensevoice"])
@pytest.mark.parametrize("failure", ["load", "inference"])
def test_torch_recognizers_retry_on_cpu(monkeypatch, engine, failure):
    from backend import model_registry
    from backend.core import qwen_aligner, qwen_asr_runner, sensevoice_runner

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)))
    monkeypatch.setattr(model_registry, "resolve_model_path", lambda _: "local")
    devices = []

    def recognize(device):
        devices.append(f"infer {device}")
        if device == "cuda":
            raise RuntimeError("CUDA inference")

    class Model:
        device = "cpu"

        def to(self, device):
            devices.append(f"load {device}")
            if device == "cuda" and failure == "load":
                raise RuntimeError("CUDA load")
            self.device = device

    def from_pretrained(path, **_kwargs):
        inner = Model()
        return SimpleNamespace(model=inner, device=inner.device,
                               transcribe=lambda *a, **k: (recognize(inner.device) or []),
                               align=lambda **k: (recognize(inner.device) or []))

    def load_sensevoice(*, device, **kwargs):
        model = Model()
        model.to(device)
        return SimpleNamespace(generate=lambda **kwargs: (recognize(model.device) or []))

    factory = SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(
        Qwen3ASRModel=factory, Qwen3ForcedAligner=factory))
    monkeypatch.setitem(sys.modules, "funasr", SimpleNamespace(AutoModel=load_sensevoice))
    if engine == "qwen":
        monkeypatch.setattr(qwen_asr_runner, "_USE_MLX", False)
        assert qwen_asr_runner._load_qwen_model().transcribe("a.wav") == []
    elif engine == "aligner":
        aligner = qwen_aligner.QwenAligner()
        assert aligner.align("a.wav", "hello", "en") == []
        assert aligner._model.device == "cpu"
    else:
        stats = {}
        assert sensevoice_runner.run_sensevoice("a.wav", run_stats=stats) == []
        assert stats["ok"] == 1 and stats["failed"] == 0
    assert devices[0] == "load cuda" and devices[-1] == "infer cpu"
    assert ("infer cuda" in devices) == (failure == "inference")
