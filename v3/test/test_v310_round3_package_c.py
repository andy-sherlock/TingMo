"""Windows 三轮收口后端模拟。模型、进程、用户目录均使用替身或临时目录。"""

import hashlib
import json
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from backend import config_manager, project_archive, runtime_paths, transcriber_v2, uninstall_inventory, worker
from backend.core import extractor, hardware_detector, qwen_aligner, qwen_asr_runner, sensevoice_runner, whisper_runner


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    home = tmp_path.resolve() / "user"
    install = tmp_path.resolve() / "TingMo/App"
    data = install.with_name("Data")
    legacy = home / ".video-subber"
    legacy.mkdir(parents=True)
    (legacy / "projects").mkdir()
    (legacy / "projects" / "task.json").write_text("{}", encoding="utf-8")
    (legacy / "data-paths.json").write_text("{}", encoding="utf-8")
    install.mkdir(parents=True)
    data.mkdir()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(install))
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda _: True)
    monkeypatch.setattr(config_manager, "CONFIG_PATH", config_manager._PROJECT_SETTINGS_PATH)
    return SimpleNamespace(home=home, install=install, data=data, legacy=legacy)


@pytest.mark.parametrize("read_only", [False, True], ids=["writable", "read-only"])
@pytest.mark.parametrize("source_dir", [".video-subber", ".tingmo"])
def test_config_stays_in_data_without_import_or_profile_fallback(desktop, monkeypatch, read_only, source_dir):
    old = desktop.home / source_dir / "config.json"
    old.parent.mkdir(exist_ok=True)
    old.write_text('{"model":"large-v3","apiKeys":[{"key":"dummy"}]}', encoding="utf-8")
    original = {p: p.read_bytes() for p in desktop.home.rglob("*") if p.is_file()}
    destination = desktop.data / "settings/config.json"
    assert runtime_paths.config_file_path() == destination
    assert config_manager.load_config()["model"] == config_manager.DEFAULT_MODEL
    assert config_manager.load_config()["apiKeys"] == []
    assert not destination.exists()
    if read_only:
        def denied(*args, **kwargs):
            raise PermissionError("Data is read-only")
        monkeypatch.setattr(config_manager, "write_json_archive", denied)
        with pytest.raises(PermissionError):
            config_manager.save_config({"model": "large-v3-turbo"})
        assert not destination.exists()
    else:
        config_manager.save_config({"model": "large-v3-turbo"})
        assert config_manager.load_config()["model"] == "large-v3-turbo"
        assert "dummy" not in destination.read_text(encoding="utf-8")
        assert runtime_paths.owned_data_file(destination)
    assert not list(desktop.install.iterdir())
    assert not runtime_paths.data_locations_path().exists()
    assert project_archive.project_path("task") == desktop.data / "projects/task.json"
    assert original == {p: p.read_bytes() for p in desktop.home.rglob("*") if p.is_file()}


def test_writable_install_reuses_only_its_own_data_across_restart(desktop):
    (desktop.legacy / "config.json").write_text('{"model":"large-v3"}', encoding="utf-8")
    fallback = desktop.home / ".tingmo" / "config.json"
    fallback.parent.mkdir()
    fallback.write_text('{"model":"large-v3-turbo"}', encoding="utf-8")

    old_install = desktop.install / "config.json"
    old_install.write_bytes(b'{"apiKeys":["dummy"]}')
    assert config_manager.load_config()["model"] == config_manager.DEFAULT_MODEL
    config_manager.save_config({"model": "large-v3", "outputMode": "txt"})
    fallback.write_text('{"model":"large-v2"}', encoding="utf-8")
    config = config_manager.load_config()
    assert (config["model"], config["outputMode"], config["apiKeys"]) == ("large-v3", "txt", [])
    assert old_install.read_bytes() == b'{"apiKeys":["dummy"]}'


def test_uninstall_lists_only_the_known_installed_config(desktop, monkeypatch):
    settings = desktop.data / "settings/config.json"
    config_manager.save_config({"model": "large-v3", "apiKeys": [{"key": "fixture-only"}]})
    foreign = settings.with_name("unrelated.json")
    foreign.write_text("{}", encoding="utf-8")
    (desktop.install / "config.json").write_text("{}", encoding="utf-8")
    before = {p: p.read_bytes() for p in desktop.home.parent.rglob("*") if p.is_file()}
    monkeypatch.setenv("APPDATA", str(desktop.home / "AppData"))
    probe = Mock(side_effect=AssertionError("卸载清单只读"))
    monkeypatch.setattr(runtime_paths, "check_writable_directory", probe)
    inventory = uninstall_inventory.build_inventory()
    assert inventory["ready"] and inventory["schema_version"] == 2
    targets = {(item["kind"], Path(item["path"])) for item in inventory["cleanup_targets"]}
    assert targets == {("settings", settings), ("keys", settings)}
    assert {Path(row["path"]) for row in inventory["unresolved"]} == {foreign}
    assert "fixture-only" not in str(inventory)
    assert before == {p: p.read_bytes() for p in desktop.home.parent.rglob("*") if p.is_file()}
    probe.assert_not_called()


def test_windows_worker_and_ffmpeg_start_below_normal(tmp_path, monkeypatch):
    from backend import worker_manager

    no_window = 0x08000000
    below_normal = 0x00004000
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", no_window, raising=False)
    monkeypatch.setattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", below_normal, raising=False)
    monkeypatch.setattr(worker_manager, "check_ffmpeg", lambda: {"path": str(tmp_path / "ffmpeg")})
    popen = Mock(side_effect=OSError("捕获子进程参数"))
    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(OSError, match="捕获子进程参数"):
        worker_manager.WorkerManager().start("task", tmp_path, "电影.mp4", {}, run_id="run1")
    run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, "run", run)
    media = tmp_path / "电影.mp4"
    media.write_bytes(b"fake picture")
    assert worker._valid_url_retry_picture(media, tmp_path)
    assert popen.call_args.kwargs["creationflags"] == no_window | below_normal
    assert run.call_args.args[0][0] == "ffmpeg"
    assert run.call_args.kwargs["creationflags"] == no_window | below_normal


@pytest.fixture
def windows_cuda(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(whisper_runner, "choose_whisper_backend", lambda: "faster")
    capacity = SimpleNamespace(total_memory=6144 * 1024**2)
    cuda = SimpleNamespace(is_available=lambda: True, get_device_properties=lambda _: capacity,
                           empty_cache=Mock())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    return capacity, cuda


@pytest.mark.parametrize(("vram_mb", "compute_type"), [(6144, "int8_float16"), (6145, "auto")])
def test_whisper_cuda_compute_type_on_windows(windows_cuda, monkeypatch, vram_mb, compute_type):
    capacity, _cuda = windows_cuda
    capacity.total_memory = vram_mb * 1024**2
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=constructor))
    whisper_runner._load_faster_model("local", "cuda")
    constructor.assert_called_once_with("local", device="cuda", compute_type=compute_type)


def test_windows_whisper_detects_vram_when_torch_is_cpu_only(windows_cuda, monkeypatch):
    _capacity, cuda = windows_cuda
    monkeypatch.setattr(cuda, "is_available", lambda: False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000, raising=False)
    probe = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="6144\n"))
    monkeypatch.setattr(subprocess, "run", probe)
    monkeypatch.setattr(whisper_runner, "faster_whisper_device", lambda: "cuda")
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=constructor))
    whisper_runner._load_faster_model("local", "cuda")
    constructor.assert_called_once_with("local", device="cuda", compute_type="int8_float16")
    assert "--query-gpu=memory.total" in probe.call_args.args[0]


@pytest.mark.parametrize(("vram_mb", "parallel"), [(6144, False), (8192, False), (8193, True)])
def test_whisper_parallel_asr_respects_windows_vram(windows_cuda, vram_mb, parallel):
    capacity, _cuda = windows_cuda
    capacity.total_memory = vram_mb * 1024**2
    assert whisper_runner.should_parallel_asr() is parallel


def test_whisper_release_model_clears_windows_cuda_cache(windows_cuda):
    _capacity, cuda = windows_cuda
    whisper_runner.release_model()
    cuda.empty_cache.assert_called_once_with()


def test_whisper_keeps_no_faster_model_reference_when_clearing_cuda(windows_cuda, monkeypatch):
    _capacity, cuda = windows_cuda
    model_refs = []

    class Model:
        def transcribe(self, *_args, **_kwargs):
            return iter([]), SimpleNamespace(language="zh", duration=2.0)

    def load(*_args):
        model = Model()
        model_refs.append(weakref.ref(model))
        return model

    def cache_clear():
        assert model_refs and all(ref() is None for ref in model_refs)

    cuda.empty_cache.side_effect = cache_clear
    monkeypatch.setattr(whisper_runner, "faster_whisper_device", lambda: "cuda")
    monkeypatch.setattr(whisper_runner, "resolve_whisper_model_path", lambda _: "local")
    monkeypatch.setattr(whisper_runner, "_load_faster_model", load)
    whisper_runner.detect_language_with_faster_whisper("fake.wav", "large-v2", None)
    whisper_runner.transcribe_with_faster_whisper("fake.wav", "large-v2", "zh")
    assert cuda.empty_cache.call_count == 2


def test_sensevoice_oom_releases_cuda_before_cpu_retry(windows_cuda, monkeypatch):
    _capacity, cuda = windows_cuda
    events = []

    class Model:
        def __init__(self, device):
            self.device = device

        def generate(self, **_kwargs):
            events.append(f"infer-{self.device}")
            if self.device == "cuda":
                raise RuntimeError("CUDA out of memory")
            return []

    refs = []

    def load(device):
        events.append(f"load-{device}")
        model = Model(device)
        refs.append(weakref.ref(model))
        return model

    def clear():
        assert refs[0]() is None
        events.append("empty-cache")

    cuda.empty_cache.side_effect = clear
    monkeypatch.setattr(sensevoice_runner, "_load_sensevoice_model", load)
    stats = {}
    assert sensevoice_runner.run_sensevoice("fake.wav", run_stats=stats) == []
    assert stats["ok"] == 1
    assert events == ["load-cuda", "infer-cuda", "empty-cache", "load-cpu", "infer-cpu", "empty-cache"]
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize(("platform", "free_mib", "has_cuda", "dtype"), [
    ("win32", 6144, True, "float16"),
    ("win32", 12288, True, "float16"),
    ("linux", 8192, True, "float16"),
    ("linux", 8193, True, None),
    ("win32", 6144, False, None),
])
def test_qwen_cuda_load_precision(windows_cuda, monkeypatch, platform, free_mib, has_cuda, dtype):
    _capacity, cuda = windows_cuda
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(cuda, "is_available", lambda: has_cuda)
    monkeypatch.setattr(cuda, "mem_get_info", lambda *_: (free_mib * 1024**2, 16 * 1024**3), raising=False)
    model = SimpleNamespace(model=SimpleNamespace(device="cuda", to=Mock()))
    load = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(
        Qwen3ASRModel=SimpleNamespace(from_pretrained=load)))

    qwen_asr_runner._TorchQwenRecognizer("local")

    expected_options = {"dtype": dtype} if dtype else {}
    load.assert_called_once_with("local", **expected_options)
    if has_cuda:
        model.model.to.assert_called_once_with("cuda")
    else:
        model.model.to.assert_not_called()


@pytest.mark.parametrize("failure", ["unsupported", "load-oom", "transfer-oom", "inference-oom"])
def test_qwen_cuda_float16_failure_retries_on_cpu(windows_cuda, monkeypatch, failure):
    _capacity, cuda = windows_cuda
    inference = []

    class Model:
        def __init__(self):
            self.model = SimpleNamespace(device="cpu", to=self.to)

        def to(self, device):
            if failure == "transfer-oom":
                raise RuntimeError("CUDA out of memory during transfer")
            self.model.device = device

        def transcribe(self, audio_path, language):
            device = self.model.device
            inference.append((device, audio_path, language))
            if failure == "inference-oom" and device == "cuda":
                raise RuntimeError("CUDA out of memory during inference")
            return device

    def from_pretrained(_path, *, dtype=None):
        if dtype is not None and failure == "unsupported":
            raise TypeError("got an unexpected keyword argument 'dtype'")
        if dtype is not None and failure == "load-oom":
            raise RuntimeError("CUDA out of memory during load")
        if dtype is None and load.call_count == 2:
            cuda.empty_cache.assert_called_once_with()
        return Model()

    load = Mock(side_effect=from_pretrained)
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(
        Qwen3ASRModel=SimpleNamespace(from_pretrained=load)))

    recognizer = qwen_asr_runner._TorchQwenRecognizer("local")
    assert recognizer.transcribe("fake.wav", language="Chinese") == "cpu"
    assert load.call_args_list == [call("local", dtype="float16"), call("local")]
    expected = [("cpu", "fake.wav", "Chinese")]
    if failure == "inference-oom":
        expected.insert(0, ("cuda", "fake.wav", "Chinese"))
    assert inference == expected


def _fake_external_qwen(monkeypatch, duration, *, cuda_oom=False):
    from backend import model_registry

    words = [f"word{i}" for i in range(1, 701)]

    def from_pretrained(_path, *, max_new_tokens=512, dtype=None):
        inner = SimpleNamespace(device="cpu")

        def transcribe(_audio, *, language):
            if cuda_oom and inner.device == "cuda":
                raise RuntimeError("CUDA out of memory")
            return [SimpleNamespace(text=" ".join(words[:max_new_tokens]))]

        inner.to = lambda device: setattr(inner, "device", device)
        return SimpleNamespace(model=inner, transcribe=transcribe)

    load = Mock(side_effect=from_pretrained)
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(
        Qwen3ASRModel=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setattr(model_registry, "resolve_model_path", lambda _: "local")
    monkeypatch.setattr(qwen_asr_runner, "_USE_MLX", False)
    monkeypatch.setattr(qwen_asr_runner, "_USE_PYTORCH", True)
    monkeypatch.setattr(qwen_asr_runner, "_resolve_qwen_duration", lambda *_: duration)
    monkeypatch.setattr(qwen_asr_runner, "_extract_audio_chunk", Mock())
    return load, " ".join(words)


@pytest.mark.parametrize(("duration", "chunk_count", "cuda_oom"), [
    (180, 1, False), (420, 3, False), (420, 3, True),
])
def test_qwen_external_fa_preserves_text_past_512_tokens(windows_cuda, monkeypatch, duration, chunk_count, cuda_oom):
    load, transcript = _fake_external_qwen(monkeypatch, duration, cuda_oom=cuda_oom)
    outcome = qwen_asr_runner.run_qwen_asr("fake.wav", language="en", for_external_alignment=True)

    assert outcome.complete
    assert [chunk["text"] for chunk in outcome.chunks] == [transcript] * chunk_count
    expected_calls = [call("local", max_new_tokens=4096, dtype="float16")]
    if cuda_oom:
        expected_calls.append(call("local", max_new_tokens=4096))
    assert load.call_args_list == expected_calls


def test_qwen_external_fa_refreshes_old_truncated_checkpoint(windows_cuda, monkeypatch, tmp_path):
    load, transcript = _fake_external_qwen(monkeypatch, 360)
    partial_text = " ".join(transcript.split()[:512])
    old_cache = tmp_path / "qwen_chunks.json"
    qwen_asr_runner._save_qwen_chunk_ckpt(str(old_cache), [(0, 180), (180, 360)], [{
        "text": partial_text, "raw_text": partial_text, "segments": [], "raw_segments": [],
        "t_start": 0, "t_end": 180,
    }], 1)
    original = old_cache.read_bytes()

    for _ in range(2):
        outcome = qwen_asr_runner.run_qwen_asr(
            "fake.wav", language="en", cache_dir=str(tmp_path), for_external_alignment=True)
        assert outcome.complete
        assert [chunk["text"] for chunk in outcome.chunks] == [transcript, transcript]
    assert old_cache.read_bytes() == original
    assert load.call_count == 1


@pytest.mark.parametrize(("platform", "device", "free_mib", "dtype"), [
    ("win32", None, 6144, "float16"),
    ("win32", "cuda", 12288, "float16"),
    ("linux", "cuda:1", 8192, "float16"),
    ("linux", "cuda", 8193, None),
    ("win32", "cpu", 6144, None),
    ("darwin", "mps", 6144, None),
])
def test_fa_cuda_load_precision(windows_cuda, monkeypatch, platform, device, free_mib, dtype):
    _capacity, cuda = windows_cuda
    monkeypatch.setattr(sys, "platform", platform)
    query = Mock(return_value=(free_mib * 1024**2, 16 * 1024**3))
    monkeypatch.setattr(cuda, "mem_get_info", query, raising=False)
    inner = SimpleNamespace(device=device or "cuda", to=Mock())
    load = Mock(return_value=SimpleNamespace(model=inner))
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(
        Qwen3ForcedAligner=SimpleNamespace(from_pretrained=load)))

    qwen_aligner.QwenAligner(model_id="local", device=device)

    load.assert_called_once_with("local", **({"dtype": dtype} if dtype else {}))
    inner.to.assert_called_once_with(device or "cuda")
    if device == "cuda:1":
        query.assert_called_once_with("cuda:1")


@pytest.mark.parametrize("failure", ["unsupported", "load-oom", "transfer-oom", "inference-oom"])
def test_fa_cuda_float16_failure_retries_on_cpu(windows_cuda, monkeypatch, failure):
    _capacity, cuda = windows_cuda
    align_calls = []

    class Model:
        def __init__(self):
            self.model = SimpleNamespace(device="cpu", to=self.to)

        def to(self, device):
            if device == "cuda" and failure == "transfer-oom":
                raise RuntimeError("CUDA out of memory during transfer")
            self.model.device = device

        def align(self, *, audio, text, language):
            device = self.model.device
            align_calls.append((device, audio, text, language))
            if device == "cuda" and failure == "inference-oom":
                raise RuntimeError("CUDA out of memory during alignment")
            return [SimpleNamespace(items=[SimpleNamespace(text="hello", start_time=0.2, end_time=0.8)])]

    def from_pretrained(_path, *, dtype=None):
        if dtype is not None and failure == "unsupported":
            raise TypeError("got an unexpected keyword argument 'dtype'")
        if dtype is not None and failure == "load-oom":
            raise RuntimeError("CUDA out of memory during load")
        if dtype is None and load.call_count == 2:
            cuda.empty_cache.assert_called_once_with()
        return Model()

    load = Mock(side_effect=from_pretrained)
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(
        Qwen3ForcedAligner=SimpleNamespace(from_pretrained=load)))

    aligner = qwen_aligner.QwenAligner(model_id="local", device="cuda")
    assert aligner.align("fake.wav", "hello", "en") == [
        {"word": "hello", "start": 0.2, "end": 0.8, "_quality": "official"},
    ]
    assert load.call_args_list == [call("local", dtype="float16"), call("local")]
    expected = [("cpu", "fake.wav", "hello", "English")]
    if failure == "inference-oom":
        expected.insert(0, ("cuda", "fake.wav", "hello", "English"))
    assert align_calls == expected


@pytest.mark.parametrize("engine", ["qwen", "aligner"])
def test_torch_model_released_before_empty_cache(windows_cuda, monkeypatch, engine):
    _capacity, cuda = windows_cuda
    refs = []

    class Model:
        def __init__(self):
            self.model = SimpleNamespace(to=lambda _: None, device="cuda")

        def transcribe(self, *_args, **_kwargs):
            return [SimpleNamespace(text="你好。")]

    def load(path, **_kwargs):
        model = Model()
        refs.append(weakref.ref(model))
        return model

    def clear():
        assert refs and all(ref() is None for ref in refs)

    cuda.empty_cache.side_effect = clear
    factory = SimpleNamespace(from_pretrained=load)
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(
        Qwen3ASRModel=factory, Qwen3ForcedAligner=factory))
    if engine == "qwen":
        from backend import model_registry
        monkeypatch.setattr(model_registry, "resolve_model_path", lambda _: "local")
        monkeypatch.setattr(qwen_asr_runner, "_USE_MLX", False)
        monkeypatch.setattr(qwen_asr_runner, "_USE_PYTORCH", True)
        monkeypatch.setattr(qwen_asr_runner, "_resolve_qwen_duration", lambda *_: 2.0)
        assert qwen_asr_runner.run_qwen_asr("fake.wav", language="zh").complete
    else:
        aligner = qwen_aligner.QwenAligner(model_id="local", device="cuda")
        aligner.close()
        aligner.close()
    cuda.empty_cache.assert_called_once_with()


def test_delivery_records_partial_before_copy(tmp_path, monkeypatch):
    job = tmp_path / "job"
    job.mkdir()
    (job / "meta.json").write_text('{"run_id":"run1"}', encoding="utf-8")
    source = job / "movie.srt"
    source.write_bytes(b"content")
    target = tmp_path / "movie.srt"

    record = job / ".delivery-part.json"
    make_temp = tempfile.mkstemp

    def make_recorded_temp(*args, **kwargs):
        if kwargs.get("suffix") == ".part":
            assert record.is_file(), "创建成品临时文件前应记录保存目录"
            assert json.loads(record.read_text(encoding="utf-8"))["directory"] == str(target.parent)
        return make_temp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", make_recorded_temp)
    assert worker._deliver_one(job, "run1", source, target) == target
    assert not record.exists()


def test_resume_cleans_only_its_partial_in_previous_output_directory(tmp_path, monkeypatch):
    job = tmp_path / "job"
    job.mkdir()
    previous_output = tmp_path / "previous output"
    previous_output.mkdir()
    owner = hashlib.sha256(bytes(job.resolve())).hexdigest()[:32]
    own = previous_output / f".tingmo-{owner}-old.part"
    other = previous_output / f".tingmo-{'b' * 32}-active.part"
    own.write_bytes(b"interrupted")
    other.write_bytes(b"another task is still writing")
    source = job / "draft.txt"
    source.write_bytes(b"interrupted while copying")
    record = dict(directory=str(previous_output), name=own.name, device=own.stat().st_dev,
                  file_id=own.stat().st_ino, source=str(source),
                  sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (job / ".delivery-part.json").write_text(json.dumps(record), encoding="utf-8")
    (job / "meta.json").write_text('{"run_id":"run2"}', encoding="utf-8")
    cfg = job / "config.json"
    cfg.write_text('{"_export_only":true}', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["worker", str(cfg)])
    monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", "run2")
    monkeypatch.setattr(worker, "_setup_file_log", lambda _: ("user.log", "debug.log"))

    def export(*_args):
        assert not own.exists(), "重试开始时应清理此前保存目录里的半成品"
        assert other.read_bytes() == b"another task is still writing"

    monkeypatch.setattr(worker, "_run_pure_export", export)
    worker.main()
    assert other.exists() and not (job / ".delivery-part.json").exists()


@pytest.mark.parametrize("language", ["zh", "en", "ja", "ko"])
def test_standard_qwen_external_fa_runs_serially(windows_cuda, monkeypatch, language):
    envelope, events = _transcribe_standard(windows_cuda, monkeypatch, language)
    assert envelope.receipt.actual_primary == "qwen"
    assert envelope.receipt.word_source == "external_forced_alignment"
    assert events == ["load-qwen", "qwen", "qwen-release", "load-fa", "fa", "fa-release"]
    assert envelope.receipt.source_words[0]["start"] == 0.2


def test_standard_external_fa_uses_matching_bounded_audio_and_text(windows_cuda, monkeypatch):
    envelope, events = _transcribe_standard(windows_cuda, monkeypatch, "en", duration=420)
    assert envelope.receipt.word_source == "external_forced_alignment"
    assert [event for event in events if isinstance(event, tuple)] == [
        (0, 180, False), (180, 360, False), (360, 420, False),
    ]
    assert [word["start"] for word in envelope.receipt.source_words] == [0.2, 180.2, 360.2]


def test_standard_external_fa_keeps_qwen_punctuation(windows_cuda, monkeypatch):
    envelope, _events = _transcribe_standard(windows_cuda, monkeypatch, "en", punctuated=True)
    assert envelope.receipt.actual_primary == "qwen"
    assert envelope.receipt.source_text == "Hello, world!"


@pytest.mark.parametrize("failure", [
    "no-qwen", "no-fa", "qwen-incomplete", "qwen-error", "qwen-fp16-and-cpu",
    "fa-error", "fa-empty", "fa-partial",
])
def test_standard_qwen_or_fa_failure_uses_whisper(windows_cuda, monkeypatch, failure):
    envelope, events = _transcribe_standard(windows_cuda, monkeypatch, "en", failure)
    assert envelope.receipt.actual_primary == "whisper"
    assert envelope.receipt.word_source == "whisper_word_timestamps"
    assert events[-1] == "whisper"
    if failure.startswith("fa-"):
        assert events == ["load-qwen", "qwen", "qwen-release", "load-fa", "fa", "fa-release", "whisper"]
    elif failure.startswith("no-"):
        assert events == ["whisper"]
    elif failure == "qwen-error":
        assert events == ["load-qwen", (0, 180, False), "qwen", "qwen-release", "whisper"]
    elif failure == "qwen-fp16-and-cpu":
        assert events == ["load-qwen", "load-fp16", "qwen-release", "load-cpu", "whisper"]
    else:
        assert events == ["load-qwen", "qwen", "qwen-release", "whisper"]


def _transcribe_standard(windows_cuda, monkeypatch, language, failure=None, *, duration=4.0, punctuated=False):
    events = []
    if failure == "qwen-error":
        duration = 420
    phrases = {"zh": "你好世界", "en": "Hello world", "ja": "こんにちは世界", "ko": "안녕하세요 세계"}
    text = "Hello, world!" if punctuated else phrases[language]
    _capacity, cuda = windows_cuda
    monkeypatch.setattr(hardware_detector, "detect_hardware", lambda: {"ram_gb": 16})
    monkeypatch.setattr(extractor, "get_video_duration", lambda _: duration)
    monkeypatch.setattr(transcriber_v2, "sample_language_multipoint", lambda *_: whisper_runner.LanguageDecision(
        language=language, locked=True, split=False, expected_count=3, valid_count=3))
    monkeypatch.setattr(sensevoice_runner, "is_sensevoice_available", lambda: False)
    monkeypatch.setattr(qwen_asr_runner, "_USE_MLX", False)
    monkeypatch.setattr(qwen_asr_runner, "_USE_PYTORCH", failure != "no-qwen")
    monkeypatch.setattr(qwen_asr_runner, "_resolve_qwen_duration", lambda *_: duration)
    monkeypatch.setattr(qwen_asr_runner, "_extract_audio_chunk",
                        lambda _audio, start, end, _out, *, padding=True: events.append((start, end, padding)))
    monkeypatch.setattr(qwen_aligner, "is_qwen_aligner_available", lambda: failure != "no-fa")
    monkeypatch.setattr(transcriber_v2, "release_whisper_model", lambda: None)

    class Recognizer:
        def transcribe(self, *_args, **_kwargs):
            events.append("qwen")
            if failure in {"qwen-incomplete", "qwen-error"}:
                raise RuntimeError("识别未完成")
            return [SimpleNamespace(text=text)]

    real_load_qwen = qwen_asr_runner._load_qwen_model

    def load_qwen(**options):
        events.append("load-qwen")
        if failure == "qwen-fp16-and-cpu":
            return real_load_qwen(**options)
        return Recognizer()

    monkeypatch.setattr(qwen_asr_runner, "_load_qwen_model", load_qwen)

    class FAModel:
        def __init__(self):
            self.model = SimpleNamespace(to=lambda _: None, device="cuda")

    def load_fa(*_args, **_kwargs):
        events.append("load-fa")
        return FAModel()

    def fail_load_torch_qwen(_path, *, dtype=None, **_kwargs):
        if dtype == "float16":
            events.append("load-fp16")
            raise RuntimeError("CUDA out of memory")
        events.append("load-cpu")
        raise OSError("CPU 模型加载失败")

    from backend import model_registry
    monkeypatch.setattr(model_registry, "resolve_model_path", lambda _: "local")
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(
        Qwen3ASRModel=SimpleNamespace(from_pretrained=fail_load_torch_qwen),
        Qwen3ForcedAligner=SimpleNamespace(from_pretrained=load_fa)))
    monkeypatch.setattr(qwen_aligner, "torch_cuda_available", lambda: True)

    def align(aligner, audio, segments, *, language, **_kwargs):
        events.append("fa")
        assert segments and all(segment.text == text for segment in segments)
        if failure == "fa-error":
            raise RuntimeError("FA failed")
        if failure == "fa-empty":
            return []
        return [{"word": text[:2] if failure == "fa-partial" else text,
                 "start": segment.start + 0.2, "end": segment.start + 2.0}
                for segment in segments]

    if punctuated:
        import numpy as np

        monkeypatch.setitem(sys.modules, "librosa", SimpleNamespace(
            load=lambda *_args, **_kwargs: (np.zeros(64_000), 16_000)))
        monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(write=Mock()))
        monkeypatch.setattr(FAModel, "align", lambda self, **_kwargs: [SimpleNamespace(items=[
            SimpleNamespace(text="Hello", start_time=0.2, end_time=0.7),
            SimpleNamespace(text="world", start_time=0.8, end_time=2.0),
        ])], raising=False)
    else:
        monkeypatch.setattr(qwen_aligner, "align_segments", align)

    def clear():
        events.append("fa-release" if "load-fa" in events else "qwen-release")

    cuda.empty_cache.side_effect = clear

    def whisper(*_args, **_kwargs):
        events.append("whisper")
        segment = whisper_runner.WhisperSegment(0.0, 2.0, text, [
            SimpleNamespace(word=text, start=0.0, end=2.0)])
        return [segment], whisper_runner.WhisperInfo(language=language, duration=duration)

    monkeypatch.setattr(transcriber_v2, "transcribe_whisper", whisper)
    envelope = transcriber_v2.transcribe("fake.wav", skip_vad=True)
    return envelope, events
