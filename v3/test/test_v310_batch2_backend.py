"""第 21 次内测第 2 批。只用隔离目录、合成安装包和本地接口替身。"""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.request
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend import main, model_registry, output_artifacts, runtime_paths
from backend.core import video_downloader


@pytest.fixture
def data(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "听墨" / "Data"
    root.mkdir(parents=True)
    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: root)
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda _: True)
    return root


def test_gate_off_does_not_read_or_activate_a_license(monkeypatch):
    client = TestClient(main.app)
    forbidden = Mock(side_effect=AssertionError("关闭时不能读设备、验码或联网"))
    monkeypatch.setattr(main.license_client, "get_license_status", forbidden)
    monkeypatch.setattr(main.license_client, "activate_license", forbidden)
    status = client.get("/api/license/status").json()
    assert status["license_gate_enabled"] is False and not status["enforced"] and status["activated"]
    assert client.post("/api/license/activate", json={}).json()["license_gate_enabled"] is False
    for route in ("/api/jobs", "/api/download-video"):
        assert client.post(route, json={}).status_code == 400
    forbidden.assert_not_called()


@pytest.mark.parametrize("linked", [False, True])
def test_download_stays_on_data_disk(data, monkeypatch, linked):
    directory = data / "downloads"
    if linked:
        directory.symlink_to(data.parent, target_is_directory=True)
    download = Mock(return_value=(str(directory / "电影.mp4"), None))
    monkeypatch.setattr(main, "_verify_safe_url", lambda _: True)
    monkeypatch.setattr(video_downloader, "is_ytdlp_available", lambda: True)
    monkeypatch.setattr(video_downloader, "download_video", download)
    url = "https://example.org/movie"
    response = TestClient(main.app).post("/api/download-video", json={"url": url})
    if linked:
        assert response.status_code == 500
        download.assert_not_called()
    else:
        assert response.json()["filename"] == "电影.mp4" and directory.is_dir()
        download.assert_called_once_with(url, str(directory))


def test_empty_output_folder_then_only_real_output(data):
    folder = data / "成品"
    output_artifacts.ensure_output_folder(folder)
    assert not list(folder.iterdir())
    txt = folder / "听写.txt"
    txt.write_text("听墨", encoding="utf-8")
    receipt = output_artifacts.output_file_receipt(txt, created=True)
    output_artifacts.record_default_output(receipt)
    assert list(folder.iterdir()) == [txt]
    assert output_artifacts.owned_default_output(txt) == receipt


@pytest.mark.parametrize("kind", ["original", "other_folder", "personal", "invalid", "link"])
def test_reusing_output_only_removes_the_original_folder_marker(data, kind):
    folder = data / "成品"
    folder.mkdir()
    txt = folder / "保留.txt"
    txt.write_bytes(b"finished")
    marker = folder / ".tingmo-output.json"
    info = folder.stat()
    old = dict(schema_version=1, path=str(folder), device=info.st_dev, file_id=info.st_ino)
    if kind == "other_folder":
        old["file_id"] += 1
    if kind == "personal":
        old["note"] = "私人文件"
    content = b"not JSON" if kind == "invalid" else json.dumps(old, ensure_ascii=False).encode()
    if kind == "link":
        target = data / "personal.json"
        target.write_bytes(content)
        marker.symlink_to(target)
    else:
        marker.write_bytes(content)

    output_artifacts.ensure_output_folder(folder)
    output_artifacts.ensure_output_folder(folder)
    assert txt.read_bytes() == b"finished"
    if kind == "original":
        assert list(folder.iterdir()) == [txt]
    else:
        assert marker.read_bytes() == content
        if kind == "link":
            assert marker.is_symlink()


def test_custom_platform_returns_all_families_without_pricing(monkeypatch):
    keep = ["gpt-4o", "deepseek-chat", "gemini-2.5-flash", "claude-3-5-sonnet",
            "qwen-plus", "swan-chat", "wanxiang-chat", "llama-3.3", "assistant-sttpro"]
    others = """jina-reranker-v2 textembedding-gecko wanx2.1-t2v-turbo gpt-image-1 dall-e-3 black-forest/FLUX.1 midjourney stable-diffusion-xl
        imagen3 cogview-4 kolors recraft-v3 video-01 sora2 veo3.1 kling-v2 runway-gen4
        Wan2.1-I2V seedance-1.0 luma-ray pika-2 vidu2 hailuo-02 tts-1 whisper-1
        gpt-4o-audio-preview speech-v2 fun-asr music-gen gpt-4o-transcribe voice-v1
        stt-v2 text-embed-v3 text-embedding-3-large rerank-v3 omni-moderation-latest
        BAAI/bge-m3""".split()
    body = json.dumps({"data": [{"id": m} for m in keep + others + [others[0], None, ""]]}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(body))
    monkeypatch.setattr(main, "_verify_safe_url", lambda _: True)
    monkeypatch.setattr(main.model_cache, "model_record", lambda *a: {"price": "paid"})
    response = TestClient(main.app).post("/api/llm-models", json={
        "platform": "custom", "endpoint": "https://example.org/v1", "key": "local"
    }).json()
    assert [row["id"] for row in response["models"]] == keep
    assert [row["id"] for row in response["other_models"]] == others
    assert all(row["name"] == row["id"] and not row.get("price")
               for row in response["models"] + response["other_models"])


@pytest.mark.parametrize("has_gpu", [True, False])
def test_space_for_missing_models_on_data_disk(data, monkeypatch, has_gpu):
    from backend import model_manager
    monkeypatch.setattr(main, "_startup_status", ("checking", None))
    monkeypatch.setattr(model_manager, "get_model_status", lambda: {})
    monkeypatch.setattr(model_registry, "is_model_resolvable", lambda key, *_: key != "sensevoice")
    monkeypatch.setattr(model_registry, "cuda_component_status", lambda: {"available": has_gpu, "ready": False})
    usage = Mock(return_value=SimpleNamespace(free=123456789))
    monkeypatch.setattr(main.shutil, "disk_usage", usage)
    result = main.model_status()
    usage.assert_called_once_with(data)
    assert result["disk_free_bytes"] == 123456789
    assert result["required_bytes"] == (model_registry.get_entry("sensevoice")["size_bytes"]
                                       + (model_registry.CUDA_DOWNLOAD_ESTIMATE if has_gpu else 0))

def test_five_lights_do_not_load_speech_engines(monkeypatch):
    import builtins
    import sys
    from backend import env_check
    original = builtins.__import__
    imported = []

    def check(name, *args, **kwargs):
        if name == "backend.core.qwen_aligner" or name.split(".")[0] in (
                "torch", "qwen_asr", "mlx_qwen3_asr", "funasr", "faster_whisper", "ctranslate2", "yt_dlp"):
            imported.append(name)
            raise ImportError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(runtime_paths, "is_frozen", lambda: True)
    monkeypatch.setattr(env_check, "check_ffmpeg", lambda: {"installed": True})
    monkeypatch.setattr(env_check, "_cached_whisper_models", lambda: ["large-v2"])
    monkeypatch.setattr(model_registry, "is_model_resolvable", lambda key: key != "sensevoice")
    monkeypatch.setattr(env_check.importlib.util, "find_spec", lambda name: None if name.startswith("mlx") else object())
    monkeypatch.setattr(builtins, "__import__", check)
    statuses = env_check.check_all()
    assert not imported
    assert statuses["whisper"]["installed"]
    assert not statuses["sensevoice"]["ready"] and statuses["sensevoice"]["installed_pkg"]
    assert statuses["qwen_asr"]["ready"] and statuses["qwen_aligner"]["ready"]
    assert statuses["ytdlp"]["ready"]


def test_catalog_cannot_hold_up_homepage(data, monkeypatch):
    import threading
    entered, release = threading.Event(), threading.Event()
    seen = []

    def slow_catalog():
        seen.append(main.health()["startup"])
        entered.set()
        release.wait(timeout=4)

    monkeypatch.setattr(main, "_startup_status", ("checking", None))
    monkeypatch.setattr(main, "_scan_jobs_into_index", lambda: None)
    monkeypatch.setattr(main, "_cleanup_old_cache", lambda: None)
    monkeypatch.setattr(main.worker_manager, "set_main_loop", lambda _: None)
    monkeypatch.setattr(main.worker_manager, "shutdown_all", lambda: None)
    monkeypatch.setattr(main.model_cache, "refresh_catalog", slow_catalog)
    monkeypatch.setattr(main, "get_env", lambda: {"sensevoice": {"ready": True}})
    with TestClient(main.app) as client:
        try:
            assert entered.wait(2)
            assert seen == ["complete"]
            assert client.get("/api/health?include_environment=true").json()["environment"]["sensevoice"]["ready"]
        finally:
            release.set()


def test_gpu_cache_across_sessions_and_real_load_failure(data, monkeypatch):
    import sys
    from backend import desktop_entry as entry
    from backend.core import hardware_detector as hw
    tag = entry.cuda_runtime_compat_tag("2.12.0+cpu")
    root = data / "cuda-runtime"
    folder = root / tag
    package = folder / "site-packages/torch"
    (package / "lib").mkdir(parents=True)
    (package / "__init__.py").touch()
    component = package / "lib/torch_cuda.dll"
    component.write_bytes(b"original")
    (folder / "manifest.json").write_text(json.dumps(dict(schema_version=1, ready=True, compat_tag=tag)))
    monkeypatch.setattr(entry, "is_frozen", lambda: True)
    monkeypatch.setattr(entry, "cuda_runtime_roots", lambda: (root,))
    monkeypatch.setattr(entry, "_cuda_startup_result", {})
    monkeypatch.setattr(entry.importlib.metadata, "version", lambda _: "2.12.0+cpu")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    devices = Mock(return_value=("0, GPU-example, 555.1",))
    probe, load = Mock(), Mock()
    monkeypatch.setattr(hw, "windows_cuda_device_identity", devices)
    monkeypatch.setattr(entry, "probe_cuda_runtime", probe)
    monkeypatch.setattr(entry, "_load_external_torch", load)
    for _ in range(2):
        assert entry._mount_windows_cuda_runtime()
    assert probe.call_count == 1 and not load.called
    devices.return_value = ("0, GPU-example, 556.0",)
    assert entry._mount_windows_cuda_runtime() and probe.call_count == 2
    component.write_bytes(b"replaced")
    assert entry._mount_windows_cuda_runtime() and probe.call_count == 3
    assert entry._mount_windows_cuda_runtime(early=True)
    assert probe.call_count == 3 and load.call_count == 1
    load.side_effect = OSError("DLL failure")
    probe.side_effect = RuntimeError("probe failed")
    assert not entry._mount_windows_cuda_runtime(early=True)
    assert not entry._mount_windows_cuda_runtime()
    assert probe.call_count == 5 and entry._cuda_startup_result["status"] == "probe_failed"


def test_cuda_progress_counts_small_files_and_bytes_without_rehashing(data, monkeypatch):
    from zipfile import ZipFile
    import os
    from backend import prepare_manager as pm
    wheel = data.parent / "gpu.whl"
    folder = data / "cuda-runtime" / model_registry.CUDA_TAG / "site-packages"
    folder.mkdir(parents=True)
    with ZipFile(wheel, "w") as z:
        for idx in range(100):
            z.writestr(f"torch/data/{idx}", b"x")
        z.writestr("torch/lib/gpu.dll", b"y" * 5 * 1024**2)
    samples = []

    class State(dict):
        def __setitem__(self, key, value):
            if key == "progress":
                samples.append((value, (folder / "torch/lib/gpu.dll").exists()))
            super().__setitem__(key, value)

    monkeypatch.setattr(runtime_paths, "managed_receipt",
                        lambda *_a, **_kw: pytest.fail("解压成员不应逐个计算 SHA-256"))
    records = pm._extract_cuda_wheel(wheel, folder, None, State())
    assert len(records) == 101 and all("sha256" not in row for row in records)
    assert any(5 < p < 70 and not large for p, large in samples)
    assert any(40 < p < 100 and large for p, large in samples)
    assert samples == sorted(samples) and samples[-1][0] == 100
    target = folder / "torch/data/0"
    initial = target.stat()
    assert runtime_paths.verified_data_receipt(target, records[0])
    target.write_bytes(b"z")
    os.utime(target, ns=(initial.st_atime_ns, initial.st_mtime_ns))
    assert not runtime_paths.verified_data_receipt(target, records[0])


def test_cuda_stop_can_remove_only_own_partial_member(data):
    from zipfile import ZipFile
    from backend import model_manager, prepare_manager as pm
    folder = data / "cuda-runtime" / model_registry.CUDA_TAG
    packages = folder / "site-packages"
    packages.mkdir(parents=True)
    wheel = data.parent / "gpu.whl"
    with ZipFile(wheel, "w") as z:
        z.writestr("torch/lib/gpu.dll", b"x" * 4 * 1024**2)
    records = []
    state = {}
    with pytest.raises(model_manager.DownloadStopped):
        pm._extract_cuda_wheel(wheel, packages, SimpleNamespace(is_set=lambda: state.get("progress", 0) > 0),
                               state, files=records)
    assert len(records) == 1 and 0 < records[0]["size"] < 4 * 1024**2
    assert runtime_paths.verified_data_receipt(Path(records[0]["path"]), records[0])
    pm._save_cuda_manifest(folder, dict(schema_version=1, compat_tag=folder.name, ready=False, files=records))
    pm._remove_recorded_cuda_pack(folder, folder.name)
    assert not folder.exists()


def test_global_logs_survive_windows_final_timestamp_and_reopen(data, monkeypatch):
    import logging
    import os
    import re
    from backend import global_logs as logs
    folder = data / "logs"
    folder.mkdir()
    (folder / "debug.log").write_text("原有资料")
    close = logging.handlers.RotatingFileHandler.close

    def windows_close(handler):
        was_open = handler.stream is not None
        close(handler)
        if was_open:
            path = Path(handler.baseFilename)
            st = path.stat()
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10000000))

    monkeypatch.setattr(logging.handlers.RotatingFileHandler, "close", windows_close)
    for message in ("显卡预检", "服务启动"):
        try:
            logs.start_global_logging(folder)
            logs.user_log.info(message)
        finally:
            logs.stop_global_logging()
    assert (folder / "debug.log").read_text() == "原有资料"
    names = sorted(path.name for path in folder.iterdir() if path.name != "debug.log")
    assert len(names) == 2
    for name in names:
        assert re.fullmatch(r"\d{4}-\d\d-\d\d_\d{4,6}_(debug|user)\.log", name)
        path = folder / name
        assert runtime_paths.owned_data_file(path)
        assert all(text in path.read_text() for text in ("显卡预检", "服务启动"))


def test_readable_job_folder_is_shared_by_worker_parent_and_open(data, monkeypatch):
    from backend import worker
    from backend import global_logs as logs
    import re
    job_id = "e495abcdef"
    folder = data / "jobs" / job_id
    folder.mkdir(parents=True)
    root = data / "logs"
    for module in (main, worker):
        monkeypatch.setattr(module, "LOG_DIR", root)
    monkeypatch.setattr(main, "_validate_job_path", lambda _: folder)
    monkeypatch.setattr(main, "JOBS", {job_id: {"error": "本地失败", "run_id": "demo"}})
    monkeypatch.setattr(worker, "_file_handler_user", None)
    monkeypatch.setattr(worker, "_file_handler_debug", None)
    opened = []
    monkeypatch.setattr(main, "_open_with_default_app", opened.append)
    try:
        user, debug = map(Path, worker._setup_file_log(job_id))
        assert user.parent == debug.parent
        assert re.fullmatch(r"\d{4}-\d\d-\d\d_\d{4,6}_e495abcdef", user.parent.name)
    finally:
        for logger, handler in ((worker.root_log, worker._file_handler_debug),
                                (worker._user_log, worker._file_handler_user)):
            if handler:
                logger.removeHandler(handler)
                handler.close()
    main._ensure_error_user_log(job_id)
    assert "本地失败" in user.read_text() and logs.log_target(user) == user
    request = SimpleNamespace(headers={"host": "localhost", "x-video-subber-action": "open-job-log"})
    assert main.open_job_log(job_id, request) == {"ok": True}
    assert opened == [user] and list(root.iterdir()) == [user.parent]


def test_download_bar_does_not_flood_startup_log(tmp_path, monkeypatch, capsys):
    import importlib
    import sys
    from backend import prepare_manager as pm
    sdk = importlib.import_module("modelscope.hub.snapshot_download")

    def download(**kwargs):
        for _ in range(500):
            sys.stderr.write("\n")
            sys.stderr.write("\rDownloading [model.pt]:  67%|██████  | 2.0G/3.0G [02:20<00:32, 25MB/s]\x1b[A")
        print("保留真实下载错误", file=sys.stderr)
        print("继续等待", file=sys.stderr)
    monkeypatch.setattr(sdk, "snapshot_download", download)
    pm._snapshot_download("offline/test", tmp_path)
    output = capsys.readouterr().err
    assert "保留真实下载错误\n继续等待\n" in output and output.count("Downloading") <= 1
    assert output.count("\n") < 10


@pytest.mark.parametrize("engine,total", [("qwen", 1), ("qwen", 4), ("whisper", None)])
def test_real_progress_through_worker_and_public_state(monkeypatch, tmp_path, engine, total):
    from backend import worker
    from backend.core import extractor
    events = []

    class Done(Exception):
        pass

    def hear(*args, progress_callback, **kwargs):
        progress_callback({"phase": "recognizing_speech", "primary_engine": engine,
                           "completed_segments": 0, "total_segments": total})
        for index in range(1, (total or 2) + 1):
            progress_callback({"primary_engine": engine, "completed_segments": index,
                               "total_segments": total, "processed_duration": index / 10})
        progress_callback({"primary_engine": engine, "phase": "organizing"})
        raise Done

    monkeypatch.setattr(extractor, "get_video_duration", lambda _: 600)
    monkeypatch.setattr(worker, "transcribe_v2", hear)
    monkeypatch.setattr(worker, "emit", lambda kind, **kw: events.append(dict(type=kind, **kw)))
    with pytest.raises(Done):
        worker._step_transcribe("extract_audio", "音频.wav", tmp_path / "text.json", "large-v2",
                                "standard", tmp_path, {"outputMode": "txt"}, None)
    states = [main.job_state.build_public_task_state({
        **main._running_fields_from_message(e), "status": "running",
        "config": {"outputMode": "txt", "source_language": "zh"}
    }) for e in events]
    listening = [s for s in states if s.get("substage") == "recognizing_speech"]
    assert [s["completed_segments"] for s in listening] == list(range((total or 2) + 1))
    assert all(s["total_segments"] == total for s in listening)
    assert all("音频" not in s["display_message"] for s in listening)
    suffix = f"1 / {total} 段" if total else "1 段"
    assert listening[1]["display_message"] == listening[1]["current_action"] == f"正在听写 · 已完成 {suffix}"
    assert "total_segments" not in states[-1] and "completed_segments" not in states[-1]


def test_whisper_final_count_comes_from_returned_segments(monkeypatch):
    from backend import transcriber_v2 as tv
    from backend.core import whisper_runner
    updates = []

    def transcribe(*args, progress_callback, **kwargs):
        progress_callback({"phase": "recognizing_speech", "whisper_attempt": 1})
        segments = [whisper_runner.WhisperSegment(start=0, end=2, text="你好", words=[])]
        return segments, SimpleNamespace(duration=2)

    monkeypatch.setattr(tv, "transcribe_whisper", transcribe)
    monkeypatch.setattr(tv, "release_whisper_model", lambda: None)
    tv._run_full_whisper("fake.wav", "large-v2", SimpleNamespace(language="zh"), 0, [], 0, updates.append)
    assert updates[-2]["completed_segments"] == updates[-2]["total_segments"] == 1
    assert updates[-1]["phase"] == "organizing"


def test_retry_custom_folder_after_settings_write_failure(tmp_path, monkeypatch):
    from backend import config_manager as cm
    parent = tmp_path.resolve() / "用户自选"
    parent.mkdir()
    chosen = cm.validate_output_choice(str(parent))
    with monkeypatch.context() as failure:
        failure.setattr(cm, "_write_config_data", Mock(side_effect=OSError("磁盘已满")))
        with pytest.raises(OSError):
            cm.save_config({"savePath": chosen})
    assert cm.validate_output_choice(str(parent)) == chosen
    cm.save_config({"savePath": chosen})
    assert cm.validate_output_choice(chosen) == chosen
    assert not list(Path(chosen).iterdir())


def test_single_large_member_has_no_file_count_jump(tmp_path):
    from zipfile import ZipFile
    from backend import prepare_manager as pm
    wheel = tmp_path / "single.whl"
    with ZipFile(wheel, "w") as z:
        z.writestr("torch/lib/cuda.dll", b"x" * 10 * 1024**2)
    steps = [0]

    class State(dict):
        def __setitem__(self, key, value):
            if key == "progress":
                steps.append(value)
            super().__setitem__(key, value)

    pm._extract_cuda_wheel(wheel, tmp_path, None, State())
    assert steps[-1] == 100
    assert max(b - a for a, b in zip(steps, steps[1:])) <= 11


@pytest.mark.parametrize("preexisting", [True, False])
def test_output_retry_preserves_existing_directory_and_added_files(tmp_path, monkeypatch, preexisting):
    from backend import config_manager as cm
    parent = tmp_path.resolve() / "自选"
    parent.mkdir()
    choice = cm.validate_output_choice(str(parent))
    folder = Path(choice)
    if preexisting:
        cm.save_config({"savePath": choice})
        cm.save_config({"savePath": ""})

    def fail(_):
        if not preexisting:
            (folder / "我的文件").write_bytes(b"mine")
        raise OSError("保存失败")

    monkeypatch.setattr(cm, "_write_config_data", fail)
    with pytest.raises(OSError):
        cm.save_config({"savePath": choice})
    assert folder.is_dir()
    if not preexisting:
        assert (folder / "我的文件").read_bytes() == b"mine"


@pytest.mark.parametrize("enabled", [True, False])
def test_hardware_api_reuses_desktop_gpu_check_without_model_imports(monkeypatch, tmp_path, enabled):
    from backend.core import hardware_detector as hw
    import sys
    monkeypatch.setattr(main, "is_frozen", lambda: True)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(hw, "_detect_platform", lambda: "windows")
    monkeypatch.setattr(hw, "_detect_ram_gb", lambda: 16)
    monkeypatch.setattr(hw, "bundle_root", lambda: tmp_path)
    monkeypatch.setattr(hw, "_detect_nvidia_display", lambda: True)
    monkeypatch.setattr(hw, "windows_cuda_device_identity", lambda: ("0, GPU-example, 555.1",))
    monkeypatch.setattr(model_registry, "cuda_startup_result",
                        {"status": "enabled" if enabled else "not_installed", "reason": None})
    monkeypatch.setattr(hw, "torch_cuda_available", lambda: pytest.fail("不能预加载 PyTorch"))
    monkeypatch.setattr(hw, "probe_whisper_runtime", lambda: pytest.fail("不能预加载 Whisper"))
    libs = tmp_path / hw.WHISPER_CUDA_DIR
    libs.mkdir()
    for name in hw.WHISPER_CUDA_DLLS:
        (libs / name).touch()
    result = main.hardware()
    assert result["torch_cuda_available"] is enabled
    assert result["whisper_cuda_available"] and result["has_gpu"]
    (libs / hw.WHISPER_CUDA_DLLS[0]).unlink()
    assert not main.hardware()["whisper_cuda_available"]


def test_install_verification_seeds_the_next_start_and_old_sha_manifests_still_work(data, monkeypatch):
    import sys
    from backend import desktop_entry as entry, prepare_manager as pm
    from backend.core import hardware_detector as hw
    version = "2.12.0+cpu"
    tag = entry.cuda_runtime_compat_tag(version)
    monkeypatch.setattr(model_registry, "CUDA_TAG", tag)
    root = data / "cuda-runtime"
    folder = root / tag
    package = folder / "site-packages/torch"
    (package / "lib").mkdir(parents=True)
    init = package / "__init__.py"
    init.write_bytes(b"legacy")
    proof = runtime_paths.managed_receipt(init)
    pm._save_cuda_manifest(folder, dict(schema_version=1, compat_tag=tag, ready=True, files=[proof]))
    assert pm._inspect_cuda({"available": True, "ready": True}, folder) is None
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(entry, "is_frozen", lambda: True)
    monkeypatch.setattr(entry, "_cuda_startup_result", {})
    monkeypatch.setattr(entry.importlib.metadata, "version", lambda _: version)
    monkeypatch.setattr(hw, "windows_cuda_device_identity", lambda: ("0, GPU-example, 555.1",))
    probe = Mock()
    monkeypatch.setattr(entry, "probe_cuda_runtime", probe)
    monkeypatch.setattr(entry, "_load_external_torch", lambda *_a, **_kw: pytest.fail("首页加载了 torch"))
    entry.remember_verified_cuda(folder, tag)
    assert entry._mount_windows_cuda_runtime()
    probe.assert_not_called()
    archive = root / entry._PROBE_CACHE
    archive.unlink()
    assert entry._mount_windows_cuda_runtime()
    probe.assert_called_once_with()
    init.unlink()
    assert not entry._mount_windows_cuda_runtime()
    assert entry._cuda_startup_result["status"] == "incompatible"


def test_progress_snapshot_matches_polling_and_clears_on_engine_switch(tmp_path, monkeypatch):
    job_id = "ab5cc02133"
    job = tmp_path / job_id
    job.mkdir()
    meta = dict(status="running", run_id="r1", config={"source_language": "zh", "outputMode": "txt"})
    (job / "meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "JOBS", {job_id: dict(meta, id=job_id)})
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _: True)
    client = TestClient(main.app)

    def send(phase, done, total):
        snapshot = main._sync_job_from_worker_message(job_id, {
            "type": "transcription_progress", "run_id": "r1", "transcription_phase": phase,
            "completed_segments": done, "total_segments": total, "stage": "transcribe"})
        polled = client.get("/api/jobs/" + job_id).json()["state"]
        for key in ("completed_segments", "total_segments", "transcription_progress_revision"):
            assert snapshot.get(key) == polled.get(key)
        return snapshot

    first = send("recognizing_speech", 2, 5)
    assert (first["completed_segments"], first["total_segments"]) == (2, 5)
    assert "completed_segments" not in send("preparing_recognition", 0, None)
    second = send("recognizing_speech", 1, None)
    assert second["completed_segments"] == 1 and second["total_segments"] is None
    assert "total_segments" not in json.loads((job / "meta.json").read_text())

