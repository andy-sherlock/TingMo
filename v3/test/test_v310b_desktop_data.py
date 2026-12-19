"""第三波会话 4 的离线回归。"""
import errno
import hashlib
import json
import subprocess
from types import SimpleNamespace
from pathlib import Path
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from backend import (
    config_manager, desktop_entry, main, model_registry, output_artifacts,
    prepare_manager, runtime_paths,
)


def test_fresh_settings_use_tingmo_and_legacy_projects_keep_their_location(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    legacy = tmp_path / ".video-subber"
    (legacy / "logs").mkdir(parents=True)
    assert runtime_paths.settings_root() == tmp_path / ".tingmo"
    (legacy / "projects").mkdir()
    (legacy / "config.json").write_text('{"outputMode":"srt"}', encoding="utf-8")
    monkeypatch.setattr(config_manager, "CONFIG_PATH", runtime_paths.settings_root() / "config.json")
    assert config_manager.CONFIG_PATH == legacy / "config.json"
    assert config_manager.load_config()["outputMode"] == "srt"


@pytest.fixture
def data_api(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(config_manager, "CONFIG_PATH", tmp_path / "home" / ".tingmo" / "config.json")
    monkeypatch.setattr(model_registry, "windows_nvidia_available", lambda: False)
    monkeypatch.setattr(main, "JOBS_DIR", runtime_paths.data_root() / "jobs")
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main, "JOBS", {})
    return TestClient(main.app, base_url="http://localhost", raise_server_exceptions=False,
                      headers={"x-video-subber-action": "change-data-directory"})


def test_output_choice_and_save_update_actual_path(data_api, tmp_path):
    default = data_api.get("/api/data-directory").json()["output"]
    parent = tmp_path / "视频"
    parent.mkdir()
    old_file = parent / "原片.mp4"
    old_file.write_bytes(b"original")
    config_manager.save_config({"savePath": str(parent)})  # 旧版直接使用父目录
    selected = parent / "听墨成品"
    choose = "/api/data-directory/output"
    assert data_api.post(choose, json={"path": str(parent)}).json() == {"savePath": str(selected)}
    assert data_api.get("/api/data-directory").json()["output"] == str(parent)
    assert data_api.put("/api/config", json={"savePath": str(selected)}).json() == {"ok": True}
    assert data_api.get("/api/data-directory").json()["output"] == str(selected)
    assert data_api.post(choose, json={"path": str(selected)}).json() == {"savePath": str(selected)}
    assert data_api.post(choose, json={"path": ""}).json() == {"savePath": ""}
    assert data_api.put("/api/config", json={"savePath": ""}).json() == {"ok": True}
    assert data_api.get("/api/data-directory").json()["output"] == default
    assert old_file.read_bytes() == b"original"


def test_output_choice_rejects_unowned_same_name_and_unwritable_parent(data_api, tmp_path, monkeypatch):
    parent = tmp_path / "个人视频"
    personal = parent / "听墨成品"
    personal.mkdir(parents=True)
    original = personal / "原片.mp4"
    original.write_bytes(b"original")
    choose = "/api/data-directory/output"
    assert data_api.post(choose, json={"path": str(parent)}).status_code == 400
    assert list(personal.iterdir()) == [original]
    blocked = tmp_path / "不可写"
    blocked.mkdir()
    def deny(_path):
        raise PermissionError
    monkeypatch.setattr(runtime_paths, "check_writable_directory", deny)
    assert data_api.post(choose, json={"path": str(blocked)}).status_code == 400
    assert not (blocked / "听墨成品").exists()


@pytest.mark.parametrize("status,stage,busy", [
    ("queued", "", True), ("running", "burn", True), ("running", "copy", True),
    ("interrupted", "burn", False), ("error", "download", False), ("done", "copy", False),
])
def test_active_jobs_busy_distinguishes_live_work_from_recoverable_cards(
        data_api, monkeypatch, status, stage, busy):
    entry = {"job_id": "current", "status": status, "stage": stage, "config": {}}
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {"current": entry})
    monkeypatch.setattr(main, "JOBS", {"current": dict(entry)})
    result = data_api.get("/api/active-jobs").json()
    assert result["busy"] is busy
    assert isinstance(result["jobs"], list)


def test_worker_spawn_failure_does_not_leave_a_busy_queue(data_api, tmp_path, monkeypatch):
    source = tmp_path / "原片.mp4"
    source.write_bytes(b"fake video")

    def fail_start(*_args, **_kwargs):
        raise OSError("模拟任务进程启动失败")

    monkeypatch.setattr(main.worker_manager, "start", fail_start)
    response = data_api.post("/api/jobs", json={"local_path": str(source), "config": {}})
    assert response.status_code == 500
    assert data_api.get("/api/active-jobs").json()["busy"] is False


def test_output_copy_keeps_backend_busy_until_task_is_saved(data_api, tmp_path, monkeypatch):
    from backend import worker

    source = tmp_path / "原片.mp4"
    source.write_bytes(b"fake video")
    parent = tmp_path / "自选成品盘"
    parent.mkdir()
    choice = data_api.post("/api/data-directory/output", json={"path": str(parent)}).json()
    assert data_api.put("/api/config", json=choice).status_code == 200
    monkeypatch.setattr(main.worker_manager, "start", lambda *_a, **_kw: None)
    config = {**choice, "outputMode": "srt"}
    job_id = data_api.post("/api/jobs", json={"local_path": str(source), "config": config}).json()["id"]
    job = main.JOBS_DIR / job_id
    run_id = main.JOBS[job_id]["run_id"]
    artifact = job / "原片.srt"
    artifact.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
    copy_with_progress = worker._copy_with_progress
    busy_route = "/api/active-jobs"

    def check_during_copy(local, target):
        main._sync_job_from_worker_message(job_id, {"type": "progress", "run_id": run_id,
                                                    "stage": "copy", "percent": 99})
        assert data_api.get(busy_route).json()["busy"] is True
        copy_with_progress(local, target)

    def announce():
        assert (Path(choice["savePath"]) / artifact.name).read_bytes() == artifact.read_bytes()
        from backend.core.checkpoint import Checkpoint
        meta = json.loads((job / "meta.json").read_text())
        digest = meta["file_hash"]
        ck = job / "cache" / digest[:12] / "checkpoint.json"
        Checkpoint(str(ck), str(source), input_hash=digest).save(
            "done", meta=meta["config"], run_id=run_id, output_mode="srt", result_srt=str(artifact))
        main._handle_worker_terminal(job_id, {"type": "done", "run_id": run_id, "result_srt": str(artifact)})

    monkeypatch.setattr(worker, "_copy_with_progress", check_during_copy)
    assert worker._deliver_outputs(job, config, run_id, srt_path=artifact, video_path=None,
                                   output_mode="srt", on_delivered=announce)
    assert data_api.get(busy_route).json() == {"jobs": [], "busy": False}
    opened = []
    monkeypatch.setattr(main, "_reveal_in_file_manager", opened.append)
    response = data_api.post(f"/api/jobs/{job_id}/output/reveal",
                             headers={"x-video-subber-action": "reveal-output"})
    assert response.json() == {"ok": True}
    assert opened == [Path(choice["savePath"])]


def test_default_output_is_shared_for_local_and_link(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_paths, "data_root", lambda: tmp_path / "data")
    cache = tmp_path / "jobs" / "j1"
    cache.mkdir(parents=True)
    artifact = {"srt": cache / "原片.srt"}
    expected = {"srt": tmp_path / "data" / "成品" / "原片.srt"}
    for source_path in (tmp_path / "原片.mp4", cache / "下载.mp4"):
        assert output_artifacts.saved_output_paths(
            {}, artifact, "srt", source_path=source_path, job_dir=cache,
        ) == expected


def test_previous_cache_root_still_resolves_existing_job(tmp_path, monkeypatch):
    previous = tmp_path / "previous"
    job = previous / "jobs" / "abc"
    job.mkdir(parents=True)
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "new" / "jobs")
    monkeypatch.setattr(main, "previous_data_roots", lambda: (previous,))
    assert main._validate_job_path("abc") == job


def test_gpu_prepare_is_optional_and_old_pack_is_upgrade(tmp_path, monkeypatch):
    monkeypatch.setattr(model_registry, "cuda_runtime_roots", lambda: (tmp_path,))
    monkeypatch.setattr(model_registry, "windows_nvidia_available", lambda: False)
    classify = model_registry.cuda_component_status
    assert classify().get("action") is None
    monkeypatch.setattr(model_registry, "windows_nvidia_available", lambda: True)
    (tmp_path / "py311-torch2.11-cu126").mkdir()
    assert classify().get("action") == "upgrade"


def test_gpu_unpack_uses_mount_whitelist_and_rejects_traversal(tmp_path):
    extract = prepare_manager._extract_cuda_wheel
    wheel = tmp_path / "torch.whl"
    target = tmp_path / "stage"
    target.mkdir()
    with ZipFile(wheel, "w") as archive:
        archive.writestr("torch/__init__.py", "")
        archive.writestr("torch/lib/torch_cuda.dll", "dll")
        archive.writestr("torch-2.12.0+cu126.dist-info/WHEEL", "metadata")
        archive.writestr("third_party/never.py", "")
    extract(wheel, target, None)
    assert (target / "torch/lib/torch_cuda.dll").is_file()
    assert not (target / "third_party").exists()
    with ZipFile(wheel, "a") as archive:
        archive.writestr("torch/../../escape.py", "")
    with pytest.raises((ValueError, OSError)):
        extract(wheel, target, None)


def test_desktop_picker_and_drop_submit_the_real_path():
    frontend = (Path(__file__).resolve().parents[1] / "frontend/index.html").read_text()
    assert "desktop_pick_video" in frontend
    assert "tauri://drag-drop" in frontend
    assert "State.desktopSourcePath||State.localPath" in frontend



def test_nvidia_free_prepare_does_not_queue_or_start_download(tmp_path, monkeypatch):
    manager = prepare_manager
    monkeypatch.setattr(manager, "_prepare", {"running": False})
    monkeypatch.setattr(manager, "_repair_state", {})
    monkeypatch.setattr(model_registry, "windows_nvidia_available", lambda: False)
    monkeypatch.setattr(manager, "assess_environment",
                        lambda _model: {"missing": [], "ready": list(manager.MODEL_ORDER), "unfixable": []})
    monkeypatch.setattr(manager, "_start_thread", lambda *_a: pytest.fail("没有需要下载的内容"))
    assert manager.start_prepare()["queued"] == []
    assert manager.start_prepare(cuda_only=True)["queued"] == []


def test_upgrade_menu_is_exposed_in_startup_environment(monkeypatch):
    monkeypatch.setattr(main, "_startup_status", ("checking", None))
    monkeypatch.setattr(main, "check_all", lambda: {})
    monkeypatch.setattr(main, "health_summary_line", lambda _env: "")
    monkeypatch.setattr(main, "missing_checks", lambda _env: [])
    monkeypatch.setattr(model_registry, "cuda_component_status",
                        lambda: {"available": True, "ready": False, "action": "upgrade"})
    main._run_startup_checks()
    assert main._startup_status[1]["cuda_component"]["action"] == "upgrade"


def test_environment_distinguishes_fresh_partial_and_damaged_model_files(data_api, tmp_path, monkeypatch):
    models = tmp_path / "models"
    monkeypatch.setattr(model_registry, "MODELS_ROOT", models)
    monkeypatch.setattr(prepare_manager.model_manager, "MODEL_ROOT", models / "whisper")
    environment = {
        "ffmpeg": {"installed": True},
        "whisper": {"installed_pkg": True, "model_ready": False, "models": []},
        "qwen_asr": {"installed_pkg": True, "model_ready": False},
        "qwen_aligner": {"installed_pkg": True, "model_ready": False},
        "sensevoice": {"installed_pkg": True, "model_ready": False},
    }
    monkeypatch.setattr(main, "check_all", lambda: environment)
    voice = models / "qwen_asr"
    voice.mkdir(parents=True)
    (voice / ".msc").write_bytes(b"download metadata")
    (models / "qwen_fa").mkdir()

    def repair_status():
        return data_api.get("/api/env").json()["model_repair"]

    assert repair_status() == {"has_downloads": False, "targets": []}
    (voice / "config.json").write_text("{}", encoding="utf-8")
    assert repair_status() == {"has_downloads": True, "targets": []}
    (voice / "manifest.json").write_text('{"status":"ready"}', encoding="utf-8")
    assert repair_status() == {"has_downloads": True, "targets": ["qwen_asr"]}
    environment["qwen_asr"]["model_ready"] = True
    assert repair_status() == {"has_downloads": True, "targets": []}


def test_env_uses_the_selected_whisper_model_even_when_another_one_is_ready(data_api, tmp_path, monkeypatch):
    model_manager = prepare_manager.model_manager
    monkeypatch.setattr(model_manager, "MODEL_ROOT", tmp_path / "whisper")
    monkeypatch.setattr(model_registry, "MODELS_ROOT", tmp_path / "models")
    monkeypatch.setattr(main, "check_all", lambda: {"whisper": {
        "installed_pkg": True, "installed": True, "model_ready": True,
        "runtime_ready": True, "models": ["large-v3"],
    }})
    selected = model_registry.get_entry("whisper", "large-v2")
    selected["local_dir"].mkdir(parents=True)
    selected["manifest_path"].write_text('{"status":"ready"}', encoding="utf-8")

    environment = data_api.get("/api/env").json()
    assert environment["whisper"]["model_ready"] is False
    assert environment["model_repair"] == {"has_downloads": True, "targets": ["whisper"]}

    assert data_api.put("/api/config", json={"model": "large-v3"}).status_code == 200
    environment = data_api.get("/api/env").json()
    assert environment["whisper"]["model_ready"] is True
    assert environment["model_repair"] == {"has_downloads": True, "targets": []}


def test_unknown_whisper_model_does_not_enter_the_prepare_queue(monkeypatch):
    monkeypatch.setattr(prepare_manager, "_prepare", {"running": False})
    monkeypatch.setattr(prepare_manager, "_start_thread", lambda *_a: pytest.fail("无效型号不能开始准备"))
    assert prepare_manager.start_prepare("不存在的型号") == {"error": "所选语音识别模型不可用，请重新选择。"}
    assert prepare_manager._prepare["running"] is False


def test_prepare_failure_keeps_reason_and_retry_mode_after_queue_finishes(monkeypatch):
    registry = model_registry
    manager = prepare_manager
    reason = "下载源缺少安装信息"
    monkeypatch.setattr(manager, "_prepare", {"running": False})
    monkeypatch.setattr(manager, "_repair_state", {})
    monkeypatch.setattr(manager, "_start_thread", lambda fn, *args: fn(*args))
    monkeypatch.setattr(registry, "cuda_component_status",
                        lambda: {"available": True, "ready": False, "action": "upgrade"})
    monkeypatch.setattr(manager, "_model_runtime_status",
                        lambda *args: {"size_bytes": 1000, "progress": 100})

    def fail(key):
        assert key == registry.CUDA_KEY
        manager._prepare["states"][key] = {"state": {"error": reason}}

    monkeypatch.setattr(manager, "_download_one", fail)
    manager.start_prepare(cuda_only=True)
    status = manager.get_prepare_status()
    assert status["running"] is False
    assert status["cuda_only"] is True
    assert status["failures"] == [{"key": registry.CUDA_KEY, "message": "显卡组件安装失败：" + reason}]

    monkeypatch.setattr(registry, "cuda_component_status",
                        lambda: {"available": True, "ready": True, "action": None})
    manager.start_prepare(cuda_only=True)
    assert manager.get_prepare_status()["failures"] == []


def test_prepare_records_crashed_whisper_download_without_waiting_for_a_browser_poll(monkeypatch):
    manager = prepare_manager
    model_manager = manager.model_manager
    state = {"downloading": True}
    process = SimpleNamespace(exitcode=7, is_alive=lambda: False)
    monkeypatch.setattr(manager, "_prepare", {
        "stop": False, "whisper_model_id": "large-v2", "states": {},
    })
    monkeypatch.setattr(model_manager, "_downloads", {
        "large-v2": {"process": process, "state": state},
    })
    monkeypatch.setattr(model_manager, "start_download", lambda _mid: {"ok": True})
    monkeypatch.setattr(manager.time, "sleep", lambda _delay: pytest.fail("下载进程已退出，不能继续等待"))
    assert "意外中止" in manager._download_one("whisper")
    assert state["downloading"] is False


def test_cuda_only_preparation_progress_counts_only_the_downloaded_wheel(monkeypatch):
    registry = model_registry
    key = registry.CUDA_KEY
    monkeypatch.setattr(prepare_manager, "_prepare", {
        "running": True, "queue": [key], "current": key, "index": 0, "unfixable": [],
        "states": {key: {"state": {"progress": 40, "total_bytes": 2_500_000_000, "downloading": True}}},
    })
    monkeypatch.setattr(registry, "cuda_component_status", lambda: {"available": True, "ready": False})
    monkeypatch.setattr(prepare_manager, "_model_runtime_status",
                        lambda *args: {"size_bytes": 3_000_000_000, "progress": 100})
    status = prepare_manager.get_prepare_status()
    assert status["percent"] == status["overall_percent"] == 40
    assert status["models"][key]["size_bytes"] == 2_500_000_000


@pytest.mark.parametrize("outcome", ["hash_mismatch", "cancelled", "probe_failed", "probe_timeout", "old_busy", "ready"])
def test_cuda_upgrade_publishes_only_verified_wheel_before_old_cleanup(tmp_path, monkeypatch, outcome):
    from modelscope.hub import file_download, snapshot_download

    registry = model_registry
    data_root = tmp_path / "data"
    cuda_root = data_root / "cuda-runtime"
    monkeypatch.setattr(runtime_paths, "data_root", lambda: data_root)
    monkeypatch.setattr(runtime_paths, "previous_data_roots", lambda: ())
    old = cuda_root / "py311-torch2.11-cu126"
    old.mkdir(parents=True)
    (old / "manifest.json").write_text(json.dumps(
        {"schema_version": 1, "ready": True, "compat_tag": old.name,
         "files": ["torch/lib/old.dll"]}), encoding="utf-8")
    codes = old / "site-packages/torch/lib/old.dll"
    codes.parent.mkdir(parents=True)
    codes.write_bytes(b"old")
    windows_metadata = codes.with_name("Thumbs.db")
    windows_metadata.write_bytes(b"Windows metadata")
    sample = tmp_path / "fixture.whl"
    with ZipFile(sample, "w") as wheel:
        wheel.writestr("torch/__init__.py", "")
        wheel.writestr("torch/lib/torch_cuda.dll", "dll")
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    monkeypatch.setattr(registry, "CUDA_WHEEL_SHA256", "0" * 64 if outcome == "hash_mismatch" else digest)
    from threading import Event
    stop = Event()

    downloads = []

    def fetch_manifest(*, model_id, file_path, local_dir):
        assert (model_id, file_path) == (registry.CUDA_REPO, "manifest.json")
        downloads.append(file_path)
        path = Path(local_dir) / file_path
        path.write_text(json.dumps({"compatibility_tag": registry.CUDA_TAG}), encoding="utf-8")
        return str(path)

    def fetch_wheel(*, model_id, local_dir, allow_patterns, progress_callbacks):
        assert model_id == registry.CUDA_REPO
        assert allow_patterns == [f"wheels/{registry.CUDA_WHEEL}"]
        assert downloads == ["manifest.json"]
        assert codes.read_bytes() == b"old"
        assert desktop_entry.find_cuda_extension(registry.CUDA_TAG) is None
        downloads.append(allow_patterns[0])
        wheel = Path(local_dir) / allow_patterns[0]
        wheel.parent.mkdir()
        wheel.write_bytes(sample.read_bytes())
        total = wheel.stat().st_size
        progress_callbacks[0](wheel.name, total).update(total)
        assert state["progress"] == 99
        assert state["total_bytes"] == total
        if outcome == "cancelled":
            stop.set()

    monkeypatch.setattr(file_download, "model_file_download", fetch_manifest)
    monkeypatch.setattr(snapshot_download, "snapshot_download", fetch_wheel)
    def check_handles(entries):
        if entries[0][0] == old and outcome == "old_busy":
            exc = PermissionError(errno.EACCES, "受控共享锁", str(codes))
            exc.winerror = 32
            raise exc

    monkeypatch.setattr(prepare_manager, "_check_cuda_pack_handles", check_handles)
    probed = []

    def probe(folder):
        probed.append(folder)
        assert codes.read_bytes() == b"old"
        assert folder == cuda_root / registry.CUDA_TAG
        assert json.loads((folder / "manifest.json").read_text()) == {
            "schema_version": 1, "ready": False, "compat_tag": registry.CUDA_TAG,
        }
        assert desktop_entry.find_cuda_extension(registry.CUDA_TAG) is None
        assert state["cuda_phase"] == "probe"
        if outcome == "probe_failed":
            raise RuntimeError("显卡探针失败")
        if outcome == "probe_timeout":
            raise subprocess.TimeoutExpired(["--probe-cuda-runtime"], 60)

    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", probe)
    from backend import runtime_paths as _rp
    monkeypatch.setattr(_rp, "windows_path_is_private", lambda _p: True)
    state = {}
    prepare_manager._download_cuda_runtime(registry.CUDA_KEY, state, stop)
    installed = desktop_entry.find_cuda_extension(registry.CUDA_TAG)
    assert bool(probed) == (outcome in ("probe_failed", "probe_timeout", "ready", "old_busy"))
    assert old.exists(), "主后台真正挂载成功之前保留旧包"
    if outcome in ("ready", "old_busy"):
        assert installed == cuda_root / registry.CUDA_TAG / "site-packages"
        assert state.get("progress") == 100
        prepare_manager._clean_old_cuda_packs(registry.CUDA_TAG)
    else:
        assert installed is None
        assert state.get("cancelled" if outcome == "cancelled" else "error")
        cached = cuda_root / ".downloads" / registry.CUDA_TAG / "wheels" / registry.CUDA_WHEEL
        assert cached.exists() == (outcome != "hash_mismatch")
        if outcome == "hash_mismatch":
            assert "完整性校验失败" in state["error"]
        if outcome == "probe_timeout":
            assert state["error"] == "检查显卡用时过长，请稍后重试。"
            assert "NVIDIA 驱动" not in state["error"]
    assert old.exists() == (outcome != "ready")
    if old.exists():
        assert codes.read_bytes() == b"old"
        assert windows_metadata.read_bytes() == b"Windows metadata"


def test_cuda_prepare_reuses_a_verified_wheel_with_missing_local_manifest(tmp_path, monkeypatch):
    from modelscope.hub import file_download, snapshot_download
    from threading import Event

    registry = model_registry
    cuda_root = tmp_path / "cuda-runtime"
    download = cuda_root / ".downloads" / registry.CUDA_TAG
    wheel = download / "wheels" / registry.CUDA_WHEEL
    wheel.parent.mkdir(parents=True)
    with ZipFile(wheel, "w") as archive:
        archive.writestr("torch/__init__.py", "")
        archive.writestr("torch/lib/mock.dll", "dll")
    monkeypatch.setattr(runtime_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(runtime_paths, "previous_data_roots", lambda: ())
    monkeypatch.setattr(registry, "CUDA_WHEEL_SHA256", hashlib.sha256(wheel.read_bytes()).hexdigest())
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", lambda _: None)

    def no_network(**_kwargs):
        pytest.fail("旧版本已下完的 wheel 通过指纹校验后应该断网也能安装")

    monkeypatch.setattr(file_download, "model_file_download", no_network)
    monkeypatch.setattr(snapshot_download, "snapshot_download", no_network)
    state = {}
    prepare_manager._download_cuda_runtime(registry.CUDA_KEY, state, Event())
    assert state.get("progress") == 100, state
    assert state["cuda_reused_wheel"] is True
    assert desktop_entry.find_cuda_extension(registry.CUDA_TAG) == cuda_root / registry.CUDA_TAG / "site-packages"


@pytest.mark.parametrize("failure, expected", [
    ("remote_missing", "下载源缺少安装信息"),
    ("local_missing", "没能保存显卡组件的安装信息"),
    ("invalid_json", "下载源的显卡安装信息有误"),
    ("sdk_bad_hash", "显卡组件的安装信息校验没通过"),
    ("wrong_tag", "显卡安装包与当前版本的听墨不匹配"),
    ("network", "无法连接到下载服务器"),
])
def test_cuda_manifest_failure_does_not_start_wheel(tmp_path, monkeypatch, failure, expected):
    from modelscope.hub import file_download, snapshot_download
    from modelscope.hub.errors import FileDownloadError, NotExistError
    from requests.exceptions import ConnectionError
    from threading import Event

    monkeypatch.setattr(model_registry, "cuda_runtime_roots", lambda: (tmp_path,))
    wheel_requests = []

    def fetch_manifest(*, model_id, file_path, local_dir):
        if failure == "remote_missing":
            raise NotExistError("manifest.json missing on ModelScope")
        if failure == "network":
            raise ConnectionError("connection refused")
        if failure == "sdk_bad_hash":
            raise FileDownloadError("File manifest.json hash validation failed after 3 attempts")
        path = Path(local_dir) / file_path
        if failure != "local_missing":
            path.write_text("not json" if failure == "invalid_json" else "{}", encoding="utf-8")
        return str(path)

    monkeypatch.setattr(file_download, "model_file_download", fetch_manifest)
    monkeypatch.setattr(snapshot_download, "snapshot_download", lambda **kw: wheel_requests.append(kw))
    state = {}
    prepare_manager._download_cuda_runtime(model_registry.CUDA_KEY, state, Event())
    assert expected in state["error"]
    assert wheel_requests == []


@pytest.mark.parametrize("per_user_install", [False, True])
def test_windows_unwritable_data_stops_instead_of_leaving_install_root(tmp_path, monkeypatch, per_user_install):
    user = tmp_path / "Local"
    root = (user if per_user_install else tmp_path / "Program Files") / "TingMo"
    data = root / "Data"
    data.mkdir(parents=True)
    (root / "App").mkdir()
    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: data)
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda _: True)
    monkeypatch.setattr(config_manager, "load_config", lambda: {"savePath": ""})
    def deny_write(path):
        assert path.is_relative_to(data)
        raise PermissionError(path)
    monkeypatch.setattr(runtime_paths, "check_writable_directory", deny_write)
    status = config_manager.data_directory_status(include_cuda=False)
    assert status["fixed_root"] and status["root"] == str(data)
    assert "无法写入" in status["error"] and "可写位置" in status["error"]
    assert not (user / "TingMo-data").exists()


def test_switch_root_reuses_old_models_tasks_and_delivered_directory(tmp_path, monkeypatch):
    home = tmp_path / "home"
    legacy = home / ".video-subber"
    selected = tmp_path / "new"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(config_manager, "CONFIG_PATH", legacy / "config.json")
    monkeypatch.setattr(main, "JOBS_DIR", legacy / "jobs")
    monkeypatch.setattr(main, "JOBS", {})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    old_model = legacy / "models" / "sensevoice"
    old_model.mkdir(parents=True)
    (old_model / "model.pt").write_bytes(b"existing model")
    model_registry.write_manifest_v2("sensevoice")

    job_dir = legacy / "jobs" / "saved"
    job_dir.mkdir(parents=True)
    srt = job_dir / "片段.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
    product = legacy / "成品"
    product.mkdir()
    (product / srt.name).write_bytes(srt.read_bytes())
    output_artifacts.record_output_folder(job_dir, "run", product)
    (job_dir / "meta.json").write_text(json.dumps({
        "status":"done", "run_id":"run", "result_run_id":"run", "file_hash":"hash",
        "output_ready":True, "result_srt":str(srt), "config":{"outputMode":"srt"},
    }))
    from test import completed_test_job
    completed_test_job(job_dir, run_id="run", document=srt, folder=product)
    request = SimpleNamespace(headers={
        "host":"localhost", "x-video-subber-action":"change-data-directory",
    })
    status = main.change_data_directory({"root": str(selected)}, request)
    assert status["output"] == str(selected / "成品")
    assert main._new_job_dir()[1].parent == selected / "jobs"
    assert model_registry.resolve_model_path("sensevoice") == str(old_model)
    main._scan_jobs_into_index()
    assert main.GLOBAL_HASH_INDEX
    assert main._validate_job_path("saved") == job_dir

    opened = []
    monkeypatch.setattr(main, "_reveal_in_file_manager", opened.append)
    request.headers["x-video-subber-action"] = "reveal-output"
    assert main.reveal_job_output("saved", request) == {"ok": True}
    assert opened == [product]


def test_read_only_directory_is_reported_before_queueing(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(config_manager, "CONFIG_PATH", tmp_path / "config.json")
    write_test = runtime_paths.check_writable_directory

    def check(path):
        if path.name == "models":
            raise PermissionError(path)
        write_test(path)

    monkeypatch.setattr(runtime_paths, "check_writable_directory", check)
    monkeypatch.setattr(prepare_manager, "start_prepare", lambda *_a, **_k: pytest.fail("目录不可写时不能下载"))
    status = main.api_prepare({})
    assert status.status_code == 400
    assert "模型与组件无法保存到这个文件夹" in json.loads(status.body)["error"]


def test_manually_moved_cache_keeps_internal_paths_and_external_original(tmp_path, monkeypatch):
    from shutil import move

    home = tmp_path / "home"
    legacy = home / ".video-subber"
    selected = tmp_path / "new"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(config_manager, "CONFIG_PATH", legacy / "config.json")
    monkeypatch.setattr(main, "JOBS_DIR", legacy / "jobs")
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    external = tmp_path / "原片.mp4"
    external.write_bytes(b"original")

    job = legacy / "jobs" / "moved"
    job.mkdir(parents=True)
    cached = job / "链接下载.mp4"
    cached.write_bytes(b"downloaded")
    result = job / "字幕.srt"
    result.write_text("1\n00:00:00,000 --> 00:00:01,000\n字幕\n", encoding="utf-8")
    config = {"outputMode": "srt"}
    (job / "meta.json").write_text(json.dumps({
        "file_hash": "hash", "source_path": str(cached), "result_srt": str(result),
        "status": "done", "config": config, "run_id": "run", "result_run_id": "run",
    }))
    old_output = legacy / "成品"
    old_output.mkdir()
    (old_output / result.name).write_bytes(result.read_bytes())
    from test import completed_test_job
    completed_test_job(job, run_id="run", document=result, folder=old_output)

    other = legacy / "jobs" / "local"
    other.mkdir()
    (other / "meta.json").write_text(json.dumps({
        "file_hash": "local", "source_path": str(external), "status": "interrupted", "config": config,
    }))
    selected.mkdir()
    move(legacy / "jobs", selected / "jobs")
    move(old_output, selected / "成品")
    request = SimpleNamespace(headers={
        "host": "localhost", "x-video-subber-action": "change-data-directory",
    })
    main.change_data_directory({"root": str(selected)}, request)

    moved_job = selected / "jobs" / job.name
    meta = json.loads((moved_job / "meta.json").read_text())
    assert meta["source_path"] == str(moved_job / cached.name)
    assert meta["result_srt"] == str(moved_job / result.name)
    assert main._saved_output_target(meta, meta, moved_job) == selected / "成品"
    other_meta = json.loads((selected / "jobs/local/meta.json").read_text())
    assert other_meta["source_path"] == str(external)


def test_health_responds_while_local_video_read_is_paused(tmp_path, monkeypatch):
    import asyncio
    import threading

    import httpx

    source = tmp_path / "大视频.mp4"
    source.touch()
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "_require_license", lambda: None)
    monkeypatch.setattr(main, "_start_new_job", lambda *_: {"id": "local"})

    def slow_hash(_):
        started.set()
        release.wait(1)
        return "digest"

    monkeypatch.setattr(main, "_hash_local_file", slow_hash)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                     base_url="http://127.0.0.1") as client:
            submitted = asyncio.create_task(client.post("/api/jobs", json={"local_path": str(source)}))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                result = await client.get("/api/health")
                assert result.status_code == 200
                assert not submitted.done(), "健康接口应在原片读盘结束之前返回"
            finally:
                release.set()
                await submitted

    asyncio.run(check())



@pytest.mark.parametrize("state,verified,expected_action,expected_status", [
    ("probe_failed", False, "upgrade", "probe_failed"),
    ("load_failed", True, None, "restart_required"),
    ("enabled", False, None, "enabled"),
])
def test_cuda_environment_follows_actual_startup_and_only_enabled_cleans(
    tmp_path, monkeypatch, state, verified, expected_action, expected_status,
):
    registry = model_registry
    root = tmp_path / "cuda-runtime"
    root.mkdir()
    (root / "py311-torch2.11-cu126").mkdir()
    monkeypatch.setattr(registry, "cuda_runtime_roots", lambda: (root,))
    monkeypatch.setattr(registry, "windows_nvidia_available", lambda: True)
    monkeypatch.setattr(desktop_entry, "find_cuda_extension", lambda _tag: root / registry.CUDA_TAG)
    monkeypatch.setattr(registry, "cuda_installation_verified", verified)
    monkeypatch.setattr(registry, "cuda_startup_result", {
        "status": state, "reason": None if state == "enabled" else "显卡启动失败",
        "compat_tag": registry.CUDA_TAG if state == "enabled" else None,
    })
    monkeypatch.setattr(main, "check_all", lambda: {})
    monkeypatch.setattr(main, "_startup_status", ("checking", None))
    cleanup = []
    monkeypatch.setattr(prepare_manager, "_clean_old_cuda_packs", cleanup.append)
    main._run_startup_checks()
    reported = main._startup_status[1]["cuda_component"]
    assert reported["status"] == expected_status
    assert reported["action"] == expected_action
    assert reported["ready"] == (state == "enabled" or verified)
    if expected_status == "probe_failed":
        assert reported["reason"] == "显卡启动失败"
    assert cleanup == ([registry.CUDA_TAG] if state == "enabled" else [])


def test_frontend_does_not_hide_upgrade_after_gpu_probe_failure():
    from test.test_v310b_prepare_banner import _run_page

    result = _run_page("""
modelDownloads={prepare_action:'repair',prepare:{phase:'failed'}};
renderEnv({...base,cuda_component:{available:true,status:'probe_failed',action:'upgrade',reason:'探针超时'}});
const failed=screen();modelDownloads={prepare_action:null,prepare:{phase:'ready'}};
renderEnv({...base,cuda_component:{available:true,status:'enabled',action:null}});
console.log(JSON.stringify({failed,enabled:screen()}));
""")
    assert "超时" in result["failed"]["reason"]
    assert result["failed"]["button"] == "修复"
    assert "acceptPrepareState" not in result["failed"]["html"]
    assert "探针超时" in result["failed"]["cuda"]
    assert not result["enabled"]["visible"]
    assert "env-dot ok" in result["enabled"]["dots"].split('id="envStatecuda"')[1]
    assert "显卡组件</span>" in result["enabled"]["dots"]


def test_frontend_shows_gpu_probe_timeout_when_voice_model_is_missing():
    from test.test_v310b_prepare_banner import _run_page

    state = _run_page("""
const cuda={available:true,status:'probe_failed',action:'upgrade',reason:'检查显卡用时过长'};
modelDownloads={prepare_action:'repair',prepare:{issues:[{lamp_name:'语音识别',message:'模型缺失'}]}};
renderEnv({...base,whisper:absent,cuda_component:cuda});
console.log(JSON.stringify(screen()));
""")
    assert "语音识别" in state["reason"] and "检查显卡用时过长" in state["reason"]
    assert state["button"] == "修复" and "acceptPrepareState" not in state["html"]
    assert "detail" not in state
    assert state["cuda"].count("检查显卡用时过长") == 1
