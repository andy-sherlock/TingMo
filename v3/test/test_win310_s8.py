"""听墨 Windows 验包流程的离线回归。包内二进制仍须在 Windows 上另验。"""

import io
import json
import os
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend import desktop_entry, main, output_artifacts, runtime_paths, worker
from scripts import check_bundled_backend as smoke


def _private_access(monkeypatch, data):
    """只模拟 Windows 系统读出的账户和权限，仍由正式代码逐级判定。"""
    sid = "S-1-5-21-123-456-789-1001"

    def access(path):
        assert path.is_relative_to(data) and path.exists()
        return sid, {sid, "S-1-5-18", "S-1-5-32-544"}

    monkeypatch.setattr(runtime_paths, "_windows_account_sid", lambda: sid)
    monkeypatch.setattr(runtime_paths, "_windows_path_access", access)


@pytest.mark.parametrize("license_ok", [True, False])
def test_windows_bundle_invokes_real_delivery_before_server(tmp_path, monkeypatch, license_ok):
    resources = tmp_path / "资源"
    resources.mkdir()
    home = tmp_path / "真实临时目录"
    home.mkdir()
    alias = tmp_path / "短路径"
    alias.symlink_to(home, target_is_directory=True)
    monkeypatch.setattr(smoke.tempfile, "TemporaryDirectory", lambda **_: nullcontext(str(alias)))
    monkeypatch.setattr(sys, "argv", ["check_bundled_backend.py", str(resources)])
    monkeypatch.setattr(smoke, "os", SimpleNamespace(name="nt", environ={"SystemRoot": "C:\\Windows"},
                                                     pathsep=";"))
    monkeypatch.setattr(smoke.socket, "socket", lambda: nullcontext(Mock()))
    for name in ("check_windows_cuda_files", "prepare_mlx_check"):
        monkeypatch.setattr(smoke, name, Mock())
    media = tmp_path / "合成音.m4a"
    calls = []

    def sound(*_args):
        assert calls == ["inventory", "private", "owner", "license", "entry"]
        calls.append("sound")
        return media

    monkeypatch.setattr(smoke, "check_sound_map", sound)
    monkeypatch.setattr(smoke, "_use_current_user_as_windows_smoke_owner", lambda: calls.append("owner"))

    def inventory(backend, install, env):
        data = install.parent / "Data"
        assert not data.exists()
        _private_access(monkeypatch, data)
        calls.append("inventory")

    def create_private(data):
        assert calls == ["inventory"] and not data.exists()
        assert data == home / "听墨 测试安装" / "Data"
        data.mkdir()
        calls.append("private")

    monkeypatch.setattr(smoke, "_create_windows_private_test_directory", create_private)

    def run(command, *, env, **kwargs):
        data = Path(env["VSUB_INSTALL_DIR"]).parent / "Data"
        if command[1:] == ["--check-license-runtime"]:
            assert command[0] == resources / "backend-dist/tingmo-backend.exe"
            assert data == home / "听墨 测试安装" / "Data"
            calls.append("license")
            return SimpleNamespace(returncode=0 if license_ok else 1)
        assert command[1:] == ["--worker"]
        assert data.is_dir()
        calls.append("entry")
        return SimpleNamespace(returncode=1, stderr=b"Usage: python -m backend.worker <config.json>")

    monkeypatch.setattr(smoke, "check_uninstall_inventory", inventory)
    monkeypatch.setattr(smoke.subprocess, "run", run)

    def check(backend, home, env, sample):
        assert backend == resources / "backend-dist/tingmo-backend.exe"
        assert home == Path(env["USERPROFILE"]) == Path(env["HOME"])
        assert home.name == "真实临时目录"
        assert Path(env["VSUB_INSTALL_DIR"]) == home / "听墨 测试安装" / "App"
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        assert sample == media
        calls.append("delivery")

    monkeypatch.setattr(smoke, "check_document_delivery", check, raising=False)
    monkeypatch.setattr(smoke, "_start_isolated_popen", lambda *a, **kw: nullcontext(Mock()))
    monkeypatch.setattr(smoke, "_stop_process_tree", Mock())
    monkeypatch.setattr(smoke, "check_server", lambda *a, **kw: calls.append("server"))
    if not license_ok:
        with pytest.raises(RuntimeError, match="设备号"):
            smoke.main()
        assert calls == ["inventory", "private", "owner", "license"]
        return
    smoke.main()
    assert calls == ["inventory", "private", "owner", "license", "entry", "sound", "delivery", "server"]


@pytest.mark.parametrize("reason", ["existing", "outside", "shared"])
def test_bundle_private_data_refuses_untrusted_directory(tmp_path, monkeypatch, reason):
    app = tmp_path / "听墨 测试安装" / "App"
    app.mkdir(parents=True)
    data = app.parent / "Data"
    env = dict(HOME=str(tmp_path), VSUB_INSTALL_DIR=str(app), SystemRoot="C:\\Windows")
    if reason == "existing":
        data.mkdir()
        (data / "自放文件").write_bytes(b"keep")
    elif reason == "outside":
        env["VSUB_INSTALL_DIR"] = str(tmp_path.parent / "App")

    def create_private(path):
        assert reason == "shared" and path == data
        data.mkdir()

    monkeypatch.setattr(smoke, "_create_windows_private_test_directory", create_private)
    monkeypatch.setattr(runtime_paths, "_windows_account_sid", lambda: "S-1-5-21-1")
    monkeypatch.setattr(runtime_paths, "_windows_path_access",
                        lambda _: ("S-1-5-21-1", {"S-1-5-21-1", "S-1-1-0"}))
    with pytest.raises(RuntimeError, match="验包"):
        smoke._create_private_data(tmp_path, env)
    if reason == "existing":
        assert (data / "自放文件").read_bytes() == b"keep"
    elif reason == "outside":
        assert not data.exists()


def test_bundle_script_generates_and_resumes_from_the_workers_own_final(tmp_path, monkeypatch):
    """模拟包启动，实际执行入口、听写缓存校验、排版、磁盘交付、项目档和断点。"""
    backend = tmp_path / "backend-dist/tingmo-backend.exe"
    media = tmp_path / "人声 测试 (样本 1).m4a"
    media.write_bytes(b"synthetic media")
    env = smoke.isolated_env(tmp_path, tmp_path, 18966)
    app = tmp_path / "听墨" / "App"
    app.mkdir(parents=True)
    data = app.parent / "Data"
    data.mkdir()
    env["VSUB_INSTALL_DIR"] = str(app)
    _private_access(monkeypatch, data)
    # 让模拟权限同样拒绝 Python 3.12 Windows 的 0o700：它用 Owner Rights，
    # 而非安装器给当前账户的显式规则。项目档和定稿目录也走正式私有目录创建。
    mkdir = Path.mkdir
    access = runtime_paths._windows_path_access
    owner_rights_paths = set()

    def track_mkdir(path, mode=0o777, **kwargs):
        existed = path.exists()
        mkdir(path, mode, **kwargs)
        if not existed and mode == 0o700:
            owner_rights_paths.add(path)

    def windows_access(path):
        sid, allowed = access(path)
        if path in owner_rights_paths:
            allowed = (allowed - {sid}) | {"S-1-3-4"}
        return sid, allowed

    monkeypatch.setattr(Path, "mkdir", track_mkdir)
    monkeypatch.setattr(runtime_paths, "_windows_path_access", windows_access)
    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: data)
    original = str(tmp_path / "原始环境")
    monkeypatch.setenv("VSUB_INSTALL_DIR", original)
    monkeypatch.setattr(main, "JOBS_DIR", data / "jobs")
    monkeypatch.setattr(main, "LOG_DIR", data / "logs")
    for name in ("JOBS", "GLOBAL_HASH_INDEX", "JOB_ID_TO_HASH", "_PARTIAL_ACTION_LOCKS"):
        monkeypatch.setattr(main, name, {})
    starts = []
    snapshots = []

    def forbidden(*_a, **_kw):
        pytest.fail("验包不得调用识别或翻译模型")

    monkeypatch.setattr(worker, "transcribe_v2", forbidden)
    monkeypatch.setattr(worker, "_step_translate", forbidden)
    monkeypatch.setattr(worker, "_setup_file_log", lambda _: ("user", "debug"))
    monkeypatch.setattr(worker, "probe_media_streams", lambda _: {"has_audio": True, "has_video": False})
    monkeypatch.setattr(worker, "_step_extract_audio", lambda *_: (0, 0, "has_audio"))
    monkeypatch.setattr(worker, "_acquire_task_sound_map", lambda *a, **kw: (
        {"map_status": "ok", "map_input_identity": {}, "sampling_rate": 16000,
         "intervals": [{"start_sample": 0, "end_sample": 6400}]}, "cache"))

    def launch(command, **options):
        assert command[:2] == [backend, "--worker"]
        config = Path(command[2])
        assert os.environ["VSUB_INSTALL_DIR"] == original
        assert runtime_paths.owned_data_file(config)
        assert runtime_paths.owned_data_file(config.parent / "meta.json")
        values = json.loads(config.read_text(encoding="utf-8"))
        assert values["apiKeys"] == []
        assert config.parent.parent == data / "jobs"
        assert options["env"]["HOME"] == str(tmp_path)
        if values.get("_export_only"):
            assert not Path(values["video_path"]).exists()
            assert values["_resume_export_delivery"] is True
            assert values["_export_id"] == starts[-1][1]
        else:
            assert not (config.parent / ".exports").exists()
        starts.append((bool(values.get("_export_only")), options["env"]["VIDEO_SUBBER_RUN_ID"]))
        events = io.StringIO()
        with monkeypatch.context() as child:
            child.setattr(sys, "argv", ["tingmo-backend"])
            child.setattr(sys, "stdout", events)
            child.setattr(worker, "_real_stdout", events)
            child.setenv("VIDEO_SUBBER_RUN_ID", starts[-1][1])
            child.setenv("VSUB_INSTALL_DIR", options["env"]["VSUB_INSTALL_DIR"])
            assert desktop_entry.main(command[1:]) is None
        # 直接命令行的验包看不到父进程。这里用相同事件再查一次真实的保存与重开。
        job_id = config.parent.name
        meta = json.loads((config.parent / "meta.json").read_text(encoding="utf-8"))
        main.JOBS[job_id] = {"id": job_id, **meta}
        for line in events.getvalue().splitlines():
            event = json.loads(line)
            state = main._sync_job_from_worker_message(job_id, {**event, "run_id": meta["run_id"]})
            if event["type"] != "done":
                assert state["percent"] != 100
        main.JOBS.clear()
        assert runtime_paths.owned_data_file(config.parent / "meta.json")
        reopened = main.get_job(job_id, require_fresh=True)["state"]
        for key in ("status", "percent", "result", "actions"):
            assert reopened[key] == state[key]
        snapshots.append(reopened)
        return nullcontext(SimpleNamespace(
            returncode=0, communicate=lambda **_: (events.getvalue().encode(), b"")))

    monkeypatch.setattr(smoke, "_start_isolated_popen", launch)
    smoke.check_document_delivery(backend, tmp_path, env, media)
    assert [retry for retry, _ in starts] == [False, False, True]
    assert len({run for _, run in starts}) == 3
    assert [(s["status"], s["percent"]) for s in snapshots] == [
        ("done", 100), ("error", None), ("done", 100)]
    assert snapshots[1]["actions"]["resume_action"] == "save"
    numbered = data / "成品" / f"{media.stem} (2).txt"
    assert output_artifacts.owned_default_output(numbered)
    assert not output_artifacts.owned_default_output(data / "成品" / f"{media.stem}.txt")
    assert len(list((data / ".output-owners").glob("*.json"))) == 1
    assert len(list((data / "projects").glob("*.json"))) == 2
    for job in (data / "jobs").iterdir():
        assert runtime_paths.owned_data_file(data / "projects" / f"{job.name}.json")
        checkpoint, = job.glob("cache/*/checkpoint.json")
        assert runtime_paths.owned_data_file(checkpoint)
    assert not list(app.iterdir())


@pytest.mark.parametrize("reason", ["shared", "foreign", "receipt_failed"])
def test_bundle_rejects_untrusted_worker_input_before_launch(tmp_path, monkeypatch, reason):
    app = tmp_path / "听墨" / "App"
    app.mkdir(parents=True)
    data = app.parent / "Data"
    job = data / "jobs" / "1234567890"
    job.mkdir(parents=True)
    env = dict(smoke.isolated_env(tmp_path, tmp_path, 18966), VSUB_INSTALL_DIR=str(app))
    monkeypatch.delenv("VSUB_INSTALL_DIR", raising=False)
    _private_access(monkeypatch, data)
    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: runtime_paths.installation_dir().parent / "Data")
    config = job / "config.json"
    if reason == "shared":
        sid = runtime_paths._windows_account_sid()
        monkeypatch.setattr(runtime_paths, "_windows_path_access", lambda _: (sid, {sid, "S-1-1-0"}))
    elif reason == "foreign":
        config.write_bytes(b"keep")
    else:
        monkeypatch.setattr(runtime_paths, "record_managed_file", lambda *a, **kw: False)
    launch = Mock(side_effect=AssertionError("启动前必须先确认资料归属"))
    monkeypatch.setattr(smoke, "_start_isolated_popen", launch)
    with pytest.raises((PermissionError, RuntimeError)):
        smoke._run_document_worker(None, env, job, {"run_id": "abc", "run_kind": "normal"}, {})
    launch.assert_not_called()
    assert "VSUB_INSTALL_DIR" not in os.environ
    if reason == "foreign":
        assert config.read_bytes() == b"keep"
    elif reason == "shared":
        assert not list(job.iterdir())


def test_installed_worker_rejects_untrusted_log_parent_before_creating_task_log(tmp_path, monkeypatch):
    data = tmp_path / "Data"
    logs = data / "logs"
    logs.mkdir(parents=True)
    original = logs / "keep.txt"
    original.write_text("keep", encoding="utf-8")
    _private_access(monkeypatch, data)
    access = runtime_paths._windows_path_access

    def windows_access(path):
        owner, allowed = access(path)
        return (owner, allowed | {"S-1-1-0"}) if path == logs else (owner, allowed)

    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: data)
    monkeypatch.setattr(runtime_paths, "_windows_path_access", windows_access)
    monkeypatch.setattr(worker, "LOG_DIR", logs)
    monkeypatch.setattr(worker, "_file_handler_user", None)
    monkeypatch.setattr(worker, "_file_handler_debug", None)

    with pytest.raises(PermissionError, match="当前 Windows 账户"):
        worker._setup_file_log("new-task")

    assert list(logs.iterdir()) == [original]
    assert original.read_text(encoding="utf-8") == "keep"
