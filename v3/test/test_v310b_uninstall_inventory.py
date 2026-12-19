"""成品位置及卸载查询使用隔离目录和假任务。"""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import config_manager, desktop_entry, license_store, main, output_artifacts, runtime_paths
from backend.uninstall_inventory import build_inventory, cleanup_inventory


@pytest.fixture
def isolated_install(tmp_path, monkeypatch):
    home = tmp_path / "user"
    install = tmp_path / "install" / "TingMo"
    install.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(install))
    monkeypatch.setattr(config_manager, "CONFIG_PATH", home / ".tingmo" / "config.json")
    monkeypatch.setattr(license_store, "LICENSE_FILE_PATH", None)
    monkeypatch.setenv("APPDATA", str(home / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "Local"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "config"))
    monkeypatch.setattr(main, "JOBS_DIR", home / ".video-subber" / "jobs")
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main, "JOBS", {})
    client = TestClient(main.app, base_url="http://localhost", raise_server_exceptions=False,
                        headers={"x-video-subber-action": "change-data-directory"})
    return home, install, client


@pytest.fixture
def windows_install(isolated_install, monkeypatch):
    home, old, client = isolated_install
    app = old.parent / "App"
    app.mkdir()
    data = old.parent / "Data"
    data.mkdir()
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(app))
    monkeypatch.setattr(runtime_paths, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda p: True)
    monkeypatch.setattr(config_manager, "CONFIG_PATH", data / "settings/config.json")
    return home, data, client


def _managed(path, body=b"test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    assert runtime_paths.record_managed_file(path)
    return path


def _custom_all(inv):
    return cleanup_inventory({"snapshot": inv["snapshot"], "mode": "custom",
                              "selected": [item["id"] for item in inv["cleanup_targets"]],
                              "consent": []}, authorized=lambda: True)


def _inventory(capsys):
    assert desktop_entry.main(["--uninstall-inventory"]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    return json.loads(captured.out)


def test_uninstall_inventory_cli_is_read_only_and_skips_server_and_cuda(isolated_install, tmp_path):
    home, install, _ = isolated_install
    command = [sys.executable, "-m", "backend.desktop_entry", "--uninstall-inventory"]
    env = {**os.environ, "HOME": str(home), "USERPROFILE": str(home), "PYTHONIOENCODING": "ascii",
           "VSUB_INSTALL_DIR": str(install)}
    result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                            env=env, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert not result.stderr
    inventory = json.loads(result.stdout)
    assert inventory == {"schema_version": 2, "ready": False, "data_root": None,
                         "snapshot": "", "unresolved": [], "cleanup_targets": []}
    assert not home.exists()
    assert not list(install.iterdir())


def test_corrupt_inventory_never_authorizes_cleaning(windows_install, capsys, monkeypatch):
    config = _managed(config_manager.CONFIG_PATH, b'{"savePath":')

    def never_probe():
        pytest.fail("卸载清单不得启动显卡检查")

    monkeypatch.setattr(desktop_entry, "_mount_windows_cuda_runtime", never_probe)
    inventory = _inventory(capsys)
    assert not inventory["ready"] and not inventory["cleanup_targets"]
    assert inventory["unresolved"]
    with pytest.raises(ValueError):
        _custom_all(inventory)
    assert config.read_bytes() == b'{"savePath":'


def test_saved_output_history_survives_root_change_and_unrelated_saves(
        isolated_install, tmp_path, capsys):
    home, _, client = isolated_install
    old_default = Path(client.get("/api/data-directory").json()["output"])
    parent = tmp_path / "自选"
    parent.mkdir()
    assert client.post("/api/data-directory/output", json={"path": str(parent)}).status_code == 200
    custom = parent / "听墨成品"
    assert not _inventory(capsys)["cleanup_targets"]
    assert client.put("/api/config", json={"savePath": str(custom)}).status_code == 200
    assert client.put("/api/config", json={"style": {"size": 48}}).status_code == 200
    assert client.get("/api/config").json()["savePath"] == str(custom)
    assert client.put("/api/config", json={"savePath": str(custom), "_outputHistory": [str(home)]}).status_code == 200
    assert "_outputHistory" not in client.get("/api/config").json()
    assert client.put("/api/config", json={"savePath": ""}).status_code == 200
    new_root = tmp_path / "新数据盘"
    assert client.put("/api/data-directory", json={"root": str(new_root)}).status_code == 200
    current = new_root / "成品"
    inventory = _inventory(capsys)
    assert client.get("/api/data-directory").json()["output"] == str(current)
    history = config_manager._read_config_data()[config_manager.OUTPUT_HISTORY]
    assert {str(old_default), str(custom)} <= history.keys()
    assert str(home) not in history
    assert output_artifacts.output_folder_identity(custom) == history[str(custom)]
    assert all(not list(p.iterdir()) for p in (old_default, custom, current))
    assert not inventory["ready"] and not inventory["cleanup_targets"]


def test_failed_save_does_not_change_active_output_or_register_history(
        isolated_install, tmp_path, capsys, monkeypatch):
    _, _, client = isolated_install
    default = client.get("/api/data-directory").json()["output"]
    parent = tmp_path / "另选"
    parent.mkdir()
    chosen = client.post("/api/data-directory/output", json={"path": str(parent)}).json()["savePath"]
    monkeypatch.setattr(config_manager, "write_json_archive", lambda *_a, **_kw: False)
    assert client.put("/api/config", json={"savePath": chosen}).status_code == 500
    inventory = _inventory(capsys)
    assert client.get("/api/data-directory").json()["output"] == default
    assert chosen not in config_manager._read_config_data().get(config_manager.OUTPUT_HISTORY, {})
    assert not inventory["cleanup_targets"]


def test_uninstall_keeps_personal_paths_and_jobs_without_a_matching_copy(
        windows_install, tmp_path, capsys):
    _, data, _ = windows_install
    private = tmp_path / "个人文件/听墨成品"
    private.mkdir(parents=True)
    video = private / "原片.mp4"
    video.write_bytes(b"source")
    config_manager.save_config({"apiKeys": ["fake-key"]})
    jobs = data / "jobs"
    saved = data / "成品"
    output_artifacts.ensure_output_folder(saved)
    for name in ("unique", "duplicate"):
        job = jobs / name
        artifact = _managed(job / f"{name}.srt", b"local product")
        _managed(job / "meta.json", json.dumps({"run_id": "run", "status": "done",
                                                 "result_srt": str(artifact)}).encode())
        if name == "duplicate":
            path = saved / f"{name} (2).srt"
            path.write_bytes(artifact.read_bytes())
            receipt = output_artifacts.output_file_receipt(path, created=True)
            output_artifacts.record_default_output(receipt)
            assert output_artifacts.record_output_folder(job, "run", saved, files={"srt": receipt},
                                                          output_mode="srt")
    inventory = _inventory(capsys)
    by_path = {Path(i["path"]): i for i in inventory["cleanup_targets"]}
    assert jobs not in by_path and private not in by_path and video not in by_path
    assert by_path[jobs / "unique"]["risks"]
    assert not by_path[jobs / "duplicate"]["risks"]
    assert "fake-key" not in str(inventory)
    assert not _custom_all(inventory)["notices"]
    assert video.read_bytes() == b"source" and (jobs / "unique/unique.srt").is_file()
    assert not (jobs / "duplicate/duplicate.srt").exists() and path.is_file()


def test_renamed_or_linked_output_is_unresolved(windows_install, tmp_path, capsys):
    _, data, _ = windows_install
    path = data / "成品"
    output_artifacts.ensure_output_folder(path)
    output = path / "课堂.srt"
    output.write_bytes(b"generated")
    output_artifacts.record_default_output(output_artifacts.output_file_receipt(output, created=True))
    before = _inventory(capsys)
    moved = path.rename(tmp_path / "已挪走")
    assert _custom_all(before)["changed"]
    path.mkdir()
    (path / "原片.mp4").write_bytes(b"original")
    for file in moved.iterdir():
        (path / file.name).write_bytes(file.read_bytes())
    inventory = _inventory(capsys)
    assert not any(i["kind"] == "output" for i in inventory["cleanup_targets"])
    assert str(output) in {i["path"] for i in inventory["unresolved"]}
    replacement = path.rename(tmp_path / "个人目录")
    try:
        path.symlink_to(replacement, target_is_directory=True)
    except OSError:
        pytest.skip("当前系统不可创建目录链接")
    inventory = _inventory(capsys)
    assert not inventory["cleanup_targets"]
    assert str(path) in {item["path"] for item in inventory["unresolved"]}
    assert (replacement / "原片.mp4").read_bytes() == b"original"
    assert (moved / "课堂.srt").read_bytes() == b"generated"


def test_cache_subtitle_is_protected_when_only_video_was_saved(windows_install, capsys):
    _, data, _ = windows_install
    destination = data / "成品"
    output_artifacts.ensure_output_folder(destination)
    job = data / "jobs/final-save"
    _managed(job / "meta.json", b'{"run_id":"run","status":"error"}')
    _managed(job / "成片_zh.mp4", b"fake video")
    subtitle = _managed(job / "成片.srt", b"fake captions")
    video = destination / "成片_zh.mp4"
    video.write_bytes(b"fake video")
    receipt = output_artifacts.output_file_receipt(video, created=True)
    output_artifacts.record_default_output(receipt)
    assert output_artifacts.record_output_folder(job, "run", destination, files={"burn": receipt},
                                                  output_mode="burn")

    def pending():
        item = next(i for i in _inventory(capsys)["cleanup_targets"] if i["kind"] == "jobs")
        assert item["risks"] == [{"path": str(subtitle), "peer": None}]
    pending()
    try:
        (destination / "成片.srt").symlink_to(subtitle)
    except OSError:
        pytest.skip("当前系统不可创建文件链接")
    pending()
    assert not _custom_all(_inventory(capsys))["notices"]
    assert subtitle.is_file() and video.is_file()


def test_inventory_cleans_only_verified_models_and_current_license(windows_install, capsys):
    _, data, _ = windows_install
    model = data / "models/sensevoice"
    cuda = data / "cuda-runtime/py312-torch2.12-cu126"
    unrelated = data / "models/user-model"
    _managed(model / "model.bin")
    _managed(cuda / "manifest.json", b'{"files": []}')
    unrelated.mkdir(parents=True)
    personal = unrelated / "model.bin"
    personal.write_bytes(b"user")
    current, legacy = license_store.default_license_path(), license_store.legacy_license_path()
    for path in (current, legacy):
        license_store.save_license_data(dict(format="test", payload_b64="fake", signature="fake"), path)
    result = _inventory(capsys)
    targets = {(item["kind"], item["path"]) for item in result["cleanup_targets"]}
    assert targets == {("models", str(model)), ("runtime", str(cuda)), ("license", str(current))}
    assert str(personal) in {item["path"] for item in result["unresolved"]}
    assert not _custom_all(result)["notices"]
    assert not current.exists() and legacy.is_file() and personal.read_bytes() == b"user"


def test_windows_inventory_ignores_recorded_root_and_never_probes_for_writes(
        windows_install, monkeypatch, capsys):
    home, data, _ = windows_install

    def deny_probe(_folder):
        pytest.fail("卸载清单不得试写")

    monkeypatch.setattr(runtime_paths, "check_writable_directory", deny_probe)
    adjacent = data.parent / "TingMo-data"
    (adjacent / "成品").mkdir(parents=True)
    data_paths = home / ".tingmo/data-paths.json"
    assert _inventory(capsys)["data_root"] == str(data)
    data_paths.parent.mkdir(parents=True)
    data_paths.write_text(json.dumps({"root": str(adjacent)}), encoding="utf-8")
    inventory = _inventory(capsys)
    assert inventory["data_root"] == str(data)
    assert inventory["cleanup_targets"] == []
    assert not list(data.iterdir()) and (adjacent / "成品").is_dir()


def test_two_windows_accounts_cannot_clean_shared_install_drive(tmp_path, monkeypatch):
    common = tmp_path.resolve() / "shared-install-drive"
    shared = common / "Data"
    (common / "App").mkdir(parents=True)
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(common / "App"))
    # 先在私有安装目录中登记文件，再模拟该目录对两个账户开放。
    with monkeypatch.context() as setup:
        setup.setattr(runtime_paths, "installed_data_dir", lambda: shared)
        setup.setattr(runtime_paths, "windows_path_is_private", lambda path: path.is_relative_to(shared))
        shared_model = _managed(shared / "models/sensevoice/weights")
        shared_job = _managed(shared / "jobs/123456789a/meta.json", b'{"status":"done"}')
        output_artifacts.ensure_output_folder(shared / "成品")
    all_access = {"account-a", "account-b"}
    owners = {}

    def fake_access(path):
        if path.is_relative_to(shared):
            return "account-a", all_access
        for home, account in owners.items():
            if path.is_relative_to(home):
                foreign = path.name == "model.safetensors" or path == home / "external-copy/same.srt"
                owner = (all_access - {account}).pop() if foreign else account
                return owner, {owner, "S-1-5-18", "S-1-5-32-544"}
        return None

    monkeypatch.setattr(runtime_paths, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(runtime_paths, "_windows_path_access", fake_access)
    for account in sorted(all_access):
        monkeypatch.setattr(runtime_paths, "_windows_account_sid", lambda: account)
        monkeypatch.setenv("VSUB_INSTALL_DIR", str(common / "App"))
        denied = build_inventory()
        assert not denied["ready"] and not denied["cleanup_targets"]
        assert str(shared) in {item["path"] for item in denied["unresolved"]}
        with pytest.raises(ValueError):
            _custom_all(denied)

        home = tmp_path.resolve() / account
        owners[home] = account
        private = home / "Data"
        install = home / "App"
        install.mkdir(parents=True)
        monkeypatch.setenv("VSUB_INSTALL_DIR", str(install))
        mine = _managed(private / "models/sensevoice/weights")
        foreign = _managed(private / "models/qwen_asr/model.safetensors")
        job = private / "jobs/23456789ab"
        clip = _managed(job / "same.srt", b"finished subtitles")
        _managed(job / "meta.json", b'{"status":"done","run_id":"run"}')
        external = home / "external-copy"
        external.mkdir()
        (external / clip.name).write_bytes(clip.read_bytes())
        assert output_artifacts.record_output_folder(job, "run", external)
        config = home / ".tingmo/data-paths.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"root": str(shared)}))
        assert runtime_paths.data_root() == private
        inv = build_inventory()
        targets = {Path(item["path"]): item for item in inv["cleanup_targets"]}
        assert mine.parent in targets and foreign.parent not in targets
        assert not any(path.is_relative_to(shared) for path in targets)
        assert targets[job]["risks"] and str(foreign) in {i["path"] for i in inv["unresolved"]}
        assert not _custom_all(inv)["notices"]
        assert not mine.exists() and foreign.exists() and clip.exists()
    assert shared_model.is_file() and shared_job.is_file()
