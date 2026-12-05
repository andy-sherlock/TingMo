"""成品位置及卸载查询使用隔离目录和假任务。"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from backend import config_manager, desktop_entry, license_store, main, output_artifacts, runtime_paths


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
    assert inventory == {"schema_version": 1, "current_output": str(home / ".video-subber" / "成品"),
                         "output_dirs": [], "unresolved": [], "cleanup_targets": [],
                         "protected_cache_paths": []}
    assert not home.exists()
    assert not list(install.iterdir())


def test_corrupt_inventory_produces_no_json(isolated_install, capsys, monkeypatch):
    config_manager.CONFIG_PATH.parent.mkdir(parents=True)
    config_manager.CONFIG_PATH.write_text('{"savePath":', encoding="utf-8")

    def never_probe():
        pytest.fail("卸载清单不得启动显卡检查")

    monkeypatch.setattr(desktop_entry, "_mount_windows_cuda_runtime", never_probe)
    assert desktop_entry.main(["--uninstall-inventory"]) == 1
    assert capsys.readouterr().out == ""


def test_saved_output_history_survives_root_change_and_unrelated_saves(
        isolated_install, tmp_path, capsys):
    home, _, client = isolated_install
    old_default = Path(client.get("/api/data-directory").json()["output"])
    parent = tmp_path / "自选"
    parent.mkdir()
    assert client.post("/api/data-directory/output", json={"path": str(parent)}).status_code == 200
    custom = parent / "听墨成品"
    assert str(custom) not in _inventory(capsys)["output_dirs"]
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
    assert inventory["current_output"] == str(current)
    assert set(inventory["output_dirs"]) == {str(old_default), str(custom), str(current)}
    assert len(inventory["output_dirs"]) == 3
    assert not any(item["path"] == str(home) for item in inventory["unresolved"])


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
    assert inventory["current_output"] == default
    assert inventory["output_dirs"] == [default]


def test_uninstall_keeps_personal_paths_and_jobs_without_a_matching_copy(
        isolated_install, tmp_path, capsys):
    home, _, client = isolated_install
    private = tmp_path / "个人文件" / "听墨成品"  # 旧版可将同名个人目录直接保存
    private.mkdir(parents=True)
    (private / "原片.mp4").write_bytes(b"source")
    config_manager.CONFIG_PATH.parent.mkdir(parents=True)
    config_manager.CONFIG_PATH.write_text(json.dumps({"savePath": str(private), "apiKeys": ["fake-key"]}))
    jobs = home / ".video-subber" / "jobs"
    for name, duplicate in (("unique", False), ("duplicate", True)):
        job = jobs / name
        job.mkdir(parents=True)
        artifact = job / f"{name}.srt"
        artifact.write_bytes(b"local product")
        (job / "meta.json").write_text(json.dumps({"run_id": "run", "status": "done",
                                                     "result_srt": str(artifact)}))
        if duplicate:
            (private / f"{name} (2).srt").write_bytes(artifact.read_bytes())
            output_artifacts.record_output_folder(job, "run", private)
    inventory = _inventory(capsys)
    assert inventory["current_output"] == str(private)
    assert not inventory["output_dirs"]
    assert {item["path"] for item in inventory["unresolved"]} >= {str(private)}
    assert inventory["protected_cache_paths"] == [str(jobs / "unique")]
    cleanup = {item["path"] for item in inventory["cleanup_targets"] if item["kind"] == "jobs"}
    assert str(jobs / "duplicate") in cleanup
    assert str(jobs) not in cleanup
    assert all("fake-key" not in str(value) for value in inventory.values())
    assert (private / "原片.mp4").exists() and (jobs / "unique" / "unique.srt").exists()


def test_renamed_or_linked_output_is_unresolved(isolated_install, tmp_path, capsys):
    _, _, client = isolated_install
    parent = tmp_path / "原位置"
    parent.mkdir()
    path = Path(client.post("/api/data-directory/output", json={"path": str(parent)}).json()["savePath"])
    assert client.put("/api/config", json={"savePath": str(path)}).status_code == 200
    moved = path.rename(tmp_path / "已挪走")
    assert str(path) in {item["path"] for item in _inventory(capsys)["unresolved"]}
    path.mkdir()
    (path / "原片.mp4").write_bytes(b"original")
    for file in moved.iterdir():
        (path / file.name).write_bytes(file.read_bytes())
    inventory = _inventory(capsys)
    assert not inventory["output_dirs"]  # 复制标记不能让其他目录获得归属
    replacement = path.rename(tmp_path / "个人目录")
    try:
        path.symlink_to(replacement, target_is_directory=True)
    except OSError:
        pytest.skip("当前系统不可创建目录链接")
    inventory = _inventory(capsys)
    assert inventory["current_output"] is None
    assert not inventory["output_dirs"]
    assert str(path) in {item["path"] for item in inventory["unresolved"]}
    assert (replacement / "原片.mp4").read_bytes() == b"original"


def test_cache_subtitle_is_protected_when_only_video_was_saved(isolated_install, tmp_path, capsys):
    home, _, client = isolated_install
    folder = tmp_path / "视频"
    folder.mkdir()
    choice = client.post("/api/data-directory/output", json={"path": str(folder)}).json()
    assert client.put("/api/config", json=choice).status_code == 200
    destination = Path(choice["savePath"])
    job = home / ".video-subber" / "jobs" / "final-save"
    job.mkdir(parents=True)
    (job / "meta.json").write_text('{"run_id":"run","status":"error"}', encoding="utf-8")
    (job / "成片_zh.mp4").write_bytes(b"fake video")
    (destination / "成片_zh.mp4").write_bytes(b"fake video")
    (job / "成片.srt").write_bytes(b"fake captions")
    output_artifacts.record_output_folder(job, "run", destination)
    assert _inventory(capsys)["protected_cache_paths"] == [str(job)]
    try:
        (destination / "成片.srt").symlink_to(job / "成片.srt")
    except OSError:
        pytest.skip("当前系统不可创建文件链接")
    assert _inventory(capsys)["protected_cache_paths"] == [str(job)]


def test_inventory_cleans_expected_model_types_and_both_license_paths(isolated_install, capsys):
    home, _, _ = isolated_install
    legacy = home / ".video-subber"
    model = legacy / "models" / "sensevoice"
    cuda = legacy / "cuda-runtime" / "py312-torch2.12-cu126"
    unrelated = legacy / "models" / "user-model"
    for path in (model, cuda, unrelated):
        path.mkdir(parents=True)
    expected_paths = (license_store.default_license_path(), license_store.legacy_license_path())
    for path in expected_paths:
        license_store.save_license_data(dict(format="test", payload_b64="fake", signature="fake"), path)
    result = _inventory(capsys)
    targets = {(item["kind"], item["path"]) for item in result["cleanup_targets"]}
    assert targets == {("models", str(model)), ("models", str(cuda)),
                       *(("license", str(path)) for path in expected_paths)}
    assert str(unrelated) in {item["path"] for item in result["unresolved"]}


def test_windows_inventory_uses_recorded_root_and_never_probes_for_writes(
        isolated_install, monkeypatch, capsys):
    home, install, _ = isolated_install
    monkeypatch.setattr(sys, "platform", "win32")

    def deny_probe(_folder):
        pytest.fail("卸载清单不得试写")

    monkeypatch.setattr(runtime_paths, "check_writable_directory", deny_probe)
    adjacent = install.parent / "TingMo-data"
    (adjacent / "成品").mkdir(parents=True)
    data_paths = home / ".tingmo" / "data-paths.json"
    assert _inventory(capsys)["current_output"] is None
    data_paths.parent.mkdir(parents=True)
    data_paths.write_text(json.dumps({"root": str(adjacent)}), encoding="utf-8")
    inventory = _inventory(capsys)
    assert inventory["current_output"] == str(adjacent / "成品")
    assert inventory["output_dirs"] == []  # 升级留下的默认目录仅由路径命名无法确认


def test_two_windows_accounts_cannot_clean_shared_install_drive(tmp_path, monkeypatch):
    from backend.uninstall_inventory import build_inventory

    common = tmp_path / "shared-install-drive"
    shared = common / "TingMo-data"
    shared_model = shared / "models" / "sensevoice"
    shared_job = shared / "jobs" / "123456789a"
    shared_model.mkdir(parents=True)
    shared_job.mkdir(parents=True)
    (shared_job / "meta.json").write_text('{"status":"done"}', encoding="utf-8")
    output_artifacts.ensure_output_folder(shared / "成品")
    all_access = {"account-a", "account-b"}
    owners = {}
    for account in sorted(all_access):
        home = tmp_path / account
        private = home / ".video-subber"
        own_model = private / "models" / "sensevoice"
        foreign_file = private / "models" / "qwen_asr" / "model.safetensors"
        own_model.mkdir(parents=True)
        foreign_file.parent.mkdir()
        foreign_file.write_bytes(b"other user's model in an otherwise private subfolder")
        own_job = private / "jobs" / "23456789ab"
        own_job.mkdir(parents=True)
        clip = own_job / "same.srt"
        clip.write_bytes(b"finished subtitles")
        (own_job / "meta.json").write_text('{"status":"done","run_id":"run"}', encoding="utf-8")
        external = home / "external-copy"
        external.mkdir()
        (external / clip.name).write_bytes(clip.read_bytes())
        assert output_artifacts.record_output_folder(own_job, "run", external)
        owners[home] = account

    def fake_access(path):
        if path.is_relative_to(shared):
            return "account-a", all_access
        for home, account in owners.items():
            if path.is_relative_to(home):
                foreign = path.name == "model.safetensors" or path == home / "external-copy" / "same.srt"
                owner = (all_access - {account}).pop() if foreign else account
                return owner, {owner, "S-1-5-18", "S-1-5-32-544"}
        return None

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(runtime_paths, "_windows_path_access", fake_access, raising=False)
    for home, account in owners.items():
        install = common / account
        install.mkdir()
        monkeypatch.setenv("VSUB_INSTALL_DIR", str(install))
        monkeypatch.setenv("APPDATA", str(home / "AppData" / "Roaming"))
        monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setattr(Path, "home", lambda: home)
        monkeypatch.setattr(runtime_paths, "_windows_account_sid", lambda: account, raising=False)
        config_path = home / ".tingmo" / "config.json"
        config_path.parent.mkdir()
        monkeypatch.setattr(config_manager, "CONFIG_PATH", config_path)
        (config_path.parent / "data-paths.json").write_text(json.dumps({"root": str(shared)}))

        assert runtime_paths.data_root() == shared
        inventory = build_inventory()
        assert inventory["current_output"] == str(shared / "成品")
        assert not inventory["output_dirs"]
        targets = {Path(target["path"]) for target in inventory["cleanup_targets"]}
        assert home / ".video-subber" / "models" / "sensevoice" in targets
        assert not any(path.is_relative_to(shared) for path in targets)
        assert home / ".video-subber" / "models" / "qwen_asr" not in targets
        assert inventory["protected_cache_paths"] == [str(home / ".video-subber" / "jobs" / "23456789ab")]
        assert {shared / "models", shared / "jobs", shared / "成品"} <= {
            Path(item["path"]) for item in inventory["unresolved"]
        }
    assert shared_model.is_dir() and shared_job.is_dir()
