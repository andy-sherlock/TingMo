"""第 20 次内测 3A。使用临时安装目录、真实小文件和离线下载替身。"""
import errno
import hashlib
import json
import os
import sys
from pathlib import Path
from threading import Barrier, Thread
from zipfile import ZipFile

import pytest

from backend import config_manager as settings
from backend import env_check, model_manager, model_manifest, model_registry as registry
from backend import prepare_manager as prepare, runtime_paths as paths
from backend import desktop_entry


@pytest.fixture
def installed(tmp_path, monkeypatch):
    app = tmp_path.resolve() / "G盘" / "听墨" / "App"
    app.mkdir(parents=True)
    app.with_name("Data").mkdir()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(app))
    monkeypatch.setattr(paths, "windows_path_is_private", lambda _: True)
    monkeypatch.setattr(settings, "CONFIG_PATH", settings._PROJECT_SETTINGS_PATH)
    monkeypatch.setattr(model_manager, "choose_whisper_backend", lambda: "faster")
    monkeypatch.setattr(model_manager, "MODEL_ROOT", None)
    monkeypatch.setattr(model_manager, "_downloads", {})
    monkeypatch.setattr(registry, "MODELS_ROOT", None)
    monkeypatch.setattr(registry, "windows_nvidia_available", lambda: False)
    monkeypatch.setattr(registry, "cuda_startup_result", {"status": "not_checked", "reason": None})
    monkeypatch.setattr(registry, "cuda_installation_verified", False)
    monkeypatch.setattr(prepare, "_prepare", dict(prepare._prepare, running=False, queue=[],
                        states={}, current=None, failures=[], stop=False, unfixable=[], activity={}))
    monkeypatch.setattr(prepare, "_repair_state", {})
    monkeypatch.setattr(prepare, "_start_thread", lambda fn, *args: fn(*args))
    monkeypatch.setattr(prepare, "_snapshot_download", lambda *_a, **_kw: pytest.fail("意外下载"))
    monkeypatch.setattr(env_check, "check_ffmpeg", lambda: {"installed": True, "has_libass": True})
    monkeypatch.setattr(env_check, "check_ytdlp", lambda: {"ready": True})
    for name, key in (("whisper", "whisper"), ("qwen_asr", "qwen_asr"),
                      ("qwen_aligner", "qwen_fa"), ("sensevoice", "sensevoice")):
        def check(k=key):
            ready = registry.is_model_resolvable(k)
            return {"installed_pkg": True, "model_ready": ready, "ready": ready,
                    "runtime_ready": True, "installed": ready}
        monkeypatch.setattr(env_check, "check_" + name, check)
    return app.with_name("Data")


def put_model(key):
    entry = registry.get_entry(key)
    folder = entry["local_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in ((entry["probe_file"], b"probe"), ("weights.bin", b"weights")):
        file = folder / name
        file.write_bytes(data)
        assert paths.record_managed_file(file)
    prepare._write_manifest_for(entry)
    return folder


def put_models():
    return {key: put_model(key) for key in registry.MODEL_KEYS}


def bit_rot(path):
    # 模拟介质坏字节，文件身份、长度、最后写入时间仍是听墨登记的值。
    original = path.stat()
    path.write_bytes(b"x" * original.st_size)
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))


def run_repair():
    assert "error" not in prepare.start_repair()
    return prepare.get_prepare_status()


@pytest.mark.parametrize("device,rounds", [("nvidia", 4), ("cpu", 3), ("ready_gpu", 3)])
@pytest.mark.parametrize("drive", ["G盘", "D盘"])
def test_first_prepare_rounds_and_exact_active_directory(installed, monkeypatch, device, rounds, drive):
    app = installed.parents[2] / drive / "新 安装位置" / "App"
    app.mkdir(parents=True)
    data = app.with_name("Data")
    data.mkdir()
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(app))
    cuda = dict(available=device != "cpu", ready=device == "ready_gpu",
                status="enabled" if device == "ready_gpu" else "not_installed")
    monkeypatch.setattr(registry, "cuda_component_status", lambda: dict(cuda))
    observed = []
    def download(key):
        status = prepare.get_prepare_status()
        expected = (data / "cuda-runtime" / registry.CUDA_TAG if key == registry.CUDA_KEY
                    else registry.get_entry(key)["local_dir"])
        assert (status["target_dir"], status["model_dir"], status["cuda_dir"]) == (
            str(expected), str(data / "models"), str(data / "cuda-runtime"))
        observed.append((key, status["lamp_name"], status["round_index"], status["round_total"]))
        if key == "qwen_fa":
            assert 0 < status["round_percent"] < 100
        assert status["lamps"][status["lamp_id"]]["state"] == "preparing"
        if key == registry.CUDA_KEY:
            cuda.update(ready=True, status="restart_required")
        else:
            put_model(key)
    monkeypatch.setattr(prepare, "_download_one", download)
    prepare.start_prepare()
    wanted = list(zip(registry.MODEL_KEYS, ["语音识别", "识别增强", "识别增强", "声音分类"], [1, 2, 2, 3]))
    if rounds == 4:
        wanted.append((registry.CUDA_KEY, "显卡组件", 4))
    assert observed == [(*row, rounds) for row in wanted]
    status = prepare.get_prepare_status()
    assert status["phase"] == "ready" and status["required_ready"]
    assert status["lamps"]["gpu_acceleration"]["state"] == {
        "cpu": "not_applicable", "nvidia": "restart_required", "ready_gpu": "ready"}[device]
    events = [e for e in status["events"] if e["phase"] == "preparing"]
    assert [(e["item_key"], e["round_index"]) for e in events] == [(k, n) for k, _, n in wanted]
    assert all(e["target_dir"].startswith(str(data)) for e in events)


def test_prepare_verifies_even_if_downloader_reports_success(installed, monkeypatch):
    monkeypatch.setattr(prepare, "_download_one", lambda key: None)
    prepare.start_prepare()
    status = prepare.get_prepare_status()
    assert status["phase"] == "failed" and status["required_ready"] is False
    assert {f["key"] for f in status["failures"]} == set(registry.MODEL_KEYS)
    assert not status["can_accept_current_state"]


def test_macos_skips_gpu_without_probing_windows_devices(tmp_path, monkeypatch):
    from backend.core import hardware_detector
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(hardware_detector, "_detect_nvidia_display", lambda: pytest.fail("Mac 不查 Windows 显卡"))
    monkeypatch.setattr(registry, "is_model_resolvable", lambda *_: False)
    monkeypatch.setattr(env_check, "check_ffmpeg", lambda: {"installed": True})
    monkeypatch.setattr(env_check, "check_ytdlp", lambda: {"ready": True})
    assert prepare.assess_environment()["missing"] == list(registry.MODEL_KEYS)


@pytest.mark.parametrize("damage,reason", [("gone", "missing"), ("same_size", "corrupted")])
def test_smart_repair_checks_every_lamp_before_selective_fetch(installed, monkeypatch, damage, reason):
    dirs = put_models()
    target = dirs["qwen_fa"] / "weights.bin"
    if damage == "gone":
        target.unlink()
    else:
        bit_rot(target)
    good = {p: p.stat() for directory in dirs.values() for p in directory.iterdir() if p != target}
    hashed = []
    original = model_manifest.sha256_file
    def hash_file(path):
        hashed.append(path)
        return original(path)
    monkeypatch.setattr(model_manifest, "sha256_file", hash_file)
    calls = []
    def fetch(repo, stage, allow_patterns, **_):
        assert all(d / registry.get_entry(key)["probe_file"] in hashed for key, d in dirs.items())
        status = prepare.get_prepare_status()
        assert status["lamp_name"] == "识别增强" and status["target_dir"] == str(target.parent)
        assert status["reason_code"] == reason and not status["can_accept_current_state"]
        assert status["round_index"] == status["round_total"] == 1
        calls.append((repo, allow_patterns))
        (stage / "weights.bin").write_bytes(b"weights")
        return {"weights.bin"}
    monkeypatch.setattr(prepare, "_snapshot_download", fetch)
    status = run_repair()
    assert calls == [(registry.get_entry("qwen_fa")["repo"], ["weights.bin"])]
    assert status["phase"] == "ready" and status["required_ready"] and not status["failures"]
    assert target.read_bytes() == b"weights" and paths.owned_data_file(target)
    assert all((p.stat().st_ino, p.stat().st_mtime_ns) == (s.st_ino, s.st_mtime_ns)
               for p, s in good.items())
    assert "weights.bin" not in json.dumps(status, ensure_ascii=False)


@pytest.mark.parametrize("exc,reason", [(OSError(errno.ENOSPC, "fixture"), "disk_space"),
                                        (ConnectionError("fixture"), "network"),
                                        (PermissionError("fixture"), "runtime_error")])
def test_intact_files_runtime_failures_never_fetch(installed, monkeypatch, exc, reason):
    put_models()
    def problem():
        raise exc
    monkeypatch.setattr(env_check, "check_sensevoice", problem)
    status = run_repair()
    assert [(f["lamp_name"], f["reason_code"]) for f in status["failures"]] == [("声音分类", reason)]
    assert status["failures"][0]["suggestion"] and not status["can_accept_current_state"]
    assert "error" in prepare.accept_current_state()


def test_unreadable_manifest_is_not_treated_as_missing(installed, monkeypatch):
    folder = put_models()["qwen_asr"]
    read = Path.read_text
    def read_text(self, *args, **kw):
        if self == folder / "manifest.json":
            raise PermissionError(errno.EACCES, "fixture")
        return read(self, *args, **kw)
    monkeypatch.setattr(Path, "read_text", read_text)
    status = run_repair()
    assert [(f["key"], f["reason_code"]) for f in status["failures"]] == [("qwen_asr", "runtime_error")]


@pytest.mark.parametrize("ffmpeg", [True, False])
def test_only_optional_gpu_can_be_accepted(installed, monkeypatch, ffmpeg):
    put_models()
    monkeypatch.setattr(registry, "windows_nvidia_available", lambda: True)
    monkeypatch.setattr(env_check, "check_ffmpeg", lambda: {"installed": ffmpeg})
    def no_network(*args, **kw):
        raise ConnectionError("测试连接失败")
    monkeypatch.setattr(prepare, "_install_cuda_runtime", no_network)
    status = run_repair()
    assert status["phase"] == "failed" and status["can_accept_current_state"] is ffmpeg
    gpu = next(f for f in status["failures"] if f["key"] == registry.CUDA_KEY)
    assert gpu["reason_code"] == "network" and ("处理器" in gpu["suggestion"]) is ffmpeg
    accepted = prepare.accept_current_state()
    if ffmpeg:
        assert accepted["using_cpu"] and prepare.get_prepare_status()["phase"] == "accepted"
        current = prepare.get_prepare_status()
        assert not current["models"][registry.CUDA_KEY]["ready"]
        assert current["failures"] == [] and not current["repair"]["error"]
        assert current["issues"][0]["key"] == registry.CUDA_KEY
    else:
        assert "error" in accepted
        assert any(f["lamp_name"] == "视频处理" for f in status["failures"])


def test_routine_startup_never_reads_all_weight_contents(installed, monkeypatch):
    put_models()
    monkeypatch.setattr(model_manifest, "sha256_file", lambda path: pytest.fail(f"日常自检读了 {path.name}"))
    monkeypatch.setattr(paths, "managed_receipt", lambda *a: pytest.fail("日常自检计算了文件摘要"))
    assert prepare.assess_environment()["missing"] == []
    assert all(item["ready"] for item in prepare.get_prepare_status()["models"].values())
    assert env_check.check_all()["whisper"]["installed"]
    assert prepare.get_prepare_action(env_check.check_all()) is None


def test_relaunched_interrupted_first_download_offers_repair_without_hashing(installed, monkeypatch):
    monkeypatch.setattr(model_manifest, "sha256_file", lambda p: pytest.fail("开机不核对权重内容"))
    environment = env_check.check_all()
    assert prepare.get_prepare_action(environment) == "prepare"
    target = registry.get_entry("whisper")["local_dir"]
    temp = installed / "temp/downloads" / target.relative_to(installed) / "._____temp"
    temp.mkdir(parents=True)
    (temp / "weights.bin").write_bytes(b"partial")
    assert prepare.get_prepare_action(environment) == "repair"


def test_while_explicit_repair_is_checking_no_second_operation_can_start(installed, monkeypatch):
    put_models()
    pending = []
    monkeypatch.setattr(prepare, "_start_thread", lambda fn, *args: pending.append((fn, args)))
    assert prepare.start_repair()["status"] == "started"
    assert prepare.get_prepare_status()["phase"] == "checking"
    assert all("error" in reply for reply in (prepare.start_prepare(), prepare.start_repair(),
               prepare.start_model_download_if_idle("large-v2"), prepare.delete_model_if_idle("large-v2")))
    assert len(pending) == 1
    fn, args = pending.pop()
    fn(*args)
    assert prepare.get_prepare_status()["phase"] == "ready"


def test_generic_settings_preserve_pre_upgrade_manual_mode(installed):
    settings.save_config({"outputMode": "mux", "apiKeys": ["fixture"]})
    settings.save_config({"outputMode": "txt", "source_language": "ko"}, preserve_preferences=True)
    assert settings.load_config()["outputMode"] == "mux"
    assert settings.load_config()["source_language"] == "en"


@pytest.fixture
def gpu_pack(installed, monkeypatch):
    put_models()
    monkeypatch.setattr(registry, "windows_nvidia_available", lambda: True)
    root = installed / "cuda-runtime"
    folder = root / registry.CUDA_TAG
    wheel = root / ".downloads" / registry.CUDA_TAG / "wheels" / registry.CUDA_WHEEL
    wheel.parent.mkdir(parents=True)
    members = {"torch/__init__.py": b"", "torch/lib/first.dll": b"first", "torch/lib/second.dll": b"second"}
    with ZipFile(wheel, "w") as archive:
        for name, blob in members.items():
            archive.writestr(name, blob)
    monkeypatch.setattr(registry, "CUDA_WHEEL_SHA256", hashlib.sha256(wheel.read_bytes()).hexdigest())
    monkeypatch.setattr(prepare, "_download_cuda_manifest", lambda *a: pytest.fail("不应下载清单或安装包"))
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", lambda p: None)
    prepare._install_cuda_runtime({}, None)
    return folder


@pytest.mark.parametrize("damage", ["missing", "corrupted"])
def test_gpu_repairs_only_the_affected_member_from_verified_wheel(gpu_pack, damage, monkeypatch):
    libs = gpu_pack / "site-packages/torch/lib"
    broken, intact = libs / "second.dll", libs / "first.dll"
    if damage == "missing":
        broken.unlink()
    else:
        bit_rot(broken)
    before = intact.stat()
    probes = []
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", probes.append)
    result = run_repair()
    assert result["phase"] == "ready", result["failures"]
    assert broken.read_bytes() == b"second" and probes == [gpu_pack]
    assert (intact.stat().st_ino, intact.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    event = next(e for e in result["events"] if e["phase"] == "repairing")
    assert (event["reason_code"], event["target_dir"]) == (damage, str(gpu_pack))
    assert not result["can_accept_current_state"]


def test_intact_gpu_probe_failure_does_not_reinstall_and_cannot_hide_later_model_loss(gpu_pack, monkeypatch):
    monkeypatch.setattr(registry, "cuda_startup_result", {"status": "probe_failed", "reason": "试跑失败"})
    monkeypatch.setattr(prepare, "_get_cuda_wheel", lambda *a: pytest.fail("文件完好时不应获取安装包"))
    def broken_driver(folder):
        assert folder == gpu_pack
        raise RuntimeError("fixture driver")
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", broken_driver)
    result = run_repair()
    assert result["failures"][0]["reason_code"] == "runtime_error" and result["can_accept_current_state"]
    (registry.get_entry("qwen_fa")["local_dir"] / "weights.bin").unlink()
    assert "error" in prepare.accept_current_state()
    assert not prepare.get_prepare_status()["can_accept_current_state"]


def test_accept_checks_the_currently_selected_whisper(gpu_pack, monkeypatch):
    def broken_driver(folder):
        raise RuntimeError("fixture driver")
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", broken_driver)
    assert run_repair()["can_accept_current_state"]
    settings.save_config({"model": "large-v3"})
    assert not prepare.get_prepare_status()["can_accept_current_state"]
    assert "error" in prepare.accept_current_state()


def test_legacy_gpu_after_interrupted_probe_without_wheel_uses_local_files(gpu_pack, monkeypatch):
    from backend.core.safe_archive import write_json_archive
    manifest = gpu_pack / "manifest.json"
    data = json.loads(manifest.read_text())
    data.pop("extraction_complete", None)
    data["ready"] = False
    assert write_json_archive(manifest, data, before_replace=paths.private_write_guard(manifest))
    wheel = gpu_pack.parent / ".downloads" / registry.CUDA_TAG / "wheels" / registry.CUDA_WHEEL
    wheel.unlink()
    probes = []
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", probes.append)
    monkeypatch.setattr(prepare, "_get_cuda_wheel", lambda *_: pytest.fail("完整旧包只需本地试跑"))
    assert run_repair()["phase"] == "ready" and probes == [gpu_pack]
    assert json.loads(manifest.read_text())["ready"]


def test_file_returning_during_source_install_repair_is_preserved(tmp_path, monkeypatch):
    folder = tmp_path.resolve() / "model"
    folder.mkdir()
    dst = folder / "weights.bin"
    expected = {"path": dst.name, "size": 4, "sha256": hashlib.sha256(b"good").hexdigest()}
    monkeypatch.setattr(paths, "installed_data_dir", lambda: None)
    def fetch(stage):
        (stage / dst.name).write_bytes(b"good")
        dst.write_bytes(b"another file")
    with pytest.raises((model_manifest.ProtectedFileError, FileExistsError)):
        model_manifest.download_model(folder, {}, fetch, only=[dst.name], expected_files={dst.name: expected})
    assert dst.read_bytes() == b"another file"


def test_interrupted_model_with_no_manifest_fetches_only_unverified_missing_files(installed, monkeypatch):
    folder = put_models()["qwen_asr"]
    intact = folder / "config.json"
    before = intact.stat()
    manifest = model_manifest.read_manifest(folder)
    (folder / model_manifest.MANIFEST_NAME).unlink()
    (folder / "weights.bin").unlink()
    monkeypatch.setattr(prepare, "_repository_inventory", lambda entry: manifest)
    seen = []
    def fetch(repo, stage, allow_patterns, **_kw):
        seen.append(allow_patterns)
        (stage / "weights.bin").write_bytes(b"weights")
        return {"weights.bin"}
    monkeypatch.setattr(prepare, "_snapshot_download", fetch)
    result = run_repair()
    assert result["phase"] == "ready" and seen == [["weights.bin"]]
    assert registry.is_model_resolvable("qwen_asr") and intact.stat().st_mtime_ns == before.st_mtime_ns


def test_interrupted_stage_reuses_completed_file_even_without_sdk_index(installed, monkeypatch):
    folder = put_models()["qwen_asr"]
    manifest = model_manifest.read_manifest(folder)
    for file in folder.iterdir():
        file.unlink()
    stage = installed / "temp/downloads" / folder.relative_to(installed)
    stage.mkdir(parents=True)
    cached = stage / "weights.bin"
    cached.write_bytes(b"weights")
    assert paths.record_managed_file(cached)
    identity = cached.stat().st_ino
    monkeypatch.setattr(prepare, "_repository_inventory", lambda entry: manifest)
    seen = []
    def fetch(repo, location, allow_patterns, **kw):
        seen.append(allow_patterns)
        (location / "config.json").write_bytes(b"probe")
        return {"config.json"}
    monkeypatch.setattr(prepare, "_snapshot_download", fetch)
    result = run_repair()
    assert result["phase"] == "ready" and seen == [["config.json"]]
    assert (folder / "weights.bin").stat().st_ino == identity


def test_runtime_check_rejects_model_manifest_without_required_weights(installed, monkeypatch):
    folder = put_models()["qwen_fa"]
    (folder / "weights.bin").unlink()
    registry.write_manifest_v2("qwen_fa")
    assert registry.is_model_resolvable("qwen_fa")  # 旧的快速检测只认清单里的文件。
    prepare.start_prepare()
    status = prepare.get_prepare_status()
    assert not status["required_ready"]
    assert [(f["key"], f["reason_code"]) for f in status["failures"]] == [("qwen_fa", "corrupted")]


def test_repair_checks_packaged_video_files_even_when_system_fallback_runs(installed):
    put_models()
    app = installed.with_name("App")
    media = app / "backend-dist/bin/ffmpeg.exe"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"ffmpeg")
    relative = media.relative_to(app).as_posix()
    record = paths.managed_receipt(media)
    (app / ".tingmo-program.json").write_text(json.dumps({"files": {relative: [record]}}))
    bit_rot(media)
    result = run_repair()
    assert [(f["key"], f["reason_code"]) for f in result["issues"]] == [("ffmpeg", "corrupted")]
    assert not result["can_accept_current_state"] and result["required_ready"] is False
    assert media.read_bytes() != b"ffmpeg"


@pytest.mark.parametrize("outcome", ["wrong_bytes", "no_space", "offline", "personal"])
def test_no_bulk_fallback_or_replacement_on_failed_model_repair(installed, monkeypatch, outcome):
    folder = put_models()["qwen_asr"]
    broken = folder / "weights.bin"
    if outcome == "personal":
        broken.write_bytes(b"my own file")
    else:
        bit_rot(broken)
    before = broken.read_bytes()
    seen = []
    def fetch(repo, stage, allow_patterns=None, **kw):
        seen.append(allow_patterns)
        if outcome == "offline":
            raise ConnectionError("fixture")
        (stage / "weights.bin").write_bytes(b"WRONG!!")
        return {"weights.bin"}
    monkeypatch.setattr(prepare, "_snapshot_download", fetch)
    if outcome == "no_space":
        monkeypatch.setattr(model_manager, "_has_enough_disk_space", lambda *_: False)
    result = run_repair()
    expected = {"personal": "runtime_error", "no_space": "disk_space",
                "offline": "network", "wrong_bytes": "corrupted"}[outcome]
    assert result["failures"][0]["reason_code"] == expected
    assert not result["can_accept_current_state"] and broken.read_bytes() == before
    assert seen == ([] if outcome in ("personal", "no_space") else [["weights.bin"]])


@pytest.mark.parametrize("mode", ["burn", "mux", "srt", "txt"])
def test_manual_preferences_survive_restart_and_stale_settings(installed, mode):
    assert settings.load_config()["source_language"] == "en"
    settings.save_config({"model": "large-v3", "apiKeys": ["offline-fixture"]})
    settings.save_manual_preferences(output_mode=mode, source_language="fr")
    path = paths.config_file_path()
    disk = json.loads(path.read_text())
    assert (disk["outputMode"], disk["source_language"], disk["apiKeys"]) == (mode, "fr", ["offline-fixture"])
    before = path.stat()
    settings.save_manual_preferences(source_language="auto")
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    assert json.loads(path.read_text()) == disk
    settings.save_config({"outputMode": "srt", "source_language": "it", "model": "large-v2"})
    loaded = settings.load_config()
    assert (loaded["outputMode"], loaded["source_language"]) == (mode, "fr")


def test_language_choices_validation_and_independent_concurrent_saves(installed):
    assert settings.COMMON_SOURCE_LANGUAGES == ("en", "zh", "ja", "ru", "ko")
    for code in (*settings.COMMON_SOURCE_LANGUAGES, "fr", "yue", "haw"):
        assert settings.save_manual_preferences(source_language=code)["source_language"] == code
    before = paths.config_file_path().read_bytes()
    for params in ({"output_mode": "mp4"}, {"source_language": "xx"}, {"output_mode": "mux", "source_language": "bad"}):
        with pytest.raises(ValueError):
            settings.save_manual_preferences(**params)
    assert paths.config_file_path().read_bytes() == before
    barrier = Barrier(2)
    def save(**kw):
        barrier.wait()
        settings.save_manual_preferences(**kw)
    writers = [Thread(target=save, kwargs=kw) for kw in ({"output_mode": "txt"}, {"source_language": "it"})]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join()
    result = settings.load_config()
    assert (result["outputMode"], result["source_language"]) == ("txt", "it")
