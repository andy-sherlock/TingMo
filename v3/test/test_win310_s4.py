"""Windows 新安装目录。只用临时目录和虚构的设置、授权、成品。"""

import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest

from backend import config_manager as settings, license_store, model_cache, model_registry
from backend import output_artifacts as outputs, project_archive, runtime_paths as paths
from backend import model_manager as manager, model_manifest as manifests, prepare_manager as prepare
from backend.core.safe_archive import write_json_archive


@pytest.fixture
def installed(tmp_path, monkeypatch):
    base = tmp_path.resolve() / "中文 安装位置"
    app, data, home = base / "App", base / "Data", tmp_path.resolve() / "用户"
    app.mkdir(parents=True)
    data.mkdir()
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(paths, "windows_path_is_private", lambda _: True)
    monkeypatch.setenv("APPDATA", str(home / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "Local"))
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(app))
    monkeypatch.setattr(settings, "CONFIG_PATH", settings._PROJECT_SETTINGS_PATH)
    monkeypatch.setattr(license_store, "LICENSE_FILE_PATH", None)
    return data


def test_fixed_root_ignores_old_settings_previous_roots_and_roaming_license(installed, monkeypatch):
    data = installed
    for directory in [Path.home() / ".video-subber", Path.home() / ".tingmo", data]:
        directory.mkdir(exist_ok=True)
        (directory / "data-paths.json").write_text(json.dumps({
            "root": str(Path.home()), "previous": [str(Path.home())]}))
        (directory / "config.json").write_text('{"model":"large-v3"}')
    old_license = license_store.legacy_license_path()
    old_license.parent.mkdir(parents=True)
    old_license.write_text("old")
    assert paths.installed_data_dir() == paths.data_root() == paths.settings_root() == data
    assert paths.legacy_data_root() == data
    assert paths.default_data_location() == (data, "")
    assert not paths.previous_data_roots()
    assert paths.cuda_runtime_roots() == (data / "cuda-runtime",)
    assert paths.output_directory() == data / "成品"
    assert paths.config_file_path() == data / "settings" / "config.json"
    assert project_archive.project_path("任务") == data / "projects" / "任务.json"
    assert license_store.get_license_path() == data / "license" / "license.json"
    assert model_registry.get_entry("qwen_asr")["local_dir"] == data / "models" / "qwen_asr"
    assert settings.load_config()["model"] == settings.DEFAULT_MODEL
    assert not paths.config_file_path().exists()
    assert not list((data.parent / "App").iterdir())
    status = settings.data_directory_status(include_cuda=False)
    assert status["fixed_root"] is True and not status["error"] and not status["previous"]
    with pytest.raises(ValueError):
        settings.set_data_directory(str(Path.home() / "变更"))
    assert not (Path.home() / "变更").exists()
    monkeypatch.delenv("VSUB_INSTALL_DIR")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(data.parent / "App/backend-dist/tingmo-backend.exe"))
    assert paths.data_root() == data


def test_private_settings_license_model_catalog_and_custom_output(installed):
    data = installed
    chosen = settings.validate_output_choice(str(Path.home()))
    settings.save_config({"savePath": chosen, "apiKeys": [{"key": "fixture-key"}]})
    assert paths.output_directory(settings.load_config()["savePath"]) == Path.home() / "听墨成品"
    assert settings.data_directory_status(include_cuda=False)["output"] == chosen
    license_data = dict(format=1, payload_b64="fixture", signature="fixture-signature", ignored="extra")
    license_path = license_store.save_license_data(license_data)
    assert license_path == data / "license/license.json"
    assert "ignored" not in json.loads(license_path.read_text())
    model_cache.save_catalog({"demo": {}})
    for p in [data / "settings/config.json", license_path, data / "temp/models_dev_catalog.json"]:
        assert paths.owned_data_file(p), p
        marker = paths.data_owner_path(p)
        assert "fixture" not in marker.read_text(encoding="utf-8")
    assert not list((data.parent / "App").iterdir())
    settings.save_config({"savePath": ""})
    assert settings.data_directory_status(include_cuda=False)["output"] == str(data / "成品")


@pytest.mark.parametrize("bad", ["App", "Data/jobs", "Data/settings", "Data/temp", "Data/.file-owners"])
def test_cannot_redirect_output_into_program_or_internal_data(installed, bad):
    target = installed.parent / bad
    target.mkdir(exist_ok=True)
    with pytest.raises(ValueError):
        settings.save_config({"savePath": str(target)})
    with pytest.raises(ValueError):
        settings.validate_output_choice(str(target))
    with pytest.raises(ValueError):
        paths.output_directory(str(target))
    assert not list(target.iterdir())


def test_update_never_introduces_a_second_app_directory(installed, monkeypatch):
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(installed.parent / "App/App"))
    with pytest.raises(ValueError):
        paths.data_root()
    assert not (installed.parent / "App/Data").exists()


@pytest.mark.parametrize("directory", ["settings", "license"])
@pytest.mark.parametrize("cause", ["redirect", "shared"])
def test_sensitive_files_not_written_to_redirected_or_shared_directories(
        installed, monkeypatch, directory, cause):
    if cause == "redirect":
        (installed / directory).symlink_to(Path.home(), target_is_directory=True)
    else:
        monkeypatch.setattr(paths, "windows_path_is_private", lambda _: False)
    with pytest.raises(OSError):
        if directory == "settings":
            settings.save_config({"apiKeys": [{"key": "fixture-only"}]})
        else:
            license_store.save_license_data(dict(format=1, payload_b64="a", signature="b"))
    assert not list(Path.home().iterdir())
    assert not list((installed.parent / "App").iterdir())
    assert not (installed / "settings/config.json").exists()
    assert not (installed / "license/license.json").exists()


def test_unchanged_foreign_files_and_failed_license_write_are_never_registered(installed, monkeypatch):
    path = installed / "license/license.json"
    path.parent.mkdir()
    path.write_bytes(b"unrelated")
    with pytest.raises(OSError):
        license_store.save_license_data(dict(format=1, payload_b64="a", signature="b"))
    assert path.read_bytes() == b"unrelated"
    path.unlink()
    def denied(*args):
        raise PermissionError("fixture")
    monkeypatch.setattr(os, "replace", denied)
    with pytest.raises(OSError):
        license_store.save_license_data(dict(format=1, payload_b64="a", signature="b"))
    assert not path.exists() and not paths.data_owner_path(path).exists()


def test_license_read_refuses_redirected_file_without_activating(installed, monkeypatch):
    from backend import license_client
    monkeypatch.setattr(license_client, "is_license_enforced", lambda: True)
    monkeypatch.setattr(license_client, "get_device_hash", lambda: "fixture")
    actual = Path.home() / "unrelated"
    actual.write_bytes(b"not a license")
    path = installed / "license/license.json"
    path.parent.mkdir()
    path.symlink_to(actual)
    result = license_client.get_license_status()
    assert not result["activated"] and result["reason"] == "io_error"
    assert actual.read_bytes() == b"not a license"


def test_preexisting_default_directory_only_records_new_deliveries(installed):
    folder = installed / "成品"
    folder.mkdir()
    foreign = folder / "自行存放.txt"
    foreign.write_bytes(b"private")
    outputs.ensure_output_folder(folder)
    outputs.record_default_output(outputs.output_file_receipt(foreign, created=False))
    assert outputs.owned_default_output(foreign) is None
    assert outputs.output_folder_identity(folder) is None
    new = folder / "新文稿.txt"
    new.write_bytes(b"new")
    receipt = outputs.output_file_receipt(new, created=True)
    outputs.record_default_output(receipt)
    assert outputs.owned_default_output(new) == receipt
    new.write_bytes(b"edited")
    assert outputs.owned_default_output(new) is None
    assert foreign.read_bytes() == b"private"


def test_existing_output_link_and_foreign_marker_are_preserved(installed):
    folder = installed / "成品"
    folder.symlink_to(Path.home(), target_is_directory=True)
    with pytest.raises(ValueError):
        outputs.ensure_output_folder(folder)
    assert not list(Path.home().iterdir())
    folder.unlink()
    outputs.ensure_output_folder(folder)
    path = folder / "文稿.txt"
    path.write_bytes(b"fixture")
    marker = outputs.output_owner_path(path)
    marker.parent.mkdir()
    marker.write_bytes(b"foreign")
    with pytest.raises(OSError):
        outputs.record_default_output(outputs.output_file_receipt(path, created=True))
    assert marker.read_bytes() == b"foreign" and not outputs.owned_default_output(path)


def test_non_windows_keeps_user_roots_and_explicit_model_directory(installed, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert paths.installed_data_dir() is None
    assert paths.settings_root() == Path.home() / ".tingmo"
    assert paths.data_root() == Path.home() / ".video-subber"
    assert license_store.get_license_path() == Path.home() / "Library/Application Support/TingMo/license.json"


def test_installer_rejects_modified_sources_and_includes_layout_checks():
    source = Path(__file__).resolve().parents[1] / "src-tauri/windows/prepare_installer.py"
    spec = importlib.util.spec_from_file_location("tingmo_template", source)
    template = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(template)
    with pytest.raises(ValueError):
        template.prepare(b"foreign installer")
    assert 'StrCpy $INSTDIR "$INSTDIR\\App"' in template.LAYOUT
    assert ".tingmo-program.json" in template.RESTORE
    assert "TingMoRemoveProgram" in template.LAYOUT
    assert 'WriteUninstaller "$TingMoStage\\uninstall.exe"' in template.PUBLISH
    assert "TINGMO_CHECK_REGISTRATION" in template.REGISTRY_CLEANUP
    upstream = os.environ.get("TINGMO_TEST_PINNED_INSTALLER")
    if upstream:
        rendered = template.prepare(Path(upstream).read_bytes())
        section = rendered.split("Section Install\n", 1)[1].split("SectionEnd", 1)[0]
        assert section.index("Call TingMoPrepareLayout") < section.index("TINGMO_TAKE_LEASE")
        assert section.index("TINGMO_TAKE_LEASE") < section.index("TINGMO_BEGIN_INSTALL_WRITE")
        assert section.index("publish") < section.index("InstallLocation") < section.index("TINGMO_FINISH_INSTALL")
        assert 'Delete "$INSTDIR' not in rendered and 'RMDir /REBOOTOK' not in rendered
        assert rendered.index("Call un.TingMoCheckProgram") < rendered.index("!insertmacro TINGMO_UNINSTALL_PANEL")
        assert rendered.index("Call un.TingMoRemoveProgram") < rendered.index("DeleteRegKey HKCU")
        assert "finish" in rendered and "$TingMoRemoval" in rendered


def _owned(path, body=b"test"):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(body)
    assert paths.record_managed_file(path)
    return path


def _managed_whisper(monkeypatch):
    monkeypatch.setattr(manager, "choose_whisper_backend", lambda: "faster")
    monkeypatch.setattr(manager, "_downloads", {})
    target = manager._model_storage_dir("large-v2")
    _owned(target / "config.json", b"{}")
    _owned(target / "weights.bin")
    manager.write_ready_manifest("large-v2", target)
    return target


def test_settings_delete_skips_personal_files_and_sdk_metadata(installed, monkeypatch):
    target = _managed_whisper(monkeypatch)
    foreign = [target / "笔记.txt", target / ".msc"]
    for item in foreign:
        item.write_bytes(b"keep")
    reply = prepare.delete_model_if_idle("large-v2")
    assert all(p.read_bytes() == b"keep" for p in foreign)
    assert reply["deleted"] and not manager.is_model_ready("large-v2")
    assert not (target / "weights.bin").exists()


def test_only_owned_whisper_is_removed(installed, monkeypatch):
    target = _managed_whisper(monkeypatch)
    assert prepare.delete_model_if_idle("large-v2")["deleted"]
    assert not target.exists()


@pytest.mark.parametrize("change", ["content", "identity", "link", "shared", "during-hash"])
def test_whisper_delete_preserves_ineligible_model_file(installed, monkeypatch, change):
    target = _managed_whisper(monkeypatch)
    weight = target / "weights.bin"
    replacement = installed / "personal"
    replacement.write_bytes(b"test")
    if change == "content":
        weight.write_bytes(b"keep")
    if change == "identity":
        replacement.replace(weight)
    if change == "link":
        weight.unlink()
        weight.symlink_to(replacement)
    if change == "shared":
        monkeypatch.setattr(paths, "windows_path_is_private", lambda p: p != weight)
    if change == "during-hash":
        digest = outputs.content_digest
        def change_after_hash(path):
            result = digest(path)
            if path == weight and replacement.exists():
                replacement.replace(weight)
            return result
        monkeypatch.setattr(outputs, "content_digest", change_after_hash)
    prepare.delete_model_if_idle("large-v2")
    assert weight.read_bytes() == (b"keep" if change == "content" else b"test")


@pytest.mark.parametrize("full", [False, True])
def test_repair_refuses_to_replace_personal_weight(installed, monkeypatch, full):
    entry = model_registry.get_entry("sensevoice")
    target = entry["local_dir"]
    weight = _owned(target / "model.pt")
    if not full:
        model_registry.write_manifest_v2("sensevoice")
    weight.write_bytes(b"mine")
    note = target / "个人笔记"
    note.write_bytes(b"keep")
    def download(repo, folder, **kwargs):
        (folder / "model.pt").write_bytes(b"test")
        return {"model.pt"}
    monkeypatch.setattr(prepare, "_snapshot_download", download)
    plan = prepare._plan_repair("sensevoice")
    state = {}
    prepare._execute_repair(plan, state)
    assert weight.read_bytes() == b"mine" and note.read_bytes() == b"keep"
    assert not state["ready"] and str(target) in state["error"] and "移" in state["error"]


@pytest.mark.parametrize("full", [False, True])
def test_regular_repair_reuses_owned_files_and_skips_foreign_entries(installed, monkeypatch, full):
    target = model_registry.get_entry("sensevoice")["local_dir"]
    weight = _owned(target / "model.pt")
    config = _owned(target / "config.json", b"{}")
    if not full:
        model_registry.write_manifest_v2("sensevoice")
        weight.unlink()
    note = target / "个人笔记"
    note.write_bytes(b"keep")
    def download(repo, folder, **kwargs):
        assert folder != target and folder.is_relative_to(installed)
        (folder / "model.pt").write_bytes(b"test")
        (folder / ".msc").write_bytes(b"metadata")
        if full:
            (folder / "config.json").write_bytes(b"{}")
            return {"model.pt", "config.json"}
        assert kwargs["allow_patterns"] == ["model.pt"]
        return {"model.pt"}
    monkeypatch.setattr(prepare, "_snapshot_download", download)
    state = {}
    prepare._execute_repair(prepare._plan_repair("sensevoice"), state)
    assert state["ready"], state
    assert note.read_bytes() == b"keep" and not paths.owned_data_file(note)
    assert paths.owned_data_file(weight) and paths.owned_data_file(config)
    assert paths.owned_data_file(target / "manifest.json")
    assert {f["path"] for f in manifests.read_manifest(target)["files"]} == {"model.pt", "config.json"}


@pytest.mark.parametrize("name", ["manifest.json", "manifest.json.tmp", "config.json"])
def test_installed_download_cannot_take_over_same_name(installed, monkeypatch, name):
    target = model_registry.get_entry("qwen_fa")["local_dir"]
    target.mkdir(parents=True)
    foreign = target / name
    foreign.write_bytes(b"mine")
    def download(repo, folder, **kwargs):
        (folder / "config.json").write_bytes(b"{}")
        return {"config.json"}
    monkeypatch.setattr(prepare, "_snapshot_download", download)
    state = {}
    prepare._download_registry_model("qwen_fa",state)
    assert foreign.read_bytes() == b"mine"
    assert not paths.owned_data_file(foreign)
    if name != "manifest.json.tmp":
        assert str(target) in state["error"] and state.get("progress") != 100


@pytest.mark.parametrize("mixed", [False, True])
def test_activated_runtime_can_only_clean_verified_old_members(installed, monkeypatch, mixed):
    monkeypatch.setattr(prepare, "_check_cuda_pack_handles", lambda _: None)
    folder = installed / "cuda-runtime/py312-torch2.9-cu126"
    pkg = folder / "site-packages/torch"
    pkg.mkdir(parents=True)
    own, changed, extra = pkg / "lib.dll", pkg / "model.bin", pkg / "我的笔记"
    own.write_bytes(b"owned")
    changed.write_bytes(b"test")
    records = [paths.managed_receipt(p) for p in (own,changed)]
    assert write_json_archive(folder / "manifest.json", dict(schema_version=1,ready=True,
                              compat_tag=folder.name,files=records))
    if mixed:
        changed.write_bytes(b"edit")
        extra.write_bytes(b"mine")
    prepare._clean_old_cuda_packs(model_registry.CUDA_TAG)
    if mixed:
        assert changed.read_bytes() == b"edit" and extra.read_bytes() == b"mine"
    else:
        assert not folder.exists()
    assert not own.exists()


def test_resume_stopped_sdk_download_without_leaving_large_duplicate(installed):
    state = {}
    target = model_registry.get_entry("sensevoice")["local_dir"]
    def interrupted(folder):
        state["_started_files"] = ["config.json", "model.pt"]
        state["_completed_files"] = ["config.json"]
        (folder / "config.json").write_bytes(b"{}")
        (folder / ".msc").write_bytes(b"test SDK cache")
        (folder / "._____temp").mkdir()
        (folder / "._____temp/model.pt").write_bytes(b"hal")
        raise manager.DownloadStopped()
    with pytest.raises(manager.DownloadStopped):
        manifests.download_model(target, state, interrupted)
    assert manifests.pending_bytes(target) == 5
    def resume(folder):
        assert (folder / ".msc").read_bytes() == b"test SDK cache"
        partial = folder / "._____temp/model.pt"
        assert partial.read_bytes() == b"hal"
        with partial.open("ab") as stream:
            stream.write(b"f")
        partial.rename(folder / "model.pt")
        return {"model.pt"}
    records = manifests.download_model(target, state, resume)
    assert {item["path"] for item in records} == {"model.pt", "config.json"}
    assert (target / "model.pt").read_bytes() == b"half"
    assert paths.owned_data_file(target / "model.pt")
    assert not any(p.is_file() for p in (installed / "temp").rglob("*"))
    assert not (installed / "temp/downloads").exists()


def test_new_personal_file_during_download_and_tampered_sdk_cache_are_preserved(installed):
    state = {}
    target = model_registry.get_entry("sensevoice")["local_dir"]
    seen = []
    def download(folder):
        seen.append(folder)
        state["_started_files"] = ["model.pt"]
        (folder / "model.pt").write_bytes(b"app")
        (folder / ".msc").write_bytes(b"app")
        (target / "model.pt").write_bytes(b"mine")
        return {"model.pt"}
    with pytest.raises(manifests.ProtectedFileError):
        manifests.download_model(target, state, download)
    assert (target / "model.pt").read_bytes() == b"mine"
    assert not paths.owned_data_file(target / "model.pt")
    (seen[0] / ".msc").write_bytes(b"edited")
    with pytest.raises(manifests.ProtectedFileError):
        manifests.download_model(target, state, download)
    assert len(seen) == 1 and (seen[0] / ".msc").read_bytes() == b"edited"


def test_failed_download_does_not_discard_intact_owned_weight(installed, monkeypatch):
    import errno
    entry = model_registry.get_entry("sensevoice")
    weight = _owned(entry["local_dir"] / "model.pt")
    proof = paths.owned_data_file(weight)
    def disk_full(repo, folder, **options):
        raise OSError(errno.ENOSPC, "fixture")
    monkeypatch.setattr(prepare, "_snapshot_download", disk_full)
    state = {}
    prepare._execute_repair(prepare._plan_repair("sensevoice"), state)
    assert paths.owned_data_file(weight) == proof
    assert not state["ready"] and "磁盘空间不足" in state["error"]


def test_installed_cuda_probe_failure_can_retry_without_redownload_or_claiming_user_wheel(
        installed, monkeypatch):
    import hashlib
    from threading import Event
    from zipfile import ZipFile
    from backend import desktop_entry

    root = installed / "cuda-runtime"
    wheel = root / ".downloads" / model_registry.CUDA_TAG / "wheels" / model_registry.CUDA_WHEEL
    wheel.parent.mkdir(parents=True)
    with ZipFile(wheel, "w") as package:
        package.writestr("torch/__init__.py", "")
        package.writestr("torch/lib/sample.dll", b"demo")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    monkeypatch.setattr(model_registry, "CUDA_WHEEL_SHA256", digest)
    monkeypatch.setattr(prepare, "_check_cuda_pack_handles", lambda _: None)
    monkeypatch.setattr(prepare, "_download_cuda_manifest", lambda *_: pytest.fail("不可联网"))
    def fail(folder):
        raise RuntimeError("probe failed")
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", fail)
    first = {}
    prepare._download_cuda_runtime("cuda_runtime", first, Event())
    assert "没通过" in first["error"]
    assert len(paths.runtime_file_receipts(root / model_registry.CUDA_TAG / "manifest.json")) == 2
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", lambda _: None)
    second = {}
    prepare._download_cuda_runtime("cuda_runtime", second, Event())
    assert second.get("progress") == 100 and not second.get("error"), second
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == digest
    assert paths.owned_data_file(wheel) is None


@pytest.mark.parametrize("relative", ["wheels/" + model_registry.CUDA_WHEEL, "manifest.json", ".msc"])
def test_cuda_download_does_not_modify_foreign_cache(installed, monkeypatch, relative):
    from threading import Event
    path = installed / "cuda-runtime/.downloads" / model_registry.CUDA_TAG / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b"keep")
    monkeypatch.setattr(prepare, "_download_cuda_manifest", lambda *_: pytest.fail("不可联网"))
    state = {}
    prepare._download_cuda_runtime("cuda_runtime", state, Event())
    assert path.read_bytes() == b"keep" and not paths.owned_data_file(path)
    assert str(path) in state.get("error", "")


def test_unchanged_cache_cannot_be_replaced_while_sdk_is_running(installed):
    target = installed / "models/sensevoice"
    cache = installed / "temp/downloads/models/sensevoice/model.pt"
    _owned(cache, b"trusted")
    def reused(folder):
        assert folder == cache.parent
        cache.write_bytes(b"edited")
        return set()
    with pytest.raises(manifests.ProtectedFileError):
        manifests.download_model(target, {}, reused)
    assert cache.read_bytes() == b"edited" and not paths.owned_data_file(cache)
    assert not (target / "model.pt").exists()


def test_forced_cancel_records_only_the_current_sdk_parts(installed, monkeypatch):
    from types import SimpleNamespace
    target = installed / "temp/downloads/models/whisper/faster/large-v2"
    state = {"downloading": True}
    manifests.begin_download(target, state)
    state["_started_files"] = ["weights.bin"]
    partial = target / "._____temp/weights.bin_0_15999"
    partial.parent.mkdir()
    partial.write_bytes(b"partial")
    foreign = partial.with_name("user")
    foreign.write_bytes(b"mine")
    process = SimpleNamespace(is_alive=lambda: not state.get("done"),
                              terminate=lambda: state.update(done=True), join=lambda **_: None)
    monkeypatch.setattr(manager, "_downloads", {"large-v2": {"state": state, "process": process}})
    manager.cancel_download("large-v2")
    assert paths.owned_data_file(partial) and not paths.owned_data_file(foreign)
    assert state["cancelled"] and partial.read_bytes() == b"partial"


def test_installed_cuda_first_download_records_manifest_and_removes_only_its_own_wheel(
        installed, monkeypatch):
    import hashlib
    from threading import Event
    from zipfile import ZipFile
    from backend import desktop_entry
    from types import SimpleNamespace

    root = installed / "cuda-runtime"
    download = root / ".downloads" / model_registry.CUDA_TAG
    wheel = download / "wheels" / model_registry.CUDA_WHEEL
    def request_manifest(model_id, file_path, local_dir):
        target = Path(local_dir) / file_path
        target.write_text(json.dumps({"compatibility_tag": model_registry.CUDA_TAG}))
        return str(target)
    def download_wheel(repo, folder, **kwargs):
        assert folder == download and kwargs["allow_patterns"] == [f"wheels/{wheel.name}"]
        wheel.parent.mkdir()
        with ZipFile(wheel, "w") as package:
            package.writestr("torch/__init__.py", "")
            package.writestr("torch/lib/sample.dll", b"demo")
        monkeypatch.setattr(model_registry, "CUDA_WHEEL_SHA256", hashlib.sha256(wheel.read_bytes()).hexdigest())
        return {f"wheels/{wheel.name}"}
    monkeypatch.setitem(sys.modules, "modelscope.hub.file_download",
                        SimpleNamespace(model_file_download=request_manifest))
    monkeypatch.setitem(sys.modules, "modelscope.hub.errors",
                        SimpleNamespace(FileDownloadError=OSError, NotExistError=FileNotFoundError))
    monkeypatch.setattr(prepare, "_snapshot_download", download_wheel)
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", lambda _: None)
    state = {}
    prepare._download_cuda_runtime("cuda_runtime", state, Event())
    assert state.get("progress") == 100 and not state.get("error"), state
    assert not wheel.exists()
    assert paths.owned_data_file(download / "manifest.json")
    assert len(paths.runtime_file_receipts(root / model_registry.CUDA_TAG / "manifest.json")) == 2
