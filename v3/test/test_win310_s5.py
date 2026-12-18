"""只用本次创建的合成文件，绝不调用 Windows 安装器。"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend import desktop_entry, output_artifacts as outputs, runtime_paths as paths
from backend import uninstall_inventory as uninstall
from backend.core.safe_archive import write_json_archive


@pytest.fixture()
def data(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "测试 听墨" / "Data"
    app = root.with_name("App")
    app.mkdir(parents=True)
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(app))
    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(paths, "windows_path_is_private", lambda _: True)
    return root


def file(path, body="仅限测试", *, managed=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    if managed:
        assert paths.record_managed_file(path)
    return path


def output(data, name="课堂.txt", body="听写稿"):
    folder = data / "成品"
    outputs.ensure_output_folder(folder)
    path = file(folder / name, body, managed=False)
    receipt = outputs.output_file_receipt(path, created=True)
    outputs.record_default_output(receipt)
    return path, receipt


def task(data, job_id="aaaaaaaaaa", *, delivered=None, name="课堂.txt"):
    job = data / "jobs" / job_id
    run = "3" * 32
    doc = file(job / ".exports" / run / name, "听写稿")
    meta = {"status": "done" if delivered else "error", "run_id": run,
            "source_path": str(data.parent / "原片.mp4"), "result_txt": str(doc)}
    assert write_json_archive(job / "meta.json", meta)
    if delivered:
        assert outputs.record_output_folder(job, run, Path(delivered["path"]).parent,
                                            files={"txt": delivered}, output_mode="txt")
    return job, doc


def targets(inv):
    return {item["kind"]: item for item in inv["cleanup_targets"]}


def request(inv, mode="full", selected=(), consent=()):
    return {"snapshot": inv["snapshot"], "mode": mode, "selected": list(selected),
            "consent": list(consent)}


def apply(inv, *args, **kwargs):
    return uninstall.cleanup_inventory(request(inv, *args, **kwargs), authorized=lambda: True)


def test_inventory_only_lists_proven_data_for_this_app_and_is_readonly(data, capsys):
    keep = file(data / "models/whisper/用户放入.bin", managed=False)
    owner = file(data / "models/whisper/听墨下载.bin")
    modified = file(data / "logs/client.log")
    modified.write_text("改动", encoding="utf-8")
    private = file(data / "成品/私人.srt", managed=False)
    txt, _ = output(data)
    outside = file(data.parent / "另存/听墨成品/私人.txt", managed=False)
    before = {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}
    assert desktop_entry.main(["--uninstall-inventory"]) == 0
    inv = json.loads(capsys.readouterr().out)
    assert {Path(row["path"]) for row in inv["cleanup_targets"]} == {owner.parent, txt}
    assert inv["ready"] and inv["schema_version"] == 2
    assert set(before) == {p for p in data.rglob("*") if p.is_file()}
    assert before == {p: p.read_bytes() for p in before}
    assert {keep, modified, private} <= {Path(row["path"]) for row in inv["unresolved"]}
    assert str(outside) not in str(inv)
    assert "听写稿" not in str(inv)


def test_full_removes_owned_files_including_draft_and_leaves_originals(data):
    own = [file(data / path) for path in (
        "settings/config.json", "license/license.json", "logs/backend-startup.log",
        "temp/测试缓存", "projects/test.json", "updates/update.exe", "models/qwen_asr/权重.bin")]
    assert write_json_archive(own[0], {"configVersion": 2, "model": "测试", "apiKeys": ["仅作测试"]})
    job, doc = task(data, name="只此一稿.txt")
    sole = output(data)[0]
    keep = [file(data / path, managed=False) for path in (
        "成品/原片.mp4", "成品/自己的.txt", "models/qwen_asr/手放.bin", "logs/自己.log",
        "jobs/aaaaaaaaaa/用户放进来的文件.txt")]
    keep.append(file(data.parent / "外部/听墨成品/课堂.txt", managed=False))
    edited, _ = output(data, "修改稿.txt")
    edited.write_text("用户已修改", encoding="utf-8")
    keep.append(edited)
    inv = uninstall.build_inventory()
    assert set(targets(inv)) >= {"settings", "keys", "license", "models", "logs", "updates",
                                 "temp", "projects", "jobs", "output"}
    assert "仅作测试" not in str(inv)
    assert targets(inv)["jobs"]["risks"] == [{"path": str(doc), "peer": None}]
    result = apply(inv)
    assert not result["notices"]
    assert not any(p.exists() for p in [*own, doc, sole, job / "meta.json"])
    assert not outputs.output_owner_path(sole).exists()
    assert all(p.is_file() for p in keep)


def test_custom_all_needs_separate_decisions_for_last_copy_and_unsaved_job(data):
    out, receipt = output(data)
    delivered, doc = task(data, delivered=receipt)
    pending, sole = task(data, "bbbbbbbbbb", name="未交付.txt")
    log = file(data / "logs/运行记录.log")
    inv = uninstall.build_inventory()
    items = inv["cleanup_targets"]
    assert len(items) == 4
    chosen = [item["id"] for item in items]
    assert targets(inv)["output"]["risks"] == [
        {"path": str(out), "peer": next(i["id"] for i in items if i["path"] == str(delivered))}]
    assert not apply(inv, "custom", chosen)["notices"]
    assert not log.exists() and not doc.exists()
    assert sole.is_file() and out.is_file() and (pending / "meta.json").is_file()
    inv = uninstall.build_inventory()
    chosen = [i["id"] for i in inv["cleanup_targets"]]
    assert not apply(inv, "custom", chosen, [targets(inv)["jobs"]["id"]])["notices"]
    assert not sole.exists() and out.is_file()


@pytest.mark.parametrize("kind,retained", [("keys", "model"), ("settings", "apiKeys")])
def test_settings_and_keys_can_be_cleared_separately_without_disclosure(data, kind, retained):
    config = data / "settings/config.json"
    config.parent.mkdir()
    assert write_json_archive(config, {"configVersion": 2, "apiKeys": ["模拟密钥"], "model": "测试模型"})
    inv = uninstall.build_inventory()
    assert "模拟密钥" not in str(inv) and "测试模型" not in str(inv)
    assert {i["kind"] for i in inv["cleanup_targets"]} == {"settings", "keys"}
    assert not apply(inv, "custom", [targets(inv)[kind]["id"]])["notices"]
    assert set(json.loads(config.read_text())) == {"configVersion", retained}
    assert paths.owned_data_file(config)


def test_no_data_mode_or_path_payload_can_trigger_cleaning(data):
    log = file(data / "logs/log.txt")
    inv = uninstall.build_inventory()
    assert inv.get("ready")
    for mode, selected, consent in (
        ("program", [], []), ("other", [], []), ("custom", [str(log)], []),
        ("full", [str(log)], []), ("custom", [], ["guessed-id"]),
    ):
        with pytest.raises(ValueError):
            apply(inv, mode, selected, consent)
    with pytest.raises(PermissionError):
        uninstall.cleanup_inventory(request(inv), authorized=lambda: False)
    assert desktop_entry.main(["--uninstall-cleanup"]) == 1
    assert desktop_entry.main(["--uninstall-inventory", "--uninstall-cleanup"]) == 1
    assert log.is_file()


def test_refresh_detects_same_size_same_date_changes_and_replaced_paths(data):
    old = file(data / "models/sensevoice/model", "abc")
    log = file(data / "logs/keep")
    out, _ = output(data)
    inv = uninstall.build_inventory()
    assert inv.get("ready")
    stamp = old.stat()
    old.write_text("xyz", encoding="utf-8")
    os.utime(old, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement = file(data / "新", "听写稿", managed=False)
    replacement.replace(out)
    result = apply(inv)
    assert result["notices"] and result["changed"]
    assert old.read_text() == "xyz" and log.exists() and out.exists()


def test_shared_folder_links_original_sources_and_unknown_empty_dirs_are_preserved(data, monkeypatch):
    original, _ = output(data, "input.mp4")
    job, _ = task(data)
    assert write_json_archive(job / "meta.json", {"source_path": str(original)})
    shared = file(data / "models/qwen_fa/weights")
    hardlink = file(data / "updates/linked.exe")
    os.link(hardlink, data.parent / "other")
    external = file(data.parent / "outside/personal", managed=False)
    symlink = data / "logs"
    symlink.symlink_to(external.parent, target_is_directory=True)
    untouched = data / "updates/untouched"
    untouched.mkdir()
    monkeypatch.setattr(paths, "windows_path_is_private", lambda p: p != shared.parent)
    inv = uninstall.build_inventory()
    assert not {Path(i["path"]) for i in inv["cleanup_targets"]} & {original, shared.parent, hardlink, symlink}
    if inv.get("ready"):
        apply(inv)
    assert all(p.is_file() for p in [original, hardlink, external, shared])
    assert symlink.is_symlink() and untouched.is_dir()


def test_cuda_uses_per_file_manifest_not_extension_or_sibling_ownership(data):
    base = data / "cuda-runtime/py312-torch2.8-cu126"
    lib = file(base / "site-packages/torch/gpu.dll", managed=False)
    other = file(lib.with_name("用户.dll"), managed=False)
    receipt = paths.managed_receipt(lib)
    assert write_json_archive(base / "manifest.json", {"files": [receipt]})
    inv = uninstall.build_inventory()
    assert targets(inv).get("runtime")
    assert not apply(inv)["notices"]
    assert not lib.exists() and other.exists()


def test_inaccessible_tree_cannot_enable_full_removal(data, monkeypatch):
    own = file(data / "logs/trace")
    monkeypatch.setattr(paths, "windows_path_is_private", lambda p: p != data)
    inv = uninstall.build_inventory()
    assert inv.get("ready") is False
    with pytest.raises(ValueError):
        apply(inv)
    assert own.is_file()


def test_new_ui_no_whole_tree_fallback_or_storage_clear():
    base = Path(__file__).resolve().parents[1]
    page = (base / "frontend/desktop-maintenance.html").read_text(encoding="utf-8")
    assert "localStorage.clear" not in page and "confirmUninstall" not in page
    assert all(s in page for s in ("仅卸载程序", "自定义清理", "完全卸载", "最后一份", "未保存"))
    rust = (base / "src-tauri/src/uninstall.rs").read_text(encoding="utf-8").split("#[cfg(test)]")[0]
    assert "remove_dir_all" not in rust
    hook = (base / "src-tauri/windows/installer-hooks.nsh").read_text(encoding="utf-8").split(
        "!macro NSIS_HOOK_POSTUNINSTALL", 1)[1]
    assert "DeleteRegKey" not in hook and "RMDir" not in hook


def test_confirmation_rechecks_file_after_lock_check_and_reports_location(data):
    path = file(data / "logs/startup")
    inventory = uninstall.build_inventory()
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 2:
            path.write_text("用户已修改", encoding="utf-8")
        return True

    result = uninstall.cleanup_inventory(request(inventory), authorized=check)
    assert result["notices"] and result["notices"][0]["path"] == str(path)
    assert path.read_text(encoding="utf-8") == "用户已修改"


def test_preserve_user_created_output_directory_and_installer_markers(data):
    folder = data / "成品"
    folder.mkdir()
    out, _ = output(data)
    file(data / "logs/记录")
    log_dir = data / "logs"
    assert not apply(uninstall.build_inventory())["notices"]
    assert not out.exists() and folder.is_dir()
    assert log_dir.is_dir() and (data / ".file-owners").is_dir()


def test_custom_only_trusts_a_verified_copy_from_the_same_job_run(data):
    folder = data.parent / "外部/听墨成品"
    ext = file(folder / "课堂.txt", "听写稿", managed=False)
    receipt = outputs.output_file_receipt(ext, created=True)
    job, doc = task(data, delivered=receipt)
    inventory = uninstall.build_inventory()
    assert not targets(inventory)["jobs"]["risks"]
    assert ext not in {Path(i["path"]) for i in inventory["cleanup_targets"]}
    ext.write_text("另存文件发生了变化", encoding="utf-8")
    result = apply(inventory, "custom", [targets(inventory)["jobs"]["id"]])
    assert result["changed"] and doc.exists()
    inventory = uninstall.build_inventory()
    assert targets(inventory)["jobs"]["risks"][0].get("uncertain")
    assert not apply(inventory, "custom", [targets(inventory)["jobs"]["id"]])["notices"]
    assert job.is_dir() and doc.is_file() and ext.is_file()


def test_no_read_of_external_copy_without_proven_ownership_or_if_shared(data, monkeypatch):
    folder = data.parent / "外部/听墨成品"
    ext = file(folder / "课堂.txt", "听写稿", managed=False)
    receipt = outputs.output_file_receipt(ext, created=True)
    _, doc = task(data, delivered=receipt)
    monkeypatch.setattr(paths, "windows_path_is_private", lambda p: p != folder)
    verify = outputs.verified_output_file

    def guard(record, **kw):
        assert record.get("path") != str(ext)
        return verify(record, **kw)

    monkeypatch.setattr(outputs, "verified_output_file", guard)
    inv = uninstall.build_inventory()
    assert targets(inv)["jobs"]["risks"][0].get("uncertain")
    assert not apply(inv, "custom", [targets(inv)["jobs"]["id"]])["notices"]
    assert doc.exists() and ext.exists()


def test_permission_error_does_not_drop_ownership_or_silently_discard_file(data, monkeypatch):
    path = file(data / "logs/client.log")
    inv = uninstall.build_inventory()
    unlink = Path.unlink

    def deny(self, *args, **kwargs):
        if self == path:
            raise PermissionError(13, "测试拒绝访问", str(path))
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", deny)
    result = apply(inv)
    assert result["notices"] and result["notices"][0]["path"] == str(path)
    assert "13" in result["notices"][0]["reason"]
    assert path.is_file() and paths.owned_data_file(path)


def test_full_only_removes_intact_receipts_for_verified_missing_files(data):
    stale = file(data / "jobs/old/meta.json", "{}")
    old_out, _ = output(data)
    modified, _ = output(data, "手改.txt")
    edited = file(data / "logs/edited")
    stale.unlink()
    old_out.unlink()
    edited.unlink()
    modified.write_text("新内容", encoding="utf-8")
    bad_marker = paths.data_owner_path(edited)
    marker = json.loads(bad_marker.read_text())
    marker["created"] = False
    bad_marker.write_text(json.dumps(marker))
    personal = file(bad_marker.with_name("私人资料.json"), managed=False)
    inv = uninstall.build_inventory()
    assert "records" in targets(inv)
    preserved = {Path(i["path"]) for i in inv["unresolved"]}
    assert {bad_marker, personal, modified, outputs.output_owner_path(modified)} <= preserved
    assert not apply(inv)["notices"]
    assert not paths.data_owner_path(stale).exists()
    assert not outputs.output_owner_path(old_out).exists()
    assert all(p.is_file() for p in preserved)


def test_marker_for_inaccessible_file_must_not_be_treated_as_stale(data, monkeypatch):
    target = file(data / "logs/busy")
    marker = paths.data_owner_path(target)
    original = paths.direct_path_stat

    def deny(path):
        if path == target:
            raise PermissionError(str(path))
        return original(path)

    monkeypatch.setattr(paths, "direct_path_stat", deny)
    inv = uninstall.build_inventory()
    assert not inv["cleanup_targets"]
    assert str(marker) in {i["path"] for i in inv["unresolved"]}
    assert marker.exists() and target.exists()


def test_windows_locked_setup_file_is_checked_without_open_stat(data, monkeypatch):
    import ctypes
    import sys
    from io import BytesIO
    from unittest.mock import Mock

    install = data.with_name("App")
    exe = file(install / "backend-dist/tingmo-backend.exe", managed=False)
    desktop = file(install / "TingMo.exe", managed=False)
    setup = file(install / ".tingmo-setup.lock", managed=False)
    direct = paths.direct_path_stat
    root = install.parent.stat()
    expected_mutex = rf"Global\TingMo.Desktop.{root.st_dev:016x}.{root.st_ino:032x}"

    def locked(path):
        if path == setup:
            raise PermissionError("模拟 Windows 独占锁，普通属性查询拿不到链接数")
        if path.name in {"desktop-instance.lock", "desktop-instance-address"}:
            pytest.fail("清理前核验不应访问旧防双开文件")
        return direct(path)

    values = {"parent": desktop, "error": 32}
    kernel = Mock()
    kernel.OpenProcess.return_value = 100
    kernel.GetFileType.return_value = 3
    kernel.GetFileAttributesW.return_value = 0x80
    kernel.CreateFileW.return_value = ctypes.c_void_p(-1).value
    live_mutexes = {expected_mutex}
    kernel.OpenMutexW.side_effect = lambda access, inherit, name: 101 if name in live_mutexes else None

    def process(_handle, _flags, buffer, _size):
        buffer.value = str(values["parent"])
        return True

    kernel.QueryFullProcessImageNameW.side_effect = process
    monkeypatch.setattr(desktop_entry, "direct_path_stat", locked)
    monkeypatch.setattr(desktop_entry, "is_frozen", lambda: True)
    monkeypatch.setattr(desktop_entry, "sys", SimpleNamespace(
        platform="win32", executable=str(exe), stdin=SimpleNamespace(fileno=lambda: 3)))
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: fd))
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: kernel, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: values["error"], raising=False)
    assert desktop_entry._maintenance_authorized()
    kernel.OpenMutexW.assert_called_once_with(0x00100000, False, expected_mutex)
    kernel.CloseHandle.assert_any_call(101)
    kernel.CloseHandle.assert_any_call(100)
    kernel.CreateFileW.assert_called_once_with(str(setup), 0x80000000, 7, None, 3, 0x00200080, None)
    values["parent"] = data / "TingMo.exe"
    assert not desktop_entry._maintenance_authorized()
    values["parent"] = desktop
    kernel.GetFileType.return_value = 1
    assert not desktop_entry._maintenance_authorized()
    kernel.GetFileType.return_value = 3
    kernel.GetFileAttributesW.return_value = 0x400
    assert not desktop_entry._maintenance_authorized()
    kernel.GetFileAttributesW.return_value = 0x80
    kernel.CreateFileW.return_value = 123  # 安装器失去独占锁
    assert not desktop_entry._maintenance_authorized()
    kernel.CreateFileW.return_value = ctypes.c_void_p(-1).value
    values["error"] = 5  # 权限错误不能当作已锁定
    assert not desktop_entry._maintenance_authorized()
    values["error"] = 32
    # 即使旧文件都残留、另一份安装仍运行，也不能授权清理本安装。
    old_lock = file(install / "desktop-instance.lock", "旧锁", managed=False)
    old_address = file(install / "desktop-instance-address", "旧地址", managed=False)
    other = data.parent.parent.stat()
    live_mutexes.clear()
    live_mutexes.add(rf"Global\TingMo.Desktop.{other.st_dev:016x}.{other.st_ino:032x}")
    assert not desktop_entry._maintenance_authorized()
    owned_log = file(data / "logs/已登记.log")
    personal = file(data / "logs/个人文件.txt", "保留", managed=False)
    inventory = uninstall.build_inventory()
    selected = request(inventory, "custom", [targets(inventory)["logs"]["id"]])

    def clean_selected():
        desktop_entry.sys.stdin.buffer = BytesIO(json.dumps(selected).encode("utf-8"))
        return desktop_entry.main(["--uninstall-cleanup"])

    assert clean_selected() == 1
    assert owned_log.is_file()
    live_mutexes.add(expected_mutex)
    assert clean_selected() == 0
    assert not owned_log.exists()
    assert personal.read_text(encoding="utf-8") == "保留"
    assert old_lock.read_text(encoding="utf-8") == "旧锁"
    assert old_address.read_text(encoding="utf-8") == "旧地址"
    kernel.CreateMutexW.assert_not_called()


def test_cleanup_pipe_accepts_only_authorized_ids_and_never_starts_service(data, monkeypatch, capsys):
    from io import BytesIO

    path = file(data / "logs/trace")
    inv = uninstall.build_inventory()
    monkeypatch.setattr(desktop_entry, "_maintenance_authorized", lambda: True)
    monkeypatch.setattr(desktop_entry, "_mount_windows_cuda_runtime", lambda *a, **kw: pytest.fail("禁止探测显卡"))

    def send(payload):
        raw = json.dumps(payload).encode()
        monkeypatch.setattr(desktop_entry, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=BytesIO(raw))))
        return desktop_entry.main(["--uninstall-cleanup"])

    assert send({**request(inv), "path": str(path)}) == 1
    assert path.is_file()
    assert send(request(inv, "custom", [targets(inv)["logs"]["id"]])) == 0
    assert json.loads(capsys.readouterr().out) == {"changed": False, "notices": []}
    assert not path.exists()


def test_short_window_keeps_risk_summary_and_full_path_in_details():
    from test.test_v310b_update_ui import run_maintenance_panel

    run_maintenance_panel(r"""
    const long='访谈'+('长'.repeat(190))+'<img onerror="fake">.txt';
    job.risks[0].path=root+'jobs\\0123456789\\'+long;
    await loadInventory();
    assert.ok($('inventoryStatus').textContent.length<90);
    assert.match($('inventoryStatus').textContent,/未保存.*\n.*访谈.*无法恢复/);
    click('details');
    assert.ok($('detailList').textContent.includes(job.risks[0].path));
    click('closeDetails');
    await Promise.all([click('full'),click('full')]);
    assert.equal(commands().filter(name=>name==='maintenance_cleanup').length,1);
""")


def test_replace_after_digest_preserves_new_file_and_ownership_marker(data, monkeypatch):
    target = file(data / "logs/last", "相同内容")
    inv = uninstall.build_inventory()
    read = paths.owned_data_file
    checks = 0

    def swap_after_verify(path):
        nonlocal checks
        record = read(path)
        if path == target:
            checks += 1
            if checks == 2:
                new = file(data / "手放", "相同内容", managed=False)
                new.replace(path)
        return record

    monkeypatch.setattr(paths, "owned_data_file", swap_after_verify)
    result = apply(inv)
    assert result["notices"] and result["notices"][0]["path"] == str(target)
    assert target.exists() and paths.data_owner_path(target).exists()


def test_cleaning_only_version_cache_keeps_preferences_and_interface(data):
    from test.test_v310b_update_ui import run_maintenance_panel

    version = file(data / ".version", '{"version":"3.10"}')
    config = file(data / "settings/config.json", '{"configVersion":2,"model":"fixture"}')
    inv = uninstall.build_inventory()
    entry = next(item for item in inv["cleanup_targets"] if item["path"] == str(version))
    run_maintenance_panel("inventory.cleanup_targets=" + json.dumps([entry]) + r""";
    await loadInventory();
    click('custom');click('selectAll');
    await click('run');
    assert.equal(commands().at(-1),'maintenance_finish');
    assert.deepEqual(storage,before);
""")
    assert entry["kind"] == "temp"
    assert not apply(inv, "custom", [entry["id"]])["notices"]
    assert not version.exists() and paths.owned_data_file(config)


def test_relocated_draft_directory_requires_a_new_review_even_if_file_did_not_change(data):
    job, draft = task(data)
    inv = uninstall.build_inventory()
    key = targets(inv)["jobs"]["id"]
    old = draft.parent.rename(data.parent / "旧位置")
    draft.parent.mkdir()
    (old / draft.name).rename(draft)
    assert paths.owned_data_file(draft)
    result = apply(inv, "custom", [key], [key])
    assert result["changed"] and result["notices"]
    assert (job / "meta.json").is_file() and draft.is_file()
    fresh = uninstall.build_inventory()
    assert fresh["snapshot"] != inv["snapshot"]
    assert not apply(fresh, "custom", [key])["notices"]
    assert draft.exists()


@pytest.mark.parametrize("change", ["empty", "link", "child"])
def test_empty_directory_replacement_during_cleanup_is_never_removed(data, monkeypatch, change):
    generated = file(data / "models/whisper/sub/weights")
    folder = generated.parent
    marker = paths.data_owner_path(generated)
    external = data.parent / "用户空目录"
    external.mkdir()
    inv = uninstall.build_inventory()
    unlink = Path.unlink

    def change_after_cleanup(path, *args, **kwargs):
        result = unlink(path, *args, **kwargs)
        if path == marker:
            if change == "child":
                (folder / "用户空子目录").mkdir()
            else:
                folder.rename(data.parent / "清理前的空目录")
                if change == "link":
                    folder.symlink_to(external, target_is_directory=True)
                else:
                    folder.mkdir()
        return result

    monkeypatch.setattr(Path, "unlink", change_after_cleanup)
    result = apply(inv)
    assert not generated.exists() and external.is_dir() and folder.is_dir()
    if change == "child":
        assert (folder / "用户空子目录").is_dir()
    else:
        assert folder.is_symlink() == (change == "link")
        assert str(folder) in {n["path"] for n in result["notices"]}


def test_only_verified_empty_parents_removed_when_user_empty_directory_remains(data):
    own = file(data / "models/whisper/模型缓存/weights")
    personal = own.parent.parent / "自建目录/仍为空"
    personal.mkdir(parents=True)
    inv = uninstall.build_inventory()
    assert not apply(inv)["notices"]
    assert not own.parent.exists() and personal.is_dir()


@pytest.mark.parametrize("kind", ["keys", "settings"])
@pytest.mark.parametrize("phase", ["digest", "verified"])
def test_partial_settings_cleanup_preserves_replaced_file_and_interface(data, monkeypatch, kind, phase):
    from test.test_v310b_update_ui import run_maintenance_panel

    config = data / "settings/config.json"
    config.parent.mkdir()
    assert write_json_archive(config, {"configVersion": 2, "model": "first", "apiKeys": ["fake"]})
    preview = uninstall.build_inventory()
    item = targets(preview)[kind]
    owner = paths.data_owner_path(config)
    before = owner.read_bytes()
    stamp = config.stat()
    original = config.read_bytes().replace(b"first", b"other")
    replaced = None

    def put_personal_settings():
        nonlocal replaced
        replacement = config.with_suffix(".personal")
        replacement.write_bytes(original)
        os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        replaced = replacement.stat()
        replacement.replace(config)

    if phase == "verified":
        verify = uninstall._verified

        def after_verification(inventory, path):
            result = verify(inventory, path)
            if path == config and replaced is None:
                put_personal_settings()
            return result

        monkeypatch.setattr(uninstall, "_verified", after_verification)
    else:
        digest = outputs.content_digest

        def during_digest(path):
            result = digest(path)
            # 写入草稿后才会进入最终替换回调，跳过清理前的整份清单复检。
            if path == config and replaced is None and any(config.parent.glob(".config-*.tmp")):
                put_personal_settings()
            return result

        monkeypatch.setattr(outputs, "content_digest", during_digest)

    result = apply(preview, "custom", [item["id"]])
    assert replaced is not None and os.path.samestat(config.stat(), replaced)
    assert config.read_bytes() == original and owner.read_bytes() == before
    assert not list(config.parent.glob(".config-*.tmp"))
    assert result["notices"] and result["notices"][0]["path"] == str(config)
    assert not paths.owned_data_file(config)
    # 把本次清理实际返回的异常送到维护页，校验页面不会继续卸载或删除本地偏好。
    run_maintenance_panel("inventory.cleanup_targets=" + json.dumps(preview["cleanup_targets"]) +
                          "; cleanup=" + json.dumps(result) +
                          "; const chosen=" + json.dumps(item) + r""";
    await loadInventory();click('custom');
    const group=$('groups').children[0];
    group.children[0].children[1].onclick();
    check(inputs(group).find(el=>el.getAttribute('aria-label').includes(
      chosen.kind==='keys'?'API Key':'个人偏好')));
    await click('run');
    assert.deepEqual(calls.at(-1),['maintenance_cleanup',{mode:'custom',selected:[chosen.id],consent:[]}]);
    assert.deepEqual(storage,before);
    assert.ok($('error').textContent.includes(chosen.path));
""")


@pytest.mark.parametrize("selection", ["job", "all", "acknowledged"])
def test_reusing_numbered_output_after_repair_keeps_original_ownership(data, selection):
    product, original = output(data, name="课堂 (2).txt")
    job, draft = task(data, delivered=original)
    owner = outputs.output_owner_path(product)
    initial_owner = owner.read_bytes()
    reused = outputs.output_file_receipt(product, created=False)
    assert original["created"] and not reused["created"]
    # 续存启动即中断。新轮的凭据已写入任务，而之前的独立交付记录还是上一轮。
    carried = {"job_id": job.name, "run_id": "4" * 32, "output_mode": "txt",
               "folder": str(product.parent), "files": {"txt": reused}}
    assert write_json_archive(job / "meta.json", {"run_id": carried["run_id"],
                              "actual_output_mode": "txt", "delivery": carried})
    interrupted = uninstall.build_inventory()
    assert not targets(interrupted)["jobs"]["risks"]

    # 再一次补写成功。当前轮仍是复用，不能把这轮改成新建。
    run = "5" * 32
    assert write_json_archive(job / "meta.json", {"run_id": run, "actual_output_mode": "txt"})
    assert outputs.record_output_folder(job, run, product.parent, files={"txt": reused}, output_mode="txt")
    inv = uninstall.build_inventory()
    items = targets(inv)
    task_id, output_id = items["jobs"]["id"], items["output"]["id"]
    assert not items["jobs"]["risks"]
    assert items["output"]["risks"] == [{"path": str(product), "peer": task_id}]
    assert outputs.owned_default_output(product) == original and owner.read_bytes() == initial_owner
    assert json.loads((job / "delivered-output.json").read_bytes())["files"]["txt"] == reused
    assert apply(interrupted, "custom", [task_id])["changed"] and draft.exists()
    selected = [task_id] if selection == "job" else [task_id, output_id]
    consent = [output_id] if selection == "acknowledged" else []
    assert not apply(inv, "custom", selected, consent)["notices"]
    assert not draft.exists()
    assert product.exists() == (selection != "acknowledged")
    if product.exists():
        assert owner.read_bytes() == initial_owner
        assert targets(uninstall.build_inventory())["output"]["risks"][0]["peer"] is None


def test_user_supplied_identical_output_cannot_gain_ownership_by_reuse(data):
    personal = file(data / "成品/课堂.txt", "听写稿", managed=False)
    receipt = outputs.output_file_receipt(personal, created=False)
    _, draft = task(data, delivered=receipt)
    inv = uninstall.build_inventory()
    assert not outputs.output_owner_path(personal).exists() and "output" not in targets(inv)
    assert targets(inv)["jobs"]["risks"]
    assert not apply(inv, "custom", [targets(inv)["jobs"]["id"]])["notices"]
    assert draft.exists() and personal.is_file()
    assert not apply(inv)["notices"] and personal.is_file()


@pytest.mark.parametrize("field", ["device", "file_id", "size", "mtime_ns", "sha256", "path", "created", "run"])
def test_reuse_requires_current_run_and_all_file_identity_fields(data, field):
    product, owner = output(data)
    record = dict(owner, created=False)
    if field in ("device", "file_id", "size", "mtime_ns"):
        record[field] += 1
    elif field == "sha256":
        record[field] = "0" * 64
    elif field == "path":
        record[field] = str(product.with_name("课堂 (2).txt"))
    elif field == "created":
        record[field] = 0
    job, draft = task(data, delivered=record)
    if field == "run":
        assert write_json_archive(job / "meta.json", {"run_id": "6" * 32})
    inv = uninstall.build_inventory()
    items = targets(inv)
    assert items["jobs"]["risks"] and items["output"]["risks"][0]["peer"] is None
    assert not apply(inv, "custom", [items["jobs"]["id"], items["output"]["id"]])["notices"]
    assert draft.is_file() and product.is_file() and outputs.owned_default_output(product) == owner
