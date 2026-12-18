"""第 20 次内测 01、02、03、07。只用安装脚本、本机源码和临时假资料。"""

import ast
import importlib.util
from pathlib import Path
import sys

import pytest

from backend import config_manager, license_store, model_cache, model_manifest
from backend import output_artifacts, project_archive, runtime_paths

V3 = Path(__file__).resolve().parents[1]
TAURI = V3 / "src-tauri"
WINDOWS = TAURI / "windows"


@pytest.fixture
def installed(tmp_path, monkeypatch):
    data = tmp_path.resolve() / "新 总目录" / "Data"
    data.mkdir(parents=True)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(data.with_name("App")))
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda path: True)
    monkeypatch.setattr(config_manager, "CONFIG_PATH", config_manager._PROJECT_SETTINGS_PATH)
    monkeypatch.setattr(license_store, "LICENSE_FILE_PATH", None)
    return data


def test_private_directories_are_checked_in_real_writes(installed, monkeypatch):
    data = installed
    check = runtime_paths.check_installed_directory
    checked = set()

    def track(folder, **kwargs):
        if kwargs.get("create"):
            checked.add(folder)
        return check(folder, **kwargs)

    monkeypatch.setattr(runtime_paths, "check_installed_directory", track)
    config_manager.save_config({"model": "large-v3"})
    license_store.save_license_data(dict(format=1, payload_b64="fixture", signature="fixture"))
    model_cache.save_catalog({})
    model_manifest.write_manifest(data / "models/model", {})
    project_archive.save_project("fixture", "run", "hash", [], lambda: True)
    output = data / "成品"
    output_artifacts.ensure_output_folder(output)
    result = output / "文稿.txt"
    result.write_text("模拟成品", encoding="utf-8")
    output_artifacts.record_default_output(output_artifacts.output_file_receipt(result, created=True))
    expected = {"settings", "license", "temp", "models/model", "projects",
                ".file-owners", "成品", ".output-owners"}
    assert {data / name for name in expected} <= checked


def test_exclusive_directory_does_not_claim_existing_output_or_job(installed):
    folder = installed / "jobs/id"
    runtime_paths.ensure_private_directory(folder, exist_ok=False)
    original = folder / "已有资料.txt"
    original.write_bytes(b"user")
    with pytest.raises(FileExistsError):
        runtime_paths.ensure_private_directory(folder, exist_ok=False)
    output = installed / "成品"
    output.mkdir()
    output_artifacts.ensure_output_folder(output)
    assert output_artifacts.output_folder_identity(output) is None
    assert original.read_bytes() == b"user"


def test_rejected_parent_and_other_locations(installed, monkeypatch):
    shared = installed / "shared"
    shared.mkdir()
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda p: p != shared)
    with pytest.raises(PermissionError):
        runtime_paths.ensure_private_directory(shared / "new")
    assert not (shared / "new").exists()
    outside = installed.with_name("用户另存") / "sub"
    runtime_paths.ensure_private_directory(outside)
    assert outside.is_dir()


@pytest.mark.parametrize("module", [
    "config_manager", "global_logs", "license_store", "model_cache", "model_manifest",
    "output_artifacts", "prepare_manager", "project_archive", "main", "worker",
])
def test_private_creators_have_no_unchecked_mkdir(module):
    # 补查加载模型、跑完整工作线程才能走到的分支。Downloads 是用户自己的下载目录。
    tree = ast.parse((V3 / "backend" / (module + ".py")).read_text(encoding="utf-8"))
    unchecked = [ast.unparse(node.func.value) for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "mkdir"]
    assert unchecked == (["Path(dl_dir)"] if module == "main" else [])


def installer():
    spec = importlib.util.spec_from_file_location("stage1a_installer", WINDOWS / "prepare_installer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_new_install_keeps_the_selected_root_and_protection():
    layout = installer().LAYOUT.split("Function TingMoPrepareLayout\n")[1].split("FunctionEnd")[0]
    assert "GetFullPathName" not in layout
    assert layout.index(r'StrCpy $INSTDIR "$INSTDIR\App"') < layout.index("--tingmo-setup prepare")
    assert "TINGMO_CHECK_REGISTRATION" in layout and "TINGMO_CHECK_LAYOUT" in layout


def test_timing_marks_actual_work_and_finish_label_keeps_launch():
    template = installer()
    source = (WINDOWS / "prepare_installer.py").read_text(encoding="utf-8")
    hooks = (WINDOWS / "installer-hooks.nsh").read_text(encoding="utf-8")
    for event in ("install_start", "layout_start", "layout_ready", "extract_start",
                  "extract_done", "publish_done", "registration_done", "install_done"):
        assert event in source + hooks
    assert "GetTickCount" in hooks and "elapsed_ms=" in hooks and "utc_ms=" in hooks
    finish = hooks.split("!macro TINGMO_FINISH_INSTALL\n")[1].split("!macroend")[0]
    assert finish.index('"DisplayVersion"') < finish.index("webview-migrate") < finish.index("TINGMO_RELEASE_LEASE")
    assert 'tingmoRunApp ${LANG_SIMPCHINESE} "运行 TingMo"' in template.LANGUAGES
    assert 'tingmoRunApp ${LANG_ENGLISH} "Run TingMo"' in template.LANGUAGES
    assert "MUI_FINISHPAGE_RUN_TEXT" in source
    assert "MUI_FINISHPAGE_RUN_NOTCHECKED" not in source


def test_all_four_windows_use_the_same_installed_profile():
    sources = {name: (TAURI / "src" / (name + ".rs")).read_text(encoding="utf-8")
               for name in ("main", "maintenance", "update", "install_layout")}
    for name, page in (("main", "index.html"), ("main", "desktop-startup-error.html"),
                       ("update", "desktop-updating.html"), ("maintenance", "desktop-maintenance.html")):
        before, _, _ = sources[name].partition('WebviewUrl::App("' + page + '"')
        assert len(before) < len(sources[name]) and "desktop_webview(" in before[-230:]
    assert 'const WEBVIEW_DIR: &str = "webview2"' in sources["install_layout"]
    assert ".data_directory(" in sources["main"]


def test_jobs_logs_exports_and_cuda_use_checked_directories(tmp_path, monkeypatch):
    from zipfile import ZipFile
    from types import SimpleNamespace

    # 导入应用时也把默认日志重定向至隔离目录。
    monkeypatch.setattr(Path, "home", lambda: tmp_path.resolve())
    from backend import global_logs, main, prepare_manager, worker

    data = tmp_path.resolve() / "新安装/Data"
    data.mkdir(parents=True)
    monkeypatch.setattr(runtime_paths, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(data.with_name("App")))
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda p: True)
    monkeypatch.setattr(main, "JOBS_DIR", data / "jobs")
    checked = set()
    original = runtime_paths.check_installed_directory

    def track(path, **kwargs):
        if kwargs.get("create"):
            checked.add(path)
        return original(path, **kwargs)

    monkeypatch.setattr(runtime_paths, "check_installed_directory", track)
    _, job = main._new_job_dir()
    export = worker._final_export_dir(job, "a" * 32, create=True)
    source = job / "input.mp4"
    source.write_bytes(b"offline fixture")
    digest = worker.get_file_hash(str(source))
    cache = worker._versioned_job_cache(job / "cache", str(source), digest)
    assert cache == job / "cache" / digest[:worker.HASH_SHORT_BYTES]
    assert cache.is_dir() and cache in checked
    try:
        global_logs.start_global_logging(data / "logs")
    finally:
        global_logs.stop_global_logging()
    logs = data / "logs" / job.name
    monkeypatch.setattr(worker, "LOG_DIR", data / "logs")
    try:
        worker._setup_file_log(job.name)
    finally:
        for logger, attr in ((worker.root_log, "_file_handler_debug"), (worker._user_log, "_file_handler_user")):
            handler = getattr(worker, attr)
            if handler:
                logger.removeHandler(handler)
                handler.close()
                setattr(worker, attr, None)

    packages = data / "cuda-runtime/test/site-packages"
    runtime_paths.ensure_private_directory(packages)
    wheel = tmp_path / "offline.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("torch/lib/", b"")
        archive.writestr("torch/lib/test.dll", b"synthetic")
    prepare_manager._extract_cuda_wheel(wheel, packages, None)
    assert (packages / "torch/lib/test.dll").read_bytes() == b"synthetic"
    assert {job, export, data / "logs", logs, packages, packages / "torch/lib"} <= checked


def test_release_template_renders_offline():
    import os

    pinned = os.environ.get("TINGMO_TEST_PINNED_INSTALLER")
    if pinned:
        raw = Path(pinned).read_bytes()
    else:
        # 桌面 CLI 自带原版模板。只读本机对应的二进制，不下载安装器。
        binaries = (V3 / "node_modules/@tauri-apps").glob("cli-*/*.node")
        start_tag = b"Unicode true\nManifestDPIAware true"
        for binary in binaries:
            content = binary.read_bytes()
            start = content.find(start_tag)
            if start >= 0:
                end = content.index(b"FunctionEnd\n", content.index(b"Function CreateOrUpdateDesktopShortcut\n", start))
                raw = content[start:end + len(b"FunctionEnd\n")]
                break
        else:
            pytest.skip("本机未装桌面 CLI，可用 TINGMO_TEST_PINNED_INSTALLER 指定已缓存的固定模板")
    rendered = installer().prepare(raw)  # 真正核对 SHA-256，再运行生产模板变换。
    section = rendered.split("Section Install\n")[1].split("SectionEnd")[0]
    steps = ("Call TingMoPrepareLayout", "TINGMO_TAKE_LEASE", "TINGMO_REQUIRE_CLOSED",
             "--tingmo-setup webview-setup", "--tingmo-setup begin", "extract_start",
             r'File "/oname=${MAINBINARYNAME}.exe"', "extract_done", "publish_start",
             "--tingmo-setup publish", "publish_done", '"InstallLocation"',
             "registration_done", "Call CreateOrUpdateStartMenuShortcut", "shortcuts_done",
             "--tingmo-setup confirm", "TINGMO_FINISH_INSTALL")
    assert [section.index(x) for x in steps] == sorted(section.index(x) for x in steps)
    assert "!define MUI_FINISHPAGE_RUN\n" in rendered
    assert '!define MUI_FINISHPAGE_RUN_TEXT "$(tingmoRunApp)"' in rendered
    assert "!define MUI_FINISHPAGE_RUN_FUNCTION RunMainBinary" in rendered
    assert "MUI_FINISHPAGE_RUN_NOTCHECKED" not in rendered
    assert 'RunAsUser "$INSTDIR\\${MAINBINARYNAME}.exe" ""' in rendered


def test_profile_cleanup_after_panel_exit_only_for_approved_modes():
    render = installer().LAYOUT
    remove = render.split("Function un.TingMoRemoveProgram\n")[1].split("FunctionEnd")[0]
    assert remove.index("TINGMO_CHECK_REGISTRATION") < remove.index("webview-cleanup") < remove.index("--tingmo-setup remove")
    guard = remove.split("--tingmo-setup webview-cleanup")[0]
    assert "$TingMoRemoval = 44" in guard and "$TingMoRemoval = 46" in guard
    assert "$TingMoRemoval = 42" not in guard and "$TingMoRemoval = 45" not in guard
    assert "tingmo-webview-kept.txt" in remove and "MessageBox" in remove
    hooks = (WINDOWS / "installer-hooks.nsh").read_text(encoding="utf-8")
    assert 'ExecWait \'"$INSTDIR\\${MAINBINARYNAME}.exe" --tingmo-maintenance\'' in hooks
    assert "StrCpy $TingMoRemoval $0" in hooks
    source = (WINDOWS / "installer_data.rs").read_text(encoding="utf-8")
    for name in ("registered_upgrade_copies_settings_and_task_index_before_removing_old_files",
                 "busy_old_updater_defers_until_first_window_and_never_overwrites_a_new_profile",
                 "foreign_or_replaced_profiles_and_unrecognized_databases_are_kept",
                 "selected_profile_is_cleaned_only_when_idle_and_can_be_recreated_on_reinstall"):
        assert "fn " + name in source


def test_maintenance_window_selection_is_separate_from_logs_and_outputs():
    from test.test_v310b_update_ui import run_maintenance_panel

    run_maintenance_panel(r"""
      const profile={id:'window-profile',kind:'webview',path:root+'webview2',size:0,risks:[]};
      const log=item('f','logs',root+'logs\\fixture.log',25);
      inventory.cleanup_targets.push(log,profile);
      await loadInventory();
      click('custom');
      const logs=groups.find(g=>g.items.includes(log)), windowGroup=groups.find(g=>g.items.includes(profile));
      assert.notEqual(logs,windowGroup);
      check(logs.check);
      assert.ok(!selected.has(profile.id));
      check(logs.check,false);
      check(windowGroup.check);
      assert.equal($('size').textContent,'关窗后核对');
      await click('run');
      assert.deepEqual(calls.at(-2),['maintenance_cleanup',{mode:'custom',selected:['window-profile'],consent:[]}]);
      assert.deepEqual(storage,before);
    """)
