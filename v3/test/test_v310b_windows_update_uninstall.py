"""Installation and uninstall entry-point contracts that can run on Mac."""

import importlib.util
import json
from pathlib import Path
import tomllib

import pytest


V3 = Path(__file__).resolve().parents[1]
TAURI = V3 / "src-tauri"


def test_nsis_workflow_uses_reviewed_template_and_uninstall_hook():
    config = json.loads((TAURI / "tauri.bundle.conf.json").read_text())
    nsis = config["bundle"]["windows"]["nsis"]
    assert nsis["installMode"] == "currentUser"
    assert nsis["template"] == "target/tingmo-installer.nsi"
    hooks = (TAURI / nsis["installerHooks"]).read_text()
    assert hooks.index("$UpdateMode = 1") < hooks.index("--tingmo-maintenance")
    assert "SetErrorLevel 1" in hooks and "Quit" in hooks
    assert "KillProcess" not in hooks
    windows = json.loads((TAURI / "tauri.windows.conf.json").read_text())
    assert windows["build"]["beforeBundleCommand"] == "python src-tauri/windows/prepare_installer.py"
    workflow = (V3.parent / ".github/workflows/build-windows-exe.yml").read_text()
    assert "npx tauri build --config src-tauri/tauri.bundle.conf.json --bundles nsis" in workflow


def test_installer_release_version_stays_at_three_ten():
    assert json.loads((TAURI / "tauri.conf.json").read_text())["version"] == "3.10.0"
    assert tomllib.loads((TAURI / "Cargo.toml").read_text())["package"]["version"] == "3.10.0"
    assert tomllib.loads((V3 / "pyproject.toml").read_text())["project"]["version"] == "3.10"


def test_updater_runs_silent_setup_with_a_local_waiting_page():
    updater = (TAURI / "src/update.rs").read_text(encoding="utf-8")
    assert '.args(["/S", "/UPDATE"])' in updater
    assert ".raw_arg(directory)" in updater
    assert 'crate::local_desktop_page(url, "/desktop-updating.html")' in updater
    assert "api.prevent_close()" in updater
    assert "updating" not in json.loads((TAURI / "capabilities/default.json").read_text())["windows"]

    page = (V3 / "frontend/desktop-updating.html").read_text(encoding="utf-8")
    assert "正在更新听墨" in page
    assert "正在安装新版本，完成后将自动打开…" in page
    assert "prefers-color-scheme" in page and "@keyframes" in page
    assert "href=" not in page and "src=" not in page


def test_update_waiting_window_shows_only_after_the_old_instance_exits():
    updater = (TAURI / "src/update.rs").read_text(encoding="utf-8")
    helper = updater.split("pub(crate) fn run_helper(", 1)[1].split("#[cfg(windows)]", 1)[0]
    install = updater.split("    pub(super) fn run(", 1)[1].split("    pub(super) fn update_message(", 1)[0]
    assert ".visible(false)" in helper
    assert install.index("wait_exclusive_instance_at(install,") < install.index("window.show()")
    assert install.index("directory.push(install.parent()") < install.index(".raw_arg(directory)")
    assert "file.display()" not in install


def test_partial_install_has_a_process_guard_before_any_version_registration():
    files = TAURI / "windows"
    template = (files / "prepare_installer.py").read_text(encoding="utf-8")
    hooks = (files / "installer-hooks.nsh").read_text(encoding="utf-8")
    updater = (TAURI / "src/update.rs").read_text(encoding="utf-8")
    assert "SetOverwrite try" in hooks
    assert ".tingmo-install-pending" in hooks
    assert "!insertmacro TINGMO_CHECK_INSTALL_WRITE" in template
    assert hooks.index('Delete "$INSTDIR\\.tingmo-install-pending"') < hooks.index('"DisplayVersion" "${VERSION}"')
    assert '"--tingmo-update-failed"' not in updater


def test_uninstall_holds_the_setup_gate_across_the_panel_and_program_removal():
    files = TAURI / "windows"
    hooks = (files / "installer-hooks.nsh").read_text(encoding="utf-8")
    panel = hooks.split("!macro TINGMO_UNINSTALL_PANEL\n", 1)[1].split("!macroend", 1)[0]
    panel = panel.split("  ${Else}\n", 1)[1]
    assert panel.index('"InstallLocation"') < panel.index("TINGMO_TAKE_LEASE") < panel.index("--tingmo-maintenance")
    post = hooks.split("!macro NSIS_HOOK_POSTUNINSTALL\n", 1)[1].split("!macroend", 1)[0]
    assert "TINGMO_RELEASE_LEASE" in post
    native = (TAURI / "src/maintenance.rs").read_text(encoding="utf-8")
    for name, code in (("CONFIRM_UNINSTALL", 42), ("FULL_REMOVAL", 44), ("CUSTOM_REMOVAL", 45)):
        assert f"const {name}: i32 = {code};" in native
        assert f"$0 <> {code}" in panel
    assert "StrCpy $TingMoRemoval $0" in panel
    template = (files / "prepare_installer.py").read_text(encoding="utf-8")
    assert '--tingmo-setup finish "$INSTDIR" "$TingMoRemoval"' in template
    lock = native.split("fn lock_for_removal(", 1)[1].split("async fn maintenance_inventory(", 1)[0]
    assert lock.index("wait_exclusive_instance") < lock.index("require_closed_processes") < lock.index("setup_lease_held")
    assert "install_layout::preflight(install)" in lock
    program = native.split("async fn maintenance_program(", 1)[1].split("async fn maintenance_cleanup(", 1)[0]
    assert program.index("lock_for_removal(&state.install)") < program.index("app.exit(CONFIRM_UNINSTALL)")
    assert "uninstall::cleanup" not in program
    cleanup = native.split("async fn maintenance_cleanup(", 1)[1].split("fn maintenance_finish(", 1)[0]
    assert cleanup.index("lock_for_removal(&state.install)") < cleanup.index("uninstall::cleanup")
    assert cleanup.index("uninstall::cleanup") < cleanup.index("backend(&state.install, Some(request))")
    assert "if !result.changed && result.notices.is_empty()" in cleanup


def test_windows_bundle_inventory_receives_an_isolated_install_and_user(tmp_path, monkeypatch):
    script = V3 / "scripts/check_bundled_backend.py"
    spec = importlib.util.spec_from_file_location("check_tingmo_bundle", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    install = tmp_path / "听墨 安装" / "App"
    install.mkdir(parents=True)
    data = install.parent / "Data"
    backend = install / "backend-dist/tingmo-backend.exe"
    home = tmp_path / "隔离用户"
    env = {"USERPROFILE": str(home), "APPDATA": str(home / "AppData/Roaming")}
    from backend import runtime_paths, uninstall_inventory

    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: data)
    inventory = uninstall_inventory.build_inventory()
    assert inventory["ready"] is False and inventory["cleanup_targets"] == []

    def run(args, *, cwd, env, capture_output, timeout):
        assert args == [backend, "--uninstall-inventory"]
        assert cwd == install
        assert env["VSUB_INSTALL_DIR"] == str(install)
        assert env["USERPROFILE"] == str(home)
        assert env["APPDATA"] == str(home / "AppData/Roaming")
        return module.subprocess.CompletedProcess(args, 0, json.dumps(inventory).encode(), b"")

    monkeypatch.setattr(module.subprocess, "run", run)
    module.check_uninstall_inventory(backend, install, env)
    assert not data.exists()
    original = inventory
    for change in ({"schema_version": 1}, {"ready": True}, {"data_root": str(home)},
                   {"snapshot": "f" * 64}, {"unresolved": []}, {"cleanup_targets": [str(home)]}):
        inventory = {**original, **change}
        with pytest.raises(RuntimeError, match="卸载清单"):
            module.check_uninstall_inventory(backend, install, env)
