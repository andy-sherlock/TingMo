"""第 20 次内测 08、25、26、28。仅使用本地源码、隔离目录和系统接口契约。"""

import ast
from pathlib import Path
import subprocess

import pytest


V3 = Path(__file__).resolve().parents[1]
SRC = V3 / "src-tauri/src"


def source(name):
    return (SRC / name).read_text(encoding="utf-8")


def test_windows_wakeup_targets_only_the_installations_main_window():
    desktop = source("main.rs")
    native = desktop.partition("mod windows_instance {")[2].partition("\n}\n")[0]
    for api in ("CreateMutexW", "FindWindowW", "RegisterWindowMessageW",
                "SetWindowSubclass", "SendMessageTimeoutW", "AllowSetForegroundWindow"):
        assert api in native
    assert ".window_classname(" in desktop and "SW_MAXIMIZE" in native
    assert "desktop-instance" not in native and "TcpListener" not in native


def test_maintenance_update_and_installer_share_the_same_start_gate():
    maintenance = source("maintenance.rs")
    updater = source("update.rs")
    main = source("main.rs").split("fn main() {", 1)[1].split("mod tests {", 1)[0]
    assert "wait_exclusive_instance_at(install," in maintenance
    assert "wait_exclusive_instance_at(install," in updater
    assert main.index("maintenance::run()") < main.index("claim_instance(") < main.index("launch_backend(")
    assert "launch_backend(" not in maintenance and "launch_backend(" not in updater
    hooks = (V3 / "src-tauri/windows/installer-hooks.nsh").read_text(encoding="utf-8")
    panel = hooks.split("!macro TINGMO_UNINSTALL_PANEL\n")[1].split("!macroend")[0]
    assert panel.index("TINGMO_TAKE_LEASE") < panel.index("--tingmo-maintenance")
    assert panel.index("TINGMO_RELEASE_LEASE") < panel.index("--tingmo-request-update")
    assert panel.count("--tingmo-request-update") == 1
    assert "return;" in main.split("maintenance::run()", 1)[1].split("}", 1)[0]
    assert 'setup_lease_held(&install)' in maintenance.split("pub(crate) fn run()", 1)[1]
    for name in ("video-subber-desktop.exe", "tingmo-backend.exe"):
        assert 'FindProcessCurrentUser "' + name + '"' in hooks


def test_cleanup_preflight_accepts_verified_maintenance_without_the_two_retired_files(tmp_path, monkeypatch):
    """走包内实际删除入口的授权函数。只替换 Win32 调用，磁盘上仅有本轮安装样本。"""
    import ctypes
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from backend import desktop_entry

    app = tmp_path.resolve() / "旧版升级" / "App"
    backend = app / "backend-dist/tingmo-backend.exe"
    backend.parent.mkdir(parents=True)
    backend.write_bytes(b"isolated backend")
    desktop = app / "TingMo.exe"
    desktop.write_bytes(b"isolated desktop")
    (app / ".tingmo-setup.lock").touch()
    monkeypatch.setenv("VSUB_INSTALL_DIR", str(app))
    monkeypatch.setattr(desktop_entry, "is_frozen", lambda: True)
    monkeypatch.setattr(desktop_entry, "sys", SimpleNamespace(
        platform="win32", executable=str(backend), stdin=SimpleNamespace(fileno=lambda: 3)))
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: fd))

    kernel = Mock()
    kernel.GetFileType.return_value = 3
    kernel.GetFileAttributesW.return_value = 0x80
    kernel.CreateFileW.return_value = ctypes.c_void_p(-1).value  # 安装器持有独占句柄。
    kernel.OpenProcess.return_value = 100

    def image(_parent, _flags, buffer, _length):
        buffer.value = str(desktop)
        return True

    kernel.QueryFullProcessImageNameW.side_effect = image
    kernel.OpenMutexW.return_value = 101
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_kw: kernel, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 32, raising=False)
    assert desktop_entry._maintenance_authorized(), "旧文件不存在时，本次安装的合法维护清理仍被拒绝"
    assert not (app / "desktop-instance.lock").exists()
    assert not (app / "desktop-instance-address").exists()


def test_shell_and_page_stages_are_wired_into_the_developer_startup_log():
    desktop = source("main.rs").split("mod tests {", 1)[0]
    for stage in ("shell_start", "instance_check", "webview_prepare", "webview_ready",
                  "main_window_visible", "backend_launch", "backend_spawned", "frontend_ready",
                  "video_selectable", "backend_reachable", "backend_ready", "lights_checked", "lights_ready", "start_available"):
        assert '"' + stage + '"' in desktop
    for field in ("utc_ms=", "elapsed_ms=", "duration_ms=", "launch=", "pid="):
        assert field in desktop
    assert "backend-startup.log" in desktop and ".initialization_script(" in desktop


@pytest.mark.parametrize("applicable_lamps", [4, 5])
def test_real_injected_page_observer_distinguishes_selection_health_lights_and_start(applicable_lamps):
    desktop = source("main.rs")
    observer = desktop.split('const STARTUP_OBSERVER: &str = r#"', 1)[1].split('"#;', 1)[0]
    harness = r"""
const assert = require("node:assert/strict");
const calls = [], watched = new Set();
let inspect, disconnected = false, domReady;
const version = {textContent: ""};
const button = {
  disabled: false, blocked: true, aria: "true",
  getAttribute: () => button.aria, hasAttribute: () => button.blocked,
};
let colors = Array(5).fill("checking");
const lights = {querySelectorAll: () => colors.map(color => ({classList: {contains: c => c === color}}))};
global.document = {
  addEventListener(name, fn) { assert.equal(name, "DOMContentLoaded"); domReady = fn; },
  getElementById(id) { return {versionTag: version, envPill: lights, startBtn: button, dz: {}}[id]; },
};
global.window = {__TAURI_INTERNALS__: {async invoke(name, value) {
  assert.equal(name, "desktop_startup_mark");
  assert.ok(value.pageMs >= 0);
  calls.push(value);
}}};
window.top = window;
global.settingsLocked = false;
global.selectDesktopPath = () => {};
global.MutationObserver = class {
  constructor(callback) { inspect = callback; }
  observe(node) { watched.add(node); }
  disconnect() { disconnected = true; }
};
"""
    verify = r"""
domReady();
const stages = () => calls.map(c => c.stage);
assert.deepEqual(stages(), ["frontend_ready", "video_selectable"]);
assert.equal(watched.size, 3);
version.textContent = "v3.10";
inspect();
assert.equal(stages().at(-1), "backend_reachable");
colors = Array(LAMPS).fill("ok"); colors[0] = "err";
inspect();
assert.deepEqual(stages().slice(2), ["backend_reachable", "lights_checked"]);
assert.equal(calls.at(-1).ready, LAMPS - 1);
colors[0] = "ok";
inspect(); inspect();
assert.equal(stages().at(-1), "lights_ready");
assert.equal(calls.at(-1).count, LAMPS);
button.aria = "false";
inspect();
assert.equal(stages().at(-1), "backend_ready");
assert.ok(!stages().includes("start_available"));
button.blocked = false; button.disabled = true;
inspect();
assert.ok(!stages().includes("start_available"));
button.disabled = false;
inspect(); inspect();
assert.deepEqual(stages(), ["frontend_ready", "video_selectable", "backend_reachable", "lights_checked",
                            "lights_ready", "backend_ready", "start_available"]);
assert.ok(disconnected);
"""
    subprocess.run(["node", "-e", harness + observer + verify.replace("LAMPS", str(applicable_lamps))],
                   check=True, timeout=10)


def test_prepackage_check_compiles_and_an_actual_save_precedes_final_installer(tmp_path):
    import py_compile

    script = V3 / "scripts/check_bundled_backend.py"
    py_compile.compile(str(script), cfile=str(tmp_path / "bundle.pyc"), doraise=True)
    workflow = (V3.parent / ".github/workflows/build-windows-exe.yml").read_text(encoding="utf-8")
    assert workflow.index("scripts\\build_backend.py") < workflow.index("scripts/check_bundled_backend.py")
    assert workflow.index("scripts/check_bundled_backend.py") < workflow.index("if ($LASTEXITCODE -ne 0)") < workflow.index("npx tauri build")
    tree = ast.parse(script.read_text(encoding="utf-8"))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = {ast.unparse(node.func): node.lineno for node in ast.walk(main) if isinstance(node, ast.Call)}
    assert calls["check_document_delivery"] < calls["_start_isolated_popen"]
