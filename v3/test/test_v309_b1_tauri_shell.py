"""V3.09-B1: Tauri dev shell wiring.

B1 is the Mac development shell. It must keep the existing backend/worker
pipeline intact while adding a desktop wrapper around it.
"""

import subprocess
import time
import os
from pathlib import Path


def test_backend_run_accepts_desktop_port(monkeypatch):
    import backend.main as main

    calls = {}

    def fake_run(app_or_path, **kwargs):
        calls["app_or_path"] = app_or_path
        calls.update(kwargs)

    monkeypatch.setattr(main.uvicorn, "run", fake_run)

    main.run(["--host", "127.0.0.1", "--port", "18777", "--no-reload"])

    assert calls["host"] == "127.0.0.1"
    assert calls["port"] == 18777
    assert calls["reload"] is False
    assert calls["app_or_path"] is main.app


def test_backend_run_reads_desktop_port_from_environment(monkeypatch):
    import backend.main as main

    calls = {}

    def fake_run(app_or_path, **kwargs):
        calls["app_or_path"] = app_or_path
        calls.update(kwargs)

    monkeypatch.setattr(main.uvicorn, "run", fake_run)
    monkeypatch.setenv("VSUB_PORT", "18778")

    main.run(["--no-reload"])

    assert calls["port"] == 18778
    assert calls["reload"] is False


def test_backend_run_ignores_invalid_desktop_port_environment(monkeypatch):
    import backend.main as main

    calls = {}

    def fake_run(app_or_path, **kwargs):
        calls["app_or_path"] = app_or_path
        calls.update(kwargs)

    monkeypatch.setattr(main.uvicorn, "run", fake_run)
    monkeypatch.setenv("VSUB_PORT", "not-a-port")

    main.run(["--no-reload"])

    assert calls["port"] == 8766
    assert calls["reload"] is False


def test_backend_run_cli_port_overrides_environment(monkeypatch):
    import backend.main as main

    calls = {}

    def fake_run(app_or_path, **kwargs):
        calls["app_or_path"] = app_or_path
        calls.update(kwargs)

    monkeypatch.setattr(main.uvicorn, "run", fake_run)
    monkeypatch.setenv("VSUB_PORT", "18778")

    main.run(["--port", "18779", "--no-reload"])

    assert calls["port"] == 18779
    assert calls["reload"] is False


def test_worker_manager_shutdown_all_kills_every_live_worker():
    from backend.worker_manager import WorkerManager

    class FakeProc:
        def __init__(self):
            self.killed = False
            self.waited = False

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            self.waited = True

    manager = WorkerManager()
    proc_a = FakeProc()
    proc_b = FakeProc()
    manager._processes = {"a": proc_a, "b": proc_b}
    manager._job_dirs = {"a": Path("/tmp/a"), "b": Path("/tmp/b")}

    manager.shutdown_all()

    assert proc_a.killed is True
    assert proc_a.waited is True
    assert proc_b.killed is True
    assert proc_b.waited is True
    assert manager._processes == {}
    assert manager._job_dirs == {}


def test_worker_manager_shutdown_all_stops_windows_worker_process_tree(monkeypatch):
    from backend import worker_manager

    calls = []

    class FakeProc:
        def kill(self):
            calls.append("kill worker only")

        def wait(self, timeout):
            calls.append(("wait", timeout))

    class WindowsProc(FakeProc):
        pid = 43210
        returncode = None

        def poll(self):
            return self.returncode

    process = WindowsProc()

    def taskkill(command, **_kwargs):
        calls.append(command)
        process.returncode = 1
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(worker_manager.sys, "platform", "win32")
    monkeypatch.setattr(worker_manager, "subprocess_no_window_kwargs", lambda: {})
    monkeypatch.setattr(worker_manager.subprocess, "run", taskkill)
    manager = worker_manager.WorkerManager()
    manager._processes = {"normal": process, "fake": FakeProc()}
    manager._current_runs = {"normal": {"run_kind": "normal", "process": process}}

    manager.shutdown_all(timeout=2)

    assert calls == [
        ["taskkill", "/PID", "43210", "/T", "/F"], ("wait", 2), "kill worker only", ("wait", 2),
    ]
    assert not manager.has_pending_work()


def test_worker_manager_process_lookup_error_still_waits_to_reap_process():
    from backend.worker_manager import WorkerManager

    class AlreadyExitedProc:
        def __init__(self):
            self.waited = False

        def kill(self):
            raise ProcessLookupError("already exited")

        def wait(self, timeout=None):
            self.waited = True

    manager = WorkerManager()
    proc = AlreadyExitedProc()
    manager._processes = {"done": proc}
    manager._job_dirs = {"done": Path("/tmp/done")}

    manager._kill_if_alive("done")

    assert proc.waited is True
    assert manager._processes == {}
    assert manager._job_dirs == {}


def test_worker_manager_shutdown_all_continues_after_single_worker_error():
    from backend.worker_manager import WorkerManager

    class FailingProc:
        def kill(self):
            raise RuntimeError("boom")

        def wait(self, timeout=None):
            raise AssertionError("wait should not run after kill failure")

    class FakeProc:
        def __init__(self):
            self.killed = False
            self.waited = False

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            self.waited = True

    manager = WorkerManager()
    failed = FailingProc()
    survivor = FakeProc()
    manager._processes = {"bad": failed, "good": survivor}
    manager._job_dirs = {"bad": Path("/tmp/bad"), "good": Path("/tmp/good")}

    manager.shutdown_all()

    assert survivor.killed is True
    assert survivor.waited is True
    assert manager._processes == {"bad": failed}
    assert manager.has_pending_work()
    assert manager._job_dirs == {}


def test_worker_manager_shutdown_all_kills_real_subprocess():
    from backend.worker_manager import WorkerManager

    proc = subprocess.Popen(["sleep", "30"])
    manager = WorkerManager()
    manager._processes = {"real": proc}
    manager._job_dirs = {"real": Path("/tmp/real")}

    try:
        manager.shutdown_all(timeout=2)
        deadline = time.time() + 3
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)


def test_worker_manager_start_isolates_stdin_and_extends_path(monkeypatch, tmp_path):
    import backend.worker_manager as wm
    from backend.worker_manager import WorkerManager

    captured = {}

    class FakeProc:
        stdout = []
        stderr = []
        returncode = 0

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return FakeProc()

    monkeypatch.setattr(wm.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        wm,
        "check_ffmpeg",
        lambda: {
            "installed": True,
            "has_libass": True,
            "path": "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
        },
        raising=False,
    )
    monkeypatch.setenv("PATH", "/usr/bin")

    manager = WorkerManager()
    manager.start("job1", tmp_path, "/tmp/input.mp4", {"model": "large-v3"})

    kwargs = captured["kwargs"]
    path_parts = kwargs["env"]["PATH"].split(os.pathsep)
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert path_parts[0] == "/opt/homebrew/opt/ffmpeg-full/bin"
    assert "/usr/bin" in path_parts


def test_tauri_b1_skeleton_starts_existing_python_backend():
    root = Path(__file__).resolve().parents[1]
    main_rs = root / "src-tauri" / "src" / "main.rs"
    conf = root / "src-tauri" / "tauri.conf.json"
    package_json = root / "package.json"

    assert main_rs.exists()
    assert conf.exists()
    assert package_json.exists()

    source = main_rs.read_text(encoding="utf-8")
    assert ".venv/bin/python" in source
    assert "-m" in source
    assert "backend.main" in source
    assert "VSUB_PORT" in source
    assert "kill_backend" in source


def test_tauri_b1_shutdown_uses_unix_process_group_and_is_idempotent():
    root = Path(__file__).resolve().parents[1]
    source = (root / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")
    cargo_toml = (root / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")

    assert "process_group(0)" in source
    assert "libc::SIGTERM" in source
    assert "libc::SIGKILL" in source
    assert "libc::kill" in source
    assert "if let Some(mut backend) = process.child.take()" in source
    assert "child.try_wait()" in source
    assert "Duration::from_millis(100)" in source
    assert "sleep(Duration::from_secs(5))" not in source
    try_wait_pos = source.index("child.try_wait()")
    break_pos = source.index("break;", try_wait_pos)
    sigkill_pos = source.index("libc::SIGKILL")
    assert try_wait_pos < break_pos < sigkill_pos
    assert "return;" not in source[try_wait_pos:sigkill_pos]
    assert "libc" in cargo_toml


def test_tauri_b1_cleanup_hooks_cover_window_and_process_exit_paths():
    root = Path(__file__).resolve().parents[1]
    source = (root / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")
    cargo_toml = (root / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")

    main = source.split("fn main() {", 1)[1].split("#[cfg(test)]", 1)[0]
    assert "prevent_close()" not in main and "prevent_exit()" not in main
    exit_handler = main.partition("tauri::RunEvent::Exit => {")[2].partition("}")[0]
    assert "kill_backend(&handle.state::<BackendState>())" in exit_handler
    signal_handler = main.partition("ctrlc::set_handler(move || {")[2].partition("\n    })")[0]
    assert "kill_backend(&signal_state)" in signal_handler
    assert "ctrlc" in cargo_toml


def test_tauri_b1_startup_failure_and_health_timeout_are_wired():
    root = Path(__file__).resolve().parents[1]
    source = (root / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")

    html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "SERVICE_START_LIMIT=20000" in html
    assert "fetchWithTimeout('/api/health" in html
    assert "desktop-startup-error.html" in source
    assert "restart_desktop_backend" in source and "restart_desktop_backend" in html
