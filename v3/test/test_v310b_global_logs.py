import io
import logging
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend import config_manager, main, model_registry, prepare_manager, runtime_paths


def _failed_download():
    try:
        raise RuntimeError("SDK 下载失败：测试异常")
    except RuntimeError:
        logging.getLogger("modelscope").exception("显卡下载详细调用栈")


def test_global_logs_at_server_entry_record_changes_and_download_outcomes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    legacy = home / ".video-subber"
    legacy.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(config_manager, "CONFIG_PATH", home / ".tingmo" / "config.json")
    monkeypatch.setattr(main, "LOG_DIR", legacy / "logs")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "_startup_status", ("checking", None))
    monkeypatch.setattr(main, "_scan_jobs_into_index", lambda *_a: None)
    monkeypatch.setattr(main.model_cache, "refresh_catalog", lambda: None)
    monkeypatch.setattr(main.worker_manager, "shutdown_all", lambda: None)
    monkeypatch.setattr(main.worker_manager, "set_main_loop", lambda _loop: None)
    monkeypatch.setattr(main, "_run_startup_checks", lambda: None)
    monkeypatch.setattr(model_registry, "windows_nvidia_available", lambda: True)
    monkeypatch.setattr(model_registry, "cuda_component_status",
                        lambda: {"available": True, "ready": False, "action": "upgrade"})
    monkeypatch.setattr(prepare_manager, "_prepare", {"running": False})
    monkeypatch.setattr(prepare_manager, "_repair_state", {})
    monkeypatch.setattr(prepare_manager, "_start_thread", lambda fn, *args: fn(*args))
    outcome = {"error": "显卡组件清单格式错误"}

    def install(key):
        prepare_manager._prepare["states"][key] = {"state": outcome.copy()}

    monkeypatch.setattr(prepare_manager, "_download_one", install)
    access = logging.getLogger("uvicorn.access")
    console = io.StringIO()
    console_handler = logging.StreamHandler(console)
    monkeypatch.setattr(access, "level", logging.INFO)
    access.addHandler(console_handler)
    secret = "sk-" + "s" * 32
    try:
        with TestClient(main.app, base_url="http://localhost",
                        headers={"x-video-subber-action": "change-data-directory"}) as client:
            folder = tmp_path / "数据"
            assert client.put("/api/data-directory", json={"root": str(folder)}).status_code == 200
            output = tmp_path / "输出"
            output.mkdir()
            chosen = client.post("/api/data-directory/output", json={"path": str(output)}).json()
            cfg = {"model": "large-v3", **chosen, "apiKeys": [{"key": secret}]}
            assert client.put("/api/config", json=cfg).status_code == 200
            assert client.put("/api/config", json=cfg).status_code == 200
            assert client.post("/api/prepare", json={"cuda_only": True}).status_code == 200
            outcome.clear()
            outcome["progress"] = 100
            assert client.post("/api/prepare", json={"cuda_only": True}).status_code == 200
            logging.getLogger("backend.test").debug("后端技术事件 %s", secret)

            # Uvicorn 两种 HTTP 实现都以这组参数写访问日志。
            for method, path, status in [
                ("GET", "/api/health?include_environment=true", 200),
                ("GET", "/api/models/status", 200),
                ("GET", "/api/jobs/job-id", 200),
                ("GET", "/api/health", 503),
                ("POST", "/api/prepare", 200),
            ]:
                access.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1", method, path, "1.1", status)
    finally:
        access.removeHandler(console_handler)

    logs = runtime_paths.settings_root() / "logs"
    user = next(logs.glob("*_user.log")).read_text(encoding="utf-8")
    debug = next(logs.glob("*_debug.log")).read_text(encoding="utf-8")
    assert str(folder) in user
    assert "已更改成品保存位置" in user and chosen["savePath"] in user
    assert user.count("已切换语音识别模型") == 1
    assert "高准确度" in user
    assert "显卡组件安装失败：显卡组件清单格式错误" in user
    assert "显卡组件安装完成" in user
    assert "后端技术事件" not in user
    assert "后端技术事件 [REDACTED]" in debug
    assert secret not in debug and secret not in user
    for sink in (console.getvalue(), debug):
        assert "include_environment" not in sink
        assert "/api/models/status" not in sink
        assert "/api/jobs/job-id" not in sink
        assert 'GET /api/health HTTP/1.1" 503' in sink
        assert 'POST /api/prepare HTTP/1.1" 200' in sink


def test_global_debug_log_gets_full_exception_stack_from_a_download_child(tmp_path):
    from backend.global_logs import download_log_queue, run_logged_download, start_global_logging, stop_global_logging

    context = multiprocessing.get_context("spawn")
    # 沙箱禁止管理器监听本地套接字。用真实的跨进程队列测试日志的两端。
    queue = context.Queue()
    start_global_logging(tmp_path)
    try:
        manager = SimpleNamespace(Queue=lambda: queue)
        process = context.Process(target=run_logged_download,
                                  args=(download_log_queue(manager), _failed_download))
        process.start()
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
        assert process.exitcode == 0
    finally:
        stop_global_logging()
        queue.close()
        queue.join_thread()

    debug = next(tmp_path.glob("*_debug.log")).read_text(encoding="utf-8")
    user = next(tmp_path.glob("*_user.log")).read_text(encoding="utf-8")
    assert "显卡下载详细调用栈" in debug
    assert "Traceback (most recent call last)" in debug
    assert "RuntimeError: SDK 下载失败：测试异常" in debug
    assert user == ""


def test_open_global_logs_only_opens_the_fixed_directory_on_an_authorized_request(tmp_path, monkeypatch):
    settings = tmp_path / "setting"
    monkeypatch.setattr(main, "settings_root", lambda: settings)
    opened = []
    monkeypatch.setattr(main, "_reveal_in_file_manager", opened.append)
    client = TestClient(main.app, base_url="http://127.0.0.1")
    route = "/api/logs/open"
    headers = {"X-Video-Subber-Action": "open-logs"}
    assert client.get(route, headers=headers).status_code in {404, 405}
    assert client.post(route).status_code == 403
    assert client.post(route, headers={**headers, "Host": "outside.example"}).status_code == 403
    assert not settings.exists() and not opened
    assert client.post(route, headers=headers, json={"path": str(tmp_path)}).json() == {"ok": True}
    assert (settings / "logs").is_dir()
    assert opened == [settings / "logs"]


def test_open_global_logs_refuses_a_linked_directory(tmp_path, monkeypatch):
    settings = tmp_path / "setting"
    settings.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    (settings / "logs").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(main, "settings_root", lambda: settings)
    opened = []
    monkeypatch.setattr(main, "_reveal_in_file_manager", opened.append)
    response = TestClient(main.app, base_url="http://localhost").post(
        "/api/logs/open", headers={"X-Video-Subber-Action": "open-logs"},
    )
    assert response.status_code == 400
    assert not opened
