"""阶段 3 的后端回归。文件和网络响应均由本地测试构造。"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import errno
import hashlib
import io
import json
from pathlib import Path
import socket
import sys
import threading
import tempfile
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from backend import config_manager, main, model_manager, output_artifacts, uninstall_inventory, worker
from backend.core import video_downloader
from test.test_p367_worker_terminal_flow import _run_worker
from test.test_p562_export import _finish_started_worker
from test.test_v310c_jobs import task


@pytest.mark.parametrize("record", [None, {"description": "个人文件目录"}])
def test_s3_delete_refuses_an_unowned_folder_before_stopping_any_worker(task, monkeypatch, record):
    unknown = task.parent / "abcdeffedc"
    unknown.mkdir()
    personal = unknown / "个人素材.mp4"
    personal.write_bytes(b"personal")
    if record is not None:
        (unknown / "meta.json").write_text(json.dumps(record))
    stopped = []
    monkeypatch.setattr(main.worker_manager, "cancel", stopped.append)

    response = TestClient(main.app).delete(f"/api/jobs/{unknown.name}")

    assert response.status_code in {400, 404, 409}
    assert stopped == []
    assert personal.read_bytes() == b"personal"


def test_s3_delete_refuses_ambiguous_job_dirs_across_current_and_previous_roots(task, tmp_path, monkeypatch):
    other = tmp_path / "previous" / "jobs" / task.name
    other.mkdir(parents=True)
    (other / "meta.json").write_bytes((task / "meta.json").read_bytes())
    monkeypatch.setattr(main, "_job_roots", lambda: (task.parent, other.parent))
    stopped = []
    monkeypatch.setattr(main.worker_manager, "cancel", stopped.append)

    assert TestClient(main.app).delete(f"/api/jobs/{task.name}").status_code in {400, 409}
    assert stopped == []
    assert (task / "meta.json").is_file() and (other / "meta.json").is_file()


def test_s3_case_alias_uses_the_registered_job_and_its_lock(task, monkeypatch):
    actual = task.rename(task.with_name("abcde01234"))
    alias = actual.name.upper()
    if not actual.with_name(alias).is_dir():
        pytest.skip("本机测试盘区分文件名大小写")
    monkeypatch.setattr(main, "JOBS", {actual.name: {"id": actual.name}})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {actual.name: "digest"})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {"digest": {"job_id": actual.name}})
    stopped = []

    def stop(job_id):
        assert lock._is_owned()
        stopped.append(job_id)

    lock = main._job_run_lock(actual.name)
    monkeypatch.setattr(main.worker_manager, "cancel", stop)

    assert main._job_run_lock(alias) is lock
    assert TestClient(main.app).delete(f"/api/jobs/{alias}").status_code == 200
    assert stopped == [actual.name] and not actual.exists()
    assert actual.name not in main.JOBS and actual.name not in main.JOB_ID_TO_HASH


def test_s3_delete_checks_that_the_folder_is_still_the_same_after_stopping_worker(task, monkeypatch):
    archived = task.with_name("archived")
    personal = task / "个人素材.mp4"

    def stop(_):
        task.rename(archived)
        task.mkdir()
        personal.write_bytes(b"personal")

    monkeypatch.setattr(main.worker_manager, "cancel", stop)

    response = TestClient(main.app).delete(f"/api/jobs/{task.name}")

    assert response.status_code in {400, 409, 500}
    assert personal.is_file() and personal.read_bytes() == b"personal"
    assert (archived / "meta.json").is_file()


@pytest.mark.parametrize(("kind", "has_alternate"), [
    ("local", False), ("upload", False), ("upload", True),
])
def test_s3_resubmit_waiting_for_delete_keeps_new_input(task, tmp_path, monkeypatch, kind, has_alternate):
    incoming = tmp_path / "重拖.mp4"
    incoming.write_bytes(b"input in this submission")
    digest = hashlib.sha256(incoming.read_bytes()).hexdigest()
    key = main._task_key(digest, {})
    previous = {"job_id": task.name, "status": "done", "config": {}, "file_hash": digest}
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {key: previous})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {task.name: key})
    if has_alternate:
        alternate = task.with_name("older-task")
        alternate.mkdir()
        (alternate / "meta.json").write_bytes((task / "meta.json").read_bytes())
        alternate_key = f"{key}:{alternate.name}"
        main.GLOBAL_HASH_INDEX[alternate_key] = {**previous, "job_id": alternate.name}
        main.JOB_ID_TO_HASH[alternate.name] = alternate_key
    monkeypatch.setattr(main, "JOBS_DIR", task.parent)
    monkeypatch.setattr(main, "_require_license", lambda: None)
    starts = []
    monkeypatch.setattr(main.worker_manager, "start", lambda *args, **kwargs: starts.append(args))
    # 旧卡被删后，唯一成品仍可能让旧目录留在磁盘上。
    kept = task / "只有一份_zh.mp4"
    if kind == "upload":
        kept.write_bytes(b"old undelivered output")
        args = {"files": {"file": (incoming.name, incoming.read_bytes())}}
    else:
        args = {"json": {"local_path": str(incoming)}}

    attempt = threading.Event()
    orig_lock = main._job_run_lock
    lock = orig_lock(task.name)
    delete_thread = threading.get_ident()

    def notice_lock(job_id):
        if job_id == task.name and threading.get_ident() != delete_thread:
            attempt.set()
        return orig_lock(job_id)

    monkeypatch.setattr(main, "_job_run_lock", notice_lock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with lock:
            submitted = pool.submit(TestClient(main.app).post, "/api/jobs", **args)
            submitted.add_done_callback(lambda _: attempt.set())
            assert attempt.wait(5)
            assert main.cancel_job(task.name) == {"ok": True}
        response = submitted.result(timeout=5)

    assert response.status_code == 200
    assert response.json()["found"] is False
    assert len(starts) == 1 and starts[0][0] != task.name
    assert Path(starts[0][2]).read_bytes() == incoming.read_bytes()
    if kind == "upload":
        assert kept.read_bytes() == b"old undelivered output"
        assert Path(starts[0][2]).parent == starts[0][1]
    else:
        assert starts[0][2] == str(incoming)


@pytest.mark.parametrize("kind", ["local", "upload", "link"])
def test_s3_submission_uses_only_the_backend_download_source(task, tmp_path, monkeypatch, kind):
    source = tmp_path / "input.mp4"
    source.write_bytes(b"input")
    monkeypatch.setattr(main, "JOBS_DIR", task.parent)
    monkeypatch.setattr(main, "_require_license", lambda: None)
    public = "https://video.example.test/clip"
    checked = []

    def verify(url):
        checked.append(url)
        return url == public

    monkeypatch.setattr(main, "_verify_safe_url", verify)
    starts = []
    monkeypatch.setattr(main.worker_manager, "start", lambda *args, **kwargs: starts.append(args))
    config = {"source_url": "https://old.example.test/clip"}
    if kind == "upload":
        args = {"files": {"file": ("input.mp4", b"input")}, "data": {"config": json.dumps(config)}}
    elif kind == "local":
        args = {"json": {"local_path": str(source), "config": config}}
    else:
        args = {"json": {"url": public, "config": config}}

    assert TestClient(main.app).post("/api/jobs", **args).status_code == 200
    _, directory, _, run_config = starts[0]
    meta = json.loads((directory / "meta.json").read_text())
    if kind == "link":
        assert checked == [public]
        assert run_config["source_url"] == meta["config"]["source_url"] == public
    else:
        assert checked == []
        assert "source_url" not in run_config and "source_url" not in meta["config"]


@pytest.fixture(params=["gaierror", "empty"])
def unavailable_dns(monkeypatch, request):
    def getaddrinfo(*_args):
        if request.param == "gaierror":
            raise socket.gaierror("local DNS unavailable")
        return []

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def test_s3_url_check_allows_proxy_resolution_when_local_dns_is_unavailable(unavailable_dns):
    assert main._verify_safe_url("https://video.example.test/clip") is True


@pytest.mark.parametrize("address", ["198.18.0.5", "::ffff:198.18.0.5"])
def test_s3_url_check_accepts_proxy_fake_ip_from_domain_resolution(monkeypatch, address):
    records = socket.getaddrinfo(address, None, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_: records)

    assert main._verify_safe_url("https://video.example.test/clip") is True


@pytest.mark.parametrize("addresses", [
    ("10.1.2.3",), ("8.8.8.8", "10.1.2.3"), ("::ffff:10.1.2.3",), ("224.0.0.1",),
    ("198.18.0.5", "127.0.0.1"),
])
def test_s3_url_check_rejects_a_blocked_dns_result_before_downloading(tmp_path, monkeypatch, addresses):
    import yt_dlp

    records = [socket.getaddrinfo(ip, None, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST)[0]
               for ip in addresses]

    def getaddrinfo(host, port, family, kind):
        assert (host, port, family, kind) == ("video.example.test", None, socket.AF_UNSPEC, socket.SOCK_STREAM)
        return records

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(yt_dlp, "YoutubeDL", lambda *_: pytest.fail("解析到受限地址时不应启动下载器"))
    url = "https://video.example.test:8443/clip"
    assert main._verify_safe_url(url) is False
    assert video_downloader._download_stream(url, str(tmp_path), "best", "video", None) is None


@pytest.mark.parametrize("url", [None, "http://[::1", "https://video.example.test:bad/clip",
                                 "ftp://video.example.test/clip", "https:///clip"])
def test_s3_url_check_rejects_invalid_input_before_dns(monkeypatch, url):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_: pytest.fail("无效链接不应进入 DNS 查询"))
    assert main._verify_safe_url(url) is False


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/clip",
    "http://10.1.2.3/clip",
    "http://[::ffff:127.0.0.1]/clip",
    "http://198.18.0.1/clip",
    "http://[::ffff:198.18.0.1]/clip",
    "http://198.18.1/clip",
])
def test_s3_download_rejects_private_ip_literals_before_starting_downloader(tmp_path, monkeypatch, url):
    import yt_dlp

    def unexpected(*_args, **_kwargs):
        pytest.fail("直接填写的私网 IP 不应触发 DNS 查询或启动下载器")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(yt_dlp, "YoutubeDL", unexpected)

    assert not main._verify_safe_url(url)
    assert video_downloader._download_stream(url, str(tmp_path), "best", "video", None) is None


@pytest.mark.parametrize("route", ["first", "retry_video", "retry_audio"])
def test_s3_worker_downloads_through_proxy_when_local_dns_is_unavailable(
    tmp_path, monkeypatch, unavailable_dns, route,
):
    import yt_dlp

    url = "https://video.example.test/playlist.m3u8"
    proxy = "http://127.0.0.1:7890"
    options = []

    def extract_offline(ydl, address, download):
        assert address == url and download is True
        options.append(ydl.params)
        ext = "m4a" if ydl.params["format"].startswith("bestaudio") else "mp4"
        info = {"id": "sample", "title": "sample", "ext": ext}
        Path(ydl.prepare_filename(info)).write_bytes(b"offline stream")
        return info

    monkeypatch.setenv("HTTPS_PROXY", proxy)
    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", extract_offline)
    monkeypatch.setattr(worker, "_real_stdout", io.StringIO())
    monkeypatch.setattr("backend.core.extractor.has_audio_stream",
                        lambda path: "has_audio" if Path(path).suffix == ".m4a" else "no_audio")
    config = {"source_url": url}
    picture = tmp_path / "sample_video.mp4"
    if route != "first":
        config.update(_resume=True, _retry_download=True)
    if route == "retry_audio":
        picture.write_bytes(b"already downloaded")
        monkeypatch.setattr(worker, "_valid_url_retry_picture", lambda *_: True)

    result = worker._download_source_if_url(config, tmp_path, str(picture) if route == "retry_audio" else "")

    assert result == str(picture) and config["dl_audio_path"] == str(tmp_path / "sample_audio.m4a")
    expected = ["bestaudio[ext=m4a]/bestaudio"]
    if route != "retry_audio":
        expected.insert(0, "bestvideo[ext=mp4]/bestvideo/best")
    assert [opts["format"] for opts in options] == expected
    for opts in options:
        assert opts["proxy"] == proxy
        assert "external_downloader" not in opts
        assert "external_downloader_args" not in opts


@pytest.mark.parametrize(("mode", "terminal_received", "save_failure"), [
    ("burn", True, None), ("burn", False, None), ("mux", True, None),
    ("mux", False, None), ("mux", True, "lost_audio"), ("mux", True, "delivery"),
])
def test_s3_video_delivery_recovers_after_restart_without_original_or_account(
    tmp_path, monkeypatch, mode, terminal_received, save_failure,
):
    # 用已有 Worker 测试夹具生成真视频。只让旧目标目录保存失败。
    old_stdout = sys.stdout
    with monkeypatch.context() as first_run:
        original_temp_file = tempfile.mkstemp

        def unwritable(*args, **kwargs):
            if kwargs.get("dir") and Path(kwargs["dir"]) == tmp_path / "user-save":
                raise PermissionError("受控目标目录写入失败")
            return original_temp_file(*args, **kwargs)

        first_run.setattr(tempfile, "mkstemp", unwritable)
        try:
            messages, _, _ = _run_worker(first_run, tmp_path, all_success=True,
                                          output_mode=mode, job_name="p562job", run_id="a" * 32)
        finally:
            sys.stdout = old_stdout

    directory = tmp_path / "p562job"
    video = directory / ("input_zh.mp4" if mode == "burn" else "input_zh_sub.mp4")
    expected = video.read_bytes()
    subtitles = (directory / "input.srt").read_bytes()
    terminal = messages[-1]
    assert terminal["type"] == "error" and terminal["failure_kind"] == "product_delivery_failed"
    meta_path = directory / "meta.json"
    meta = json.loads(meta_path.read_text())
    monkeypatch.setattr(main, "_job_roots", lambda: (tmp_path,))
    monkeypatch.setattr(main, "JOBS", {directory.name: dict(meta)})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main, "_require_license", lambda: None)
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _: False)
    if terminal_received:
        live = main._sync_job_from_worker_message(directory.name, {**terminal, "run_id": meta["run_id"]})
        assert live["actions"]["resume_action"] == "save"
        assert json.loads(meta_path.read_text())["resume_action"] == "save"

    # 模拟关掉后台并移走原片，重新建立索引和任务卡。
    (directory / "input.mp4").unlink()
    monkeypatch.setattr(main, "JOBS", {})
    main._scan_jobs_into_index(roots=(tmp_path,))
    cards = main.get_active_jobs()["jobs"]
    assert len(cards) == 1, "重启后必须找回待保存任务卡"
    [card] = cards
    assert card["state"]["actions"]["resume_action"] == "save"
    assert card["state"]["result"]["output_ready"] is False
    assert list((tmp_path / "user-save").iterdir()) == []

    def must_not_run(*args, **kwargs):
        pytest.fail("继续保存不能重新读取账号、准备模型、识别、翻译或合成")

    monkeypatch.setattr(config_manager, "load_config", must_not_run)
    monkeypatch.setattr(model_manager, "is_model_loadable", must_not_run)
    for method in ("_download_source_if_url", "_step_extract_audio", "_step_transcribe",
                   "_step_translate", "_step_subtitle", "_step_burn_or_mux"):
        monkeypatch.setattr(worker, method, must_not_run)
    starts = []
    monkeypatch.setattr(main.worker_manager, "start",
                        lambda *args, **kwargs: starts.append((*args, kwargs)))
    destination = tmp_path / "新保存位置"
    client = TestClient(main.app)
    job_url = f"/api/jobs/{directory.name}"
    response = client.post(f"{job_url}/resume", json={"savePath": str(destination)})
    assert response.status_code == 200 and response.json()["status"] == "running"
    assert starts[0][-1]["run_kind"] == "save"
    assert starts[0][-2]["_export_only"] is True
    assert json.loads(meta_path.read_text())["resume_action"] == "save"

    if save_failure == "lost_audio":
        monkeypatch.setattr("backend.core.extractor.has_audio_stream", lambda _: "no_audio")
    elif save_failure == "delivery":
        def unwritable_destination(path):
            assert path == destination
            raise PermissionError(errno.EACCES, "受控目标目录写入失败")

        monkeypatch.setattr(worker, "_ensure_save_dir", unwritable_destination)
    finished = _finish_started_worker(directory, starts, monkeypatch)
    if save_failure:
        assert finished["type"] == "error"
        if save_failure == "lost_audio":
            assert "成品视频音轨已损坏" in finished["message"]
            expected_action = None
        else:
            assert finished["failure_kind"] == "product_delivery_failed"
            expected_action = "save"
        assert finished.get("resume_action") == expected_action
        assert main.JOBS[directory.name]["resume_action"] == expected_action
        assert json.loads(meta_path.read_text())["resume_action"] == expected_action
        response = client.get(job_url)
        assert response.status_code == 200
        state = response.json()["state"]
        assert state["status"] == "error"
        assert state["actions"]["resume_action"] == expected_action
        assert state["actions"]["can_resume"] is (expected_action == "save")
        assert not (destination / video.name).exists()
        assert video.read_bytes() == expected
        return
    assert finished["type"] == "done"
    assert (destination / video.name).read_bytes() == expected
    if mode == "mux":
        assert (destination / "input.srt").read_bytes() == subtitles
    else:
        assert not (destination / "input.srt").exists()
    done = json.loads(meta_path.read_text())
    assert done["status"] == "done"
    assert done["result_run_id"] == done["run_id"]
    assert output_artifacts.delivered_output_folder(directory, done["run_id"]) == destination


def test_s3_video_delivery_failure_without_a_saved_record_explains_how_to_retry(tmp_path, monkeypatch):
    run_id = "a" * 32
    record = tmp_path / "job" / ".exports" / run_id / "final.json"
    destination = tmp_path / "user-save"
    original_mkstemp = tempfile.mkstemp
    failed_writes = []

    def disk_full(*args, **kwargs):
        folder = Path(kwargs["dir"]) if kwargs.get("dir") else None
        if folder in (record.parent, destination):
            failed_writes.append(folder)
            raise OSError(errno.ENOSPC, "磁盘空间不足")
        return original_mkstemp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", disk_full)
    previous_stdout = sys.stdout
    try:
        messages, _, _ = _run_worker(monkeypatch, tmp_path, all_success=True, run_id=run_id)
    finally:
        sys.stdout = previous_stdout

    assert failed_writes == [record.parent, destination]
    assert not record.exists()
    terminal = messages[-1]
    assert terminal["type"] == "error" and terminal["failure_kind"] == "product_delivery_failed"
    assert terminal.get("resume_action") is None
    assert terminal["message"] == "成品未能保存，任务记录也没能写入。请检查磁盘空间和文件夹的写入权限，然后重新处理。"


@pytest.mark.parametrize("reuse_numbered", [False, True], ids=["same-name", "numbered"])
def test_s3_delivery_reuses_matching_output_without_copying(tmp_path, monkeypatch, reuse_numbered):
    job = tmp_path / "job"
    destination = tmp_path / "destination"
    job.mkdir()
    destination.mkdir()
    source = job / "output.mp4"
    source.write_bytes(b"checked output")
    target = destination / source.name
    existing = target
    if reuse_numbered:
        target.write_bytes(b"other output")
        existing = destination / "output (2).mp4"
    existing.write_bytes(source.read_bytes())

    def unexpected(*_args, **_kwargs):
        pytest.fail("已有同内容成品时不应创建临时文件或复制")

    with monkeypatch.context() as delivery:
        delivery.setattr(tempfile, "mkstemp", unexpected)
        delivery.setattr(worker, "_copy_with_progress", unexpected)

        assert worker._deliver_one(job, "save-1", source, target, reuse_numbered=reuse_numbered) == existing


def test_s3_windows_delivery_publishes_with_write_through_and_no_replace(tmp_path, monkeypatch):
    job = tmp_path / "job"
    target_dir = tmp_path / "dest"
    job.mkdir()
    target_dir.mkdir()
    (job / "meta.json").write_text(json.dumps({"run_id": "save-1"}))
    source, target = job / "output.mp4", target_dir / "output.mp4"
    source.write_bytes(b"checked output")
    called = []

    def move(temp, destination, flags):
        assert flags == 0x8  # MOVEFILE_WRITE_THROUGH
        called.append(Path(destination))
        Path(temp).rename(destination)
        return 1

    def windows_fsync(path):
        if path.is_dir():
            raise worker.DeliveryError("系统不支持打开目录句柄进行刷盘")

    monkeypatch.setattr(worker, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(worker, "_fsync_path", windows_fsync)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: SimpleNamespace(MoveFileExW=move), raising=False)

    assert worker._deliver_one(job, "save-1", source, target) == target
    assert called == [target] and target.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("copy", ["identical", "different", "linked", "old_receipt"])
def test_s3_delete_confirms_shared_drive_outputs_without_uninstall_permissions(
    task, tmp_path, monkeypatch, copy,
):
    shared = tmp_path / "共享盘"
    shared.mkdir()
    video = task / "成品_zh.mp4"
    video.write_bytes(b"final video")
    target = shared / video.name
    if copy == "linked":
        target.symlink_to(video)
    else:
        target.write_bytes(b"other video" if copy == "different" else video.read_bytes())
    assert output_artifacts.record_output_folder(task, "old-run" if copy == "old_receipt" else "example", shared)
    monkeypatch.setattr(uninstall_inventory, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(uninstall_inventory.paths, "windows_path_is_private", lambda _: False)
    assert not uninstall_inventory._has_external_copies({video}, shared, (task.parent,), None)

    assert main.cancel_job(task.name) == {"ok": True}
    assert video.exists() is (copy != "identical")
    assert target.exists()


def test_s3_job_cache_with_alternate_case_is_not_an_external_copy(task):
    alias = task.parent.with_name(task.parent.name.upper())
    if not alias.is_dir():
        pytest.skip("本机测试盘区分文件名大小写")
    video = task / "成品_zh.mp4"
    video.write_bytes(b"one copy outside the nested save folder")
    inside = alias / task.name / "nested"
    inside.mkdir()
    (inside / video.name).write_bytes(video.read_bytes())
    assert output_artifacts.record_output_folder(task, "example", inside)

    assert main.cancel_job(task.name) == {"ok": True}
    assert video.is_file()
