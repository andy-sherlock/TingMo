"""阶段 3 的后端回归。文件和网络响应均由本地测试构造。"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from email.message import Message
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
from urllib.response import addinfourl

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


def _resolved(*addresses):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0)) for address in addresses]


@pytest.mark.parametrize("resolve", ["missing", "empty", "private", "mixed"])
def test_s3_url_check_requires_every_dns_result_to_be_public(monkeypatch, resolve):
    def getaddrinfo(*_):
        if resolve == "missing":
            raise socket.gaierror("no DNS record")
        addresses = {"empty": (), "private": ("10.1.2.3",), "mixed": ("8.8.8.8", "10.1.2.3")}
        return _resolved(*addresses[resolve])

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    assert not main._verify_safe_url("https://video.example.test/clip")


@pytest.mark.parametrize("route", ["first", "retry_video", "retry_audio"])
def test_s3_worker_does_not_download_when_the_address_no_longer_resolves(
    tmp_path, monkeypatch, route,
):
    import yt_dlp

    def missing(*_):
        raise socket.gaierror("no DNS record")

    class OfflineDownloader(yt_dlp.YoutubeDL):
        def extract_info(self, *_args, **_kwargs):
            requested.append(True)
            raise OSError("offline test response")

    requested, messages = [], []
    monkeypatch.setattr(yt_dlp, "YoutubeDL", OfflineDownloader)
    monkeypatch.setattr(video_downloader, "_detect_system_proxy", lambda: None)
    monkeypatch.setattr(socket, "getaddrinfo", missing)
    monkeypatch.setattr(worker, "emit", lambda event, **fields: messages.append((event, fields)))
    config = {"source_url": "https://video.example.test/clip"}
    if route != "first":
        config.update(_resume=True, _retry_download=True)
    picture = None
    if route == "retry_audio":
        picture = tmp_path / "sample_video.mp4"
        picture.write_bytes(b"already downloaded")
        monkeypatch.setattr(worker, "_valid_url_retry_picture", lambda *_: True)

    with pytest.raises(SystemExit):
        worker._download_source_if_url(config, tmp_path, str(picture) if picture else "")

    assert requested == []
    assert messages[-1][0] == "error" and messages[-1][1]["stage"] == "download"


@pytest.mark.parametrize("public_hop", [False, True])
@pytest.mark.parametrize("transport", ["urllib", "requests"])
def test_s3_downloader_checks_the_redirect_before_issuing_the_next_request(
    tmp_path, monkeypatch, public_hop, transport,
):
    import importlib
    import yt_dlp
    from yt_dlp.networking._urllib import HTTPHandler, UrllibRH

    url = "https://video.example.test/start"
    target = "https://media.example.test/clip"
    ydl_module = importlib.import_module("yt_dlp.YoutubeDL")
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *_: _resolved(
        "8.8.8.8" if host == "video.example.test" or public_hop else "10.1.2.3"))
    sent = []

    def respond(self, request):
        address = request.get_full_url()
        sent.append(address)
        headers = Message()
        if address == url:
            headers["Location"] = target
        response = addinfourl(io.BytesIO(b"offline response"), headers, address, 302 if address == url else 200)
        response.msg = "offline response"
        return response

    proxy = None
    if transport == "requests":
        from requests import Response
        from urllib3.response import HTTPResponse
        from yt_dlp.networking._requests import RequestsHTTPAdapter, RequestsRH

        def respond_to_requests(self, request, **_options):
            sent.append(request.url)
            response = Response()
            response.url = request.url
            response.request = request
            response.status_code = 302 if request.url == url else 200
            if request.url == url:
                response.headers["Location"] = target
            response.raw = HTTPResponse(body=io.BytesIO(b"offline response"), preload_content=False)
            return response

        monkeypatch.setattr(ydl_module, "_REQUEST_HANDLERS", {"Requests": RequestsRH})
        monkeypatch.setattr(RequestsHTTPAdapter, "send", respond_to_requests)
        proxy = "https://proxy.example.test"
    else:
        monkeypatch.setattr(ydl_module, "_REQUEST_HANDLERS", {"Urllib": UrllibRH})
        monkeypatch.setattr(HTTPHandler, "https_open", respond)
    file = tmp_path / "video.mp4"

    class OfflineDownloader(yt_dlp.YoutubeDL):
        def extract_info(self, address, **_kwargs):
            with self.urlopen(address) as response:
                file.write_bytes(response.read())
            return {}

        def prepare_filename(self, _):
            return str(file)

    monkeypatch.setattr(yt_dlp, "YoutubeDL", OfflineDownloader)

    result = video_downloader._download_stream(url, str(tmp_path), "best", "video", None, proxy=proxy)

    if public_hop:
        assert result == str(file) and sent == [url, target]
    else:
        assert result is None and sent == [url]
        assert not file.exists()


@pytest.mark.parametrize("track,ext", [("video", "mp4"), ("audio", "m4a")])
def test_s3_download_format_selects_an_http_transport(track, ext):
    import yt_dlp

    valid = {"url": "https://media.example.test/clip", "protocol": "https", "format_id": "http", "ext": ext}
    unchecked = {**valid, "protocol": "rtmp", "format_id": "external"}
    for item in (valid, unchecked):
        item.update(acodec="none" if track == "video" else "aac",
                    vcodec="h264" if track == "video" else "none")
    fmt = video_downloader._VIDEO_FORMAT if track == "video" else video_downloader._AUDIO_FORMAT
    with yt_dlp.YoutubeDL({"quiet": True}) as downloader:
        selector = downloader.build_format_selector(fmt)
        [selected] = list(selector({"formats": [valid, unchecked], "has_merged_format": False}))
    assert selected["format_id"] == "http"


@pytest.mark.parametrize(("mode", "terminal_received", "lost_audio"), [
    ("burn", True, False), ("burn", False, False), ("mux", True, False),
    ("mux", False, False), ("mux", True, True),
])
def test_s3_video_delivery_recovers_after_restart_without_original_or_account(
    tmp_path, monkeypatch, mode, terminal_received, lost_audio,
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
    response = TestClient(main.app).post(f"/api/jobs/{directory.name}/resume",
                                         json={"savePath": str(destination)})
    assert response.status_code == 200 and response.json()["status"] == "running"
    assert starts[0][-1]["run_kind"] == "save"

    if lost_audio:
        monkeypatch.setattr("backend.core.extractor.has_audio_stream", lambda _: "no_audio")
    finished = _finish_started_worker(directory, starts, monkeypatch)
    if lost_audio:
        assert finished["type"] == "error"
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
