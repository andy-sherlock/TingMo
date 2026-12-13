"""链接下载失败、恢复和原卡重试。下载请求全部用本地模拟。"""

import asyncio
import io
import json
import subprocess
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import main, worker
from backend.core import video_downloader
from backend.worker_manager import WorkerManager
from test.test_d1b_frontend import _function_source, _run_node

URL = "https://www.bilibili.com/video/BV1example"
JOB_ID = "download1"


@pytest.fixture
def job(monkeypatch, tmp_path):
    job_dir = tmp_path / "jobs" / JOB_ID
    job_dir.mkdir(parents=True)
    meta = {
        "status": "running", "run_id": "first", "file_hash": "link-hash",
        "stage": "download", "config": {"source_url": URL, "model": "large-v2"},
    }
    (job_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(main, "JOBS_DIR", job_dir.parent)
    monkeypatch.setattr(main, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(main, "JOBS", {JOB_ID: {**meta, "id": JOB_ID}})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main, "_require_license", lambda: None)
    monkeypatch.setattr(main, "_verify_safe_url", lambda url: url == URL)
    monkeypatch.setattr(main, "_current_api_keys", lambda: [])
    monkeypatch.setattr("backend.model_manager.is_model_loadable", lambda _: True)
    return job_dir, meta


def read_meta(directory):
    return json.loads((directory / "meta.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("failed_track", ["video", "audio"])
def test_failure_after_99_is_terminal_and_keeps_downloader_reason(
    job, monkeypatch, caplog, capsys, failed_track,
):
    import yt_dlp

    directory, meta = job
    picture = directory / "clip_video.mp4"
    picture.write_bytes(b"simulated picture")
    stream_progress = io.StringIO()

    class FakeDownloader(yt_dlp.YoutubeDL):
        def extract_info(self, url, download):
            track = "audio" if "_audio." in self.params["outtmpl"]["default"] else "video"
            self.params["progress_hooks"][0]({
                "status": "downloading", "downloaded_bytes": 100, "total_bytes": 100,
            })
            if track == failed_track:
                signed_url = "https://cdn.invalid/?sign=secret"
                self.to_screen(f"正在请求 {signed_url}")
                self.report_warning(f"正在重试 {signed_url}")
                self.report_error(f"HTTP Error 403: Forbidden {signed_url}")
            return {}

        def prepare_filename(self, info):
            return str(picture)

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeDownloader)
    monkeypatch.setattr(video_downloader, "_detect_system_proxy", lambda: None)
    monkeypatch.setattr(video_downloader, "verify_safe_url", lambda candidate: candidate == URL)
    monkeypatch.setattr(worker, "_real_stdout", stream_progress)
    monkeypatch.setattr("backend.core.extractor.has_audio_stream", lambda _: "no_audio")
    caplog.set_level("DEBUG", logger=video_downloader.__name__)

    with pytest.raises(SystemExit) as stopped:
        worker._download_source_if_url(dict(meta["config"]), directory, "")
    assert stopped.value.code == 1
    events = [json.loads(line) for line in stream_progress.getvalue().splitlines()]
    label = "正在下载视频" if failed_track == "video" else "正在下载音频"
    assert any(event.get("message") == f"{label} 99%" for event in events)
    for event in events:
        live_state = main._sync_job_from_worker_message(JOB_ID, {**event, "run_id": "first"})
    disk = read_meta(directory)
    state = main.get_job(JOB_ID)["state"]
    assert (state["status"], state["percent"]) == ("error", None)
    assert live_state["percent"] is None
    assert ("画面" if failed_track == "video" else "音频") in state["display_message"]
    assert "HTTP Error 403: Forbidden" in disk["download_error_detail"]
    assert "sign=secret" not in disk["download_error_detail"]
    captured = capsys.readouterr()
    assert "sign=secret" not in captured.out + captured.err
    assert "sign=secret" not in caplog.text
    assert "HTTP Error 403: Forbidden" in caplog.text
    assert "正在请求 [地址已隐藏]" in caplog.text
    assert "正在重试 [地址已隐藏]" in caplog.text
    assert state["result"]["download_error_reason"] == "视频站点拒绝访问（HTTP 403）。"
    assert live_state["result"]["download_error_reason"] == state["result"]["download_error_reason"]
    assert "sign=secret" not in json.dumps(state)


@pytest.mark.parametrize("kind", ["url_download_failed", "url_audio_missing"])
def test_reload_and_retry_original_card_then_cancel(job, monkeypatch, kind):
    directory, meta = job
    picture = directory / "clip_video.mp4"
    if kind == "url_audio_missing":
        picture.write_bytes(b"picture for worker to validate")
        meta["source_path"] = str(picture)
    meta.update(status="error", failure_kind=kind, error="下载失败",
                download_error_detail="TimeoutError: The read operation timed out")
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    main.JOBS.clear()

    main._scan_jobs_into_index()
    assert (directory / "meta.json").exists()
    client = TestClient(main.app)
    card, = client.get("/api/active-jobs").json()["jobs"]
    assert card["state"]["job_id"] == JOB_ID
    assert card["state"]["actions"]["resume_action"] == "download"
    assert card["state"]["result"]["failure_kind"] == kind
    assert card["state"]["result"]["download_error_reason"] == "视频站点响应超时。"

    launches = []
    monkeypatch.setattr(main.worker_manager, "start", lambda *args, **kw: launches.append(args))
    result = client.post(f"/api/jobs/{JOB_ID}/resume").json()
    assert result["status"] == "running"
    assert launches[0][0] == JOB_ID
    assert launches[0][2] == (str(picture) if picture.exists() else "")
    assert launches[0][3]["_retry_download"]
    assert client.delete(f"/api/jobs/{JOB_ID}").json() == {"ok": True}
    main._scan_jobs_into_index()
    assert client.get("/api/active-jobs").json()["jobs"] == []
    assert client.post(f"/api/jobs/{JOB_ID}/resume").status_code in {404, 409}
    assert len(launches) == 1


def test_reopen_while_first_audio_download_is_interrupted_reuses_verified_picture(job, monkeypatch):
    directory, meta = job
    picture = directory / "clip_video.mp4"
    partial_audio = directory / "clip_audio.m4a.part"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=32x32:r=5",
        "-t", "1", "-c:v", "mpeg4", "-movflags", "+faststart", str(picture),
    ], check=True)
    seen = []

    def download_stream(url, output_dir, fmt, suffix, *args, **kwargs):
        seen.append(suffix)
        if suffix == "video":
            return str(picture)
        partial_audio.write_bytes(b"unfinished audio")
        raise SystemExit(37)  # 模拟用户在等待音频时退出，主程序还没收到源视频消息

    monkeypatch.setattr(video_downloader, "is_ytdlp_available", lambda: True)
    monkeypatch.setattr(video_downloader, "_detect_system_proxy", lambda: None)
    monkeypatch.setattr(video_downloader, "_download_stream", download_stream)
    monkeypatch.setattr(worker, "_real_stdout", io.StringIO())
    with pytest.raises(SystemExit) as stopped:
        worker._download_source_if_url(dict(meta["config"]), directory, "")
    assert stopped.value.code == 37 and seen == ["video", "audio"]
    assert not read_meta(directory).get("source_path")
    before = picture.read_bytes()

    main.JOBS.clear()
    main._scan_jobs_into_index()
    client = TestClient(main.app)
    active = client.get("/api/active-jobs").json()
    assert active["busy"] is False
    card, = active["jobs"]
    assert (card["state"]["job_id"], card["state"]["status"]) == (JOB_ID, "interrupted")
    assert card["state"]["actions"]["resume_action"] == "download"
    assert read_meta(directory)["source_path"] == str(picture)

    launches = []
    monkeypatch.setattr(main.worker_manager, "start", lambda *args, **kw: launches.append(args))
    assert client.post(f"/api/jobs/{JOB_ID}/resume").json()["status"] == "running"
    _, _, video_path, config = launches[0]
    assert video_path == str(picture) and config["_retry_download"]
    audio = directory / "clip_audio.m4a"

    def download_only(url, output_dir, fmt, suffix, *args, **kwargs):
        assert suffix == "audio"
        seen.append("resume audio")
        audio.write_bytes(b"completed audio")
        return str(audio)

    monkeypatch.setattr(video_downloader, "_download_stream", download_only)
    monkeypatch.setattr("backend.core.extractor.has_audio_stream",
                        lambda path: "has_audio" if Path(path) == audio else "no_audio")
    assert worker._download_source_if_url(config, directory, video_path) == str(picture)
    assert seen == ["video", "audio", "resume audio"]
    assert config["dl_audio_path"] == str(audio)
    assert picture.read_bytes() == before


def test_activity_waits_for_worker_after_state_write_failed(job, monkeypatch):
    class Process:
        returncode = None
        stdout = io.StringIO()

        def poll(self):
            return self.returncode

        def wait(self):
            self.returncode = 0
            return self.returncode

    manager = WorkerManager()
    process = Process()
    manager._processes[JOB_ID] = process
    manager._current_runs[JOB_ID] = {"run_id": "first", "process": process}
    monkeypatch.setattr(main, "worker_manager", manager)
    monkeypatch.setattr(main, "_persist_job_status", lambda *_args, **_kwargs: False)
    main._sync_job_from_worker_message(JOB_ID, {"type": "progress", "run_id": "first", "stage": "download"})
    assert main.JOBS[JOB_ID]["status"] == "error"
    client = TestClient(main.app)
    assert client.get("/api/active-jobs").json()["busy"] is True

    def finishing(*args):
        assert process.poll() == 0
        assert client.get("/api/active-jobs").json()["busy"] is True

    manager.set_exit_callback(finishing)
    manager._read_stdout(JOB_ID, process, "first")
    assert client.get("/api/active-jobs").json()["busy"] is False


def test_lingering_worker_after_stop_timeout_stays_busy(job, monkeypatch):
    class Process:
        returncode = None
        stdout = io.StringIO()

        def poll(self):
            return self.returncode

        def kill(self):
            pass

        def wait(self, timeout=None):
            if self.returncode is None:
                raise subprocess.TimeoutExpired("fake-worker", timeout)
            return self.returncode

    manager = WorkerManager()
    process = Process()
    manager._processes[JOB_ID] = process
    manager._current_runs[JOB_ID] = {"run_id": "first", "process": process}
    manager._exit_callback = lambda *_a: pytest.fail("取消的旧轮不应再写任务状态")
    monkeypatch.setattr(main, "worker_manager", manager)
    main.JOBS[JOB_ID]["status"] = "error"
    client = TestClient(main.app)
    manager.cancel(JOB_ID)
    assert client.get("/api/active-jobs").json()["busy"] is True
    process.returncode = 1
    manager._read_stdout(JOB_ID, process, "first")
    assert client.get("/api/active-jobs").json()["busy"] is False


def test_upgrade_from_older_downloader_validates_unrecorded_picture_before_reuse(job, monkeypatch):
    directory, _ = job
    picture = directory / "legacy_video.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=32x32:r=5",
        "-t", "1", "-c:v", "mpeg4", "-movflags", "+faststart", str(picture),
    ], check=True)
    main.JOBS.clear()
    main._scan_jobs_into_index()
    assert not read_meta(directory).get("source_path")  # 旧文件要在继续时验证，不能提前确认
    client = TestClient(main.app)
    card, = client.get("/api/active-jobs").json()["jobs"]
    assert card["state"]["actions"]["resume_action"] == "download"

    launches = []
    monkeypatch.setattr(main.worker_manager, "start", lambda *args, **kw: launches.append(args))
    assert client.post(f"/api/jobs/{JOB_ID}/resume").json()["status"] == "running"
    _, _, video_path, config = launches[0]
    assert video_path == str(picture) and config["_retry_download"]
    events = []
    monkeypatch.setattr(worker, "emit", lambda kind, **fields: events.append((kind, fields)))
    monkeypatch.setattr(worker, "stderr_progress", lambda *_a, **_kw: None)
    monkeypatch.setattr("backend.core.extractor.has_audio_stream", lambda _path: "has_audio")
    assert worker._download_source_if_url(config, directory, video_path) == str(picture)
    assert ("source_ready", {"path": str(picture)}) in events


@pytest.mark.parametrize("valid", [True, False])
def test_retry_checks_picture_before_reusing_it(tmp_path, monkeypatch, valid):
    picture = tmp_path / "clip_video.mp4"
    repaired = tmp_path / "new_video.mp4"
    audio = tmp_path / "clip_audio.m4a"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=32x32:r=5",
        "-t", "1", "-c:v", "mpeg4", "-movflags", "+faststart", str(picture),
    ], check=True)
    if not valid:
        # 保留容器头和轨道信息，只破坏末尾的画面数据。
        picture.write_bytes(picture.read_bytes()[:-32])
    original = picture.read_bytes()
    calls = []

    def download_video(*args, **kw):
        calls.append(("video", kw.get("force_fresh_video")))
        repaired.write_bytes(b"redownloaded picture")
        audio.write_bytes(b"downloaded audio")
        return str(repaired), str(audio)

    def download_audio_only(*args, **kw):
        calls.append(("audio", None))
        audio.write_bytes(b"downloaded audio")
        return str(audio)

    monkeypatch.setattr(video_downloader, "is_ytdlp_available", lambda: True)
    monkeypatch.setattr(video_downloader, "download_video", download_video)
    monkeypatch.setattr(video_downloader, "download_audio_only", download_audio_only)
    monkeypatch.setattr("backend.core.extractor.has_audio_stream",
                        lambda path: "has_audio" if Path(path) == audio else "no_audio")
    monkeypatch.setattr(worker, "_real_stdout", io.StringIO())
    config = {"source_url": URL, "_resume": True, "_retry_download": True}
    path = worker._download_source_if_url(config, tmp_path, str(picture))
    assert path == str(picture if valid else repaired)
    assert calls == ([("audio", None)] if valid else [("video", True)])
    assert config["dl_audio_path"] == str(audio)
    assert picture.read_bytes() == original


def test_stalled_progress_broadcast_does_not_block_download_failure(monkeypatch):
    from backend.ws_manager import ws_manager

    manager = WorkerManager()
    stalled = threading.Event()
    terminal = threading.Event()
    handled = []

    async def send(job_id, snapshot):
        if snapshot["state"]["status"] == "running":
            stalled.set()
            await asyncio.Event().wait()

    def sync(job_id, message):
        handled.append(message["type"])
        return {"status": "running"}

    def finish(job_id, message, publish):
        handled.append(message["type"])
        terminal.set()
        return {"status": "error"}

    class Process:
        def __init__(self):
            self.stdout = io.StringIO(
                '{"type":"progress","stage":"download","message":"99%"}\n'
                '{"type":"source_ready","path":"clip_video.mp4"}\n'
                '{"type":"error","stage":"download"}\n'
            )

        def wait(self):
            return 1

    async def exercise():
        manager.set_main_loop(asyncio.get_running_loop())
        reader = threading.Thread(target=manager._read_stdout, args=(JOB_ID, Process()))
        reader.start()
        try:
            assert await asyncio.to_thread(stalled.wait, 2)
            assert await asyncio.to_thread(terminal.wait, 1)
            assert handled == ["progress", "source_ready", "error"]
        finally:
            for task in asyncio.all_tasks() - {asyncio.current_task()}:
                if task.get_coro().__name__ in {"send", "_forward", "_send_download_progress"}:
                    task.cancel()
            await asyncio.to_thread(reader.join, 3)

    monkeypatch.setattr(ws_manager, "send", send)
    manager.set_progress_callback(sync)
    manager.set_terminal_callback(finish)
    asyncio.run(exercise())


def test_frontend_clears_download_percent_and_keeps_audio_failure_reason():
    result = _run_node("\n".join([
        _function_source("errorStageText"),
        _function_source("clearCardProgress"),
        _function_source("renderCardError"),
        _function_source("taskStateView"),
        _function_source("shouldApplyState"),
        _function_source("applyTaskState"),
        """
const state={status:'error',phase:'download',display_message:'音频下载失败',revision:2,
  result:{failure_kind:'url_audio_missing',download_error_reason:'视频站点拒绝访问（HTTP 403）。'},
  actions:{resume_action:'download'}};
const activeJobs={job:{lastState:{revision:1},filename:'clip'}};
const classes=new Set();
const buttons=[],deleteButton={disabled:false};
const elements={
  'card-job':{classList:{add:c=>classes.add(c),remove:(...cs)=>cs.forEach(c=>classes.delete(c))}},
  'stop-job':deleteButton,
  'step-job':{style:{}},
  'pct-job':{textContent:'99%'},
  'err-job':{classList:{add:()=>{}},appendChild:b=>buttons.push(b)},
};
const $=id=>elements[id]||null;
const document={createElement:()=>({})};
const renderErrorActions=()=>{},renderOutputFolder=()=>{},failMilestones=()=>{};
const showTranscriptionShortfall=()=>{},checkAllDone=()=>{},terminalJobReason=()=> 'error';
let removed=[];
let clicked;
const removeActiveJobId=id=>removed.push(id);
const resumeInterruptedJob=async(id,button)=>{clicked={id,label:button.textContent,deleteDisabled:deleteButton.disabled}};
applyTaskState('job',state);
buttons.find(b=>b.textContent==='重试下载音频').onclick().then(()=>console.log(JSON.stringify({
  removed,label:elements['step-job'].textContent,percent:elements['pct-job'].textContent,
  reason:buttons[0].textContent,
  clicked,deleteDisabled:deleteButton.disabled,downloadFailed:classes.has('job-card-download-failed'),
})));
""",
    ]))
    assert result == {
        "removed": [], "label": "音频下载失败", "percent": "",
        "reason": "视频站点拒绝访问（HTTP 403）。",
        "clicked": {"id": "job", "label": "重试下载音频", "deleteDisabled": True},
        "deleteDisabled": False, "downloadFailed": True,
    }


def test_cancel_windows_download_retry_stops_picture_validation_child(monkeypatch):
    from backend import worker_manager as worker_manager_module

    calls = []

    class Process:
        pid = 43210
        returncode = None

        def poll(self):
            return self.returncode

        def kill(self):
            calls.append("worker only")

        def wait(self, timeout):
            calls.append("wait")

    manager = WorkerManager()
    process = Process()
    manager._processes[JOB_ID] = process
    manager._current_runs[JOB_ID] = {"run_kind": "download_retry", "process": process}
    monkeypatch.setattr(worker_manager_module.sys, "platform", "win32")
    monkeypatch.setattr(worker_manager_module, "subprocess_no_window_kwargs", lambda: {})

    def taskkill(command, **kwargs):
        calls.append(command)
        process.returncode = 1
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(worker_manager_module.subprocess, "run", taskkill)
    manager.cancel(JOB_ID)
    assert calls == [["taskkill", "/PID", "43210", "/T", "/F"], "wait"]
    assert manager.current_run(JOB_ID) is None
