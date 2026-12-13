"""块 C 的提交、公开文件名、任务删除和流式转写回归。"""

import asyncio
import json
import subprocess
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import main, output_artifacts
from backend.core import whisper_runner
from backend.worker_manager import WorkerManager


@pytest.mark.parametrize("already_submitted", [False, True])
def test_health_responds_while_link_preparation_waits(tmp_path, monkeypatch, already_submitted):
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "_require_license", lambda: None)
    monkeypatch.setattr(main, "_start_new_job", lambda *_: {"id": "link"})
    url = "https://www.bilibili.com/video/BV1"

    def verify(_url):
        started.set()
        release.wait(1)
        return True

    if already_submitted:
        from hashlib import sha256
        key = main._task_key(sha256(url.encode()).hexdigest(), {"source_url": url, "apiKeys": []})
        monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {key: {"job_id": "link"}})
        monkeypatch.setattr(main, "_verify_safe_url", lambda _: True)

        def find_old_job(*_args):
            verify(url)
            return {"id": "link"}

        monkeypatch.setattr(main, "_handle_existing_job", find_old_job)
    else:
        monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
        monkeypatch.setattr(main, "_verify_safe_url", verify)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                     base_url="http://127.0.0.1") as client:
            submitted = asyncio.create_task(client.post("/api/jobs", json={
                "url": url,
            }))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert (await client.get("/api/health")).status_code == 200
                assert not submitted.done(), "链接验证期间健康接口也应能响应"
            finally:
                release.set()
                assert (await submitted).json() == {"id": "link"}

    asyncio.run(check())


@pytest.mark.parametrize("url,expected", [
    ("https://www.bilibili.com/video/BV1", "会议_video_片段.mp4"),
    ("https://b23.tv/example", "会议_video_片段.mp4"),
    ("https://www.youtube.com/watch?v=example", "会议_video_片段_video.mp4"),
    ("https://bilibili.com.example.org/video/BV1", "会议_video_片段_video.mp4"),
    ("", "会议_video_片段_video.mp4"),
])
def test_only_bilibili_display_name_loses_generated_suffix(tmp_path, url, expected):
    picture = tmp_path / "会议_video_片段_video.mp4"
    picture.write_bytes(b"picture")
    source = {"status": "running", "source_path": str(picture), "config": {"source_url": url}}
    response = main._public_job_response("example", source)
    assert (response["details"]["video_filename"], response["state"]["video_filename"]) == (expected, expected)
    assert main._source_video(source) == picture
    assert picture.read_bytes() == b"picture"


@pytest.fixture
def task(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    job = root / "0123456789"
    cache = job / "cache" / "version"
    cache.mkdir(parents=True)
    (cache / "audio.wav").write_bytes(b"middle")
    source = job / "分轨_video.mp4"
    source.write_bytes(b"download")
    (job / "分轨_audio.m4a").write_bytes(b"audio")
    meta = {"source_path": str(source), "run_id": "example", "status": "error"}
    (job / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(main, "_job_roots", lambda: (root,))
    monkeypatch.setattr(main, "JOBS", {job.name: dict(meta)})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {job.name: "digest"})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {"digest": {"job_id": job.name}})
    monkeypatch.setattr(main, "worker_manager", WorkerManager())
    return job


@pytest.mark.parametrize("delivery", ["none", "unique", "partial", "complete"])
def test_delete_cleans_downloads_and_protects_unique_outputs(task, tmp_path, delivery):
    external = tmp_path / "成品"
    external.mkdir()
    original = tmp_path / "我的原片.mp4"
    original.write_bytes(b"original")
    (task / "cache" / "原片位置").symlink_to(tmp_path, target_is_directory=True)
    video = task / "片名_zh.mp4"
    captions = task / ".exports" / "export" / "片名.srt"
    if delivery != "none":
        video.write_bytes(b"final video")
        captions.parent.mkdir(parents=True)
        captions.write_bytes(b"unique subtitles")
    if delivery in {"partial", "complete"}:
        assert output_artifacts.record_output_folder(task, "example", external)
        (external / "片名_zh (2).mp4").write_bytes(video.read_bytes())
        if delivery == "complete":
            (external / captions.name).write_bytes(captions.read_bytes())

    assert main.cancel_job(task.name) == {"ok": True}
    assert original.read_bytes() == b"original"
    assert not (task / "cache").exists()
    assert not (task / "分轨_audio.m4a").exists()
    assert not (task / "分轨_video.mp4").exists()
    assert not (task / "meta.json").exists()
    assert task.name not in main.JOBS and task.name not in main.JOB_ID_TO_HASH
    if delivery in {"none", "complete"}:
        assert not task.exists()
    else:
        assert captions.read_bytes() == b"unique subtitles"
        assert video.exists() == (delivery == "unique")
    if delivery in {"partial", "complete"}:
        assert (external / "片名_zh (2).mp4").read_bytes() == b"final video"


def test_delete_waits_for_worker_under_task_lock_and_leaves_cache_on_timeout(task):
    lock = main._job_run_lock(task.name)

    class Process:
        returncode = None
        stopped = False

        def poll(self):
            return self.returncode

        def kill(self):
            pass

        def wait(self, timeout):
            assert lock._is_owned()
            assert (task / "meta.json").exists()
            if not self.stopped:
                raise subprocess.TimeoutExpired("test-worker", timeout)
            self.returncode = 1
            return self.returncode

    process = Process()
    main.worker_manager._processes[task.name] = process
    assert main.cancel_job(task.name).status_code == 409
    assert (task / "cache" / "version" / "audio.wav").exists()
    assert task.name in main.JOBS

    process.stopped = True
    assert main.cancel_job(task.name) == {"ok": True}
    assert not task.exists()


def test_delete_does_not_follow_linked_jobs_directory(task, tmp_path, monkeypatch):
    alias = tmp_path / "别处的任务"
    alias.symlink_to(task.parent, target_is_directory=True)
    monkeypatch.setattr(main, "_job_roots", lambda: (alias,))
    assert main.cancel_job(task.name).status_code == 400
    assert (task / "cache" / "version" / "audio.wav").read_bytes() == b"middle"


def test_repeated_delete_preserves_a_legacy_result_only_known_from_the_task_record(task):
    result = task / "cache" / "version" / "legacy-name.mp4"
    result.write_bytes(b"only output")
    record = task / "meta.json"
    meta = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps({**meta, "file_hash": "old", "result_video": str(result)}),
                      encoding="utf-8")
    for _ in range(2):
        assert main.cancel_job(task.name) == {"ok": True}
        assert result.read_bytes() == b"only output"
        assert not (result.parent / "audio.wav").exists()
    main._scan_jobs_into_index(roots=(task.parent,))
    assert task.name not in main.JOB_ID_TO_HASH


def test_whisper_reports_segments_before_iteration_finishes_and_resets_for_cpu(monkeypatch):
    monkeypatch.setattr(whisper_runner, "choose_whisper_backend", lambda: "faster")
    monkeypatch.setattr(whisper_runner, "faster_whisper_device", lambda: "cuda")
    monkeypatch.setattr(whisper_runner, "resolve_whisper_model_path", lambda _: "local")
    monkeypatch.setattr(whisper_runner, "_whisper_cuda_failed", lambda *_: None)
    progress = []
    during_iteration = []

    def load_model(_path, device):
        def segments():
            yield {"text": device, "start": 0, "end": 60 if device == "cuda" else 20}
            during_iteration.append(progress[-1] if progress else None)
            if device == "cuda":
                raise RuntimeError("GPU stopped mid-file")
            yield {"text": "end", "start": 20, "end": 90}

        return SimpleNamespace(transcribe=lambda *_args, **_kw: (
            segments(), SimpleNamespace(language="zh", duration=100),
        ))

    monkeypatch.setattr(whisper_runner, "_load_faster_model", load_model)
    output, _ = whisper_runner.transcribe_whisper(
        "audio.wav", "large-v2", "zh", progress_callback=progress.append,
    )

    assert [item["processed_duration"] for item in during_iteration] == [60, 20]
    assert [(item["whisper_attempt"], item["completed_segments"], item["processed_duration"])
            for item in progress if "processed_duration" in item] == [(1, 1, 60), (2, 0, 0), (2, 1, 20), (2, 2, 90)]
    assert [(item["whisper_attempt"], item["phase"]) for item in progress if "phase" in item] == [
        (1, "recognizing_speech"), (2, "preparing_recognition"), (2, "recognizing_speech"),
    ]
    assert [segment.text for segment in output] == ["cpu", "end"]


def test_progress_and_effective_output_mode_reach_polling_and_websocket(task):
    job = main.JOBS[task.name]
    job.update(status="running", config={"outputMode": "burn"}, export_save_path="/new/成品")
    snapshot = main._sync_job_from_worker_message(task.name, {
        "type": "progress", "run_id": "example", "stage": "start",
        "percent": 0, "actual_output_mode": "srt",
    })
    assert snapshot["output_mode"] == "srt"
    assert "output_directory" not in snapshot
    snapshot = main._sync_job_from_worker_message(task.name, {
        "type": "transcription_progress", "run_id": "example", "percent": 18,
        "whisper_attempt": 1, "audio_processed_duration": 30,
    })
    assert snapshot["percent"] == 18
    assert main.JOBS[task.name]["progress"] == 18
    snapshot = main._sync_job_from_worker_message(task.name, {
        "type": "transcription_progress", "run_id": "example", "percent": None,
        "whisper_attempt": 2, "audio_processed_duration": 0, "transcription_phase": "preparing_recognition",
    })
    assert snapshot["percent"] is None and snapshot["whisper_attempt"] == 2
    assert job["progress"] is None and snapshot["display_message"] == "正在准备听写"
    assert "audio_processed_duration" not in snapshot
    assert snapshot["transcription_progress_revision"] > 0
    assert main._public_job_response(task.name, job)["state"] == snapshot
    job["whisper_attempt"] = {"private": "/private/旧路径"}
    assert "whisper_attempt" not in main.job_state.build_public_task_state(job)


def test_output_directory_is_returned_only_to_local_task_card(task, monkeypatch):
    job = main.JOBS[task.name]
    job.update(status="running", config={"savePath": "/old/成品"}, export_save_path="/new/成品")
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _: True)
    monkeypatch.setattr(main, "_DESKTOP_TOKEN", "test-desktop-token")
    url = f"/api/jobs/{task.name}"
    auth = {"X-TingMo-Desktop": "test-desktop-token", "X-Video-Subber-Action": "job-output-directory"}
    client = TestClient(main.app, base_url="http://127.0.0.1")
    assert "output_directory" not in client.get(url).json()["details"]
    assert "output_directory" not in client.get(url, headers={
        "X-Video-Subber-Action": "job-output-directory",
    }).json()["details"]
    authorized = client.get(url, headers=auth).json()
    assert authorized["details"]["output_directory"] == "/new/成品"
    assert "output_directory" not in authorized["state"]
