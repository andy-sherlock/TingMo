"""P526：删除换人检测，同时保留设置、字幕及新任务存档。"""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from test import OFFLINE_API_KEYS


def _recognition_for_tier(worker, segment, tier):
    from test import transcription_envelope_from_segments
    env = transcription_envelope_from_segments(worker, [segment])
    if tier == "precise":
        env.receipt.reference_engine = "qwen"
        env.receipt.reference_usable = True
        env.receipt.reference_text = "Hello there."
        env.receipt.engines_in_text_chain = ("whisper", "qwen")
        env.receipt.engine_received_language["qwen"] = "en"
    return env


def test_settings_api_discards_removed_option_without_losing_other_settings(
    monkeypatch, tmp_path,
):
    # 导入应用也只能使用临时目录；不运行应用启动钩子。
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    from fastapi.testclient import TestClient
    from backend import main

    client = TestClient(main.app)
    settings = {
        "speakerDetect": True,
        "model": "large-v3",
        "outputMode": "srt",
        "apiKeys": [{"platform": "test", "key": "test-key"}],
    }
    assert client.put("/api/config", json=settings).status_code == 200
    response = client.get("/api/config")
    assert response.status_code == 200
    saved = response.json()
    assert "speakerDetect" not in saved
    assert saved["model"] == "large-v3"
    assert saved["outputMode"] == "srt"
    assert saved["apiKeys"] == settings["apiKeys"]


@pytest.mark.parametrize("source", ["local", "url", "upload"])
def test_all_new_job_entries_discard_removed_setting(monkeypatch, tmp_path, source):
    import json
    from fastapi.testclient import TestClient
    from backend import main

    jobs = tmp_path / "jobs"
    jobs.mkdir()
    monkeypatch.setattr(main, "JOBS_DIR", jobs)
    monkeypatch.setattr(main, "JOBS", {})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main, "_verify_safe_url", lambda _url: True)
    monkeypatch.setattr(main, "_current_api_keys", lambda: [{"key": "test-key"}])
    started = []
    monkeypatch.setattr(
        main.worker_manager, "start",
        lambda _jid, _directory, _video, config, **_kwargs: started.append(config),
    )
    client = TestClient(main.app)
    config = {"model": "large-v2", "speakerDetect": True, "customSetting": "keep"}
    if source == "upload":
        response = client.post(
            "/api/jobs", data={"config": json.dumps(config)},
            files={"file": ("input.mp4", b"isolated-video", "video/mp4")},
        )
    elif source == "local":
        video = tmp_path / "input.mp4"
        video.write_bytes(b"isolated-video")
        response = client.post(
            "/api/jobs", json={"local_path": str(video), "config": json.dumps(config)},
        )
    else:
        response = client.post(
            "/api/jobs", json={"url": "https://example.com/input.mp4", "config": json.dumps(config)},
        )
    assert response.status_code == 200, response.text
    assert len(started) == 1
    assert "speakerDetect" not in started[0]
    assert started[0]["customSetting"] == "keep"
    assert started[0]["apiKeys"] == [{"key": "test-key"}]


def test_browser_loads_local_settings_without_removed_option():
    import json
    import subprocess

    html = (Path(__file__).resolve().parent.parent / "frontend" / "index.html").read_text(encoding="utf-8")
    config = html.split("// ============ Config Persistence ============", 1)[1]
    config = config.split("// ============ Job ============", 1)[0]
    script = config + """
const DEFAULT_SUBTITLE_FONT = 'Sarasa UI SC';
const State = {settings: {model: 'large-v2', apiKeys: []}};
const localStorage = {getItem: () => JSON.stringify({speakerDetect: true, model: 'large-v3', customSetting: 'keep'})};
const fetchWithTimeout = async () => ({ok:true,json:async () => ({model:'large-v3',apiKeys:[{key:'test-key'}]})});
function syncUI() {}
function updateSavePathDisplay() {}
loadLocalConfig();
loadConfig().then(() => process.stdout.write(JSON.stringify(State.settings)));
"""
    result = subprocess.run(["node", "-e", script], check=True, text=True, capture_output=True)
    settings = json.loads(result.stdout)
    assert "speakerDetect" not in settings
    assert settings["customSetting"] == "keep"
    assert settings["model"] == "large-v3"
    assert settings["apiKeys"] == [{"key": "test-key"}]


def test_display_ignores_speaker_marker_and_keeps_ordinary_text():
    from backend.core import display_timeline

    common = dict(
        id=1, start=0.0, end=2.0, text="well-known idea",
        zh="这是 well-known 想法", words=[], uncertain=False,
    )
    plain = SimpleNamespace(**common, speaker_change=False)
    marked = SimpleNamespace(**common, speaker_change=True)
    without_marker = display_timeline.build_display_timeline([plain])
    with_marker = display_timeline.build_display_timeline([marked])
    assert [asdict(entry) for entry in with_marker] == [
        asdict(entry) for entry in without_marker
    ]
    assert "well-known" in without_marker[0].text


def test_health_check_does_not_import_or_report_removed_model(monkeypatch):
    import builtins
    from backend import env_check

    for name in (
        "check_ffmpeg", "check_whisper", "check_sensevoice", "check_qwen_asr",
        "check_qwen_aligner", "check_ytdlp",
    ):
        monkeypatch.setattr(env_check, name, lambda: {"ready": True})
    attempted = []
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "resemblyzer":
            attempted.append(name)
            raise ImportError("专用模型不可用")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    checks = env_check.check_all()
    assert "resemblyzer" not in checks
    assert not attempted
    assert checks["sensevoice"]["ready"]
    assert checks["qwen_aligner"]["ready"]


def test_isolated_startup_does_not_prepare_removed_model(monkeypatch, tmp_path):
    import asyncio
    import builtins
    import threading
    from backend import env_check, main

    home = tmp_path / "home"
    (home / ".video-subber").mkdir(parents=True)
    jobs = home / "jobs"
    logs = home / "logs"
    jobs.mkdir()
    logs.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(main, "JOBS_DIR", jobs)
    monkeypatch.setattr(main, "LOG_DIR", logs)
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    for name in (
        "check_ffmpeg", "check_whisper", "check_sensevoice", "check_qwen_asr",
        "check_qwen_aligner", "check_ytdlp",
    ):
        monkeypatch.setattr(env_check, name, lambda: {"ready": True})
    monkeypatch.setattr(main.worker_manager, "set_main_loop", lambda _loop: None)
    monkeypatch.setattr(main.worker_manager, "shutdown_all", lambda: None)
    thread_targets = []

    class IdleThread:
        def __init__(self, *, target, daemon):
            thread_targets.append(target.__name__)

        def start(self):
            pass

    monkeypatch.setattr(threading, "Thread", IdleThread)
    original_import = builtins.__import__
    attempted = []

    def checked_import(name, *args, **kwargs):
        if name == "resemblyzer":
            attempted.append(name)
            raise ImportError("专用模型不可用")
        return original_import(name, *args, **kwargs)

    async def run_server_lifecycle():
        try:
            await main.startup()
        finally:
            await main.shutdown()

    monkeypatch.setattr(builtins, "__import__", checked_import)
    asyncio.run(run_server_lifecycle())
    assert not attempted
    assert "preload_resemblyzer" not in thread_targets
    assert "_cleanup_old_cache" in thread_targets
    assert (home / ".video-subber" / ".version").is_file()


def test_new_transcription_archive_keeps_metadata_without_speaker_field(monkeypatch, tmp_path):
    from test import transcription_envelope_from_segments
    from test.test_p390_worker_integration import _load_worker_without_audio_models

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    worker = _load_worker_without_audio_models(monkeypatch)
    segment = worker.Segment(1, 0.0, 1.0, "hello")
    segment.words = [{"text": "hello", "word": "hello", "start": 0.0, "end": 1.0}]
    segment.uncertain = True
    segment.sensevoice_tag = "speech"
    envelope = transcription_envelope_from_segments(worker, [segment])
    archive = worker._transcription_envelope_payload(envelope)
    saved = archive["segments"][0]
    assert "speaker_change" not in saved
    assert saved["words"] == segment.words
    assert saved["uncertain"] is True
    assert saved["sensevoice_tag"] == "speech"


@pytest.mark.parametrize("tier", ["standard", "precise"])
@pytest.mark.parametrize("interrupt_stage", ["extract_audio", "transcribe"])
def test_new_job_resume_reuses_its_own_transcript(monkeypatch, tmp_path, tier, interrupt_stage):
    """从正式新建与继续入口走到转录步骤；识别模型用受控替身。"""
    import json
    from fastapi.testclient import TestClient
    from backend import main, worker
    from backend.core.checkpoint import Checkpoint
    from test import transcription_envelope_from_segments

    jobs = tmp_path / "jobs"
    jobs.mkdir()
    video = tmp_path / "input.mp4"
    video.write_bytes(b"isolated-test-video")
    monkeypatch.setattr(main, "JOBS_DIR", jobs)
    monkeypatch.setattr(main, "JOBS", {})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _jid: False)
    monkeypatch.setattr("backend.model_manager.is_model_loadable", lambda _model: True)
    monkeypatch.setattr("backend.core.extractor.get_video_duration", lambda _path: 1.0)
    monkeypatch.setattr(worker, "emit", lambda *_a, **_k: None)
    monkeypatch.setattr(worker, "stderr_progress", lambda *_a, **_k: None)

    model_calls = []
    starts = []

    def fake_transcribe(_audio, **kwargs):
        model_calls.append(kwargs["transcription_tier"])
        segment = worker.Segment(0, 0.0, 1.0, "hello")
        segment.words = [{"text": "hello", "word": "hello", "start": 0.0, "end": 1.0}]
        segment.uncertain = True
        segment.sensevoice_tag = "speech"
        return _recognition_for_tier(worker, segment, kwargs["transcription_tier"])

    monkeypatch.setattr(worker, "transcribe_v2", fake_transcribe)

    def start_worker(jid, job_dir, video_path, config, **kwargs):
        metadata = json.loads((Path(job_dir) / "meta.json").read_text(encoding="utf-8"))
        cache = Path(job_dir) / "cache" / metadata["file_hash"][:12]
        cache.mkdir(parents=True, exist_ok=True)
        audio = cache / "audio.wav"
        audio.write_bytes(b"isolated-audio")
        checkpoint = Checkpoint(str(cache / "checkpoint.json"), str(video_path))
        if kwargs["run_kind"] == "normal" and interrupt_stage == "extract_audio":
            checkpoint.save("extract_audio", meta=config)
            starts.append((kwargs["run_kind"], cache, None))
            return
        result = worker._step_transcribe(
            checkpoint.load(), str(audio), cache / "transcript.json", config["model"],
            config["transcriptionTier"], cache, config, checkpoint,
        )
        starts.append((kwargs["run_kind"], cache, list(result)))

    monkeypatch.setattr(main.worker_manager, "start", start_worker)
    client = TestClient(main.app)
    response = client.post("/api/jobs", json={
        "local_path": str(video),
        "config": json.dumps({"model": "large-v2", "transcriptionTier": tier}),
    })
    assert response.status_code == 200
    job_id = response.json()["id"]
    assert len(starts) == 1
    assert model_calls == ([tier] if interrupt_stage == "transcribe" else [])
    if interrupt_stage == "transcribe":
        archive = json.loads((starts[0][1] / "transcript.json").read_text(encoding="utf-8"))
        assert "speaker_change" not in archive["segments"][0]

    # 模拟任务在音频提取或识别完成后中断，再通过正式继续接口启动同一任务。
    main._persist_job_status(job_id, "interrupted", {})
    main.JOBS[job_id]["status"] = "interrupted"
    main.GLOBAL_HASH_INDEX[main.JOB_ID_TO_HASH[job_id]]["status"] = "interrupted"
    resumed = client.post(f"/api/jobs/{job_id}/resume", json={})
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["status"] == "running"
    assert [item[0] for item in starts] == ["normal", "resume"]
    assert starts[1][1] == starts[0][1]
    assert model_calls == [tier], "继续时应复用本次任务的转录，而不是重新识别"
    if interrupt_stage == "transcribe":
        assert starts[1][2][0].words == starts[0][2][0].words
    assert starts[1][2][0].uncertain is True
    assert starts[1][2][0].sensevoice_tag == "speech"


@pytest.mark.parametrize("tier", ["standard", "precise"])
def test_worker_entry_reuses_new_transcript_and_distinguishes_changed_input(
    monkeypatch, tmp_path, tier,
):
    """工人主入口真实走识别和断点；模型及提取用本地替身。"""
    import json
    import sys
    from backend import worker
    from test import transcription_envelope_from_segments

    job = tmp_path / "job"
    job.mkdir()
    video = job / "input.mp4"
    video.write_bytes(b"isolated-video-original")
    config_path = job / "config.json"
    config_path.write_text(json.dumps({
        "video_path": str(video),
        "outputMode": "srt",
        "apiKeys": OFFLINE_API_KEYS,
        "model": "large-v2",
        "transcriptionTier": tier,
    }), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["worker", str(config_path)])
    monkeypatch.setattr(worker, "_setup_file_log", lambda _job: ("user.log", "debug.log"))
    monkeypatch.setattr(worker, "emit", lambda *_a, **_k: None)
    monkeypatch.setattr(worker, "stderr_progress", lambda *_a, **_k: None)
    monkeypatch.setattr(worker, "resolve_delivery_flags", lambda *_a: ("srt", False, False))
    monkeypatch.setattr("backend.core.extractor.get_video_duration", lambda _path: 1.0)

    def extract(_stage, _video, audio, config, checkpoint):
        audio_path = Path(audio)
        if not audio_path.exists():
            audio_path.write_bytes(b"isolated-audio")
            checkpoint.save("extract_audio", meta=config)
        return 1920, 1080, "has_audio"

    model_calls = []

    def recognize(_audio, **kwargs):
        model_calls.append(kwargs["transcription_tier"])
        segment = worker.Segment(0, 0.0, 1.0, "hello")
        segment.words = [{"text": "hello", "word": "hello", "start": 0.0, "end": 1.0}]
        return _recognition_for_tier(worker, segment, kwargs["transcription_tier"])

    class StopAfterRecognition(BaseException):
        pass

    def stop_after_recognition(*_args, **_kwargs):
        raise StopAfterRecognition()

    monkeypatch.setattr(worker, "_step_extract_audio", extract)
    monkeypatch.setattr(worker, "transcribe_v2", recognize)
    monkeypatch.setattr(worker, "_acquire_task_sound_map", stop_after_recognition)
    real_step_transcribe = worker._step_transcribe
    returned_words = []

    def observe_transcription(*args, **kwargs):
        result = real_step_transcribe(*args, **kwargs)
        returned_words.append(result.segments[0].words)
        return result

    monkeypatch.setattr(worker, "_step_transcribe", observe_transcription)
    run_ids = []

    def run_until_interrupted():
        run_ids.append(f"p526-isolated-run-{len(run_ids) + 1}")
        monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", run_ids[-1])
        previous_stdout = sys.stdout
        try:
            with pytest.raises(StopAfterRecognition):
                worker.main()
        finally:
            sys.stdout = previous_stdout

    run_until_interrupted()
    first_archive = next((job / "cache").glob("*/transcript.json"))
    first_payload = json.loads(first_archive.read_text(encoding="utf-8"))
    assert "speaker_change" not in first_payload["segments"][0]

    run_until_interrupted()
    assert model_calls == [tier], "继续时应复用本任务已写入的识别结果"
    assert returned_words[1] == returned_words[0], "继续后必须读回相同的文字和词时间"
    assert json.loads(first_archive.read_text(encoding="utf-8")) == first_payload

    video.write_bytes(b"isolated-video-changed")
    run_until_interrupted()
    assert model_calls == [tier, tier], "输入内容改变后必须重新识别"
    assert len(list((job / "cache").glob("*/transcript.json"))) == 2


@pytest.mark.parametrize("changed", ["audio", "model", "tier"])
def test_changed_transcription_request_does_not_reuse_archive(monkeypatch, tmp_path, changed):
    from backend import worker
    from test import transcription_envelope_from_segments

    monkeypatch.setattr("backend.core.extractor.get_video_duration", lambda _path: 1.0)
    monkeypatch.setattr(worker, "emit", lambda *_a, **_k: None)
    monkeypatch.setattr(worker, "stderr_progress", lambda *_a, **_k: None)
    calls = []

    def fake_transcribe(_audio, **kwargs):
        calls.append((kwargs["model_size"], kwargs["transcription_tier"]))
        segment = worker.Segment(0, 0.0, 1.0, "hello")
        segment.words = [{"text": "hello", "word": "hello", "start": 0.0, "end": 1.0}]
        return _recognition_for_tier(worker, segment, kwargs["transcription_tier"])

    monkeypatch.setattr(worker, "transcribe_v2", fake_transcribe)

    class Checkpoint:
        def save(self, *_args, **_kwargs):
            pass

    original_cache = tmp_path / "audio-a"
    original_cache.mkdir()
    archive = original_cache / "transcript.json"
    worker._step_transcribe(
        "start", "audio.wav", archive, "large-v2", "standard", original_cache, {}, Checkpoint(),
    )
    next_cache = original_cache
    if changed == "audio":
        next_cache = tmp_path / "audio-b"
        next_cache.mkdir()
    worker._step_transcribe(
        "transcribe", "audio.wav", archive,
        "large-v3" if changed == "model" else "large-v2",
        "precise" if changed == "tier" else "standard",
        next_cache, {}, Checkpoint(),
    )
    assert len(calls) == 2, f"{changed} 改变后错误复用了原识别结果"
