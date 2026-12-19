"""块 D 的任务状态、历史任务和用户提示契约。"""

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

from backend import job_state, main, model_registry, worker
from test.test_p367_worker_terminal_flow import _run_worker


@pytest.fixture
def running_job(tmp_path, monkeypatch):
    job_dir = tmp_path / "testjob"
    job_dir.mkdir()
    meta = {"status": "running", "run_id": "run-d", "config": {"outputMode": "mux"}}
    (job_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "JOBS", {"testjob": {"id": "testjob", **meta}})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main, "_PARTIAL_ACTION_LOCKS", {})
    return job_dir


@pytest.mark.parametrize("error,expected", [
    (model_registry.ModelNotReady("诊断标记"), ["prepare"]),
    (FileNotFoundError("系统找不到需要的文件"), ["prepare", "repair"]),
])
def test_error_from_worker_keeps_actions_over_websocket_query_and_restore(
    running_job, tmp_path, monkeypatch, error, expected,
):
    def missing_file(*_):
        raise error

    monkeypatch.setattr(worker, "resolve_delivery_flags", missing_file)
    previous_stdout = sys.stdout
    try:
        messages, _, _ = _run_worker(monkeypatch, tmp_path)
    finally:
        sys.stdout = previous_stdout
    fields = messages[-1]
    assert fields["type"] == "error"
    assert "一键" not in fields["message"]
    live = main._sync_job_from_worker_message("testjob", {
        **fields, "run_id": "run-d", "message": "刚换过的提示语。",
    })
    saved = json.loads((running_job / "meta.json").read_text(encoding="utf-8"))
    assert live["actions"]["error_actions"] == expected
    queried = TestClient(main.app).get("/api/jobs/testjob").json()["state"]
    assert queried["actions"]["error_actions"] == expected
    monkeypatch.setattr(main, "JOBS", {})
    state = job_state.build_public_task_state({
        **main._restored_from_meta(saved), "status": saved["status"],
    })
    assert state["actions"]["error_actions"] == expected


def test_delivery_failure_keeps_the_save_action_with_changed_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "resolve_delivery_flags", lambda *_: ("srt", False, False))
    previous_stdout = sys.stdout
    try:
        messages, _, _ = _run_worker(monkeypatch, tmp_path, all_success=True,
                                      terminal_failure="delivery")
    finally:
        sys.stdout = previous_stdout
    terminal = messages[-1]
    assert terminal["type"] == "error" and terminal["resume_action"] == "save"
    assert terminal["message"] == "字幕已生成，但没能确认写入成功。原稿已保留，点「继续保存成品」即可重试，无需重新听写。"
    assert main._is_pure_export({**terminal, "status": "error", "error": "新提示语"})


def test_only_recognized_legacy_model_message_restores_buttons():
    old = "缺少必要的模型文件。请回到主界面执行一键准备，或点击一键修复后重试。"
    job = {"status": "error", "error": old}
    assert job_state.build_public_task_state(job)["actions"]["error_actions"] == ["prepare", "repair"]
    for ordinary in ({**job, "error": "文件名叫一键准备.mp4"},
                     {**job, "failure_kind": "no_key"}, {**job, "status": "running"}):
        assert not job_state.build_public_task_state(ordinary)["actions"].get("error_actions")


def test_substages_reach_public_state_and_clear_when_leaving_the_step(running_job, monkeypatch):
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _: True)

    def receive(event_type, **fields):
        return main._sync_job_from_worker_message("testjob", {
            "type": event_type, "run_id": "run-d", "message": "这段提示文字可以更换", **fields,
        })

    first = receive("transcription_progress", transcription_phase="recognizing_speech",
                    percent=19, whisper_attempt=1, completed_segments=3)
    assert (first.get("substage"), first["phase"], first["percent"]) == (
        "recognizing_speech", "transcribe", 19,
    )
    sound = receive("progress", stage="transcribe", substage="checking_speech_timing", percent=33)
    assert sound.get("substage") == "checking_speech_timing"
    assert main.get_job("testjob")["state"].get("substage") == sound["substage"]
    translated = receive("progress", stage="translate", percent=40)
    assert not translated.get("substage")
    assert not receive("progress", stage="transcribe", substage="private details", percent=41).get("substage")


def test_worker_preparation_clears_old_five_percent_on_the_frontend(
    running_job, monkeypatch, tmp_path,
):
    from backend.core import extractor, whisper_runner

    events = []

    def stop_before_loading(*_args, **_kwargs):
        raise RuntimeError('结束测试，模型加载前停止')

    monkeypatch.setattr(extractor, 'get_video_duration', lambda _: 120.0)
    monkeypatch.setattr(whisper_runner, 'choose_whisper_backend', lambda: 'faster-whisper')
    monkeypatch.setattr(worker, 'emit', lambda kind, **data: events.append({'type': kind, **data}))
    monkeypatch.setattr(worker, 'transcribe_v2', stop_before_loading)
    monkeypatch.setattr(main.worker_manager, 'is_alive', lambda _: True)
    with pytest.raises(RuntimeError, match='模型加载前停止'):
        worker._step_transcribe('extract_audio', 'test.wav', tmp_path / 'transcript.json',
                                'large-v2', 'standard', tmp_path, {}, None)
    event, = events
    assert event['transcription_phase'] == 'preparing_recognition'
    expected = '正在准备听写'
    assert event['percent'] is None
    assert event['message'] == expected
    main._sync_job_from_worker_message('testjob', {
        'type': 'progress', 'run_id': 'run-d', 'stage': 'extract', 'percent': 5, 'message': '音频已准备',
    })
    state = main._sync_job_from_worker_message('testjob', {**event, 'run_id': 'run-d'})
    assert (state['percent'], state['substage'], state['display_message']) == (None, 'preparing_recognition', expected)
    assert main.JOBS['testjob']['progress'] is None


def test_settings_fields_use_the_platform_labels():
    html = (Path(__file__).resolve().parents[1] / 'frontend/index.html').read_text(encoding='utf-8')
    assert 'for="apiKeyInput">API Key</label>' in html
    assert 'for="apiName">名称</label>' in html
    assert '这把密钥' not in html and 'for="apiKeyInput">翻译密钥</label>' not in html


@pytest.mark.parametrize("mode", ["burn", "mux"])
def test_video_output_reports_its_mode_and_completion(mode, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(worker, "emit", lambda _, **data: messages.append(data))
    monkeypatch.setattr(worker, "burn_subtitles", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, "mux_subtitles", lambda *args, **kwargs: None)
    worker._step_burn_or_mux("clip.mp4", "clip.ass", "clip.srt",
                             tmp_path / "burn.mp4", tmp_path / "mux.mp4",
                             mode == "burn", mode == "mux", {})
    assert [m.get("actual_output_mode") for m in messages] == [mode, mode]
    assert messages[0]["message"] == "正在生成带字幕的视频…"
    assert messages[-1].get("substage") == "video_ready"


@pytest.mark.parametrize("kind", ["local", "url", "upload"])
def test_task_directory_error_has_the_same_copy_at_all_submission_entries(
    tmp_path, monkeypatch, kind,
):
    def no_space():
        raise OSError("受控磁盘故障")

    video = tmp_path / "本地视频.mp4"
    video.touch()
    monkeypatch.setattr(main, "_new_job_dir", no_space)
    monkeypatch.setattr(main, "_verify_safe_url", lambda _: True)
    monkeypatch.setattr(main, "_require_license", lambda: None)
    requests = {
        "local": {"json": {"local_path": str(video)}},
        "url": {"json": {"url": "https://www.bilibili.com/video/BV1"}},
        "upload": {"files": {"file": ("clip.mp4", b"only a test")}},
    }
    response = TestClient(main.app).post("/api/jobs", **requests[kind])
    assert response.status_code == 400
    assert response.json()["error"] == "无法保存任务进度。请检查磁盘空间，或到设置里换一个任务保存位置。"


@pytest.mark.parametrize("bundled", [True, False])
def test_missing_video_component_reports_installation_kind(monkeypatch, bundled):
    monkeypatch.setattr(main, "check_all", lambda: {"ffmpeg": {"installed": False}})
    monkeypatch.setattr(model_registry, "cuda_component_status", lambda: {})
    monkeypatch.setattr(model_registry, "model_repair_status", lambda *_: {})
    monkeypatch.setattr(main, "is_frozen", lambda: bundled)
    assert main.get_env()["ffmpeg"].get("bundled") is bundled


def test_skipped_speech_timing_does_not_claim_pending_subtitles_are_saved():
    state = job_state.build_public_task_state({
        "status": "partial", "sound_reference": {"status": "unavailable", "reason_code": "map_compute_failed"},
    })
    assert state["result"]["quality"]["sound_reference"]["message"] == "本次已跳过人声检查。"


@pytest.mark.parametrize("copy", [
    "暂时连不上听墨的处理服务",
    "听墨正在启动，可以先选视频",
    "语音识别组件暂时无法运行，请关闭并重新打开听墨",
    "模型和任务文件的位置",
    'for="apiName">名称</label>',
    "翻译费用由平台按实际用量收取",
    "下载好组件后，本地中文视频可离线生成字幕",
])
def test_main_page_includes_the_agreed_user_copy(copy):
    html = (Path(__file__).resolve().parents[1] / "frontend/index.html").read_text(encoding="utf-8")
    assert copy in html
