"""第 20 次内测 3B。磁盘和 HTTP 路由走正式入口，模型与 Windows 错误用离线夹具。"""
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend import config_manager, job_state, main, model_manager, model_registry, prepare_manager, worker
from backend.core.whisper_runner import LanguageDecision
from backend.translation import orchestrator
from test import OFFLINE_API_KEYS, transcription_envelope_from_segments
from test.test_v310b_zh_direct_and_txt import _forbidden, _run_card_action, _segment, job
from test.test_win310_s2 import draft, prepare_mux, read, resume


@pytest.fixture
def client():
    return TestClient(main.app, base_url="http://localhost")


def test_prepare_routes_use_stage_3a_without_verifying_weights(client, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    environment = {"ffmpeg": {"installed": True}}
    monkeypatch.setattr(main, "_startup_status", ("complete", environment))
    monkeypatch.setattr(main, "_has_running_jobs", lambda: False)
    monkeypatch.setattr(model_manager, "get_model_status", lambda: {"large-v2": {}})
    monkeypatch.setattr(model_registry, "current_whisper_model", lambda: "large-v2")
    monkeypatch.setattr(prepare_manager, "get_prepare_status", lambda: {"phase": "idle"})
    choose = Mock(return_value="prepare")
    monkeypatch.setattr(prepare_manager, "get_prepare_action", choose)
    monkeypatch.setattr(config_manager, "data_directory_status", lambda **kw: {"error": None})
    monkeypatch.setattr(main, "check_all", _forbidden)
    result = client.get("/api/models/status").json()
    assert result["prepare"] == {"phase": "idle"} and result["prepare_action"] == "prepare"
    choose.assert_called_once_with(environment, whisper_model_id="large-v2")
    for path, name, body, args, kwargs in (
        ("prepare", "start_prepare", {"model": "large-v2"}, (), {"whisper_model_id": "large-v2", "cuda_only": False}),
        ("prepare/stop", "stop_prepare", {}, (), {}),
        ("repair", "start_repair", {"model": "large-v2"}, (), {"whisper_model_id": "large-v2"}),
        ("repair", "repair_model", {"target": "sensevoice"}, (), {"target": "sensevoice", "whisper_model_id": None}),
        ("prepare/accept", "accept_current_state", {}, (), {}),
        ("models/download/large-v2", "start_model_download_if_idle", {}, ("large-v2",), {}),
    ):
        delegate = Mock(return_value={"called": name})
        monkeypatch.setattr(prepare_manager, name, delegate)
        assert client.post("/api/" + path, json=body).json() == {"called": name}
        delegate.assert_called_once_with(*args, **kwargs)


def test_persist_preferences_and_protect_against_an_old_settings_snapshot(client):
    data = client.get("/api/source-languages").json()
    assert data["common"] == ["en", "zh", "ja", "ru", "ko"]
    assert data["supported"] == list(config_manager.SUPPORTED_SOURCE_LANGUAGES)
    chosen = {"outputMode": "txt", "source_language": "fr"}
    assert client.post("/api/preferences", json=chosen).json() == chosen
    assert client.post("/api/preferences", json={"source_language": "auto"}).json() == chosen
    assert client.post("/api/preferences", json={"source_language": "bad"}).status_code == 400
    stale = {"outputMode": "burn", "source_language": "ko", "apiKeys": OFFLINE_API_KEYS}
    assert client.post("/api/config", json=stale).json() == {"ok": True}
    saved = config_manager.load_config()
    assert {key: saved[key] for key in chosen} == chosen and saved["apiKeys"] == OFFLINE_API_KEYS


def test_language_isolates_submitted_jobs_and_resume_keeps_its_language(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    for name in ("JOBS", "GLOBAL_HASH_INDEX", "JOB_ID_TO_HASH"):
        monkeypatch.setattr(main, name, {})
    monkeypatch.setattr(main, "_require_license", lambda: None)
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _: False)
    monkeypatch.setattr(model_manager, "is_model_loadable", lambda _: True)
    started = Mock()
    monkeypatch.setattr(main.worker_manager, "start", started)
    monkeypatch.setattr(main, "_current_api_keys", _forbidden)
    monkeypatch.setattr(main, "_probe_api_keys", _forbidden)
    source = tmp_path / "sample.mp4"
    source.write_bytes(b"source")
    config_manager.save_manual_preferences(source_language="fr")
    for language in ("en", "zh", "en"):
        result = client.post("/api/jobs", json={"local_path": str(source), "config": {
            "outputMode": "txt", "source_language": language}}).json()
        if language == "en" and result.get("found"):
            assert result["job_id"] == first
        else:
            assert not result["found"]
            if language == "en":
                first = result["id"]
            else:
                assert result["id"] != first
    assert started.call_count == 2
    response = client.post(f"/api/jobs/{first}/resume", json={"source_language": "ko"})
    assert response.json()["ok"]
    assert started.call_args.args[3]["source_language"] == "en"
    assert config_manager.load_config()["source_language"] == "fr"
    assert client.post("/api/llm-gate", json={}).json()["kind"] == "deferred"
    assert client.post("/api/llm-gate", json={"outputMode": "txt"}).json()["ok"]


def test_txt_uses_original_and_leaves_existing_translation_and_export_intact(job, monkeypatch):
    job.language, job.speech = "en", "The original words."
    job.saved.mkdir()
    old = job.saved / "訪談.txt"
    old.write_text("这是以前导出的译稿。")
    job.cache.mkdir(parents=True)
    translated = job.cache / "translated.json"
    translated.write_text(json.dumps([{"id": 0, "start": 0, "end": 3, "text": job.speech, "zh": "旧译文"}]))
    snapshot = translated.read_bytes()
    for method in ("_api_keys_for_run", "_step_translate", "_run_transcript_refiner", "_collect_llm_primary_breaks"):
        monkeypatch.setattr(worker, method, _forbidden)
    monkeypatch.setattr(orchestrator, "_build_llm_backends", _forbidden)
    kind, event = job.run(outputMode="txt", source_language="en")
    assert kind == "done", event
    assert old.read_text() == "这是以前导出的译稿。"
    assert (job.saved / "訪談 (2).txt").read_text().strip() == job.speech
    assert translated.read_bytes() == snapshot


@pytest.mark.parametrize(("job", "mode"), [("video", "burn"), ("audio", "srt")], indirect=["job"])
def test_key_saved_while_organizing_is_used_by_same_run(job, mode, monkeypatch):
    job.language, job.speech = "en", "Welcome back."
    check = worker._source_checked_words
    def finish_check(*args):
        config_manager.save_config({"apiKeys": OFFLINE_API_KEYS}, preserve_preferences=True)
        return check(*args)
    monkeypatch.setattr(worker, "_source_checked_words", finish_check)
    translate = Mock(return_value=(["欢迎回来。"], [], None, {}))
    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", translate)
    kind, event = job.run(outputMode=mode, apiKeys=[], aiTranslateOnly=True)
    assert kind == "done", event
    assert translate.call_count == 1 and len(job.recognitions) == 1
    assert translate.call_args.kwargs["api_keys"] == OFFLINE_API_KEYS


def test_key_wait_can_export_original_after_restart_without_transcribing(job, monkeypatch):
    job.language, job.speech = "en", "Keep this original."
    event = job.run(outputMode="srt")
    assert event[1]["failure_kind"] == "no_key"
    meta = read(job.folder / "meta.json")
    main._sync_current_job_message(job.folder.name, meta, {"type": event[0], **event[1]})
    state = main.get_job(job.folder.name)["state"]
    assert state["actions"]["recovery_actions"] == ["fill_key", "export_original"]
    monkeypatch.setattr(worker, "transcribe_v2", _forbidden)
    monkeypatch.setattr(worker, "_api_keys_for_run", _forbidden)
    kind, event = _run_card_action(job, monkeypatch, event, main.resume_job, {"action": "export_original"})
    assert kind == "done", event
    assert (job.saved / "訪談.txt").read_text().strip() == job.speech


def test_manual_receipt_can_be_reused_only_for_its_own_request(job, monkeypatch):
    calls = []
    def hear(*args, source_language, **kwargs):
        calls.append(source_language)
        envelope = transcription_envelope_from_segments(worker, [_segment(0, 0., 3., "Hello.")], language=source_language)
        envelope.receipt.language_decision = LanguageDecision(source_language, True, False, language_source="manual")
        return envelope
    monkeypatch.setattr(worker, "transcribe_v2", hear)
    for language in ("en", "en", "zh"):
        kind, event = job.run(outputMode="txt", source_language=language)
        assert kind == "done", event
    assert calls == ["en", "zh"]
    transcript = read(job.cache / "transcript.json")
    assert transcript["receipt"]["language_decision"]["samples"] == []
    transcript["receipt"]["language_decision"]["language_source"] = "auto"
    assert worker._read_transcription_envelope(transcript) is None


@pytest.mark.parametrize("keep_transcript", [True, False])
def test_lost_final_offers_only_the_recovery_its_assets_support(job, monkeypatch, keep_transcript):
    with monkeypatch.context() as failed:
        failed.setattr(worker, "_remember_export_material", Mock(side_effect=OSError(28, "disk full")))
        failed.setattr(worker, "_ensure_save_dir", Mock(side_effect=worker.DeliveryError("目录不可写")))
        event = job.run(outputMode="txt")
    (job.folder / "訪談.txt").unlink()
    if not keep_transcript:
        (job.cache / "transcript.json").unlink()
    meta = read(job.folder / "meta.json")
    main._sync_current_job_message(job.folder.name, meta, {"type": event[0], **event[1]})
    state = main.get_job(job.folder.name)["state"]
    action = "rebuild" if keep_transcript else "retranscribe"
    assert state["actions"]["recovery_actions"] == [action]
    if keep_transcript:
        monkeypatch.setattr(worker, "transcribe_v2", _forbidden)
    else:
        assert main.resume_job(job.folder.name, {}).status_code == 409
    kind, saved = _run_card_action(job, monkeypatch, event, main.resume_job, {"action": action})
    assert kind == "done", saved
    assert len(job.recognitions) == (1 if keep_transcript else 2)


@pytest.mark.parametrize("case,action,missing", [
    ("copy", "change_save_location", ["txt"]), ("record", "repair_record", []),
    ("partial", "complete_delivery", ["srt"]),
])
def test_delivery_reopens_with_exact_missing_files_and_one_logged_fact(draft, monkeypatch, case, action, missing):
    d = draft
    copy_file = worker._copy_with_progress
    if case == "partial":
        prepare_mux(d)
    def fail(*args, **kwargs):
        err = OSError(28, "disk full")
        err.winerror = 112
        raise err
    with monkeypatch.context() as failed:
        if case == "record":
            failed.setattr(worker, "save_project", fail)
        else:
            def copy(source, target):
                if case == "copy" or source.suffix == ".srt":
                    fail()
                return copy_file(source, target)
            failed.setattr(worker, "_copy_with_progress", copy)
        event = resume(d, failed)
    for _ in range(2):
        state = main.get_job(d.job.name)["state"]
        assert state["actions"]["recovery_actions"] == [action]
        assert state["result"]["missing_outputs"] == missing
        main.JOBS.clear()
    debug = (d.logs / "debug.log").read_text()
    facts = [json.loads(line.split("save_failure ", 1)[1]) for line in debug.splitlines() if "save_failure {" in line]
    assert len(facts) == 1
    fact, = facts
    assert (fact["job_id"], fact["run_id"], fact["errno"], fact["winerror"]) == (d.job.name, event["run_id"], 28, 112)
    assert fact["recovery_actions"] == [action] and fact["assets"]
    assert str(d.root) not in json.dumps(fact) and d.seg.text not in json.dumps(fact, ensure_ascii=False)
    user = (d.logs / "user.log").read_text()
    assert fact["step"] in user and len(user.splitlines()) == 1
    if case == "copy":
        target = d.root / "新位置"
        target.mkdir()
        (target / d.txt.name).write_text("原件")
        assert resume(d, monkeypatch, payload={"savePath": str(target)})["type"] == "done"
        assert (target / "文稿 (2).txt").read_text() == d.txt.read_text()
    else:
        def only_missing(source, out):
            assert case == "partial" and source.suffix == ".srt"
            copy_file(source, out)
        monkeypatch.setattr(worker, "_copy_with_progress", only_missing)
        assert resume(d, monkeypatch)["type"] == "done"


def test_progress_labels_are_available_before_the_first_segment():
    def stages(mode, language=None):
        job = {"config": {"outputMode": mode}, "stage": "transcribe", "status": "running",
               "recognized_language": language, "substage": "detecting_language"}
        state = job_state.build_public_task_state(job)
        assert state["stage_index"] == 1
        return state["stage_labels"]
    assert stages("txt") == ["准备视频", "识别语音", "整理文稿", "无需翻译", "保存文稿"]
    assert stages("srt")[3] == "按需翻译"
    assert stages("srt", "zh")[3] == "无需翻译"
    assert stages("srt", "en")[3] == "翻译字幕"


def test_deleting_only_project_record_after_done_repairs_without_copying(draft, monkeypatch):
    from backend.project_archive import project_path
    d = draft
    assert resume(d, monkeypatch)["type"] == "done"
    product = d.output / d.txt.name
    before = product.stat()
    project_path(d.job.name).unlink()
    main.JOBS.clear()
    state = main.get_job(d.job.name, require_fresh=True)["state"]
    assert state["status"] == "error" and state["actions"]["recovery_actions"] == ["repair_record"]
    monkeypatch.setattr(worker, "_copy_with_progress", _forbidden)
    assert resume(d, monkeypatch)["type"] == "done"
    assert project_path(d.job.name).is_file() and product.stat().st_mtime_ns == before.st_mtime_ns


def test_mux_reopens_partial_if_one_previously_delivered_file_has_gone(draft, monkeypatch):
    d = draft
    video, srt = prepare_mux(d)
    assert resume(d, monkeypatch)["type"] == "done"
    (d.output / video.name).unlink()
    main.JOBS.clear()
    state = main.get_job(d.job.name, require_fresh=True)["state"]
    assert state["actions"]["recovery_actions"] == ["complete_delivery"]
    assert state["result"]["missing_outputs"] == ["mux"]
    before = (d.output / srt.name).stat()
    assert resume(d, monkeypatch)["type"] == "done"
    assert (d.output / srt.name).stat().st_mtime_ns == before.st_mtime_ns


def test_new_txt_preserves_legacy_task_folder_document(job):
    job.language, job.speech = "en", "Keep the spoken words."
    legacy = job.folder / "訪談.txt"
    legacy.write_text("旧任务翻译的中文。", encoding="utf-8")
    kind, msg = job.run(outputMode="txt", txt_content="source", source_language="auto")
    assert kind == "done", msg
    assert legacy.read_text() == "旧任务翻译的中文。"
    assert (job.saved / "訪談.txt").read_text().strip() == job.speech


def test_source_txt_preserves_japanese_characters(job):
    job.language, job.speech = "ja", "図書館で勉強します。"
    kind, msg = job.run(outputMode="txt")
    assert kind == "done", msg
    assert Path(msg["result_txt"]).read_text().strip() == job.speech


def test_write_document_failure_records_the_actual_step_and_keeps_recognition(job, monkeypatch):
    with monkeypatch.context() as failed:
        failed.setattr(worker, "build_txt", Mock(side_effect=OSError(28, "disk full")))
        kind, msg = job.run(outputMode="txt")
    assert kind == "error" and msg["recovery_actions"] == ["rebuild"]
    monkeypatch.setattr(worker, "transcribe_v2", _forbidden)
    kind, msg = _run_card_action(job, monkeypatch, (kind, msg), main.resume_job, {"action": "rebuild"})
    assert kind == "done", msg


def test_new_task_percent_is_never_display_data():
    for status in ("queued", "running", "error"):
        state = job_state.build_public_task_state({"status": status, "progress": 64, "stage": "copy",
            "config": {"outputMode": "txt", "source_language": "en"}})
        assert state["percent"] is None and "%" not in state["current_action"]


def test_only_verified_external_product_left_can_repair_delivery_record(draft, monkeypatch):
    d = draft
    with monkeypatch.context() as blocked:
        blocked.setattr(worker, "save_project", Mock(side_effect=PermissionError(13, "read only")))
        assert resume(d, blocked)["type"] == "error"
    frozen = d.job / ".exports" / d.run
    (frozen / d.txt.name).unlink()
    d.txt.unlink()
    saved = d.output / d.txt.name
    original = saved.stat()
    main.JOBS.clear()
    state = main.get_job(d.job.name)["state"]
    assert state["actions"]["recovery_actions"] == ["repair_record"]
    monkeypatch.setattr(main.worker_manager, "start", _forbidden)
    result = main.resume_job(d.job.name, {"action": "repair_record"})
    assert result["ok"] and result["status"] == "done"
    main.JOBS.clear()
    restored = main.get_job(d.job.name, require_fresh=True)["state"]
    assert restored["result"]["can_show_output_folder"] and restored["result"]["output_ready"]
    assert saved.stat().st_mtime_ns == original.st_mtime_ns


def test_removed_key_cannot_leak_from_earlier_job_config(job, monkeypatch):
    job.language, job.speech = "en", "Use only the latest settings."
    config_manager.save_config({"apiKeys": OFFLINE_API_KEYS})
    refine = worker._run_transcript_refiner
    def finish_organizing(*args, **kwargs):
        result = refine(*args, **kwargs)
        config_manager.save_config({"apiKeys": []})
        return result
    monkeypatch.setattr(worker, "_run_transcript_refiner", finish_organizing)
    kind, event = job.run(outputMode="srt", source_language="auto", apiKeys=OFFLINE_API_KEYS, aiTranslateOnly=True)
    assert kind == "error" and event["failure_kind"] == "no_key"
    assert (job.cache / "transcript.json").is_file()


def test_legacy_partial_txt_uses_transcription_and_preserves_old_export(job, monkeypatch):
    job.language, job.speech = "en", "Original speech."
    kind, event = job.run(outputMode="srt")
    assert event["failure_kind"] == "no_key"
    meta = read(job.folder / "meta.json")
    meta.update(status="partial", failed_count=1, config={**meta["config"], "outputMode": "txt"})
    (job.folder / "meta.json").write_text(json.dumps(meta))
    already_saved = job.folder / "訪談.txt"
    already_saved.write_text("以前的译文。")
    started = Mock()
    monkeypatch.setattr(main.worker_manager, "start", started)
    monkeypatch.setattr(worker, "transcribe_v2", _forbidden)
    monkeypatch.setattr(worker, "_api_keys_for_run", _forbidden)
    response = main.partial_action(job.folder.name, {"action": "accept"})
    assert response["ok"]
    (_, _, source, cfg), run = started.call_args
    (job.folder / "config.json").write_text(json.dumps({**cfg, "video_path": source}))
    monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", run["run_id"])
    worker.main()
    assert job.events[-1][0] == "done" and (job.saved / "訪談.txt").read_text().strip() == job.speech
    assert already_saved.read_text() == "以前的译文。"


def test_windows_timings_go_to_task_debug_with_job_and_run(draft, monkeypatch):
    from types import SimpleNamespace
    from backend.core import stage_timing
    # 只模拟计时器的平台分支。真实读盘、保存和日志写入沿用本机文件系统。
    monkeypatch.setattr(stage_timing, "sys", SimpleNamespace(platform="win32", stderr=sys.stderr))
    event = resume(draft, monkeypatch)
    assert event["type"] == "done"
    debug = (draft.logs / "debug.log").read_text()
    lines = [line for line in debug.splitlines() if "tm_perf task.save " in line]
    assert len(lines) == 1
    line, = lines
    assert all(part in line for part in ("duration_us=", "start_ms=", "ok=1",
                                          f"job_id={draft.job.name}", f"run_id={event['run_id']}"))
    assert str(draft.root) not in line and draft.seg.text not in line


def test_real_model_callbacks_report_actions_before_first_segment(job, monkeypatch):
    heard = []
    def recognize(*args, progress_callback, **kwargs):
        def latest():
            return next(event for kind, event in reversed(job.events) if kind == "transcription_progress")
        heard.append(latest()["current_action"])
        for phase in ("preparing_recognition", "recognizing_speech", "analyzing_sound"):
            progress_callback({"phase": phase, "primary_engine": "qwen", "completed_segments": 0})
            heard.append(latest()["current_action"])
        return transcription_envelope_from_segments(worker, [_segment(0, 0., 3., "hello")], language="en")
    monkeypatch.setattr(worker, "transcribe_v2", recognize)
    assert job.run(outputMode="txt", source_language="auto")[0] == "done"
    assert heard == ["正在识别原声语言", "正在加载听写模型", "正在听写首段", "正在分辨人声和其他声音"]


@pytest.mark.parametrize("job", ["video"], indirect=True)
def test_partial_without_frozen_copy_reuses_recognition_and_delivered_video(job, monkeypatch):
    from test.test_v310b_zh_direct_and_txt import _replay_worker_progress
    copy = worker._copy_with_progress
    def fail_srt(source, out):
        if source.suffix == ".srt":
            raise OSError(28, "disk full")
        copy(source, out)
    with monkeypatch.context() as blocked:
        blocked.setattr(worker, "_remember_export_material", Mock(side_effect=OSError(28, "disk full")))
        blocked.setattr(worker, "_copy_with_progress", fail_srt)
        event = job.run(outputMode="mux", source_language="auto")
    assert event[1]["missing_outputs"] == ["srt"] and event[1]["recovery_actions"] == ["rebuild"]
    video, = job.saved.glob("*.mp4")
    before = video.stat().st_mtime_ns
    _replay_worker_progress(job)
    monkeypatch.setattr(worker, "transcribe_v2", _forbidden)
    def only_srt(source, out):
        assert source.suffix == ".srt"
        copy(source, out)
    monkeypatch.setattr(worker, "_copy_with_progress", only_srt)
    kind, result = _run_card_action(job, monkeypatch, event, main.resume_job, {"action": "rebuild"})
    assert kind == "done", result
    assert video.stat().st_mtime_ns == before and (job.saved / "訪談.srt").is_file()
