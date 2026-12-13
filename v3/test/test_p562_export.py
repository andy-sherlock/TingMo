"""P562：已定稿保存不能依赖原片、原模型或付费账户。"""

import hashlib
import io
import json
import sys
from types import SimpleNamespace

import pytest

from backend import job_state, main, project_archive, worker
from backend.core import subtitler
from backend.core.checkpoint import Checkpoint


def _job_with_bound_rows(tmp_path, monkeypatch, *, source_exists=True, translated=False):
    """用现有格式造有明确原文/译文绑定的两句旧任务，不使用真实用户目录。"""
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "JOBS", {})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _jid: False)
    monkeypatch.setattr(main.worker_manager, "wait_for_terminal_exit", lambda *_: True)
    monkeypatch.setattr("backend.model_manager.is_model_loadable", lambda _name: False)
    monkeypatch.setattr("backend.config_manager.load_config", lambda: {"apiKeys": []})
    started = []
    monkeypatch.setattr(
        main.worker_manager,
        "start",
        lambda jid, folder, source, config, **kw: started.append(
            (jid, folder, source, config, kw)
        ),
    )

    job = tmp_path / "p562job"
    job.mkdir()
    source = job / "clip.mp4"
    source.write_bytes(b"same isolated video")
    file_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if not source_exists:
        source.unlink()
    cfg = {"model": "large-v2", "outputMode": "srt", "savePath": str(tmp_path / "out")}
    rows = [
        {"id": 1, "start": 0.0, "end": 1.0, "text": "Hello.", "zh": "你好。"},
        {"id": 2, "start": 1.0, "end": 2.0, "text": "Goodbye.", "zh": "[翻译失败]"},
    ]
    if translated:
        rows[-1]["zh"] = "再见。"
    meta = {
        "status": "error", "run_id": "before-save", "run_kind": "accept_partial",
        "partial_resume_action": "accept", "file_hash": file_hash,
        "source_path": str(source), "config": cfg, "segment_count": 2,
        "success_count": 1, "failed_count": 1, "failed_keys": [[2, 1.0, 2.0]],
        "retry_count": 0, "output_ready": False,
    }
    if translated:
        meta.update(success_count=2, failed_count=0, failed_keys=[])
    (job / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    cache = job / "cache" / file_hash[:12]
    cache.mkdir(parents=True)
    (cache / "checkpoint.json").write_text(json.dumps({
        "stage": "translate", "input_hash": file_hash[:16], "meta": cfg,
    }), encoding="utf-8")
    (cache / "translated.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    if source_exists:
        (cache / "transcript.json").write_text(json.dumps({
            "version": 2, "receipt": {}, "segments": rows,
        }), encoding="utf-8")
    segments = [worker.Segment(r["id"], r["start"], r["end"], r["text"]) for r in rows]
    worker._write_translation_snapshot(
        cache / ".snapshot.json", {1: "你好。", 2: "再见。"} if translated else {1: "你好。"},
        refined_fingerprint=worker._segments_text_fingerprint(segments),
        name_state=worker._empty_translation_name_state(),
        source_bindings=[{"id": str(s.id), "text": s.text} for s in segments],
    )
    return job, started


def test_resume_export_without_original_model_starts_same_action(tmp_path, monkeypatch):
    _job, started = _job_with_bound_rows(tmp_path, monkeypatch)

    response = main.resume_job("p562job", {})

    assert isinstance(response, dict) and response.get("status") == "running", response
    assert len(started) == 1 and started[0][3].get("_accept_partial") is True


def test_resume_export_with_only_bound_sentences_needs_no_original_video(tmp_path, monkeypatch):
    _job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)

    response = main.resume_job("p562job", {})

    assert isinstance(response, dict) and response.get("status") == "running", response
    assert len(started) == 1


def test_formal_worker_saves_bound_sentences_without_source_or_model(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    response = main.resume_job("p562job", {})
    assert isinstance(response, dict) and response.get("status") == "running"
    _jid, _folder, source, config, run = started[0]
    config["video_path"] = source
    path = job / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", run["run_id"])
    monkeypatch.setattr(worker.sys, "argv", ["worker", str(path)])
    monkeypatch.setattr(worker, "_setup_file_log", lambda _jid: ("user", "debug"))
    output = io.StringIO()
    monkeypatch.setattr(worker, "_real_stdout", output)
    monkeypatch.setattr(worker, "_step_transcribe", lambda *_a, **_k: pytest.fail("纯保存不应识别"))
    old_stdout = sys.stdout
    try:
        worker.main()
    finally:
        sys.stdout = old_stdout

    events = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]
    assert events[-1]["type"] == "partial" and events[-1]["output_ready"] is True
    saved = (tmp_path / "out" / "clip.srt").read_text(encoding="utf-8")
    assert "你好。" in saved and "【未翻译】Goodbye." in saved
    project = json.loads((tmp_path / "projects/p562job.json").read_text(encoding="utf-8"))
    assert [(r["text"], r["translation"]) for r in project["sentences"]] == [
        ("Hello.", "你好。"), ("Goodbye.", None),
    ]


def _finish_started_worker(job, started, monkeypatch):
    _jid, _folder, source, config, run = started[-1]
    config["video_path"] = source
    config_path = job / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", run["run_id"])
    monkeypatch.setattr(worker.sys, "argv", ["worker", str(config_path)])
    monkeypatch.setattr(worker, "_setup_file_log", lambda _jid: ("user", "debug"))
    output = io.StringIO()
    monkeypatch.setattr(worker, "_real_stdout", output)
    old_stdout = sys.stdout
    try:
        worker.main()
    finally:
        sys.stdout = old_stdout
    messages = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]
    terminal = messages[-1]
    main._sync_job_from_worker_message("p562job", {**terminal, "run_id": run["run_id"]})
    return terminal


def _assert_checkpoint_rejects_changed_record_and_srt(job, meta):
    assert main._matching_checkpoint(job, meta, stage="done") is not None
    record_path = job / ".exports" / meta["export_id"] / "final.json"
    saved_record = record_path.read_text(encoding="utf-8")
    changed = json.loads(saved_record)
    changed["task_identity"] = "b" * 64
    record_path.write_text(json.dumps(changed), encoding="utf-8")
    assert main._matching_checkpoint(job, meta, stage="done") is None
    record_path.write_text(saved_record, encoding="utf-8")
    subtitle = job / ".exports" / meta["export_id"] / changed["srt_name"]
    saved_subtitle = subtitle.read_bytes()
    subtitle.write_bytes(saved_subtitle + b"changed")
    assert main._matching_checkpoint(job, meta, stage="done") is None
    subtitle.write_bytes(saved_subtitle)


def test_two_failed_saves_then_success_keep_one_export_identity(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    destination = tmp_path / "out"
    destination.write_text("not a directory")
    ids = []
    runs = []
    for _ in range(2):
        assert main.resume_job("p562job", {})["status"] == "running"
        meta = json.loads((job / "meta.json").read_text())
        ids.append(meta["export_id"])
        runs.append(meta["run_id"])
        assert _finish_started_worker(job, started, monkeypatch)["type"] == "error"
    destination.unlink()
    destination.mkdir()
    assert main.resume_job("p562job", {})["status"] == "running"
    meta = json.loads((job / "meta.json").read_text())
    ids.append(meta["export_id"])
    runs.append(meta["run_id"])
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"
    assert len(set(ids)) == 1 and len(set(runs)) == 3
    assert (destination / "clip.srt").is_file()
    assert job_state.build_public_task_state(main.JOBS["p562job"])["actions"]["resume_action"] is None


def test_chosen_new_save_directory_survives_another_failed_attempt(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    chosen = tmp_path / "new-output"
    chosen.write_text("not a directory")
    assert main.resume_job("p562job", {"savePath": str(chosen)})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "error"
    chosen.unlink()
    chosen.mkdir()

    assert main.resume_job("p562job", {})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"
    assert (chosen / "clip.srt").is_file()
    assert not (tmp_path / "out" / "clip.srt").exists()


def test_trusted_subtitle_can_be_saved_when_sentence_archive_is_missing(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    destination = tmp_path / "out"
    destination.write_text("not a directory")
    assert main.resume_job("p562job", {})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "error"
    meta = json.loads((job / "meta.json").read_text())
    record_path = job / ".exports" / meta["export_id"] / "final.json"
    record = json.loads(record_path.read_text())
    record.pop("rows")
    record_path.write_text(json.dumps(record), encoding="utf-8")
    destination.unlink()
    destination.mkdir()

    assert main.resume_job("p562job", {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)

    assert (destination / "clip.srt").is_file()
    assert terminal["type"] == "error" and "任务记录未能更新" in terminal["message"]
    assert not terminal.get("resume_action")
    assert not main.get_job(job.name)["state"]["actions"]["can_resume"]
    assert "字幕" in terminal["message"] and "已保存" in terminal["message"]
    assert not (tmp_path / "projects/p562job.json").exists()


def test_changed_subtitle_file_is_not_delivered_as_the_original(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    destination = tmp_path / "out"
    destination.write_text("not a directory")
    assert main.resume_job("p562job", {})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "error"
    meta = json.loads((job / "meta.json").read_text())
    srt = job / ".exports" / meta["export_id"] / "clip.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n别的内容\n", encoding="utf-8")
    destination.unlink()
    destination.mkdir()

    before = len(started)
    response = main.resume_job("p562job", {})
    assert response.status_code == 409 and "不一致" in json.loads(response.body)["error"]
    assert len(started) == before
    assert not (destination / "clip.srt").exists()


def test_save_again_reuses_trusted_subtitle_without_changing_it(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    assert main.resume_job("p562job", {})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"
    output = tmp_path / "out" / "clip.srt"
    original = output.read_bytes()

    assert main.partial_action("p562job", {"action": "accept"})["ok"] is True
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"

    assert output.read_bytes() == original
    assert sorted(p.name for p in output.parent.iterdir()) == ["clip.srt"]


def test_existing_matching_project_is_not_overwritten_when_only_srt_remains(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    destination = tmp_path / "out"
    destination.write_text("not a directory")
    assert main.resume_job("p562job", {})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "error"
    meta = json.loads((job / "meta.json").read_text())
    record_path = job / ".exports" / meta["export_id"] / "final.json"
    record = json.loads(record_path.read_text())
    record.pop("rows")
    archive = tmp_path / "projects/p562job.json"
    archive.parent.mkdir()
    archive.write_text(json.dumps({
        "version": 1, "project_id": "p562job", "run_id": record["origin_run_id"],
        "source_sha256": record["source_sha256"], "sentences": [{"text": "known"}],
    }), encoding="utf-8")
    original_archive = archive.read_bytes()
    record_path.write_text(json.dumps(record), encoding="utf-8")
    destination.unlink()
    destination.mkdir()

    assert main.resume_job("p562job", {})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"

    assert (destination / "clip.srt").is_file()
    assert archive.read_bytes() == original_archive


def test_user_switches_from_saving_to_retry_without_reusing_old_export(tmp_path, monkeypatch):
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(status="partial", resume_action="save", export_id="a" * 32,
                actual_output_mode="srt")
    path.write_text(json.dumps(meta), encoding="utf-8")

    assert main.partial_action("p562job", {"action": "retry"})["ok"] is True

    updated = json.loads(path.read_text())
    state = job_state.build_public_task_state(main.JOBS["p562job"])
    assert updated.get("export_id") is None
    assert updated.get("resume_action") is None
    assert updated.get("actual_output_mode") is None
    assert state["actions"]["resume_action"] == "retry"


def test_interrupted_after_subtitle_can_resume_save_without_source_or_model(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False, translated=True)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.pop("partial_resume_action")
    meta.update(status="interrupted", run_kind="normal", stage="subtitle")
    path.write_text(json.dumps(meta), encoding="utf-8")

    response = main.resume_job("p562job", {})

    assert isinstance(response, dict) and response.get("status") == "running"
    assert len(started) == 1 and started[0][3].get("_export_only") is True


def test_reopen_finds_snapshot_written_before_worker_crashed(tmp_path, monkeypatch):
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(status="running", run_id="a" * 32, run_kind="normal", stage="validate")
    meta.pop("partial_resume_action")
    path.write_text(json.dumps(meta), encoding="utf-8")
    srt = job / "clip.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
    segment = worker.Segment(1, 0.0, 1.0, "Hello.")
    segment.zh = "你好"
    worker._remember_export_material(job, meta["run_id"], meta["file_hash"], [segment], srt_path=srt)

    main._scan_jobs_into_index()

    saved = json.loads(path.read_text())
    listed = main.get_active_jobs()["jobs"]
    assert saved["status"] == "interrupted" and saved["export_id"] == meta["run_id"]
    assert len(listed) == 1 and listed[0]["state"]["actions"]["resume_action"] == "save"


def test_all_translated_delivery_failure_exposes_same_result_for_saving(tmp_path, monkeypatch):
    from test.test_p367_worker_terminal_flow import _run_worker

    monkeypatch.setattr(worker, "resolve_delivery_flags", lambda *_: ("srt", False, False))
    events, _calls, _checkpoint = _run_worker(
        monkeypatch, tmp_path, all_success=True, terminal_failure="delivery"
    )

    error = events[-1]
    assert error["type"] == "error" and error.get("resume_action") == "save"
    assert error.get("export_id")
    record = tmp_path / "job" / ".exports" / error["export_id"] / "final.json"
    assert json.loads(record.read_text(encoding="utf-8"))["srt_sha256"]


def test_old_all_translated_delivery_failure_is_found_as_pure_export(tmp_path, monkeypatch):
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch, translated=True)
    meta_path = job / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("partial_resume_action")
    meta.update(run_kind="normal", stage="validate", failed_count=0, failed_keys=[],
                success_count=2, error="保存成品到目标文件夹失败，成品仍在任务里，请稍后重试。")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    main._scan_jobs_into_index()

    listed = main.get_active_jobs()["jobs"]
    assert len(listed) == 1
    assert listed[0]["state"]["actions"]["resume_action"] == "save"


def test_sentence_layout_notice_survives_public_state_projection():
    state = job_state.build_public_task_state({
        "id": "p562", "status": "partial", "run_id": "new", "result_run_id": "new",
        "result_srt": "relative.srt", "output_ready": True, "export_layout_notice": True,
    })

    assert state["result"]["quality"]["export_layout_notice"] is True


def test_startup_restores_sentence_layout_notice_after_partial_was_accepted():
    from test.test_p367_frontend_runtime import _function_source, _run_node

    script = "\n".join([
        """
let restored=[];const readActiveJobIds=()=>[];const writeActiveJobIds=ids=>{restored=ids};
const isPartialIgnored=()=>true;const taskStateView=(state)=>({export_layout_notice:state.result.quality.export_layout_notice});
const reconnectJobs=()=>{};const fetchWithTimeout=async()=>({ok:true,json:async()=>({jobs:[{state:{job_id:'same',status:'partial',result:{quality:{export_layout_notice:true}}}}]})});
""",
        _function_source("restoreActiveJobsAtStartup"),
        "restoreActiveJobsAtStartup().then(()=>console.log(JSON.stringify(restored)))",
    ])

    assert _run_node(script) == ["same"]


def test_project_archive_does_not_change_unknown_uncertainty_into_false(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    rows = [
        SimpleNamespace(id=1, start=0.0, end=1.0, text="Hello.", zh="你好。", uncertain=None),
        SimpleNamespace(id=2, start=1.0, end=2.0, text="World.", zh="世界。", uncertain=True),
        SimpleNamespace(id=3, start=2.0, end=3.0, text="OK.", zh="好的。", uncertain=False),
    ]

    assert project_archive.save_project("p562job", "r1", "a" * 64, rows, lambda: True)

    saved = json.loads((tmp_path / "projects/p562job.json").read_text(encoding="utf-8"))
    assert [row["uncertain"] for row in saved["sentences"]] == [None, True, False]


def test_completed_export_checkpoint_preserves_known_input_identity_without_video(tmp_path):
    checkpoint = Checkpoint(str(tmp_path / "checkpoint.json"), str(tmp_path / "missing.mp4"), input_hash="a" * 64)

    checkpoint.save("done", meta={}, run_id="saved", output_mode="srt")

    saved = json.loads((tmp_path / "checkpoint.json").read_text(encoding="utf-8"))
    assert saved["input_hash"] == "a" * 16


def test_audio_task_with_confirmed_srt_can_be_accepted_without_source(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(status="partial", actual_output_mode="srt")
    meta["config"]["outputMode"] = "burn"
    meta.pop("partial_resume_action")
    path.write_text(json.dumps(meta), encoding="utf-8")
    checkpoint = next(job.glob("cache/*/checkpoint.json"))
    saved_checkpoint = json.loads(checkpoint.read_text())
    saved_checkpoint["meta"]["outputMode"] = "burn"
    checkpoint.write_text(json.dumps(saved_checkpoint), encoding="utf-8")

    response = main.partial_action("p562job", {"action": "accept"})

    assert isinstance(response, dict) and response.get("ok") is True
    assert len(started) == 1 and started[0][3].get("_export_only") is True


@pytest.mark.parametrize("output_mode,error", [
    ("srt", "语音识别失败"),
    ("burn", "保存成品到目标文件夹失败，成品仍在任务里，请稍后重试。"),
])
def test_real_recognition_and_video_burn_keep_the_model_requirement(tmp_path, monkeypatch, output_mode, error):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.pop("partial_resume_action")
    meta["config"]["outputMode"] = output_mode
    meta["error"] = error
    path.write_text(json.dumps(meta), encoding="utf-8")
    checkpoint = next(job.glob("cache/*/checkpoint.json"))
    ck = json.loads(checkpoint.read_text())
    ck["meta"]["outputMode"] = output_mode
    checkpoint.write_text(json.dumps(ck), encoding="utf-8")

    response = main.resume_job("p562job", {})

    assert response["status"] == "model_missing" and not started


def test_changed_successful_translation_is_not_paired_with_old_source(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    translated = next(job.glob("cache/*/translated.json"))
    rows = json.loads(translated.read_text())
    rows[0]["zh"] = "不属于这一轮的译文。"
    translated.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    assert main.resume_job("p562job", {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)

    assert terminal["type"] == "error" and "不一致" in terminal["message"]
    assert not (tmp_path / "out" / "clip.srt").exists()


def test_chosen_export_folder_is_the_folder_revealed_to_the_user(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    original_parent = tmp_path / "original"
    original_parent.mkdir()
    source = {
        "source_path": str(original_parent / "missing.mp4"),
        "config": {"outputMode": "srt", "savePath": str(tmp_path / "old")},
        "export_save_path": str(chosen), "actual_output_mode": "srt",
    }

    target = main._saved_output_target(source, {"result_srt": str(job / "clip.srt")}, job)

    assert target == chosen


def test_stale_worker_cannot_replace_another_exports_record(tmp_path):
    job = tmp_path / "p562job"
    job.mkdir()
    (job / "meta.json").write_text(json.dumps({"run_id": "current", "export_id": "b" * 32}))

    with pytest.raises(worker.FinalExportError):
        worker._save_export_record(job, "old", "a" * 32, {"example": "old"})

    assert not (job / ".exports" / ("a" * 32) / "final.json").exists()


def test_first_accept_start_failure_keeps_previous_final_material(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    meta_path = job / "meta.json"
    meta = json.loads(meta_path.read_text())
    source_hash, cache, segments = worker._legacy_export_material(job, meta)
    old_id = "a" * 32
    record = {
        "version": 1, "job_id": job.name, "export_id": old_id,
        "source_sha256": source_hash, "task_identity": meta["file_hash"],
        "output_mode": "srt", "rows": worker._export_rows(segments),
        "has_original_groups": False, "layout_notice": True,
    }
    worker._save_export_record(job, meta["run_id"], old_id, record, pending=True)
    for item in cache.iterdir():
        if item.is_file():
            item.unlink()
    meta.update(status="partial", export_id=old_id)
    meta.pop("partial_resume_action")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(main.worker_manager, "start", lambda *_a, **_k: (_ for _ in ()).throw(OSError("受控启动失败")))

    assert main.partial_action("p562job", {"action": "accept"}).status_code == 500
    monkeypatch.setattr(main.worker_manager, "start", lambda jid, folder, source, cfg, **kw: started.append((jid, folder, source, cfg, kw)))
    assert main.resume_job("p562job", {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)

    assert terminal["type"] == "partial" and terminal["output_ready"] is True
    assert (tmp_path / "out" / "clip.srt").is_file()


def test_saving_keeps_translation_and_transcription_warnings(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    meta_path = job / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["translation_summary"] = {
        "name_mismatch": True, "ai_unused": [{"step": "refine", "reason": "format"}],
        "api_success_count": 1, "api_total_count": 2,
    }
    meta["transcription_shortfall"] = {"message": "部分音频未能识别", "severity": "warning"}
    meta["sound_reference"] = {"status": "unavailable", "reason_code": "unknown"}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    assert main.resume_job("p562job", {})["status"] == "running"
    _finish_started_worker(job, started, monkeypatch)

    state = main.get_job("p562job")["state"]
    quality = state["result"]["quality"]
    assert quality["translation_summary"]["name_mismatch"] is True
    assert quality["translation_summary"]["ai_unused"]
    assert quality["transcription_shortfall"]["message"] == "部分音频未能识别"
    assert quality["sound_reference"]["status"] == "unavailable"
    checkpoint = json.loads(next(job.glob("cache/*/checkpoint.json")).read_text())
    assert checkpoint["translation_warnings"]["name_mismatch"] is True
    assert checkpoint["ai_unused"]
    recovered = main._recover_completed_checkpoint(job, json.loads(meta_path.read_text()))
    assert recovered["translation_summary"]["name_mismatch"] is True
    assert recovered["translation_summary"]["ai_unused"]
    assert recovered["sound_reference"]["status"] == "unavailable"


def test_explicit_old_save_directory_wins_over_external_source_parent(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    meta_path = job / "meta.json"
    meta = json.loads(meta_path.read_text())
    external = tmp_path / "source-folder"
    external.mkdir()
    meta["source_path"] = str(external / "clip.mp4")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    old_target = tmp_path / "out"
    old_target.mkdir()

    assert main.resume_job("p562job", {"savePath": str(old_target)})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"

    assert (old_target / "clip.srt").is_file()
    assert not (external / "clip.srt").exists()


def test_first_accept_respects_explicit_old_save_directory(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    external = tmp_path / "source-folder"
    external.mkdir()
    meta.update(status="partial", source_path=str(external / "clip.mp4"))
    meta.pop("partial_resume_action")
    path.write_text(json.dumps(meta), encoding="utf-8")
    target = tmp_path / "out"
    target.mkdir()

    assert main.partial_action("p562job", {"action": "accept", "savePath": str(target)})["ok"]
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"

    assert (target / "clip.srt").is_file()
    assert not (external / "clip.srt").exists()


@pytest.mark.parametrize("problem", ["symlink", "permission"])
def test_unsafe_or_unwritable_export_has_visible_error(tmp_path, monkeypatch, problem):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "untouched"
    sentinel.write_text("keep", encoding="utf-8")
    if problem == "symlink":
        (job / ".exports").symlink_to(outside, target_is_directory=True)
    else:
        monkeypatch.setattr(worker, "_final_export_dir", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("private path")))

    assert main.resume_job("p562job", {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)

    assert terminal["type"] == "error" and terminal["message"]
    assert "private path" not in terminal["message"]
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (tmp_path / "out" / "clip.srt").exists()


def test_sentence_layout_notice_survives_lost_terminal_message(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    assert main.resume_job("p562job", {})["status"] == "running"
    # 工人已经写好完成凭据，但父进程还未收到终态消息。
    monkeypatch.setattr(main, "_sync_job_from_worker_message", lambda *_a, **_k: None)
    assert _finish_started_worker(job, started, monkeypatch)["export_layout_notice"] is True

    meta = json.loads((job / "meta.json").read_text())
    assert main._reconcile_job_status_on_disk(job, meta) == "partial"

    assert meta["export_layout_notice"] is True
    assert job_state.build_public_task_state(meta)["result"]["quality"]["export_layout_notice"] is True


def test_partial_export_recovers_after_terminal_loss_without_old_translation_cache(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    source_hash, cache, segments = worker._legacy_export_material(job, meta)
    export_id = "a" * 32
    record = {
        "version": 1, "job_id": job.name, "export_id": export_id,
        "source_sha256": source_hash, "task_identity": meta["file_hash"],
        "output_mode": "srt", "rows": worker._export_rows(segments),
        "has_original_groups": False, "layout_notice": True,
    }
    worker._save_export_record(job, meta["run_id"], export_id, record, pending=True)
    (cache / "translated.json").unlink()
    (cache / ".snapshot.json").unlink()
    meta.update(export_id=export_id, primary_failure_kind="insufficient_balance",
                failure_kind_counts={"insufficient_balance": 1})
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert main.resume_job("p562job", {})["status"] == "running"
    monkeypatch.setattr(main, "_sync_job_from_worker_message", lambda *_a, **_k: None)
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"

    meta = json.loads(path.read_text())
    _assert_checkpoint_rejects_changed_record_and_srt(job, meta)
    assert main._reconcile_job_status_on_disk(job, meta) == "partial"
    state = job_state.build_public_task_state(meta)
    assert meta["failed_count"] == 1 and meta["primary_failure_kind"] == "insufficient_balance"
    assert state["actions"]["can_retry"] is True


def test_empty_translation_in_final_record_remains_untranslated(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    source_hash, _cache, segments = worker._legacy_export_material(job, meta)
    rows = worker._export_rows(segments)
    rows[1]["zh"] = " "
    export_id = "a" * 32
    worker._save_export_record(job, meta["run_id"], export_id, {
        "version": 1, "job_id": job.name, "export_id": export_id,
        "source_sha256": source_hash, "task_identity": meta["file_hash"],
        "output_mode": "srt", "rows": rows,
        "has_original_groups": False, "layout_notice": True,
    }, pending=True)
    meta["export_id"] = export_id
    path.write_text(json.dumps(meta), encoding="utf-8")

    assert main.resume_job("p562job", {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)

    assert terminal["type"] == "partial" and terminal["failed_count"] == 1
    assert "【未翻译】Goodbye." in (tmp_path / "out" / "clip.srt").read_text(encoding="utf-8")


@pytest.mark.parametrize("source_exists", [True, False])
def test_link_export_completion_recovers_with_or_without_downloaded_source(tmp_path, monkeypatch, source_exists):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=source_exists)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    source_hash, cache, segments = worker._legacy_export_material(job, meta)
    url = "https://example.invalid/isolated-video"
    task_identity = hashlib.sha256(url.encode()).hexdigest()
    meta["config"]["source_url"] = url
    meta["file_hash"] = task_identity
    meta["export_id"] = "a" * 32
    worker._save_export_record(job, meta["run_id"], meta["export_id"], {
        "version": 1, "job_id": job.name, "export_id": meta["export_id"],
        "source_sha256": source_hash, "task_identity": task_identity,
        "output_mode": "srt", "rows": worker._export_rows(segments),
        "has_original_groups": False, "layout_notice": True,
    }, pending=True)
    (cache / "translated.json").unlink()
    (cache / ".snapshot.json").unlink()
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert main.resume_job("p562job", {})["status"] == "running"
    monkeypatch.setattr(main, "_sync_job_from_worker_message", lambda *_a, **_k: None)
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"

    meta = json.loads(path.read_text())
    _assert_checkpoint_rejects_changed_record_and_srt(job, meta)
    assert main._reconcile_job_status_on_disk(job, meta) == "partial"
    assert meta["output_ready"] is True and meta["failed_count"] == 1
    assert meta["export_layout_notice"] is True


def test_saved_record_without_words_uses_sentence_times_and_shows_notice(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    source_hash, _cache, segments = worker._legacy_export_material(job, meta)
    rows = worker._export_rows(segments)
    rows[0].update(start=0.0, end=8.3, words=[])
    rows[1].update(start=8.4, end=9.2, words=[])
    export_id = "a" * 32
    worker._save_export_record(job, meta["run_id"], export_id, {
        "version": 1, "job_id": job.name, "export_id": export_id,
        "source_sha256": source_hash, "task_identity": meta["file_hash"],
        "output_mode": "srt", "rows": rows,
        "has_original_groups": True, "layout_notice": False,
    }, pending=True)
    meta.update(export_id=export_id, failed_keys=[[2, 8.4, 9.2]])
    path.write_text(json.dumps(meta), encoding="utf-8")

    assert main.resume_job("p562job", {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)

    assert terminal["type"] == "partial" and terminal["export_layout_notice"] is True
    saved = (tmp_path / "out" / "clip.srt").read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:08,300" in saved
    assert "00:00:08,400 --> 00:00:09,200" in saved


def test_saved_record_with_partially_missing_words_uses_sentence_times(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    source_hash, _cache, segments = worker._legacy_export_material(job, meta)
    segments[0].end = 8.3
    segments[0].words = [{"word": "Hello", "start": 0.0, "end": 3.0},
                         {"word": "again", "start": 3.1, "end": 8.3}]
    segments[1].start, segments[1].end = 8.4, 9.2
    segments[1].words = [{"word": "Goodbye", "start": 8.4, "end": 9.2}]
    export_id = worker._remember_export_material(job, meta["run_id"], source_hash, segments)
    record_path = job / ".exports" / export_id / "final.json"
    record = json.loads(record_path.read_text())
    record["rows"][0]["words"] = record["rows"][0]["words"][:1]
    record_path.write_text(json.dumps(record), encoding="utf-8")
    meta.update(export_id=export_id, failed_keys=[[2, 8.4, 9.2]])
    path.write_text(json.dumps(meta), encoding="utf-8")

    assert main.resume_job("p562job", {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)

    assert terminal["type"] == "partial" and terminal["export_layout_notice"] is True
    saved = (tmp_path / "out" / "clip.srt").read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:08,300" in saved
    assert "00:00:08,400 --> 00:00:09,200" in saved


@pytest.mark.parametrize("first_accept", [True, False])
def test_saving_keeps_known_reason_for_the_same_failed_sentences(tmp_path, monkeypatch, first_accept):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(primary_failure_kind="insufficient_balance",
                failure_kind_counts={"insufficient_balance": 1}, recovered_count=2)
    if first_accept:
        meta["status"] = "partial"
        meta.pop("partial_resume_action")
    path.write_text(json.dumps(meta), encoding="utf-8")

    if first_accept:
        assert main.partial_action("p562job", {"action": "accept"})["ok"]
    else:
        assert main.resume_job("p562job", {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)

    assert terminal["primary_failure_kind"] == "insufficient_balance"
    assert terminal["failure_kind_counts"] == {"insufficient_balance": 1}
    assert terminal["recovered_count"] == 2
    persisted = json.loads(path.read_text())
    assert persisted["primary_failure_kind"] == "insufficient_balance"
    assert main.get_job("p562job")["details"]["primary_failure_kind"] == "insufficient_balance"


def test_legacy_relayout_that_differs_from_old_srt_is_disclosed(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    old = job / "clip.srt"
    old.write_text("1\n00:00:00,000 --> 00:00:00,800\n不同的旧排版\n", encoding="utf-8")
    monkeypatch.setattr(worker, "_legacy_export_groups", lambda _cache, _hash, rows: rows)

    assert main.resume_job("p562job", {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)

    assert terminal["type"] == "partial"
    assert terminal.get("export_layout_notice") is True
    saved = (tmp_path / "out" / "clip.srt").read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:01,000" in saved


def test_sentence_only_export_keeps_real_long_sentence_times_and_text(tmp_path):
    rows = [
        SimpleNamespace(start=0.0, end=8.3, text="First.", zh="第一句。"),
        SimpleNamespace(start=8.4, end=9.2, text="Untranslated.", zh="[翻译失败]"),
    ]
    output = tmp_path / "result.srt"

    subtitler.build_sentence_srt(rows, str(output))

    assert output.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:08,300\n第一句。\n\n"
        "2\n00:00:08,400 --> 00:00:09,200\n【未翻译】Untranslated.\n"
    )


@pytest.mark.parametrize("times", [(-1, 1, 1, 2), (0, 1, 0.9999, 2), (0, 0.0001, 1, 2)])
def test_sentence_only_export_rejects_invalid_times_without_creating_file(tmp_path, times):
    rows = [
        SimpleNamespace(start=times[0], end=times[1], text="A", zh="甲"),
        SimpleNamespace(start=times[2], end=times[3], text="B", zh="乙"),
    ]
    output = tmp_path / "result.srt"

    with pytest.raises(ValueError):
        subtitler.build_sentence_srt(rows, str(output))

    assert not output.exists()
