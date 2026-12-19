"""P564/P566：补翻完成后的继续保存及项目档失败后的重复文件。"""

import json
import sys
import threading
from pathlib import Path

import pytest

from backend import job_state, main, worker
from test.test_p367_worker_terminal_flow import _run_worker
from test.test_p562_export import _finish_started_worker, _job_with_bound_rows


def _current_export(job, *, status="running", action="retry"):
    path = job / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    run_id = "a" * 32
    meta.update(status=status, run_id=run_id, run_kind="partial_retry",
                stage="validate", partial_resume_action=action,
                resume_action=None, actual_output_mode="srt")
    path.write_text(json.dumps(meta), encoding="utf-8")
    srt = job / "clip.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n本轮成品\n", encoding="utf-8")
    segments = [worker.Segment(1, 0.0, 1.0, "Hello."),
                worker.Segment(2, 1.0, 2.0, "Goodbye.")]
    segments[0].zh = "你好。"
    segments[1].zh = "再见。"
    assert worker._remember_export_material(job, run_id, meta["file_hash"], segments, srt_path=srt) == run_id
    return path, meta, srt.read_bytes()


def test_retry_worker_save_error_is_one_action_on_disk_memory_index_and_live_message(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "resolve_delivery_flags", lambda *_: ("srt", False, False))
    previous_stdout = sys.stdout
    try:
        messages, calls, _ = _run_worker(monkeypatch, tmp_path, retry=True, all_success=True,
                                          terminal_failure="delivery")
    finally:
        sys.stdout = previous_stdout
    terminal = messages[-1]
    assert calls["subtitle"] == 1 and terminal["type"] == "error"
    assert terminal["resume_action"] == "save" and terminal["export_id"]
    meta_path = tmp_path / "job/meta.json"
    meta = json.loads(meta_path.read_text())
    meta.update(id="job", status="running", run_kind="partial_retry",
                partial_resume_action="retry", config={"outputMode": "srt"})
    meta_path.write_text(json.dumps(meta))
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "JOBS", {"job": dict(meta)})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {"key": {**meta, "job_id": "job"}})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {"job": "key"})

    live = main._sync_job_from_worker_message("job", {**terminal, "run_id": meta["run_id"]})

    disk = json.loads(meta_path.read_text())
    for state in (live, job_state.build_public_task_state(disk),
                  job_state.build_public_task_state(main.JOBS["job"]),
                  job_state.build_public_task_state(main.GLOBAL_HASH_INDEX["key"])):
        assert state["actions"]["resume_action"] == "save"
    assert disk.get("partial_resume_action") != "retry"


def test_old_retry_plus_save_actually_saves_without_model_or_account(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path, meta, expected = _current_export(job)
    meta.update(status="error", resume_action="save", export_id=meta["run_id"],
                error="保存成品到目标文件夹失败，成品仍在任务里，请稍后重试。")
    path.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr("backend.config_manager.load_config", lambda: pytest.fail("纯保存不应读取账号"))
    monkeypatch.setattr(worker, "_step_translate", lambda *_a, **_k: pytest.fail("纯保存不应重新翻译"))

    assert main.get_job("p562job")["state"]["actions"]["resume_action"] == "save"
    assert main.resume_job("p562job", {})["status"] == "running"
    cfg = started[-1][3]
    assert cfg.get("_export_only") is True and not cfg.get("_partial_retry")
    terminal = _finish_started_worker(job, started, monkeypatch)
    assert terminal["type"] == "done"
    assert (tmp_path / "out/clip.srt").read_bytes() == expected


def test_interrupted_retry_without_current_output_starts_retry_not_export(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch)
    monkeypatch.setattr("backend.model_manager.is_model_loadable", lambda _model: True)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(status="interrupted", run_id="a" * 32, run_kind="partial_retry",
                stage="subtitle", partial_resume_action="retry", resume_action=None)
    path.write_text(json.dumps(meta), encoding="utf-8")

    assert main.get_job("p562job")["state"]["actions"]["resume_action"] == "retry"
    assert main.resume_job("p562job", {})["status"] == "running"
    config = started[-1][3]
    assert config.get("_partial_retry") is True and not config.get("_export_only")
    def reached_retry(_config):
        raise RuntimeError("已进入工人的普通补翻入口")
    monkeypatch.setattr(worker, "_api_keys_for_run", reached_retry)
    with pytest.raises(RuntimeError, match="已进入工人的普通补翻入口"):
        _finish_started_worker(job, started, monkeypatch)


def test_interrupted_retry_with_current_output_recovers_save_everywhere(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path, meta, expected = _current_export(job)
    monkeypatch.setattr(main, "JOBS", {"p562job": {**meta, "id": "p562job"}})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {"key": {**meta, "job_id": "p562job"}})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {"p562job": "key"})

    state = main.get_job("p562job")["state"]
    saved = json.loads(path.read_text())
    assert state["status"] == "interrupted"
    assert state["actions"]["resume_action"] == "save"
    assert saved["export_id"] == meta["run_id"] and saved.get("partial_resume_action") != "retry"
    assert job_state.build_public_task_state(main.JOBS["p562job"])["actions"]["resume_action"] == "save"
    assert job_state.build_public_task_state(main.GLOBAL_HASH_INDEX["key"])["actions"]["resume_action"] == "save"
    assert main.resume_job("p562job", {})["status"] == "running"
    assert started[-1][3].get("_export_only") is True
    assert not started[-1][3].get("_partial_retry")
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "done"
    assert (tmp_path / "out/clip.srt").read_bytes() == expected


def test_recovery_write_failure_does_not_publish_new_save_action(tmp_path, monkeypatch):
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _expected = _current_export(job)
    monkeypatch.setattr(main, "JOBS", {"p562job": {**meta, "id": "p562job"}})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {"key": {**meta, "job_id": "p562job"}})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {"p562job": "key"})
    monkeypatch.setattr(main, "_write_json_atomic", lambda *_: (_ for _ in ()).throw(OSError("受控写盘失败")))

    state = main.get_job("p562job")["state"]

    assert state["actions"]["resume_action"] == "retry"
    assert json.loads(path.read_text()).get("resume_action") is None
    assert main.JOBS["p562job"].get("resume_action") is None
    assert main.GLOBAL_HASH_INDEX["key"].get("resume_action") is None


def test_explicit_status_recheck_reports_write_failure(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _expected = _current_export(job)
    main.JOBS["p562job"] = {**meta, "id": "p562job"}
    monkeypatch.setattr(main, "_write_json_atomic", lambda *_: (_ for _ in ()).throw(OSError("受控写盘失败")))

    response = TestClient(main.app).get("/api/jobs/p562job?require_fresh=true")

    assert response.status_code == 500
    assert "保存任务状态失败" in response.json()["error"]
    assert json.loads(path.read_text())["status"] == "running"


def test_explicit_status_recheck_waits_for_failed_worker_to_exit(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    _path, meta, _expected = _current_export(job)
    main.JOBS["p562job"] = {**meta, "id": "p562job"}
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _job_id: True)
    monkeypatch.setattr(main, "_persist_job_status", lambda *_a, **_kw: False)
    main._sync_job_from_worker_message("p562job", {
        "type": "error", "run_id": meta["run_id"], "resume_action": "save",
        "message": "保存成品失败", "export_id": meta["run_id"],
    })

    response = TestClient(main.app).get("/api/jobs/p562job?require_fresh=true")

    assert response.status_code == 409
    assert "退出" in response.json()["error"]


@pytest.mark.parametrize("entry", ["query", "listing"])
def test_stale_card_is_refreshed_after_recovery_write_becomes_available(tmp_path, monkeypatch, entry):
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _expected = _current_export(job)
    main.JOBS["p562job"] = {**meta, "id": "p562job"}
    main.GLOBAL_HASH_INDEX["key"] = {**meta, "job_id": "p562job"}
    main.JOB_ID_TO_HASH["p562job"] = "key"
    original_write = main._write_json_atomic
    monkeypatch.setattr(main, "_write_json_atomic", lambda *_: (_ for _ in ()).throw(OSError("受控写盘失败")))
    main.get_job("p562job")
    assert json.loads(path.read_text())["status"] == "running"
    monkeypatch.setattr(main, "_write_json_atomic", original_write)

    if entry == "query":
        state = main.get_job("p562job")["state"]
    else:
        jobs = main.get_active_jobs()["jobs"]
        assert len(jobs) == 1
        state = jobs[0]["state"]
    assert state["status"] == "interrupted" and state["actions"]["resume_action"] == "save"
    assert json.loads(path.read_text())["resume_action"] == "save"
    assert job_state.build_public_task_state(main.GLOBAL_HASH_INDEX["key"])["actions"]["resume_action"] == "save"


def test_reopened_stale_card_without_memory_refreshes_before_model_gate(tmp_path, monkeypatch):
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _expected = _current_export(job, status="interrupted")
    main.GLOBAL_HASH_INDEX["key"] = {**meta, "job_id": "p562job"}
    main.JOB_ID_TO_HASH["p562job"] = "key"

    state = main.get_job("p562job")["state"]

    assert state["actions"]["resume_action"] == "save"
    assert json.loads(path.read_text())["resume_action"] == "save"
    assert job_state.build_public_task_state(main.GLOBAL_HASH_INDEX["key"])["actions"]["resume_action"] == "save"


def test_redrag_refreshes_stale_retry_to_confirmed_same_round_save(tmp_path, monkeypatch):
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch)
    path, meta, _expected = _current_export(job, status="interrupted")
    entry = {**meta, "job_id": "p562job"}
    main.JOBS["p562job"] = {**meta, "id": "p562job"}
    main.GLOBAL_HASH_INDEX["key"] = entry
    main.JOB_ID_TO_HASH["p562job"] = "key"

    result = main._handle_existing_job(entry, None, job / "clip.mp4", meta["config"])

    assert result["state"]["actions"]["resume_action"] == "save"
    assert json.loads(path.read_text())["resume_action"] == "save"


@pytest.mark.parametrize("entry", ["query", "exit", "startup"])
def test_recovery_can_resume_same_card_after_disk_write_is_restored(tmp_path, monkeypatch, entry):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path, meta, expected = _current_export(job, status="interrupted" if entry == "startup" else "running")
    monkeypatch.setattr(main, "JOBS", {"p562job": {**meta, "id": "p562job"}})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {"key": {**meta, "job_id": "p562job"}})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {"p562job": "key"})
    original_write = main._write_json_atomic
    monkeypatch.setattr(main, "_write_json_atomic", lambda *_: (_ for _ in ()).throw(OSError("受控写盘失败")))
    if entry == "query":
        main.get_job("p562job")
    elif entry == "exit":
        main._sync_job_from_worker_exit("p562job", meta["run_id"], None, 1, None)
    else:
        main.JOBS.clear()
        main._scan_jobs_into_index()
    assert json.loads(path.read_text())["status"] == ("interrupted" if entry == "startup" else "running")
    monkeypatch.setattr(main, "_write_json_atomic", original_write)

    response = main.resume_job("p562job", {})

    assert isinstance(response, dict) and response.get("status") == "running"
    assert started[-1][3].get("_export_only") and not started[-1][3].get("_partial_retry")
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "done"
    assert (tmp_path / "out/clip.srt").read_bytes() == expected


def test_transient_recovery_write_failure_does_not_start_old_retry(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch)
    path, meta, _expected = _current_export(job, status="interrupted")
    monkeypatch.setattr("backend.model_manager.is_model_loadable", lambda _model: True)
    original_write = main._write_json_atomic
    calls = []
    def fail_once(path_arg, payload):
        calls.append(path_arg)
        if len(calls) == 1:
            raise OSError("受控瞬时写盘失败")
        return original_write(path_arg, payload)
    monkeypatch.setattr(main, "_write_json_atomic", fail_once)

    result = main.resume_job("p562job", {})

    assert getattr(result, "status_code", None) == 500
    assert started == [] and json.loads(path.read_text())["partial_resume_action"] == "retry"
    assert main.resume_job("p562job", {})["status"] == "running"
    assert started[-1][3].get("_export_only") and not started[-1][3].get("_partial_retry")


@pytest.mark.parametrize("status", ["done", "partial"])
def test_resume_displays_already_completed_current_round_without_starting_worker(tmp_path, monkeypatch, status):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    _path, meta, _expected = _current_export(job)
    checkpoint_path = next((job / "cache").glob("*/checkpoint.json"))
    checkpoint = json.loads(checkpoint_path.read_text())
    checkpoint.update(stage="done", run_id=meta["run_id"], result_srt=str(job / "clip.srt"), output_mode="srt")
    if status == "partial":
        checkpoint["partial_result"] = {"segment_count": 2, "success_count": 1, "failed_count": 1,
                                        "failed_keys": [[2, 1.0, 2.0]]}
    else:
        checkpoint["sentence_result"] = {"segment_count": 2, "success_count": 2,
                                         "failed_count": 0, "failed_keys": []}
        translated_path = checkpoint_path.parent / "translated.json"
        rows = json.loads(translated_path.read_text())
        rows[-1]["zh"] = "再见。"
        translated_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    main.JOBS["p562job"] = {**meta, "id": "p562job", "status": "interrupted"}
    main.GLOBAL_HASH_INDEX["key"] = {**meta, "job_id": "p562job", "status": "interrupted"}
    from test import record_test_delivery
    record_test_delivery(job, meta["run_id"], job / "clip.srt")
    main.JOB_ID_TO_HASH["p562job"] = "key"

    result = main.resume_job("p562job", {})

    assert isinstance(result, dict) and result["state"]["status"] == status
    assert main.JOBS["p562job"]["status"] == status
    assert main.GLOBAL_HASH_INDEX["key"]["status"] == status
    assert started == []


def test_query_and_resume_cannot_write_an_older_round_over_new_start(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _expected = _current_export(job)
    main.JOBS["p562job"] = {**meta, "id": "p562job"}
    main.GLOBAL_HASH_INDEX["key"] = {**meta, "job_id": "p562job"}
    main.JOB_ID_TO_HASH["p562job"] = "key"
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = main._reconcile_job_status_on_disk
    def controlled_reconcile(folder, record, *args, **kwargs):
        if threading.current_thread().name == "poll":
            entered.set()
            assert release.wait(5)
        return original(folder, record, *args, **kwargs)
    monkeypatch.setattr(main, "_reconcile_job_status_on_disk", controlled_reconcile)
    outcome = {}
    def resume():
        outcome["response"] = main.resume_job("p562job", {})
        finished.set()
    poll = threading.Thread(target=lambda: main.get_job("p562job"), name="poll")
    poll.start()
    assert entered.wait(5)
    resume_thread = threading.Thread(target=resume, name="resume")
    resume_thread.start()
    finished.wait(0.5)
    release.set()
    poll.join(5)
    resume_thread.join(5)

    assert not poll.is_alive() and not resume_thread.is_alive()
    assert outcome["response"]["status"] == "running" and started
    current_run = started[-1][4]["run_id"]
    assert json.loads(path.read_text())["run_id"] == current_run
    assert main.JOBS["p562job"]["run_id"] == current_run
    assert main.GLOBAL_HASH_INDEX[main.JOB_ID_TO_HASH["p562job"]]["run_id"] == current_run


def test_two_simultaneous_resumes_keep_index_on_the_new_round(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _expected = _current_export(job)
    meta.update(status="error", resume_action="save", export_id=meta["run_id"],
                error="保存成品到目标文件夹失败，成品仍在任务里，请稍后重试。")
    path.write_text(json.dumps(meta), encoding="utf-8")
    key = main._task_key(meta["file_hash"], meta["config"])
    main.GLOBAL_HASH_INDEX[key] = {**meta, "job_id": "p562job"}
    main.JOB_ID_TO_HASH["p562job"] = key
    main.JOBS["p562job"] = {**meta, "id": "p562job"}
    arrived, release, running = threading.Event(), threading.Event(), threading.Event()
    original_problem = main._resume_problem
    def controlled_problem(folder):
        result = original_problem(folder)
        if threading.current_thread().name == "B":
            arrived.set()
            assert release.wait(5)
        return result
    def fake_start(jid, folder, source, config, **kwargs):
        started.append((jid, folder, source, config, kwargs))
        running.set()
    monkeypatch.setattr(main, "_resume_problem", controlled_problem)
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _jid: running.is_set())
    monkeypatch.setattr(main.worker_manager, "start", fake_start)
    results = {}
    def resume(name):
        results[name] = main.resume_job("p562job", {})
    b = threading.Thread(target=resume, args=("B",), name="B")
    b.start()
    assert arrived.wait(5)
    a = threading.Thread(target=resume, args=("A",), name="A")
    a.start()
    running.wait(0.5)
    release.set()
    a.join(5)
    b.join(5)

    assert not a.is_alive() and not b.is_alive() and len(started) == 1
    assert all(isinstance(value, dict) and value["status"] == "running" for value in results.values())
    disk = json.loads(path.read_text())
    index = main.GLOBAL_HASH_INDEX[key]
    assert disk["run_id"] == main.JOBS["p562job"]["run_id"] == index["run_id"] == started[0][4]["run_id"]
    assert disk["status"] == index["status"] == "running"


def test_legacy_delivery_error_with_retry_is_still_a_save(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _expected = _current_export(job)
    meta.update(status="error", export_id=meta["run_id"],
                error="保存成品到目标文件夹失败，成品仍在任务里，请稍后重试。")
    path.write_text(json.dumps(meta), encoding="utf-8")

    assert main.get_job("p562job")["state"]["actions"]["resume_action"] == "save"
    assert main.resume_job("p562job", {})["status"] == "running"
    assert started[-1][3].get("_export_only") is True
    assert not started[-1][3].get("_partial_retry")


def test_first_accept_ignores_forged_resume_delivery_option(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(status="partial", partial_resume_action=None)
    meta["config"]["_resume_export_delivery"] = True
    path.write_text(json.dumps(meta), encoding="utf-8")

    assert main.partial_action("p562job", {"action": "accept"})["ok"] is True
    assert started[-1][3].get("_export_only") is True
    assert not started[-1][3].get("_resume_export_delivery")


@pytest.mark.parametrize("action", ["retry", "accept"])
def test_partial_action_start_failure_keeps_disk_memory_and_index_on_same_round(tmp_path, monkeypatch, action):
    job, _started = _job_with_bound_rows(tmp_path, monkeypatch)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(status="partial", partial_resume_action=None)
    path.write_text(json.dumps(meta), encoding="utf-8")
    key = main._task_key(meta["file_hash"], meta["config"])
    main.GLOBAL_HASH_INDEX[key] = {"job_id": "p562job", "status": "partial",
                                   "config": meta["config"], "file_hash": meta["file_hash"]}
    main.JOB_ID_TO_HASH["p562job"] = key
    monkeypatch.setattr(main.worker_manager, "start", lambda *_a, **_k: (_ for _ in ()).throw(
        RuntimeError("受控启动失败")))

    result = main.partial_action("p562job", {"action": action})

    assert result.status_code == 500
    saved = json.loads(path.read_text())
    index = main.GLOBAL_HASH_INDEX[main.JOB_ID_TO_HASH["p562job"]]
    memory = main.JOBS["p562job"]
    assert index.get("run_id") == memory.get("run_id") == saved["run_id"]
    for state in (saved, memory, index):
        assert state.get("status") == "error"
        assert job_state.build_public_task_state(state)["actions"]["resume_action"] == action


@pytest.mark.parametrize("action", ["retry", "accept"])
def test_partial_action_start_updates_index_with_the_new_round(tmp_path, monkeypatch, action):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(status="partial", partial_resume_action=None)
    path.write_text(json.dumps(meta), encoding="utf-8")
    key = main._task_key(meta["file_hash"], meta["config"])
    main.GLOBAL_HASH_INDEX[key] = {"job_id": "p562job", "status": "partial",
                                   "config": meta["config"], "file_hash": meta["file_hash"]}
    main.JOB_ID_TO_HASH["p562job"] = key

    assert main.partial_action("p562job", {"action": action})["ok"] is True

    saved = json.loads(path.read_text())
    index = main.GLOBAL_HASH_INDEX[main.JOB_ID_TO_HASH["p562job"]]
    assert started[-1][4]["run_id"] == index.get("run_id") == saved["run_id"]
    assert job_state.build_public_task_state(index)["actions"]["resume_action"] == action


@pytest.mark.parametrize("action", ["retry", "accept"])
@pytest.mark.parametrize("persistent", [False, True])
def test_partial_action_initial_disk_failure_does_not_invent_a_started_round(tmp_path, monkeypatch, action, persistent):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(status="partial", partial_resume_action=None)
    path.write_text(json.dumps(meta), encoding="utf-8")
    key = main._task_key(meta["file_hash"], meta["config"])
    main.GLOBAL_HASH_INDEX[key] = {**meta, "job_id": "p562job"}
    main.JOB_ID_TO_HASH["p562job"] = key
    main.JOBS["p562job"] = {**meta, "id": "p562job"}
    original_write = main._write_json_atomic
    calls = []
    def fail_first(path_arg, payload):
        calls.append(path_arg)
        if persistent or len(calls) == 1:
            raise OSError("受控写盘失败")
        return original_write(path_arg, payload)
    monkeypatch.setattr(main, "_write_json_atomic", fail_first)

    result = main.partial_action("p562job", {"action": action})

    assert result.status_code == 500 and started == []
    saved = json.loads(path.read_text())
    index = main.GLOBAL_HASH_INDEX[main.JOB_ID_TO_HASH["p562job"]]
    for state in (saved, main.JOBS["p562job"], index):
        assert state["status"] == "partial" and state["run_id"] == meta["run_id"]
        assert not state.get("partial_resume_action")


@pytest.mark.parametrize("action", ["retry", "accept"])
def test_start_failure_then_error_state_write_failure_can_resume_same_new_round(tmp_path, monkeypatch, action):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch)
    monkeypatch.setattr("backend.model_manager.is_model_loadable", lambda _model: True)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(status="partial", partial_resume_action=None)
    path.write_text(json.dumps(meta), encoding="utf-8")
    key = main._task_key(meta["file_hash"], meta["config"])
    main.GLOBAL_HASH_INDEX[key] = {**meta, "job_id": "p562job"}
    main.JOB_ID_TO_HASH["p562job"] = key
    main.JOBS["p562job"] = {**meta, "id": "p562job"}
    original_write = main._write_json_atomic
    original_start = main.worker_manager.start
    def fail_error_write(path_arg, payload):
        if payload.get("status") == "error":
            raise OSError("受控错误状态写盘失败")
        return original_write(path_arg, payload)
    monkeypatch.setattr(main, "_write_json_atomic", fail_error_write)
    monkeypatch.setattr(main.worker_manager, "start", lambda *_a, **_k: (_ for _ in ()).throw(
        RuntimeError("受控启动失败")))

    result = main.partial_action("p562job", {"action": action})

    assert result.status_code == 500
    saved = json.loads(path.read_text())
    assert saved["status"] == "running" and saved["run_id"] != meta["run_id"]
    assert main.JOBS["p562job"]["run_id"] == saved["run_id"]
    assert main.GLOBAL_HASH_INDEX[main.JOB_ID_TO_HASH["p562job"]]["run_id"] == saved["run_id"]
    monkeypatch.setattr(main, "_write_json_atomic", original_write)
    monkeypatch.setattr(main.worker_manager, "start", original_start)
    assert main.resume_job("p562job", {})["status"] == "running"
    assert started[-1][3].get("_partial_retry" if action == "retry" else "_export_only")


def test_new_job_ignores_forged_resume_delivery_option(tmp_path, monkeypatch):
    job = tmp_path / "newjob"
    job.mkdir()
    started = []
    monkeypatch.setattr(main, "JOBS", {})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main.worker_manager, "start", lambda *_args, **_kw: started.append(_args[3].copy()))
    config = {"outputMode": "srt", "_resume_export_delivery": True}

    main._start_new_job("newjob", job, job / "source.mp4", config, "f" * 64, "key")

    assert not started[-1].get("_resume_export_delivery")
    assert "_resume_export_delivery" not in json.loads((job / "meta.json").read_text())["config"]


def test_interrupted_save_card_does_not_require_original_video():
    from test.test_d1b_frontend import _STUB, _function_source, _run_node

    script = "\n".join([
        _STUB.replace("let interrupted=[];const renderInterruptedCard=jid=>interrupted.push(jid);", ""),
        _function_source("resumeInterruptedJob"), _function_source("renderInterruptedCard"),
        "renderInterruptedCard('J','save');console.log(JSON.stringify(els['err-J'].children.map(x=>x.textContent)));",
    ])
    assert _run_node(script) == ["继续保存成品"]


@pytest.mark.parametrize("status", ["done", "partial"])
def test_resume_card_displays_result_already_recovered_by_backend(status):
    from test.test_d1b_frontend import _function_source, _run_node
    script = "\n".join([
        "const box={};const $=()=>box;const document={getElementById:()=>null};const activeJobs={};let handled=null,toast=null;",
        "const sbtn={disabled:false};const State={videoFile:null,sourceUrl:null,localPath:null};",
        "let scene;const setScene=v=>{scene=v};const resetMaterial=()=>setScene('first');",
        f"const fetch=async()=>({{ok:true,json:async()=>({{status:'{status}',state:{{job_id:'J',status:'{status}'}},details:{{}}}})}});",
        "const handleFoundJob=(result)=>{handled=result.state.status};const showToast=x=>{toast=x};",
        _function_source("findRunningJob"),
        _function_source("resumeInterruptedJob"),
        "resumeInterruptedJob('J',null,{exportOnly:true}).then(ok=>console.log(JSON.stringify({ok,handled,toast,scene})));",
    ])
    result = _run_node(script)
    assert result == {"ok": True, "handled": status, "toast": None,
                      "scene": "first" if status == "done" else "done"}


def test_stale_retry_card_rechecks_backend_before_requiring_account():
    from test.test_d1b_frontend import _function_source, _run_node
    script = "\n".join([
        "const box={style:{},classList:{add(){},remove(){},contains(){return false}}};const $=()=>box;const document={getElementById:()=>null};const activeJobs={};let gates=0,calls=[],connected=[],toast=null;",
        "const State={};const startGate=async()=>{gates++;return null};const showToast=text=>{toast=text};",
        "const saveActiveJobs=()=>{};const showVideoBox=()=>{};const setScene=()=>{};const connectCard=jid=>connected.push(jid);",
        "const lockUI=()=>{};let settingsLocked=false;",
        "const fetch=async(url,opts)=>{calls.push({url,method:opts?.method||'GET'});return {ok:true,json:async()=>opts?.method==='POST'?{status:'running',config:{}}:{state:{status:'interrupted',actions:{resume_action:'save'}}}}};",
        _function_source("resumeInterruptedJob"),
        "resumeInterruptedJob('J',null,{recheck:true}).then(ok=>console.log(JSON.stringify({ok,gates,calls,connected,toast})));",
    ])
    result = _run_node(script)
    assert result["ok"] is True and result["gates"] == 0
    assert result["calls"] == [
        {"method": "GET", "url": "/api/jobs/J?require_fresh=true"},
        {"method": "POST", "url": "/api/jobs/J/resume"},
    ]
    assert result["connected"] == ["J"] and result["toast"] is None


def test_stale_retry_card_reports_status_write_error_without_checking_account():
    from test.test_d1b_frontend import _function_source, _run_node
    script = "\n".join([
        "const box={};const $=()=>box;const document={getElementById:()=>null};const activeJobs={};let gates=0,calls=0,toast='';",
        "const State={};const startGate=async()=>{gates++;return null};const showToast=x=>{toast=x};",
        "const fetch=async()=>{calls++;return {ok:false,json:async()=>({error:'保存任务状态失败，请检查磁盘空间或文件权限后重试。'})}};",
        _function_source("resumeInterruptedJob"),
        "resumeInterruptedJob('J',null,{recheck:true}).then(ok=>console.log(JSON.stringify({ok,gates,calls,toast})));",
    ])
    result = _run_node(script)
    assert result["ok"] is False and result["gates"] == 0 and result["calls"] == 1
    assert "保存任务状态失败" in result["toast"]


def test_confirmed_retry_still_checks_account_before_starting():
    from test.test_d1b_frontend import _function_source, _run_node
    script = "\n".join([
        "const box={};const $=()=>box;const document={getElementById:()=>null};const activeJobs={};let gates=0,calls=0;",
        "const State={};const startGate=async()=>{gates++;return null};const showToast=()=>{};",
        "const fetch=async()=>{calls++;return {ok:true,json:async()=>({state:{status:'interrupted',actions:{resume_action:'retry'}}})}};",
        _function_source('resumeInterruptedJob'),
        "resumeInterruptedJob('J',null,{recheck:true}).then(ok=>console.log(JSON.stringify({ok,gates,calls})));",
    ])
    assert _run_node(script) == {"ok": False, "gates": 1, "calls": 1}


def test_partial_card_removes_previous_error_marker():
    from test.test_d1b_frontend import _STUB, _function_source, _run_node
    script = "\n".join([
        _STUB, "const partialCopy=()=>({title:'部分完成',body:'仍有未译'});const renderOutputFolder=()=>{};",
        _function_source("renderPartialCard"),
        "$('card-J').classList.add('job-card-error-terminal');renderPartialCard('J',{segment_count:2,success_count:1,failed_count:1});console.log(JSON.stringify({error:els['card-J'].classList.contains('job-card-error-terminal'),partial:els['card-J'].classList.contains('job-card-partial')}));",
    ])
    assert _run_node(script) == {"error": False, "partial": True}


@pytest.mark.parametrize("stem", ["clip", "[clip]"])
@pytest.mark.parametrize("gap", [False, True])
def test_project_archive_failure_does_not_duplicate_numbered_subtitle(tmp_path, monkeypatch, gap, stem):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta["source_path"] = str(job / f"{stem}.mp4")
    path.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(worker, "_step_translate", lambda *_a, **_k: pytest.fail("纯保存不应翻译"))
    out = tmp_path / "out"
    out.mkdir()
    original = out / f"{stem}.srt"
    original.write_text("原来不同的字幕", encoding="utf-8")
    save_project = worker.save_project
    monkeypatch.setattr(worker, "save_project", lambda *_a, **_k: (_ for _ in ()).throw(
        worker.ProjectArchiveError("受控失败")))
    assert main.resume_job("p562job", {})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "error"
    delivered = out / f"{stem} (2).srt"
    expected = delivered.read_bytes()
    if gap:
        delivered = delivered.rename(out / f"{stem} (3).srt")
    before = sorted(p.name for p in out.iterdir())
    monkeypatch.setattr(worker, "save_project", save_project)

    assert main.resume_job("p562job", {})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"
    assert sorted(p.name for p in out.iterdir()) == before
    assert delivered.read_bytes() == expected
    assert original.read_text(encoding="utf-8") == "原来不同的字幕"
    archive = json.loads((tmp_path / "projects/p562job.json").read_text(encoding="utf-8"))
    assert len(archive["sentences"]) == 2


def test_project_archive_failure_does_not_duplicate_delivery_after_directory_change(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    old_dir = tmp_path / "out"
    old_dir.mkdir()
    save_project = worker.save_project
    monkeypatch.setattr(worker, "save_project", lambda *_a, **_k: (_ for _ in ()).throw(
        worker.ProjectArchiveError("受控失败")))
    assert main.resume_job("p562job", {})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "error"
    old = (old_dir / "clip.srt").read_bytes()
    monkeypatch.setattr(worker, "save_project", save_project)
    new_dir = tmp_path / "new-output"
    new_dir.mkdir()

    assert main.resume_job("p562job", {"savePath": str(new_dir)})["status"] == "running"
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"
    assert not list(new_dir.iterdir()), "成品已确认交付，仅补写记录，不在新目录生成副本"
    assert (old_dir / "clip.srt").read_bytes() == old
