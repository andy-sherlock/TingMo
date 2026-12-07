"""P567：本轮完成与保存失败时，真实逐句计数随状态一致传递。"""

import json
import sys

import pytest

from backend import job_state, main, worker
from test.test_p367_worker_terminal_flow import FakeCheckpoint, _run_worker
from test.test_p562_export import _finish_started_worker, _job_with_bound_rows
from test.test_p564_p566_recovery import _current_export


@pytest.mark.parametrize("failure", ["delivery", "project"])
def test_retry_all_translated_but_save_failed_reports_current_counts(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(worker, "resolve_delivery_flags", lambda *_: ("srt", False, False))
    if failure == "project":
        monkeypatch.setattr(worker, "save_project", lambda *_a, **_k: (_ for _ in ()).throw(worker.ProjectArchiveError("受控失败")))
    original_stdout = sys.stdout
    try:
        messages, _calls, _ = _run_worker(
            monkeypatch, tmp_path, retry=True, all_success=True,
            terminal_failure="delivery" if failure == "delivery" else None,
        )
    finally:
        sys.stdout = original_stdout
    terminal = messages[-1]
    assert terminal["type"] == "error" and terminal["resume_action"] == "save"
    assert (terminal["segment_count"], terminal["success_count"], terminal["failed_count"], terminal["failed_keys"]) == (2, 2, 0, [])
    assert terminal["retry_status"] == "completed"
    assert (terminal["retry_initial_failed_count"], terminal["retry_processed_count"], terminal["retry_new_success_count"]) == (1, 1, 1)


def test_save_start_inherits_confirmed_counts_without_old_result_identity(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _ = _current_export(job)
    meta.update(status="error", resume_action="save", export_id=meta["run_id"],
                segment_count=2, success_count=2, failed_count=0, failed_keys=[],
                retry_status="completed", retry_initial_failed_count=1,
                retry_processed_count=1, retry_new_success_count=1)
    path.write_text(json.dumps(meta), encoding="utf-8")
    key = main._task_key(meta["file_hash"], meta["config"])
    main.GLOBAL_HASH_INDEX[key] = {**meta, "job_id": "p562job"}
    main.JOB_ID_TO_HASH["p562job"] = key
    main.JOBS["p562job"] = {**meta, "id": "p562job"}

    assert main.resume_job("p562job", {})["status"] == "running" and len(started) == 1
    disk = json.loads(path.read_text())
    fields = ("segment_count", "success_count", "failed_count", "failed_keys", "retry_status",
              "retry_initial_failed_count", "retry_processed_count", "retry_new_success_count")
    for field in fields:
        assert main.JOBS["p562job"][field] == disk[field] == main.GLOBAL_HASH_INDEX[key][field]
    assert disk["run_id"] != meta["run_id"] and main.JOBS["p562job"]["output_ready"] is False


def test_save_worker_project_failure_reports_its_confirmed_rows(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path, meta, _ = _current_export(job)
    meta.update(status="error", resume_action="save", export_id=meta["run_id"],
                segment_count=2, success_count=1, failed_count=1, failed_keys=[[2, 1.0, 2.0]])
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert main.resume_job("p562job", {})["status"] == "running"
    monkeypatch.setattr(worker, "save_project", lambda *_a, **_k: (_ for _ in ()).throw(worker.ProjectArchiveError("受控失败")))

    terminal = _finish_started_worker(job, started, monkeypatch)

    assert terminal["type"] == "error" and "任务记录没能更新" in terminal["message"]
    assert (terminal["segment_count"], terminal["success_count"], terminal["failed_count"], terminal["failed_keys"]) == (2, 2, 0, [])
    assert json.loads(path.read_text())["failed_count"] == 0


@pytest.mark.parametrize("already_owned", [False, True])
def test_completed_save_checkpoint_recovers_full_counts_when_message_lost(tmp_path, monkeypatch, already_owned):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path, meta, _ = _current_export(job)
    meta.update(status="error", resume_action="save", export_id=meta["run_id"],
                segment_count=2, success_count=1, failed_count=1, failed_keys=[[2, 1.0, 2.0]],
                retry_status="post_processing", retry_initial_failed_count=1,
                retry_processed_count=1, retry_new_success_count=1)
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert main.resume_job("p562job", {})["status"] == "running"
    monkeypatch.setattr(main, "_sync_job_from_worker_message", lambda *_a, **_k: None)
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "done"
    pending = json.loads(path.read_text())
    if already_owned:
        checkpoint = json.loads(next((job / "cache").glob("*/checkpoint.json")).read_text())
        pending.update(result_srt=checkpoint["result_srt"], result_video=None,
                       result_run_id=pending["run_id"], output_ready=True)

    assert main._reconcile_job_status_on_disk(job, pending) == "done"
    assert (pending["segment_count"], pending["success_count"], pending["failed_count"], pending["failed_keys"]) == (2, 2, 0, [])
    progress = job_state.build_public_task_state(pending)["progress"]
    assert progress["total"] == 2 and progress["failed"] == 0


@pytest.mark.parametrize("already_owned", [False, True])
def test_kept_original_checkpoint_recovers_partial_when_message_lost(tmp_path, monkeypatch, already_owned):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    monkeypatch.setattr("backend.config_manager.CONFIG_PATH", tmp_path / "config.json")
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(retry_count=2, retry_status="completed", retry_initial_failed_count=1,
                retry_processed_count=1, retry_new_success_count=0,
                failure_kind_counts={"timeout": 1}, primary_failure_kind="timeout")
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert main.resume_job("p562job", {})["status"] == "running"
    monkeypatch.setattr(main, "_sync_job_from_worker_message", lambda *_a, **_k: None)
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "partial"
    pending = json.loads(path.read_text())
    if already_owned:
        checkpoint = json.loads(next((job / "cache").glob("*/checkpoint.json")).read_text())
        pending.update(result_srt=checkpoint["result_srt"], result_video=None,
                       result_run_id=pending["run_id"], output_ready=True)

    assert main._reconcile_job_status_on_disk(job, pending) == "partial"
    assert (pending["segment_count"], pending["success_count"], pending["failed_count"]) == (2, 1, 1)
    assert pending["failed_keys"] == [[2, 1.0, 2.0]] and pending["primary_failure_kind"] == "timeout"
    state = job_state.build_public_task_state(pending)
    assert state["progress"]["total"] == 2 and state["progress"]["failed"] == 1


def test_ordinary_worker_kept_original_checkpoint_contains_the_same_partial_result(tmp_path, monkeypatch):
    saved = []
    def capture(self, stage, meta=None, **kwargs):
        self.saved.append((stage, dict(meta or {})))
        FakeCheckpoint.events.append("checkpoint:" + stage)
        saved.append((stage, kwargs))
    monkeypatch.setattr(FakeCheckpoint, "save", capture)
    original_stdout = sys.stdout
    try:
        messages, _calls, _ = _run_worker(monkeypatch, tmp_path, accept=True, all_success=False)
    finally:
        sys.stdout = original_stdout
    terminal = messages[-1]
    assert terminal["type"] == "partial" and terminal["failed_count"] == 1
    checkpoint = next(kwargs for stage, kwargs in saved if stage == "done")
    partial = checkpoint["partial_result"]
    assert (partial["segment_count"], partial["success_count"], partial["failed_count"]) == (2, 1, 1)
    assert json.loads(json.dumps(partial["failed_keys"])) == terminal["failed_keys"]
