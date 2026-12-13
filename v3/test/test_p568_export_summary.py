"""保存恢复时，本轮保留原文提醒不能消失或混入其他轮次。"""

import json
import sys

import pytest

from backend import job_state, main, worker
from backend.core.checkpoint import Checkpoint
from test.test_p367_worker_terminal_flow import _run_worker
from test.test_p562_export import _finish_started_worker, _job_with_bound_rows
from test.test_p564_p566_recovery import _current_export


SUMMARY = {"requested_tier": "api_context", "api_success_count": 0,
           "api_total_count": 1, "kept_original_count": 1}
OLD_SUMMARY = {"requested_tier": "api_segment", "api_success_count": 3,
               "api_total_count": 3, "kept_original_count": 0}


def _export_with_summary(job):
    path, meta, expected = _current_export(job)
    record_path = job / ".exports" / meta["run_id"] / "final.json"
    record = json.loads(record_path.read_text())
    record["translation_summary"] = dict(SUMMARY)
    record_path.write_text(json.dumps(record), encoding="utf-8")
    return path, meta, expected


@pytest.mark.parametrize("failure", ["delivery", "project"])
def test_retry_save_failure_keeps_current_safe_summary(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(worker, "resolve_delivery_flags", lambda *_: ("srt", False, False))
    if failure == "project":
        monkeypatch.setattr(worker, "save_project", lambda *_a, **_k: (_ for _ in ()).throw(worker.ProjectArchiveError("受控失败")))
    original_stdout = sys.stdout
    try:
        messages, _, _ = _run_worker(
            monkeypatch, tmp_path, retry=True, all_success=True,
            terminal_failure="delivery" if failure == "delivery" else None,
            translation_summary={**SUMMARY, "private_text": "测试正文", "api_key": "测试密钥"},
        )
    finally:
        sys.stdout = original_stdout
    terminal = messages[-1]
    assert terminal["type"] == "error" and terminal["resume_action"] == "save"
    assert terminal["translation_summary"] == SUMMARY
    records = list((tmp_path / "job/.exports").glob("*/final.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text())["translation_summary"] == SUMMARY


def test_interrupted_current_export_recovers_its_summary_not_old_round(tmp_path, monkeypatch):
    job, _ = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _ = _export_with_summary(job)
    meta["translation_summary"] = dict(OLD_SUMMARY)
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert main._reconcile_job_status_on_disk(job, meta) == "interrupted"
    assert meta["resume_action"] == "save"
    assert meta["translation_summary"] == SUMMARY
    assert json.loads(path.read_text())["translation_summary"] == SUMMARY


@pytest.mark.parametrize("failure", [None, "delivery", "project"])
def test_pure_export_uses_verified_record_summary_even_if_meta_is_stale(tmp_path, monkeypatch, failure):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, expected = _export_with_summary(job)
    meta.update(status="error", resume_action="save", export_id=meta["run_id"],
                translation_summary=dict(OLD_SUMMARY))
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert main.resume_job("p562job", {})["status"] == "running"
    if failure == "delivery":
        monkeypatch.setattr(worker, "_deliver_outputs", lambda *_a, **_k: (_ for _ in ()).throw(worker.DeliveryError("受控失败")))
    elif failure == "project":
        monkeypatch.setattr(worker, "save_project", lambda *_a, **_k: (_ for _ in ()).throw(worker.ProjectArchiveError("受控失败")))
    terminal = _finish_started_worker(job, started, monkeypatch)
    assert terminal["type"] == ("error" if failure else "done")
    assert terminal["translation_summary"] == SUMMARY
    assert json.loads(path.read_text())["translation_summary"] == SUMMARY
    if failure is None:
        assert (tmp_path / "out/clip.srt").read_bytes() == expected


@pytest.mark.parametrize("already_owned", [False, True])
@pytest.mark.parametrize("kept", [0, 1])
def test_completed_checkpoint_recovers_known_kept_count(tmp_path, monkeypatch, already_owned, kept):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _ = _export_with_summary(job)
    summary = {**SUMMARY, "kept_original_count": kept}
    record_path = job / ".exports" / meta["run_id"] / "final.json"
    record = json.loads(record_path.read_text())
    record["translation_summary"] = summary
    record_path.write_text(json.dumps(record), encoding="utf-8")
    meta.update(status="error", resume_action="save", export_id=meta["run_id"], translation_summary=summary)
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert main.resume_job("p562job", {})["status"] == "running"
    monkeypatch.setattr(main, "_sync_job_from_worker_message", lambda *_a, **_k: None)
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "done"
    pending = json.loads(path.read_text())
    pending["translation_summary"] = {**OLD_SUMMARY, "kept_original_count": 9}
    if already_owned:
        checkpoint = json.loads(next((job / "cache").glob("*/checkpoint.json")).read_text())
        pending.update(result_srt=checkpoint["result_srt"], result_video=None,
                       result_run_id=pending["run_id"], output_ready=True)
    assert main._reconcile_job_status_on_disk(job, pending) == "done"
    assert pending["translation_summary"]["kept_original_count"] == kept
    assert pending["translation_summary"]["api_success_count"] == 0
    assert pending["translation_summary"]["api_total_count"] == 1


def test_old_two_counts_and_independently_known_zero_are_not_lost():
    assert job_state.translation_run_counts({"api_success_count": 2, "api_total_count": 3}) == {
        "api_success_count": 2, "api_total_count": 3}
    assert job_state.translation_run_counts({"kept_original_count": 0}) == {"kept_original_count": 0}


def test_old_done_receipt_cannot_reuse_unverified_previous_kept_count(tmp_path, monkeypatch):
    job, _ = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path, meta, _ = _current_export(job)
    meta["translation_summary"] = dict(SUMMARY)
    path.write_text(json.dumps(meta), encoding="utf-8")
    cache = job / "cache" / meta["file_hash"][:12]
    checkpoint = Checkpoint(str(cache / "checkpoint.json"), meta["source_path"], input_hash=meta["file_hash"])
    checkpoint.save("done", meta=meta["config"], run_id=meta["run_id"], result_srt=str(job / "clip.srt"),
                    output_mode="srt", translation_counts={"api_success_count": 1, "api_total_count": 1},
                    sentence_result={"segment_count": 2, "success_count": 2, "failed_count": 0, "failed_keys": []})
    from test import record_test_delivery
    record_test_delivery(job, meta["run_id"], job / "clip.srt")
    assert main._reconcile_job_status_on_disk(job, meta) == "done"
    summary = meta["translation_summary"]
    assert (summary.get("api_success_count"), summary.get("api_total_count")) == (1, 1)
    assert summary.get("kept_original_count") is None

