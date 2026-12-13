"""完成凭据及任务状态里的名称提醒：只用自建临时任务和受控替身。"""

import hashlib
import json
from pathlib import Path

from backend import job_state, main, worker
from backend.core.checkpoint import Checkpoint
from test import test_p367_worker_terminal_flow as flow


def _temporary_job(tmp_path, *, checkpoint_run="run-1", meta_run="run-1", warnings=None):
    job_dir = tmp_path / "临时任务"
    job_dir.mkdir()
    video = job_dir / "input.mp4"
    video.write_bytes(b"fake input in temporary directory")
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    cache = job_dir / "cache" / digest[:12]
    cache.mkdir(parents=True)
    srt = job_dir / "input.srt"
    srt.write_text(flow.VALID_SRT, encoding="utf-8")
    config = {"outputMode": "srt"}
    checkpoint = cache / "checkpoint.json"
    Checkpoint(str(checkpoint), str(video)).save(
        "done", meta=config, run_id=checkpoint_run, result_srt=str(srt), output_mode="srt"
    )
    # warnings=None 表示历史格式；其他值用于构造中断前已写好的新凭据。
    content = json.loads(checkpoint.read_text(encoding="utf-8"))
    if warnings is None:
        content.pop("translation_warnings", None)
    else:
        content["translation_warnings"] = warnings
    checkpoint.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    meta = {"status": "running", "file_hash": digest, "config": config,
            "run_id": meta_run, "source_path": str(video)}
    (job_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    from test import record_test_delivery
    record_test_delivery(job_dir, checkpoint_run, srt)
    return job_dir, meta, checkpoint


def test_recovery_after_done_checkpoint_keeps_only_safe_warnings(tmp_path, monkeypatch):
    job_dir, meta, _ = _temporary_job(tmp_path, warnings={
        "name_mismatch": True, "reference_missing": True,
        "name_data_damaged": False, "private_name": "不得公开的名字",
    })
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)

    status = main._reconcile_job_status_on_disk(job_dir, meta)

    assert status == "done"
    assert meta["translation_summary"] == {"name_mismatch": True, "reference_missing": True}
    on_disk = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
    assert on_disk["translation_summary"] == meta["translation_summary"]
    public = job_state.build_public_task_state({"id": "临时任务", **meta})
    summary = public["result"]["quality"]["translation_summary"]
    assert summary["name_mismatch"] is True and summary["reference_missing"] is True
    assert "不得公开的名字" not in json.dumps(public, ensure_ascii=False)


def test_public_status_ignores_non_boolean_and_unknown_name_fields():
    public = job_state.build_public_task_state({
        "status": "done", "run_id": "r", "result_run_id": "r",
        "result_srt": "/tmp/temporary.srt", "output_ready": True,
        "translation_summary": {
            "name_mismatch": True, "reference_missing": "是", "name_data_damaged": 1,
            "name": "不应公开的字幕内容", "api_success_count": 0, "api_total_count": 0,
        },
    })
    summary = public["result"]["quality"]["translation_summary"]
    assert summary["name_mismatch"] is True
    assert summary.get("reference_missing") is not True
    assert summary.get("name_data_damaged") is not True
    assert summary["api_success_count"] == 0 and summary["api_total_count"] == 0
    assert "不应公开的字幕内容" not in json.dumps(public, ensure_ascii=False)


def test_wrong_run_warning_is_not_recovered(tmp_path, monkeypatch):
    job_dir, meta, _ = _temporary_job(tmp_path, checkpoint_run="旧轮", meta_run="当前轮",
                                     warnings={"name_mismatch": True})
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)

    assert main._reconcile_job_status_on_disk(job_dir, meta) == "interrupted"
    assert "translation_summary" not in meta


def test_legacy_done_checkpoint_does_not_invent_warning(tmp_path, monkeypatch):
    job_dir, meta, _ = _temporary_job(tmp_path)
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)

    assert main._reconcile_job_status_on_disk(job_dir, meta) == "done"
    assert "translation_summary" not in meta


def test_worker_real_done_path_persists_only_its_current_warnings(monkeypatch, tmp_path):
    """调用现有 worker.main 测试入口，用真实 Checkpoint.save 落临时文件。"""
    warning_summary = {"name_mismatch": True, "reference_missing": True,
                       "api_success_count": 2, "api_total_count": 2,
                       "private_name": "不能放进凭据"}
    real_checkpoint_class = Checkpoint

    class RealFileCheckpoint(flow.FakeCheckpoint):
        def __init__(self, path, video_path, **kwargs):
            super().__init__(path, video_path, **kwargs)
            self.real = real_checkpoint_class(path, video_path, **kwargs)

        def save(self, stage, meta=None, **kwargs):
            # 保留原测试套件用于观察事件的 FakeCheckpoint，同时真的写凭据。
            super().save(stage, meta=meta, **{k: kwargs[k] for k in
                         ("run_id", "result_srt", "result_video", "output_mode") if k in kwargs})
            self.real.save(stage, meta=meta, **kwargs)

    class Intercept:
        def __init__(self, delegate):
            self.delegate = delegate

        def __getattr__(self, name):
            return getattr(self.delegate, name)

        def setattr(self, *args, **kwargs):
            if len(args) >= 3 and args[0] is worker:
                target, name, value, *rest = args
                if name == "Checkpoint":
                    value = RealFileCheckpoint
                elif name == "_step_translate":
                    original = value
                    def translating(*a, **kw):
                        return (*original(*a, **kw), dict(warning_summary))
                    value = translating
                elif name == "find_versioned_cache":
                    def canonical_cache(base, video_path, **kw):
                        digest = hashlib.sha256(Path(video_path).read_bytes()).hexdigest()
                        cache = Path(base) / digest[:12]
                        cache.mkdir(parents=True, exist_ok=True)
                        return cache, digest[:12]
                    value = canonical_cache
                args = (target, name, value, *rest)
            return self.delegate.setattr(*args, **kwargs)

    messages, _, _ = flow._run_worker(Intercept(monkeypatch), tmp_path, all_success=True)
    done = next(row for row in messages if row["type"] == "done")
    assert done["translation_summary"]["name_mismatch"] is True
    job_dir = tmp_path / "job"
    digest = hashlib.sha256((job_dir / "input.mp4").read_bytes()).hexdigest()
    checkpoint = job_dir / "cache" / digest[:12] / "checkpoint.json"
    data = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert data["translation_warnings"] == {"name_mismatch": True, "reference_missing": True}
    assert data["translation_counts"] == {"api_success_count": 2, "api_total_count": 2}
    assert "不能放进凭据" not in json.dumps(data, ensure_ascii=False)
    assert "translation_warnings" not in data["meta"]

    # 模拟完成凭据已写好、完成消息尚未收到：走生产启动恢复入口。
    meta = {"status": "running", "file_hash": digest, "config": data["meta"],
            "run_id": "run-1", "source_path": str(job_dir / "input.mp4")}
    (job_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    assert main._reconcile_job_status_on_disk(job_dir, meta) == "done"
    public = job_state.build_public_task_state({"id": "job", **meta})
    summary = public["result"]["quality"]["translation_summary"]
    assert summary["name_mismatch"] is True
    assert summary["api_success_count"] == 2 and summary["api_total_count"] == 2


def test_startup_scan_and_query_restore_warning_when_result_paths_already_known(tmp_path, monkeypatch):
    """用户重开软件时，真实启动扫描和随后查询都要看到本轮提醒。"""
    job_dir, meta, _ = _temporary_job(tmp_path, warnings={"name_mismatch": True})
    meta.update({"result_srt": str(job_dir / "input.srt"), "result_video": None,
                 "result_run_id": "run-1", "output_ready": True})
    (job_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "JOBS", {})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _job_id: False)

    main._scan_jobs_into_index()
    result = main.get_job(job_dir.name)

    assert result["state"]["status"] == "done"
    assert result["state"]["result"]["quality"]["translation_summary"]["name_mismatch"] is True
    assert json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))["translation_summary"]["name_mismatch"] is True


def test_live_query_converges_to_same_run_warning(tmp_path, monkeypatch):
    job_dir, meta, _ = _temporary_job(tmp_path, warnings={"reference_missing": True})
    job_id = job_dir.name
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "JOBS", {job_id: {"id": job_id, **meta}})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _job_id: False)

    result = main.get_job(job_id)

    assert result["state"]["status"] == "done"
    assert result["state"]["result"]["quality"]["translation_summary"]["reference_missing"] is True


def test_worker_exit_converges_to_same_run_warning(tmp_path, monkeypatch):
    job_dir, meta, _ = _temporary_job(tmp_path, warnings={"name_data_damaged": True})
    job_id = job_dir.name
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "JOBS", {job_id: {"id": job_id, **meta}})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})

    state = main._sync_job_from_worker_exit(job_id, "run-1", None, 0, None)

    assert state["status"] == "done"
    assert state["result"]["quality"]["translation_summary"]["name_data_damaged"] is True


def test_checkpoint_does_not_save_unknown_or_non_boolean_warning(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"temporary video")
    path = tmp_path / "checkpoint.json"
    checkpoint = Checkpoint(str(path), str(video))

    checkpoint.save("done", run_id="r", translation_warnings={
        "name_mismatch": True, "reference_missing": "yes",
        "name_data_damaged": 1, "private": "不能保存名字和原文",
    })

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["translation_warnings"] == {"name_mismatch": True}
    assert "不能保存名字和原文" not in json.dumps(data, ensure_ascii=False)
    assert "translation_warnings" not in data["meta"]


def test_recovery_discards_unproven_old_counts_and_uses_current_warning(tmp_path, monkeypatch):
    job_dir, meta, _ = _temporary_job(tmp_path, warnings={"reference_missing": True})
    meta["translation_summary"] = {"api_success_count": 3, "api_total_count": 4,
                                   "name_mismatch": True}
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)

    assert main._reconcile_job_status_on_disk(job_dir, meta) == "done"
    assert meta["translation_summary"] == {"reference_missing": True}


def test_owned_output_does_not_attach_other_run_warning(tmp_path, monkeypatch):
    job_dir, meta, _ = _temporary_job(tmp_path, checkpoint_run="旧轮", meta_run="当前轮",
                                     warnings={"name_mismatch": True})
    meta.update({"result_srt": str(job_dir / "input.srt"), "result_video": None,
                 "result_run_id": "当前轮", "output_ready": True})
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)

    assert main._reconcile_job_status_on_disk(job_dir, meta) == "interrupted"
    assert not meta["output_ready"]
    assert "translation_summary" not in meta


def test_checkpoint_with_no_real_warning_records_empty_current_projection(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"temporary video")
    path = tmp_path / "checkpoint.json"

    Checkpoint(str(path), str(video)).save("done", run_id="r", translation_warnings={
        "name_mismatch": False, "reference_missing": None, "name_data_damaged": "true",
    })

    assert json.loads(path.read_text(encoding="utf-8"))["translation_warnings"] == {}


def test_startup_scan_clears_old_warning_when_current_run_has_no_warning(tmp_path, monkeypatch):
    """用户重启后，应读取本轮完成凭据的空提醒，不能沿用上一轮提醒。"""
    job_dir, meta, _ = _temporary_job(tmp_path, warnings={})
    meta["translation_summary"] = {"name_mismatch": True, "api_success_count": 3,
                                   "api_total_count": 3}
    (job_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "JOBS", {})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _job_id: False)

    main._scan_jobs_into_index()
    result = main.get_job(job_dir.name)

    summary = result["state"]["result"]["quality"]["translation_summary"] or {}
    assert summary.get("name_mismatch") is not True
    assert summary.get("api_success_count") is None
    saved = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
    assert saved["translation_summary"].get("name_mismatch") is not True


def test_malformed_current_projection_does_not_claim_to_clear_old_warning(tmp_path, monkeypatch):
    job_dir, meta, _ = _temporary_job(tmp_path, warnings={"name_mismatch": "不是真布尔"})
    meta["translation_summary"] = {"name_mismatch": True}
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)

    assert main._reconcile_job_status_on_disk(job_dir, meta) == "done"
    assert meta["translation_summary"]["name_mismatch"] is True


def test_done_without_optional_warning_argument_records_empty_projection(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"temporary video")
    path = tmp_path / "checkpoint.json"
    checkpoint = Checkpoint(str(path), str(video))

    checkpoint.save("done", run_id="current")
    assert json.loads(path.read_text(encoding="utf-8"))["translation_warnings"] == {}

    checkpoint.save("translate")
    assert "translation_warnings" not in json.loads(path.read_text(encoding="utf-8"))


def test_startup_cached_export_does_not_show_previous_round_counts(tmp_path, monkeypatch):
    job_dir, meta, _ = _temporary_job(tmp_path, warnings={"name_mismatch": True})
    meta["translation_summary"] = {"name_mismatch": True, "api_success_count": 9,
                                   "api_total_count": 10}
    (job_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "JOBS", {})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _job_id: False)

    main._scan_jobs_into_index()
    result = main.get_job(job_dir.name)

    summary = result["state"]["result"]["quality"]["translation_summary"]
    assert summary["name_mismatch"] is True
    assert summary.get("api_success_count") is None and summary.get("api_total_count") is None
    assert "api_success_count" not in json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))["translation_summary"]


def test_recovery_accepts_real_zero_counts_from_current_checkpoint(tmp_path, monkeypatch):
    job_dir, meta, checkpoint = _temporary_job(tmp_path, warnings={"name_mismatch": True})
    meta["translation_summary"] = {"api_success_count": 8, "api_total_count": 9}
    content = json.loads(checkpoint.read_text(encoding="utf-8"))
    content["translation_counts"] = {"api_success_count": 0, "api_total_count": 0}
    checkpoint.write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)

    assert main._reconcile_job_status_on_disk(job_dir, meta) == "done"
    assert meta["translation_summary"]["api_success_count"] == 0
    assert meta["translation_summary"]["api_total_count"] == 0


def test_recovery_does_not_trust_non_numeric_checkpoint_counts(tmp_path, monkeypatch):
    job_dir, meta, checkpoint = _temporary_job(tmp_path, warnings={"name_mismatch": True})
    meta["translation_summary"] = {"api_success_count": 8, "api_total_count": 9}
    content = json.loads(checkpoint.read_text(encoding="utf-8"))
    content["translation_counts"] = {"api_success_count": True, "api_total_count": "5"}
    checkpoint.write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)

    assert main._reconcile_job_status_on_disk(job_dir, meta) == "done"
    assert "api_success_count" not in meta["translation_summary"]
    assert "api_total_count" not in meta["translation_summary"]
