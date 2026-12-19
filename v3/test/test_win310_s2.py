"""Windows 成品交付共用流程。只在临时目录里处理自己造的定稿与视频。"""
import hashlib
import io
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend import config_manager, main, output_artifacts as outputs, runtime_paths, worker
from test.test_p367_worker_terminal_flow import _write_probe_video


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def draft(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    job = root / "jobs" / "win310"
    job.mkdir(parents=True)
    monkeypatch.setattr(runtime_paths, "data_root", lambda: root)
    monkeypatch.setattr(main, "_job_roots", lambda: (job.parent,))
    monkeypatch.setattr(config_manager, "CONFIG_PATH", root / "config.json")
    for module in (main, worker):
        monkeypatch.setattr(module, "LOG_DIR", root / "logs")
    for name in ("JOBS", "GLOBAL_HASH_INDEX", "JOB_ID_TO_HASH"):
        monkeypatch.setattr(main, name, {})
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _: False)
    monkeypatch.setattr(main.worker_manager, "wait_for_terminal_exit", lambda *_: True)
    monkeypatch.setattr(main, "_require_license", lambda: None)
    started = []
    monkeypatch.setattr(main.worker_manager, "start", lambda *a, **kw: started.append((a, kw)))
    run_id = "a" * 32
    cfg = {"outputMode": "txt"}
    meta = dict(status="running", run_id=run_id, config=cfg,
                source_path=str(job / "文稿.mp4"), file_hash=hashlib.sha256(b"synthetic").hexdigest())
    write(job / "meta.json", meta)
    txt = job / "文稿.txt"
    txt.write_text("你好，听墨。", encoding="utf-8")
    seg = worker.Segment(1, 0.0, 1.0, "你好，听墨。")
    seg.zh = seg.text
    worker._remember_export_material(job, run_id, meta["file_hash"], [seg], output_mode="txt", txt_path=txt)
    for func in ("_step_transcribe", "_step_translate", "_step_subtitle", "_step_burn_or_mux"):
        monkeypatch.setattr(worker, func, lambda *a, **kw: pytest.fail("续存不应重新生成"))
    for handler in ("_file_handler_user", "_file_handler_debug"):
        monkeypatch.setattr(worker, handler, None)
    try:
        yield SimpleNamespace(root=root, job=job, txt=txt, seg=seg, meta=meta, cfg=cfg, run=run_id,
                              output=root / "成品", started=started, logs=worker.job_log_directory(root / "logs", job.name))
    finally:
        for logger, handler in [(worker._user_log, worker._file_handler_user),
                                (logging.getLogger(), worker._file_handler_debug)]:
            if handler is not None:
                logger.removeHandler(handler)
                handler.close()


def deliver(d):
    return worker._deliver_outputs(d.job, d.cfg, d.run, srt_path=None, txt_path=d.txt,
                                   video_path=None, output_mode="txt", on_delivered=lambda: True)


def resume(d, monkeypatch, *, apply=True, payload=None):
    response = main.resume_job(d.job.name, payload or {})
    assert isinstance(response, dict) and response["status"] == "running", response
    (job_id, _, video, config), run = d.started[-1]
    assert config.get("_export_only") is True
    path = d.job / "config.json"
    write(path, dict(config, video_path=video))
    monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", run["run_id"])
    monkeypatch.setattr(sys, "argv", ["worker", str(path)])
    captured = io.StringIO()
    monkeypatch.setattr(worker, "_real_stdout", captured)
    old_stdout = sys.stdout
    try:
        worker.main()
    finally:
        sys.stdout = old_stdout
    events = [json.loads(line) for line in captured.getvalue().splitlines()]
    assert not any(e.get("percent") == 100 or e.get("detail") == "100%" for e in events)
    event = dict(events[-1], run_id=run["run_id"])
    if apply:
        main._handle_worker_terminal(job_id, event)
    return event


def test_numbered_file_is_owned_after_job_removed_but_reuse_is_never_a_creation(draft):
    d = draft
    outputs.ensure_output_folder(d.output)
    (d.output / d.txt.name).write_text("用户自己的内容", encoding="utf-8")
    assert deliver(d)
    path = d.output / "文稿 (2).txt"
    assert path.read_bytes() == d.txt.read_bytes()
    receipt = read(d.job / "delivered-output.json")
    assert receipt.get("files", {}).get("txt", {}).get("created") is True
    saved = receipt["files"]["txt"]
    info = path.stat()
    assert saved == dict(path=str(path), created=True, device=info.st_dev, file_id=info.st_ino,
                         size=info.st_size, mtime_ns=info.st_mtime_ns,
                         sha256=hashlib.sha256(d.txt.read_bytes()).hexdigest())
    d.cfg.update(_export_only=True, _resume_export_delivery=True)
    assert deliver(d)
    assert read(d.job / "delivered-output.json")["files"]["txt"]["created"] is False
    shutil.rmtree(d.job)
    assert outputs.owned_default_output(path) == saved
    assert outputs.owned_default_output(path.with_name("文稿.txt")) is None
    other = d.root / "also.txt"
    os.link(path, other)
    assert outputs.owned_default_output(path) is None
    other.unlink()
    path.write_bytes(b"x" * info.st_size)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert outputs.owned_default_output(path) is None


def test_preexisting_identical_file_has_no_owner_record(draft):
    d = draft
    outputs.ensure_output_folder(d.output)
    path = d.output / d.txt.name
    path.write_bytes(d.txt.read_bytes())
    assert deliver(d)
    assert read(d.job / "delivered-output.json").get("files", {}).get("txt", {}).get("created") is False
    assert not outputs.output_owner_path(path).exists()


@pytest.mark.parametrize("failure", ["delivered-output.json", "win310.json", "checkpoint.json", "meta.json"])
def test_after_landing_write_failures_never_redeliver_or_promise_success(draft, monkeypatch, failure):
    d = draft
    real_replace = os.replace
    def reject(source, target):
        if Path(target).name == failure and (failure != "meta.json" or read(Path(source))["status"] == "done"):
            err = OSError(28, "synthetic disk full sk-012345678901234567890123")
            err.winerror = 112
            raise err
        return real_replace(source, target)
    with monkeypatch.context() as faulty:
        faulty.setattr(os, "replace", reject)
        event = resume(d, faulty)
        target = d.output / d.txt.name
        assert target.read_bytes() == d.txt.read_bytes()
        job = main.JOBS[d.job.name]
        assert job["status"] == "error" and job["progress"] is None
        assert job["failure_kind"] == "project_record_save_failed" and job["resume_action"] == "save"
        assert job["delivery_status"] == "delivered" and job["can_show_output_folder"]
        assert job["output_ready"] is False
        main._sync_job_from_worker_exit(d.job.name, event["run_id"], None, 0, event["type"])
        assert job["status"] == "error" and job["progress"] is None
    user = (d.logs / "user.log").read_text(encoding="utf-8")
    debug = (d.logs / "debug.log").read_text(encoding="utf-8")
    assert "已保存" in user and "补写" in user and str(target) in user
    assert "synthetic disk full" in debug and "112" in debug and event["run_id"] in debug
    assert "sk-012345678901234567890123" not in debug + user
    monkeypatch.setattr(worker, "_copy_with_progress", lambda *_: pytest.fail("不应重复复制已交付文件"))
    result = main.resume_job(d.job.name, {"savePath": str(d.root / "改过设置")})
    assert result["status"] in ("done", "running")
    if result["status"] == "running":
        assert main.JOBS[d.job.name]["progress"] is None
        assert main.JOBS[d.job.name]["stage"] == "copy"
        assert main.JOBS[d.job.name].get("failure_kind") is None
        assert not main.JOBS[d.job.name].get("error")
        monkeypatch.setattr(main, "resume_job", lambda *_: result)
        assert resume(d, monkeypatch)["type"] == "done"
    assert main.JOBS[d.job.name]["status"] == "done"
    assert main.JOBS[d.job.name]["progress"] == 100
    assert not (d.root / "改过设置" / d.txt.name).exists()


def test_bad_draft_cannot_resume_even_if_previous_round_offered_it(draft):
    d = draft
    d.meta.update(status="error", failure_kind="product_delivery_failed", resume_action="save",
                  export_id=d.run, actual_output_mode="txt")
    write(d.job / "meta.json", d.meta)
    (d.job / ".exports" / d.run / d.txt.name).write_bytes("换掉了".encode())
    assert not main.get_job(d.job.name)["state"]["actions"]["can_resume"]
    assert main.resume_job(d.job.name, {}).status_code == 409
    assert not d.started


def test_interrupted_before_any_draft_does_not_offer_pure_save(draft):
    d = draft
    folder = d.job / ".exports" / d.run
    (folder / "final.json").unlink()
    d.meta.update(status="interrupted", stage="copy")
    write(d.job / "meta.json", d.meta)
    assert main.get_job(d.job.name)["state"]["actions"]["resume_action"] != "save"
    assert main.resume_job(d.job.name, {}).status_code == 409
    assert not d.started


def test_receipt_rechecked_on_restart_even_when_done_was_persisted(draft, monkeypatch):
    d = draft
    assert resume(d, monkeypatch)["type"] == "done"
    assert read(d.job / "meta.json")["status"] == "done"
    (d.output / d.txt.name).write_bytes(b"user edit")
    meta = read(d.job / "meta.json")
    assert main._reconcile_job_status_on_disk(d.job, meta) == "error"
    assert meta["failure_kind"] == "unconfirmed_output" and not meta["output_ready"]
    assert (d.output / d.txt.name).read_bytes() == b"user edit"


def test_two_failed_rounds_append_one_explanation_each(draft, monkeypatch):
    d = draft
    def deny(*_):
        raise PermissionError(13, "synthetic denial")
    monkeypatch.setattr(worker, "_land_no_replace", deny)
    runs = []
    for _ in range(2):
        event = resume(d, monkeypatch)
        runs.append(event["run_id"])
        for _ in range(2):
            main._sync_job_from_worker_exit(d.job.name, event["run_id"], None, 0, "error")
        assert event["failure_kind"] == "product_delivery_failed" and event["resume_action"] == "save"
        assert event["delivery_status"] == "none"
        assert not (d.output / d.txt.name).exists()
    user = (d.logs / "user.log").read_text(encoding="utf-8").splitlines()
    debug = (d.logs / "debug.log").read_text(encoding="utf-8")
    assert len(user) == 2 and all("重试" in line or "继续保存" in line for line in user)
    assert len(set(runs)) == 2 and all(run in debug for run in runs)
    assert "PermissionError" in debug and "13" in debug


def test_uncorroborated_done_never_claims_full_progress(draft):
    d = draft
    main.JOBS[d.job.name] = dict(d.meta, id=d.job.name)
    main._handle_worker_terminal(d.job.name, dict(type="done", run_id=d.run, result_txt=str(d.txt)))
    job = main.JOBS[d.job.name]
    assert job["status"] == "error" and job["progress"] is None
    assert job["failure_kind"] == "unconfirmed_output"
    assert not job["output_ready"]


def prepare_mux(d):
    d.cfg.update(outputMode="mux")
    d.meta.update(actual_output_mode="mux")
    write(d.job / "meta.json", d.meta)
    video = d.job / "文稿_zh_sub.mp4"
    _write_probe_video(video)
    srt = d.job / "文稿.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n测试\n", encoding="utf-8")
    worker._remember_export_material(d.job, d.run, d.meta["file_hash"], [d.seg],
                                     output_mode="mux", srt_path=srt, video_path=video, video_audio="has_audio")
    return video, srt


def test_mux_interruption_only_copies_the_pending_subtitle(draft, monkeypatch):
    d = draft
    video, srt = prepare_mux(d)
    real_copy = worker._copy_with_progress
    def reject_subtitle(source, temporary):
        if source.suffix == ".srt":
            raise PermissionError(13, "subtitle")
        return real_copy(source, temporary)
    with monkeypatch.context() as first:
        first.setattr(worker, "_copy_with_progress", reject_subtitle)
        event = resume(d, first)
    assert event["failure_kind"] == "partial_delivery_failed" and event["delivery_status"] == "partial"
    assert (d.output / video.name).read_bytes() == video.read_bytes()
    def only_subtitle(source, temporary):
        assert source.suffix == ".srt"
        return real_copy(source, temporary)
    monkeypatch.setattr(worker, "_copy_with_progress", only_subtitle)
    assert resume(d, monkeypatch)["type"] == "done"
    assert (d.output / srt.name).read_bytes() == srt.read_bytes()
    files = read(d.job / "delivered-output.json")["files"]
    assert files["mux"]["created"] is False and files["srt"]["created"] is True


def test_pure_export_unexpected_exception_still_emits_one_clean_terminal(draft, monkeypatch):
    d = draft
    def reject(*_):
        print("direct print")
        raise RuntimeError("controlled")
    monkeypatch.setattr(worker, "_run_pure_export", reject)
    event = resume(d, monkeypatch)
    assert event["type"] == "error"
    assert event["stage"] in ("copy", "validate") and "controlled" not in event["message"]
    assert "controlled" in (d.logs / "debug.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("start", ["interrupted", "failed"])
def test_interrupted_repair_keeps_previous_location_across_rounds(draft, monkeypatch, start):
    d = draft
    assert deliver(d)
    job_id = d.job.name
    target = d.output / d.txt.name
    new = d.root / "用户另选的位置"
    payload = {"savePath": str(new)}
    assert main.get_job(job_id, require_fresh=True)["state"]["result"]["delivery_status"] == "delivered"
    if start == "failed":
        with monkeypatch.context() as lost:
            def deny(*args, **kwargs):
                raise PermissionError(13, "synthetic launch")
            lost.setattr(main.worker_manager, "start", deny)
            assert main.resume_job(job_id, payload).status_code == 500
    else:
        assert main.resume_job(job_id, payload)["status"] == "running"
        assert d.started[-1][0][-1]["_resume_delivered_files"]
        # 新轮次已经写入磁盘，子进程尚未来得及启动，模拟彻底重开。
        main.JOBS.clear()
        main.JOB_ID_TO_HASH.clear()
        main.GLOBAL_HASH_INDEX.clear()
    state = main.get_job(job_id, require_fresh=True)["state"]
    assert resume(d, monkeypatch, payload=payload)["type"] == "done"
    assert target.is_file() and not (new / target.name).exists()
    assert state["result"]["delivery_status"] == "delivered"
    assert state["result"]["can_show_output_folder"] and state["actions"]["resume_action"] == "save"
    last = read(d.job / "delivered-output.json")["files"]["txt"]
    assert last["path"] == str(target) and last["created"] is False


@pytest.mark.parametrize("entry", ["fresh", "plain", "drag"])
def test_same_process_forgets_done_when_output_was_moved(draft, monkeypatch, entry):
    d = draft
    assert resume(d, monkeypatch)["type"] == "done"
    job_id = d.job.name
    assert main.get_job(job_id, require_fresh=True)["state"]["percent"] == 100
    (d.output / d.txt.name).rename(d.root / "已移走.txt")
    existing = main.GLOBAL_HASH_INDEX[main.JOB_ID_TO_HASH[job_id]]
    if entry == "drag":
        state = main._handle_existing_job(existing, None, None, d.cfg)["state"]
    else:
        state = main.get_job(job_id, require_fresh=entry == "fresh")["state"]
    assert state["percent"] is None and state["status"] == "error"
    assert not state["result"]["output_ready"] and not state["result"]["can_show_output_folder"]
    assert main.JOBS[job_id]["status"] == existing["status"] == "error"
    assert main.JOBS[job_id]["progress"] is None
    main.JOBS.clear()
    assert main.get_job(job_id, require_fresh=True)["state"]["percent"] is None
    assert (d.root / "已移走.txt").read_bytes() == d.txt.read_bytes()


@pytest.mark.parametrize("attempts", [1, 2])
def test_repair_of_missing_default_owner_preserves_original_creation(draft, monkeypatch, attempts):
    d = draft
    path = d.output / d.txt.name
    def deny(*_):
        raise PermissionError(13, "synthetic owner failure")
    for _ in range(attempts):
        with monkeypatch.context() as faulty:
            faulty.setattr(outputs, "record_default_output", deny)
            event = resume(d, faulty)
            assert event["type"] == "error" and event["delivery_status"] == "delivered"
        assert path.read_bytes() == d.txt.read_bytes() and not outputs.owned_default_output(path)
    assert resume(d, monkeypatch)["type"] == "done"
    assert read(d.job / "delivered-output.json")["files"]["txt"]["created"] is False
    shutil.rmtree(d.job)
    assert outputs.owned_default_output(path) == outputs.output_file_receipt(path, created=True)


@pytest.mark.parametrize("preexisting", [True, False])
def test_repair_does_not_claim_reused_or_replaced_output(draft, monkeypatch, preexisting):
    d = draft
    path = d.output / d.txt.name
    if preexisting:
        outputs.ensure_output_folder(d.output)
        path.write_bytes(d.txt.read_bytes())
    def deny(*args, **kwargs):
        raise PermissionError(13, "synthetic failure")
    with monkeypatch.context() as faulty:
        faulty.setattr(outputs, "record_output_folder" if preexisting else "record_default_output", deny)
        event = resume(d, faulty)
        assert event["type"] == "error" and event["delivery_status"] == "delivered"
    if not preexisting:
        path.rename(d.root / "原文稿.txt")
        path.write_bytes(d.txt.read_bytes())
    assert resume(d, monkeypatch)["type"] == "done"
    assert read(d.job / "delivered-output.json")["files"]["txt"]["created"] is False
    assert not outputs.owned_default_output(path)
    assert not outputs.output_owner_path(path).exists()


@pytest.mark.parametrize("change", ["replace", "resize", "mtime", "link"])
def test_default_owner_rejects_a_change_while_hashing(draft, monkeypatch, change):
    d = draft
    assert deliver(d)
    path = d.output / d.txt.name
    digest = outputs.content_digest
    def change_after_read(candidate):
        result = digest(candidate)
        if candidate == path:
            if change == "replace":
                other = d.root / "替换.txt"
                other.write_bytes(path.read_bytes())
                other.replace(path)
            elif change == "resize":
                path.write_bytes(b"edited")
            elif change == "link":
                os.link(path, d.root / "other.txt")
            else:
                st = path.stat()
                os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2000000000))
        return result
    monkeypatch.setattr(outputs, "content_digest", change_after_read)
    assert outputs.owned_default_output(path) is None
    assert path.is_file()


@pytest.mark.parametrize("existing", [None, "", "用户文件"])
def test_lock_is_exclusive_and_only_new_lock_has_cleanup_proof(tmp_path, monkeypatch, existing):
    from backend import uninstall_inventory
    from backend.core.safe_archive import write_json_archive
    from test.test_win310_s5 import apply, data

    root = data.__wrapped__(tmp_path, monkeypatch)
    job = root / "jobs" / "a123456789"
    job.mkdir(parents=True)
    assert write_json_archive(job / "meta.json", {"run_id": "test"})
    lock = job / ".worker.lock"
    if existing is not None:
        lock.write_text(existing, encoding="utf-8")
    handle = worker._acquire_job_lock(job)
    assert handle is not None
    try:
        assert worker._acquire_job_lock(job) is None
    finally:
        worker._release_job_lock(handle)
    assert bool(runtime_paths.owned_data_file(lock)) is (existing is None)
    apply(uninstall_inventory.build_inventory())
    if existing is None:
        assert not lock.exists()
    else:
        assert lock.read_text(encoding="utf-8") == existing


def test_repeated_video_queries_do_not_hash_the_same_video_twice(draft, monkeypatch):
    d = draft
    video, srt = prepare_mux(d)
    assert resume(d, monkeypatch)["type"] == "done"
    digest = outputs.content_digest
    reads = []
    def observed(path):
        if path.suffix == ".mp4":
            reads.append(path)
        return digest(path)
    monkeypatch.setattr(outputs, "content_digest", observed)
    for _ in range(3):
        assert main.get_job(d.job.name)["state"]["percent"] == 100
    assert not reads
    assert main.get_job(d.job.name, require_fresh=True)["state"]["percent"] == 100
    assert sorted(reads) == sorted((video, d.output / video.name))
    (d.output / srt.name).rename(d.root / "已移走.srt")
    assert main.get_job(d.job.name)["state"]["percent"] is None


def test_pending_record_repair_survives_interrupted_partial_video_save(draft, monkeypatch):
    d = draft
    video, srt = prepare_mux(d)
    copy = worker._copy_with_progress
    def fail_subtitle(source, temp):
        if source.suffix == ".srt":
            raise PermissionError(13, "synthetic subtitle")
        return copy(source, temp)
    with monkeypatch.context() as faulty:
        faulty.setattr(worker, "_copy_with_progress", fail_subtitle)
        assert resume(d, faulty)["delivery_status"] == "partial"
    payload = {"savePath": str(d.root / "用户另选的位置")}
    assert main.resume_job(d.job.name, payload)["status"] == "running"
    main.JOBS.clear()
    main.GLOBAL_HASH_INDEX.clear()
    main.JOB_ID_TO_HASH.clear()
    state = main.get_job(d.job.name, require_fresh=True)["state"]
    assert state["result"]["delivery_status"] == "partial"
    def only_subtitle(source, temp):
        assert source.suffix == ".srt"
        return copy(source, temp)
    monkeypatch.setattr(worker, "_copy_with_progress", only_subtitle)
    assert resume(d, monkeypatch, payload=payload)["type"] == "done"
    assert (d.output / srt.name).read_bytes() == srt.read_bytes()
    assert (d.output / video.name).read_bytes() == video.read_bytes()
    assert not Path(payload["savePath"]).exists()


@pytest.fixture
def installed_job(tmp_path, monkeypatch):
    data = tmp_path.resolve() / "Data"
    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: data)
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda _: True)
    job = data / "jobs" / "a123456789"
    cache = job / "cache" / "abcdef012345"
    cache.mkdir(parents=True)
    write(job / "meta.json", {"run_id": "save", "source_path": str(job / "input.mp4")})
    return job


@pytest.mark.parametrize("cleanup", ["delivery", "settings"])
def test_installed_audio_cleanup_only_removes_its_own_unchanged_cache(installed_job, cleanup):
    job = installed_job
    paths = {}
    for name in ("generated", "unknown", "changed", "source", "shared", "linked"):
        path = job / "cache" / name / "audio.wav"
        path.parent.mkdir()
        paths[name] = path
        if name == "linked":
            path.symlink_to(paths["unknown"])
            continue
        path.write_bytes(b"abc")
        if name != "unknown":
            assert runtime_paths.record_managed_file(path)
    paths["changed"].write_bytes(b"xyz")
    os.link(paths["shared"], job / "also.wav")
    write(job / "meta.json", {"run_id": "save", "source_path": str(paths["source"])})
    if cleanup == "delivery":
        worker._cleanup_after_delivery(job)
    else:
        worker._invalidate_stale_caches(
            "transcribe", {"subtitles": "no"}, {"subtitles": "yes", "video_path": str(paths["source"])},
            worker.SETTING_STAGE, worker.STAGE_ORDER, {"extract_audio": list(map(str, paths.values()))},
            SimpleNamespace(save=lambda *a, **k: None))
    assert not paths["generated"].exists()
    assert paths["linked"].is_symlink()
    assert paths["changed"].read_bytes() == b"xyz"
    for name in ("source", "unknown", "shared"):
        assert paths[name].read_bytes() == b"abc"


def test_real_extraction_registers_only_new_wav_and_protects_legacy_tmp(installed_job):
    from backend.core import extractor
    job = installed_job
    source = job / "input.mp4"
    _write_probe_video(source)
    out = job / "cache/abcdef012345/audio.wav"
    old_part = out.with_name("audio.wav.tmp")
    old_part.write_bytes(b"personal")
    assert extractor.extract_audio(str(source), str(out)) == str(out)
    assert out.read_bytes().startswith(b"RIFF")
    assert runtime_paths.owned_data_file(out)
    assert not runtime_paths.owned_data_file(source)
    assert old_part.read_bytes() == b"personal"
    worker._cleanup_after_delivery(job)
    assert not out.exists() and source.is_file()
    assert old_part.read_bytes() == b"personal"


@pytest.mark.parametrize("occupant", ["first", "late", "link", "swapped_tmp"])
def test_installed_extract_never_claims_or_overwrites_foreign_file(installed_job, monkeypatch, occupant):
    from backend.core import extractor
    job = installed_job
    source = job / "input.mp4"
    source.write_bytes(b"source")
    out = job / "cache/abcdef012345/audio.wav"
    changed = []
    if occupant == "first":
        out.write_bytes(b"personal")
    if occupant == "link":
        out.symlink_to(source)
    def extract(cmd, **kwargs):
        temp = Path(cmd[-2])
        temp.write_bytes(b"generated")
        if occupant == "late":
            out.write_bytes(b"personal")
        if occupant == "swapped_tmp":
            other = temp.with_name("other")
            other.write_bytes(b"personal")
            other.replace(temp)
            changed.append(temp)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(extractor.subprocess, "run", extract)
    with pytest.raises((RuntimeError, ValueError, OSError)):
        extractor.extract_audio(str(source), str(out))
    if occupant == "swapped_tmp":
        assert changed[0].read_bytes() == b"personal" and not out.exists()
    elif occupant == "link":
        assert out.is_symlink() and source.read_bytes() == b"source"
    else:
        assert out.read_bytes() == b"personal"
    assert not runtime_paths.owned_data_file(out)


@pytest.mark.parametrize("moment", ["during", "after", "rename", "link"])
def test_part_is_preserved_if_another_writer_changes_it_in_place(installed_job, monkeypatch, moment):
    job = installed_job
    source = job / "文稿.txt"
    source.write_bytes(b"123456")
    target = job.parent.parent / source.name
    real_copy = worker._copy_with_progress
    def interrupt(src, dst):
        if moment == "during":
            dst.write(b"123")
            dst.flush()
        else:
            real_copy(src, dst)
        part, = target.parent.glob("*.part")
        if moment == "link":
            os.link(part, target.with_name("用户.txt"))
        elif moment != "rename":
            part.write_bytes(b"xyz" if moment == "during" else b"abcdef")
        if moment == "during":
            raise OSError("synthetic pause")
    def fail_rename(part, _):
        part.write_bytes(b"abcdef")
        raise PermissionError("synthetic rename")
    monkeypatch.setattr(worker, "_copy_with_progress", interrupt)
    monkeypatch.setattr(worker, "_land_no_replace", fail_rename)
    with pytest.raises(worker.DeliveryError):
        worker._deliver_one(job, "save", source, target)
    assert not target.exists()
    retained, = target.parent.glob("*.part")
    assert retained.read_bytes() == {"during": b"xyz", "link": b"123456"}.get(moment, b"abcdef")


@pytest.mark.parametrize("failure", ["during", "rename", "none"])
def test_ordinary_part_cleanup_does_not_reread_whole_media(installed_job, monkeypatch, failure):
    job = installed_job
    source = job / "output.mp4"
    source.write_bytes(b"synthetic output")
    target = job.parent.parent / source.name
    digest = worker._sha256_of
    reads = []
    def counted(path):
        reads.append(path)
        return digest(path)
    monkeypatch.setattr(worker, "_sha256_of", counted)
    def fail_copy(src, dst):
        dst.write(b"synthetic")
        raise OSError("interrupted")
    def fail_rename(*a):
        raise OSError("failed")
    if failure == "none":
        assert worker._deliver_one(job, "save", source, target) == target
    else:
        monkeypatch.setattr(worker, "_land_no_replace", fail_rename)
        if failure == "during":
            monkeypatch.setattr(worker, "_copy_with_progress", fail_copy)
        with pytest.raises(worker.DeliveryError):
            worker._deliver_one(job, "save", source, target)
    assert not list(target.parent.glob("*.part"))
    assert reads.count(source) == 1
    assert sum(path.suffix == ".part" for path in reads) <= 1


def test_worker_reports_actual_log_destinations(draft, monkeypatch):
    handler = worker.ManagedLogHandler
    def alternate(filename, **options):
        path = Path(filename)
        return handler(path.with_name("备用-" + path.name), **options)
    monkeypatch.setattr(worker, "ManagedLogHandler", alternate)
    user, debug = worker._setup_file_log(draft.job.name)
    worker._user_log.info("已保留原文件")
    assert Path(user) == draft.logs / "备用-user.log"
    assert Path(debug) == draft.logs / "备用-debug.log"
    assert "已保留原文件" in Path(user).read_text(encoding="utf-8")


def test_installed_unknown_audio_is_not_silently_reused(installed_job, monkeypatch):
    from backend.core import extractor
    job = installed_job
    source = job / "input.mp4"
    source.write_bytes(b"original")
    out = job / "cache/abcdef012345/audio.wav"
    out.write_bytes(b"unrelated")
    monkeypatch.setattr(extractor, "get_video_resolution", lambda _: (1, 1))
    monkeypatch.setattr(extractor, "has_audio_stream", lambda _: "has_audio")
    monkeypatch.setattr(worker, "extract_audio", lambda *_: pytest.fail("不可覆盖已有音频"))
    with pytest.raises(RuntimeError, match="已保留"):
        worker._step_extract_audio("start", str(source), str(out), {}, SimpleNamespace())
    assert out.read_bytes() == b"unrelated"
    assert source.read_bytes() == b"original"


def test_setting_change_keeps_original_named_in_previous_config(installed_job):
    path = installed_job / "cache/abcdef012345/audio.wav"
    path.write_bytes(b"input")
    assert runtime_paths.record_managed_file(path)
    worker._invalidate_stale_caches(
        "transcribe", {"subtitles": "no", "video_path": str(path)}, {"subtitles": "yes"},
        worker.SETTING_STAGE, worker.STAGE_ORDER, {"extract_audio": [str(path)]},
        SimpleNamespace(save=lambda *_a, **_kw: None))
    assert path.read_bytes() == b"input"


def close_worker_logs():
    for logger, name in [(worker._user_log, "_file_handler_user"), (logging.getLogger(), "_file_handler_debug")]:
        handler = getattr(worker, name)
        if handler is not None:
            logger.removeHandler(handler)
            handler.close()
            setattr(worker, name, None)


@pytest.fixture
def log_job(draft, monkeypatch):
    d = draft
    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: d.root)
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda _: True)
    monkeypatch.setattr(main, "JOBS_DIR", d.job.parent)
    for path in (d.job / "meta.json", d.txt, d.job / ".exports" / d.run / "final.json",
                 d.job / ".exports" / d.run / d.txt.name):
        assert runtime_paths.record_managed_file(path)
    d.logs.mkdir(parents=True)
    opened = []
    monkeypatch.setattr(main, "_open_with_default_app", opened.append)
    request = SimpleNamespace(headers={"host": "127.0.0.1", "x-video-subber-action": "open-job-log"})
    def reveal():
        result = main.open_job_log(d.job.name, request)
        return opened[-1] if result == {"ok": True} else None
    d.reveal = reveal
    return d


@pytest.mark.parametrize("close_first", [True, False])
@pytest.mark.parametrize("foreign", [True, False])
def test_final_status_failure_is_logged_once_before_and_after_worker_exit(log_job, monkeypatch, close_first, foreign):
    d = log_job
    original = os.replace
    if foreign:
        for name in ("user.log", "debug.log"):
            (d.logs / name).write_text("用户自放", encoding="utf-8")
    def deny_done(src, dst):
        if Path(dst) == d.job / "meta.json" and read(Path(src)).get("status") == "done":
            raise PermissionError(13, "synthetic status write")
        return original(src, dst)
    monkeypatch.setattr(os, "replace", deny_done)
    event = resume(d, monkeypatch, apply=False)
    assert event["type"] == "done"
    if close_first:
        close_worker_logs()
    state = main._handle_worker_terminal(d.job.name, event)
    assert state["status"] == "error" and state["result"]["delivery_status"] == "delivered"
    during = d.reveal()
    assert during and "补写" in during.read_text(encoding="utf-8")
    close_worker_logs()
    closed = d.reveal()
    for _ in range(2):
        state = main._sync_job_from_worker_exit(d.job.name, event["run_id"], None, 0, "done")
        assert state["status"] == "error" and state["percent"] is None
    files = [p for p in d.logs.glob("user*.log") if runtime_paths.owned_data_file(p)]
    lines = [line for path in files for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1 and "补写" in lines[0]
    assert d.reveal() == closed == during
    debug = "\n".join(path.read_text(encoding="utf-8") for path in d.logs.glob("debug*.log"))
    assert debug.count("synthetic status write") == 1 and event["run_id"] in debug
    if foreign:
        for name in ("user.log", "debug.log"):
            assert (d.logs / name).read_text(encoding="utf-8") == "用户自放"


@pytest.mark.parametrize("foreign", [True, False])
def test_user_log_available_before_close_and_after_moving_personal_file(log_job, monkeypatch, foreign):
    d = log_job
    personal = d.logs / "user.log"
    if foreign:
        personal.write_text("个人文件", encoding="utf-8")
    def fail(*_):
        raise PermissionError(13, "synthetic denial")
    monkeypatch.setattr(worker, "_land_no_replace", fail)
    runs = []
    for _ in range(2):
        event = resume(d, monkeypatch)
        runs.append(event["run_id"])
        target = Path(worker._file_handler_user.baseFilename)
        assert "重试" in target.read_text(encoding="utf-8")
        assert d.reveal() == target
        close_worker_logs()
        main._sync_job_from_worker_exit(d.job.name, event["run_id"], None, 0, event["type"])
        assert d.reveal() == target
        if foreign and len(runs) == 1:
            assert personal.read_text(encoding="utf-8") == "个人文件"
            personal.rename(d.root / "个人文件.log")
            assert d.reveal() == target
    assert len(set(runs)) == 2 and len(d.reveal().read_text(encoding="utf-8").splitlines()) == 2
    debug = "\n".join(path.read_text(encoding="utf-8") for path in d.logs.glob("debug*.log"))
    assert all(debug.count(run) == 1 for run in runs)
    target.write_text("后来放入的私人内容", encoding="utf-8")
    assert d.reveal() is None


@pytest.mark.parametrize("saved", [True, False])
def test_save_start_failure_logs_each_round_even_if_no_file_arrived(log_job, monkeypatch, saved):
    d = log_job
    def blocked(*a, **kw):
        raise PermissionError(13, "first attempt")
    with monkeypatch.context() as first:
        first.setattr(worker, "save_project" if saved else "_land_no_replace", blocked)
        event = resume(d, first)
        close_worker_logs()
        main._sync_job_from_worker_exit(d.job.name, event["run_id"], None, 0, "error")
    assert len(d.reveal().read_text(encoding="utf-8").splitlines()) == 1
    def failed_start(*a, **kw):
        err = OSError(5, "synthetic start failure token=hidden-test-value")
        err.winerror = 5
        raise err
    monkeypatch.setattr(main.worker_manager, "start", failed_start)
    assert main.resume_job(d.job.name, {}).status_code == 500
    meta = read(d.job / "meta.json")
    assert meta["run_id"] != event["run_id"] and meta["status"] == "error"
    lines = d.reveal().read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and d.txt.is_file()
    debug = "\n".join(path.read_text(encoding="utf-8") for path in d.logs.glob("debug*.log"))
    assert meta["run_id"] in debug and "启动续存" in debug and "winerror=5" in debug
    assert "hidden-test-value" not in debug


def test_user_log_close_failure_does_not_hide_terminal_status(monkeypatch):
    def failed_close():
        raise OSError(5, "log unavailable")
    event = io.StringIO()
    monkeypatch.setattr(worker, "_file_handler_user", SimpleNamespace(close=failed_close))
    monkeypatch.setattr(worker, "_real_stdout", event)
    worker.emit("error", message="文稿已生成，保存失败")
    assert json.loads(event.getvalue()) == {"type": "error", "message": "文稿已生成，保存失败"}
