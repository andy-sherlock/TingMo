"""只处理隔离的虚构安装目录，验证卸载依赖的写入证据。"""

import os
from pathlib import Path

import pytest

from backend import runtime_paths as paths
from backend.core.checkpoint import Checkpoint
from backend.core.safe_archive import write_json_archive


@pytest.fixture
def data(tmp_path, monkeypatch):
    base = tmp_path.resolve() / "听墨"
    (base / "App").mkdir(parents=True)
    root = base / "Data"
    root.mkdir()
    monkeypatch.setattr(paths, "installed_data_dir", lambda: root)
    monkeypatch.setattr(paths, "windows_path_is_private", lambda _: True)
    return root


def test_only_latest_application_write_is_owned(data):
    project = data / "projects" / "a.json"
    project.parent.mkdir()
    assert write_json_archive(project, {"demo": 1})
    old = paths.owned_data_file(project)
    assert old and old["created"] and old["path"] == str(project)
    assert write_json_archive(project, {"demo": 2})
    fresh = paths.owned_data_file(project)
    assert fresh and fresh["sha256"] != old["sha256"]
    times = project.stat()
    project.write_bytes(project.read_bytes().replace(b"2", b"3"))
    os.utime(project, ns=(times.st_atime_ns, times.st_mtime_ns))
    assert not paths.owned_data_file(project)


def test_checkpoint_copy_replacement_and_links(data):
    target = data / "jobs" / "a" / "checkpoint.json"
    Checkpoint(str(target), "", input_hash="a"*64).save("transcribe")
    assert paths.owned_data_file(target)
    replacement = target.with_name("other")
    replacement.write_bytes(target.read_bytes())
    stamp = target.stat().st_mtime_ns
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(target)
    assert not paths.owned_data_file(target)
    assert paths.record_managed_file(target)
    alias = target.with_name("alias")
    os.link(target, alias)
    assert not paths.owned_data_file(target)
    assert not paths.record_managed_file(alias)


def test_foreign_paths_and_untrusted_receipts_are_not_owned(data):
    outside = data.parent / "my-video.mp4"
    outside.write_bytes(b"mine")
    assert not paths.record_managed_file(outside)
    link = data / "jobs"
    link.symlink_to(outside.parent, target_is_directory=True)
    assert not paths.record_managed_file(link / outside.name)
    target = data / "config.json"
    assert write_json_archive(target, {"something": "example"})
    record = paths.data_owner_path(target)
    assert "example" not in record.read_text()
    record.write_text("foreign")
    assert not paths.owned_data_file(target)
    assert write_json_archive(target, {"something": "new"})
    assert record.read_text() == "foreign"
    assert not paths.owned_data_file(target)
    for directory in ("个人资料", "成品", ".output-owners"):
        folder = data / directory
        folder.mkdir()
        foreign = folder / "anything.json"
        assert write_json_archive(foreign, {"demo": 1})
        assert not paths.owned_data_file(foreign)


def test_unavailable_or_redirected_owner_folder_keeps_ordinary_write_safe(data):
    outside = data.parent / "untouched"
    outside.mkdir()
    (data / ".file-owners").symlink_to(outside, target_is_directory=True)
    path = data / "config.json"
    assert write_json_archive(path, {"demo": 1})
    assert not paths.owned_data_file(path)
    assert not list(outside.iterdir())


def test_development_files_not_registered(tmp_path):
    project = tmp_path / "projects" / "a.json"
    project.parent.mkdir()
    assert write_json_archive(project, {"demo": 1})
    assert paths.owned_data_file(project) is None
    assert list(tmp_path.iterdir()) == [project.parent]


def test_log_created_here_owned_but_preexisting_personal_log_not_claimed(data):
    import logging
    from backend import global_logs
    logs = data / "logs"
    logs.mkdir()
    user = logs / "user.log"
    user.write_bytes(b"private\n")
    try:
        global_logs.start_global_logging(logs)
        logging.getLogger("tingmo.user").info("测试普通消息")
    finally:
        global_logs.stop_global_logging()
    assert not paths.owned_data_file(user)
    assert user.read_bytes() == b"private\n"
    own = next(logs.glob("*_user.log"))
    assert "测试普通消息" in own.read_text()
    assert paths.owned_data_file(own)
    assert paths.owned_data_file(next(logs.glob("*_debug.log")))


def test_model_manifest_does_not_claim_personal_files(data, monkeypatch):
    from backend import model_registry, prepare_manager
    import importlib
    sdk = importlib.import_module("modelscope.hub.snapshot_download")
    target = data / "models" / "qwen_fa"
    monkeypatch.setattr(model_registry, "MODELS_ROOT", target.parent)
    monkeypatch.setattr(paths, "windows_path_is_private", lambda _: True)
    target.mkdir(parents=True)
    other = target / "personal.json"
    other.write_bytes(b"not a model")
    def download(**options):
        config = Path(options["local_dir"]) / "config.json"
        progress = options["progress_callbacks"][0]("config.json", 2)
        config.write_bytes(b"{}")
        progress.update(2)
        progress.end()
    monkeypatch.setattr(sdk, "snapshot_download", download)
    state = {}
    prepare_manager._download_registry_model("qwen_fa", state)
    assert state.get("progress") == 100
    assert paths.owned_data_file(target / "manifest.json")
    assert paths.owned_data_file(target / "config.json")
    assert other.read_bytes() == b"not a model"
    assert not paths.owned_data_file(other)


def test_runtime_files_checked_from_one_private_manifest(data):
    from backend import prepare_manager
    from threading import Event
    from zipfile import ZipFile
    root = data / "cuda-runtime" / "mock"
    target = root / "site-packages"
    target.mkdir(parents=True)
    with ZipFile(root / "demo.whl", "w") as z:
        z.writestr("torch/__init__.py", b"")
        z.writestr("torch/lib/small.dll", b"sample")
    foreign = target / "mine.txt"
    foreign.write_bytes(b"mine")
    items = prepare_manager._extract_cuda_wheel(root / "demo.whl", target, Event())
    manifest = root / "manifest.json"
    assert write_json_archive(manifest, {"files": items})
    records = paths.runtime_file_receipts(manifest)
    assert set(records) == {str(target / "torch/__init__.py"), str(target / "torch/lib/small.dll")}
    assert all(paths.verified_data_receipt(p, entry) for p, entry in records.items())
    changed = target / "torch/lib/small.dll"
    changed.write_bytes(b"edited")
    assert not paths.verified_data_receipt(changed, records[str(changed)])
    manifest.write_text("{}")
    assert not paths.runtime_file_receipts(manifest)


def test_replaced_or_edited_log_before_close_is_kept(data):
    from backend import global_logs
    logs = data / "logs"
    global_logs.start_global_logging(logs)
    try:
        debug = next(logs.glob("*_debug.log"))
        other = logs / "personal.log"
        other.write_bytes(b"personal")
        other.replace(debug)
        user = next(logs.glob("*_user.log"))
        user.write_bytes(b"user intervened")
    finally:
        global_logs.stop_global_logging()
    assert not paths.owned_data_file(debug)
    assert not paths.owned_data_file(user)


def test_rotated_logs_remain_verifiable_and_foreign_backup_is_kept(data):
    import logging
    from backend.global_logs import ManagedLogHandler
    log = data / "logs" / "a.log"
    log.parent.mkdir()
    handler = ManagedLogHandler(log, encoding="utf-8", maxBytes=9, backupCount=2)
    try:
        for msg in ("first", "second"):
            handler.emit(logging.makeLogRecord({"msg": msg}))
        first = log.with_suffix(".log.1")
        assert paths.owned_data_file(first)
        first.write_text("private")
        handler.emit(logging.makeLogRecord({"msg": "third"}))
        assert first.read_text() == "private"
    finally:
        handler.close()
    assert paths.owned_data_file(log)
    assert not paths.owned_data_file(first)


def test_installed_model_resolution_never_scans_personal_caches(data, monkeypatch):
    from backend import model_manager
    monkeypatch.setattr(model_manager, "MODEL_ROOT", data / "models" / "whisper")
    foreign = data.parent / "foreign"
    foreign.mkdir()
    monkeypatch.setattr(model_manager, "_legacy_modelscope_model_dir", lambda _: foreign)
    monkeypatch.setattr(model_manager, "_legacy_hf_model_dir", lambda _: foreign)
    assert not model_manager.is_model_loadable("large-v2", "faster")
    with pytest.raises(RuntimeError, match="下载模型"):
        model_manager.resolve_whisper_model_path("large-v2", "faster")


@pytest.mark.parametrize("changed", ["fresh", "edited", "replaced", "foreign_prefix"])
def test_partial_copy_cleanup_verifies_one_file(data, monkeypatch, changed):
    """模拟复制一半时窗口被关闭，且下一次启动前有人换了文件。"""
    import json
    from backend import worker
    job = data / "jobs" / "one"
    job.mkdir(parents=True)
    (job / "meta.json").write_text('{"run_id":"test"}')
    source = job / "a.txt"
    source.write_bytes(b"123456")
    output = data / "out"
    output.mkdir()
    captured = {}
    def interrupt(src, dst):
        assert hasattr(dst, "write")
        dst.write(b"123")
        dst.flush()
        record = json.loads((job / ".delivery-part.json").read_text())
        tmp, = output.glob(".tingmo-*.part")
        assert record["name"] == tmp.name and record["file_id"] == tmp.stat().st_ino
        captured["path"] = tmp
        raise OSError("合成中断")
    real_unlink = type(job).unlink
    def keep_tmp(path, *args, **kwargs):
        if path.suffix == ".part":
            raise PermissionError("模拟中断时临时件未清理")
        return real_unlink(path, *args, **kwargs)
    with monkeypatch.context() as fault:
        fault.setattr(worker, "_copy_with_progress", interrupt)
        fault.setattr(type(job), "unlink", keep_tmp)
        with pytest.raises(worker.DeliveryError):
            worker._deliver_one(job, "test", source, output / "a.txt")
    tmp = captured["path"]
    if changed == "edited":
        tmp.write_bytes(b"xyz")
    if changed == "replaced":
        new = output / "new"
        new.write_bytes(b"123")
        new.replace(tmp)
    other = tmp.with_name(worker._delivery_part_prefix(job) + "mine.part")
    other.write_bytes(b"user")
    if changed == "foreign_prefix":
        (job / ".delivery-part.json").write_text(json.dumps({"directory": str(output)}))
    worker._cleanup_recorded_delivery_part(job)
    assert other.read_bytes() == b"user"
    assert tmp.exists() == (changed != "fresh")


def test_file_swapped_at_copy_close_is_never_published_or_deleted(data, monkeypatch):
    from backend import worker
    job = data / "jobs" / "swap"
    job.mkdir(parents=True)
    (job / "meta.json").write_text('{"run_id":"test"}')
    source = job / "movie.txt"
    source.write_bytes(b"xyz")
    target = data / source.name
    original = worker._copy_with_progress
    def swap(src, dst):
        original(src, dst)
        part, = data.glob("*.part")
        foreign = data / "mine"
        foreign.write_bytes(b"xyz")
        foreign.replace(part)
    monkeypatch.setattr(worker, "_copy_with_progress", swap)
    with pytest.raises(worker.DeliveryError):
        worker._deliver_one(job, "test", source, target)
    assert not target.exists()
    kept, = data.glob("*.part")
    assert kept.read_bytes() == b"xyz"


def test_startup_preserves_unverified_user_log(data, monkeypatch):
    import asyncio
    from backend import main
    from types import SimpleNamespace
    logs = data / "logs"
    logs.mkdir(exist_ok=True)
    personal = logs / "job-personal.log"
    personal.write_text("my notes")
    version = data / ".version"
    version.write_text("my own version")
    monkeypatch.setattr(main, "LOG_DIR", logs)
    monkeypatch.setattr(main, "settings_root", lambda: data)
    monkeypatch.setattr(main, "legacy_data_root", lambda: data)
    monkeypatch.setattr(main, "start_global_logging", lambda *_: None)
    monkeypatch.setattr(main, "_scan_jobs_into_index", lambda: None)
    monkeypatch.setattr(main, "_startup_status", ("checking", None))
    monkeypatch.setattr(main.worker_manager, "set_main_loop", lambda *_: None)
    monkeypatch.setattr(main, "threading", SimpleNamespace(
        Thread=lambda **_: SimpleNamespace(start=lambda: None)))
    asyncio.run(main.startup())
    assert personal.read_text() == "my notes"
    assert version.read_text() == "my own version"
    assert not paths.owned_data_file(version)


def test_changed_product_after_record_error_does_not_offer_fake_repair(tmp_path, monkeypatch):
    from test.test_win310_s2 import draft, resume
    from backend import main
    from pathlib import Path
    scene = draft.__wrapped__(tmp_path, monkeypatch)
    d = next(scene)
    try:
        replace = os.replace
        def fail_receipt(src, dest):
            if Path(dest).name == "delivered-output.json":
                raise PermissionError("synthetic")
            replace(src, dest)
        with monkeypatch.context() as m:
            m.setattr(os, "replace", fail_receipt)
            resume(d, m)
        saved = d.output / d.txt.name
        assert main.get_job(d.job.name)["state"]["result"]["delivery_status"] == "delivered"
        saved.write_text("personal changes")
        state = main.get_job(d.job.name)["state"]
        assert state["result"].get("delivery_status") != "delivered"
        assert not state["result"]["can_show_output_folder"]
        assert state["actions"]["resume_action"] == "save"
        assert resume(d, monkeypatch)["type"] == "done"
        assert saved.read_text() == "personal changes"
        assert (d.output / "文稿 (2).txt").read_bytes() == d.txt.read_bytes()
    finally:
        scene.close()


def test_installed_task_removal_protects_unowned_and_modified_files_and_only_draft(data, monkeypatch):
    from backend import main
    job = data / "jobs" / "isolated"
    job.mkdir(parents=True)
    monkeypatch.setattr(main, "_job_roots", lambda: (job.parent,))
    monkeypatch.setattr(paths, "windows_path_is_private", lambda _: True)
    assert write_json_archive(job / "meta.json", {"run_id": "test", "status": "error"})
    mine = job / "cache" / "sub" / "user.txt"
    mine.parent.mkdir(parents=True)
    mine.write_text("mine")
    private = job / "movie.mp4"
    private.write_bytes(b"source")
    extra = job / "notes.json"
    assert write_json_archive(extra, {"v": 1})
    extra.write_text("edited")
    draft = job / ".exports" / "a" / "draft.txt"
    draft.parent.mkdir(parents=True)
    draft.write_text("only draft")
    assert paths.record_managed_file(draft)
    assert write_json_archive(job / "config.json", {"test": True})
    main._remove_job_files(job, job)
    assert mine.read_text() == "mine" and extra.read_text() == "edited"
    assert private.read_bytes() == b"source" and draft.read_text() == "only draft"
    assert not (job / "config.json").exists()


def test_installed_startup_never_clean_unverified_old_files(data, monkeypatch):
    from backend import main
    job = data / "jobs" / "sample"
    cache = job / "cache" / "1234"
    cache.mkdir(parents=True)
    assert write_json_archive(job / "meta.json", {"run_id": "sample", "status": "done"})
    file = cache / "translated.json"
    file.write_text("private")
    os.utime(file, (1, 1))
    monkeypatch.setattr(main, "JOBS_DIR", job.parent)
    main._cleanup_old_cache()
    assert file.read_text() == "private"


@pytest.mark.parametrize("change", ["swap", "shared"])
def test_changed_after_reading_managed_file_is_no_longer_owned(data, monkeypatch, change):
    target = data / "jobs" / "sample" / "meta.json"
    target.parent.mkdir(parents=True)
    assert write_json_archive(target, {"run": "demo"})
    assert paths.owned_data_file(target)
    read = paths.managed_receipt
    def after_read(path):
        value = read(path)
        if path == target:
            other = path.with_name("another")
            if change == "shared":
                os.link(path, other)
            else:
                other.write_text("private")
                other.replace(path)
        return value
    monkeypatch.setattr(paths, "managed_receipt", after_read)
    assert not paths.owned_data_file(target)


def test_job_removal_keeps_empty_folder_replaced_during_cleanup(data, monkeypatch):
    from backend import main
    job = data / "jobs" / "test"
    monkeypatch.setattr(main, "_job_roots", lambda: (job.parent,))
    monkeypatch.setattr(paths, "windows_path_is_private", lambda _: True)
    folder = job / "cache" / "internal"
    folder.mkdir(parents=True)
    owned = folder / "data.json"
    assert write_json_archive(job / "meta.json", {"status": "done"})
    assert write_json_archive(owned, {"v": 1})
    unlink = Path.unlink
    def swap_folder(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        if path == owned:
            folder.rename(data.parent / "detached")
            folder.mkdir()
    monkeypatch.setattr(Path, "unlink", swap_folder)
    main._remove_job_files(job, job)
    assert (data.parent / "detached").is_dir()
    assert folder.is_dir()


def test_automatic_cache_pruning_removes_only_proven_files(data):
    from backend.core.checkpoint import cleanup_old_versions
    base = data / "jobs" / "sample" / "cache"
    old = base / "123456789012"
    old.mkdir(parents=True)
    current = base / "999999999999"
    current.mkdir()
    assert write_json_archive(old / "done.json", {"ok": True})
    assert write_json_archive(old / "changed.json", {"ok": True})
    (old / "changed.json").write_text("mine")
    (old / "notes").write_text("never owned")
    os.utime(old, (1, 1))
    cleanup_old_versions(base, keep=1)
    assert current.is_dir() and not (old / "done.json").exists()
    assert (old / "changed.json").read_text() == "mine"
    assert (old / "notes").read_text() == "never owned"


@pytest.mark.parametrize("name", ["meta.json", "checkpoint.json", "projects/demo.json"])
def test_changed_task_record_not_replaced_by_a_retry(data, name):
    from backend import main
    job = data / "jobs" / "sample"
    target = data / name if name.startswith("projects/") else job / name
    target.parent.mkdir(parents=True)
    assert write_json_archive(target, {"old": True})
    target.write_text("mine")
    if name == "meta.json":
        with pytest.raises(OSError):
            main._write_json_atomic(target, {"new": True})
    elif name == "checkpoint.json":
        ck = Checkpoint(str(target), "", input_hash="b"*64)
        assert ck.load() == "start"
        with pytest.raises(OSError):
            ck.save("transcribe")
    else:
        from backend.project_archive import save_project, ProjectArchiveError
        with pytest.raises(ProjectArchiveError):
            save_project("demo", "new", "a"*64, [], lambda: True)
    assert target.read_text() == "mine"
    assert not paths.owned_data_file(target)


def test_temporary_record_name_is_not_taken_from_user(data):
    from backend import main
    target = data / "jobs" / "sample" / "meta.json"
    target.parent.mkdir(parents=True)
    mine = target.with_name("meta.json.tmp")
    mine.write_text("personal")
    main._write_json_atomic(target, {"status": "running"})
    main._write_json_atomic(target, {"status": "done"})
    assert mine.read_text() == "personal"
    assert paths.owned_data_file(target)


def test_discarding_unfinished_installed_task_leaves_personal_input(data):
    from backend import main
    folder = data / "jobs" / "incoming"
    folder.mkdir(parents=True)
    (folder / "original.mp4").write_bytes(b"keep")
    main._discard_prepared_job(folder, folder.parent / "existing")
    assert (folder / "original.mp4").read_bytes() == b"keep"
    empty = folder.parent / "nothing"
    empty.mkdir()
    main._discard_prepared_job(empty, folder)
    assert not empty.exists()


def test_parent_error_uses_new_log_and_reveals_it_if_name_taken(data, monkeypatch):
    from types import SimpleNamespace
    from backend import main
    job_id = "ababababab"
    job = data / "jobs" / job_id
    job.mkdir(parents=True)
    logs = data / "logs" / job_id
    logs.mkdir(parents=True)
    mine = logs / "user.log"
    mine.write_text("personal")
    monkeypatch.setattr(main, "LOG_DIR", logs.parent)
    monkeypatch.setattr(main, "JOBS", {job_id: {"error": "记录失败", "run_id": "demo"}})
    monkeypatch.setattr(main, "_validate_job_path", lambda job_id: job)
    seen = []
    monkeypatch.setattr(main, "_open_with_default_app", seen.append)
    main._ensure_error_user_log(job_id)
    main._ensure_error_user_log(job_id)
    main._log_status_error(job_id, "demo", OSError(13, "denied"))
    assert mine.read_text() == "personal"
    assert paths.owned_data_file(logs / "debug.log")
    req = SimpleNamespace(headers={"host": "127.0.0.1", "x-video-subber-action": "open-job-log"})
    assert main.open_job_log(job_id, req) == {"ok": True}
    assert seen == [logs / "user (2).log"]
    assert paths.owned_data_file(seen[0])
    assert seen[0].read_text().count("记录失败") == 1


@pytest.mark.parametrize("change", ["owned", "input", "shared", "shared_dir"])
def test_old_audio_cleanup_checks_source_and_current_access(data, monkeypatch, change):
    from backend import main
    job = data / "jobs" / "1234567890"
    filename = job / "cache" / "123456789012" / "audio.wav"
    filename.parent.mkdir(parents=True)
    filename.write_bytes(b"sample")
    os.utime(filename, (1, 1))
    assert paths.record_managed_file(filename)
    source = filename if change == "input" else data.parent / "original.mp4"
    assert write_json_archive(job / "meta.json", {"status": "done", "source_path": str(source)})
    shared = {"shared": filename, "shared_dir": filename.parent}.get(change)
    monkeypatch.setattr(paths, "windows_path_is_private", lambda p: p != shared)
    monkeypatch.setattr(main, "JOBS_DIR", job.parent)
    main._cleanup_old_cache()
    assert filename.exists() == (change != "owned")


@pytest.mark.parametrize("change", ["foreign", "modified", "shared"])
def test_transcript_recovery_keeps_unverified_file(data, monkeypatch, change):
    from backend import worker
    directory = data / "jobs" / "1234567890" / "cache" / "123456789012"
    directory.mkdir(parents=True)
    target = directory / "transcript.json"
    target.write_bytes(b"foreign")
    if change != "foreign":
        assert paths.record_managed_file(target)
    if change == "modified":
        target.write_bytes(b"edited")
    if change == "shared":
        monkeypatch.setattr(paths, "windows_path_is_private", lambda p: p != target)
    before = target.read_bytes()
    def interrupted(*args, **kwargs):
        raise RuntimeError("测试停止")
    monkeypatch.setattr("backend.core.extractor.get_video_duration", interrupted)
    monkeypatch.setattr(worker, "transcribe_v2", interrupted)
    with pytest.raises((RuntimeError, PermissionError)):
        worker._step_transcribe("start", str(directory / "audio.wav"), target,
                                "large-v2", "standard", directory, {}, None)
    assert target.read_bytes() == before


@pytest.mark.parametrize("mode", ["burn", "mux", "txt"])
def test_internal_product_conflict_does_not_destroy_personal_file(data, monkeypatch, mode):
    from backend import worker
    job = data / "jobs" / "1234567890"
    job.mkdir(parents=True)
    burn, mux, txt = job / "test_zh.mp4", job / "test_zh_sub.mp4", job / "test.txt"
    target = {"burn": burn, "mux": mux, "txt": txt}[mode]
    target.write_bytes(b"mine")
    monkeypatch.setattr(worker, "stderr_progress", lambda *_a, **_kw: None)
    monkeypatch.setattr(worker, "is_valid_media_file", lambda *_: False)
    def unexpected(*_a, **_kw):
        raise RuntimeError("写入前未识别冲突")
    monkeypatch.setattr(worker, "burn_subtitles", unexpected)
    monkeypatch.setattr(worker, "mux_subtitles", unexpected)
    monkeypatch.setattr(worker, "build_txt", unexpected)
    with pytest.raises((RuntimeError, PermissionError), match="保留"):
        if mode == "txt":
            worker._step_subtitle([], None, {}, "", "", False, "no", {}, 0, 0, txt_path=txt)
        else:
            worker._step_burn_or_mux(str(data.parent / "test.mp4"), "", "", str(burn), str(mux),
                                     mode == "burn", mode == "mux", {})
    assert target.read_bytes() == b"mine"


@pytest.mark.parametrize("suffix", [".txt", ".srt", ".ass", ".mp4"])
def test_task_output_preserves_a_new_collision_while_writing(data, suffix):
    job = data / "jobs" / "abcd123456"
    job.mkdir(parents=True)
    target = job / ("result" + suffix)
    with pytest.raises(PermissionError):
        with paths.task_output(target, video=suffix == ".mp4") as tmp:
            Path(tmp).write_bytes(b"synthetic")
            target.write_bytes(b"mine")
    assert target.read_bytes() == b"mine"
    assert not paths.owned_data_file(target)


def test_my_own_task_draft_can_be_regenerated(data):
    job = data / "jobs" / "abcd123456"
    job.mkdir(parents=True)
    path = job / "test.txt"
    for version in (b"first", b"second"):
        with paths.task_output(path) as tmp:
            Path(tmp).write_bytes(version)
        assert path.read_bytes() == version
        assert paths.owned_data_file(path)
    assert list(job.iterdir()) == [path]
