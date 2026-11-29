"""V3.09 收口热修的离线回归。"""

import json
import os
import select
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import config_manager, main, worker
from backend.core import safe_archive, video_downloader
from backend.core.checkpoint import Checkpoint
from backend.translation import orchestrator
from backend.translation.base import TranslationResult
from backend.worker_manager import WorkerManager


@pytest.mark.parametrize(("http_on", "https_on", "expected"), [
    (0, 0, None),
    (1, 0, "http://127.0.0.1:8080"),
    (0, 1, "http://127.0.0.1:8443"),
])
def test_macos_proxy_requires_an_enabled_entry(monkeypatch, http_on, https_on, expected):
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setattr(video_downloader.platform, "system", lambda: "Darwin")
    raw = f"""
    <dictionary> {{
      HTTPEnable : {http_on}
      HTTPPort : 8080
      HTTPProxy : 127.0.0.1
      HTTPSEnable : {https_on}
      HTTPSPort : 8443
      HTTPSProxy : 127.0.0.1
    }}
    """
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=raw))
    assert video_downloader._detect_system_proxy() == expected


@pytest.mark.skipif(os.name == "nt", reason="独立 Unix 进程组")
@pytest.mark.parametrize("stop", ["cancel", "shutdown_all"])
def test_stop_kills_the_real_worker_and_its_child(tmp_path, monkeypatch, stop):
    monkeypatch.setattr("backend.worker_manager.check_ffmpeg", lambda: {})
    popen = subprocess.Popen
    pidfile = tmp_path / "child.pid"
    read_end, write_end = os.pipe()
    script = (
        "import subprocess, sys, time; from pathlib import Path; "
        "child = subprocess.Popen(['/bin/sleep', '60'], pass_fds=(int(sys.argv[2]),)); "
        "ready = Path(sys.argv[1]); draft = ready.with_suffix('.tmp'); "
        "draft.write_text(str(child.pid)); draft.replace(ready); time.sleep(60)"
    )
    launched = []

    def start_worker(argv, **kwargs):
        assert argv[1:3] == ["-m", "backend.worker"]
        proc = popen([sys.executable, "-c", script, str(pidfile), str(write_end)],
                     pass_fds=(write_end,), **kwargs)
        launched.append(proc)
        return proc

    manager = WorkerManager()
    child = None
    try:
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "Popen", start_worker)
            manager.start("sample", tmp_path, "", {})

        os.close(write_end)
        write_end = None
        deadline = time.monotonic() + 5
        while not pidfile.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        child = int(pidfile.read_text())
        if stop == "cancel":
            manager.cancel("sample")
        else:
            manager.shutdown_all()

        readable, _, _ = select.select([read_end], [], [], 2)
        assert readable and os.read(read_end, 1) == b"", "停止后子进程仍持有管道"
        child = None
        assert launched[0].wait(timeout=2) == -signal.SIGKILL
    finally:
        os.close(read_end)
        if write_end is not None:
            os.close(write_end)
        if child is not None:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for proc in launched:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=2)


def _fail_replace(monkeypatch, target):
    replace = os.replace

    def try_replace(source, destination):
        if Path(destination) == target:
            raise OSError("模拟无法替换文件")
        return replace(source, destination)

    monkeypatch.setattr(safe_archive.os, "replace", try_replace)


def test_main_settings_keep_plaintext_private_and_rollback_failed_save(monkeypatch, tmp_path):
    path = tmp_path / "config.json"
    monkeypatch.setattr(config_manager, "CONFIG_PATH", path)
    keys = [{"key": "local-test-credential", "platform": "custom"}]
    config_manager.save_config({"apiKeys": keys})
    old = path.read_bytes()
    assert json.loads(old)["apiKeys"] == keys
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    _fail_replace(monkeypatch, path)
    client = TestClient(main.app, raise_server_exceptions=False)
    assert client.put("/api/config", json={"apiKeys": [{"key": "should-not-replace"}]}).status_code >= 500
    assert path.read_bytes() == old
    assert config_manager.load_config()["apiKeys"] == keys


def test_failed_permission_change_never_replaces_an_existing_archive(monkeypatch, tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"old": true}')
    def reject_chmod(*args):
        raise PermissionError("模拟不能设置权限")

    monkeypatch.setattr(safe_archive.os, "chmod", reject_chmod)
    assert not safe_archive.write_json_archive(path, {"new": True}, chmod=0o600)
    assert json.loads(path.read_text()) == {"old": True}


def test_task_configuration_strips_keys_and_uses_atomic_write(monkeypatch, tmp_path):
    class FakeProcess:
        stdout = ()
        stderr = ()

        def wait(self):
            return 0

    started = []
    monkeypatch.setattr("backend.worker_manager.check_ffmpeg", lambda: {})
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: started.append(args) or FakeProcess())
    manager = WorkerManager()
    path = tmp_path / "config.json"
    manager.start("task", tmp_path, "source.mp4", {"model": "large-v2", "apiKeys": [{"key": "job-test"}]})
    assert json.loads(path.read_text()) == {"model": "large-v2", "video_path": "source.mp4"}
    assert len(started) == 1
    old = path.read_bytes()
    _fail_replace(monkeypatch, path)
    with pytest.raises(OSError):
        manager.start("other", tmp_path, "other.mp4", {})
    assert path.read_bytes() == old
    assert len(started) == 1


def test_worker_reads_main_keys_but_acceptance_and_explicit_keys_do_not(monkeypatch, tmp_path):
    monkeypatch.setattr(config_manager, "CONFIG_PATH", tmp_path / "config.json")
    keys = [{"key": "local-test-credential", "platform": "custom"}]
    config_manager.save_config({"apiKeys": keys})
    assert worker._api_keys_for_run({}) == keys
    assert worker._api_keys_for_run({"_partial_retry": True}) == keys
    monkeypatch.setattr(config_manager, "load_config", lambda: pytest.fail("不应读取主设置"))
    assert worker._api_keys_for_run({"_accept_partial": True, "apiKeys": keys}) == []
    assert worker._api_keys_for_run({"apiKeys": []}) == []
    assert worker._api_keys_for_run({"apiKeys": keys}) == keys


@pytest.mark.parametrize("retry", [False, True])
def test_translation_save_failure_preserves_history_and_does_not_advance(
    retry, tmp_path, monkeypatch,
):
    path = tmp_path / "translated.json"
    segment = worker.Segment(1, 0, 1, "A short sentence.")
    cp = Checkpoint(str(tmp_path / "checkpoint.json"), "source.mp4")
    cp.save("transcribe")
    before = cp.path.read_bytes()
    if retry:
        path.write_text(json.dumps([{
            "id": 1, "start": 0, "end": 1, "text": segment.text, "zh": "[翻译失败]",
        }], ensure_ascii=False))
    existing = path.read_bytes() if retry else None
    monkeypatch.setattr(orchestrator, "translate_with_orchestrator",
                        lambda **kw: (["这是一句译文。"], [], None, {}, {}))
    _fail_replace(monkeypatch, path)
    with pytest.raises(OSError):
        worker._step_translate("transcribe", [segment], path, [], False,
                               {"_partial_retry": retry}, tmp_path, 1, cp)
    assert cp.path.read_bytes() == before
    assert (path.read_bytes() if path.exists() else None) == existing


def test_checkpoint_writes_no_keys_at_translation(tmp_path, monkeypatch):
    cp = Checkpoint(str(tmp_path / "checkpoint.json"), "source.mp4")
    path = tmp_path / "translated.json"
    segment = worker.Segment(1, 0, 1, "A short sentence.")
    monkeypatch.setattr(orchestrator, "translate_with_orchestrator",
                        lambda **kw: (["这是一句译文。"], [], None, {}, {}))
    worker._step_translate("transcribe", [segment], path, [], False,
                           {"apiKeys": [{"key": "checkpoint-test"}], "model": "large-v2"},
                           tmp_path, 1, cp)
    assert json.loads(cp.path.read_text())["meta"] == {"model": "large-v2"}
    assert json.loads(path.read_text())[0]["zh"] == "这是一句译文。"


def test_old_meta_status_write_drops_key_but_preserves_task_fields(tmp_path):
    path = tmp_path / "meta.json"
    payload = {"status": "error", "config": {"model": "large-v2", "apiKeys": [{"key": "old-task-test"}]}}
    main._write_json_atomic(path, payload)
    assert json.loads(path.read_text()) == {"status": "error", "config": {"model": "large-v2"}}
    assert payload["config"]["apiKeys"], "仅过滤任务写盘，原有内存脱敏仍可用"


def test_cancel_accepts_symlink_ancestor_and_keeps_external_source(tmp_path, monkeypatch):
    actual = tmp_path / "actual"
    task = actual / "jobs" / "sample"
    task.mkdir(parents=True)
    link = tmp_path / "parent"
    link.symlink_to(actual, target_is_directory=True)
    monkeypatch.setattr(main, "JOBS_DIR", link / "jobs")
    original = tmp_path / "original.mp4"
    original.touch()
    meta = task / "meta.json"
    meta.write_text(json.dumps({"source_path": str(original)}))
    client = TestClient(main.app)
    assert client.delete("/api/jobs/sample").status_code == 200
    assert not meta.exists()
    assert original.exists()
    assert client.delete("/api/jobs/sample").status_code == 200


def test_cancel_validates_task_entry_before_stopping_worker(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (jobs / "linked").symlink_to(external, target_is_directory=True)
    monkeypatch.setattr(main, "JOBS_DIR", jobs)
    cancelled = []
    monkeypatch.setattr(main.worker_manager, "cancel", cancelled.append)
    client = TestClient(main.app)
    assert client.delete("/api/jobs/linked").status_code in (400, 404)
    for job_id in (".", "..", "child/../valid"):
        assert getattr(main.cancel_job(job_id), "status_code", 200) in (400, 404)
    assert cancelled == []


def test_single_sentence_uses_backup_after_two_empty_replies():
    calls = []

    class Backend:
        def __init__(self, name, failure_kind=None):
            self.name = name
            self.failure_kind = failure_kind

        def translate_batch(self, texts, **_kwargs):
            calls.append((self.name, list(texts)))
            return TranslationResult(
                [""] if self.failure_kind else ["这是备用模型的译文。"],
                self.name, failure_kind=self.failure_kind,
            )

    text = "This is one sentence."
    primary = Backend("primary", "empty_translation")
    backup = Backend("backup")
    translated, failed, *_ = orchestrator._translate_llm_per_batch(
        [text], [primary, backup], progress_callback=lambda *_: None,
        name_state=worker._empty_translation_name_state(),
    )
    assert (translated, failed) == (["这是备用模型的译文。"], [])
    assert calls == [("primary", [text]), ("primary", [text]), ("backup", [text])]


def test_macos_proxy_ignores_interface_overrides(monkeypatch):
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setattr(video_downloader.platform, "system", lambda: "Darwin")
    raw = """
    <dictionary> {
      HTTPEnable : 0
      HTTPPort : 8080
      HTTPProxy : 127.0.0.1
      __SCOPED__ : <dictionary> {
        en0 : <dictionary> {
          HTTPEnable : 1
          HTTPProxy : 127.0.0.1
          HTTPPort : 9999
        }
      }
    }
    """
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=raw))
    assert video_downloader._detect_system_proxy() is None
