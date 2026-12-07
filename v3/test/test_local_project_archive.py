"""长期项目档经正式交付入口写入；测试全部使用临时应用根和受控模型。"""

import json
import shutil
from types import SimpleNamespace

import pytest

from backend import config_manager
from test import test_p367_worker_terminal_flow as flow


def test_exported_partial_archives_true_rows_and_survives_job_removal(
    tmp_path, monkeypatch
):
    events, _calls, _ck = flow._run_worker(monkeypatch, tmp_path, accept=True)
    assert any(
        data["type"] == "partial" and data.get("output_ready") for data in events
    )
    root = config_manager.CONFIG_PATH.parent / "projects"
    (archive,) = root.glob("*.json")
    data = json.loads(archive.read_text())
    assert data["project_id"] == archive.stem == "job"
    assert len(data["source_sha256"]) == 64 and data["run_id"]
    assert [(row["text"], row["translation"]) for row in data["sentences"]] == [
        ("one", "成功甲"),
        ("two", None),
    ]
    assert all(
        isinstance(row["uncertain"], bool) and row["end"] >= row["start"]
        for row in data["sentences"]
    )
    shutil.rmtree(tmp_path / "job")
    assert json.loads(archive.read_text()) == data


def test_waiting_partial_does_not_claim_a_final_project(tmp_path, monkeypatch):
    events, _calls, _ck = flow._run_worker(monkeypatch, tmp_path)
    assert any(
        data["type"] == "partial" and not data.get("output_ready") for data in events
    )
    assert not (config_manager.CONFIG_PATH.parent / "projects").exists()


def test_same_source_two_projects_and_same_id_only_replaced_on_success(tmp_path):
    from backend.project_archive import save_project, ProjectArchiveError

    rows = [
        SimpleNamespace(id=0, text="OK", zh="OK", start=0.0, end=0.9, uncertain=True)
    ]
    root = config_manager.CONFIG_PATH.parent / "projects"
    for project in ("first", "second"):
        assert save_project(project, "r1", "a" * 64, rows, lambda: True)
    first = json.loads((root / "first.json").read_text())
    assert (
        first["sentences"][0]["translation"] == "OK"
        and first["sentences"][0]["uncertain"]
    )
    assert (root / "second.json").is_file()
    rows[0].zh = "好了"
    assert not save_project("first", "stale", "a" * 64, rows, lambda: False)
    assert json.loads((root / "first.json").read_text()) == first
    rows[0].start = float("nan")
    with pytest.raises(ProjectArchiveError):
        save_project("first", "r2", "a" * 64, rows, lambda: True)
    assert json.loads((root / "first.json").read_text()) == first
    rows[0].start = 0
    assert save_project("first", "r2", "a" * 64, rows, lambda: True)
    assert json.loads((root / "first.json").read_text())["run_id"] == "r2"
    assert len(list(root.glob("*.json"))) == 2


def test_archive_failure_after_delivery_is_visible_and_keeps_output(
    tmp_path, monkeypatch
):
    (config_manager.CONFIG_PATH.parent).mkdir(parents=True, exist_ok=True)
    (config_manager.CONFIG_PATH.parent / "projects").write_text("blocked")
    events, _calls, _ck = flow._run_worker(monkeypatch, tmp_path, all_success=True)
    data = events[-1]
    assert (
        data["type"] == "error"
        and "任务记录" in data["message"]
        and "已保存" in data["message"]
    )
    from pathlib import Path

    assert Path(data["result_srt"]).is_file()
    assert not any(data["type"] == "done" for data in events)


def test_retained_original_stays_untranslated_across_fresh_cache_and_snapshot(
    monkeypatch, tmp_path
):
    from backend import worker, project_archive
    from backend.translation import orchestrator as orch
    from test.test_p392_translation_protocol import _CannedLLM

    monkeypatch.setattr(orch, "_build_llm_backends", lambda keys: [_CannedLLM("")])

    def segments():
        return [
            worker.Segment(i, i, i + 0.8, text)
            for i, text in enumerate(("Hello there.", "How are you?"))
        ]

    ck = SimpleNamespace(save=lambda *a, **k: None)
    path = tmp_path / "translated.json"
    for phase in ("fresh", "cache", "snapshot"):
        if phase == "snapshot":
            path.unlink()
        rows = segments()
        worker._step_translate(
            "translate", rows, path, [{"key": "test"}], False, {}, tmp_path, 2, ck
        )
        assert [s.zh for s in rows] == [s.text for s in rows]
        project_archive.save_project("same", "r", "a" * 64, rows, lambda: True)
        data = json.loads(
            (config_manager.CONFIG_PATH.parent / "projects/same.json").read_text()
        )
        assert [r["translation"] for r in data["sentences"]] == [None, None], phase


def test_legacy_equal_translation_is_retained_with_unknown_origin(tmp_path):
    from backend import worker, project_archive

    row = worker.Segment(0, 0.0, 1.0, "OK")
    path = tmp_path / "translated.json"
    path.write_text(
        json.dumps([{"id": 0, "start": 0, "end": 1, "text": "OK", "zh": "OK"}])
    )
    worker._step_translate(
        "translate",
        [row],
        path,
        [],
        False,
        {},
        tmp_path,
        1,
        SimpleNamespace(save=lambda *a, **k: None),
    )
    project_archive.save_project("old", "r", "a" * 64, [row], lambda: True)
    saved = json.loads(
        (config_manager.CONFIG_PATH.parent / "projects/old.json").read_text()
    )["sentences"][0]
    assert saved["translation"] == "OK" and saved["translation_status"] == "unverified"


def test_ordinary_new_job_never_reuses_archived_project_id(monkeypatch, tmp_path):
    from backend import main

    root = config_manager.CONFIG_PATH.parent / "projects"
    root.mkdir(parents=True, exist_ok=True)
    (root / "1111111111.json").write_text('{"old":true}')
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    ids = iter(["1111111111", "2222222222"])
    monkeypatch.setattr(main.uuid, "uuid4", lambda: SimpleNamespace(hex=next(ids)))
    key, folder = main._new_job_dir()
    assert key == "2222222222" and folder.is_dir()
    assert json.loads((root / "1111111111.json").read_text()) == {"old": True}
