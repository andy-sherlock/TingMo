"""有声词间空隙只随项目档和导出材料保存。"""

import hashlib
import json

import pytest

from backend import main, project_archive, worker
from backend.core.sound_map import SoundHint
from test.test_p367_worker_terminal_flow import _run_worker
from test.test_p562_export import _finish_started_worker, _job_with_bound_rows


CONFLICT = {"word_index": 0, "start": 1.0, "end": 4.0, "gap": 3.0, "voiced_total": 0.75}


def test_serializer_keeps_valid_gap_and_skips_invalid_neighbours():
    words = [
        {"end": "1.0"}, {"start": "4.0", "end": float("nan")},
        {"start": 7, "end": 12}, {"start": 11}, {"start": 14},
    ]
    conflicts = [
        SoundHint(index, "3.000", "0.750") for index in (-1, 4, True, "0", 1, 2, 3)
    ] + [
        SoundHint(0, "invalid", "0.750"), SoundHint(0, "3.000", "inf"),
        SoundHint(0, "3.000", "-0.1"), SoundHint(0, "3.000", "0.750"),
    ]
    result = worker._serialize_sound_conflicts(conflicts, words)
    assert result == [CONFLICT]
    assert type(result[0]["word_index"]) is int
    assert all(type(result[0][key]) is float for key in ("start", "end", "gap", "voiced_total"))


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({}, []), ({"sound_conflicts": None}, []), ({"sound_conflicts": (CONFLICT,)}, [CONFLICT]),
], ids=["omitted", "none", "populated"])
def test_project_archive_writes_a_list(kwargs, expected):
    segment = worker.Segment(0, 0.0, 1.0, "one")
    assert project_archive.save_project("job", "run", "a" * 64, [segment], lambda: True, **kwargs)
    project = json.loads(project_archive.project_path("job").read_text())
    assert project["version"] == 1
    assert project.get("sound_conflicts") == expected


@pytest.mark.parametrize("all_success", [True, False], ids=["delivered", "waiting-partial"])
def test_main_passes_computed_conflicts_to_project_and_export_record(tmp_path, monkeypatch, all_success):
    events, _, _ = _run_worker(monkeypatch, tmp_path, all_success=all_success,
                               output_mode="srt", with_voiced_gap=True)
    event = events[-1]
    assert event["type"] == ("done" if all_success else "partial")
    assert event["sound_reference"] == {"status": "used", "message": "", "reason_code": None}
    assert "sound_conflicts" not in event
    project = project_archive.project_path("job")
    if all_success:
        assert json.loads(project.read_text()).get("sound_conflicts") == [CONFLICT]
    else:
        assert not project.exists()
    record, = (tmp_path / "job" / ".exports").glob("*/final.json")
    assert json.loads(record.read_text()).get("sound_conflicts") == [CONFLICT]


@pytest.mark.parametrize("legacy", [False, True], ids=["with-conflicts", "old-record"])
def test_pure_export_restores_conflicts_and_accepts_original_layout_hash(tmp_path, monkeypatch, legacy):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False)
    path = job / "meta.json"
    meta = json.loads(path.read_text())
    source_hash, _, segments = worker._legacy_export_material(job, meta)
    segments[1].start, segments[1].end = 4.0, 5.0
    meta["failed_keys"] = [[segments[1].id, 4.0, 5.0]]
    for seg in segments:
        seg.words = [{"text": seg.text, "start": seg.start, "end": seg.end}]
    export_id = "a" * 32
    # 按旧格式独立算校验值。新字段不能让已有的拆屏资料失效。
    material = {"words": [seg.words for seg in segments], "sub_splits": []}
    old_hash = hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()
    record = {
        "version": 1, "job_id": job.name, "export_id": export_id, "output_mode": "srt",
        "source_sha256": source_hash, "task_identity": meta["file_hash"],
        "rows": worker._export_rows(segments), "has_original_groups": True,
        "layout_material_sha256": old_hash,
    }
    if not legacy:
        record["sound_conflicts"] = [CONFLICT]
    worker._save_export_record(job, meta["run_id"], export_id, record, pending=True)
    meta["export_id"] = export_id
    path.write_text(json.dumps(meta))

    assert main.resume_job(job.name, {})["status"] == "running"
    terminal = _finish_started_worker(job, started, monkeypatch)
    assert terminal["type"] == "partial" and terminal["output_ready"] is True
    assert terminal["export_layout_notice"] is False
    project = json.loads(project_archive.project_path(job.name).read_text())
    assert project.get("sound_conflicts") == ([] if legacy else [CONFLICT])
