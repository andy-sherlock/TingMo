"""本批名称状态、快照及提醒的真实后端入口回归。"""

import json

import pytest

from backend import worker
from backend.core.checkpoint import UnsafeCachePath


class _Checkpoint:
    def save(self, *args, **kwargs):
        pass


def _empty_name_state():
    return {
        "terms": [], "observations": {}, "attempts": {},
        "warnings": {
            "name_mismatch": False,
            "reference_missing": False,
            "name_data_damaged": False,
        },
    }


def _segment(identifier=11, text="Taylor is here"):
    return worker.Segment(identifier, 0.0, 1.0, text)


def _step(tmp_path, segments, *, config=None):
    return worker._step_translate(
        "translate", segments, tmp_path / "translated.json", [], False,
        config or {}, tmp_path, len(segments), _Checkpoint(),
        include_failure_details=True,
    )


def test_snapshot_ignores_preexisting_fixed_temp_symlink(tmp_path):
    snapshot = tmp_path / ".snapshot.json"
    victim = tmp_path / "user-document.txt"
    victim.write_text("原始文件", encoding="utf-8")
    snapshot.with_name(snapshot.name + ".tmp").symlink_to(victim)

    worker._write_translation_snapshot(snapshot, {4: "译文"}, "fingerprint")

    assert victim.read_text(encoding="utf-8") == "原始文件"
    assert not snapshot.is_symlink()
    assert json.loads(snapshot.read_text(encoding="utf-8"))["items"] == {"4": "译文"}


def test_snapshot_refuses_symlink_as_existing_snapshot(tmp_path):
    victim = tmp_path / "user-document.txt"
    victim.write_text("原始文件", encoding="utf-8")
    snapshot = tmp_path / ".snapshot.json"
    snapshot.symlink_to(victim)

    with pytest.raises(UnsafeCachePath):
        worker._read_translation_snapshot(snapshot, "fingerprint")
    with pytest.raises(UnsafeCachePath):
        worker._write_translation_snapshot(snapshot, {4: "译文"}, "fingerprint")
    assert victim.read_text(encoding="utf-8") == "原始文件"


def test_worker_saves_name_and_each_subtitle_with_only_its_own_evidence(
    tmp_path, monkeypatch
):
    from backend.translation import orchestrator

    segments = [_segment(11), _segment(25, "Taylor leaves")]
    snapshot = tmp_path / ".snapshot.json"

    def fake_translate(**kwargs):
        name_state = kwargs["name_state"]
        name_state["terms"].append({
            "source": "Taylor", "target": "泰勒", "kind": "person",
        })
        kwargs["name_state_callback"]()
        before = json.loads(snapshot.read_text(encoding="utf-8"))
        assert before["items"] == {}
        assert before["name_state"]["observations"] == {}
        kwargs["name_item_callback"](
            1, "泰勒离开", True, False,
            [{"source": "Taylor", "used": "泰勒", "kind": "person"}],
        )
        saved = json.loads(snapshot.read_text(encoding="utf-8"))
        assert saved["items"] == {"25": "泰勒离开"}
        assert saved["name_state"]["observations"] == {
            "25": [{"source": "Taylor", "used": "泰勒", "kind": "person"}]
        }
        return ["泰勒在这里", "泰勒离开"], [], None, {}, {}

    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", fake_translate)
    _step(tmp_path, segments)
    assert [s.zh for s in segments] == ["泰勒在这里", "泰勒离开"]


def test_invalid_snapshot_is_archived_before_next_translation(tmp_path, monkeypatch):
    from backend.translation import orchestrator

    snapshot = tmp_path / ".snapshot.json"
    original = b'{"unfinished":'
    snapshot.write_bytes(original)
    observed = []

    def fake_translate(**kwargs):
        archived = [p for p in tmp_path.rglob("*")
                    if p.is_file() and p != snapshot and p.read_bytes() == original]
        observed.append(bool(archived))
        return ["泰勒在这里"], [], None, {}, {}

    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", fake_translate)
    _step(tmp_path, [_segment()])
    assert observed == [True]
    assert any(p.is_file() and p != snapshot and p.read_bytes() == original
               for p in tmp_path.rglob("*"))


def test_corrupt_name_data_preserves_verified_translation_and_warns(tmp_path):
    segment = _segment()
    snapshot = tmp_path / ".snapshot.json"
    snapshot.write_text(json.dumps({
        "refined_fingerprint": worker._segments_text_fingerprint([segment]),
        "items": {"11": "泰勒在这里"},
        "source_bindings": [{"id": "11", "text": segment.text}],
        "name_state": {"terms": "损坏的名称表"},
    }, ensure_ascii=False), encoding="utf-8")

    result = _step(tmp_path, [segment])

    assert segment.zh == "泰勒在这里"
    assert result[4]["name_data_damaged"] is True


def test_changed_id_on_new_snapshot_is_archived_and_old_translation_not_reused(
    tmp_path, monkeypatch
):
    from backend.translation import orchestrator

    previous = _segment(11)
    current = _segment(25)
    snapshot = tmp_path / ".snapshot.json"
    data = {
        "refined_fingerprint": worker._segments_text_fingerprint([previous]),
        "items": {"11": "旧译文"},
        "source_bindings": [{"id": "11", "text": previous.text}],
        "name_state": _empty_name_state(),
    }
    original = json.dumps(data, ensure_ascii=False).encode()
    snapshot.write_bytes(original)
    sent = []

    def fake_translate(**kwargs):
        sent.extend(kwargs["texts"])
        assert any(p.is_file() and p != snapshot and p.read_bytes() == original
                   for p in tmp_path.rglob("*"))
        return ["新译文"], [], None, {}, {}

    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", fake_translate)
    _step(tmp_path, [current])
    assert sent == [current.text]
    assert current.zh == "新译文"
