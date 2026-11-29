"""全片参考写入真实快照及中断恢复；模型和任务均为本地替身。"""

import json
from pathlib import Path

import pytest

from backend import worker
from backend.translation import orchestrator
from backend.translation.base import LLMBackend


_SUMMARY = "视频中泰勒到达了。"
_TABLE_AND_SUMMARY = f"## 术语表\nTaylor → 泰勒\n## 内容摘要\n{_SUMMARY}"
_SUMMARY_ONLY = f"## 术语表\n无\n## 内容摘要\n{_SUMMARY}"
_TABLE_ONLY = "## 术语表\nTaylor → 泰勒\n"
_ANSWER = json.dumps({
    "subtitles": [{"index": 0, "text": "泰勒到了。"}],
    "terms": [], "observations": [], "unresolved_names": [],
}, ensure_ascii=False)


class _Checkpoint:
    def save(self, *_args, **_kwargs):
        pass


class _ScriptedLLM(LLMBackend):
    """仅替换模型调用；其余使用实际的翻译、参考和快照代码。"""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []

    @property
    def name(self):
        return "受控模型"

    @property
    def _api_url(self):
        return "https://example.invalid/v1/chat/completions"

    def _build_headers(self):
        return {}

    def _call_api_parse(self, _response):
        return ""

    def _call_api_raw(self, prompt, max_tokens=8192):
        if prompt.startswith("你是视频字幕预处理助手"):
            kind = "reference"
        elif prompt.startswith("## 内容摘要\n"):
            kind = "summary"
        elif "subtitles 为按本次" in prompt:
            kind = "translation"
        else:
            raise AssertionError("出现未安排的模型请求")
        self.calls.append((kind, prompt))
        assert self.steps, f"未安排的模型请求: {kind}"
        expected, answer = self.steps.pop(0)
        assert kind == expected, f"请求顺序不符: {kind}，预期 {expected}"
        if callable(answer):
            answer()
        return answer, {"usage": {}}


def _segments():
    return [worker.Segment(11, 0.0, 1.0, "Taylor arrived.")]


def _run_step(tmp_path, segments, *, context_aware=True):
    return worker._step_translate(
        "translate", segments, tmp_path / "translated.json", [{"platform": "fake"}],
        context_aware, {}, tmp_path, len(segments), _Checkpoint(), include_failure_details=True,
    )


def _stop_after_observing_snapshot(snapshot, observations, message):
    def stop():
        observations.append(json.loads(snapshot.read_text(encoding="utf-8")))
        raise SystemExit(message)

    return stop


@pytest.mark.parametrize(
    ("reference_reply", "has_table"),
    [(_TABLE_AND_SUMMARY, True), (_SUMMARY_ONLY, False)],
    ids=["table-and-summary", "summary-only"],
)
def test_saved_reference_survives_interrupt_before_first_translation(
    tmp_path, monkeypatch, reference_reply, has_table
):
    snapshot = tmp_path / ".snapshot.json"
    observed = []
    first = _ScriptedLLM([
        ("reference", reference_reply),
        ("translation", _stop_after_observing_snapshot(snapshot, observed, "首次翻译前中断")),
    ])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [first])

    with pytest.raises(SystemExit, match="首次翻译前中断"):
        _run_step(tmp_path, _segments())

    assert [kind for kind, _ in first.calls] == ["reference", "translation"]
    assert not first.steps
    saved = observed[0]
    assert saved["items"] == {}
    assert saved["source_bindings"] == [{"id": "11", "text": "Taylor arrived."}]
    assert saved["name_state"]["film_reference"] == {"summary": _SUMMARY, "has_table": has_table}
    expected_terms = [{"source": "Taylor", "target": "泰勒", "kind": "unknown"}] if has_table else []
    assert saved["name_state"]["terms"] == expected_terms

    resumed = _ScriptedLLM([("translation", _ANSWER)])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [resumed])
    segments = _segments()
    _run_step(tmp_path, segments)

    assert [kind for kind, _ in resumed.calls] == ["translation"]
    assert not resumed.steps
    prompt = resumed.calls[0][1]
    assert f"【内容摘要】{_SUMMARY}" in prompt
    assert ("Taylor → 泰勒" in prompt) is has_table
    assert segments[0].zh == "泰勒到了。"


def test_saved_table_and_attempt_precede_summary_request_and_survive_interrupt(tmp_path, monkeypatch):
    snapshot = tmp_path / ".snapshot.json"
    observed = []
    first = _ScriptedLLM([
        ("reference", _TABLE_ONLY),
        ("summary", _stop_after_observing_snapshot(snapshot, observed, "补简介时中断")),
    ])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [first])

    with pytest.raises(SystemExit, match="补简介时中断"):
        _run_step(tmp_path, _segments())

    assert [kind for kind, _ in first.calls] == ["reference", "summary"]
    assert not first.steps
    saved = observed[0]
    assert saved["items"] == {}
    assert saved["name_state"]["terms"] == [{"source": "Taylor", "target": "泰勒", "kind": "unknown"}]
    assert saved["name_state"]["film_reference"] == {"summary": "", "has_table": True}
    assert saved["name_state"]["attempts"]["summary"] == {"受控模型": True}

    resumed = _ScriptedLLM([("translation", _ANSWER)])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [resumed])
    segments = _segments()
    _run_step(tmp_path, segments)

    assert [kind for kind, _ in resumed.calls] == ["translation"]
    assert not resumed.steps
    assert "Taylor → 泰勒" in resumed.calls[0][1]
    assert "【内容摘要】" not in resumed.calls[0][1]
    assert segments[0].zh == "泰勒到了。"
    after = json.loads(snapshot.read_text(encoding="utf-8"))
    assert after["name_state"]["attempts"]["summary"] == {"受控模型": True}


@pytest.mark.parametrize(
    ("reference_reply", "purpose"),
    [("", "reference"), (_TABLE_ONLY, "summary")],
    ids=["reference-retry", "summary-retry"],
)
def test_snapshot_replace_failure_keeps_original_and_prevents_followup(
    tmp_path, monkeypatch, reference_reply, purpose
):
    segments = _segments()
    snapshot = tmp_path / ".snapshot.json"
    original = json.dumps({
        "refined_fingerprint": worker._segments_text_fingerprint(segments),
        "items": {},
    }, ensure_ascii=False).encode("utf-8")
    snapshot.write_bytes(original)
    model = _ScriptedLLM([("reference", reference_reply)])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [model])
    actual_replace = worker.os.replace
    attempted = []

    def fail_snapshot_replace(source, destination):
        if Path(destination) == snapshot:
            attempted.append(json.loads(Path(source).read_text(encoding="utf-8")))
            raise OSError("模拟快照替换失败")
        return actual_replace(source, destination)

    monkeypatch.setattr(worker.os, "replace", fail_snapshot_replace)
    with pytest.raises(OSError, match="模拟快照替换失败"):
        _run_step(tmp_path, segments)

    assert len(attempted) == 1
    if purpose == "summary":
        assert attempted[0]["name_state"]["terms"][0]["target"] == "泰勒"
        assert attempted[0]["name_state"]["film_reference"] == {"summary": "", "has_table": True}
    assert attempted[0]["name_state"]["attempts"][purpose] == {"受控模型": True}
    assert snapshot.read_bytes() == original
    assert [kind for kind, _ in model.calls] == ["reference"]
    assert not model.steps


def test_snapshot_archive_failure_keeps_original_and_prevents_model_call(tmp_path, monkeypatch):
    snapshot = tmp_path / ".snapshot.json"
    original = b'{"refined_fingerprint": "damaged",'
    snapshot.write_bytes(original)
    model = _ScriptedLLM([])
    built = []

    def build(_keys):
        built.append(True)
        return [model]

    monkeypatch.setattr(orchestrator, "_build_llm_backends", build)
    actual_mkstemp = worker.tempfile.mkstemp
    attempted = []

    def fail_archive_creation(*args, **kwargs):
        if Path(kwargs.get("dir", "")) == tmp_path / "snapshot-archives":
            attempted.append(True)
            raise OSError("模拟快照存档失败")
        return actual_mkstemp(*args, **kwargs)

    monkeypatch.setattr(worker.tempfile, "mkstemp", fail_archive_creation)
    with pytest.raises(OSError, match="模拟快照存档失败"):
        _run_step(tmp_path, _segments())

    assert attempted == [True]
    assert snapshot.read_bytes() == original
    assert built == [] and model.calls == []


def test_name_followup_snapshot_failure_keeps_subtitle_and_prevents_followup(tmp_path, monkeypatch):
    snapshot = tmp_path / ".snapshot.json"
    answer = json.dumps({
        "subtitles": [{"index": 0, "text": "泰勒到了。"}],
        "terms": [], "observations": [], "unresolved_names": ["Taylor"],
    }, ensure_ascii=False)
    model = _ScriptedLLM([("translation", answer)])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [model])
    actual_replace = worker.os.replace
    before_failure = []

    def fail_name_attempt(source, destination):
        if Path(destination) == snapshot:
            pending = json.loads(Path(source).read_text(encoding="utf-8"))
            if pending["name_state"]["attempts"].get("names"):
                before_failure.append(snapshot.read_bytes())
                raise OSError("模拟漏名补问前保存失败")
        return actual_replace(source, destination)

    monkeypatch.setattr(worker.os, "replace", fail_name_attempt)
    with pytest.raises(OSError, match="模拟漏名补问前保存失败"):
        _run_step(tmp_path, _segments(), context_aware=False)

    assert before_failure and snapshot.read_bytes() == before_failure[0]
    saved = json.loads(snapshot.read_text(encoding="utf-8"))
    assert saved["items"] == {"11": "泰勒到了。"}
    assert not saved["name_state"]["attempts"].get("names")
    assert [kind for kind, _ in model.calls] == ["translation"]


def test_per_segment_mode_does_not_send_a_restored_full_film_summary(tmp_path, monkeypatch):
    segments = _segments()
    snapshot = tmp_path / ".snapshot.json"
    state = worker._empty_translation_name_state()
    state["terms"] = [{"source": "Taylor", "target": "泰勒", "kind": "unknown"}]
    state["film_reference"] = {"summary": _SUMMARY, "has_table": True}
    worker._write_translation_snapshot(
        snapshot, {}, worker._segments_text_fingerprint(segments), name_state=state,
        source_bindings=[{"id": str(segment.id), "text": segment.text} for segment in segments],
    )
    model = _ScriptedLLM([("translation", _ANSWER)])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [model])

    _run_step(tmp_path, segments, context_aware=False)

    assert [kind for kind, _ in model.calls] == ["translation"]
    assert _SUMMARY not in model.calls[0][1]
    assert "Taylor → 泰勒" in model.calls[0][1]
    assert segments[0].zh == "泰勒到了。"
