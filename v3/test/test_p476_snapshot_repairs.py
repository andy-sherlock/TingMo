"""损坏的名称状态和新版快照须保住可恢复的用户进度。"""

import copy
import json

import pytest

from backend import worker
from backend.translation import orchestrator
from backend.translation.base import LLMBackend


class _Checkpoint:
    def save(self, *_args, **_kwargs):
        pass


class _ScriptedLLM(LLMBackend):
    """模拟实际模型入口；不会连接网络。"""

    def __init__(self):
        self.prompts = []
        self.seen_attempts = []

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

    def translate_batch(self, texts, source_lang="auto", target_lang="zh", context="", *, name_state=None):
        self.seen_attempts.append(copy.deepcopy(name_state["attempts"]))
        return super().translate_batch(texts, source_lang, target_lang, context, name_state=name_state)

    def _call_api_raw(self, prompt, max_tokens=8192):
        self.prompts.append(prompt)
        if len(self.prompts) == 1:
            answer = {
                "subtitles": [{"index": 0, "text": "泰勒离开了。"}],
                "terms": [],
                "observations": [],
                "unresolved_names": ["Taylor"],
            }
        else:
            # 如意外重复补问，也只返回空表；不能使测试发起外网请求。
            answer = {"terms": []}
        return json.dumps(answer, ensure_ascii=False), {"usage": {}}


def _segments():
    return [
        worker.Segment(11, 0.0, 1.0, "Taylor arrived."),
        worker.Segment(25, 1.0, 2.0, "Taylor left."),
    ]


def _name_state():
    return {
        "terms": [], "observations": {}, "attempts": {},
        "warnings": {
            "name_mismatch": False,
            "reference_missing": False,
            "name_data_damaged": False,
        },
    }


def _payload(segments, items, name_state):
    return {
        "refined_fingerprint": worker._segments_text_fingerprint(segments),
        "items": items,
        "source_bindings": [{"id": str(s.id), "text": s.text} for s in segments],
        "name_state": name_state,
    }


def _run_step(tmp_path, segments):
    return worker._step_translate(
        "translate", segments, tmp_path / "translated.json", [{"platform": "fake"}],
        False, {}, tmp_path, len(segments), _Checkpoint(),
        include_failure_details=True,
    )


def test_damaged_name_table_keeps_valid_attempts_and_does_not_repeat_followup(
    tmp_path, monkeypatch
):
    segments = _segments()
    attempts = {
        "reference": {"0:受控模型": True},
        "summary": {"0:受控模型": True},
        "names": {"taylor": True},
    }
    state = _name_state()
    state["terms"] = "损坏的名称表"
    state["attempts"] = copy.deepcopy(attempts)
    snapshot = tmp_path / ".snapshot.json"
    snapshot.write_text(
        json.dumps(_payload(segments, {"11": "泰勒来了。"}, state), ensure_ascii=False),
        encoding="utf-8",
    )
    llm = _ScriptedLLM()
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])

    result = _run_step(tmp_path, segments)

    assert [segment.zh for segment in segments] == ["泰勒来了。", "泰勒离开了。"]
    assert result[4]["name_data_damaged"] is True
    assert llm.seen_attempts == [attempts], "进入真实翻译入口前应恢复三类已记账的补问"
    assert len(llm.prompts) == 1, "Taylor 已记过补问，恢复后不得再次请求"
    saved = json.loads(snapshot.read_text(encoding="utf-8"))
    assert saved["name_state"]["attempts"] == attempts
    assert saved["items"] == {"11": "泰勒来了。", "25": "泰勒离开了。"}


@pytest.mark.parametrize("damaged_items", [
    {"11": "泰勒来了。", "25": None},
    {"11": "泰勒来了。", "999": "陌生编号的旧译文"},
], ids=["invalid-saved-text", "unbound-id"])
def test_damaged_new_items_are_archived_before_overwrite_and_valid_line_is_reused(
    tmp_path, monkeypatch, damaged_items
):
    segments = _segments()
    original = json.dumps(
        _payload(segments, damaged_items, _name_state()), ensure_ascii=False, indent=2,
    ).encode("utf-8")
    snapshot = tmp_path / ".snapshot.json"
    snapshot.write_bytes(original)
    observed = {}

    def fake_translate(**kwargs):
        observed["texts"] = list(kwargs["texts"])
        archive_dir = tmp_path / "snapshot-archives"
        observed["archived_before_overwrite"] = (
            archive_dir.is_dir() and any(path.read_bytes() == original for path in archive_dir.glob("*.json"))
        )
        kwargs["name_item_callback"](0, "泰勒离开了。", True, False, [])
        return ["泰勒离开了。"], [], None, {}, {}

    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", fake_translate)
    _run_step(tmp_path, segments)

    assert observed["texts"] == ["Taylor left."], "有身份的已完成字幕不应重翻"
    assert observed["archived_before_overwrite"], "写入新进度前必须保留损坏文件原字节"
    assert [segment.zh for segment in segments] == ["泰勒来了。", "泰勒离开了。"]
    saved = json.loads(snapshot.read_text(encoding="utf-8"))
    assert saved["items"] == {"11": "泰勒来了。", "25": "泰勒离开了。"}
    assert any(path.read_bytes() == original for path in (tmp_path / "snapshot-archives").glob("*.json"))


def test_legacy_two_field_snapshot_keeps_existing_recovery_behavior(tmp_path, monkeypatch):
    segments = _segments()
    snapshot = tmp_path / ".snapshot.json"
    snapshot.write_text(json.dumps({
        "refined_fingerprint": worker._segments_text_fingerprint(segments),
        "items": {"11": "泰勒来了。", "25": None, "999": "陌生编号"},
    }, ensure_ascii=False), encoding="utf-8")
    sent = []

    def fake_translate(**kwargs):
        sent.extend(kwargs["texts"])
        kwargs["name_item_callback"](0, "泰勒离开了。", True, False, [])
        return ["泰勒离开了。"], [], None, {}, {}

    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", fake_translate)
    result = _run_step(tmp_path, segments)

    assert sent == ["Taylor left."]
    assert [segment.zh for segment in segments] == ["泰勒来了。", "泰勒离开了。"]
    assert not (tmp_path / "snapshot-archives").exists()
    assert result[4] is None or result[4].get("name_data_damaged") is not True


def test_corrupt_name_kind_keeps_saved_subtitle_and_warns_instead_of_crashing(tmp_path):
    segments = _segments()[:1]
    state = _name_state()
    state["terms"] = [{"source": "Taylor", "target": "泰勒", "kind": []}]
    snapshot = tmp_path / ".snapshot.json"
    snapshot.write_text(json.dumps(
        _payload(segments, {"11": "泰勒来了。"}, state), ensure_ascii=False,
    ), encoding="utf-8")

    result = _run_step(tmp_path, segments)

    assert segments[0].zh == "泰勒来了。"
    assert result[4]["name_data_damaged"] is True
    assert json.loads((tmp_path / "translated.json").read_text(encoding="utf-8"))[0]["zh"] == "泰勒来了。"


def test_unreadable_attempts_skip_optional_requests_across_resume(tmp_path, monkeypatch):
    segments = [worker.Segment(11, 0.0, 1.0, "Taylor left.")]
    state = _name_state()
    state["attempts"] = "损坏的补问记录"
    snapshot = tmp_path / ".snapshot.json"
    snapshot.write_text(json.dumps(_payload(segments, {}, state), ensure_ascii=False), encoding="utf-8")

    class CountingLLM(_ScriptedLLM):
        def _call_api_raw(self, prompt, max_tokens=8192):
            self.prompts.append(prompt)
            if "你是视频字幕预处理助手" in prompt or "请为下面字幕" in prompt:
                return "", {"usage": {}}
            return json.dumps({"subtitles": [{"index": 0, "text": "泰勒离开了。"}],
                               "terms": [], "observations": [], "unresolved_names": ["Taylor"]},
                              ensure_ascii=False), {"usage": {}}

    llm = CountingLLM()
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])
    result = worker._step_translate(
        "translate", segments, tmp_path / "translated.json", [{"platform": "fake"}],
        True, {}, tmp_path, 1, _Checkpoint(), include_failure_details=True,
    )

    assert segments[0].zh == "泰勒离开了。"
    assert result[4]["name_data_damaged"] is True
    assert len(llm.prompts) == 1, "补问账不可信时不得再发可能已经发过的请求"
    saved = json.loads(snapshot.read_text(encoding="utf-8"))
    assert saved["name_state"]["attempts"]["unavailable"]["damaged"] is True

    restored = worker._empty_translation_name_state()
    worker._read_translation_snapshot(
        snapshot, worker._segments_text_fingerprint(segments), name_state=restored,
        source_bindings=[{"id": "11", "text": "Taylor left."}],
        archive_dir=tmp_path / "snapshot-archives",
    )
    assert restored["attempts"]["unavailable"]["damaged"] is True
    retry = _ScriptedLLM()
    assert orchestrator._film_reference(["Taylor left."], [0], [retry], name_state=restored,
                                        name_state_callback=lambda: None) is None
    assert retry.prompts == []


class _ReferenceAwareLLM(_ScriptedLLM):
    """区分全片通读、补问和批量翻译，所有回答都在本机预设。"""

    def __init__(self, unresolved=None):
        super().__init__()
        self.unresolved = list(unresolved or [])

    def _call_api_raw(self, prompt, max_tokens=8192):
        self.prompts.append(prompt)
        if "你是视频字幕预处理助手" in prompt:
            return ("## 术语表\nTaylor → 泰勒\n"
                    "## 内容摘要\n这是新通读得到的简介。"), {"usage": {}}
        if prompt.startswith("## 内容摘要"):
            return "这是额外补问得到的简介。", {"usage": {}}
        if "请为下面字幕里" in prompt:
            return json.dumps({"terms": []}, ensure_ascii=False), {"usage": {}}
        answer = {
            "subtitles": [{"index": 0, "text": "泰勒离开了。"}],
            "terms": [], "observations": [], "unresolved_names": self.unresolved,
        }
        return json.dumps(answer, ensure_ascii=False), {"usage": {}}


def _context_step(tmp_path, segments):
    return worker._step_translate(
        "translate", segments, tmp_path / "translated.json", [{"platform": "fake"}],
        True, {}, tmp_path, len(segments), _Checkpoint(),
        include_failure_details=True,
    )


def _write_snapshot_bytes(tmp_path, payload):
    original = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    (tmp_path / ".snapshot.json").write_bytes(original)
    return original


def _has_original_archive(tmp_path, original):
    archive_dir = tmp_path / "snapshot-archives"
    return archive_dir.is_dir() and any(
        path.read_bytes() == original for path in archive_dir.glob("*.json")
    )


def test_damaged_summary_keeps_valid_table_and_attempts_without_rereading_film(
    tmp_path, monkeypatch
):
    segments = _segments()
    state = _name_state()
    state["terms"] = [{"source": "Taylor", "target": "泰勒", "kind": "person"}]
    state["attempts"] = {"summary": {"0:受控模型": True}, "names": {"taylor": True}}
    state["film_reference"] = {"summary": ["损坏的简介"], "has_table": True}
    original = _write_snapshot_bytes(tmp_path, _payload(segments, {"11": "泰勒来了。"}, state))
    llm = _ReferenceAwareLLM()
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])

    result = _context_step(tmp_path, segments)

    assert [segment.zh for segment in segments] == ["泰勒来了。", "泰勒离开了。"]
    assert result[4]["name_data_damaged"] is True
    assert len(llm.prompts) == 1, "原全片表仍有效，不应重发通读或补问"
    assert "Taylor → 泰勒" in llm.prompts[0]
    assert "【内容摘要】" not in llm.prompts[0]
    saved = json.loads((tmp_path / ".snapshot.json").read_text(encoding="utf-8"))["name_state"]
    assert saved["terms"] == state["terms"]
    assert saved["attempts"] == state["attempts"]
    assert saved["film_reference"] == {"summary": "", "has_table": True}
    assert _has_original_archive(tmp_path, original)


def test_damaged_table_keeps_valid_summary_and_attempts_without_rereading_film(
    tmp_path, monkeypatch
):
    segments = _segments()
    state = _name_state()
    state["terms"] = "损坏的名称表"
    state["attempts"] = {"summary": {"0:受控模型": True}, "names": {"taylor": True}}
    state["film_reference"] = {"summary": "已保存的全片简介：两个人在聊天。", "has_table": True}
    original = _write_snapshot_bytes(tmp_path, _payload(segments, {"11": "泰勒来了。"}, state))
    llm = _ReferenceAwareLLM()
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])

    result = _context_step(tmp_path, segments)

    assert [segment.zh for segment in segments] == ["泰勒来了。", "泰勒离开了。"]
    assert result[4]["name_data_damaged"] is True
    assert len(llm.prompts) == 1, "简介仍有效，不应重发通读或补问"
    assert "已保存的全片简介：两个人在聊天。" in llm.prompts[0]
    saved = json.loads((tmp_path / ".snapshot.json").read_text(encoding="utf-8"))["name_state"]
    assert saved["terms"] == []
    assert saved["attempts"] == state["attempts"]
    assert saved["film_reference"] == {"summary": "已保存的全片简介：两个人在聊天。", "has_table": False}
    assert _has_original_archive(tmp_path, original)


@pytest.mark.parametrize("old_format", ["two_fields", "state_without_reference"])
def test_older_snapshot_without_film_reference_is_not_reported_as_damaged(
    tmp_path, monkeypatch, old_format
):
    segments = _segments()
    if old_format == "two_fields":
        payload = {
            "refined_fingerprint": worker._segments_text_fingerprint(segments),
            "items": {"11": "泰勒来了。"},
        }
    else:
        payload = _payload(segments, {"11": "泰勒来了。"}, _name_state())
    _write_snapshot_bytes(tmp_path, payload)
    llm = _ReferenceAwareLLM()
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])

    result = _context_step(tmp_path, segments)

    assert [segment.zh for segment in segments] == ["泰勒来了。", "泰勒离开了。"]
    assert result[4] is None or result[4].get("name_data_damaged") is not True
    assert len(llm.prompts) == 2, "旧进度没有保存全片参考，应先通读再翻剩余字幕"
    assert "你是视频字幕预处理助手" in llm.prompts[0]
    saved = json.loads((tmp_path / ".snapshot.json").read_text(encoding="utf-8"))["name_state"]
    assert saved["film_reference"] == {"summary": "这是新通读得到的简介。", "has_table": True}
    assert not (tmp_path / "snapshot-archives").exists()


def test_damaged_attempts_keep_valid_summary_without_optional_requests(
    tmp_path, monkeypatch
):
    segments = [
        worker.Segment(11, 0.0, 1.0, "Taylor arrived."),
        worker.Segment(25, 1.0, 2.0, "Taylor met Jordan."),
    ]
    state = _name_state()
    state["terms"] = [{"source": "Taylor", "target": "泰勒", "kind": "person"}]
    state["attempts"] = "损坏的补问账"
    state["film_reference"] = {"summary": "已保存的全片简介：两个人在聊天。", "has_table": True}
    original = _write_snapshot_bytes(tmp_path, _payload(segments, {"11": "泰勒来了。"}, state))
    llm = _ReferenceAwareLLM(unresolved=["Jordan"])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])

    result = _context_step(tmp_path, segments)

    assert [segment.zh for segment in segments] == ["泰勒来了。", "泰勒离开了。"]
    assert result[4]["name_data_damaged"] is True
    assert len(llm.prompts) == 1, "损坏的账不能触发通读或疑似漏名补问"
    assert "已保存的全片简介：两个人在聊天。" in llm.prompts[0]
    saved = json.loads((tmp_path / ".snapshot.json").read_text(encoding="utf-8"))["name_state"]
    assert saved["terms"] == state["terms"]
    assert saved["film_reference"] == state["film_reference"]
    assert saved["attempts"]["unavailable"]["damaged"] is True
    assert _has_original_archive(tmp_path, original)
