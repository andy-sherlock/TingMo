"""名称表修复：从真实通读入口检查首次写法及单家重试。"""

from backend.translation import base
from backend.translation import orchestrator as orch


class ScriptedReference:
    def __init__(self, name, answers):
        self.name = name
        self.answers = list(answers)
        self.prompts = []

    def translate_raw(self, prompt, max_tokens=4096):
        self.prompts.append(prompt)
        answer = self.answers.pop(0) if self.answers else ""
        return base.TranslationResult(translated=[answer], backend_name=self.name)


def test_reference_accepts_original_language_table_and_asks_same_backend_once():
    first = ScriptedReference("第一家", [
        "## 术语表\nSarah → Sarah\n",
        "## 内容摘要\n两位朋友出游。",
    ])
    second = ScriptedReference("第二家", [
        "## 术语表\nSarah → 萨拉\n\n## 内容摘要\n另一份简介。",
    ])

    ref = orch._film_reference(["Sarah is here."], [0], [first, second])

    assert ref.terms == {"Sarah": "Sarah"}
    assert ref.summary == "两位朋友出游。"
    assert len(first.prompts) == 2
    assert second.prompts == []


def test_reference_keeps_first_valid_name_and_rejects_missing_source():
    backend = ScriptedReference("第一家", [
        "## 术语表\nTaylor → 泰勒\ntaylor → 泰乐\nJordan → 乔丹\n"
        "Imaginary → 不存在\n\n## 内容摘要\n两位朋友见面。"
    ])

    ref = orch._film_reference(["Taylor and Jordan meet."], [0], [backend])

    assert ref.terms == {"Taylor": "泰勒", "Jordan": "乔丹"}


def test_single_backend_no_reference_retries_same_backend_once():
    backend = ScriptedReference("唯一一家", [
        "",
        "## 术语表\nSarah → 莎拉\n\n## 内容摘要\n一位朋友到了。",
    ])

    ref = orch._film_reference(["Sarah arrived."], [0], [backend])

    assert ref is not None
    assert ref.terms == {"Sarah": "莎拉"}
    assert len(backend.prompts) == 2


def test_summary_retry_is_recorded_before_request_and_disk_failure_stops_it():
    import pytest

    backend = ScriptedReference("第一家", ["## 术语表\nSarah → Sarah\n", "不应发出"])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    saved = []

    def fail_save():
        saved.append(dict(state["attempts"]))
        raise OSError("模拟快照写入失败")

    with pytest.raises(OSError, match="模拟快照写入失败"):
        orch._film_reference(
            ["Sarah arrived."], [0], [backend],
            name_state=state, name_state_callback=fail_save,
        )

    assert len(backend.prompts) == 1
    assert saved and saved[0]


def test_reference_retry_record_survives_restart_and_is_not_sent_twice():
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    snapshots = []
    first = ScriptedReference("唯一一家", ["", ""])

    assert orch._film_reference(
        ["Sarah arrived."], [0], [first], name_state=state,
        name_state_callback=lambda: snapshots.append(repr(state["attempts"])),
    ) is None
    assert len(first.prompts) == 2
    assert snapshots

    resumed = ScriptedReference("唯一一家", [""])
    assert orch._film_reference(
        ["Sarah arrived."], [0], [resumed], name_state=state,
        name_state_callback=lambda: None,
    ) is None
    assert resumed.prompts == [], "恢复后不能通过‘首次通读’重发已记账的相同请求"


class ScriptedModel(base.LLMBackend):
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    @property
    def name(self):
        return "受控模型"

    @property
    def _api_url(self):
        return "https://example.invalid/v1/chat/completions"

    def _build_headers(self):
        return {}

    def _call_api_parse(self, response_data):
        return ""

    def _call_api_raw(self, prompt, max_tokens=8192):
        self.prompts.append(prompt)
        return self.answers.pop(0), {"usage": {}}


def test_real_batch_separates_subtitles_and_names_in_same_answer():
    import json
    backend = ScriptedModel([json.dumps({
        "subtitles": [{"index": 0, "text": "我是莎拉。"}],
        "terms": [{"source": "Sarah", "target": "莎拉", "kind": "person"}],
        "observations": [{"index": 0, "source": "Sarah", "used": "莎拉", "kind": "person"}],
        "unresolved_names": [],
    }, ensure_ascii=False)])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}

    result = backend.translate_batch(["I am Sarah."], name_state=state)

    assert result.failure_kind is None
    assert result.translated == ["我是莎拉。"]
    assert result.name_terms == [{"source": "Sarah", "target": "莎拉", "kind": "person"}]
    assert result.name_observations[0]["used"] == "莎拉"
    assert len(backend.prompts) == 1
    assert "subtitles" in backend.prompts[0]


def test_valid_subtitle_is_kept_when_only_name_data_is_bad():
    import json
    backend = ScriptedModel([json.dumps({
        "subtitles": [{"index": 0, "text": "她来了。"}],
        "terms": "不是列表", "observations": None, "unresolved_names": 17,
    }, ensure_ascii=False)])

    result = backend.translate_batch(["She arrived."], name_state={"terms": []})

    assert result.failure_kind is None
    assert result.translated == ["她来了。"]
    assert result.name_terms == []
    assert result.name_observations == []
    assert result.unresolved_names == []
    assert len(backend.prompts) == 1


def test_unsafe_numbering_or_appended_name_table_is_not_a_subtitle():
    import json
    bad_answers = [
        json.dumps({"subtitles": [{"index": 1, "text": "她来了。"}]}),
        json.dumps({"subtitles": [{"index": 0, "text": "她来了。\n## 术语表\nSarah → 莎拉"}]}),
        '{"subtitles": [{"index": 0, "text": "她来了。"}',
    ]
    for answer in bad_answers:
        backend = ScriptedModel([answer])
        result = backend.translate_batch(["Sarah arrived."], name_state={"terms": []})
        assert result.failure_kind == "numbering_format"
        assert result.translated != ["她来了。\n## 术语表\nSarah → 莎拉"]


def test_real_translation_entry_shares_first_name_and_warns_without_rewriting(monkeypatch):
    import copy
    import json

    responses = [
        {"subtitles": [{"index": 0, "text": "我是莎拉。"}],
         "terms": [{"source": "Sarah", "target": "莎拉", "kind": "person"}],
         "observations": [{"index": 0, "source": "Sarah", "used": "莎拉", "kind": "person"}],
         "unresolved_names": []},
        {"subtitles": [{"index": 0, "text": "Sarah又来了。"}],
         "terms": [{"source": "Sarah", "target": "萨拉", "kind": "person"}],
         "observations": [{"index": 0, "source": "Sarah", "used": "Sarah", "kind": "person"}],
         "unresolved_names": []},
    ]
    backend = ScriptedModel([json.dumps(row, ensure_ascii=False) for row in responses])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    monkeypatch.setattr(orch, "_split_into_batches", lambda texts: [[texts[0]], [texts[1]]])
    monkeypatch.setattr(orch.time, "sleep", lambda *_args: None)
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    saves, items = [], []

    def save():
        saves.append(copy.deepcopy(state))

    def save_item(index, text, success, fallback, observations):
        items.append((index, text, copy.deepcopy(observations)))
        state["observations"][str(index)] = copy.deepcopy(observations)

    translated, failed, *_ = orch.translate_with_orchestrator(
        ["I am Sarah.", "Sarah arrived again."], api_keys=[{"platform": "fake"}],
        context_aware=False, progress_callback=lambda *_args: None,
        name_state=state, name_state_callback=save,
        name_item_callback=save_item,
    )

    assert translated == ["我是莎拉。", "Sarah又来了。"]
    assert failed == []
    assert state["terms"] == [{"source": "Sarah", "target": "莎拉", "kind": "person"}]
    assert "Sarah → 莎拉" in backend.prompts[1]
    assert state["warnings"]["name_mismatch"] is True
    assert [row[0] for row in items] == [0, 1]
    assert saves and saves[0]["terms"] == state["terms"]
    assert len(backend.prompts) == 2


def test_protocol_recovery_maps_half_batch_indices_and_keeps_names(monkeypatch):
    import copy
    import json

    def answer(subtitles, terms):
        return json.dumps({"subtitles": [{"index": i, "text": text} for i, text in enumerate(subtitles)],
                           "terms": terms, "observations": [], "unresolved_names": []}, ensure_ascii=False)
    answers = [
        "{}", "{}",  # 首次和整批纠正均没有合法字幕
        answer(["我是莎拉。"], [{"source": "Sarah", "target": "莎拉", "kind": "person"}]),
        answer(["鲍勃在说话。", "凯茜在说话。"], [
            {"source": "Bob", "target": "鲍勃", "kind": "person"},
            {"source": "Cathy", "target": "凯茜", "kind": "person"},
        ]),
    ]
    backend = ScriptedModel(answers)
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    monkeypatch.setattr(orch.time, "sleep", lambda *_args: None)
    texts = ["I am Sarah.", "", "Bob speaks.", "Cathy speaks."]
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    items = []

    translated, failed, *_ = orch.translate_with_orchestrator(
        texts, api_keys=[{"platform": "fake"}], context_aware=False,
        progress_callback=lambda *_args: None, name_state=state,
        name_state_callback=lambda: None,
        name_item_callback=lambda index, text, ok, fallback, evidence: items.append((index, text, copy.deepcopy(evidence))),
    )

    assert translated == ["我是莎拉。", "", "鲍勃在说话。", "凯茜在说话。"]
    assert failed == []
    assert [(row["source"], row["target"]) for row in state["terms"]] == [
        ("Sarah", "莎拉"), ("Bob", "鲍勃"), ("Cathy", "凯茜")]
    assert [(index, text) for index, text, _ in items] == [(0, "我是莎拉。"), (2, "鲍勃在说话。"), (3, "凯茜在说话。")]
    assert len(backend.prompts) == 4


def test_japanese_whole_name_can_stay_original_but_ordinary_sentence_cannot():
    import json
    name_answer = json.dumps({
        "subtitles": [{"index": 0, "text": "さくら"}],
        "terms": [],
        "observations": [{"index": 0, "source": "さくら", "used": "さくら", "kind": "person"}],
        "unresolved_names": [],
    }, ensure_ascii=False)
    state = {"terms": [{"source": "さくら", "target": "さくら", "kind": "person"}]}

    accepted = ScriptedModel([name_answer]).translate_batch(["さくら"], name_state=state)
    rejected = ScriptedModel([name_answer.replace("さくら", "こんにちは")]).translate_batch(
        ["こんにちは"], name_state=state,
    )

    assert accepted.failure_kind is None
    assert accepted.translated == ["さくら"]
    assert rejected.failure_kind == "quality_rejected"


def test_new_japanese_name_is_only_a_candidate_until_subtitle_accepted():
    import json
    backend = ScriptedModel([json.dumps({
        "subtitles": [{"index": 0, "text": "さくら"}],
        "terms": [{"source": "さくら", "target": "さくら", "kind": "person"}],
        "observations": [{"index": 0, "source": "さくら", "used": "さくら", "kind": "person"}],
        "unresolved_names": [],
    }, ensure_ascii=False)])
    state = {"terms": []}

    result = backend.translate_batch(["さくら"], name_state=state)

    assert result.failure_kind is None
    assert result.translated == ["さくら"]
    assert state["terms"] == [], "后端解析不能提前修改唯一名称表"


def test_recorded_japanese_name_also_needs_current_name_information():
    import json
    state = {"terms": [{"source": "さくら", "target": "さくら", "kind": "person"}]}
    answer = json.dumps({"subtitles": [{"index": 0, "text": "さくら"}],
                         "terms": [], "observations": [], "unresolved_names": []}, ensure_ascii=False)

    result = ScriptedModel([answer]).translate_batch(["さくら"], name_state=state)

    assert result.failure_kind == "quality_rejected"


def test_real_translation_accepts_japanese_original_name_once(monkeypatch):
    import json
    answer = json.dumps({
        "subtitles": [{"index": 0, "text": "さくら"}],
        "terms": [{"source": "さくら", "target": "さくら", "kind": "person"}],
        "observations": [{"index": 0, "source": "さくら", "used": "さくら", "kind": "person"}],
        "unresolved_names": [],
    }, ensure_ascii=False)
    backend = ScriptedModel([answer])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    items = []

    result = orch.translate_with_orchestrator(
        ["さくら"], api_keys=[{"platform": "fake"}], progress_callback=lambda *_: None,
        name_state=state, name_state_callback=lambda: None,
        name_item_callback=lambda *row: items.append(row),
    )

    assert result[0] == ["さくら"]
    assert state["terms"] == [{"source": "さくら", "target": "さくら", "kind": "person"}]
    assert len(backend.prompts) == 1
    assert items[0][1] == "さくら"


def test_missing_names_are_asked_once_together_and_recorded_before_request(monkeypatch):
    import copy
    import json
    answer = json.dumps({
        "subtitles": [{"index": 0, "text": "我们见到了两位朋友。"}],
        "terms": [], "observations": [],
        "unresolved_names": ["Sarah", "Bob", "Sarah", "Imaginary"],
    }, ensure_ascii=False)
    followup = json.dumps({"terms": [
        {"source": "Sarah", "target": "莎拉", "kind": "person"},
        {"source": "Bob", "target": "鲍勃", "kind": "person"},
    ]}, ensure_ascii=False)
    backend = ScriptedModel([answer, followup])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    saved = []

    result = orch.translate_with_orchestrator(
        ["We met Sarah and Bob."], api_keys=[{"platform": "fake"}],
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: saved.append(copy.deepcopy(state)),
        name_item_callback=lambda *_: None,
    )

    assert result[0] == ["我们见到了两位朋友。"]
    assert len(backend.prompts) == 2
    assert "Sarah" in backend.prompts[1] and "Bob" in backend.prompts[1]
    assert "Imaginary" not in backend.prompts[1]
    assert state["attempts"]["names"] == {"sarah": True, "bob": True}
    assert saved[0]["attempts"]["names"] == state["attempts"]["names"]
    assert [(row["source"], row["target"]) for row in state["terms"]] == [("Sarah", "莎拉"), ("Bob", "鲍勃")]


def test_missing_name_is_not_requested_if_attempt_cannot_be_saved(monkeypatch):
    import json
    import pytest
    backend = ScriptedModel([json.dumps({
        "subtitles": [{"index": 0, "text": "她来了。"}],
        "terms": [], "observations": [], "unresolved_names": ["Sarah"],
    }, ensure_ascii=False)])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}

    def fail_save():
        raise OSError("模拟保存失败")

    with pytest.raises(OSError, match="模拟保存失败"):
        orch.translate_with_orchestrator(
            ["Sarah arrived."], api_keys=[{"platform": "fake"}],
            progress_callback=lambda *_: None, name_state=state,
            name_state_callback=fail_save, name_item_callback=lambda *_: None,
        )
    assert len(backend.prompts) == 1


def test_existing_person_name_is_checked_even_without_model_observations(monkeypatch):
    import copy
    import json
    responses = [
        {"subtitles": [{"index": 0, "text": "莎拉来了。"}], "terms": [], "observations": [], "unresolved_names": []},
        {"subtitles": [{"index": 0, "text": "Sarah走了。"}], "terms": [], "observations": [], "unresolved_names": []},
    ]
    backend = ScriptedModel([json.dumps(row, ensure_ascii=False) for row in responses])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    monkeypatch.setattr(orch, "_split_into_batches", lambda texts: [[texts[0]], [texts[1]]])
    monkeypatch.setattr(orch.time, "sleep", lambda *_: None)
    state = {"terms": [{"source": "Sarah", "target": "莎拉", "kind": "person"}],
             "observations": {}, "attempts": {}, "warnings": {}}

    def save_item(index, text, success, fallback, observations):
        state["observations"][str(index)] = copy.deepcopy(observations)

    result = orch.translate_with_orchestrator(
        ["Sarah arrived.", "Sarah left."], api_keys=[{"platform": "fake"}],
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=save_item,
    )

    assert result[0] == ["莎拉来了。", "Sarah走了。"]
    assert state["warnings"]["name_mismatch"] is True
    assert state["observations"]["0"][0]["used"] == "莎拉"
    assert state["observations"]["1"][0]["used"] == "Sarah"
    assert len(backend.prompts) == 2


def test_context_without_any_reference_warns_only_after_a_translation(monkeypatch):
    import copy
    import json
    answer = json.dumps({"subtitles": [{"index": 0, "text": "大家好。"}],
                         "terms": [], "observations": [], "unresolved_names": []}, ensure_ascii=False)
    backend = ScriptedModel(["", "", answer])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    items = []

    def save_item(index, text, success, fallback, observations):
        items.append((text, copy.deepcopy(state["warnings"])))

    result = orch.translate_with_orchestrator(
        ["Hello everyone."], api_keys=[{"platform": "fake"}], context_aware=True,
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=save_item,
    )

    assert result[0] == ["大家好。"]
    assert items == [("大家好。", {"reference_missing": True})]
    assert len(backend.prompts) == 3


def test_normal_segment_translation_does_not_claim_full_reference_missing(monkeypatch):
    import json
    answer = json.dumps({"subtitles": [{"index": 0, "text": "大家好。"}],
                         "terms": [], "observations": [], "unresolved_names": []}, ensure_ascii=False)
    backend = ScriptedModel([answer])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}

    result = orch.translate_with_orchestrator(
        ["Hello everyone."], api_keys=[{"platform": "fake"}], context_aware=False,
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=lambda *_: None,
    )

    assert result[0] == ["大家好。"]
    assert not state["warnings"].get("reference_missing")
    assert len(backend.prompts) == 1


def test_half_batch_recovery_passes_new_name_to_later_half(monkeypatch):
    import json
    def answer(text, terms):
        return json.dumps({"subtitles": [{"index": 0, "text": text}], "terms": terms,
                           "observations": [], "unresolved_names": []}, ensure_ascii=False)
    backend = ScriptedModel([
        "{}", "{}",
        answer("莎拉来了。", [{"source": "Sarah", "target": "莎拉", "kind": "person"}]),
        answer("莎拉走了。", []),
    ])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}

    result = orch.translate_with_orchestrator(
        ["Sarah arrived.", "Sarah left."], api_keys=[{"platform": "fake"}],
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=lambda *_: None,
    )

    assert result[0] == ["莎拉来了。", "莎拉走了。"]
    assert len(backend.prompts) == 4
    assert "Sarah → 莎拉" in backend.prompts[3]


def test_worker_real_translation_recovers_name_and_evidence_after_interrupt(tmp_path, monkeypatch):
    import json
    import pytest
    from backend import worker

    def answer(text, used):
        return json.dumps({
            "subtitles": [{"index": 0, "text": text}],
            "terms": [{"source": "Sarah", "target": "莎拉", "kind": "person"}],
            "observations": [{"index": 0, "source": "Sarah", "used": used, "kind": "person"}],
            "unresolved_names": [],
        }, ensure_ascii=False)

    class InterruptedModel(ScriptedModel):
        def _call_api_raw(self, prompt, max_tokens=8192):
            if self.prompts:
                raise SystemExit("模拟中断")
            return super()._call_api_raw(prompt, max_tokens)

    class Checkpoint:
        def save(self, *_args, **_kwargs):
            pass

    def segments():
        return [worker.Segment(11, 0.0, 1.0, "Sarah arrived."),
                worker.Segment(25, 1.0, 2.0, "Sarah left.")]

    monkeypatch.setattr(orch, "_split_into_batches", lambda texts: [[text] for text in texts])
    monkeypatch.setattr(orch.time, "sleep", lambda *_: None)
    first = InterruptedModel([answer("莎拉来了。", "莎拉")])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [first])
    with pytest.raises(SystemExit, match="模拟中断"):
        worker._step_translate("translate", segments(), tmp_path / "translated.json",
                               [{"platform": "fake"}], False, {}, tmp_path, 2, Checkpoint(),
                               include_failure_details=True)
    snapshot = json.loads((tmp_path / ".snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["items"] == {"11": "莎拉来了。"}
    assert snapshot["name_state"]["observations"]["11"][0]["used"] == "莎拉"

    second = ScriptedModel([answer("Sarah走了。", "Sarah")])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [second])
    resumed = segments()
    result = worker._step_translate("translate", resumed, tmp_path / "translated.json",
                                    [{"platform": "fake"}], False, {}, tmp_path, 2, Checkpoint(),
                                    include_failure_details=True)

    assert [segment.zh for segment in resumed] == ["莎拉来了。", "Sarah走了。"]
    assert len(second.prompts) == 1 and "Sarah → 莎拉" in second.prompts[0]
    assert result[4]["name_mismatch"] is True
    snapshot = json.loads((tmp_path / ".snapshot.json").read_text(encoding="utf-8"))
    assert set(snapshot["items"]) == {"11", "25"}


def test_japanese_original_name_survives_whole_half_and_single_recovery(monkeypatch):
    import json
    name = {"source": "さくら", "target": "さくら", "kind": "person"}

    def answer(texts, terms=None, observations=None):
        return json.dumps({"subtitles": [{"index": i, "text": text} for i, text in enumerate(texts)],
                           "terms": terms or [], "observations": observations or [],
                           "unresolved_names": []}, ensure_ascii=False)

    info = [{"index": 0, "source": "さくら", "used": "さくら", "kind": "person"}]
    cases = [
        (["さくら"], ["{}", answer(["さくら"], [name], info)], ["さくら"], 2),
        (["さくら", "Bob arrived."], ["{}", "{}", answer(["さくら"], [name], info),
                                      answer(["鲍勃来了。"], [], [])], ["さくら", "鲍勃来了。"], 4),
        (["さくら"], [answer(["こんにちは"]), answer(["さくら"], [name], info)], ["さくら"], 2),
    ]
    for texts, answers, expected, call_count in cases:
        backend = ScriptedModel(answers)
        monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys, value=backend: [value])
        state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
        result = orch.translate_with_orchestrator(
            texts, api_keys=[{"platform": "fake"}], progress_callback=lambda *_: None,
            name_state=state, name_state_callback=lambda: None, name_item_callback=lambda *_: None,
        )
        assert result[0] == expected
        assert state["terms"][0] == name
        assert len(backend.prompts) == call_count


def test_part_of_known_brand_does_not_become_person_or_trigger_followup(monkeypatch):
    import json
    answer = json.dumps({
        "subtitles": [{"index": 0, "text": "我们吃了Tim Tams饼干。"}],
        "terms": [{"source": "Tim", "target": "蒂姆", "kind": "person"}],
        "observations": [], "unresolved_names": ["Tim"],
    }, ensure_ascii=False)
    backend = ScriptedModel([answer])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [{"source": "Tim Tams", "target": "Tim Tams饼干", "kind": "other"}],
             "observations": {}, "attempts": {}, "warnings": {}}

    result = orch.translate_with_orchestrator(
        ["We ate Tim Tams."], api_keys=[{"platform": "fake"}],
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=lambda *_: None,
    )

    assert result[0] == ["我们吃了Tim Tams饼干。"]
    assert state["terms"] == [{"source": "Tim Tams", "target": "Tim Tams饼干", "kind": "other"}]
    assert len(backend.prompts) == 1
    assert not state["attempts"].get("names")


def test_wrong_type_inside_name_data_does_not_discard_valid_subtitle():
    import json
    backend = ScriptedModel([json.dumps({
        "subtitles": [{"index": 0, "text": "莎拉来了。"}],
        "terms": [{"source": "Sarah", "target": "莎拉", "kind": []}],
        "observations": [{"index": 0, "source": "Sarah", "used": "莎拉", "kind": {}}],
        "unresolved_names": [],
    }, ensure_ascii=False)])

    result = backend.translate_batch(["Sarah arrived."], name_state={"terms": []})

    assert result.failure_kind is None
    assert result.translated == ["莎拉来了。"]
    assert result.name_terms == [] and result.name_observations == []


def test_recognizable_name_list_cannot_be_embedded_as_subtitle():
    import json
    backend = ScriptedModel([json.dumps({
        "subtitles": [{"index": 0, "text": "她来了。\n名称表：Sarah → 莎拉"}],
        "terms": [], "observations": [], "unresolved_names": [],
    }, ensure_ascii=False)])

    result = backend.translate_batch(["Sarah arrived."], name_state={"terms": []})

    assert result.failure_kind == "numbering_format"


def test_brand_first_discovered_in_same_answer_cannot_create_short_person(monkeypatch):
    import json
    backend = ScriptedModel([json.dumps({
        "subtitles": [{"index": 0, "text": "我们吃了Tim Tams饼干。"}],
        "terms": [
            {"source": "Tim", "target": "蒂姆", "kind": "person"},
            {"source": "Tim Tams", "target": "Tim Tams饼干", "kind": "other"},
        ], "observations": [], "unresolved_names": [],
    }, ensure_ascii=False)])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}

    result = orch.translate_with_orchestrator(
        ["We ate Tim Tams."], api_keys=[{"platform": "fake"}],
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=lambda *_: None,
    )

    assert result[0] == ["我们吃了Tim Tams饼干。"]
    assert state["terms"] == [{"source": "Tim Tams", "target": "Tim Tams饼干", "kind": "other"}]


def test_worker_saves_translated_line_before_missing_name_followup_is_interrupted(tmp_path, monkeypatch):
    import json
    import pytest
    from backend import worker

    answer = json.dumps({"subtitles": [{"index": 0, "text": "她来了。"}],
                         "terms": [], "observations": [], "unresolved_names": ["Sarah"]}, ensure_ascii=False)
    class InterruptedFollowup(ScriptedModel):
        def _call_api_raw(self, prompt, max_tokens=8192):
            if self.prompts:
                raise SystemExit("补问时中断")
            return super()._call_api_raw(prompt, max_tokens)

    class Checkpoint:
        def save(self, *_args, **_kwargs):
            pass

    backend = InterruptedFollowup([answer])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    segment = worker.Segment(11, 0.0, 1.0, "Sarah arrived.")
    with pytest.raises(SystemExit, match="补问时中断"):
        worker._step_translate("translate", [segment], tmp_path / "translated.json",
                               [{"platform": "fake"}], False, {}, tmp_path, 1, Checkpoint(),
                               include_failure_details=True)

    snapshot = json.loads((tmp_path / ".snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["items"] == {"11": "她来了。"}
    assert snapshot["name_state"]["attempts"]["names"] == {"sarah": True}


def test_single_retry_uses_one_consistent_json_instruction(monkeypatch):
    import json
    def answer(text):
        return json.dumps({"subtitles": [{"index": 0, "text": text}],
                           "terms": [], "observations": [], "unresolved_names": []}, ensure_ascii=False)
    backend = ScriptedModel([answer("こんにちは"), answer("大家好。")])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}

    result = orch.translate_with_orchestrator(
        ["Hello everyone."], api_keys=[{"platform": "fake"}],
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=lambda *_: None,
    )

    assert result[0] == ["大家好。"]
    assert len(backend.prompts) == 2
    assert "subtitles" in backend.prompts[1]
    assert "不要编号" not in backend.prompts[1]
    assert "只输出这一条的译文" not in backend.prompts[1]


def test_other_persons_recorded_translation_is_not_evidence_for_this_name(monkeypatch):
    import copy
    import json
    responses = [
        {"subtitles": [{"index": 0, "text": "泰勒和乔丹来了。"}], "terms": [],
         "observations": [{"index": 0, "source": "Taylor", "used": "乔丹", "kind": "person"}],
         "unresolved_names": []},
        {"subtitles": [{"index": 0, "text": "泰勒走了。"}], "terms": [],
         "observations": [{"index": 0, "source": "Taylor", "used": "泰勒", "kind": "person"}],
         "unresolved_names": []},
    ]
    backend = ScriptedModel([json.dumps(row, ensure_ascii=False) for row in responses])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    monkeypatch.setattr(orch, "_split_into_batches", lambda texts: [[text] for text in texts])
    monkeypatch.setattr(orch.time, "sleep", lambda *_: None)
    state = {"terms": [{"source": "Taylor", "target": "泰勒", "kind": "person"},
                       {"source": "Jordan", "target": "乔丹", "kind": "person"}],
             "observations": {}, "attempts": {}, "warnings": {}}
    def save_item(index, text, success, fallback, observations):
        state["observations"][str(index)] = copy.deepcopy(observations)

    result = orch.translate_with_orchestrator(
        ["Taylor and Jordan arrived.", "Taylor left."], api_keys=[{"platform": "fake"}],
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=save_item,
    )

    assert result[0] == ["泰勒和乔丹来了。", "泰勒走了。"]
    assert not state["warnings"].get("name_mismatch")
    assert not any(row["source"] == "Taylor" and row["used"] == "乔丹"
                   for row in state["observations"]["0"])


def test_unclassified_reference_can_use_later_person_evidence_without_overwriting_first(monkeypatch):
    import copy
    import json
    answers = [
        {"subtitles": [{"index": 0, "text": "莎拉来了。"}],
         "terms": [{"source": "Sarah", "target": "萨拉", "kind": "person"}],
         "observations": [], "unresolved_names": []},
        {"subtitles": [{"index": 0, "text": "Sarah走了。"}],
         "terms": [], "observations": [], "unresolved_names": []},
    ]
    backend = ScriptedModel([json.dumps(a, ensure_ascii=False) for a in answers])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    monkeypatch.setattr(orch, "_split_into_batches", lambda texts: [[text] for text in texts])
    monkeypatch.setattr(orch.time, "sleep", lambda *_: None)
    state = {"terms": [{"source": "Sarah", "target": "莎拉", "kind": "unknown"}],
             "observations": {}, "attempts": {}, "warnings": {}}
    def save_item(index, text, success, fallback, observations):
        state["observations"][str(index)] = copy.deepcopy(observations)

    result = orch.translate_with_orchestrator(
        ["Sarah arrived.", "Sarah left."], api_keys=[{"platform": "fake"}],
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=save_item,
    )

    assert result[0] == ["莎拉来了。", "Sarah走了。"]
    assert state["terms"] == [{"source": "Sarah", "target": "莎拉", "kind": "unknown"}]
    assert state["warnings"]["name_mismatch"] is True


def test_restored_name_table_is_not_reported_as_missing_when_reread_fails(monkeypatch):
    import json
    answer = json.dumps({"subtitles": [{"index": 0, "text": "莎拉来了。"}],
                         "terms": [], "observations": [], "unresolved_names": []}, ensure_ascii=False)
    backend = ScriptedModel([answer])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [{"source": "Sarah", "target": "莎拉", "kind": "unknown"}],
             "observations": {}, "attempts": {}, "warnings": {},
             "film_reference": {"summary": "", "has_table": True}}
    result = orch.translate_with_orchestrator(
        ["Sarah arrived."], api_keys=[{"platform": "fake"}], context_aware=True,
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=lambda *_: None,
    )
    assert result[0] == ["莎拉来了。"]
    assert not state["warnings"].get("reference_missing")
    assert "Sarah → 莎拉" in backend.prompts[-1]


def test_batch_prompt_explains_existing_layout_rule_is_for_text_fields():
    import json
    answer = json.dumps({"subtitles": [{"index": 0, "text": "大家好。"}],
                         "terms": [], "observations": [], "unresolved_names": []}, ensure_ascii=False)
    backend = ScriptedModel([answer])
    result = backend.translate_batch(["Hello everyone."], name_state={"terms": []})
    assert result.failure_kind is None
    assert "只约束每条字幕的 text 字段" in backend.prompts[0]


def test_saved_reference_attempt_survives_provider_reordering():
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    first = ScriptedReference("第一家", ["", ""])
    second = ScriptedReference("第二家", ["", ""])
    assert orch._film_reference(["Sarah arrived."], [0], [first, second], name_state=state,
                                name_state_callback=lambda: None) is None
    assert len(first.prompts) == 2 and len(second.prompts) == 2

    resumed = ScriptedReference("第二家", ["", ""])
    assert orch._film_reference(["Sarah arrived."], [0], [resumed], name_state=state,
                                name_state_callback=lambda: None) is None
    assert resumed.prompts == [], "前面的服务删除后，已记账的第二家不应重问"


def test_legacy_service_attempt_is_not_retried_after_model_change():
    state = {"terms": [], "observations": {},
             "attempts": {"reference": {"1:DeepSeek(旧模型)": True}}, "warnings": {}}
    backend = ScriptedReference("DeepSeek(新模型)", ["", ""])

    assert orch._film_reference(["Sarah arrived."], [0], [backend], name_state=state,
                                name_state_callback=lambda: None) is None
    assert backend.prompts == []


def test_equivalent_custom_addresses_share_attempt_but_different_addresses_do_not():
    from backend.translation.custom import CustomOpenAIBackend

    class ScriptedCustom(CustomOpenAIBackend):
        def __init__(self, endpoint, model="模型一"):
            super().__init__(api_key="仅用于模拟", api_endpoint=endpoint, model=model)
            self.prompts = []
        def translate_raw(self, prompt, max_tokens=4096):
            self.prompts.append(prompt)
            return base.TranslationResult(translated=[""], backend_name=self.name)

    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    prior = ScriptedReference("另一家", ["", ""])
    first = ScriptedCustom("https://first.invalid/v1")
    orch._film_reference(["Sarah arrived."], [0], [prior, first], name_state=state,
                         name_state_callback=lambda: None)
    assert len(first.prompts) == 2

    equivalent = ScriptedCustom("https://first.invalid/v1/chat/completions", model="模型二")
    second = ScriptedCustom("https://second.invalid/v1", model="模型二")
    orch._film_reference(["Sarah arrived."], [0], [equivalent, second], name_state=state,
                         name_state_callback=lambda: None)
    assert equivalent.prompts == []
    assert len(second.prompts) == 2
    assert "仅用于模拟" not in repr(state) and "first.invalid" not in repr(state)


def test_full_reference_table_and_summary_are_saved_together_and_reused():
    import copy
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    saves = []
    first = ScriptedReference("第一家", ["## 术语表\nSarah → 莎拉\n## 内容摘要\n朋友旅行。"])

    ref = orch._film_reference(["Sarah arrived."], [0], [first], name_state=state,
                               name_state_callback=lambda: saves.append(copy.deepcopy(state)))
    assert ref.summary == "朋友旅行。"
    assert saves[0]["terms"] == [{"source": "Sarah", "target": "莎拉", "kind": "unknown"}]
    assert saves[0]["film_reference"] == {"summary": "朋友旅行。", "has_table": True}
    assert len(saves) == 1

    resumed = ScriptedReference("第一家", [])
    recovered = orch._film_reference(["Sarah arrived."], [0], [resumed], name_state=state,
                                     name_state_callback=lambda: None)
    assert recovered.summary == "朋友旅行。" and recovered.terms == {"Sarah": "莎拉"}
    assert resumed.prompts == []


def test_summary_only_is_saved_as_real_reference():
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    saved = []
    backend = ScriptedReference("第一家", ["## 术语表\n无\n## 内容摘要\n朋友旅行。"])
    ref = orch._film_reference(["Hello everyone."], [0], [backend], name_state=state,
                               name_state_callback=lambda: saved.append(dict(state)))
    assert ref.summary == "朋友旅行。" and ref.terms == {}
    assert saved and state["film_reference"] == {"summary": "朋友旅行。", "has_table": False}
    resumed = ScriptedReference("第一家", [])
    assert orch._film_reference(["Hello everyone."], [0], [resumed], name_state=state,
                                name_state_callback=lambda: None).summary == "朋友旅行。"
    assert resumed.prompts == []


def test_table_and_summary_attempt_are_saved_atomically_before_followup():
    import copy
    import pytest
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    saved = []
    backend = ScriptedReference("第一家", ["## 术语表\nSarah → 莎拉\n", "不应发出"])
    def save_and_interrupt():
        saved.append(copy.deepcopy(state))
        raise SystemExit("保存后中断")

    with pytest.raises(SystemExit, match="保存后中断"):
        orch._film_reference(["Sarah arrived."], [0], [backend], name_state=state,
                             name_state_callback=save_and_interrupt)
    assert len(backend.prompts) == 1
    assert saved[0]["terms"][0]["target"] == "莎拉"
    assert saved[0]["film_reference"] == {"summary": "", "has_table": True}
    assert saved[0]["attempts"]["summary"]
    resumed = ScriptedReference("第一家", [])
    recovered = orch._film_reference(["Sarah arrived."], [0], [resumed], name_state=saved[0],
                                     name_state_callback=lambda: None)
    assert recovered.terms == {"Sarah": "莎拉"} and recovered.summary == ""
    assert resumed.prompts == []


def test_later_valid_summary_is_saved_after_recorded_followup():
    import copy
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}
    saved = []
    backend = ScriptedReference("第一家", ["## 术语表\nSarah → 莎拉\n", "## 内容摘要\n朋友旅行。"])
    orch._film_reference(["Sarah arrived."], [0], [backend], name_state=state,
                         name_state_callback=lambda: saved.append(copy.deepcopy(state)))
    assert saved[0]["film_reference"] == {"summary": "", "has_table": True}
    assert saved[0]["attempts"]["summary"]
    assert saved[-1]["film_reference"] == {"summary": "朋友旅行。", "has_table": True}


def test_incremental_names_alone_do_not_prove_full_reference(monkeypatch):
    import json
    answer = json.dumps({"subtitles": [{"index": 0, "text": "莎拉来了。"}],
                         "terms": [], "observations": [], "unresolved_names": []}, ensure_ascii=False)
    backend = ScriptedModel(["", "", answer])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [backend])
    state = {"terms": [{"source": "Sarah", "target": "莎拉", "kind": "person"}],
             "observations": {}, "attempts": {}, "warnings": {}}
    result = orch.translate_with_orchestrator(
        ["Sarah arrived."], api_keys=[{"platform": "fake"}], context_aware=True,
        progress_callback=lambda *_: None, name_state=state,
        name_state_callback=lambda: None, name_item_callback=lambda *_: None,
    )
    assert result[0] == ["莎拉来了。"]
    assert "Sarah → 莎拉" in backend.prompts[-1]
    assert state["warnings"]["reference_missing"] is True


def test_worker_checks_known_person_when_model_calls_usage_unknown(tmp_path, monkeypatch):
    import json
    from backend import worker

    answer = json.dumps({
        "subtitles": [{"index": 0, "text": "莎拉来了。"},
                      {"index": 1, "text": "Sarah离开了。"}],
        "terms": [{"source": "Sarah", "target": "莎拉", "kind": "person"}],
        "observations": [{"index": 0, "source": "Sarah", "used": "莎拉", "kind": "unknown"},
                         {"index": 1, "source": "Sarah", "used": "Sarah", "kind": "person"}],
        "unresolved_names": [],
    }, ensure_ascii=False)
    llm = ScriptedModel([answer])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [llm])
    monkeypatch.setattr(orch, "_split_into_batches", lambda texts: [list(texts)])

    class Checkpoint:
        def save(self, *_args, **_kwargs):
            pass

    segments = [worker.Segment(11, 0.0, 1.0, "Sarah arrived."),
                worker.Segment(25, 1.0, 2.0, "Sarah left.")]
    result = worker._step_translate(
        "translate", segments, tmp_path / "translated.json", [{"platform": "fake"}],
        False, {}, tmp_path, len(segments), Checkpoint(), include_failure_details=True,
    )

    assert [segment.zh for segment in segments] == ["莎拉来了。", "Sarah离开了。"]
    snapshot = json.loads((tmp_path / ".snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["name_state"]["observations"]["11"][0]["used"] == "莎拉"
    assert result[4]["name_mismatch"] is True


def test_new_name_protocol_retries_only_the_bad_translation(monkeypatch):
    import json

    def answer(texts):
        return json.dumps({"subtitles": [{"index": i, "text": text}
                                        for i, text in enumerate(texts)],
                           "terms": [], "observations": [], "unresolved_names": []},
                          ensure_ascii=False)

    bad = answer(["她来了---", "他离开了。"])
    assert base._parse_name_batch(bad, 2)[0] == ["[翻译失败]", "他离开了。"]
    assert base._parse_name_batch(answer(["", "他离开了。"]), 2)[0] == ["[翻译失败]", "他离开了。"]
    llm = ScriptedModel([bad, answer(["她来了。"])])
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [llm])
    monkeypatch.setattr(orch, "_split_into_batches", lambda texts: [list(texts)])
    state = {"terms": [], "observations": {}, "attempts": {}, "warnings": {}}

    translated, failed, *_ = orch.translate_with_orchestrator(
        ["She arrived.", "He left."], api_keys=[{"platform": "fake"}],
        progress_callback=lambda *_args: None, name_state=state, name_state_callback=lambda: None,
        name_item_callback=lambda *_args: None,
    )

    assert translated == ["她来了。", "他离开了。"] and failed == []
    assert len(llm.prompts) == 2, "保留正常译文，只补翻不合格的一句"
