"""编号完整的批次只补坏句，并保留已完成字幕的断点。"""

import json

import pytest

from backend import worker
from backend.translation import orchestrator
from backend.translation.base import LLMBackend


_BAD_POSITION = 11  # 从零开始的编号 11，即用户看到的第 12 条。


def _sources():
    return [f"Source sentence {index:02d} arrives." for index in range(38)]


def _segments():
    # 字幕自身的编号与批内编号不同，以便检查二者是否错位。
    return [
        worker.Segment(1000 + index * 3, index * 2.0, index * 2.0 + 1, text)
        for index, text in enumerate(_sources())
    ]


def _original_translations():
    return [f"原批译文第{index:02d}条。" for index in range(38)]


def _answer(translations):
    return json.dumps(
        {
            "subtitles": [
                {"index": index, "text": text}
                for index, text in enumerate(translations)
            ],
            "terms": [],
            "observations": [],
            "unresolved_names": [],
        },
        ensure_ascii=False,
    )


class _ScriptedLLM(LLMBackend):
    """只替换模型回复；批次解析和翻译流程均使用实际代码。"""

    def __init__(self, answers, before_interrupt=None):
        self.answers = list(answers)
        self.before_interrupt = before_interrupt
        self.prompts = []
        self.target_batches = []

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
        self.target_batches.append(list(texts))
        return super().translate_batch(
            texts, source_lang, target_lang, context, name_state=name_state
        )

    def _call_api_raw(self, prompt, max_tokens=8192):
        self.prompts.append(prompt)
        if self.answers:
            answer = self.answers.pop(0)
        else:
            # 如果程序多发了请求，仍返回有效译文，让测试明确指出多发及错位。
            answer = _answer([
                f"意外重复翻译第{len(self.prompts)}次。"
                for _ in self.target_batches[-1]
            ])
        if isinstance(answer, BaseException):
            if self.before_interrupt:
                self.before_interrupt()
            raise answer
        return answer, {"usage": {}}


class _Checkpoint:
    def save(self, *_args, **_kwargs):
        pass


def _run_step(tmp_path, segments):
    return worker._step_translate(
        "translate", segments, tmp_path / "translated.json", [{"platform": "fake"}],
        False, {}, tmp_path, len(segments), _Checkpoint(),
        include_failure_details=True,
    )


@pytest.mark.parametrize("bad_text", ["", "这句包含---不合格内容"], ids=["empty", "invalid"])
def test_complete_numbered_batch_only_retries_bad_subtitle(tmp_path, monkeypatch, bad_text):
    first = _original_translations()
    first[_BAD_POSITION] = bad_text
    replacement = "单独补回第十二条。"
    llm = _ScriptedLLM([_answer(first), _answer([replacement])])
    other_llm = _ScriptedLLM([_answer([replacement])])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm, other_llm])
    segments = _segments()

    result = _run_step(tmp_path, segments)

    assert len(llm.prompts) == 2, "应只请求一次整批和一次坏句补翻"
    assert llm.target_batches == [_sources(), [_sources()[_BAD_POSITION]]]
    assert other_llm.prompts == [], "补翻应继续使用原来的模型"
    expected = _original_translations()
    expected[_BAD_POSITION] = replacement
    assert [(segment.id, segment.zh) for segment in segments] == [
        (1000 + index * 3, text) for index, text in enumerate(expected)
    ]
    assert result[0] == []
    assert result[2] == 38


@pytest.mark.parametrize("number_problem", ["missing", "duplicate"])
def test_incomplete_or_duplicate_numbering_does_not_use_single_subtitle_retry(
    tmp_path, monkeypatch, number_problem
):
    invalid_reply = json.loads(_answer(_original_translations()))
    rows = invalid_reply["subtitles"]
    if number_problem == "missing":
        rows.pop(_BAD_POSITION)
    else:
        rows[_BAD_POSITION]["index"] = _BAD_POSITION - 1
    corrected = [f"整批重答译文第{index:02d}条。" for index in range(38)]
    llm = _ScriptedLLM([
        json.dumps(invalid_reply, ensure_ascii=False),
        _answer(corrected),
    ])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])
    segments = _segments()

    result = _run_step(tmp_path, segments)

    # 编号关系不明确，继续沿用既有整批恢复；不能当作已确认只坏第 12 条。
    assert llm.target_batches == [_sources(), _sources()]
    assert len(llm.prompts) == 2
    assert [(segment.id, segment.zh) for segment in segments] == [
        (1000 + index * 3, text) for index, text in enumerate(corrected)
    ]
    assert result[0] == []


def test_interrupted_single_retry_saves_other_subtitles_and_resume_only_retries_bad_one(
    tmp_path, monkeypatch
):
    first = _original_translations()
    first[_BAD_POSITION] = ""
    snapshot_path = tmp_path / ".snapshot.json"
    snapshots_before_retry = []

    def observe_snapshot_before_interrupt():
        snapshots_before_retry.append(
            json.loads(snapshot_path.read_text(encoding="utf-8"))
            if snapshot_path.exists() else None
        )

    llm = _ScriptedLLM(
        [_answer(first), SystemExit("模拟补翻中断")],
        before_interrupt=observe_snapshot_before_interrupt,
    )
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])

    with pytest.raises(SystemExit, match="模拟补翻中断"):
        _run_step(tmp_path, _segments())

    expected_saved = {
        str(1000 + index * 3): text
        for index, text in enumerate(_original_translations())
        if index != _BAD_POSITION
    }
    assert snapshots_before_retry and snapshots_before_retry[0] is not None, "补翻前应已有断点"
    assert snapshots_before_retry[0]["items"] == expected_saved
    assert llm.target_batches == [_sources(), [_sources()[_BAD_POSITION]]]
    assert len(llm.prompts) == 2

    replacement = "单独补回第十二条。"
    resumed_llm = _ScriptedLLM([_answer([replacement])])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [resumed_llm])
    resumed_segments = _segments()
    result = _run_step(tmp_path, resumed_segments)

    assert resumed_llm.target_batches == [[_sources()[_BAD_POSITION]]]
    assert len(resumed_llm.prompts) == 1
    expected = _original_translations()
    expected[_BAD_POSITION] = replacement
    assert [(segment.id, segment.zh) for segment in resumed_segments] == [
        (1000 + index * 3, text) for index, text in enumerate(expected)
    ]
    assert result[0] == []
    assert result[2] == 38
    saved = json.loads(snapshot_path.read_text(encoding="utf-8"))["items"]
    assert saved == {str(segment.id): segment.zh for segment in resumed_segments}


def test_corrected_numbered_batch_only_retries_bad_subtitle(tmp_path, monkeypatch):
    broken_numbering = json.loads(_answer(_original_translations()))
    broken_numbering["subtitles"].pop(_BAD_POSITION)
    corrected = _original_translations()
    corrected[_BAD_POSITION] = ""
    replacement = "纠正后单独补回第十二条。"
    llm = _ScriptedLLM([
        json.dumps(broken_numbering, ensure_ascii=False),
        _answer(corrected),
        _answer([replacement]),
    ])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])
    segments = _segments()

    _run_step(tmp_path, segments)

    assert llm.target_batches == [_sources(), _sources(), [_sources()[_BAD_POSITION]]]
    expected = _original_translations()
    expected[_BAD_POSITION] = replacement
    assert [segment.zh for segment in segments] == expected


def test_corrected_batch_saves_good_subtitles_before_retry_and_recovers(tmp_path, monkeypatch):
    broken_numbering = json.loads(_answer(_original_translations()))
    broken_numbering["subtitles"].pop(_BAD_POSITION)
    corrected = _original_translations()
    corrected[_BAD_POSITION] = ""
    snapshot_path = tmp_path / ".snapshot.json"
    observed = []

    def observe_before_interrupt():
        observed.append(json.loads(snapshot_path.read_text(encoding="utf-8"))
                        if snapshot_path.exists() else None)

    llm = _ScriptedLLM([
        json.dumps(broken_numbering, ensure_ascii=False),
        _answer(corrected),
        SystemExit("模拟纠正后补翻中断"),
    ], before_interrupt=observe_before_interrupt)
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])

    with pytest.raises(SystemExit, match="模拟纠正后补翻中断"):
        _run_step(tmp_path, _segments())

    expected_saved = {str(1000 + index * 3): text
                      for index, text in enumerate(_original_translations())
                      if index != _BAD_POSITION}
    assert observed and observed[0] is not None
    assert observed[0]["items"] == expected_saved
    assert llm.target_batches == [_sources(), _sources(), [_sources()[_BAD_POSITION]]]

    resumed = _ScriptedLLM([_answer(["恢复后补回第十二条。"])])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [resumed])
    segments = _segments()
    _run_step(tmp_path, segments)
    assert resumed.target_batches == [[_sources()[_BAD_POSITION]]]
    assert segments[_BAD_POSITION].zh == "恢复后补回第十二条。"
    assert all(segment.zh == _original_translations()[index]
               for index, segment in enumerate(segments) if index != _BAD_POSITION)


def test_failed_single_retry_keeps_original_without_calling_second_model(tmp_path, monkeypatch):
    first = _original_translations()
    first[_BAD_POSITION] = ""
    llm = _ScriptedLLM([_answer(first), _answer([""])])
    other_llm = _ScriptedLLM([_answer(_original_translations())])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm, other_llm])
    segments = _segments()

    result = _run_step(tmp_path, segments)

    assert llm.target_batches == [_sources(), [_sources()[_BAD_POSITION]]]
    assert other_llm.target_batches == []
    expected = _original_translations()
    expected[_BAD_POSITION] = _sources()[_BAD_POSITION]
    assert [segment.zh for segment in segments] == expected
    assert result[4]["kept_original_count"] == 1


def test_each_completed_single_retry_is_saved_before_next_request(tmp_path, monkeypatch):
    second_bad = 20
    first = _original_translations()
    first[_BAD_POSITION] = ""
    first[second_bad] = ""
    snapshot_path = tmp_path / ".snapshot.json"
    observed = []

    def observe_before_interrupt():
        observed.append(json.loads(snapshot_path.read_text(encoding="utf-8"))
                        if snapshot_path.exists() else None)

    first_replacement = "已补回第十二条。"
    llm = _ScriptedLLM([_answer(first), _answer([first_replacement]),
                        SystemExit("模拟第二句补翻中断")],
                       before_interrupt=observe_before_interrupt)
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [llm])

    with pytest.raises(SystemExit, match="模拟第二句补翻中断"):
        _run_step(tmp_path, _segments())

    expected_saved = {str(1000 + index * 3): text
                      for index, text in enumerate(_original_translations())
                      if index != second_bad}
    expected_saved[str(1000 + _BAD_POSITION * 3)] = first_replacement
    assert observed and observed[0] is not None
    assert observed[0]["items"] == expected_saved
    assert llm.target_batches == [_sources(), [_sources()[_BAD_POSITION]], [_sources()[second_bad]]]

    resumed = _ScriptedLLM([_answer(["已补回第二十一条。"])])
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _keys: [resumed])
    segments = _segments()
    _run_step(tmp_path, segments)
    assert resumed.target_batches == [[_sources()[second_bad]]]
    assert segments[_BAD_POSITION].zh == first_replacement
    assert segments[second_bad].zh == "已补回第二十一条。"
