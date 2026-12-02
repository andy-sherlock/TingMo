"""普通词漏译的逐句质量检查，以及正常保留的英文。全部使用本地替身。"""

import json

import pytest

from backend.translation import base, orchestrator as orch
from test.test_p392_translation_protocol import _CannedLLM


@pytest.mark.parametrize(("text", "leak"), [
    ("她 sadly 搬走了", "sadly"),
    ("她sadly搬走了", "sadly"),
    ("我 really 想念她。", "really"),
    ("其实她 actually 搬走了。", "actually"),
    ("Autumn sadly 搬走了。", "sadly"),
    ("她说「我 sadly 搬走了」。", "sadly"),
    ("「sadly」的意思是遗憾地，她 actually 搬走了。", "actually"),
    ("她 really 表示很遗憾。", "really"),
    ("她 actually 就是想走。", "actually"),
])
def test_ordinary_untranslated_word_is_rejected(text, leak):
    assert base._untranslated_english_word(text) == leak


@pytest.mark.parametrize("text", [
    "可惜她搬走了。",
    "Autumn 和 Annika 在 YouTube 见过。",
    "这是 Smart Brain，节目在 Netflix 上播出。",
    "这段的片头曲是 Can you feel。",
    "他在 Café de Flore 见到她。",
    "使用 OK、AI、TV、OP、ED、BGM、VIP、DIY、CEO。",
    "用 1080p、60fps、2km、3kg、20cm、5mm、1s、10ms。",
    "单位是 km、kg、cm、mm、fps、s、ms。",
    "用 gpt-4o 或 wh-1000xm5 也可以。",
    '“sadly”是「遗憾地」，“really”表示“确实”。',
    "这里的 sadly 的意思是遗憾地。",
    "我们来学 sadly 这个单词。",
    "我们先学单词 actually。",
    "we will keep walking in the rain",
    "♪ we will keep walking in the rain ♪",
])
def test_intentionally_retained_foreign_text_is_allowed(text):
    assert base._untranslated_english_word(text) is None


def _name_batch(*texts, terms=()):
    return json.dumps({
        "subtitles": [{"index": i, "text": text} for i, text in enumerate(texts)],
        "terms": list(terms),
    }, ensure_ascii=False)


def _run_context(monkeypatch, texts, *answers):
    replies = iter(answers)

    def reply(_prompt):
        result = next(replies, None)
        if result is None:
            pytest.fail("发出了不必要的翻译重试")
        return result

    llm = _CannedLLM(reply)
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [llm])
    kept, accepted = [], []
    result = orch.translate_with_orchestrator(
        texts, api_keys=[{}], context_aware=True, name_state={},
        progress_callback=lambda *_: None,
        kept_original_callback=kept.append,
        name_item_callback=lambda i, text, *_: accepted.append((i, text)),
    )
    return result, llm.prompts, kept, accepted


_SUMMARY = "## 术语表\n无\n\n## 内容摘要\n这是几个人的谈话。"
_SOURCE = "She sadly moved away."
_LEAK = "她 sadly 搬走了。"
_CORRECT = "可惜她搬走了。"


def test_only_bad_line_is_retried_with_both_sides_of_film_glossary(monkeypatch):
    summary = "## 术语表\ngyrocore → 核心\nEcho Unit → nextcore\n\n## 内容摘要\n人物谈起两种部件。"
    glossary_lines = ("gyrocore 已就绪。", "nextcore 已开启。")
    result, prompts, kept, accepted = _run_context(
        monkeypatch, ["The gyrocore is ready.", "Echo Unit is on.", _SOURCE],
        summary, _name_batch(*glossary_lines, _LEAK, terms=[
            {"source": "sadly", "target": "sadly", "kind": "unknown"},
        ]), _name_batch(_CORRECT),
    )

    assert result[0] == [*glossary_lines, _CORRECT]
    assert result[4] == {}
    assert len(prompts) == 3 and "本次只翻译第 2 条" in prompts[-1]
    assert "gyrocore → 核心" in prompts[-1] and "Echo Unit → nextcore" in prompts[-1]
    assert kept == [] and accepted == list(enumerate(result[0]))


def test_recovered_batch_still_retries_a_leaked_word(monkeypatch):
    result, prompts, kept, _accepted = _run_context(
        monkeypatch, [_SOURCE, "See you tomorrow."], _SUMMARY,
        _name_batch(_LEAK),  # 条数不齐，进入整批纠正。
        _name_batch(_LEAK, "明天见。"), _name_batch(_CORRECT),
    )

    assert result[0] == [_CORRECT, "明天见。"] and kept == []
    assert len(prompts) == 4 and "条数与输入不符" in prompts[2]
    assert "本次只翻译第 0 条" in prompts[3]


def test_same_leak_on_retry_keeps_source_instead_of_saving_bad_chinese(monkeypatch):
    result, prompts, kept, accepted = _run_context(
        monkeypatch, [_SOURCE], _SUMMARY, _name_batch(_LEAK), _name_batch(_LEAK),
    )

    assert result[0] == [_SOURCE] and result[4] == {0: "quality_rejected"}
    assert len(prompts) == 3 and kept == [0] and accepted == [(0, _SOURCE)]


def test_missing_film_reference_falls_back_and_still_retries_the_leak(monkeypatch):
    result, prompts, kept, _accepted = _run_context(
        monkeypatch, [_SOURCE], "", "", _name_batch(_LEAK), _name_batch(_CORRECT),
    )

    assert result[0] == [_CORRECT] and result[4] == {} and kept == []
    assert len(prompts) == 4 and "【内容摘要】" not in prompts[-1]


def test_marked_lyrics_and_english_example_need_no_retry(monkeypatch):
    texts = ["♪ we will keep walking in the rain ♪", '"really"']
    result, prompts, kept, _accepted = _run_context(
        monkeypatch, texts, _SUMMARY, _name_batch(*texts),
    )

    assert result[0] == texts and result[4] == {} and kept == []
    assert len(prompts) == 2


@pytest.mark.parametrize(("source", "translated"), [
    ('What does "spaz," a total spaz, mean for someone who doesn’t know English?',
     "你会怎么解释——“spaz”，完全是个spaz，对不懂英语的人是什么意思？"),
    ("So you used to tell some fibs. A fib is a little lie, like a white lie.",
     "所以你以前会撒点小谎。fib就是小谎，善意的小谎，我们这么说。"),
    ("今一人一人の胸の中、目を覚ませた Time to go 強く会うためにまた守ること。",
     "此刻在每个人心中，觉醒吧 Time to go，为了坚强地相遇再次守护。"),
])
def test_previous_blind_review_definitions_and_lyrics_need_no_retry(monkeypatch, source, translated):
    result, prompts, kept, _accepted = _run_context(
        monkeypatch, [source], _SUMMARY, _name_batch(translated),
    )

    assert result[0] == [translated] and result[4] == {} and kept == []
    assert len(prompts) == 2
