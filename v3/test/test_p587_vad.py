"""P587 用本地人声地图决定哪些短句进拆句批次。"""
from types import SimpleNamespace

import pytest

from backend import worker
from backend.core import sentence_splitter as ss


def _seg(text, zh, words):
    return SimpleNamespace(
        id=0, text=text, zh=zh, start=words[0][1], end=words[-1][2],
        words=[dict(word=word, start=a, end=b) for word, a, b in words],
    )


def _map(*intervals):
    return {"map_status": "ok", "sampling_rate": 1000,
            "intervals": [dict(start_sample=a, end_sample=b) for a, b in intervals]}


def _observe_batch(monkeypatch):
    selected = []

    def capture(segments, indexes, *args, **kwargs):
        selected.extend(segments[i] for i in indexes)
        return [[segments[i]] for i in indexes]

    monkeypatch.setattr(ss, "_split_long_segments", capture)
    return selected


@pytest.mark.parametrize(("quiet_ms", "send"), [
    (400, False), (900, False), (1050, False), (1499, False), (1500, True), (1840, True),
])
def test_continuous_silence_in_a_word_gap(monkeypatch, quiet_ms, send):
    selected = _observe_batch(monkeypatch)
    seg = _seg("わかりました。", "明白了。", [("わかりまし", 0, 1), ("た。", 3, 4)])
    ss.llm_split_segments([seg], on_wait=None, source_language="ja",
                          sound_map=_map((0, 1000), (1000 + quiet_ms, 4000)))
    assert bool(selected) == send


def test_separate_quiet_spans_do_not_add_up(monkeypatch):
    selected = _observe_batch(monkeypatch)
    seg = _seg("阿定好像没精神。", "阿定好像没精神。", [("阿定", 0, 0.5), ("好像没精神", 4.0, 5)])
    ss.llm_split_segments([seg], on_wait=None,
                          sound_map=_map((0, 500), (1800, 2800), (4000, 5000)))
    assert selected == []


def test_unpunctuated_18_second_gap_survives_even_when_vad_detects_no_words(monkeypatch):
    selected = _observe_batch(monkeypatch)
    # FAIZ15 -25。首词是零时长，次词有实测时长；同时去除原文和译文的内句号。
    seg = _seg("やめろ草が", "住手草加", [
        ("やめろ", 24.957, 24.957), ("草", 43.097, 43.257), ("が", 43.257, 43.417)])
    ss.llm_split_segments([seg], on_wait=None, sound_map=_map((0, 500), (45000, 46000)))
    assert selected == [seg]


def test_clear_internal_stop_and_wide_sentence_survive_without_vad_pause(monkeypatch):
    selected = _observe_batch(monkeypatch)
    stop = _seg("やめろ。草加", "住手草加", [("やめろ", 0, 1), ("草加", 1, 2)])
    wide = _seg("こんにちは", "我一早就在车站附近等了足足两个小时", [("こんにちは", 2, 5)])
    ss.llm_split_segments([stop, wide], on_wait=None, sound_map=_map((0, 5000)))
    assert selected == [stop, wide]


def test_consecutive_final_stops_are_not_two_sentences(monkeypatch):
    selected = _observe_batch(monkeypatch)
    seg = _seg("やめろ！？", "住手？！", [("やめ", 0, 1), ("ろ", 1, 2)])
    ss.llm_split_segments([seg], on_wait=None, sound_map=_map((0, 2000)))
    assert selected == []


def test_legacy_call_without_map_and_english_keep_word_pause_trigger(monkeypatch):
    selected = _observe_batch(monkeypatch)
    ja = _seg("同じ人間。", "同样的人类。", [("同じ", 0, 1), ("人間", 2.1, 3)])
    en = _seg("Are we human?", "我们是人类吗？", [("Are we", 0, 1), ("human?", 2.1, 3)])
    ss.llm_split_segments([ja], on_wait=None)
    ss.llm_split_segments([en], on_wait=None, sound_map=_map((0, 3000)))
    assert selected == [ja, en]


def test_worker_map_reaches_short_sentence_selection(monkeypatch, tmp_path):
    selected = _observe_batch(monkeypatch)
    seg = _seg("同じ人間。", "同样的人类。", [("同じ", 0, 1), ("人間", 2.1, 3)])
    worker._step_subtitle([seg], [], {}, tmp_path / "result.srt", None,
                          False, "yes", None, 1920, 1080, "ja", _map((0, 3000)))
    assert selected == []


def _parse_reply(segments, reply, *, numbered=True):
    backend = SimpleNamespace(translate_raw=lambda prompt, max_tokens: SimpleNamespace(translated=[reply]))
    stats = {}
    result = ss._llm_batch_split(segments, backend, stats, on_wait=None,
                                 language="日文" if numbered else "英文", numbered=numbered)
    return result, stats


def test_bare_number_keeps_matching_sentence_at_its_batch_index():
    batch = [_seg("同じ人間。", "同样的人类。", [("同じ", 0, 1), ("人間", 1, 2)]) for _ in range(18)]
    batch.append(_seg("わかりました。", " 明白了。 ", [("わかりました。", 2, 3)]))
    result, stats = _parse_reply(batch, "[18] 明白了。\n[19] 明白了。")
    assert result[18][0] is batch[18]
    assert stats["kept"] == 1
    assert stats["rejected"] == {"no_answer": 18}


@pytest.mark.parametrize(("reply", "zh", "numbered"), [
    ("[0] 明白了。 ‖ 1", "明白了。", True),
    ("[0] 明白了。\n[0] 明白了。", "明白了。", True),
    ("[0] 明白了。\n[0] 懂了。 ‖ 1", "明白了。", True),
    ("[0] 懂了。", "明白了。", True),
    ("[0] 明白了", "明白了。", True),
    ("[0] 建议：明白了。", "建议：明白了。", True),
    ("[0] 明白了。", "明白了。", False),
])
def test_invalid_bare_reply_does_not_count_as_kept(reply, zh, numbered):
    source = "わかりました。" if numbered else "Understood."
    seg = _seg(source, zh, [(source, 0, 2)])
    result, stats = _parse_reply([seg], reply, numbered=numbered)
    assert result[0][0] is seg
    assert stats.get("kept", 0) == 0
    assert sum(stats["rejected"].values()) == 1


@pytest.mark.parametrize("formal_first", [False, True])
def test_formal_subparts_take_precedence_over_bare_number(formal_first):
    seg = _seg("やめろ。草加", "住手。草加。", [("やめろ。", 0, 1), ("草加", 1, 2)])
    bare = "[0] 住手。草加。"
    formal = "[0.1] 住手。\n[0.2] 草加。 ‖ 1"
    reply = "\n".join((formal, bare) if formal_first else (bare, formal))
    result, stats = _parse_reply([seg], reply)
    assert result[0][0].zh == "住手。" + ss._SPLIT_MARK + "草加。"
    assert result[0][0].ai_cut_ids == {2: 1}
    assert stats["adopted"] == 1 and stats.get("kept", 0) == 0
    assert stats["rejected"] == {}


def _split_with_replies(segments, *replies):
    prompts = []

    def respond(prompt, max_tokens):
        prompts.append(prompt)
        return SimpleNamespace(translated=[replies[len(prompts) - 1]])

    backend = SimpleNamespace(translate_raw=respond)
    return ss.llm_split_segments(segments, backend, on_wait=None, source_language="ja"), prompts


@pytest.mark.parametrize("label", ["[0.1]", "[0]"])
def test_numbered_19_han_single_joins_the_existing_fill_reask(label, caplog):
    left, right = "请把收到的资料放在桌上，", "等我开完会再整理。"
    whole = _seg("机に置いて後で整理する", left + right, [("机に置いて", 0, 2), ("後で整理する", 2, 4)])
    other = _seg("待て。行くぞ。", "等等。走吧。", [("待て。", 4, 5), ("行くぞ。", 5, 6)])
    first = f"{label} {whole.zh}\n[1.1] 等等。\n[1.2] 走吧。"
    second = f"[0.1] {left}\n[0.2] {right} ‖ 1\n[补0] 1"
    with caplog.at_level("INFO", logger=ss.__name__):
        (recut, filled), prompts = _split_with_replies([whole, other], first, second)
    assert len(prompts) == 2
    assert whole.zh in prompts[1] and "[补0] 等等。 ‖ 走吧。" in prompts[1]
    assert recut.zh == left + ss._SPLIT_MARK + right
    assert recut.ai_cut_ids == {ss._cut_key(left): 1}
    assert filled.ai_cut_ids == {2: 1}
    assert whole.zh == left + right
    assert "发出 2 条，采用 2 条，正常保留 0 条，未采用 0 条" in caplog.text


def test_unsplit_after_one_numbered_reask_returns_to_local_layout(caplog):
    zh = "请把收到的资料放在桌上，等我开完会再整理。"
    seg = _seg("机に置いて後で整理する", zh, [("机に置いて", 0, 2), ("後で整理する", 2, 4)])
    with caplog.at_level("INFO", logger=ss.__name__):
        (result,), prompts = _split_with_replies([seg], f"[0] {zh}", f"[0.1] {zh}")
    assert len(prompts) == 2
    assert result.zh == zh and getattr(result, "ai_cut_ids", None) is None
    assert "发出 1 条，采用 0 条，正常保留 0 条，未采用 1 条" in caplog.text


@pytest.mark.parametrize("label", ["[0.1]", "[0]"])
@pytest.mark.parametrize("zh", ["明白了。", "请把今天收到的资料放在会议室的桌子上。"])
def test_numbered_single_through_18_han_does_not_trigger_reask(label, zh, caplog):
    seg = _seg("わかりました。", zh, [("わかりまし", 0, 1), ("た。", 3, 4)])
    with caplog.at_level("INFO", logger=ss.__name__):
        (result,), prompts = _split_with_replies([seg], f"{label} {zh}")
    assert result is seg and len(prompts) == 1
    assert "正常保留 1 条" in caplog.text
