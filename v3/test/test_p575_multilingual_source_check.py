"""P575 多语言词时间纠偏、人声限制与两种主引擎的合同。"""

import json
from types import SimpleNamespace

import pytest

from backend.core import source_check
from test import transcription_envelope_from_segments
from test.test_source_check import _ok_map, _w


@pytest.mark.parametrize("text", [
    "です。", "すごい！", "「はい。」", "真的吗？", "Hello…”", "終わり．",
    "Hello.", "Really?", "Stop!", "はい。』）】》〉〕］｝", "Yes.\"'’)]",
])
def test_sentence_end_blocks_b_and_keeps_start_in_a(text):
    def words(end):
        return [_w(text, 0.0, end), _w("Next.", 6.0, 6.3)]

    # 贴后候选本身有人声，只有句末检查会挡住规则 B。
    voice = [(5.3, 6.0)]
    short = words(1.0)
    assert source_check.check_word_times(short, voice) == (short, [], [])

    fixed, changes, skipped = source_check.check_word_times(words(2.5), voice)
    end = round(source_check._normal_length(text), 3)
    assert (fixed[0]["start"], fixed[0]["end"]) == (0.0, end)
    assert changes == [{"index": 0, "word": text, "rule": "A-句末保开头",
                        "old": [0.0, 2.5], "new": [0.0, end]}]
    assert skipped == []


def test_cjk_sentence_end_also_breaks_lonely_run():
    words = [_w("語", 0.0, 0.4), _w("「はい。」", 0.5, 1.0),
             _w("宇宙", 1.1, 1.5), _w("です。", 4.0, 4.4)]
    fixed, changes, skipped = source_check.check_word_times(words, [(3.8, 4.0)])
    assert (fixed[2]["start"], fixed[2]["end"]) == (3.64, 4.0)
    assert [(change["index"], change["rule"]) for change in changes] == [(2, "B-孤词贴后")]
    assert skipped == []


@pytest.mark.parametrize("text, seconds, has_cjk", [
    ("All", 0.20, False),
    ("Exactly.", 0.42, False),
    ("café", 0.24, False),
    ("cafe\u0301", 0.24, False),
    ("pīnyīn", 0.36, False),
    ("alphabetical", 0.60, False),
    ("です。", 0.36, True),
    ("広がる", 0.54, True),
    ("がぱ", 0.36, True),
    ("か\u3099は\u309a", 0.36, True),  # NFD 分解的「がぱ」
    ("か\u309a", 0.20, True),  # 组合符留在 NFC 结果中时也不计数
    ("中", 0.20, True),
    ("中文", 0.36, True),
    ("看字幕", 0.54, True),
    ("中文字幕", 0.60, True),
    ("한글", 0.36, True),
    ("한글", 0.36, True),
    ("AI中文", 0.48, True),
    ("GoかなA", 0.54, True),
    ("1a23b45c6d", 0.24, False),
    ("①12３。？…", 0.20, False),
    ("Привет", 0.20, False),
])
def test_word_length_uses_normalized_glyphs(text, seconds, has_cjk):
    assert source_check._normal_length(text) == pytest.approx(seconds)
    assert source_check._has_cjk_glyph(text) is has_cjk


@pytest.mark.parametrize("text, original_voice, new_voice", [
    ("住手", 0.80, 0.27),  # 新位的 0.27 秒占 0.36 秒的 75%
    ("Привет", 1.00, 0.20),
    ("から、", 0.86, 0.36),
    ("Well", 0.30, 0.24),
    ("한글", 0.30, 0.36),
])
def test_b_blocks_when_original_position_has_at_least_30_percent_voice(text, original_voice, new_voice):
    words = [_w(text, 0.0, 1.0), _w("Next.", 4.0, 4.4)]
    voice = [(0.0, original_voice), (4.0 - new_voice, 4.0)]
    assert source_check.check_word_times(words, voice) == (words, [], [])


@pytest.mark.parametrize("text, voice", [("は", []), ("者", [(3.97, 4.0)]), ("AI宇宙", [])])
def test_b_cjk_requires_20_percent_voice_at_the_new_position(text, voice):
    words = [_w(text, 0.0, 1.0), _w("Next.", 4.0, 4.4)]
    assert source_check.check_word_times(words, voice) == (words, [], [])


@pytest.mark.parametrize("text, voice, new_start", [
    ("広がる", [(3.85, 4.0)], 3.46),
    ("宇宙", [(3.92, 4.0)], 3.64),
    ("The", [], 3.80),
    ("Well", [(0.0, 0.29)], 3.76),
])
def test_b_moves_with_new_voice_for_cjk_or_without_new_voice_for_english(text, voice, new_start):
    words = [_w(text, 0.0, 1.0), _w("Next.", 4.0, 4.4)]
    fixed, changes, skipped = source_check.check_word_times(words, voice)
    assert fixed == [_w(text, new_start, 4.0), words[1]]
    assert changes == [{"index": 0, "word": text, "rule": "B-孤词贴后",
                        "old": [0.0, 1.0], "new": [new_start, 4.0]}]
    assert skipped == []


@pytest.mark.parametrize("text, end, voiced_end, shortened_end", [
    ("啊——！", 3.2, 2.6, 0.20),
    ("Exactly.", 2.48, 2.48, 0.42),
    ("Wait!", 2.5, 2.0, 0.24),  # 恰好 80%
])
def test_a_protects_long_sounds_and_trims_below_80_percent(text, end, voiced_end, shortened_end):
    words = [_w(text, 0.0, end), _w("Next.", 6.0, 6.4)]
    assert source_check.check_word_times(words, [(0.0, voiced_end)]) == (words, [], [])

    fixed, changes, skipped = source_check.check_word_times(words, [(0.0, end * 0.79)])
    assert fixed == [_w(text, 0.0, shortened_end), words[1]]
    assert [change["rule"] for change in changes] == ["A-句末保开头"]
    assert skipped == []


def test_a_protects_long_sound_even_without_sentence_end():
    words = [_w("広がる", 0.0, 2.5), _w("次。", 6.0, 6.3)]
    assert source_check.check_word_times(words, [(0.0, 2.0), (5.5, 6.0)]) == (words, [], [])


@pytest.mark.parametrize("text, next_start, voice, expected", [
    ("Hello", 6.0, [(0.0, 0.75), (5.7, 6.0)], (2.2, 2.5)),  # 原位恰好 30%
    ("宇宙", 6.0, [(0.0, 0.75), (5.7, 6.0)], (2.14, 2.5)),
    ("宇宙", 6.0, [(5.95, 6.0)], (2.14, 2.5)),  # 新位不足 20%
    ("宇宙", 6.0, [(5.9, 6.0)], (5.64, 6.0)),
    ("Hello", 6.0, [], (5.7, 6.0)),
    ("宇宙", 4.49, [], (2.14, 2.5)),  # 空档不到 2 秒
])
def test_a_keep_end_only_crosses_gap_when_voice_gates_allow_it(text, next_start, voice, expected):
    words = [_w(text, 0.0, 2.5), _w("Next.", next_start, next_start + 0.4)]
    fixed, changes, skipped = source_check.check_word_times(words, voice)
    assert fixed == [_w(text, *expected), words[1]]
    assert changes == [{"index": 0, "word": text, "rule": "A-保结尾",
                        "old": [0.0, 2.5], "new": list(expected)}]
    assert skipped == []


@pytest.mark.parametrize("text, start, end, next_start, voice, expected", [
    ("Well", 100.0, 101.0, 104.0, [(100.0, 100.3)], (100.0, 101.0)),  # 原位 30%
    ("者", 5.0, 6.0, 9.0, [(8.96, 9.0)], (8.8, 9.0)),  # 规则 B 新位 20%
    ("者", 4.0, 6.5, 9.0, [(8.96, 9.0)], (8.8, 9.0)),  # 规则 A 跨空档新位 20%
    ("啊——！", 14.0, 17.2, 20.0, [(14.0, 16.56)], (14.0, 17.2)),  # 长音 80%
])
def test_voice_thresholds_are_inclusive_at_nonzero_times(text, start, end, next_start, voice, expected):
    words = [_w(text, start, end), _w("Next.", next_start, next_start + 0.4)]
    fixed, _, skipped = source_check.check_word_times(words, voice)
    assert fixed == [_w(text, *expected), words[1]]
    assert skipped == []


def test_disabling_cjk_b_leaves_cjk_a_and_english_b_enabled(monkeypatch):
    monkeypatch.setattr(source_check, "_ENABLE_CJK_RULE_B", False)
    words = [_w("宇宙", 0.0, 0.6), _w("です。", 4.0, 7.0),
             _w("The", 8.0, 8.4), _w("end.", 12.0, 12.4)]
    fixed, changes, skipped = source_check.check_word_times(words, [(3.8, 4.0)])
    assert fixed == [words[0], _w("です。", 4.0, 4.36), _w("The", 11.8, 12.0), words[3]]
    assert [(change["index"], change["rule"]) for change in changes] == [
        (2, "B-孤词贴后"), (1, "A-句末保开头")]
    assert skipped == []


@pytest.mark.parametrize("language, text, end", [
    ("en", "Hello.", 1.30), ("ja", "です。", 1.36),
    ("zh", "住手！", 1.36), ("ko", "한글.", 1.36),
])
@pytest.mark.parametrize("primary", ["qwen", "whisper"])
def test_worker_applies_only_when_actual_primary_is_qwen(tmp_path, language, text, end, primary):
    from backend import worker

    words = [_w(text, 1.0, 3.5)]
    receipt = transcription_envelope_from_segments(
        worker, [SimpleNamespace(words=words)], engine=primary, language=language).receipt
    fixed = worker._source_checked_words(receipt, _ok_map(), tmp_path).words
    record = json.loads((tmp_path / "source_check.json").read_text())

    assert record["actual_primary"] == primary
    assert record["applied"] is (primary == "qwen")
    assert record["changes"][0]["new"] == [1.0, end]
    assert fixed[0]["end"] == (end if primary == "qwen" else 3.5)
    assert receipt.source_words[0]["end"] == 3.5
