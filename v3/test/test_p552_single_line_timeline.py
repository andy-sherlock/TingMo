"""P552：源头一行排轴合同。只用构造词表，不联网、不读取黄金缓存。"""

import copy
import re
from dataclasses import fields
from types import SimpleNamespace

import pytest

from backend.core import display_timeline as dt


def _words(n=24, start=0.0, end=6.0):
    step = (end - start) / n
    return [{"word": f"word{k}", "start": start + k * step,
             "end": start + (k + 1) * step} for k in range(n)]


def _seg(zh, *, start=0.0, end=6.0, words=None):
    ws = _words(start=start, end=end) if words is None else words
    return SimpleNamespace(start=start, end=end, zh=zh, words=ws,
                           text=" ".join(w["word"] for w in ws))


def _visible(text):
    return re.sub(r"\s+", "", dt._render_line(text))


def _split(zh, *, end=6.0, words=None):
    rep = dt.TimelineReport()
    rows = dt._split_to_fit(0.0, end, zh, _words(end=end) if words is None else words,
                            rep, closes_mid=not dt._ends_sentence(zh))
    return rows, rep


def _assert_ordinary_pieces(rows, original):
    assert "".join(_visible(r[2]) for r in rows) == _visible(original)
    for start, end, text, _ws in rows:
        assert dt._han_count(text) <= 16
        assert dt._han_count(text) >= 5 or dt._ends_sentence(text)
        assert end - start >= dt.MIN_DISPLAY_S - 1e-9
        assert dt._han_speed(start, end, text) <= 9 + 1e-9
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(rows, rows[1:]))


@pytest.mark.parametrize("symbol", [
    "_PREF_GUARD_ROUNDS", "_Rules", "_RULES", "_entry_too_fast", "_pref_legal_cut",
    "_pref_piece_ok", "_best_merge_window_pref", "_split_three_line_screen",
    "_wrap_break_positions", "_english_cut_at", "_reads_too_fast",
    "_rework_double_line_screens", "_rework_double_line_screen", "_original_break",
    "_resplit_over_two_lines", "wrap_lines", "_base_wrap", "_wrap_d", "_wrap_with",
    "_best_break", "_base_tier", "_tier_c", "_tier_d", "_tier_marked", "_tier_d5",
    "_over", "_break_tier", "_originally_needs_split",
])
def test_old_two_line_symbols_are_removed(symbol):
    assert not hasattr(dt, symbol), f"旧两行符号仍存在：{symbol}"


def test_obsolete_two_line_report_field_is_removed():
    assert "over_two_lines" not in {f.name for f in fields(dt.TimelineReport)}


@pytest.mark.parametrize("zh", [
    "我们今天\n一起出去散步\n然后回家吃饭", "Hello\nworld  我们\t一起走",
    "我们今天一起出去散步然后回家吃饭再继续讨论明天的计划",
])
def test_public_output_and_rendering_never_contain_newlines(zh):
    assert "\n" not in dt._render_line(zh)
    assert not re.search(r"\s{2,}", dt._render_line(zh))
    entries = dt.build_display_timeline([_seg(zh)])
    assert entries and all("\n" not in e.text for e in entries)
    assert "".join(_visible(e.text) for e in entries) == _visible(zh)
    dt.assert_timeline_valid(entries, srt=True, ass=True)


@pytest.mark.parametrize("extra", ["", "呀", "呀呀"])
def test_seventeen_to_nineteen_han_without_natural_seam_stay_whole(extra):
    zh = "我们今天早上一起去了湖边散步看日出" + extra
    assert 17 <= dt._han_count(zh) <= 19
    rows, rep = _split(zh, end=4.0)
    assert len(rows) == 1 and rows[0][2] == zh
    assert rep.single_word_over_max + rep.mapping_failed_splits + rep.no_safe_boundary_splits == 0


def test_twenty_han_without_natural_seam_stay_whole():
    zh = "我们今天早上一起去了湖边散步看日出以后呢"
    assert dt._han_count(zh) == 20
    rows, rep = _split(zh, end=4.0)
    assert len(rows) == 1
    assert rep.single_word_over_max + rep.mapping_failed_splits + rep.no_safe_boundary_splits == 0


def test_natural_seam_is_used_when_both_halves_are_legal():
    zh = "我们今天一起出去散步，然后大家一起回家吃饭"
    assert 17 <= dt._han_count(zh) <= 20
    rows, _rep = _split(zh, end=4.0)
    assert len(rows) == 2
    _assert_ordinary_pieces(rows, zh)


@pytest.mark.parametrize("end", [1.6, 2.0])
def test_natural_seam_cannot_create_fast_or_fragment_screens(end):
    zh = "我们今天早上一起去了湖边，散步看日出呀呀呀"
    assert 17 <= dt._han_count(zh) <= 20
    rows, rep = _split(zh, end=end)
    assert len(rows) == 1
    assert rep.single_word_over_max + rep.mapping_failed_splits + rep.no_safe_boundary_splits == 0


@pytest.mark.parametrize("zh", [
    "我们今天一起出去散步然后回家吃饭再继续讨论明天的计划",
    "我们今天一起出去散步然后回家吃饭再继续讨论明天的计划最后安排下周的旅行活动",
])
def test_over_twenty_han_uses_jieba_seams_and_recurses(zh):
    rows, _rep = _split(zh, end=6.0)
    assert len(rows) >= 2
    _assert_ordinary_pieces(rows, zh)
    p = 0
    for row in rows[:-1]:
        p += len(row[2])
        assert p in dt._jieba_bounds(zh)
        assert zh[p] not in dt._NO_BREAK_BEFORE
        assert not dt._left_ends_with_no_break_word(zh[:p])


def test_word_seams_preserve_title_function_words_numbers_and_double_dash():
    zh = "我们今天一起阅读《平凡的世界》然后在10:25出发——最后回家继续讨论计划"
    rows, _rep = _split(zh, end=6.0)
    assert len(rows) >= 2
    _assert_ordinary_pieces(rows, zh)
    assert any("《平凡的世界》" in r[2] for r in rows)
    assert any("10:25" in r[2] for r in rows)
    assert any("——" in r[2] for r in rows)
    for row in rows[:-1]:
        tail = row[2].rstrip()
        assert not dt._left_ends_with_no_break_word(tail)
    for row in rows[1:]:
        assert row[2][0] not in dt._NO_BREAK_BEFORE


def test_comma_inside_title_waits_until_title_outside_word_seams_are_exhausted():
    zh = "我们今天一起阅读《探索世界，理解生活》然后回家继续讨论未来计划"
    rows, _rep = _split(zh)
    assert len(rows) >= 2
    _assert_ordinary_pieces(rows, zh)
    assert any("《探索世界，理解生活》" in row[2] for row in rows)


@pytest.mark.parametrize("number,expected", [
    ("10" + dt.SPLIT_MARK + ":25", "10:25"),
    ("1" + dt.SPLIT_MARK + ",000", "1,000"),
    ("10:\n25", "10:25"),
])
def test_source_cut_preserves_numbers_across_internal_ai_mark_or_newline(number, expected):
    zh = "我们今天早上出发时间是" + number + "然后大家一起去湖边散步"
    assert dt._han_count(zh) > 20
    entries = dt.build_display_timeline([_seg(zh)])
    assert len(entries) >= 2
    assert any(expected in e.text for e in entries)
    assert "".join(_visible(e.text) for e in entries) == _visible(zh)
    assert all("\n" not in e.text and dt._han_count(e.text) <= 16 for e in entries)
    dt.assert_timeline_valid(entries, srt=True, ass=True)


def test_unmappable_long_screen_is_reported_without_fake_word_times():
    zh = "我们今天一起出去散步然后回家吃饭再继续讨论明天的计划"
    rows, rep = _split(zh, words=[])
    assert len(rows) == 1
    assert rep.single_word_over_max == 1
    entries = dt.build_display_timeline([_seg(zh, words=[])], report=rep)
    assert len(entries) == 1 and rep.unsplit_wide_screens


@pytest.mark.parametrize("zh,field", [
    ("我们今天一起出去散步然后回家吃饭再继续讨论明天的计划", "no_safe_boundary_splits"),
    ("我们今天一起出去散步，然后回家吃饭再继续讨论明天的计划", "mapping_failed_splits"),
])
def test_overlapping_source_words_reject_cut_and_report_correct_failure_category(zh, field):
    words = [{"word": "first", "start": 0.0, "end": 4.0},
             {"word": "second", "start": 2.0, "end": 6.0}]
    rows, rep = _split(zh, words=words)
    assert len(rows) == 1 and rows[0][3] == words
    assert getattr(rep, field) == 1
    assert rep.mapping_failed_splits + rep.no_safe_boundary_splits + rep.single_word_over_max == 1


@pytest.mark.parametrize("joined_han,expected_rows", [(16, 1), (20, 1), (21, 2), (25, 2)])
def test_short_merge_has_sixteen_preferred_twenty_emergency_hard_cap(joined_han, expected_rows):
    assert dt._MERGE_PREFER_HAN == 16
    assert dt._MERGE_MAX_HAN == 20
    fixed = [[0.0, 0.4, "甲" * 6, _words(2, 0.0, 0.4)],
             [0.4, 3.0, "乙" * (joined_han - 6), _words(8, 0.4, 3.0)]]
    merged = dt._merge_still_short(copy.deepcopy(fixed))
    assert len(merged) == expected_rows
    if expected_rows == 1:
        assert dt._han_count(merged[0][2]) == joined_han


def test_merge_prefers_sixteen_han_even_when_other_window_is_shorter():
    fixed = [[0.0, 2.5, "甲" * 11, []], [2.5, 2.9, "乙" * 5, []],
             [2.9, 3.9, "丙" * 12, []]]
    assert dt._best_p466_window(fixed, 1) == (0, 1)
    assert dt._best_merge_window(fixed, 1) == (0, 1)


@pytest.mark.parametrize("fixed", [
    [[0.0, 0.4, "甲" * 6, []], [2.4, 4.0, "乙" * 8, []]],
    [[0.0, 0.4, "甲" * 6, []], [0.4, 7.1, "乙" * 8, []]],
])
def test_short_merge_does_not_cross_two_second_silence_or_seven_second_span(fixed):
    assert dt._best_merge_window(fixed, 0) is None
    assert len(dt._merge_still_short(copy.deepcopy(fixed))) == 2


def test_balance_after_merge_prioritizes_sentence_end_over_comma():
    zh = "我们走吧。今天大家出去散步，然后回家吃晚饭。"
    assert 16 < dt._han_count(zh) <= 20
    fixed = [[0.0, 4.0, zh, _words(24, 0.0, 4.0)]]
    rows = dt._rebalance_wide_screens(fixed)
    assert len(rows) == 2 and rows[0][2] == "我们走吧。"
    _assert_ordinary_pieces(rows, zh)


def test_time_repair_rebalances_the_actual_short_screen_merge_product():
    left, right = "我们走吧。", "今天大家出去散步，然后回家吃晚饭。"
    words = _words(24, 0.0, 4.0)
    rows = dt._repair_times([(0.0, 0.4, left, words[:2]),
                            (0.4, 4.0, right, words[2:])], dt.TimelineReport())
    assert len(rows) == 2 and rows[0][2] == left
    _assert_ordinary_pieces(rows, left + right)


def test_source_long_screen_retries_same_split_after_reading_gap_is_filled():
    zh = "我们今天一起出去散步然后回家吃饭再继续讨论明天的工作计划"
    assert dt._han_count(zh) == 28
    original = _seg(zh, end=2.0)
    rows, _rep = _split(zh, end=2.0, words=original.words)
    assert len(rows) == 1  # 原始两秒不够读，不能提前硬切成快屏。
    following = _seg("大家再见。", start=4.0, end=5.2)
    entries = dt.build_display_timeline([original, following])
    assert len(entries) >= 3
    # 原词都在前两秒，附近锚点及 0/.1/.2/.3 秒延后限制使两边 <=16 无合法刀。
    # 补时后已有合法 10+18 刀，应消除原 28 字长屏；18 字残留照常记宽屏。
    assert all(dt._han_count(e.text) <= 20 for e in entries)
    assert all(e.end - e.start >= dt.MIN_DISPLAY_S - 1e-9 for e in entries)
    assert all(dt._han_speed(e.start, e.end, e.text) <= 9 + 1e-9 for e in entries)
    assert "".join(_visible(e.text) for e in entries) == _visible(zh + following.zh)
    dt.assert_timeline_valid(entries, srt=True, ass=True)


def test_balance_selects_slowest_worst_half_among_legal_seams():
    zh = "今天我们出去散步，大家一起聊天，最后回家吃饭"
    assert dt._han_count(zh) == 20
    words = [{"word": f"word{i}", "start": a, "end": b}
             for i, (a, b) in enumerate([(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0)])]
    rows = dt._rebalance_wide_screens([[0.0, 5.0, zh, words]])
    assert len(rows) == 2 and rows[0][2] == "今天我们出去散步，"
    assert rows[0][1] == pytest.approx(2.0)
    assert rows[1][0] == pytest.approx(2.0)
    _assert_ordinary_pieces(rows, zh)


@pytest.mark.parametrize("zh,han", [
    ("我们今天一起出去散步然后回家吃饭再继续讨论明天的计划", 26),
    ("我们今天一起出去散步然后回家，吃饭再继续讨论明天的各项工作安排。", 30),
])
def test_train_long_screen_can_use_ten_han_per_second_as_a_last_resort(zh, han):
    assert dt._han_count(zh) == han
    rows, _rep = _split(zh, end=han / 9.5)
    assert len(rows) == 2
    assert "".join(_visible(row[2]) for row in rows) == _visible(zh)
    speeds = [dt._han_speed(start, end, text) for start, end, text, _words in rows]
    assert 9.0 < max(speeds) <= 10.0 + 1e-9
    assert all(dt._han_count(row[2]) <= 16 for row in rows)
    if "，" in zh:
        assert rows[0][2] == zh.split("，")[0] + "，"


@pytest.mark.parametrize("zh,han", [
    ("我们今天一起去公园，大家散步再回家吧", 17),
    ("今天我们一起出去散步，大家随后一起回家吃饭", 20),
])
def test_seventeen_to_twenty_han_cannot_use_the_faster_rescue_limit(zh, han):
    assert dt._han_count(zh) == han
    rows, _rep = _split(zh, end=han / 9.2)
    assert [row[2] for row in rows] == [zh]


@pytest.mark.parametrize("start,left_end,right_start", [
    (0.0, 2.1, 4.1),
    (1708.23, 1710.24, 1725.03),
])
def test_comma_cut_ends_at_last_word_before_long_silence(start, left_end, right_start):
    end = right_start + 2.16
    left = "“这是第一批欧洲人发现米尔福德峡湾时，"
    right = "看到的第一眼景色。”"
    assert dt._han_count(left) == 17
    words = _words(4, start, left_end) + _words(1, right_start, end)
    rows = dt._split_to_fit(start, end, left + right, words, dt.TimelineReport())
    assert [row[2] for row in rows] == [left, right]
    assert rows[0][1] == pytest.approx(left_end, abs=1e-9)
    assert rows[1][0] == pytest.approx(right_start, abs=1e-9)


def test_natural_cut_does_not_pass_word_seams_to_its_seventeen_han_child():
    left = "“这是第一批欧洲人发现米尔福德峡湾时，"
    right = "看到的第一眼景色。”"
    assert dt._han_count(left) == 17
    words = _words(7, 0.0, 2.4) + _words(1, 2.4, 4.8)
    rows, _rep = _split(left + right, end=4.8, words=words)
    assert [row[2] for row in rows] == [left, right]


@pytest.mark.parametrize("left, left_end", [
    ("我们出去吧，", 0.75),
    ("“这是第一批欧洲人发现米尔福德峡湾时，", 1.6),
])
def test_comma_cut_cannot_borrow_long_silence_to_meet_reading_limits(left, left_end):
    right = "看到的第一眼景色。”"
    right_start, end = left_end + 3.0, left_end + 5.16
    words = _words(1, 0.0, left_end) + _words(1, right_start, end)
    assert dt._pick_single_line_cut(
        0.0, end, left + right, words, False, False, recursive=True,
    ) is None


def test_nearby_short_word_seam_cannot_bypass_long_silence():
    start, left_end, right_start, end = 1708.23, 1709.51, 1725.03, 1727.19
    left = "“这是第一批欧洲人发现米尔福德峡湾时，"
    right = "看到的第一眼景色。”"
    words = _words(3, start, left_end) + _words(6, right_start, end)
    entries = dt.build_display_timeline([_seg(left + right, start=start, end=end, words=words)])
    assert len(entries) == 2
    assert entries[0].end == pytest.approx(left_end, abs=1e-9)
    assert entries[1].start == pytest.approx(right_start, abs=1e-9)
    assert dt._han_count(entries[0].text) < dt._han_count(left)
    assert "".join(_visible(entry.text) for entry in entries) == _visible(left + right)


def test_tied_worst_reading_speeds_prefer_the_more_even_pair():
    left, right = "今天我们出去散步，", "大家一起回家吃晚饭"
    end = 7.125
    words = _words(1, 0.0, 1.0) + _words(1, 3.0, 3.5) + _words(1, 6.0, end)
    # 两刀较快一边都是 8 字/秒。后一刀的较慢一边更接近 8 字/秒。
    assert dt._pick_single_line_cut(0.0, end, left + right, words, False, False) == (
        len(left), 2, 3.5, 6.0,
    )


def test_mixed_script_clause_is_large_enough_to_split_before_seven_second_cap():
    left = "我还会看很多带字幕的英语Netflix剧"
    right = "也经常用Instagram"
    end = 8.58
    assert dt._han_count(right) == 4
    assert dt._units(right) == 8.5
    report = dt.TimelineReport()
    entries = dt.build_display_timeline([_seg(left + "，" + right, end=end)], report=report)

    assert [entry.text for entry in entries] == [left, right]
    assert entries[-1].end == pytest.approx(end)
    assert all(entry.end - entry.start <= 7.0 for entry in entries)
    assert report.capped_no_legal_cut == []
    dt.assert_timeline_valid(entries, srt=True, ass=True)


@pytest.mark.parametrize("zh,units", [
    ("你好，New Zealand 2026。", 10.5),
    ("【未翻译】New Zealand 2026", 13.0),
    ("New Zealand 2026", 8.0),
])
def test_reading_need_uses_rendered_mixed_script_units(zh, units):
    assert dt._reading_need_s((0.0, 0.1, zh, [])) == pytest.approx(units / 9.0 + 0.01)


@pytest.mark.parametrize("zh,end", [
    ("我们今天一起出去散步然后大家一起回家吃饭", 4.0),
    ("我们今天一起出去散步，然后大家一起回家吃饭", 1.6),
    ("我们今天早上一起去湖边观看美丽日出，散步", 4.0),
])
def test_balance_rejects_missing_seam_fast_or_tiny_half_and_retains_emergency_screen(zh, end):
    assert 16 < dt._han_count(zh) <= 20
    fixed = [[0.0, end, zh, _words(end=end)]]
    assert dt._rebalance_wide_screens(copy.deepcopy(fixed)) == fixed


def _ai_seg(left, right, *, duration=6.0):
    ws = _words(24, 0.0, duration)
    seg = _seg(left + dt.SPLIT_MARK + right, end=duration, words=ws)
    seg.ai_cut_words = {dt._cut_key(left): (ws[11]["word"], ws[12]["word"])}
    return seg


@pytest.mark.parametrize("left", [
    "我们今天一起出去散步然后回家吃饭了",       # 17 字、没有自然缝隙
    "我们今天一起出去散步，然后回家吃晚饭了",  # 18 字、有可合法切的自然缝隙
])
def test_ai_original_blocks_up_to_eighteen_han_are_immune_to_source_and_balance(left):
    assert 16 < dt._han_count(left) <= 18
    right = "明天大家继续讨论计划"
    seg = _ai_seg(left, right)
    entries = dt.build_display_timeline([seg])
    assert len(entries) == 2
    assert entries[0].text == dt._render_line(left)
    assert entries[0].start == pytest.approx(0.0)
    assert entries[1].start == pytest.approx(3.0)


def test_ai_block_left_over_eighteen_han_uses_same_source_fallback():
    left = "我们今天一起出去散步，然后大家回家吃饭呀"
    assert 18 < dt._han_count(left) <= 20
    right = "明天大家继续讨论计划"
    seg = _ai_seg(left, right)
    entries = dt.build_display_timeline([seg])
    assert len(entries) >= 3
    assert all(dt._han_count(e.text) <= 16 for e in entries)
    assert entries[-1].start == pytest.approx(3.0)
    assert "".join(_visible(e.text) for e in entries) == _visible(left + right)
    dt.assert_timeline_valid(entries, srt=True, ass=True)


def test_ai_over_cap_block_reuses_source_fallback_without_overlap(monkeypatch):
    monkeypatch.setattr(dt, "_long_screen_allowed", lambda _ws, _zh: False)
    left = "我们今天出去散步，然后回家吃晚饭"
    assert dt._han_count(left) <= 18
    right = "明天大家继续讨论计划"
    seg = _ai_seg(left, right, duration=16.0)
    entries = dt.build_display_timeline([seg])
    assert len(entries) >= 3
    assert all(e.end - e.start <= 7.0 + 1e-9 for e in entries)
    assert entries[-1].start == pytest.approx(8.0)
    assert "".join(_visible(e.text) for e in entries) == _visible(left + right)
    dt.assert_timeline_valid(entries, srt=True, ass=True)


def test_ai_eighteen_han_block_keeps_trusted_narrow_long_exception():
    left = "我们今天一起出去散步然后回家吃饭了"
    right = "明天大家继续讨论计划"
    seg = _ai_seg(left, right, duration=16.0)
    assert dt._long_screen_allowed(seg.words[:12], left)
    entries = dt.build_display_timeline([seg])
    assert len(entries) == 2
    assert entries[0].text == dt._render_line(left)
    assert entries[0].end - entries[0].start == pytest.approx(8.0)
    assert entries[0].long_ok
    dt.assert_timeline_valid(entries, srt=True, ass=True)


def test_merged_ai_screen_loses_original_block_immunity_and_is_rebalanced():
    original = "我们今天出去散步，然后回家吃晚饭"
    merged = "好吧走吧。 " + original
    assert 16 < dt._han_count(merged) <= 20
    fixed = [[0.0, 4.0, merged, _words(24, 0.0, 4.0)]]
    rows = dt._rebalance_wide_screens(fixed, ai_spans=[(0.4, 4.0, original)])
    assert len(rows) == 2 and rows[0][2] == "好吧走吧。"
    _assert_ordinary_pieces(rows, merged)


def test_source_does_not_mutate_original_translation_or_word_times():
    seg = _seg("我们今天一起出去散步然后回家吃饭再继续讨论明天的计划")
    before = copy.deepcopy(vars(seg))
    dt.build_display_timeline([seg])
    assert vars(seg) == before
