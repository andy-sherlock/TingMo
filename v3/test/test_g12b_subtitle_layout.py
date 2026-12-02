"""G12 第三批 B 的原片夹具与不变量，使用 P552 一行一屏入口。

保留原片第 10、41、96 条的文字和词级时间，用于验证拆屏不会丢词表、误用空格
导致假失败、重拆出短屏或破坏标点。夹具自包含，原始来源为
`evidence/g12b-run/cache/26668145d5e3/transcript.json`。
"""

import pytest

from backend.core import display_timeline as dt


# ── 真实数据夹具（抄自真实任务缓存，不是编的）──────────────────────

# 成品第 10 条：0.48 秒的「咱们去机场吧，好吗？」与后一条被合并，旧版合并后折成三行
R10A_START, R10A_END = 52.0505, 52.530499999999996
R10A_ZH = "咱们去机场吧，好吗？"
R10A_W = [(52.0505, 52.0505), (52.0505, 52.0505), (52.0505, 52.210499999999996),
          (52.210499999999996, 52.210499999999996), (52.210499999999996, 52.210499999999996),
          (52.290499999999994, 52.3705), (52.4505, 52.530499999999996)]

R10B_START, R10B_END = 52.8689375, 57.9089375
R10B_ZH = "太久没穿我的登山靴了， 在纽约街头穿它感觉怪怪的。"
R10B_W = [(52.8689375, 53.1889375), (53.1889375, 53.5089375), (53.5089375, 53.6689375),
          (53.6689375, 53.8289375), (53.8289375, 54.1489375), (54.1489375, 54.5489375),
          (54.5489375, 54.6289375), (54.7889375, 54.9489375), (54.9489375, 55.2689375),
          (55.2689375, 55.2689375), (55.9089375, 56.068937500000004),
          (56.068937500000004, 56.3089375), (56.3889375, 56.6289375),
          (56.6289375, 56.6289375), (56.708937500000005, 56.8689375),
          (56.8689375, 57.0289375), (57.0289375, 57.1089375), (57.1089375, 57.1089375),
          (57.1089375, 57.5089375), (57.5089375, 57.5089375), (57.5889375, 57.748937500000004),
          (57.748937500000004, 57.9089375)]

# 成品第 41 条：空格把比例算歪，右侧 0.560s 被 0.84 秒条件拒绝
R41_START, R41_END = 190.5301875, 194.5301875
R41_ZH = '有人在视频里告诉我， “Momo”复数不加s，就是momo。'
R41_W = [(190.5301875, 190.77018750000002), (190.77018750000002, 191.0101875),
         (191.0101875, 191.0901875), (191.0901875, 191.0901875),
         (191.0901875, 191.1701875), (191.1701875, 191.65018750000002),
         (191.65018750000002, 192.21018750000002), (192.5301875, 192.6901875),
         (192.77018750000002, 193.1701875), (193.2501875, 193.5701875),
         (193.5701875, 193.5701875), (193.65018750000002, 193.8901875),
         (193.9701875, 194.05018750000002), (194.05018750000002, 194.21018750000002),
         (194.21018750000002, 194.5301875)]

# 成品第 96 条：同一种病，右侧 0.480s 被拒
R96_START, R96_END = 367.2368125, 370.9968125
R96_ZH = "即便如此， 我们还是在一片雾气中 泡着热水澡结束了夜晚，谁知道呢？"
R96_W = [(367.2368125, 367.5568125), (367.5568125, 367.87681249999997),
         (367.87681249999997, 368.0368125), (368.0368125, 368.19681249999996),
         (368.19681249999996, 368.27681249999995), (368.27681249999995, 368.51681249999996),
         (368.51681249999996, 368.59681249999994), (368.59681249999994, 368.6768125),
         (368.6768125, 368.9168125), (368.9168125, 369.15681249999994),
         (369.15681249999994, 369.2368125), (369.31681249999997, 369.63681249999996),
         (369.63681249999996, 370.0368125), (370.1168125, 370.3568125),
         (370.51681249999996, 370.59681249999994), (370.59681249999994, 370.9968125)]


def _words(pairs):
    return [{"text": f"w{i}", "start": s, "end": e} for i, (s, e) in enumerate(pairs)]


class _Seg:
    """最小的 segment 替身：只带 build_display_timeline 真正会读的字段。"""

    def __init__(self, start, end, zh, words=(), *, speaker_change=False, text=""):
        self.start = start
        self.end = end
        self.zh = zh
        self.words = list(words)
        self.speaker_change = speaker_change
        self.text = text


def _report():
    return dt.TimelineReport()


def _body(text):
    """正文比对口径（锁定方案第 8 节第 1 条）：两边都去掉空白、逗号、句号、顿号，其余每个字都要一致。

    G12 第三批 B 收尾：成品按奈飞规范去掉逗号句号（P471），逐字节比对改用这个口径。"""
    return "".join(ch for ch in text if not ch.isspace() and ch not in "，。、,.")


# ══════════════════════════════════════════════════════════════════
# 修法 1：词表透传 + 合并后重拆
# ══════════════════════════════════════════════════════════════════


def test_split_to_fit_carries_words_out_instead_of_dropping_them():
    """A1：`_split_to_fit` 必须透传完整有序的真实词表和词时间。"""
    rep = _report()
    words = _words(R10B_W)
    parts = dt._split_to_fit(R10B_START, R10B_END, R10B_ZH, words, rep)

    assert len(parts) > 1
    for p in parts:
        assert len(p) == 4, f"这一屏没带词表出来：{p!r}"
    assert sum(len(p[3]) for p in parts) == len(R10B_W), \
        "拆屏前后词数不等——词表在路上被吃掉或被复制了"
    # 词表必须是原对象的切片，不是重新造的
    flat = [w for p in parts for w in p[3]]
    assert all(actual is original for actual, original in zip(flat, words, strict=True))
    assert [(w["start"], w["end"]) for w in flat] == R10B_W, \
        "原词时间被改写了（R-2：原词、词序、词级时间永不改写）"


def test_untranslated_segment_carries_empty_word_list_without_crashing():
    """A2：未翻译 / 翻译失败路径要带**空**词表，不造词时间，也不能解包炸掉。"""
    for zh in ("", dt._FAILED_MARKER):
        segs = [_Seg(10.0, 13.0, zh, (), text="a source line that was not translated")]
        rep = _report()
        entries = dt.build_display_timeline(segs, report=rep)

        assert len(entries) == 1
        assert entries[0].text.startswith(dt._UNTRANSLATED_PREFIX), \
            f"未翻译标记丢了：{entries[0].text!r}"
        assert entries[0].start == 10.0 and entries[0].end == 13.0, \
            "未翻译条目的时间被动过了"


def test_merge_concatenates_word_lists_in_order_without_rewriting_times():
    """A3：合并时词表按原序拼接，原词时间一个都不改。

    顺序颠倒不会报错——它会让 `left_end > right_start` 恒成立，
    于是重拆**永远静默失败**。这种病没有异常，只有难看的字幕。
    """
    fixed = [
        [0.0, 0.5, "前半。", _words([(0.0, 0.2), (0.2, 0.5)])],
        [0.5, 2.0, "后半。", _words([(0.5, 1.2), (1.2, 2.0)])],
    ]
    out = dt._merge_still_short(fixed)

    assert len(out) == 1, "前条不足 0.84 秒，应当和后条合并"
    assert [(w["start"], w["end"]) for w in out[0][3]] == \
        [(0.0, 0.2), (0.2, 0.5), (0.5, 1.2), (1.2, 2.0)], \
        "合并后的词表不是两侧按原序拼接"


def test_real_entry_10_is_split_without_losing_text():
    """真实成品第 10 条的短句和紧邻长句正常交付，保留全部正文。"""
    segs = [
        _Seg(R10A_START, R10A_END, R10A_ZH, _words(R10A_W)),
        _Seg(R10B_START, R10B_END, R10B_ZH, _words(R10B_W)),
    ]
    entries = dt.build_display_timeline(segs)

    assert len(entries) >= 2
    assert all("\n" not in e.text and dt._han_count(e.text) <= dt.LINE_MAX_HAN for e in entries)
    assert _body("".join(e.text for e in entries)) == _body(R10A_ZH + R10B_ZH)


def test_resplit_never_creates_a_screen_below_min_display():
    """A4/A5：重拆必须显式 `require_min_display=True`，不能把短屏又拆回来。

    ——重拆的存在理由就是「短屏被合并」，它自己再造短屏就成了循环。
    """
    segs = [
        _Seg(R10A_START, R10A_END, R10A_ZH, _words(R10A_W)),
        _Seg(R10B_START, R10B_END, R10B_ZH, _words(R10B_W)),
    ]
    entries = dt.build_display_timeline(segs, report=_report())

    for i, e in enumerate(entries, 1):
        assert e.end - e.start >= dt.MIN_DISPLAY_S - 1e-9, \
            f"第 {i} 条 {e.end - e.start:.3f}s 低于 {dt.MIN_DISPLAY_S}s"
    # 结构检查是交付前的最后一道闸；重拆若造出重叠或零时长，这里会抛
    dt.assert_timeline_valid(entries)


def test_rebalance_uses_han_count_and_carries_source_words():
    """合并后的 17–20 字单行屏，仍可按自然断点和真实词边界平衡重拆。"""
    zh = "今天我们终于上了山顶，大家一起拍照片回家"
    words = _words([(i / 4, (i + 1) / 4) for i in range(20)])
    rows = dt._rebalance_wide_screens([[0.0, 5.0, zh, words]])

    assert [r[2] for r in rows] == ["今天我们终于上了山顶，", "大家一起拍照片回家"]
    assert all(dt._han_count(r[2]) <= dt.LINE_MAX_HAN for r in rows)
    assert all(r[1] - r[0] >= dt.MIN_DISPLAY_S for r in rows)
    assert rows[0][1] <= rows[1][0]
    assert rows[0][3] + rows[1][3] == words


def test_rebalance_keeps_screen_when_one_cut_cannot_fit_both_sides():
    """合并后只作一次合格的平衡重拆，三屏的长句由源头拆分。"""
    clauses = (
        "第一段内容我们已经讲清楚",
        "第二段内容也已经说清楚了",
        "最后一段讲的是明天的安排",
    )
    text = "，".join(clauses)
    words = _words([(i / 4, (i + 1) / 4) for i in range(24)])
    row = [0.0, 6.0, text, words]
    assert dt._han_count(text) > 2 * dt.LINE_MAX_HAN

    assert dt._rebalance_wide_screens([row]) == [row]

    parts = dt._split_to_fit(*row, dt.TimelineReport())
    assert tuple(p[2].rstrip("，") for p in parts) == clauses
    assert all(dt._han_count(p[2]) <= dt.LINE_MAX_HAN for p in parts)
    assert all(p[1] - p[0] >= dt.MIN_DISPLAY_S for p in parts)


def test_unsplittable_row_keeps_fallback_and_wide_screen_accounting():
    """缺真实原词边界时，整句单行保留，排版报告指出宽屏和实际失败原因。"""
    text = "每一天的风景都越来越美，越来越不真实，所以坚持下去，像看一部小电影一样看下去。"
    segs = [_Seg(10.0, 16.0, text, _words([(10.0, 16.0)]))]
    rep = _report()
    entries = dt.build_display_timeline(segs, report=rep)

    assert len(entries) == 1
    assert "\n" not in entries[0].text and _body(entries[0].text) == _body(text)
    assert rep.single_word_over_max == 1
    han = dt._han_count(text)
    assert rep.unsplit_wide_screens == [(10.0, han, han / 6.0)]


# ══════════════════════════════════════════════════════════════════
# 修法 2：空白让比例算歪，合法切点被误杀
# ══════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("start,end,zh,wpairs,screen_count", [
    (R41_START, R41_END, R41_ZH, R41_W, 1),
    (R96_START, R96_END, R96_ZH, R96_W, 2),
])
def test_real_entries_with_joined_spaces_keep_legal_screens(start, end, zh, wpairs, screen_count):
    """第 41 条汉字数能装一屏，第 96 条长句应拆；两条都保留正文和原词区间。"""
    segs = [_Seg(start, end, zh, _words(wpairs))]
    rep = _report()
    entries = dt.build_display_timeline(segs, report=rep)

    assert len(entries) == screen_count
    assert (entries[0].start, entries[-1].end) == (start, end)
    assert all("\n" not in e.text and dt._han_count(e.text) <= dt.LINE_MAX_HAN for e in entries)
    assert all(e.end - e.start >= dt.MIN_DISPLAY_S - 1e-9 for e in entries)
    assert _body("".join(e.text for e in entries)) == _body(zh)
    assert rep.no_safe_boundary_splits == rep.mapping_failed_splits == rep.single_word_over_max == 0


def test_successful_split_with_spaces_does_not_inflate_failure_counters():
    """试过多个词时间候选后能安全拆屏，用户不应看到误报。"""
    rep = _report()
    parts = dt._split_to_fit(R96_START, R96_END, R96_ZH, _words(R96_W), rep)

    assert len(parts) == 2
    assert rep.mapping_failed_splits == rep.no_safe_boundary_splits == rep.single_word_over_max == 0


def test_sentence_cut_ratio_does_not_retry_when_first_round_succeeds(monkeypatch):
    """句末退到比例找词时，第一轮合法就无需第二轮去空白。"""
    calls = []
    original = dt._ratio_index

    def spy(zh, zh_pos, n_words, *, ignore_whitespace=False):
        calls.append(ignore_whitespace)
        return original(zh, zh_pos, n_words, ignore_whitespace=ignore_whitespace)

    monkeypatch.setattr(dt, "_ratio_index", spy)
    zh = "第一段内容说完了。 第二段内容也说完了。"
    words = _words([(i / 4, (i + 1) / 4) for i in range(24)])
    found = dt._find_safe_cut(0.0, 6.0, zh, words, dt._SENT_END)

    assert found is not None, "用例前提：这一条第一轮就该切得开"
    assert calls, "两轮都没调 `_ratio_index`——比例映射不是单一实现"
    assert True not in calls, \
        "第一轮已经成功，却仍然跑了去空白的第二轮（B2：只有全部失败才重试一次）"


def test_split_preserves_body_text_and_english_word_spaces():
    """B4：只改索引计算，正文与英文词内空格一个都不删。"""
    zh = "他说 hot tub in misty weather，然后我们就回去了，真的很舒服。"
    words = _words([(i * 0.25, i * 0.25 + 0.25) for i in range(24)])
    segs = [_Seg(0.0, 6.0, zh, words)]
    entries = dt.build_display_timeline(segs, report=_report())

    rebuilt = " ".join(e.text.replace("\n", "") for e in entries)
    assert "hot tub in misty weather" in rebuilt, \
        f"英文词之间的空格被删了：{rebuilt!r}"


# ══════════════════════════════════════════════════════════════════
# 单行渲染、阅读单位与实际切屏
# ══════════════════════════════════════════════════════════════════

def test_punctuation_rendering_does_not_wrap_text_at_16_units():
    """标点渲染只出一行，是否拆成多屏另由真实词边界决定。"""
    at_16 = "咱们去，机场吧，好吗？太久没穿鞋了。"
    over = "咱们去，机场吧，好吗？太久没穿靴子了。"
    assert dt._decorate(at_16) == "咱们去 机场吧 好吗？太久没穿鞋了"
    assert dt._line_units(dt._decorate(at_16)) == 16.0
    assert dt._decorate(over) == "咱们去 机场吧 好吗？太久没穿靴子了"
    assert dt._line_units(dt._decorate(over)) == 17.0


def test_render_keeps_english_word_spaces_byte_for_byte():
    """逗号统一成一个空格，英文词和词间空格逐字节保留。"""
    zh = "Hello world， and then some more"
    assert dt._decorate(zh) == "Hello world and then some more"
    assert dt._decorate(zh + " ok") == "Hello world and then some more ok"


def test_reading_units_include_spaces_and_ascii_characters():
    """空格和半角计半单位，汉字与全角标点计一个单位。"""
    assert dt._line_units("中") == 1.0 and dt._line_units("a") == 0.5
    assert dt._line_units(" ") == 0.5 and dt._line_units("- ") == 1.0
    assert dt._line_units("——") == 2.0 and dt._line_units("……") == 2.0
    commas = "一二三四五六七八九十，一二三四五"
    assert dt._decorate(commas) == "一二三四五六七八九十 一二三四五"
    assert dt._line_units(dt._decorate(commas)) == 15.5


def test_full_stop_becomes_single_internal_space():
    at_16 = "我那时候觉得开口说真的难。是。真的"
    assert dt._decorate(at_16) == "我那时候觉得开口说真的难 是 真的"
    at_15_5 = "我那时候觉得开口说真的难。是真的"
    assert dt._decorate(at_15_5) == "我那时候觉得开口说真的难 是真的"


def test_spaces_inside_real_english_names_are_preserved():
    """新西兰 272.900s 的两个乐队名都保留完整。"""
    zh = "路上放着The Strokes和Tame Impala的歌，"
    seg = _Seg(0.0, 4.0, zh, _words([(i / 4, (i + 1) / 4) for i in range(16)]))
    entries = dt.build_display_timeline([seg])

    assert [e.text for e in entries] == ["路上放着The Strokes和Tame Impala的歌"]


@pytest.mark.parametrize("zh", [
    "我们不知道——哦，你们不知道性别啊。后面的话也没有告诉过我们任何人。",
    "他说：“你马上就会遇到全世界最狂热的粉丝了。”然后他就和我们挥手告别。",
])
def test_split_never_starts_with_closing_punctuation_or_splits_a_dash_pair(zh):
    """屏间换屏时保护破折号对和收尾引号，正文保持完整。"""
    words = _words([(i / 4, (i + 1) / 4) for i in range(28)])
    entries = dt.build_display_timeline([_Seg(0.0, 7.0, zh, words)])

    assert len(entries) > 1
    assert _body("".join(e.text for e in entries)) == _body(zh)
    assert all(e.text[0] not in "，。！？、；：…—”’）》」』" for e in entries)
    if "——" in zh:
        assert sum(e.text.count("——") for e in entries) == 1
    dt.assert_timeline_valid(entries, srt=True, ass=True)


def test_screen_split_preserves_fully_spoken_sentence_bounds():
    """真实第 41、96 条有连续可靠词时间，排轴保留原句在整组屏上的起止。"""
    for start, end, zh, wpairs in ((R41_START, R41_END, R41_ZH, R41_W),
                                    (R96_START, R96_END, R96_ZH, R96_W)):
        entries = dt.build_display_timeline([_Seg(start, end, zh, _words(wpairs))])
        assert (entries[0].start, entries[-1].end) == (start, end)
        assert _body("".join(e.text for e in entries)) == _body(zh)


def test_split_gate_uses_han_count_and_duration():
    assert dt._needs_split(0.0, 8.0, "短句。") is True
    assert dt._needs_split(0.0, 3.0, "短句。") is False
    assert dt._needs_split(0.0, 3.0, "一" * 16 + " The Strokes") is False
    assert dt._needs_split(0.0, 3.0, "一" * 17) is True


# ══════════════════════════════════════════════════════════════════
# 四条原片夹具共跑
# ══════════════════════════════════════════════════════════════════


def test_all_four_real_entries_preserve_text_and_valid_times():
    """四条原片字幕一起进入排轴，正文完整，每屏均为一行且时间有效。"""
    segs = [
        _Seg(R10A_START, R10A_END, R10A_ZH, _words(R10A_W)),
        _Seg(R10B_START, R10B_END, R10B_ZH, _words(R10B_W)),
        _Seg(R41_START, R41_END, R41_ZH, _words(R41_W)),
        _Seg(R96_START, R96_END, R96_ZH, _words(R96_W)),
    ]
    rep = _report()
    entries = dt.build_display_timeline(segs, report=rep)

    assert len(entries) >= 4
    assert _body("".join(e.text for e in entries)) == _body("".join(s.zh for s in segs))
    assert all("\n" not in e.text and dt._han_count(e.text) <= dt.LINE_MAX_HAN for e in entries)
    assert rep.below_min_display == []
    assert rep.no_safe_boundary_splits == rep.mapping_failed_splits == rep.single_word_over_max == 0

    dt.assert_timeline_valid(entries, srt=True, ass=True)
    for e in entries:
        dur = e.end - e.start
        assert dt.MIN_DISPLAY_S - 1e-9 <= dur <= dt.MAX_DISPLAY_S + 1e-9, (
            f"{dur:.3f}s 越界：{e.text!r}"
        )


def test_rows_are_never_merged_across_long_silence():
    """删除换人标记后，长静音仍阻止跨段合并。"""
    fixed = [
        [0.0, 0.4, "这一句很短。", _words([(0.0, 0.2), (0.2, 0.4)])],
        [3.0, 4.6, "后面还有一句。", _words([(3.0, 3.8), (3.8, 4.6)])],
    ]
    out = dt._merge_still_short([list(r) for r in fixed])

    assert len(out) == 2, "长静音两侧不应合并"
