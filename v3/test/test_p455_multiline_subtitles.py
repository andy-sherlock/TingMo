"""P455：6.24 秒的原片长句要从源头拆屏，找不到可信词边界的残留要记账。"""

from backend.core import display_timeline as dt


_LONG_TEXT = "每一天的风景都越来越美，越来越不真实，所以坚持下去，像看一部小电影一样看下去，希望你们喜欢"


class _Seg:
    """最小 Segment 替身，与 test_g5_display_timeline.py 一致。"""

    def __init__(self, id, start, end, text="", zh="", words=None, uncertain=False):
        self.id, self.start, self.end = id, start, end
        self.text, self.zh = text, zh
        self.words = words or []
        self.uncertain = uncertain


def _split_long_example():
    words = [{"text": f"w{i}", "start": 229.47 + i * 0.13, "end": 229.47 + i * 0.13 + 0.12}
             for i in range(48)]
    return dt._split_to_fit(229.47, 235.71, _LONG_TEXT, words, dt.TimelineReport())


def test_short_but_long_text_gets_split_into_multiple_screens():
    """6.24 秒的真实长句有合法词边界，时长不到 7 秒也需要拆屏。"""
    parts = _split_long_example()

    assert len(parts) > 1
    assert all(dt._han_count(text) <= dt.LINE_MAX_HAN for _, _, text, _ in parts)
    assert all(end - start >= dt.MIN_DISPLAY_S - 1e-9 for start, end, _, _ in parts)
    assert all(right[0] >= left[1] for left, right in zip(parts, parts[1:]))


def test_text_preserved_in_order_after_splitting():
    """拆屏不得丢字、不得乱序。"""
    assert "".join(p[2] for p in _split_long_example()) == _LONG_TEXT


def test_short_text_under_threshold_is_left_alone():
    """不超汉字数和时长上限的短句原样保留。"""
    zh = "今天天气不错。"
    words = [{"text": "w0", "start": 10.0, "end": 10.4},
             {"text": "w1", "start": 10.5, "end": 10.9}]

    parts = dt._split_to_fit(10.0, 11.0, zh, words, dt.TimelineReport())

    assert len(parts) == 1
    assert parts[0][2] == zh


def test_unsplittable_long_text_is_counted_not_silently_dropped():
    """只有一个原词时无法找到真实边界，保留正文并按失败原因记账。"""
    words = [{"text": "w0", "start": 10.0, "end": 15.0}]
    rep = dt.TimelineReport()

    parts = dt._split_to_fit(10.0, 15.0, _LONG_TEXT, words, rep)

    assert parts == [(10.0, 15.0, _LONG_TEXT, words)]
    assert rep.single_word_over_max == 1
    assert rep.mapping_failed_splits == rep.no_safe_boundary_splits == 0


def test_no_punctuation_without_jieba_does_not_fake_a_cut(monkeypatch):
    """分词工具无可用词缝、句内也无标点时，整屏保留并记录不可拆原因。"""
    monkeypatch.setattr(dt, "_jieba_bounds", lambda text: frozenset())
    zh = "这是一段没有任何标点可以断开的很长的中文字幕内容一直写下去写到超过二十个字为止"
    words = [{"text": f"w{i}", "start": i * 0.2, "end": (i + 1) * 0.2} for i in range(30)]
    rep = dt.TimelineReport()

    parts = dt._split_to_fit(0.0, 6.0, zh, words, rep)

    assert parts == [(0.0, 6.0, zh, words)]
    assert rep.no_safe_boundary_splits == 1


def test_subtitle_screens_stay_on_one_line():
    """从交付入口检查每屏输出都非空且保持一行。"""
    zh = "今天的天气真的很不错，我们出去走走走。第二句话。"
    words = [{"word": f"w{i}", "start": 10.0 + i * 0.2, "end": 10.0 + i * 0.2 + 0.18}
             for i in range(12)]
    seg = _Seg(0, 10.0, 12.4, text="x", zh=zh, words=words)

    entries = dt.build_display_timeline([seg])

    assert entries
    assert all(entry.text and len(entry.text.splitlines()) == 1 for entry in entries)
    dt.assert_timeline_valid(entries, srt=True, ass=True)


def test_line_budget_is_used_by_splitter(monkeypatch):
    """同一句有自然缝，拆屏的汉字门槛调低后才会拆开。"""
    start, end, text = 0.0, 4.0, "大家明天一起，去公园看花吧"
    words = [{"text": f"w{i}", "start": i / 4, "end": (i + 1) / 4} for i in range(16)]
    parts = dt._split_to_fit(start, end, text, words, dt.TimelineReport())
    assert [p[2] for p in parts] == [text]

    monkeypatch.setattr(dt, "LINE_MAX_HAN", 7)
    parts = dt._split_to_fit(start, end, text, words, dt.TimelineReport())
    assert [p[2] for p in parts] == ["大家明天一起，", "去公园看花吧"]


def test_unsplittable_wide_screen_is_delivered_and_reported():
    """真实样本形状：宽屏找不到真实词边界时，保全文字并记录宽度和时间。"""
    zh = "好吧。在那些选项里，我选了“Momo怀旧杰克逊高地视频”。然后我们就出发去了机场，一路上都很顺利。"
    words = [{"word": "w0", "start": 177.47, "end": 183.39}]
    seg = _Seg(0, 177.47, 183.39, text="x", zh=zh, words=words)
    rep = dt.TimelineReport()

    entries = dt.build_display_timeline([seg], report=rep)

    assert len(entries) == 1 and entries[0].text == dt._render_line(zh)
    assert len(entries[0].text.splitlines()) == 1
    assert rep.single_word_over_max == 1
    han = dt._han_count(zh)
    assert rep.unsplit_wide_screens == [(177.47, han, han / (183.39 - 177.47))]


def test_ordinary_single_line_is_not_reported():
    """宽度、阅读速度和时长正常的行不得误报。"""
    seg = _Seg(0, 10.0, 12.0, text="x", zh="今天天气不错。",
               words=[{"word": "w0", "start": 10.0, "end": 12.0}])
    rep = dt.TimelineReport()

    dt.build_display_timeline([seg], report=rep)

    assert not rep.unsplit_wide_screens
    assert not rep.capped_no_legal_cut
    assert rep.single_word_over_max == rep.mapping_failed_splits == rep.no_safe_boundary_splits == 0
