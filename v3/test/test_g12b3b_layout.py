"""G12 第三批 B · 排版（施工合同 L-1～L-15）。

合同来源：pipelines/方案-排版换屏对位-2026-09-25.md §3、§9、§11–§15；执行顺序决定 35。
整片逐屏证据另见 pipelines/复查-第26与第2件/_施工_排版对账.py（与实验最终组合逐屏对账）。
"""

from types import SimpleNamespace

import pytest

from backend.core import display_timeline as dt


def _seg(start, end, en, zh, words, *, speaker_change=False):
    return SimpleNamespace(start=start, end=end, text=en, zh=zh, words=words,
                           speaker_change=speaker_change, uncertain=False)


def _even_words(tokens, start, end, gap=0.0):
    step = (end - start) / len(tokens)
    return [{"word": t, "text": t, "start": round(start + i * step, 3),
             "end": round(start + (i + 1) * step - gap, 3)} for i, t in enumerate(tokens)]


# ── L-1 改动 1：附近的英文标点是逗号切点的词时间候选 ──

def test_comma_cut_considers_english_punctuation_and_uses_a_real_word_boundary():
    en = "The leopard gecko is just chilling, but the other one keeps running around the tank"
    words = _even_words(en.split(), 0.0, 8.0)
    left, right = "这只豹纹守宫就在那里悠闲地待着", "另一只却一直在缸里跑来跑去"
    zh = left + "，" + right
    base = dt._ratio_index(zh, len(left) + 1, len(words))
    punctuation_index = en.split().index("chilling,") + 1
    assert punctuation_index in dt._anchor_indices(words, base)

    entries = dt.build_display_timeline([_seg(0.0, 8.0, en, zh, words)])
    assert [entry.text for entry in entries] == [left, right]
    assert entries[0].end in {w["end"] for w in words[:-1]}
    dt.assert_timeline_valid(entries, srt=True, ass=True)


# ── L-2 §11：词中间的破折号也是路标 ──

def test_inner_dash_word_is_split_for_layout_only():
    words = [{"word": "s'more—chocolate", "text": "s'more—chocolate", "start": 10.0, "end": 11.4}]
    pieces = dt._split_inner_dash(words[0])
    assert [p["word"] for p in pieces] == ["s'more—", "chocolate"]
    assert pieces[0]["start"] == 10.0 and pieces[1]["end"] == 11.4
    assert pieces[0]["end"] == pytest.approx(10.0 + 1.4 * 5 / 14)
    assert words[0]["word"] == "s'more—chocolate"          # 原词不改


def test_inner_dash_is_a_layout_anchor_and_chinese_dash_stays_whole():
    en = "I got a cup of milk, and then I got this little s'more—chocolate chip cookie s'more with melted chocolate"
    words = _even_words(en.split(), 0.0, 9.0)
    original = [dict(w) for w in words]
    zh = "我点了一杯牛奶，然后点了这个小小的棉花糖夹心——巧克力豆饼干棉花糖夹心，里面有融化的巧克力"
    seg = _seg(0.0, 9.0, en, zh, words)
    layout_words = dt._layout_segments([seg], polish_marks=True)[0].words
    dash_idx = next(i for i, w in enumerate(layout_words, 1) if w["word"] == "s'more—")
    assert dash_idx in dt._anchor_indices(layout_words, dash_idx + 1)
    assert layout_words[dash_idx]["word"] == "chocolate"

    entries = dt.build_display_timeline([seg])
    assert words == original
    assert len(entries) > 1
    assert sum(e.text.count("——") for e in entries) == 1
    assert all(not e.text.startswith("—") for e in entries[1:])
    dt.assert_timeline_valid(entries, srt=True, ass=True)


# ── L-3 改动 2：第 k 个中文句号对第 k 个英文句号 ──

def test_sentence_cut_pairs_kth_periods():
    en = "We stopped here to look at the lake for a while. That's the second part of our walk today."
    words = _even_words(en.split(), 0.0, 8.0)
    zh = "我们在这里停下来看了一会儿湖。这是我们今天走的第二段路。"
    entries = dt.build_display_timeline([_seg(0.0, 8.0, en, zh, words)])
    on_word = next(w for w in words if w["word"] == "while.")
    assert entries[0].end == pytest.approx(on_word["end"])
    assert entries[1].text.startswith("这是")


# ── L-4 §15.1 + L-5 改动 3：润色删掉的句号排版不认；原词不改 ──

def test_refiner_removed_period_is_ignored_and_words_untouched():
    en_raw = "a lot of people think. chickens are dumb but they are really smart animals"
    words = _even_words(en_raw.split(), 0.0, 6.0)
    refined = "A lot of people think chickens are dumb, but they are really smart animals."
    zh = "很多人觉得鸡很笨，但它们其实是非常聪明的动物。"
    before = [dict(w) for w in words]
    dt.build_display_timeline([_seg(0.0, 6.0, refined, zh, words)])
    assert words == before                                    # R-2：原词逐字段不变
    # 句号那一刀的英文候选里不再有 think.（改动 3 在副本上去掉了它）
    copy_words = dt._layout_segments([_seg(0.0, 6.0, refined, zh, words)], polish_marks=True)[0].words
    ends = [j + 1 for j, w in enumerate(copy_words[:-1]) if dt._EN_PERIOD_END.search(dt._w_text(w))]
    assert ends == []


def test_polish_marks_live_only_on_layout_copies():
    words = _even_words("We went. home now".split(), 0.0, 2.0)
    seg = _seg(0.0, 2.0, "We went home now.", "我们回家了。", words)
    copies = dt._layout_segments([seg], polish_marks=True)
    assert "_pe" in copies[0].words[0] and "_pe" not in words[0]
    assert copies[0].words[1]["word"] == "went"               # 改动 3：副本上去掉了句号
    assert words[1]["word"] == "went."


# ── L-6 改动 4：7 秒窄例外 ──

def test_trusted_screen_whose_comma_cuts_fragment_may_exceed_7s():
    en = "for example I think when I was little I really loved telling lies to everyone"
    words = _even_words(en.split(), 0.0, 7.68, gap=0.02)
    zh = "比如说，我觉得我小时候特别爱撒谎"
    entries = dt.build_display_timeline([_seg(0.0, 7.68, en, zh, words)])
    assert len(entries) == 1 and entries[0].end - entries[0].start > 7.0
    assert entries[0].long_ok is True
    dt.assert_timeline_valid(entries, srt=True)


def test_untrusted_long_word_is_still_capped_at_7s():
    words = [{"word": "I", "text": "I", "start": 0.0, "end": 5.0},
             {"word": "already", "text": "already", "start": 5.1, "end": 5.5},
             {"word": "got", "text": "got", "start": 5.6, "end": 5.9},
             {"word": "bitten.", "text": "bitten.", "start": 6.0, "end": 7.9}]
    entries = dt.build_display_timeline([_seg(0.0, 7.9, "I already got bitten.", "我已经被咬了几口了", words)])
    assert entries[0].end - entries[0].start == pytest.approx(7.0)
    assert entries[0].long_ok is False


def test_self_check_rejects_long_screen_without_flag():
    with pytest.raises(dt.DisplayTimelineError):
        dt.assert_timeline_valid([dt.DisplayEntry(0.0, 7.5, "一句话")])
    dt.assert_timeline_valid([dt.DisplayEntry(0.0, 7.5, "一句话", long_ok=True)])


# ── L-7 §12 一行优先：可拆可不拆的那一刀要每块达标 ──

def test_han_over_target_splits_at_comma_when_both_pieces_qualify():
    en = "someone told me in a video that the plural of momo has no s it is just momo"
    words = _even_words(en.split(), 0.0, 4.0)
    left, right = "有人在视频里告诉我", "“Momo”复数不加这个字母 就是momo"
    zh = left + "，" + right
    assert dt._han_count(zh) > dt.LINE_MAX_HAN
    entries = dt.build_display_timeline([_seg(0.0, 4.0, en, zh, words)])
    assert [e.text for e in entries] == [left, right]
    assert all(e.end - e.start >= dt.MIN_DISPLAY_S for e in entries)


def test_short_pause_is_not_a_cut_if_it_leaves_too_small_a_fragment():
    en = "okay so that is the plan for the rest of our long day in the mountains here"
    words = _even_words(en.split(), 0.0, 4.0)
    zh = "好吧，这就是我们在山里剩下这一整天的全部安排"
    entries = dt.build_display_timeline([_seg(0.0, 4.0, en, zh, words)])

    assert len(entries) == 2
    assert "".join("".join(e.text.split()) for e in entries) == zh.replace("，", "")
    assert all(5 <= dt._han_count(e.text) <= dt.LINE_MAX_HAN for e in entries)
    dt.assert_timeline_valid(entries, srt=True, ass=True)


# ── L-8 无自然断点的长屏使用分词词缝 ──

def test_long_screen_splits_only_at_word_boundaries_without_punctuation():
    """超过 20 字才能用词缝，合法词边界仍由分词工具提供。"""
    zh = "这其实算是我们在皇后镇到目前为止最美的一个早晨"
    words = _even_words(["word"] * 30, 0.0, 6.0)
    parts = dt._split_to_fit(0.0, 6.0, zh, words, dt.TimelineReport())

    assert len(parts) == 2
    assert "".join(p[2] for p in parts) == zh
    assert len(parts[0][2]) in dt._jieba_bounds(zh)
    assert not any(parts[0][2].endswith(left) and parts[1][2].startswith(right)
                   for left, right in (("目前", "为止"), ("早", "晨")))


# ── L-9 §12 第 3 步：推迟下一句借时间 ──

def test_short_screen_never_pushes_next_screen_later():
    # 插入④ 施工 B D4（用户 2026-10-26 定，管所有屏）：不再推迟下一屏来给短屏补时间（0f：195 屏被推后出现）
    fixed = [(0.0, 0.6, "好的。", []), (0.6, 3.0, "我们现在出发去山顶看日出吧。", [])]
    out = dt._repair_times(fixed, dt.TimelineReport())
    assert all(r[0] in (0.0, 0.6) for r in out)


# ── L-10 §14.3：分词工具失败时仍用自然断点，只记一次日志 ──

@pytest.mark.parametrize("failure", ["import", "dictionary", "posseg"])
def test_jieba_failure_keeps_natural_cuts_and_reports_only_once(monkeypatch, caplog, failure):
    caches = (dt._jieba_bounds, dt._jieba_tokens, dt._pos_tags)
    for cache in caches:
        cache.cache_clear()
    monkeypatch.setattr(dt, "_JIEBA", None)
    monkeypatch.setattr(dt, "_JIEBA_FAILED", False)
    if failure == "import":
        import builtins
        real_import = builtins.__import__

        def fake_import(name, *a, **k):
            if name == "jieba":
                raise ImportError("no jieba")
            return real_import(name, *a, **k)
        monkeypatch.setattr(builtins, "__import__", fake_import)
    elif failure == "dictionary":
        class _Broken:
            def cut(self, text):
                raise FileNotFoundError("dict.txt")
        monkeypatch.setattr(dt, "_jieba", lambda: _Broken() if not dt._JIEBA_FAILED else None)
    else:
        import jieba.posseg

        def bad_cut(text):
            raise FileNotFoundError("dict")
        monkeypatch.setattr(jieba.posseg, "cut", bad_cut)

    left, right = "我们今天一起走到了山顶", "回来的路上还看到了野兔"
    zh = left + "，" + right
    without_natural_seam = left + right
    words = _even_words(["word"] * 30, 0.0, 6.0)
    try:
        with caplog.at_level("WARNING"):
            entries = dt.build_display_timeline([_seg(0.0, 6.0, "", zh, words)])
            rep = dt.TimelineReport()
            unsplit = dt.build_display_timeline(
                [_seg(0.0, 6.0, "", without_natural_seam, words)], report=rep,
            )
        assert [e.text for e in entries] == [left, right]
        assert [e.text for e in unsplit] == [without_natural_seam]
        assert rep.no_safe_boundary_splits == 1
        assert caplog.text.count("分词工具不可用") == 1
        dt.assert_timeline_valid(entries, srt=True, ass=True)
    finally:
        for cache in caches:
            cache.cache_clear()


# ── L-11 §13.2 + §14.1：换屏保留书名号完整 ──

def test_long_screen_splits_without_detaching_title_brackets():
    left = "第一部电影真的非常好看"
    title = "《第二部电影也真的非常好看》"
    right = "最后还有另外一部电影"
    zh = " ".join((left, title, right))
    words = _even_words(["word"] * 40, 0.0, 6.0)
    out = dt.build_display_timeline([_seg(0.0, 6.0, "", zh, words)])

    assert len(out) >= 2
    assert "".join(e.text.replace(" ", "") for e in out) == left + title + right
    assert any(title in e.text for e in out)
    assert all(e.text.count("《") == e.text.count("》") for e in out)
    dt.assert_timeline_valid(out, srt=True, ass=True)


# ── L-12 §14.2：书名号外合法词缝优先 ──

def test_long_screen_prefers_legal_seam_outside_book_title():
    title = "《保持冷静迎接明天》"
    zh = "我们刚读完了" + title + "觉得这本书真的非常好看"
    words = _even_words(["word"] * 30, 0.0, 6.0)
    parts = dt._split_to_fit(0.0, 6.0, zh, words, dt.TimelineReport())

    assert len(parts) > 1
    assert any(title in p[2] for p in parts)
    assert "".join(p[2] for p in parts) == zh


# ── L-14 §15.2：词缝兜底保护功能词 ──

def test_fallback_word_seam_does_not_split_after_function_word():
    zh = "我们把这个东西推荐给了很多来这里旅游的朋友们"
    words = _even_words(["word"] * 30, 0.0, 6.0)
    parts = dt._split_to_fit(0.0, 6.0, zh, words, dt.TimelineReport())

    assert dt._left_ends_with_no_break_word("我们把")
    assert len(parts) > 1 and "".join(p[2] for p in parts) == zh
    assert all(not dt._left_ends_with_no_break_word(p[2]) for p in parts[:-1])


# ── L-13 / L-15 §14.4、§15.3：书名号里的逗号不当拆屏点 ──

def test_comma_inside_book_title_is_not_a_cut_point():
    zh = "《Just Be Cool, Jenna Sakai》那些都是长篇章节书"
    cuts = [m.start() for m in dt._COMMA.finditer(zh)]
    assert cuts == []
    assert [m.start() for m in dt._COMMA.finditer("我读了，《书》")] == [3]
