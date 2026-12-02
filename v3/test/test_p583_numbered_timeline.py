"""编号直达原词的开口，连续长句才允许用人声比例兜底。"""
import pytest

from backend.core import display_timeline as dt
from backend.transcriber_v2 import Segment


def _segment(pieces, items, ids):
    seg = Segment(-45, items[0][1], items[-1][2], "".join(text for text, _, _ in items))
    seg.zh = dt.SPLIT_MARK.join(pieces)
    seg.words = [dict(word=text, start=a, end=b) for text, a, b in items]
    seg.ai_cut_ids = {dt._cut_key("".join(pieces[:i])): value for i, value in enumerate(ids, 1)}
    return seg


def _render(seg, voice=None):
    report = dt.TimelineReport()
    sound_map = None if voice is None else dict(
        map_status="ready", sampling_rate=100, intervals=voice)
    rows = dt.build_display_timeline([seg], report=report, sound_map=sound_map)
    dt.assert_timeline_valid(rows, srt=True, ass=True)
    return rows, report.ai_cut_sources


def test_direct_id_starts_at_original_word_after_mixed_dash_word():
    seg = _segment(["到达车站以后，", "我们一起去吃饭。"],
                   [("駅に", 0, .5), ("着いたZoom—Call", .5, 2), ("昼飯", 3.1, 4.2)], [2])
    rows, sources = _render(seg)
    assert sources == {"原词编号": 1}
    assert [row.start for row in rows] == [0, 3.1]
    assert [row.text for row in rows] == ["到达车站以后", "我们一起去吃饭"]


@pytest.mark.parametrize("index", [0, 5, True, 1])
def test_invalid_or_under_point_eight_id_cannot_be_used(index):
    # 编号1会让首屏只剩0.45秒。短句禁止比例兜底。
    seg = _segment(["明白了。", "放心吧。"],
                   [("わか", 0, .45), ("った。", .45, 1.2),
                    ("心配", 1.2, 2.4), ("ない。", 2.4, 3.0)], [index])
    _, sources = _render(seg)
    assert sources.get("整句退回") == 1
    assert "原词编号" not in sources and "人声比例" not in sources


@pytest.mark.parametrize("next_start", [None, 3.24, 4.2])
def test_numbered_short_tail_extends_from_its_word_until_readable(next_start):
    # 尾词 2.4 秒开口，原句 3 秒结束。下一句最早可在 3.24 秒开始。
    seg = _segment(["明白了。", "放心吧。"],
                   [("わかった。", 0, 2.4), ("心配ない。", 2.4, 3.0)], [1])
    segments = [seg]
    if next_start is not None:
        segments.append(_segment(["走吧。"], [("行こう。", next_start, next_start + 1)], []))
    report = dt.TimelineReport()
    rows = dt.build_display_timeline(segments, report=report)
    dt.assert_timeline_valid(rows, srt=True, ass=True)
    assert report.ai_cut_sources == {"原词编号": 1}
    assert [r.text for r in rows] == (["明白了", "放心吧"] if next_start is None
                                      else ["明白了", "放心吧", "走吧"])
    assert (rows[1].start, rows[1].end) == pytest.approx((2.4, 3.24))
    if next_start is not None:
        assert rows[2].start == next_start


@pytest.mark.parametrize("next_start", [4.0, 4.339])
def test_cramped_numbered_tail_folds_inside_its_sentence_after_first_cut(next_start):
    # 连续长句原本允许按人声比例猜时间；最后一刀只差 1 毫秒也要收回。
    seg = _segment(["今天终于见到你了。", "大家都在这里", "等着你。"],
                   [("会えたね。", 0, 1.6), ("皆ここで", 1.6, 3.5), ("待ってる。", 3.5, 4)], [1, 2])
    follow = _segment(["走吧。"], [("行こう。", next_start, next_start + 1)], [])
    report = dt.TimelineReport()
    rows = dt.build_display_timeline([seg, follow], report=report)
    dt.assert_timeline_valid(rows, srt=True, ass=True)
    assert report.ai_cut_sources == {"原词编号": 1, "局部退回": 1}
    assert [(r.start, r.text) for r in rows] == [
        (0, "今天终于见到你了"), (1.6, "大家都在这里等着你"), (next_start, "走吧")]


def test_cramped_numbered_tail_after_silence_waits_for_its_word():
    seg = _segment(["住手。", "草加——"], [("やめろ", 24.957, 24.957),
                   ("草", 43.097, 43.257), ("が", 43.257, 43.417)], [1])
    follow = _segment(["住手"], [("やめろ", 43.417, 45.417)], [])
    report = dt.TimelineReport()
    rows = dt.build_display_timeline([seg, follow], report=report, sound_map={
        "map_status": "ready", "sampling_rate": 1000, "intervals": [(23008, 24416), (43097, 45417)]})
    dt.assert_timeline_valid(rows, srt=True, ass=True)
    assert report.ai_cut_sources == {"原词编号": 1}
    assert rows[0].text == "住手"
    assert next(r.start for r in rows if "草加" in r.text) == pytest.approx(43.097)


def test_cramped_single_cut_without_vad_silence_folds_before_following_sentence():
    seg = _segment(["好笑是什么意思？", "过分。"],
                   [("笑っちゃうって何それ？", 548.753, 550.353), ("ひどい。", 550.353, 550.753)], [1])
    follow = _segment(["走吧。"], [("行こう。", 550.753, 552)], [])
    report = dt.TimelineReport()
    rows = dt.build_display_timeline([seg, follow], report=report, sound_map={
        "map_status": "ready", "sampling_rate": 1000, "intervals": [(548753, 552000)]})
    dt.assert_timeline_valid(rows, srt=True, ass=True)
    assert report.ai_cut_sources == {"整句退回": 1}
    assert [(r.start, r.text) for r in rows] == [(548.753, "好笑是什么意思？过分"), (550.753, "走吧")]


def test_second_number_cannot_leave_a_point_two_second_middle_screen():
    seg = _segment(["现在", "Can you feel", "这份心情。"],
                   [("今", 0, 2), ("Can you feel", 2, 2.2), ("この気持ち。", 2.2, 4)], [1, 2])
    rows, sources = _render(seg)
    assert sources == {"原词编号": 1, "局部退回": 1}
    assert [(r.start, r.text) for r in rows] == [(0, "现在"), (2, "Can you feel这份心情")]


def test_number_at_sentence_end_cannot_become_a_zero_duration_tail():
    seg = _segment(["明白了", "放心吧。"], [("わかった", 0, 2), ("安心して。", 2, 2)], [1])
    rows, sources = _render(seg)
    assert sources == {"整句退回": 1}
    assert [r.text for r in rows] == ["明白了放心吧"]


def test_only_missing_cut_uses_effective_voice_in_one_breath_long_sentence():
    parts = ["我们马上就会到车站", "大家在这里等待片刻", "然后一起出发。"]
    seg = _segment(parts, [("すぐ着くからここで少し待って", 0, 5), ("行こう。", 5, 7)], [None, 1])
    # 前两段等长，有声范围1到5秒，平分后为3秒。最后一刀保持5秒。
    rows, sources = _render(seg, [(100, 700)])
    assert sources == {"人声比例": 1, "原词编号": 1}
    assert [row.start for row in rows] == [0, 3, 5]


@pytest.mark.parametrize("voice,items", [
    ([(0, 200), (350, 600)], [("忘れずに駅でみんなと合流して。", 0, 6)]),
    (None, [("忘れずに", 0, 2), ("駅で合流して。", 3, 6)]),
])
def test_real_internal_pause_keeps_invalid_number_out_of_density_fallback(voice, items):
    seg = _segment(["大家千万记得要到车站", "我们今天在那里集合。"], items, [None])
    _, sources = _render(seg, voice)
    assert sources.get("整句退回") == 1
    assert "人声比例" not in sources


def test_exact_point_eight_second_numbered_window_is_accepted():
    seg = _segment(["到站了。", "我们下车。"], [("着いた。", 0, .8), ("降りよう。", .8, 3)], [1])
    _, sources = _render(seg)
    assert sources == {"原词编号": 1}


@pytest.mark.parametrize("ids", [[2, 1], [1, 1]])
def test_out_of_order_and_repeated_ids_do_not_become_direct_cuts(ids):
    seg = _segment(["我来了。", "你到了。", "出发吧。"],
                   [("来た。", 0, 1), ("着いた。", 1, 2), ("出よう。", 2, 3)], ids)
    _, sources = _render(seg)
    assert sources.get("整句退回") == 1
    assert "原词编号" not in sources


def test_unpunctuated_short_tail_after_eighteen_second_silence_is_not_revealed_early():
    seg = _segment(["住手", "草加——"], [("やめろ", 24.957, 24.957),
                   ("草", 43.097, 43.257), ("が", 43.257, 43.417)], [None])
    follow = _segment(["住手"], [("やめろ", 43.417, 45.417)], [])
    rows = dt.build_display_timeline([seg, follow], sound_map={
        "map_status": "ready", "sampling_rate": 1000, "intervals": [(23008, 24416)]})
    assert rows[0].text == "住手"
    assert next(r.start for r in rows if "草加" in r.text) == pytest.approx(43.097)


def test_unavailable_sound_map_cannot_confirm_a_short_sentence_restart():
    seg = _segment(["住手", "草加——"], [("やめろ", 0, .1), ("草", 4, 4.3)], [None])
    _, sources = _render(seg)
    assert sources.get("整句退回") == 1
    assert "静音后原词" not in sources


def test_keep_confirmed_number_when_a_later_cut_cannot_cross_a_pause():
    seg = _segment(["今天终于见到你了。", "大家已经等了好久", "请你先说说情况。"],
                   [("会えたね。", 0, 1.5), ("ずっと", 1.6, 3), ("待って。", 4.2, 5.5)], [1, None])
    rows, sources = _render(seg)
    assert sources == {"原词编号": 1, "局部退回": 1}
    assert [r.start for r in rows] == [0, 1.6]


@pytest.mark.parametrize("pause_source", ["words", "vad"])
def test_confirmed_cut_after_a_pause_blocks_density_anywhere_in_sentence(pause_source):
    parts = ["今天终于见到你了。", "大家已经等了很久。", "咱们以后再聊。"]
    words = [("やっと会えた。", 0, 2 if pause_source == "words" else 5), ("今度また。", 5, 7)]
    seg = _segment(parts, words, [None, 1])
    voice = [(0, 200), (500, 700)] if pause_source == "vad" else None
    rows, sources = _render(seg, voice)
    assert sources == {"原词编号": 1, "局部退回": 1}
    assert [r.start for r in rows] == [0, 5]
