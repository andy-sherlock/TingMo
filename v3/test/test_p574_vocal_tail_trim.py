"""P574 显示时间、原词只读和 worker 地图透传。"""

from copy import deepcopy

import pytest

from backend.core import display_timeline as dt
from backend.core.sound_map import build_map_input_identity, make_map_record
from backend.transcriber_v2 import Segment


def _segment(zh="住手。", *, start=10.0, end=28.0, word_end=10.0):
    seg = Segment(id=1, start=start, end=end, text="やめろ。")
    seg.words = [{"word": seg.text, "start": start, "end": word_end}]
    seg.zh = zh
    return seg


def _ready_map(*intervals):
    rate = 8000
    return {"map_status": "ready", "sampling_rate": rate,
            "intervals": [[round(a * rate), round(b * rate)] for a, b in intervals]}


def _assert_entries(segments, expected, **kwargs):
    original = deepcopy([vars(seg) for seg in segments])
    original_map = deepcopy(kwargs.get("sound_map"))
    entries = dt.build_display_timeline(segments, **kwargs)
    dt.assert_timeline_valid(entries, srt=True, ass=True)
    assert [vars(seg) for seg in segments] == original
    assert kwargs.get("sound_map") == original_map
    assert len(entries) == len(expected)
    for entry, (start, end, text) in zip(entries, expected):
        assert (entry.start, entry.end) == pytest.approx((start, end))
        assert entry.text == text
    return entries


@pytest.mark.parametrize("ai_cut", [False, True])
def test_zero_word_in_japanese_group_with_long_gap(ai_cut):
    seg = _segment("住手。可恶。", start=24.957, end=43.417, word_end=24.957)
    seg.text = "やめろ。くそっか。"
    seg.words.extend([
        {"word": "くそ", "start": 43.097, "end": 43.257},
        {"word": "っか。", "start": 43.257, "end": 43.417},
    ])
    if ai_cut:
        seg.zh = f"住手。{dt.SPLIT_MARK}可恶。"
        seg.ai_cut_words = {2: ("やめろ", "くそ")}
    _assert_entries([seg], [(24.957, 26.857, "住手"), (43.097, 43.937, "可恶")])


@pytest.mark.parametrize(("word_end", "voice_end", "expected"), [
    (10.0, 10.8, 11.2),
    (10.08, 10.2, 10.84),
])
def test_map_uses_voice_end_plus_point_four_with_minimum(word_end, voice_end, expected):
    _assert_entries([_segment(word_end=word_end)], [(10.0, expected, "住手")],
                    sound_map=_ready_map((10.03, voice_end)))


@pytest.mark.parametrize("sound_map", [
    None,
    {"map_status": "unavailable", "intervals": [[10000, 21000]], "sampling_rate": 1000},
    _ready_map((8.0, 9.9), (28.1, 30.0)),
    _ready_map(),
])
@pytest.mark.parametrize("word_end", [10.0, 10.12])
def test_fallback_uses_rendered_units_when_map_is_missing_or_misses(sound_map, word_end):
    _assert_entries([_segment("住手。", word_end=word_end)], [(10.0, 11.9, "住手")],
                    sound_map=sound_map)


def test_fallback_caps_long_text_at_seven_seconds():
    text = "这句话还有很多内容需要让观众都看到"
    entries = _assert_entries([_segment(text)], [(10.0, 17.0, text)])
    assert not entries[0].long_ok


def test_fallback_does_not_extend_the_original_screen_end():
    text = "这句话还有很多内容需要让观众都看到"
    _assert_entries([_segment(text, end=12.2)], [(10.0, 12.2, text)])


@pytest.mark.parametrize(("next_start", "sound_map", "expected"), [
    (10.72, None, 10.72),
    (10.72, _ready_map((10.0, 10.5)), 10.72),
    (11.30, None, 11.30),
    (11.30, _ready_map((10.0, 11.1)), 11.30),
])
def test_tail_does_not_delay_the_next_screen(next_start, sound_map, expected):
    following = _segment("快走。", start=next_start, end=15.0, word_end=15.0)
    _assert_entries([_segment(), following],
                    [(10.0, expected, "住手"), (next_start, 15.0, "快走")],
                    sound_map=sound_map)


@pytest.mark.parametrize(("current_voice", "expected"), [
    ((), 11.9),
    (((10.0, 10.8),), 11.2),
])
def test_voice_starting_slightly_before_the_next_screen_belongs_to_the_next_line(
    current_voice, expected,
):
    following = _segment("快走。", start=28.0, end=30.0, word_end=30.0)
    _assert_entries([_segment(end=28.0), following],
                    [(10.0, expected, "住手"), (28.0, 30.0, "快走")],
                    sound_map=_ready_map(*current_voice, (27.8, 30.0)))


def test_overlap_repair_never_locks_a_zero_length_screen():
    leading = _segment("等等。", start=8.0, end=12.0, word_end=12.0)
    _assert_entries([leading, _segment(end=16.0)],
                    [(8.0, 12.0, "等等"), (12.0, 16.0, "住手")],
                    sound_map=_ready_map((10.0, 10.2)))


def test_sub_centisecond_room_still_allows_short_screen_merge():
    following = _segment("快走。", start=10.004, end=12.0, word_end=12.0)
    _assert_entries([_segment(), following], [(10.0, 12.0, "住手 快走")])


def test_map_tail_is_not_extended_by_reading_gap_fill():
    text = "这句话还有很多内容需要让观众看到"
    _assert_entries([_segment(text)], [(10.0, 10.84, text)],
                    sound_map=_ready_map((10.0, 10.2)))


@pytest.mark.parametrize("intervals", [
    [(9.9, 16.0)],
    [(9.9, 10.25), (10.6, 16.0)],
])
def test_sustained_voice_survives_zero_or_missed_word_timing(intervals):
    _assert_entries([_segment(end=16.0)], [(10.0, 16.0, "住手")],
                    sound_map=_ready_map(*intervals))


def test_sustained_voice_preserves_an_existing_long_ok_screen():
    entries = _assert_entries([_segment(end=19.0)], [(10.0, 19.0, "住手")],
                              sound_map=_ready_map((9.9, 19.0)))
    assert entries[0].long_ok


def test_map_clip_does_not_cut_reliably_timed_speech():
    _assert_entries([_segment(word_end=15.0)], [(10.0, 15.0, "住手")],
                    sound_map=_ready_map((10.0, 10.2)))
    _assert_entries([_segment(word_end=15.0)], [(10.0, 15.0, "住手")])


def test_map_uses_the_last_nearby_voice_before_a_long_tail():
    _assert_entries([_segment()], [(10.0, 13.4, "住手")],
                    sound_map=_ready_map((10.0, 10.2), (10.7, 13.0)))


def test_worker_passes_production_map_and_writes_both_formats(monkeypatch, tmp_path):
    from backend import worker

    identity = build_map_input_identity(None, None, None, vad_asset_sha256="a" * 64)
    record = make_map_record(identity,
                             [{"start_sample": 160000, "end_sample": 172800}],
                             total_samples=480000)
    seen = []
    build = dt.build_display_timeline

    def capture(segments, **options):
        seen.append(options["sound_map"])
        entries = build(segments, **options)
        dt.assert_timeline_valid(entries, srt=True, ass=True)
        return entries

    monkeypatch.setattr(worker, "build_display_timeline", capture)
    srt, ass = tmp_path / "video.srt", tmp_path / "video.ass"
    worker._step_subtitle([_segment()], None, None, srt, ass, True,
                          "yes", None, 1920, 1080, sound_map=record)
    assert len(seen) == 1 and seen[0] is record
    assert "00:00:10,000 --> 00:00:11,200" in srt.read_text()
    assert "0:00:10.00,0:00:11.20" in ass.read_text()
