"""G12 第三批 B · ⑦.5 /review 查出的施工缺陷（2026-09-29，两人审定「现在修」）。

①「N 条长字幕未能拆分」误报：正常保留的 17 字屏不许计入拆分失败。
② P575 源头检查：Qwen 修剪日语句末词的长尾，保留开头；Whisper 只记录。
③ 繁转简：转换时出错也只能原样不动、记一次日志（合同 L-17）。
④ 7 秒自检：只有真正满足窄例外的屏才带 long_ok（合同 L-6）。
⑤ 同一屏被封顶只记一次账。
"""

import json
import logging
from types import SimpleNamespace

import pytest

from backend.core import display_timeline as dt
from backend.core import zh_script
from backend.transcriber_v2 import Segment


def _seg(i, start, end, text, zh):
    s = Segment(id=i, start=start, end=end, text=text)
    s.zh = zh
    s.speaker_change = False
    toks = text.split()
    step = (end - start) / len(toks)
    s.words = [{"word": t, "text": t, "start": start + k * step, "end": start + (k + 1) * step}
               for k, t in enumerate(toks)]
    return s


# ── ① 17–20 字无自然缝时允许保留 ──

def test_wide_screens_without_natural_seams_are_not_counted_as_split_failures():
    zh = "我们今天早上一起去了湖边散步看日出"           # 17 字、无自然缝、4 秒
    segs = [_seg(i, i * 10.0, i * 10.0 + 4.0,
                 "we went to the lake this morning to see sunrise", zh) for i in range(3)]
    rep = dt.TimelineReport()
    entries = dt.build_display_timeline(segs, report=rep)
    assert [entry.text for entry in entries] == [zh] * len(segs)
    assert rep.no_safe_boundary_splits + rep.mapping_failed_splits + rep.single_word_over_max == 0


# ── ② 日语句末词保开头 ──


@pytest.mark.parametrize("primary, applied, expected_end", [
    ("qwen", True, 11.21),
    ("whisper", False, 13.5),
])
def test_source_check_keeps_japanese_sentence_end_word_start(tmp_path, primary, applied, expected_end):
    from backend import worker
    from test import transcription_envelope_from_segments
    from test.test_source_check import _ok_map
    words = [{"word": "です。", "text": "です。", "start": 10.85, "end": 13.5},
             {"word": "次", "text": "次", "start": 16.0, "end": 16.3}]
    receipt = transcription_envelope_from_segments(
        worker, [SimpleNamespace(words=words)], engine=primary, language="ja").receipt
    assert receipt.language_decision.language == "ja"
    fixed = worker._source_checked_words(receipt, _ok_map(), tmp_path).words
    assert (fixed[0]["start"], fixed[0]["end"]) == (10.85, expected_end)
    record = json.loads((tmp_path / "source_check.json").read_text())
    assert record["applied"] is applied
    assert record["changes"][0]["rule"] == "A-句末保开头"
    assert record["changes"][0]["new"] == [10.85, 11.21]


# ── ③ 转换中途出错 ──

def test_conversion_error_keeps_text_and_logs_once(monkeypatch, caplog):
    def _bad_convert(text, target):
        raise OSError("zhcdict.json missing")

    monkeypatch.setattr(zh_script, "_converter", _bad_convert)
    monkeypatch.setattr(zh_script, "_load_failed", False)

    class S:
        def __init__(self, zh):
            self.zh = zh

    segs = [S("我很開心"), S("這裡")]
    with caplog.at_level(logging.WARNING):
        zh_script.convert_segments(segs, {1: ["我很", "開心"]}, target="zh-hans")
    assert [s.zh for s in segs] == ["我很開心", "這裡"]
    assert caplog.text.count("繁简转换不可用") == 1


# ── ④ long_ok 只给真正的窄例外 ──

def test_long_ok_only_for_narrow_exception(monkeypatch):
    """模拟以后封顶出错漏掉一块 9 秒屏：它不满足窄例外，就不许带 long_ok，自检要能抓住。"""
    seg = _seg(0, 0.0, 9.0, "a b c d e f g h i", "一二三四五六七八九十")
    monkeypatch.setattr(dt, "_long_screen_allowed", lambda words, zh: False)
    monkeypatch.setattr(dt, "_repair_times",
                        lambda drafts, rep, *_spans, vocal_tails=(): [
                            (0.0, 9.0, "一二三四五六七八九十", seg.words)])
    entries = dt.build_display_timeline([seg])
    assert entries[0].long_ok is False
    with pytest.raises(dt.DisplayTimelineError):
        dt.assert_timeline_valid(entries, srt=True, ass=True)


# ── ⑤ 封顶只记一次 ──

def test_capped_screen_is_reported_once(monkeypatch):
    monkeypatch.setattr(dt, "_long_screen_allowed", lambda words, zh: False)
    seg = _seg(0, 0.0, 40.0, "word " * 3, "一二三四五六七八九十")
    rep = dt.TimelineReport()
    dt.build_display_timeline([seg], report=rep)
    assert len(rep.capped_no_legal_cut) == 1
