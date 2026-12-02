"""日、韩双听写按字校对，润色存疑结论随原文保存和恢复。"""

import json

import pytest

from backend import worker
from backend.core.hallucination_filter import LightweightStemmer, _layer2_cross_validate
from test.test_g2_p400_refined_transcript import _receipt, _ScriptedLLM


@pytest.mark.parametrize(("lang", "text", "expected"), [
    ("ja", "あのカメラ・映像にFAIZと555、RX7", {"あ", "カ", "メ", "ラ", "映", "像", "faiz", "555", "rx7"}),
    ("ko", "가면라이더FAIZ와555英雄", {"가", "면", "라", "이", "더", "와", "faiz", "555", "英", "雄"}),
    ("ja", "はがをにのでへとも", set()),
])
def test_character_tokens_keep_mixed_words(lang, text, expected):
    assert LightweightStemmer.clean_and_stem(text, lang) == expected


@pytest.mark.parametrize(("other_text", "status"), [
    ("邪魔をするならまず貴様から倒す！", "GREEN"),
    ("広がる宇宙の中で星を見上げる。", "YELLOW"),
])
def test_japanese_double_transcript_window(other_text, status):
    primary = worker.Segment(0, 0.0, 5.0, "邪魔をするなら、まず貴様から倒す。")
    chunks = [{"segments": [{"text": other_text, "start": 0.0, "end": 5.0}]}]
    segments, stats = _layer2_cross_validate([primary], "ja", qwen_chunks=chunks)
    assert stats[0]["status"] == segments[0].l2_status == status
    assert segments[0].uncertain is (status == "YELLOW")


@pytest.mark.parametrize(("suggestion", "uncertain"), [
    (None, False), ("仲間をかばうつもりか！", False), ("FAIZ555", True),
], ids=["confirmed", "corrected", "rejected"])
def test_refiner_decision_survives_writing_and_reopening(tmp_path, suggestion, uncertain):
    path = tmp_path / "refined_transcript.json"
    original = "仲間をかばうつもりか？"
    segment = worker.Segment(1, 0.0, 2.0, original)
    segment.uncertain = True
    receipt = _receipt(reference_text=segment.text, reference_usable=True)
    fixes = [{"seg_id": 1, "fixed_text": suggestion}] if suggestion else []
    reply = json.dumps({"corrections": fixes})
    model = _ScriptedLLM([reply, reply])

    worker._run_transcript_refiner(["stub"], [segment], receipt, path, llm_backend=model)
    assert model.calls == 2
    payload = json.loads(path.read_text())
    assert payload["version"] == 1
    assert payload["segments"][0].get("uncertain") is uncertain
    assert segment.uncertain is uncertain
    assert segment.text == (original if uncertain or not suggestion else suggestion)

    reopened = worker.Segment(1, 0.0, 2.0, original)
    reopened.uncertain = not uncertain
    worker._run_transcript_refiner(None, [reopened], receipt, path, allow_refine=False)
    assert reopened.uncertain is uncertain and reopened.text == segment.text


def test_old_five_field_cache_preserves_each_live_flag(tmp_path):
    path = tmp_path / "refined_transcript.json"
    segments = [worker.Segment(i, i, i + 1, "原文") for i in range(2)]
    segments[1].uncertain = True
    payload = worker._build_refined_payload(
        segments, source_fingerprint="", refiner_status="no_change", accepted_count=0)
    for row in payload["segments"]:
        row.pop("uncertain", None)
        assert set(row) == {"id", "start", "end", "text", "text_sha"}
    assert worker._write_refined_transcript(path, payload)
    assert worker._run_transcript_refiner(None, segments, refined_path=path, allow_refine=False) is None
    assert [s.uncertain for s in segments] == [False, True]


def test_mixed_five_and_six_field_rows_are_validated_individually(tmp_path):
    path = tmp_path / "refined_transcript.json"
    segments = [worker.Segment(i, i, i + 1, "原文") for i in range(2)]
    payload = worker._build_refined_payload(
        segments, source_fingerprint="", refiner_status="no_change", accepted_count=0)
    payload["segments"][0].pop("uncertain", None)
    payload["segments"][1]["uncertain"] = False
    for segment in segments:
        segment.uncertain = True
    assert worker._write_refined_transcript(path, payload)
    assert worker._run_transcript_refiner(None, segments, refined_path=path, allow_refine=False) is None
    assert [s.uncertain for s in segments] == [True, False]


@pytest.mark.parametrize("bad_value", [None, 0, 1, "false", []])
def test_non_boolean_uncertainty_rejects_entire_cache(tmp_path, bad_value):
    path = tmp_path / "refined_transcript.json"
    segments = [worker.Segment(1, 0.0, 1.0, "原文")]
    payload = worker._build_refined_payload(
        segments, source_fingerprint="source", refiner_status="no_change", accepted_count=0)
    payload["segments"][0]["uncertain"] = bad_value
    assert worker._write_refined_transcript(path, payload)
    assert worker._read_refined_transcript(
        path, source_fingerprint="source", boundary_fingerprint=payload["boundary_fingerprint"]
    ) is None
