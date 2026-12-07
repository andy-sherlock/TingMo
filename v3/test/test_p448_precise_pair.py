"""精确档的原始两稿、工人复用以及实际发送的校对输入。"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend import transcriber_v2 as tv
from backend import worker
from backend.core.qwen_asr_runner import QwenAsrOutcome
from test import locked_decision


def segment(text="Whisper heard this.", start=0):
    seg = tv.Segment(0, start, start + 2, text)
    seg.words = [{"text": text, "start": start, "end": start + 2}]
    return seg


def complete(text="Qwen heard this."):
    return QwenAsrOutcome(
        [
            {
                "text": text,
                "t_start": 0,
                "t_end": 2,
                "segments": [{"text": text, "start": 0, "end": 2}],
            }
        ],
        True,
        2,
    )


def route(outcome, whisper, lang="en", tier="precise"):
    return tv._resolve_routing(
        Mock(),
        {"data": outcome},
        tier,
        True,
        "clip.wav",
        lang,
        None,
        "whisper",
        True,
        whisper,
    )


@pytest.mark.parametrize(
    ("outcome", "rows", "engine"),
    [
        (QwenAsrOutcome.not_run(), [segment()], "千问"),
        (QwenAsrOutcome([], False, 0, "语音识别模型加载失败"), [segment()], "千问"),
        (
            QwenAsrOutcome(complete().chunks, False, 12.0, "识别中断"),
            [segment()],
            "千问",
        ),
        (complete(""), [segment()], "千问"),
        (complete(), [], "Whisper"),
    ],
)
def test_precise_missing_whole_transcript_stops_with_visible_reason(
    outcome, rows, engine
):
    with pytest.raises(tv.TranscriptionShortfallError) as stopped:
        route(outcome, rows)
    assert engine in stopped.value.shortfall["message"]
    assert "重新开始" in stopped.value.shortfall["message"]
    if outcome.completed_until == 12.0:
        assert "00:12" in stopped.value.shortfall["message"]


@pytest.mark.parametrize(
    ("lang", "primary", "ref", "reftext"),
    [
        ("en", "qwen", "whisper", "Whisper heard this."),
        ("fr", "whisper", "qwen", "Qwen heard this."),
    ],
)
def test_select_other_completed_engine_after_final_route(lang, primary, ref, reftext):
    pair = route(complete(), [segment()], lang)
    assert pair.actual_primary == primary
    assert tv._precise_reference(pair, lang) == (reftext, ref)


def make_receipt(ref="Whisper heard this."):
    s = segment("Qwen heard this.")
    return tv.TranscriptionReceipt(
        "qwen",
        "qwen",
        "qwen_word_timestamps",
        s.text,
        s.words,
        reference_text=ref,
        reference_usable=True,
        reference_engine="whisper",
        language_decision=locked_decision("en"),
        engine_received_language={"whisper": "en", "qwen": "en"},
        engines_in_text_chain=("qwen", "whisper"),
        artifact_language_check="ok",
        transcription_request_fingerprint="same-input",
    )


def test_cached_precise_pair_must_prove_both_sources_and_text():
    r = make_receipt("Qwen heard this.")
    data = worker._transcription_envelope_payload(
        tv.TranscriptionEnvelope([segment(r.source_text)], r)
    )
    assert (
        worker._read_transcription_envelope(
            data, "same-input", require_precise_pair=True
        )
        is not None
    )
    old = json.loads(json.dumps(data))
    old["receipt"].pop("reference_engine")
    old["receipt"].pop("pair_fingerprint")
    assert worker._read_transcription_envelope(old, "same-input") is not None
    assert (
        worker._read_transcription_envelope(
            old, "same-input", require_precise_pair=True
        )
        is None
    )
    for key, value in [
        ("reference_text", "changed"),
        ("reference_engine", "qwen"),
        ("reference_usable", False),
        ("engines_in_text_chain", ["qwen"]),
    ]:
        damaged = json.loads(json.dumps(data))
        damaged["receipt"][key] = value
        assert (
            worker._read_transcription_envelope(
                damaged, "same-input", require_precise_pair=True
            )
            is None
        )


def test_different_reference_cannot_reuse_same_primary_refinement(tmp_path):
    path = tmp_path / "refined_transcript.json"

    class Backend:
        name = "local"
        max_input_tokens = 32768

        def __init__(self):
            self.prompts = []

        def translate_raw_json(self, prompt, system_prompt=None):
            self.prompts.append(prompt)
            return '{"corrections":[]}'

    backend = Backend()

    # 正式入口以非空账户启用润色，本机替身接收实际提示词。
    def refine(reference):
        worker._run_transcript_refiner(
            [{"key": "local"}],
            [segment("Qwen heard this.")],
            receipt=make_receipt(reference),
            refined_path=path,
            llm_backend=backend,
        )

    refine("First actual reference.")
    assert any("First actual reference." in p for p in backend.prompts)
    backend.prompts.clear()
    refine("Changed actual reference.")
    assert any("Changed actual reference." in p for p in backend.prompts)
    backend.prompts.clear()
    refine("Changed actual reference.")
    assert backend.prompts == []


def test_precise_long_cache_checks_plan_positions_and_real_text(tmp_path):
    from backend.core import qwen_asr_runner as q

    plan = [(0.0, 300.0), (300.0, 600.0)]
    rows = [
        {
            "t_start": a,
            "t_end": b,
            "text": "words",
            "raw_text": "words",
            "raw_segments": [],
        }
        for a, b in plan
    ]
    path = str(tmp_path / "chunks.json")
    for idx, items in [(3, rows + rows[:1]), (-1, rows), (2, list(reversed(rows)))]:
        q._save_qwen_chunk_ckpt(path, plan, items, idx)
        assert q._load_qwen_chunk_ckpt(path, plan, precise=True) == ([], 0)
    q._save_qwen_chunk_ckpt(path, plan, rows, 2)
    assert q._load_qwen_chunk_ckpt(path, plan, precise=True) == (rows, 2)
    silent = {
        "t_start": 0,
        "t_end": 300,
        "text": "",
        "raw_text": "",
        "raw_segments": [],
    }
    lost = {**silent, "raw_text": "speech without attributable timing"}
    assert q._precise_chunks_usable([silent, rows[1]])
    assert not q._precise_chunks_usable([lost, rows[1]])


def test_long_precise_resumes_from_first_chunk_with_unusable_text(tmp_path):
    from backend.core import qwen_asr_runner as q

    plan = [(0, 300), (300, 600), (600, 900)]
    good = lambda a, b: {
        "t_start": a,
        "t_end": b,
        "text": "voice",
        "raw_text": "voice",
        "raw_segments": [],
    }
    rows = [good(a, b) for a, b in plan]
    rows[1]["text"] = ""
    path = str(tmp_path / "chunks.json")
    q._save_qwen_chunk_ckpt(path, plan, rows, 3)
    assert q._load_qwen_chunk_ckpt(path, plan, precise=True) == (rows[:1], 1)


def test_fault_advice_goes_through_worker_and_page_without_resubmission():
    from test.test_d1_frontend import _fn, _run

    exc = tv._precise_failure("千问", "未提供完整可用的正文")
    delivered = worker._terminal_error_fields(exc)["message"]
    js = _fn("hasUserAdvice") + "\n" + _fn("formatJobErrorText") + "\n"
    display = _run(
        js
        + "console.log(JSON.stringify(formatJobErrorText("
        + json.dumps(delivered)
        + ")));"
    )
    assert display == exc.shortfall["message"]
    assert "重新提交" not in display


def test_lost_timed_word_cannot_vanish_from_precise_reference_or_primary():
    from backend.core import qwen_asr_runner as q

    part = {
        "text": "first",
        "raw_text": "first second",
        "raw_segments": [{"text": "first", "start": 0, "end": 1}],
        "t_start": 0,
        "t_end": 300,
    }
    assert not q._precise_chunks_usable([part])
    short = complete("first second")
    short.chunks[0]["segments"][0]["text"] = "first"
    pair = route(short, [segment("complete whisper text")])
    assert pair.actual_primary == "whisper"
    assert tv._precise_reference(pair, "en") == ("first second", "qwen")


def test_quiet_leading_minutes_and_punctuation_only_are_different():
    pair = route(complete("hello"), [segment("hello", 360)])
    assert tv._precise_reference(pair, "en") == ("hello", "whisper")
    for q, w in [
        (complete("hello"), [segment("...")]),
        (complete("……"), [segment("hello")]),
    ]:
        with pytest.raises(tv.TranscriptionShortfallError):
            route(q, w)


def test_faster_reports_loading_versus_iterator_progress(monkeypatch):
    import sys
    from backend.core import whisper_runner as wr

    monkeypatch.setattr(wr, "resolve_whisper_model_path", lambda *args: "local-model")

    def fail_load(*args, **kwargs):
        raise OSError("local private details")

    def stopped():
        yield SimpleNamespace(start=5.0, end=12.0, text="first words", words=[])
        raise RuntimeError("local private details")

    for ctor, marker, until in [
        (fail_load, "加载", None),
        (
            lambda *a, **k: SimpleNamespace(
                transcribe=lambda *a, **k: (stopped(), SimpleNamespace())
            ),
            "中断",
            12.0,
        ),
    ]:
        monkeypatch.setitem(
            sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=ctor)
        )
        with pytest.raises(wr.WhisperRunError) as exc:
            wr.transcribe_with_faster_whisper("x", "large-v2", "en", precise=True)
        assert marker in exc.value.phase and exc.value.completed_until == until


def test_qwen_preparing_alignment_assets_reports_known_phase(monkeypatch):
    from backend.core import qwen_asr_runner as q
    from backend import model_registry

    def missing(*args):
        raise OSError("private-folder")

    monkeypatch.setattr(q, "is_qwen_asr_available", lambda: True)
    monkeypatch.setattr(q, "_resolve_qwen_duration", lambda *_: 55)
    monkeypatch.setattr(q, "_USE_MLX", True)
    monkeypatch.setattr(q, "_load_qwen_model", lambda: object())
    monkeypatch.setattr(model_registry, "resolve_model_path", missing)
    with pytest.raises(tv.TranscriptionShortfallError) as caught:
        tv._run_precise_qwen("clip.wav", "en", None, None)
    assert "对齐模型" in str(caught.value)
    assert "private-folder" not in str(caught.value)


def test_precise_pytorch_chunk_uses_only_its_own_audio(monkeypatch):
    from backend.core import qwen_asr_runner as q

    calls = []
    monkeypatch.setattr(q, "_USE_MLX", False)

    def extract(cmd, **kwargs):
        start = cmd[cmd.index("-ss") + 1]
        duration = cmd[cmd.index("-t") + 1]
        calls.append((float(start), float(duration)))
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(q.subprocess, "run", extract)
    model = SimpleNamespace(
        transcribe=lambda *_a, **_k: [SimpleNamespace(text="independent words")]
    )
    monkeypatch.setattr(q, "_load_qwen_model", lambda: model)
    monkeypatch.setattr(q, "_chunk_by_time", lambda *_: [(0, 300), (300, 600)])
    diagnostics = []
    monkeypatch.setattr(
        q, "_write_qwen_raw_diagnostic", lambda *a, **kwargs: diagnostics.append(kwargs)
    )
    outcome = q._run_qwen_asr_chunked("audio", 600, language="en", precise=True)
    assert outcome.complete
    assert diagnostics[-1]["input_ranges"] == [
        {"start": 0, "end": 300},
        {"start": 300, "end": 600},
    ]
    assert calls == [(0.0, 300.0), (300.0, 300.0)]


def test_precise_final_route_keeps_two_complete_texts_when_timing_changes_primary():
    q = complete("Qwen independent.")
    q.chunks[0]["segments"] = []
    pair = route(q, [segment("Whisper independent.", 360)])
    tv._finalize_routing_after_alignment(pair, None, "en", precise=True)
    assert (
        pair.actual_primary == "whisper"
        and tv._precise_reference(pair, "en")[1] == "qwen"
    )

    w = segment("Whisper independent.")
    w.words = []
    pair = route(complete(), [w], lang="fr")
    assert (
        pair.actual_primary == "qwen"
        and tv._precise_reference(pair, "fr")[1] == "whisper"
    )
