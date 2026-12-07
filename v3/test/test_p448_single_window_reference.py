"""P448：检查第一遍校对真正收到的副稿，而不是只看选择的模式。"""

from urllib.error import HTTPError

import pytest

from backend import transcriber_v2 as tv
from backend import worker
from backend.translation.paid_request import PaidAIUnavailable
from test import locked_decision


class Recorder:
    name = "本机记录器"

    def __init__(self, reject=False):
        self.requests = []
        self.reject = reject

    def translate_raw_json(self, prompt, system_prompt=None):
        self.requests.append((prompt, system_prompt))
        if self.reject:
            raise HTTPError("https://invalid.example", 413, "too large", {}, None)
        return '{"corrections":[]}'


def make_receipt(reference, reference_engine="whisper", usable=True):
    primary = "qwen" if reference_engine == "whisper" else "whisper"
    return tv.TranscriptionReceipt(
        primary, primary,
        "qwen_word_timestamps" if primary == "qwen" else "whisper_word_timestamps",
        "hello", [{"text": "hello", "start": 31.0, "end": 32.0}],
        reference_text=reference, reference_usable=usable,
        reference_engine=reference_engine,
        language_decision=locked_decision("en"),
        engine_received_language={"whisper": "en", "qwen": "en"},
        engines_in_text_chain=("qwen", "whisper"), artifact_language_check="ok",
    )


def make_groups(count):
    return [tv.Segment(i, 31.0 + i, 32.0 + i, f"source {i}")
            for i in range(count)]


def reference_in(prompt):
    marker = "**不要因为断句不同就判断 A 块有错**：\n"
    return prompt.split(marker, 1)[1].removeprefix("\n")


@pytest.mark.parametrize("reference_engine", ["whisper", "qwen"])
@pytest.mark.parametrize("count", [1, 2])
def test_precise_one_window_sends_every_character_to_actual_first_request(
    tmp_path, reference_engine, count
):
    reference = "HEAD first unique hearing. " + " ".join(f"word{i}" for i in range(80)) + " TAIL"
    backend = Recorder()
    worker._run_transcript_refiner(
        [{"key": "test-only"}], make_groups(count),
        receipt=make_receipt(reference, reference_engine),
        refined_path=tmp_path / "refined.json", llm_backend=backend,
        window_size=2, context_pad=0,
    )
    assert len(backend.requests) == 2
    assert reference_in(backend.requests[0][0]) == reference
    assert "【B 块" not in backend.requests[1][0]


def test_precise_more_than_one_window_keeps_existing_time_slices():
    reference = "HEAD " + " ".join(f"word{i}" for i in range(200)) + " TAIL"
    groups = make_groups(3)
    backend = Recorder()
    worker._run_refiner(groups, backend, receipt=make_receipt(reference),
                        window_size=2, context_pad=0)
    dual = [reference_in(prompt) for prompt, _ in backend.requests if "【B 块" in prompt]
    assert len(dual) == 2
    assert dual == [
        worker._slice_reference_text(reference, 31.0, 33.0, 34.0),
        worker._slice_reference_text(reference, 33.0, 34.0, 34.0),
    ]
    assert all(part != reference for part in dual)


def test_standard_with_reference_keeps_previous_slicing():
    reference = "HEAD " + " ".join(f"word{i}" for i in range(100)) + " TAIL"
    receipt = make_receipt(reference)
    receipt.reference_engine = ""  # 标准档现有参考稿并非精确来源收据。
    backend = Recorder()
    worker._run_refiner(make_groups(1), backend, receipt=receipt, window_size=2)
    assert len(backend.requests) == 2
    assert reference_in(backend.requests[0][0]) == worker._slice_reference_text(
        reference, 31.0, 32.0, 32.0
    )
    assert reference_in(backend.requests[0][0]) != reference


def test_standard_without_reference_has_only_smoothing():
    backend = Recorder()
    worker._run_refiner(make_groups(1), backend, receipt=None, window_size=2)
    assert len(backend.requests) == 1
    assert "【B 块" not in backend.requests[0][0]


def test_existing_precise_refinement_is_loaded_without_another_request(tmp_path):
    path = tmp_path / "refined.json"
    receipt = make_receipt("other engine's complete words")
    initial = Recorder()
    worker._run_transcript_refiner(
        [{"key": "test-only"}], make_groups(1), receipt=receipt,
        refined_path=path, llm_backend=initial,
    )
    saved = path.read_bytes()
    resumed = Recorder(reject=True)
    groups = make_groups(1)
    worker._run_transcript_refiner(
        [], groups, receipt=receipt, refined_path=path,
        allow_refine=False, llm_backend=resumed,
    )
    assert path.read_bytes() == saved
    assert resumed.requests == []
    assert (groups[0].text, groups[0].start, groups[0].end) == ("source 0", 31.0, 32.0)


def test_rejected_full_reference_does_not_write_partial_refinement(tmp_path):
    reference = "HEAD " + " ".join(f"word{i}" for i in range(200)) + " TAIL"
    path = tmp_path / "refined.json"
    backend = Recorder(reject=True)
    groups = make_groups(1)
    with pytest.raises(PaidAIUnavailable) as rejected:
        worker._run_transcript_refiner(
            [{"key": "test-only"}], groups, receipt=make_receipt(reference),
            refined_path=path, llm_backend=backend,
        )
    assert reference_in(backend.requests[0][0]) == reference
    assert len(backend.requests) == 1
    assert not path.exists()
    assert groups[0].text == "source 0"
    assert "拒绝" in worker._terminal_error_fields(rejected.value)["message"]
