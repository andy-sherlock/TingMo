"""断句发给哪个帐号，就按那个接入的型号和实际发送的词校验。"""

import json
import re

import pytest

from backend import worker


class Model:
    def __init__(self, name, capacity, *, platform="test", endpoint="", answers=()):
        self._model = self.name = name
        self.platform = platform
        self._api_endpoint = endpoint
        self.capacity = capacity
        self.reads = 0
        self.sent = []
        self.answers = list(answers)

    @property
    def max_input_tokens(self):
        self.reads += 1
        return self.capacity

    def translate_raw_json(self, prompt, system_prompt=None):
        ids = [int(s) for s in re.findall(r"^(\d+): ", prompt, re.M)]
        self.sent.append((ids[0], ids[-1]))
        answer = self.answers.pop(0) if self.answers else "valid"
        if answer == "disconnect":
            raise ConnectionError("本机受控断连")
        if answer == "malformed":
            return "{"
        indices = ids[-2:-1] if answer == "valid" else answer
        return json.dumps({"break_after_indices": indices})


def run(n, *models):
    words = [{"text": f"w{i}", "start": i, "end": i + 0.5} for i in range(n)]
    return worker._collect_llm_primary_breaks(
        " ".join(w["text"] for w in words), words, "en", models
    )


def test_failover_then_primary_recovers_from_confirmed_break():
    first = Model("large", 100000, answers=["disconnect"])
    second = Model("small", 8192, answers=[[120, 299]])
    breaks, why = run(300, first, second)
    assert (breaks, why) == ([120, 298], None)
    assert first.sent == [(0, 299), (121, 299)]
    assert second.sent == [(0, 181)]
    assert first.reads == second.reads == 1


def test_rejected_answer_does_not_expand_existing_batch_during_retry():
    first = Model("large", 100000, answers=["disconnect"])
    second = Model("small", 8192, answers=["malformed"])
    assert run(300, first, second) == ([180, 298], None)
    assert first.sent == [(0, 299), (0, 181), (181, 299)]
    assert second.sent == [(0, 181)]


@pytest.mark.parametrize(
    ("platform", "address", "expected_reads"),
    [
        ("test", "", 0),
        ("other", "", 1),
        ("custom", "https://another.invalid/v1", 1),
    ],
)
def test_same_service_and_model_share_one_capacity_read(
    platform, address, expected_reads
):
    first = Model("same", 8192, answers=["disconnect"])
    second = Model("same", 8192, platform=platform, endpoint=address)
    assert run(300, first, second)[1] is None
    assert first.reads == 1 and second.reads == expected_reads


def test_unused_backup_not_queried():
    first, spare = Model("large", 100000), Model("small", 8192)
    assert run(300, first, spare)[1] is None
    assert (first.reads, spare.reads, spare.sent) == (1, 0, [])


@pytest.mark.parametrize("n", [0, 1, 79, 80, 81, 182, 300])
def test_boundaries_and_existing_short_tail(n):
    m = Model("small", 8192)
    breaks, why = run(n, m)
    assert why is None
    assert all(0 <= i < n - 1 for i in breaks)
    assert len(m.sent) == (0 if n <= 1 else 2 if n == 300 else 1)
    assert all(stop - start + 1 <= 182 for start, stop in m.sent)


def test_tiny_capacity_does_not_make_meaningless_requests():
    m = Model("tiny", 3400)
    breaks, why = run(300, m)
    assert breaks is None and "容量" in why and m.sent == []
    notes = worker._ai_unused_notes(
        translate_only=False, break_reason=why, refine_status="not_run"
    )
    assert notes == [{"step": "breaks", "reason": "model_capacity"}]
    from backend import job_state
    from test.test_d1_frontend import _ai_unused

    state = job_state.build_public_task_state(
        {"status": "done", "translation_summary": {"ai_unused": notes}}
    )
    note = state["result"]["quality"]["translation_summary"]["ai_unused"]
    assert _ai_unused(note) == "本次未使用 AI 断句（型号输入容量太小）"


def test_small_capacity_can_still_reach_existing_short_tail():
    m = Model("tiny", 3400)
    assert run(81, m) == ([0], None)
    assert m.sent == [(0, 1)]


def test_same_custom_endpoint_with_equivalent_url_forms_shares_capacity():
    a = Model(
        "same",
        8192,
        platform="custom",
        endpoint="https://model.invalid/v1/",
        answers=["disconnect"],
    )
    b = Model(
        "same",
        8192,
        platform="custom",
        endpoint="https://model.invalid/v1/chat/completions",
    )
    assert run(300, a, b)[1] is None
    assert a.reads == 1 and b.reads == 0


def test_completed_artifact_keeps_capacity_note_after_worker_exit(
    tmp_path, monkeypatch
):
    from backend import job_state, main
    from backend.core.checkpoint import Checkpoint
    from test.test_p476_terminal_warnings import _temporary_job

    folder, meta, checkpoint = _temporary_job(tmp_path)
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    saved = json.loads(checkpoint.read_text())
    notes = [{"step": "breaks", "reason": "model_capacity", "private": "omitted"}]
    Checkpoint(str(checkpoint), saved["input_file"]).save(
        "done",
        meta=meta["config"],
        run_id=saved["run_id"],
        output_mode="srt",
        result_srt=saved["result_srt"],
        ai_unused=notes,
    )
    assert main._reconcile_job_status_on_disk(folder, meta) == "done"
    public = job_state.build_public_task_state(meta)["result"]["quality"][
        "translation_summary"
    ]
    assert public["ai_unused"] == [{"step": "breaks", "reason": "model_capacity"}]
    assert "omitted" not in checkpoint.read_text()
