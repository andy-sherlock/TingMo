"""门口和实际处理均使用用户保存的型号。"""

import io
import json
import urllib.request
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.translation.orchestrator import _build_llm_backends
from test.test_d1b_backend import _partial_job, _write_job, isolated  # noqa: F401


@pytest.fixture
def requested_models(monkeypatch):
    models = []

    def send(request, timeout=None):
        body = json.loads(request.data)
        path = urlsplit(request.full_url).path
        models.append(body.get("model") or path.split("/models/")[-1].split(":")[0])
        text = '{"ok":true}'
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [{"message": {"content": text}}],
                    "candidates": [{"content": {"parts": [{"text": text}]}}],
                    "content": [{"type": "text", "text": text}],
                }
            ).encode()
        )

    monkeypatch.setattr(urllib.request, "urlopen", send)
    return models


@pytest.mark.parametrize(
    "platform", ["gpt", "claude", "gemini", "doubao", "glm", "豆包"]
)
def test_gate_and_translation_send_the_selected_model(platform, requested_models):
    model = "chosen-model-id"
    entry = {"platform": platform, "key": "demo-only", "model": model}
    client = TestClient(main.app)
    assert client.post("/api/llm-test", json={"apiKeys": [entry]}).json()["ok"]
    (backend,) = _build_llm_backends([entry])
    assert backend.translate_raw("测试").translated
    assert requested_models == [model, model]


@pytest.mark.parametrize(
    ("platform", "default"),
    [
        ("gpt", "gpt-4o"),
        ("claude", "claude-sonnet-4-6"),
        ("gemini", "gemini-2.0-flash"),
        ("doubao", "doubao-pro-32k"),
        ("glm", "glm-4-flash"),
    ],
)
def test_old_entries_without_a_model_keep_their_default(
    platform, default, requested_models
):
    for saved in ({}, {"model": "  "}):
        (connection,) = _build_llm_backends(
            [{"platform": platform, "key": "demo", **saved}]
        )
        connection.translate_raw("测试")
    assert requested_models == [default, default]


@pytest.mark.parametrize("action", ["new", "resume", "retry"])
def test_current_saved_model_reaches_processing(
    isolated, tmp_path, monkeypatch, requested_models, action
):
    entry = {"platform": "gpt", "key": "demo-only", "model": "user-selected-model"}
    monkeypatch.setattr(
        "backend.config_manager.load_config", lambda: {"apiKeys": [entry]}
    )
    client = TestClient(main.app)
    if action == "new":
        video = tmp_path / "input.mp4"
        video.write_bytes(b"test")
        response = client.post(
            "/api/jobs", json={"local_path": str(video), "config": "{}"}
        )
    elif action == "resume":
        _write_job(tmp_path, "job", status="interrupted")
        response = client.post("/api/jobs/job/resume", json={})
    else:
        _partial_job(tmp_path, "job")
        response = client.post("/api/jobs/job/partial-action", json={"action": "retry"})
    assert response.is_success
    (backend,) = _build_llm_backends(isolated[-1]["apiKeys"])
    backend.translate_raw("测试")
    assert requested_models == [entry["model"]]


@pytest.mark.parametrize("endpoint", [None, "", " \t "])
def test_damaged_entries_log_the_reason_without_secrets(caplog, endpoint):
    assert (
        _build_llm_backends(
            [
                {
                    "platform": "custom",
                    "api_endpoint": endpoint,
                    "key": "private-test-key",
                    "model": "sample",
                },
                {
                    "platform": "unknown-private-value",
                    "api_endpoint": "private-test-address",
                    "key": "private-test-key",
                },
            ]
        )
        == []
    )
    assert "地址" in caplog.text and "平台" in caplog.text
    assert not any(
        secret in caplog.text
        for secret in (
            "private-test-key",
            "private-test-address",
            "unknown-private-value",
        )
    )
