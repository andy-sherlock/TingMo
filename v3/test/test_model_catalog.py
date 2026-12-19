"""账户决定可选型号，公共目录只补型号资料。"""

import io
import json
import urllib.request

from backend import main, model_cache
from backend.translation.orchestrator import _build_llm_backends


def test_account_list_and_worker_share_platform_specific_catalog(tmp_path, monkeypatch):
    cache = tmp_path / "catalog.json"
    monkeypatch.setattr(model_cache, "CATALOG_PATH", cache)
    catalog = {
        "openai": {
            "models": {
                "same": {
                    "name": "账户型号",
                    "limit": {"input": 8192, "context": 20000},
                    "cost": {"input": 1, "output": 2},
                    "modalities": {"output": ["text"]},
                },
                "not-in-account": {"name": "目录独有", "limit": {"context": 9999}},
                "retired": {"name": "旧版", "status": "retired"},
                "speech-only": {"modalities": {"output": ["audio"]}},
            }
        },
        "anthropic": {
            "models": {
                "same": {
                    "name": "另一个平台",
                    "limit": {"context": 90000},
                    "cost": {"input": 0, "output": 0},
                }
            }
        },
    }
    calls = []

    def network(req, timeout=None):
        calls.append((req.full_url, dict(req.header_items())))
        body = (
            catalog
            if req.full_url == "https://models.dev/api.json"
            else {
                "data": [
                    {"id": x}
                    for x in ("same", "unknown", "same", "retired", "speech-only")
                ]
            }
        )
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(urllib.request, "urlopen", network)
    monkeypatch.setattr(main, "_verify_safe_url", lambda url: True)
    model_cache.refresh_catalog()
    assert calls[0][0] == "https://models.dev/api.json"
    assert "demo-key" not in str(calls[0])
    got = main.list_llm_models({"platform": "gpt", "key": "demo-key"})["models"]
    assert [row["id"] for row in got] == ["same", "unknown"]
    assert "账户型号" in got[0]["name"] and "付费" in got[0]["name"]
    assert got[0]["input_capacity"] == 8192
    assert got[1]["price"] is None
    assert cache.exists()
    for platform, expected in [("gpt", 8192), ("claude", 90000), ("custom", 32768)]:
        (backend,) = _build_llm_backends(
            [
                {
                    "platform": platform,
                    "model": "same",
                    "key": "demo-key",
                    "api_endpoint": "https://custom.example/v1",
                }
            ]
        )
        assert backend.max_input_tokens == expected
    assert len(calls) == 2


def test_backends_do_not_advertise_unverified_models():
    platforms = main.get_backends()["llm"]
    assert {p["id"] for p in platforms} == {
        "gpt",
        "claude",
        "gemini",
        "deepseek",
        "glm",
        "doubao",
        "custom",
    }
    assert all(not p.get("models") for p in platforms)


def test_retired_name_prompts_reselection_without_a_paid_request(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("已明确停用的名称不应发起收费探测")

    monkeypatch.setattr(urllib.request, "urlopen", unexpected)
    response = main.test_llm_connection(
        {"apiKeys": [{"platform": "deepseek", "key": "demo", "model": "deepseek-chat"}]}
    )
    assert not response["ok"] and response["kind"] == "model_retired"
    (compatible,) = _build_llm_backends(
        [{"platform": "deepseek", "key": "demo", "model": "deepseek-v4-flash"}]
    )
    assert compatible._model == "deepseek-v4-flash"


def test_deprecated_but_available_keeps_same_actual_model(tmp_path, monkeypatch):
    monkeypatch.setattr(model_cache, "CATALOG_PATH", tmp_path / "catalog.json")
    mid = "claude-opus-4-5-20251101"
    model_cache.save_catalog({"claude": {mid: {"deprecated": True, "text": True}}})
    (row,) = main._curate_model_ids("claude", [mid])
    assert row["id"] == mid and "弃用" in row["name"]
    (backend,) = _build_llm_backends(
        [{"platform": "claude", "key": "demo", "model": mid}]
    )
    assert backend._model == mid


def test_account_model_families_without_public_records(tmp_path, monkeypatch):
    monkeypatch.setattr(model_cache, "CATALOG_PATH", tmp_path / "offline.json")
    ids = [
        "gpt-image-1",
        "text-embedding-3-small",
        "whisper-1",
        "tts-1",
        "unknown-text",
    ]
    assert [r["id"] for r in main._curate_model_ids("gpt", ids)] == ["unknown-text"]
    other = []
    assert not main._curate_model_ids("custom", ["tts-for-notes"], other_models=other)
    assert [r["id"] for r in other] == ["tts-for-notes"]
