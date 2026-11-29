"""断句、翻译读取当前接入的准确型号容量。"""
import pytest

from backend import model_cache


@pytest.mark.parametrize(("platform", "model", "expected"), [
    ("gpt", "same", 128000), ("claude", "same", 65536), ("custom", "same", 32768),
    ("gpt", "gpt/same", 32768), ("glm", "absent", 32768), ("gpt", "", 32768),
    ("gpt", "zero", 32768), ("gpt", "invalid", 32768),
])
def test_context_belongs_to_exact_provider_model(tmp_path, monkeypatch, platform, model, expected):
    monkeypatch.setattr(model_cache, "CATALOG_PATH", tmp_path / "models.json")
    model_cache.save_catalog({
        "gpt": {"same": {"input_capacity": 128000}, "zero": {"input_capacity": 0},
                "invalid": {"input_capacity": True}},
        "claude": {"same": {"input_capacity": 65536}},
    })
    assert model_cache.get_model_context(model, platform) == expected
