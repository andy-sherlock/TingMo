"""共享的公开型号资料。账户可选名单由各平台另行返回。"""
import http.client
import json
import logging
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

from . import runtime_paths
from .core.safe_archive import write_json_archive

FATIGUE_RATIO = 0.30
CATALOG_PATH: Path | None = None


def _catalog_path() -> Path:
    root = runtime_paths.installed_data_dir()
    folder = root / "temp" if root is not None else runtime_paths.legacy_data_root()
    return CATALOG_PATH or folder / "models_dev_catalog.json"


_PROVIDER_IDS = {
    "gpt": "openai", "claude": "anthropic", "gemini": "google",
    "deepseek": "deepseek", "glm": "zhipuai", "doubao": "volcengine",
}
_DEEPSEEK_RETIRED = {"deepseek-chat", "deepseek-reasoner"}
_log = logging.getLogger(__name__)


def compute_fatigue_chunk(
    ctx: int,
    *,
    overhead: int,
    per_unit: int,
    floor: int,
    ceiling: int,
) -> int:
    """(ctx × FATIGUE_RATIO − overhead) ÷ per_unit, clamped to [floor, ceiling].

    P253: LLMs degrade past ~30% context fill ("Lost in the Middle").
    Used by both translation (orchestrator.py) and sentence chunking (worker.py).
    """
    fatigue = int(ctx * FATIGUE_RATIO)
    available = fatigue - overhead
    raw = available // per_unit
    return max(floor, min(raw, ceiling))


def _positive_int(value):
    return value if type(value) is int and value > 0 else None


def _model_record(model_id, model):
    limits = model.get("limit") or {}
    cost = model.get("cost") or {}
    formats = model.get("modalities") or {}
    if not all(isinstance(part, dict) for part in (limits, cost, formats)):
        return None
    capacity = _positive_int(limits.get("input")) or _positive_int(limits.get("context"))
    input_cost, output_cost = cost.get("input"), cost.get("output")
    price = None
    if all(type(v) in (int, float) and v >= 0 for v in (input_cost, output_cost)):
        price = "free" if input_cost == output_cost == 0 else "paid"
    text = all("text" in formats[side] for side in ("input", "output")
               if isinstance(formats.get(side), list))
    name = model.get("name")
    return {"name": name if isinstance(name, str) and name else model_id,
            "text": text and model.get("type") in (None, "chat"), "deprecated": model.get("status") == "deprecated",
            "retired": model.get("status") == "retired", "input_capacity": capacity, "price": price}


def save_catalog(providers, *, path=None):
    target = Path(path or _catalog_path())
    guard = runtime_paths.private_write_guard(target)
    runtime_paths.ensure_private_directory(target.parent)
    if not write_json_archive(target, {"version": 1, "providers": providers},
                              before_replace=guard, raise_oserror=True):
        raise OSError("无法保存公开型号资料。")


@lru_cache(maxsize=4)
def _read_file(path, inode, modified):
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and data.get("version") == 1 and isinstance(data.get("providers"), dict):
        return data["providers"]
    return {}


def load_catalog(*, path=None):
    path = Path(path or _catalog_path())
    try:
        runtime_paths.check_private_file(path)
        stat = path.stat()
        return _read_file(path, stat.st_ino, stat.st_mtime_ns)
    except (OSError, ValueError, UnicodeError):
        return {}


def refresh_catalog():
    """启动时更新公共型号资料，失败时保留上次写完整的目录。"""
    try:
        if load_catalog() and time.time() - _catalog_path().stat().st_mtime < 86400:
            return
        req = urllib.request.Request("https://models.dev/api.json", headers={"User-Agent": "TingMo"})
        with urllib.request.urlopen(req, timeout=12) as response:
            raw = json.load(response)
        if not isinstance(raw, dict):
            return
        providers = {}
        for platform, provider_id in _PROVIDER_IDS.items():
            provider = raw.get(provider_id)
            if not isinstance(provider, dict) or not isinstance(provider.get("models"), dict):
                continue
            records = {}
            for mid, model in provider["models"].items():
                if isinstance(mid, str) and mid and isinstance(model, dict):
                    record = _model_record(mid, model)
                    if record is not None:
                        records[mid] = record
            if records:
                providers[platform] = records
        if providers:
            save_catalog({**load_catalog(), **providers})
    except (OSError, ValueError, UnicodeError, http.client.HTTPException) as err:
        _log.info("公开型号资料暂未更新（%s），继续使用本机资料", type(err).__name__)


def model_record(platform, model_id):
    models = load_catalog().get(platform)
    record = models.get(model_id) if isinstance(models, dict) else None
    return record if isinstance(record, dict) else {}


def is_retired(platform, model_id, record=None):
    if platform == "deepseek" and model_id in _DEEPSEEK_RETIRED:
        return True
    info = model_record(platform, model_id) if record is None else record
    return info.get("retired") is True


def get_model_context(model_id, platform):
    capacity = _positive_int(model_record(platform, model_id).get("input_capacity"))
    if capacity is None:
        _log.info("缺少此接入型号的输入容量，本次按 32768 估算")
        return 32768
    return capacity
