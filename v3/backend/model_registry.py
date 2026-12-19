"""模型注册表 — 四模型 ready 判定/下载/修复/运行时加载的唯一依据（C3.5 ㉕+㉖+㉘）。

硬规则（㉖）：worker 及所有 runner 不允许硬编码模型仓库名；加载前必须通过
resolve_model_path(model_key) 解析本地路径。当前解析规则：
  非 Whisper 三模型只认自管 ready 目录；Whisper 暂时沿用 model_manager 的旧缓存兼容。
  缺失时直接抛 ModelNotReady 引导一键准备。
禁止运行时静默联网下载（P207 教训：兜底必须可见）。

口径（㉘）：产品是 Windows 端。whisper 沿用 model_manager 的平台分流机制
（_build_models/choose_whisper_backend），其余三个模型双平台同仓库。
预计大小为 ㉗/㉘ 实测值，不是估算。
"""
from __future__ import annotations

import re
import stat
import sys
import time
from pathlib import Path

from backend import model_manager, model_manifest, runtime_paths
from backend.runtime_paths import cuda_runtime_roots

MODELS_ROOT = None  # 测试可覆盖，实际路径随用户目录设置读取

# prepare 队列固定顺序（㉔ 合同一）。qwen_fa 是后端注册表里的模型文件 key；
# /api/env 对前端继续暴露 qwen_aligner，避免改动既有前端合同。
MODEL_KEYS = ("whisper", "qwen_asr", "qwen_fa", "sensevoice")

# 三个非 Whisper 模型：双平台同仓库。probe_file 用于下载完成后的关键文件存在性检查。
_STATIC_ENTRIES = {
    "qwen_asr": {
        "model_key": "qwen_asr",
        "display_name": "识别增强组件",
        "repo": "Qwen/Qwen3-ASR-1.7B",
        "size_bytes": int(4.38 * 1024 ** 3),
        "probe_file": "config.json",
    },
    "qwen_fa": {
        "model_key": "qwen_fa",
        "display_name": "校准字幕时间的组件",
        "repo": "Qwen/Qwen3-ForcedAligner-0.6B",
        "size_bytes": int(1.71 * 1024 ** 3),
        "probe_file": "config.json",
    },
    "sensevoice": {
        "model_key": "sensevoice",
        "display_name": "声音分类组件",
        "repo": "iic/SenseVoiceSmall",
        "size_bytes": int(0.88 * 1024 ** 3),
        "probe_file": "model.pt",
    },
}


class ModelNotReady(RuntimeError):
    """模型不在可用本地路径，需要走一键准备。"""


def current_whisper_model() -> str:
    """当前选定的 Whisper 型号（用户配置，兜底默认值）。"""
    try:
        from backend.config_manager import load_config
        selected = load_config().get("model")
        if isinstance(selected, str) and selected in model_manager.MODELS:
            return selected
    except Exception:
        pass
    return "large-v2"


def get_entry(model_key: str, whisper_model_id: str | None = None) -> dict:
    """返回注册表条目。whisper 条目委托 model_manager 的平台分流。"""
    if model_key == "whisper":
        mid = whisper_model_id or current_whisper_model()
        if mid not in model_manager.MODELS:
            raise KeyError(f"未知 Whisper 模型：{mid}")
        info = model_manager.MODELS[mid]
        local_dir = model_manager._model_storage_dir(mid)
        return {
            "model_key": "whisper",
            "display_name": "语音识别模型",
            "repo": info["repo"],
            "size_bytes": model_manager._parse_size_to_bytes(info["size"]),
            "local_dir": local_dir,
            "manifest_path": local_dir / model_manifest.MANIFEST_NAME,
            "probe_file": "config.json",
            "whisper_model_id": mid,
        }
    if model_key not in _STATIC_ENTRIES:
        raise KeyError(f"未知模型：{model_key}")
    entry = dict(_STATIC_ENTRIES[model_key])
    entry["local_dir"] = (MODELS_ROOT or runtime_paths.data_root() / "models") / model_key
    entry["manifest_path"] = entry["local_dir"] / model_manifest.MANIFEST_NAME
    return entry


def write_manifest_v2(model_key: str, model_dir: Path | None = None, *, files=None) -> None:
    """下载/修复成功后写 manifest v2（含逐文件 size+sha256）。"""
    entry = get_entry(model_key)
    target = Path(model_dir or entry["local_dir"])
    payload = {
        "status": "ready",
        "version": 2,
        "model_key": model_key,
        "repo": entry["repo"],
        "created_at": int(time.time()),
        "files": model_manifest.build_files_list(target) if files is None else files,
    }
    model_manifest.write_manifest(target, payload)


def is_model_ready(model_key: str, whisper_model_id: str | None = None) -> bool:
    """自管目录是否 ready。ready = manifest 匹配 + 结构校验通过（㉕：包可导入 ≠ ready）。"""
    if model_key == "whisper":
        mid = whisper_model_id or current_whisper_model()
        return model_manager.is_model_ready(mid)
    entry = get_entry(model_key)
    return _ready_directory(entry) is not None


def _ready_directory(entry: dict) -> Path | None:
    candidates = [entry["local_dir"]]
    if MODELS_ROOT is None:
        candidates.extend(root / "models" / entry["model_key"]
                          for root in runtime_paths.previous_data_roots())
    for directory in candidates:
        manifest = model_manifest.read_manifest(directory)
        if (isinstance(manifest, dict) and manifest.get("status") == "ready"
                and manifest.get("repo") == entry["repo"]
                and model_manifest.structure_ok(directory, manifest)):
            return directory
    return None


def resolve_model_path(model_key: str,
                       whisper_model_id: str | None = None) -> str:
    """运行时加载的唯一入口：只返回本地目录，绝不返回 repo 名。

    P320（Codex 审查阻塞 4）：qwen_asr/qwen_fa/sensevoice 只认自管 ready 目录，
    不再回退旧共享缓存——旧缓存无 manifest 无法校验，本产品未发布也无老用户。
    未就绪直接抛 ModelNotReady 引导一键准备，禁止运行时静默联网下载。
    （Whisper 仍走 model_manager 的 P308 旧缓存回退，暂不动，留版本收尾统一评估。）
    """
    if model_key == "whisper":
        mid = whisper_model_id or current_whisper_model()
        return model_manager.resolve_whisper_model_path(mid)
    entry = get_entry(model_key)
    if ready := _ready_directory(entry):
        return str(ready)
    raise ModelNotReady(
        f"{entry['display_name']}未就绪，请先在主界面执行一键准备")


def is_model_resolvable(model_key: str,
                        whisper_model_id: str | None = None) -> bool:
    """运行时能否离线加载。prepare/env 与真实加载共用这一判定。"""
    try:
        resolve_model_path(model_key, whisper_model_id)
        return True
    except Exception:
        return False


def model_repair_status(environment: dict, whisper_model_id: str) -> dict:
    """区分首次下载、已有模型和带安装记录的损坏模型。"""
    states = [
        environment.get(key, {}) for key in ("whisper", "qwen_asr", "qwen_aligner", "sensevoice")
    ]
    has_downloads = any(info.get("model_ready") or info.get("models") for info in states)
    targets = []
    for key, info in zip(MODEL_KEYS, states):
        if info.get("model_ready"):
            continue
        entry = get_entry(key, whisper_model_id)
        directory = entry["local_dir"]
        if directory.is_symlink():
            continue
        if entry["manifest_path"].is_file():
            has_downloads = True
            if info.get("installed_pkg") is not False and info.get("model_ready") is False:
                targets.append(key)
        elif not has_downloads:
            # 空目录和 SDK 的点号元数据会在首次准备前就出现。只认模型内容。
            try:
                has_downloads = any(
                    path.is_file() and (
                        path.name == entry["probe_file"]
                        or path.suffix.lower() in model_manager._MODEL_WEIGHT_SUFFIXES
                    )
                    for path in directory.iterdir()
                )
            except OSError:
                pass
    return {"has_downloads": bool(has_downloads), "targets": targets}


CUDA_KEY = "cuda_runtime"
CUDA_TAG = "py312-torch2.12-cu126"
CUDA_REPO = "andy0519/tingmo-cuda-runtime"
CUDA_WHEEL = "torch-2.12.0+cu126-cp312-cp312-win_amd64.whl"
CUDA_WHEEL_SHA256 = "194f5bd0721b968e769777b8ab4dbe51dd7ffdfdf295db045093b94a1b9765bb"
# 仅供尚未拿到 wheel 大小的队列预估。开始下载后由 SDK 提供实际字节数。
CUDA_DOWNLOAD_ESTIMATE = 3 * 1024 ** 3
_CUDA_TAG_PATTERN = re.compile(r"py\d+-torch\d+\.\d+-cu\d+")


def windows_nvidia_available() -> bool:
    if sys.platform != "win32":
        return False
    from backend.core.hardware_detector import _detect_nvidia_display
    return _detect_nvidia_display()


def old_cuda_packs(compat_tag=CUDA_TAG, *, include_staging=False) -> list[Path]:
    old = []
    for root in cuda_runtime_roots():
        try:
            if not stat.S_ISDIR(runtime_paths.direct_path_stat(root).st_mode):
                continue
            for path in root.iterdir():
                tag = path.name.removeprefix(".installing-") if include_staging else path.name
                if path.name == compat_tag or not _CUDA_TAG_PATTERN.fullmatch(tag):
                    continue
                info = path.lstat()
                if stat.S_ISDIR(info.st_mode) and not runtime_paths.is_link_or_reparse_point(info):
                    old.append(path)
        except (OSError, ValueError):
            continue
    return old


cuda_startup_result = {"status": "not_checked", "reason": None}
cuda_installation_verified = False


def cuda_component_status() -> dict:
    """报告当前进程的启用状态；安装成功后提示重启。"""
    startup = cuda_startup_result
    enabled = startup["status"] == "enabled"
    available = enabled or windows_nvidia_available()
    pending = False
    action = None
    if available and not enabled:
        from backend.desktop_entry import find_cuda_extension
        pending = cuda_installation_verified and find_cuda_extension(CUDA_TAG) is not None
        if not pending:
            action = "upgrade" if old_cuda_packs() else "prepare"
    status = "restart_required" if pending else startup["status"]
    if status == "not_checked" and available:
        status = "not_installed"
    return {"available": available, "ready": enabled or pending,
            "status": status, "reason": None if pending else startup["reason"],
            "compat_tag": startup.get("compat_tag"),
            "action": action, "directory": str(cuda_runtime_roots()[0])}
