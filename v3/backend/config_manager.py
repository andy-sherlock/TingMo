"""用户设置、数据目录和成品位置历史。"""
import copy
from contextlib import ExitStack
import json
import logging
import stat
import threading
from pathlib import Path

from . import runtime_paths
from .core.safe_archive import write_json_archive
from .global_logs import user_log
from .output_artifacts import (CUSTOM_OUTPUT_NAME, discard_empty_output_folder, ensure_output_folder,
                               output_folder_identity)

# 非安装版与测试仍能单独指定配置文件。Windows 安装版由总目录确定。
_PROJECT_SETTINGS_PATH = runtime_paths.config_file_path()
CONFIG_PATH = _PROJECT_SETTINGS_PATH
OUTPUT_HISTORY = "_outputHistory"
_SETTINGS_LOCK = threading.RLock()
_log = logging.getLogger(__name__)

# V3.09: Whisper 三模型方案的唯一权威来源。worker 校验白名单也引用这里。
VALID_MODELS = ("large-v3-turbo", "large-v2", "large-v3")
DEFAULT_MODEL = "large-v2"
OUTPUT_MODES = ("burn", "mux", "srt", "txt")
COMMON_SOURCE_LANGUAGES = ("en", "zh", "ja", "ru", "ko")
# Whisper 的语言代码。设置和菜单可在模型、推理库尚未安装时使用。
SUPPORTED_SOURCE_LANGUAGES = COMMON_SOURCE_LANGUAGES + tuple(
    "fr de es it pt yue ar id th vi tr hi ms nl sv da fi pl cs tl fa el ro hu mk "
    "af am as az ba be bg bn bo br bs ca cy et eu fo gl gu ha haw he hr ht hy is "
    "jw ka kk km kn la lb ln lo lt lv mg mi ml mn mr mt my ne nn no oc pa ps sa "
    "sd si sk sl sn so sq sr su sw ta te tg tk tt uk ur uz yi yo".split()
)
_MANUAL_OUTPUT = "_manualOutputMode"
_MODEL_LABELS = {"large-v3-turbo": "更快", "large-v2": "日常推荐", "large-v3": "高准确度"}
DEFAULT_FONT = "Sarasa UI SC"
# 已删除的旧型号——老 config.json / 旧 localStorage 里若残留，加载时兜底为默认。
LEGACY_MODELS = ("tiny", "base", "small", "medium")


def coerce_model(model):
    """已删除的旧型号兜底为默认 large-v2；其余原样放行，让校验拦截真正的非法值。"""
    if model in LEGACY_MODELS:
        return DEFAULT_MODEL
    return model


def normalize_style_font(font: object) -> str:
    """只使用内置字体，旧字体、空值和其他值都回落到默认字体。"""
    return font if isinstance(font, str) and font == DEFAULT_FONT else DEFAULT_FONT


DEFAULT_CONFIG = {
    "model": DEFAULT_MODEL,
    "style": {
        "font": DEFAULT_FONT,
        "size": 72,
        "color": "white",
        "outlineColor": "black",
        "outlineWidth": 2,
        "bgColor": "transparent",
    },
    "apiKeys": [],
    "savePath": "",
    # 前端保存的每个键都要在这里有默认值（与 index.html 的 State.settings 相同，测试锁住）：
    # 缺一个，这一项就又会被当成“用户改过”存盘，以后改默认值老用户收不到（P472）。
    "subtitles": "no",
    "outputMode": "burn",
    "source_language": "en",
    "contextAware": True,
    "transcriptionTier": "standard",
}

# 配置文件格式版本（P472）。有版本号的文件只存用户改过的项；没有版本号的是旧版本
# 整份写盘的快照，里面的值分不清是用户选的还是当时的默认值。
CONFIG_VERSION = 2
# 旧快照里的 42 是 2026-06-05 到 G12 第三批 B 之间的默认字号，读取时当作没改过（只迁移一次：
# 下次保存就带上版本号，之后手动选的 42 会被保留）。
_LEGACY_DEFAULT_SIZE = 42
_MISSING = object()


def _config_file_path() -> Path:
    if CONFIG_PATH != _PROJECT_SETTINGS_PATH:
        return CONFIG_PATH
    return runtime_paths.config_file_path()


def _read_config_data(*, strict=False) -> dict:
    try:
        path = _config_file_path()
        runtime_paths.check_private_file(path)
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        if strict:
            raise
        return {}
    if strict and not isinstance(data, dict):
        raise ValueError("无法读取已有设置，请检查设置文件。")
    return data if isinstance(data, dict) else {}


def load_config() -> dict:
    """读用户配置：文件里只有改过的项，其余逐项补默认值（`style` 里也逐项补）。

    对任何文件内容都不抛错——抛错会让设置接口报 500，前端照样放行保存，
    下一次保存就会把 API Key 覆盖掉。返回深拷贝，不带版本号。
    """
    data = _read_config_data()
    data.pop(OUTPUT_HISTORY, None)
    data.pop(_MANUAL_OUTPUT, None)
    legacy = data.pop("configVersion", None) is None
    data.pop("contextAware", None)  # 旧开关不覆盖固定的翻译方式。
    style = data.pop("style", None)
    style = style if isinstance(style, dict) else {}
    if legacy and style.get("size") == _LEGACY_DEFAULT_SIZE:
        del style["size"]

    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(data)
    if config["outputMode"] not in OUTPUT_MODES:
        config["outputMode"] = DEFAULT_CONFIG["outputMode"]
    if config["source_language"] not in SUPPORTED_SOURCE_LANGUAGES:
        config["source_language"] = DEFAULT_CONFIG["source_language"]
    if not isinstance(config.get("savePath"), str) or config["savePath"] == runtime_paths.LEGACY_OUTPUT:
        config["savePath"] = ""
    config["style"].update(style)
    config["style"]["font"] = normalize_style_font(config["style"]["font"])
    # 老配置里残留的已删型号（如 medium）兜底为 large-v2，避免下游校验报错。
    config["model"] = coerce_model(config.get("model"))
    return config


def save_config(config: dict, *, preserve_preferences=False):
    """只把与默认值不同的项写盘（`style` 逐项比），再由这里写上版本号（P472）。

    整份覆盖旧文件：改回默认值的项就从文件里消失；以后默认值变了，
    没改过这一项的用户自动跟上。普通设置快照传 preserve_preferences=True，可保住旧版手选输出。
    """
    with _SETTINGS_LOCK, ExitStack() as rollback:
        current = _read_config_data()
        data = _config_to_save(config)
        # 旧客户端仍可在设置里手选输出。首页接管后，整份旧快照不能盖掉新选择。
        if preserve_preferences or current.get(_MANUAL_OUTPUT) or "outputMode" not in config:
            data.pop("outputMode", None)
            if current.get("outputMode") in OUTPUT_MODES:
                data["outputMode"] = current["outputMode"]
        elif "outputMode" in data and data["outputMode"] not in OUTPUT_MODES:
            raise ValueError("请选择有效的输出方式。")
        if current.get(_MANUAL_OUTPUT):
            data[_MANUAL_OUTPUT] = True
        if current.get("source_language") in SUPPORTED_SOURCE_LANGUAGES:
            data["source_language"] = current["source_language"]
        old_value = current.get("savePath", "")
        if "savePath" not in config and isinstance(old_value, str) and old_value:
            data["savePath"] = old_value
        new_value = data.get("savePath", "")
        if new_value is not None and not isinstance(new_value, str):
            raise ValueError("请输入成品文件夹的完整路径。")
        if old_value == runtime_paths.LEGACY_OUTPUT:
            old_value = ""
        if new_value is None or not new_value.strip() or new_value == runtime_paths.LEGACY_OUTPUT:
            data.pop("savePath", None)
            new_value = ""
        history = current.get(OUTPUT_HISTORY)
        history = dict(history) if isinstance(history, dict) else {}
        if new_value != old_value:
            root = runtime_paths.data_root()
            dedicated = bool(new_value and Path(new_value).name == CUSTOM_OUTPUT_NAME)
            identity = None
            if not new_value:
                _check_default_output(root)
            elif runtime_paths.installed_data_dir() is not None and not dedicated:
                runtime_paths.output_directory(new_value)
            elif dedicated:
                folder = _check_output_location(Path(new_value), root)
                if not Path(new_value).is_absolute() or Path(new_value) != folder:
                    raise ValueError("请选择实际的成品文件夹。")
                _check_existing_directory(folder.parent)
                identity = ensure_output_folder(folder, dedicated=True)
                if identity:
                    rollback.callback(discard_empty_output_folder, folder, identity)
                runtime_paths.check_writable_directory(folder)
            _remember_output(history, old_value, root)
            _remember_output(history, new_value, root, identity=identity)
        if history:
            data[OUTPUT_HISTORY] = history
        _write_config_data(data)
        rollback.pop_all()
        if new_value != old_value:
            user_log.info("已更改成品保存位置：%s", new_value or "数据目录内的默认成品文件夹")
        previous_model = coerce_model(current.get("model", DEFAULT_MODEL))
        selected_model = coerce_model(data.get("model", DEFAULT_MODEL))
        if isinstance(selected_model, str) and selected_model in _MODEL_LABELS and selected_model != previous_model:
            user_log.info("已切换语音识别模型：%s", _MODEL_LABELS[selected_model])


def _config_to_save(config: dict) -> dict:
    data = {key: value for key, value in config.items()
            if key not in ("configVersion", "style", "contextAware", OUTPUT_HISTORY,
                           "source_language", _MANUAL_OUTPUT)
            and DEFAULT_CONFIG.get(key, _MISSING) != value}
    style = config.get("style")
    if isinstance(style, dict):
        style = {**style, "font": normalize_style_font(style.get("font"))}
        changed = {key: value for key, value in style.items()
                   if DEFAULT_CONFIG["style"].get(key, _MISSING) != value}
        if changed:
            data["style"] = changed
    data["configVersion"] = CONFIG_VERSION
    return data


def _write_config_data(data: dict) -> None:
    path = _config_file_path()
    guard = runtime_paths.private_write_guard(path)
    runtime_paths.ensure_private_directory(path.parent)
    if not write_json_archive(path, data, chmod=0o600, indent=2, before_replace=guard):
        raise OSError("无法保存设置，请检查磁盘空间和文件权限。")


def save_manual_preferences(*, output_mode: str | None = None,
                            source_language: str | None = None) -> dict:
    """首页用户点选时立即保存。auto 只用于当前任务；返回可公开的两项偏好。"""
    if output_mode is not None and output_mode not in OUTPUT_MODES:
        raise ValueError("请选择有效的输出方式。")
    if source_language not in (None, "auto") and source_language not in SUPPORTED_SOURCE_LANGUAGES:
        raise ValueError("请选择支持的原声语言。")
    with _SETTINGS_LOCK:
        updates = {}
        if output_mode is not None:
            updates["outputMode"] = output_mode
            updates[_MANUAL_OUTPUT] = True
        if source_language not in (None, "auto"):
            updates["source_language"] = source_language
        if updates:
            data = _read_config_data(strict=True)
            if any(data.get(k) != v for k, v in updates.items()):
                if not data:
                    data["configVersion"] = CONFIG_VERSION
                _write_config_data({**data, **updates})
        config = load_config()
        return {k: config[k] for k in ("outputMode", "source_language")}


def _remember_output(history: dict, value, root: Path, *, identity=None) -> None:
    custom = isinstance(value, str) and value.strip() and value != runtime_paths.LEGACY_OUTPUT
    if custom:
        try:
            folder = Path(value.strip()).expanduser()
        except RuntimeError:
            return
    else:
        folder = runtime_paths.output_directory(root=root)
        if not folder.is_dir():
            return
    if not folder.is_absolute():
        return
    key = next((key for key in history if Path(key) == folder), str(folder))
    if identity:
        history[key] = identity
    else:
        history.setdefault(key, None)


def _check_output_location(folder: Path, root: Path) -> Path:
    paths = runtime_paths
    if paths.installed_data_dir() is not None:
        return paths.output_directory(str(folder))
    folder = paths.validate_data_root(str(folder))
    if any(folder.is_relative_to((data_root / name).resolve())
           for data_root in (root, paths.data_root(), *paths.previous_data_roots())
           for name in ("models", "jobs", "cuda-runtime")):
        raise ValueError("成品位置不能选在模型目录或任务缓存内部。")
    return folder


def _check_existing_directory(folder: Path) -> None:
    if not stat.S_ISDIR(runtime_paths.direct_path_stat(folder).st_mode):
        raise ValueError("请选择一个可以写入的文件夹。")


def _check_default_output(root: Path) -> None:
    folder = runtime_paths.output_directory(root=root)
    if runtime_paths.installed_data_dir() is not None:
        runtime_paths.check_installed_directory(root)
    folder = _check_output_location(folder, root)
    ensure_output_folder(folder)
    runtime_paths.check_writable_directory(folder)


def validate_output_choice(value) -> str:
    if not isinstance(value, str):
        raise ValueError("请输入成品文件夹的完整路径。")
    root = runtime_paths.data_root()
    if not value.strip():
        _check_default_output(root)
        return ""
    picked = Path(value.strip()).expanduser()
    _check_existing_directory(picked)
    if picked.name == CUSTOM_OUTPUT_NAME and output_folder_identity(picked):
        folder = picked
        probe = picked
    else:
        folder = picked / CUSTOM_OUTPUT_NAME
        probe = picked
        try:
            _check_existing_directory(folder)
        except FileNotFoundError:
            pass
        else:
            if output_folder_identity(folder) is None:
                raise ValueError("所选位置已有同名文件夹，请改选其他位置。")
            probe = folder
    folder = _check_output_location(folder, root)
    runtime_paths.check_writable_directory(probe)
    return str(folder)


def data_directory_status(root: Path | None = None, *, include_cuda: bool = True) -> dict:
    """列出实际生效的目录，并在下载前检查写权限。"""
    paths = runtime_paths
    fixed = paths.installed_data_dir()
    root = fixed or (paths.data_root() if root is None else root)
    save_path = load_config().get("savePath")
    try:
        output = paths.output_directory(save_path, root=root)
    except (OSError, ValueError, RuntimeError):
        output = Path(save_path) if isinstance(save_path, str) and save_path else root / "成品"
    folders = {"models": root / "models", "jobs": root / "jobs", "output": output}
    locations = paths._data_locations()
    warning = locations.get("default_warning", "") if locations.get("root") else paths.default_data_location()[1]
    labels = {"models": "模型与组件", "jobs": "任务文件", "output": "成品"}
    from .model_registry import windows_nvidia_available
    if include_cuda and windows_nvidia_available():
        folders["cuda"] = root / "cuda-runtime"
        labels["cuda"] = "显卡组件"
    errors = []
    for key, folder in folders.items():
        try:
            if key == "output":
                if not save_path:
                    _check_default_output(root)
                else:
                    paths.check_writable_directory(_check_output_location(folder, root))
            else:
                paths.validate_data_root(str(folder))
                paths.check_writable_directory(folder)
        except (OSError, ValueError, RuntimeError):
            _log.debug("目录检查失败：%s %s", key, folder, exc_info=True)
            if fixed is not None and key != "output":
                errors.append(f"{labels[key]}无法写入，请检查资料目录权限，或重新安装到可写位置。")
            else:
                errors.append(f"{labels[key]}无法保存到这个文件夹，请更改位置。")
    previous = [str(path) for path in paths.previous_data_roots() if path != root
                and any((path / name).is_dir() for name in ("models", "jobs", "cuda-runtime"))]
    return {"root": str(root), "fixed_root": fixed is not None, **{k: str(v) for k, v in folders.items()},
            "previous": previous, "warning": warning, "error": " ".join(errors)}


def set_data_directory(value: str) -> dict:
    paths = runtime_paths
    if paths.installed_data_dir() is not None:
        raise ValueError("资料位置由安装总目录确定。可单独更改成品位置。")
    with _SETTINGS_LOCK:
        root = paths.validate_data_root(value)
        status = data_directory_status(root)
        if status["error"]:
            raise ValueError(status["error"])
        old_root = paths.data_root()
        previous = dict.fromkeys((old_root, *paths.previous_data_roots()))
        previous.pop(root, None)
        locations = paths._data_locations()
        history = locations.get("default_outputs")
        history = dict(history) if isinstance(history, dict) else {}
        if not load_config().get("savePath"):
            for used_root in (old_root, root):
                _remember_output(history, "", used_root)
        target = paths.data_locations_path()
        paths.ensure_private_directory(target.parent)
        if not write_json_archive(target, {"root": str(root), "previous": list(map(str, previous)),
                                          "default_outputs": history}, chmod=0o600, indent=2):
            raise OSError("无法记住新的保存位置，请重试。")
        if root != old_root:
            user_log.info("已更改模型与组件、任务缓存的数据目录：%s", root)
        return {**status, "warning": ""}
