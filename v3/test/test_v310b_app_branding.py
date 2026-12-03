"""听墨正式定名与默认保存位置，兼顾旧设置和离线激活凭证。"""

import json
import re
from pathlib import Path

import pytest

from backend import config_manager, license_store, output_artifacts
from backend.config_manager import CONFIG_PATH as ORIGINAL_CONFIG_PATH
from backend.license_verify import verify_license_data
from .test_license_verify import DEVICE, PAYLOAD, issue, keys


V3 = Path(__file__).resolve().parents[1]
DEFAULT_SAVE_PATH = "~/Downloads/TingMo"


@pytest.mark.parametrize(("field", "expected"), [
    ("productName", "TingMo"),
    ("identifier", "com.tingmo.app"),
])
def test_desktop_package_identity(field, expected):
    config = json.loads((V3 / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
    assert config[field] == expected


@pytest.mark.parametrize(("label", "title"), [
    ("main", "听墨 · TingMo"),
    ("startup-error", "听墨启动失败"),
])
def test_desktop_window_title(label, title):
    rust = (V3 / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")
    window = re.search(
        rf'WebviewWindowBuilder::new\(\s*\w+,\s*"{label}",.*?\.build\(\)', rust, re.S
    )
    assert window and f'.title("{title}")' in window.group()


@pytest.mark.parametrize(("page", "tag", "text"), [
    ("index.html", "title", "听墨 · TingMo"),
    ("index.html", "h1", "听墨"),
    ("desktop-startup-error.html", "title", "听墨启动失败"),
])
def test_page_title_and_heading(page, tag, text):
    html = (V3 / "frontend" / page).read_text(encoding="utf-8")
    assert f"<{tag}>{text}</{tag}>" in html


def test_frontend_save_path_display_and_defaults():
    html = (V3 / "frontend" / "index.html").read_text(encoding="utf-8")
    assert f'<span id="savePathDisplay">{DEFAULT_SAVE_PATH}</span>' in html
    assert f'savePath:"{DEFAULT_SAVE_PATH}"' in html
    fallbacks = re.findall(r"""State\.settings\.savePath\s*\|\|\s*['"]([^'"]*)['"]""", html)
    assert fallbacks and set(fallbacks) == {DEFAULT_SAVE_PATH}


def test_fresh_config_save_path():
    assert config_manager.load_config()["savePath"] == DEFAULT_SAVE_PATH


def test_delivery_without_configured_save_path(tmp_path):
    paths = output_artifacts.saved_output_paths(
        {}, {"txt": tmp_path / "片段.txt"}, "txt",
        source_path=tmp_path / "片段.mp4", job_dir=tmp_path,
    )
    assert paths["txt"] == Path(DEFAULT_SAVE_PATH).expanduser() / "片段.txt"


def test_explicitly_saved_old_folder_is_preserved(tmp_path, monkeypatch):
    previous = "~/Downloads/Video-Subber"
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"savePath": previous}), encoding="utf-8")
    monkeypatch.setattr(config_manager, "CONFIG_PATH", config_file)
    assert config_manager.load_config()["savePath"] == previous


def test_private_data_paths_keep_their_original_names():
    # 公共测试夹具会替换配置文件；这里仅比较导入时的原路径。
    assert ORIGINAL_CONFIG_PATH == Path.home() / ".video-subber" / "config.json"
    assert license_store.default_license_path().parts[-2:] == ("VideoSubber", "license.json")


@pytest.mark.parametrize(("product", "valid"), [("video-subber", True), ("com.tingmo.app", False)])
def test_license_product_id(keys, product, valid):
    private, public = keys
    signed = issue(private, {**PAYLOAD, "product": product})
    assert verify_license_data(signed, DEVICE, public).valid is valid
