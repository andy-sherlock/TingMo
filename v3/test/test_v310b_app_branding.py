"""听墨正式定名与默认保存位置，兼顾旧设置和离线激活凭证。"""

import json
import re
from pathlib import Path

import pytest

from backend import config_manager, license_store, output_artifacts, runtime_paths
from backend.license_verify import verify_license_data
from .test_license_verify import DEVICE, PAYLOAD, issue, keys


V3 = Path(__file__).resolve().parents[1]
DEFAULT_SAVE_PATH = ""


@pytest.mark.parametrize(("field", "expected"), [
    ("productName", "TingMo"),
    ("identifier", "com.tingmo.app"),
])
def test_desktop_package_identity(field, expected):
    config = json.loads((V3 / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
    assert config[field] == expected


@pytest.mark.parametrize(("label", "page", "title"), [
    ("main", "index.html", "听墨 · TingMo"),
    ("startup-error", "desktop-startup-error.html", "听墨启动失败"),
])
def test_desktop_window_title(label, page, title):
    rust = (V3 / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")
    launch = rust.split("fn main() {", 1)[1].split("\n#[cfg(test)]", 1)[0]
    window = re.search(
        rf'\bdesktop_webview\(\s*app,\s*"{label}",\s*WebviewUrl::App\("{re.escape(page)}"\.into\(\)\)',
        launch,
    )
    assert window, f"没有找到 {label} 加载 {page} 的窗口入口"
    # 从本窗口入口查到它的 build，不能借用另一个窗口的标题。
    options, built, _ = launch[window.end():].split("desktop_webview(", 1)[0].partition(".build()")
    assert built, f"{label} 未构建"
    assert re.findall(r'\.title\(\s*"([^"]*)"\s*\)', options) == [title]


@pytest.mark.parametrize(("page", "tag", "text"), [
    ("index.html", "title", "听墨 · TingMo"),
    ("index.html", "h1", "听墨"),
    ("desktop-startup-error.html", "title", "听墨窗口无法启动"),
])
def test_page_title_and_heading(page, tag, text):
    html = (V3 / "frontend" / page).read_text(encoding="utf-8")
    assert f"<{tag}>{text}</{tag}>" in html


def test_frontend_save_path_display_and_defaults():
    html = (V3 / "frontend" / "index.html").read_text(encoding="utf-8")
    assert '<span id="savePathDisplay">成品</span>' in html
    assert f'savePath:"{DEFAULT_SAVE_PATH}"' in html
    fallbacks = re.findall(r"""State\.settings\.savePath\s*\|\|\s*['"]([^'"]*)['"]""", html)
    assert "默认成品文件夹" in fallbacks


def test_fresh_config_save_path(tmp_path, monkeypatch):
    monkeypatch.setattr(config_manager, "CONFIG_PATH", tmp_path / "config.json")
    assert config_manager.load_config()["savePath"] == DEFAULT_SAVE_PATH


def test_delivery_without_configured_save_path(tmp_path):
    paths = output_artifacts.saved_output_paths(
        {}, {"txt": tmp_path / "片段.txt"}, "txt",
        source_path=tmp_path / "片段.mp4", job_dir=tmp_path,
    )
    assert paths["txt"] == runtime_paths.data_root() / "成品" / "片段.txt"


def test_explicitly_saved_old_folder_is_preserved(tmp_path, monkeypatch):
    previous = "~/Downloads/Video-Subber"
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"savePath": previous}), encoding="utf-8")
    monkeypatch.setattr(config_manager, "CONFIG_PATH", config_file)
    assert config_manager.load_config()["savePath"] == previous


def test_private_data_paths_use_tingmo_on_new_install_and_fall_back_to_old_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(license_store, "LICENSE_FILE_PATH", None)
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData/Roaming"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    assert runtime_paths.settings_root() == tmp_path / ".tingmo"
    fresh_license = license_store.default_license_path()
    assert fresh_license.parts[-2:] == ("TingMo", "license.json")
    assert license_store.get_license_path() == fresh_license

    legacy = tmp_path / ".video-subber"
    legacy.mkdir()
    (legacy / "config.json").write_text('{"model":"large-v3"}', encoding="utf-8")
    assert runtime_paths.settings_root() == legacy
    monkeypatch.setattr(config_manager, "CONFIG_PATH", runtime_paths.settings_root() / "config.json")
    assert config_manager.load_config()["model"] == "large-v3"

    old_license = license_store.legacy_license_path()
    old_license.parent.mkdir(parents=True)
    old_license.write_text("{}", encoding="utf-8")
    assert old_license.parts[-2:] == ("VideoSubber", "license.json")
    assert license_store.get_license_path() == old_license
    fresh_license.parent.mkdir(parents=True)
    fresh_license.write_text("{}", encoding="utf-8")
    assert license_store.get_license_path() == fresh_license


@pytest.mark.parametrize(("product", "valid"), [("video-subber", True), ("com.tingmo.app", False)])
def test_license_product_id(keys, product, valid):
    private, public = keys
    signed = issue(private, {**PAYLOAD, "product": product})
    assert verify_license_data(signed, DEVICE, public).valid is valid
