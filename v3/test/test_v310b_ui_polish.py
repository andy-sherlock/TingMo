"""V3.10-B 第 1 项：提示文字配色、桌面主窗口尺寸和矮窗口留白。"""

import re
from pathlib import Path

import pytest


V3 = Path(__file__).resolve().parents[1]
HTML = (V3 / "frontend" / "index.html").read_text(encoding="utf-8")
CSS = HTML.split("<style>", 1)[1].split("</style>", 1)[0]


def _declarations(style):
    properties = {}
    for declaration in style.split(";"):
        name, separator, value = declaration.partition(":")
        if separator:
            properties[name.strip()] = value.strip()
    return properties


def _rule(css, selector):
    match = re.search(rf"^[ \t]*{re.escape(selector)}\s*\{{([^{{}}]*)\}}", css, re.MULTILINE)
    assert match, f"找不到样式规则 {selector}"
    return _declarations(match.group(1))


def test_global_sub_colors():
    light, dark = re.split(
        r"@media\s*\(\s*prefers-color-scheme\s*:\s*dark\s*\)\s*\{", CSS, maxsplit=1
    )
    assert _rule(light, ":root")["--sub"] == "#86868b"
    assert _rule(dark, ":root")["--sub"] == "#98989d"
    assert _rule(light, ":root")["--drawer-sub"] == "#626269"
    assert _rule(dark, ":root")["--drawer-sub"] == "#b7b7bf"


def test_short_viewport_compacts_selected_scene_without_locking_scroll():
    media = re.search(
        r"@media\s*\(\s*max-height\s*:\s*640px\s*\)\s*\{((?:[^{}]|\{[^{}]*\})*)\}", CSS
    )
    assert media, "缺少 640px 及以下的紧凑留白规则"
    compact = media.group(1)
    assert not re.search(r"\boverflow(?:-y|-block)?\s*:[^;{}]*\b(?:hidden|clip)\b", compact, re.I)

    # 按普通窗口原有的像素值逐项比较，只检查垂直留白收紧。
    for selector, prop, regular in [
        (".app.scene-selected", "padding-block", (24, 60)),
        (".scene-selected .app-header", "margin-bottom", (18,)),
        (".scene-selected .env-status-line", "margin-bottom", (14,)),
        (".scene-selected .main-input-card", "padding-block", (18,)),
        (".scene-selected #videoBox", "padding-block", (38,)),
        (".scene-selected #videoBox", "min-height", (178,)),
        (".scene-selected .main-action-panel", "gap", (12,)),
        (".scene-selected #startBtn", "margin-top", (16,)),
    ]:
        values = _rule(compact, selector)[prop].split()
        assert len(values) == len(regular), (selector, prop)
        for value, original in zip(values, regular):
            assert value.endswith("px") and 0 < float(value[:-2]) < original, (selector, prop, value)


@pytest.mark.parametrize("selector", [
    ".mode-hint", ".main-model-summary", ".video-replace-hint",
    ".dropzone .dz-hint", ".url-input-row",
])
def test_hint_uses_drawer_sub(selector):
    assert _rule(CSS, selector)["color"] == "var(--drawer-sub)"


@pytest.mark.parametrize("label", ["或输入本地路径", "或粘贴视频链接"], ids=["local-path", "video-link"])
def test_input_label_keeps_full_opacity(label):
    span = re.search(rf'<span\b[^>]*\bstyle="([^"]*)"[^>]*>\s*{label}\s*</span>', HTML)
    assert span, f"找不到「{label}」的行内样式"
    style = _declarations(span.group(1))
    assert style["flex-shrink"] == "0"
    assert "opacity" not in style


@pytest.mark.parametrize(("method", "expected"), [
    ("inner_size", (1100.0, 620.0)),
    ("min_inner_size", (800.0, 560.0)),
])
def test_main_window_size(method, expected):
    rust = (V3 / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")
    window = re.search(r'WebviewWindowBuilder::new\(\s*app,\s*"main",.*?\.build\(\)', rust, re.DOTALL)
    assert window, "找不到桌面主窗口"
    size = re.search(rf"\.{method}\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", window.group())
    assert size, f"主窗口缺少 {method}"
    assert tuple(map(float, size.groups())) == expected
