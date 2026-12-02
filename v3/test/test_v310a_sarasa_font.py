"""V3.10-A 第 5 项：前端预览和成片烧录共用内置 Sarasa UI SC。"""

import ast
import json
import re
import struct
import subprocess
import tempfile
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from backend import config_manager, subtitle_style
from backend.core import subtitler
from backend.core.display_timeline import DisplayEntry


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
FONT_PATH = FRONTEND / "fonts" / "SarasaUiSC-Regular.ttf"
FONT_NAME = "Sarasa UI SC"
LEGACY_FONTS = (
    "PingFang SC", "Microsoft YaHei", "Heiti SC", "Songti SC", "Kaiti SC", "Noto Sans CJK SC",
)
FONT_INPUTS = (*LEGACY_FONTS, "", None, "Other Font", 42, FONT_NAME)


def test_bundled_truetype_font_and_license():
    # 直接读 TrueType 的名称表，确认打包的文件确实是这套字形，不额外依赖字体工具。
    with FONT_PATH.open("rb") as font:
        signature, count = struct.unpack(">4sH6x", font.read(12))
        assert signature == b"\x00\x01\x00\x00"
        tables = {tag: (offset, size) for tag, _, offset, size in
                  struct.iter_unpack(">4sIII", font.read(16 * count))}
        assert {b"cmap", b"glyf", b"name"} <= tables.keys()
        offset, size = tables[b"name"]
        font.seek(offset)
        names = font.read(size)

    _, name_count, string_start = struct.unpack_from(">HHH", names)
    records = set()
    for platform, _, _, name_id, length, start in struct.iter_unpack(
        ">HHHHHH", names[6:6 + name_count * 12]
    ):
        if platform in (0, 3):
            value = names[string_start + start:string_start + start + length]
            records.add((name_id, value.decode("utf-16-be")))
    assert (1, FONT_NAME) in records
    assert (6, "Sarasa-UI-SC-Regular") in records
    license_text = (FONT_PATH.parent / "LICENSE").read_text(encoding="utf-8")
    assert "SIL Open Font License v1.1" in license_text
    assert all(section in license_text.upper() for section in (
        "DEFINITIONS", "PERMISSION & CONDITIONS", "TERMINATION", "DISCLAIMER",
    ))


def test_frontend_uses_bundled_font_without_a_selector():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert re.search(r'@font-face\s*\{[^}]*font-family:\s*"Sarasa UI SC";'
                     r'[^}]*url\("fonts/SarasaUiSC-Regular\.ttf"\)\s*format\("truetype"\)', html)
    assert "styleFont" not in html


def test_fastapi_static_mount_serves_the_bundled_font():
    from backend.main import app

    # TestClient 在进程内调用应用，不监听端口。
    response = TestClient(app).get(f"/fonts/{FONT_PATH.name}")
    assert response.status_code == 200
    assert response.content == FONT_PATH.read_bytes()


def test_backend_defaults_have_no_platform_font_switch():
    assert subtitler._DEFAULT_FONT == config_manager.DEFAULT_CONFIG["style"]["font"] == FONT_NAME
    assert subtitler._FONTS_DIR == FONT_PATH.parent
    for module, name in ((subtitler, "_DEFAULT_FONT"), (config_manager, "DEFAULT_FONT")):
        parsed = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        assignments = [node.value for node in parsed.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == name
                               for target in node.targets)]
        assert len(assignments) == 1
        assert isinstance(assignments[0], ast.Constant) and assignments[0].value == FONT_NAME


@pytest.mark.parametrize("font", FONT_INPUTS)
def test_load_config_migrates_font_in_memory_and_preserves_other_style(font):
    path = config_manager.CONFIG_PATH
    path.parent.mkdir(parents=True)
    saved = json.dumps({"configVersion": 2, "style": {"font": font, "size": 42}})
    path.write_text(saved, encoding="utf-8")

    style = config_manager.load_config()["style"]
    assert style["font"] == FONT_NAME
    assert style["size"] == 42
    assert path.read_text(encoding="utf-8") == saved


@pytest.mark.parametrize("font", FONT_INPUTS)
def test_save_config_discarded_font_is_not_a_custom_override(font):
    config = {"style": {"font": font, "color": "yellow"}}
    config_manager.save_config(config)

    saved = json.loads(config_manager.CONFIG_PATH.read_text(encoding="utf-8"))
    assert saved == {"configVersion": 2, "style": {"color": "yellow"}}
    assert config["style"]["font"] == font
    assert config_manager.load_config()["style"]["font"] == FONT_NAME


@pytest.mark.parametrize("style", [None, {}, {"size": 48}, *({"font": font} for font in FONT_INPUTS)])
def test_styled_ass_migrates_font_at_export_including_old_jobs(tmp_path, style):
    output = tmp_path / "subtitle.ass"
    subtitle_style.build_ass_styled([DisplayEntry(0.0, 2.0, "字幕")], str(output), style=style)
    style_line = next(line for line in output.read_text(encoding="utf-8").splitlines()
                      if line.startswith("Style: Default,"))
    _, font, size, *_ = style_line.split(",")
    assert font == FONT_NAME
    assert int(size) == (style or {}).get("size", 72)


def test_frontend_load_config_migrates_both_sources_in_node():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    constant = re.search(r"^const DEFAULT_SUBTITLE_FONT=.*;", html, re.MULTILINE)
    assert constant, "前端必须定义唯一的字幕字体"
    config_code = html.split("// ============ Config Persistence ============", 1)[1]
    config_code = config_code.split("// ============ Job ============", 1)[0]
    script = constant[0] + config_code + """
const assert = require('node:assert/strict');
const State = {settings: {}};
const syncUI = () => {};
const updateSavePathDisplay = () => {};
let local, remote;
const localStorage = {getItem: () => JSON.stringify(local)};
const fetch = async () => {
  if (remote === null) throw new Error('offline');
  return {json: async () => remote};
};
async function check(font) {
  const localStyle = {size: 48, color: 'yellow', font};
  const remoteStyle = {size: 64, outlineColor: 'white', font};
  State.settings = {style: {font: DEFAULT_SUBTITLE_FONT, size: 72}};
  local = {style: localStyle};
  remote = null;
  loadConfig();
  assert.deepEqual(State.settings.style, {...localStyle, font: 'Sarasa UI SC'});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(State.settings.style, {...localStyle, font: 'Sarasa UI SC'});

  remote = {model: 'large-v2', style: remoteStyle};
  loadConfig();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(State.settings.style, {...remoteStyle, font: 'Sarasa UI SC'});
}
(async () => {
  for (const font of """ + json.dumps(FONT_INPUTS) + """) await check(font);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run(["node", "-e", script], text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("audio_path", [None, "separate-audio.m4a"])
def test_burn_escapes_windows_paths_and_passes_fontsdir(monkeypatch, tmp_path, audio_path):
    ass_path = r"C:\Video Subber\test's [a],b.ass"
    fonts_dir = r"D:\Program Files\Video Subber's [UI],SC\fonts"
    expected = (r"ass=C\\:/Video Subber/test\\\'s \[a\]\,b.ass"
                r":fontsdir=D\\:/Program Files/Video Subber\\\'s \[UI\]\,SC/fonts")
    output = tmp_path / "output.mp4"
    fd, _ = tempfile.mkstemp(dir=tmp_path)
    # 模拟 Windows 临时路径以检查命令，避免在 macOS 建立无效的盘符路径。
    monkeypatch.setattr(tempfile, "mkstemp", lambda **_: (fd, ass_path))
    monkeypatch.setattr(subtitler.shutil, "copy2", lambda *_: None)
    monkeypatch.setattr(subtitler, "_FONTS_DIR", FakeFontsDir(fonts_dir), raising=False)
    monkeypatch.setattr(subtitler, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(subtitler.shutil, "which", lambda _: "/fake/ffmpeg")

    def run(command, **kwargs):
        assert command[command.index("-vf") + 1] == expected
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["timeout"] == subtitler._FFMPEG_BURN_TIMEOUT
        output.touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subtitler.subprocess, "run", run)
    subtitler.burn_subtitles("input.mp4", "input.ass", str(output), audio_path=audio_path)
    assert output.is_file()


class FakeFontsDir(PureWindowsPath):
    def is_dir(self):
        return True
